"""Durable job worker.

Runs one or more handlers against the repository-backed job queue. The default
handlers keep the proactive scheduler and the extraction pipeline off the request
path.
"""

from __future__ import annotations

import os
import time
from typing import Any, Callable, Dict, List, Optional

from .jobs import JobQueue
from .scheduler import ProactiveScheduler
from .service import App
from .webhooks import process_delivery_job

Handler = Callable[[Dict[str, Any]], Any]


class Worker:
    def __init__(
        self,
        app: App,
        *,
        lease: float = 300.0,
        retry_delay: float = 60.0,
        handlers: Optional[Dict[str, Handler]] = None,
    ) -> None:
        self.app = app
        self.queue = JobQueue(app.repo)
        self.lease = max(1.0, float(lease))
        self.retry_delay = max(0.0, float(retry_delay))
        self.handlers: Dict[str, Handler] = handlers or {
            "proactive.tick": self._proactive_tick,
            "extraction.apply": self._extraction_apply,
            "maintenance.tick": self._maintenance_tick,
            "webhook_delivery": self._webhook_delivery,
        }

    def _proactive_tick(self, job: Dict[str, Any]) -> Any:
        return ProactiveScheduler(self.app).tick()

    def _extraction_apply(self, job: Dict[str, Any]) -> Any:
        return self.app.apply_extraction_job(job.get("payload") or {})

    def _webhook_delivery(self, job: Dict[str, Any]) -> Any:
        return process_delivery_job(self.app.repo, job)

    def _maintenance_tick(self, job: Dict[str, Any]) -> Any:
        payload = job.get("payload") or {}
        report = self.app.run_maintenance()
        interval = payload.get("recurring_interval")
        if interval:
            self.queue.enqueue(
                "maintenance.tick",
                {"recurring_interval": interval},
                tenant_id=str(job.get("tenant_id") or "default"),
                delay=max(60.0, float(interval)),
            )
        return report

    def _run(self, job: Dict[str, Any], current: float) -> bool:
        """Run one claimed job; return False when it failed and will retry."""

        handler = self.handlers.get(job["type"])
        if handler is None:
            self.queue.fail(
                job,
                f"unknown job type: {job['type']}",
                retry_delay=self.retry_delay,
                now=current,
            )
            return False
        try:
            handler(job)
        except Exception as error:  # handler failures are retried
            self.queue.fail(
                job,
                str(error),
                retry_delay=self.retry_delay,
                now=current,
            )
            return False
        self.queue.complete(job)
        return True
    @staticmethod
    def _batch_size() -> int:
        """How many jobs one claim takes, from ``LARES_QUEUE_BATCH``."""

        raw = os.getenv("LARES_QUEUE_BATCH")
        if raw is None or not raw.strip():
            return 10
        try:
            return max(1, int(raw))
        except ValueError:
            return 10

    def tick(
        self, *, max_jobs: int = 100, now: Optional[float] = None
    ) -> Dict[str, Any]:
        current = time.time() if now is None else now
        recovered = self.queue.recover(lease=self.lease, now=current)
        processed = 0
        failed = 0
        remaining = max(0, int(max_jobs))
        batch_size = self._batch_size()

        while remaining > 0:
            jobs: List[Dict[str, Any]] = self.queue.claim_batch(
                batch=min(batch_size, remaining),
                lease=self.lease,
                now=current,
            )
            if not jobs:
                break
            for job in jobs:
                remaining -= 1
                if self._run(job, current):
                    processed += 1
                else:
                    failed += 1

        return {
            "recovered": recovered,
            "processed": processed,
            "failed": failed,
            "stats": self.queue.stats(),
        }

    def run_forever(self, interval: float = 5.0) -> None:
        while True:
            self.tick()
            time.sleep(max(1.0, float(interval)))
