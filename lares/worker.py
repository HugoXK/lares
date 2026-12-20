"""Durable job worker.

Runs one or more handlers against the repository-backed job queue. The default
handlers keep the proactive scheduler and the extraction pipeline off the request
path.
"""

from __future__ import annotations

import time
from typing import Any, Callable, Dict, List, Optional

from .jobs import JobQueue
from .maintenance import run_embedding_index_build
from .outbox import Dispatcher
from .repository import QUEUE_BATCH
from .scheduler import ProactiveScheduler
from .service import App
from .tracing import bind_trace, parse_traceparent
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
            "media_scan": self._media_scan,
            "embedding.index_build": self._embedding_index_build,
        }

    def _proactive_tick(self, job: Dict[str, Any]) -> Any:
        return ProactiveScheduler(self.app).tick()

    def _extraction_apply(self, job: Dict[str, Any]) -> Any:
        payload = dict(job.get("payload") or {})
        if job.get("tenant_id") and not payload.get("tenant_id"):
            # The queue row's tenant is authoritative: it is what
            # ``JobQueue.enqueue(..., tenant_id=...)`` stored, and the payload
            # callers build does not repeat it. The service still resolves the
            # character's tenant as a fallback for direct callers.
            payload["tenant_id"] = job["tenant_id"]
        return self.app.apply_extraction_job(payload)

    def _webhook_delivery(self, job: Dict[str, Any]) -> Any:
        return process_delivery_job(self.app.repo, job)

    def _media_scan(self, job: Dict[str, Any]) -> Any:
        payload = dict(job.get("payload") or {})
        tenant = str(job.get("tenant_id") or "default")
        return self.app.scan_media_asset(str(payload.get("asset_id") or ""), tenant)

    def _embedding_index_build(self, job: Dict[str, Any]) -> Any:
        return run_embedding_index_build(self.app, job, lease=self.lease)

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

    def tick(
        self, *, max_jobs: int = 100, now: Optional[float] = None
    ) -> Dict[str, Any]:
        current = time.time() if now is None else now
        recovered = self.queue.recover(lease=self.lease, now=current)
        processed = 0
        failed = 0

        # One batch serves each tenant at most once, then a new batch starts.
        # Without this a tenant with a hundred jobs fills every claim and the
        # tenant with one waits for the whole tick (#58).
        batch = max(1, int(QUEUE_BATCH))
        served: List[str] = []
        claims = 0
        limit = max(0, int(max_jobs))
        # Each rotation hands every tenant with pending work one credit, and
        # each claim spends one (#58 slice 4b). Crediting here, at the rotation
        # boundary, is what makes the balance a debt across ticks instead of a
        # score that resets with the process.
        self.app.repo.credit_queue_tenants(now=current)
        while claims < limit:
            job = self.queue.claim(
                lease=self.lease, now=current, skip_tenants=tuple(served)
            )
            if job is None:
                # Nobody left who has not had a turn: open a new batch rather
                # than idling while work is still queued, and stop only when
                # even an empty batch finds nothing.
                if served:
                    served.clear()
                    self.app.repo.credit_queue_tenants(now=current)
                    continue
                break
            claims += 1
            tenant = str(job.get("tenant_id") or "default")
            if tenant not in served:
                served.append(tenant)
            if len(served) >= batch:
                served.clear()
                self.app.repo.credit_queue_tenants(now=current)
            # How long this job waited before someone picked it up. Recorded
            # here because the wait is only knowable at the claim: a gauge
            # would keep the last job's wait and hide the distribution, and the
            # queue has no other moment at which "waited" has a value (#58).
            # `or current` would be a bug: epoch 0 is falsy, and a job created
            # at 0.0 would be recorded as having waited nothing at all.
            created = job.get("created_at")
            waited = current - float(current if created is None else created)
            if waited > 0:
                self.app.metrics.observe("lares_claim_latency_seconds", waited)
            handler = self.handlers.get(job["type"])
            if handler is None:
                self.queue.fail(
                    job,
                    f"unknown job type: {job['type']}",
                    retry_delay=self.retry_delay,
                    now=current,
                )
                failed += 1
                continue
            try:
                # The producer wrote its context into the payload at enqueue;
                # running the handler inside it keeps the worker's spans in the
                # same trace. A job with no context (or a malformed one) runs
                # untraced, exactly as before (#510).
                context = parse_traceparent(
                    (job.get("payload") or {}).get("traceparent")
                )
                if context is None:
                    handler(job)
                else:
                    with bind_trace(context):
                        handler(job)
            except Exception as error:  # handler failures are retried
                self.queue.fail(
                    job,
                    str(error),
                    retry_delay=self.retry_delay,
                    now=current,
                )
                failed += 1
            else:
                self.queue.complete(job)
                processed += 1

        outbox = self._dispatch_outbox(current)
        return {
            "recovered": recovered,
            "processed": processed,
            "failed": failed,
            "outbox": outbox,
            "stats": self.queue.stats(),
        }

    def _dispatch_outbox(self, now: float) -> int:
        """Deliver one outbox batch per tenant that has pending rows.

        The dispatcher is tenant-bound, so the worker discovers the tenants
        with undispatched rows and runs a dispatcher for each; one tenant's
        handler can never claim another tenant's event. Every turn-traced
        event has a pointer row, and this tick is what turns those pointers
        into webhook deliveries, so a restart cannot strand them either.
        """

        factory = getattr(self.app, "outbox_handlers", None)
        if not callable(factory):
            # A minimal app used only for the job queue has no producer and no
            # handlers; the tick must keep working there instead of crashing.
            return 0
        handlers = dict(factory())
        if not handlers:
            return 0
        delivered = 0
        for tenant in self.app.repo.list_outbox_tenants():
            delivered += Dispatcher(
                self.app.repo,
                handlers,
                consumer="worker",
                tenant_id=tenant,
                now=self.app.now,
            ).run_once()
        return delivered

    def run_forever(self, interval: float = 5.0) -> None:
        while True:
            self.tick()
            time.sleep(max(1.0, float(interval)))
