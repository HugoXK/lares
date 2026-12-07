"""Durable job queue helper.

The repository owns the `jobs` table; this wrapper gives the service and worker
a small, typed API for enqueue/claim/complete/fail/recover.
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Mapping, Optional, Sequence

from .observability import Metrics, series
from .repository import Repository
from .tracing import current_trace, format_traceparent


class JobQueue:
    def __init__(self, repository: Repository) -> None:
        self.repository = repository

    def enqueue(
        self,
        job_type: str,
        payload: Optional[Dict[str, Any]] = None,
        *,
        tenant_id: str = "default",
        delay: float = 0.0,
        max_attempts: int = 3,
        priority: int = 0,
        now: Optional[float] = None,
    ) -> Dict[str, Any]:
        current = time.time() if now is None else now
        row_payload = dict(payload or {})
        # A job that starts inside a trace carries the producer's context, so
        # the worker can run the handler as a child of that span instead of
        # starting an unrelated trace. No active trace leaves the payload
        # exactly as the caller built it (#510).
        parent = current_trace()
        if parent is not None:
            row_payload["traceparent"] = format_traceparent(parent)
        return self.repository.enqueue_job(
            {
                # Normalised here, once: the worker already treats a missing
                # tenant as "default", and a store that keeps "" would be a
                # second spelling the skip filter could not match (#58 review).
                "tenant_id": tenant_id or "default",
                "type": job_type,
                "payload": row_payload,
                "max_attempts": max(1, int(max_attempts)),
                "available_at": current + max(0.0, float(delay)),
                "created_at": current,
                "priority": int(priority),
            }
        )

    def claim(
        self,
        *,
        lease: float = 300.0,
        now: Optional[float] = None,
        skip_tenants: Sequence[str] = (),
    ) -> Optional[Dict[str, Any]]:
        return self.repository.claim_job(
            time.time() if now is None else now, lease, skip_tenants
        )

    def complete(self, job: Dict[str, Any]) -> None:
        self.repository.complete_job(job["id"])

    def fail(
        self,
        job: Dict[str, Any],
        error: str,
        *,
        retry_delay: float = 60.0,
        now: Optional[float] = None,
    ) -> None:
        current = time.time() if now is None else now
        self.repository.fail_job(job["id"], str(error), current + max(0.0, retry_delay))

    def recover(
        self, *, lease: float = 300.0, now: Optional[float] = None
    ) -> int:
        return self.repository.recover_stale_jobs(
            time.time() if now is None else now, lease
        )

    def stats(self) -> Dict[str, int]:
        return self.repository.job_stats()

    def list(
        self,
        *,
        limit: int = 50,
        status: Optional[str] = None,
        tenant_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        return self.repository.list_jobs(limit, status, tenant_id)


#: Scrape-time gauge family: current queue depth by state, and by priority for
#: the pending backlog only. Deliberately not a counter — see
#: :func:`emit_queue_metrics`.
QUEUE_DEPTH = "lares_queue_depth"
#: How long the oldest pending job has waited, in seconds (#58).
OLDEST_JOB_AGE = "lares_oldest_job_age_seconds"
#: Rows that exhausted their attempts and wait for replay (#58).
DEAD_LETTER_DEPTH = "lares_dead_letter_depth"


def queue_depth_series(stats: Mapping[str, int]) -> Dict[str, float]:
    """Turn ``job_stats()`` into the gauge series for :data:`QUEUE_DEPTH`.

    ``job_stats()`` is the one place that decides what "backlog" means, so this
    function only renames its keys: a plain state key becomes
    ``{state="pending"}``, and the ``priority:<n>`` keys become
    ``{priority="<n>",state="pending"}`` because they count pending rows only.

    ``tenant:<id>`` keys are dropped on purpose. Tenants are user-supplied and
    unbounded, so emitting one series per tenant lets any caller mint metric
    cardinality — the per-tenant view belongs in ``lares jobs dead --tenant``,
    which asks for one tenant instead of letting a scrape enumerate them.
    """

    members: Dict[str, float] = {}
    for key, value in stats.items():
        kind, separator, label = key.partition(":")
        if separator:
            if kind == "priority" and label:
                members[
                    series(QUEUE_DEPTH, {"priority": label, "state": "pending"})
                ] = float(value)
            continue
        members[series(QUEUE_DEPTH, {"state": key})] = float(value)
    return members


def emit_queue_metrics(metrics: Metrics, repository: Repository) -> None:
    """Publish queue depth as it is *right now*, at scrape time.

    Depth is a property of the table at the instant someone asks, so it is
    computed here and installed as a whole family. Incrementing a counter on
    enqueue and decrementing on claim would drift the first time a process dies
    with a job leased, which is exactly the case the number exists to show.
    """

    stats = repository.job_stats()
    metrics.replace_family(QUEUE_DEPTH, queue_depth_series(stats))
    # The two numbers a depth cannot express: how long the head of the queue
    # has waited (an age, which is a property of the backlog, not of a job) and
    # how much gave up. Named as P55 asks, so the card's contract and the code
    # agree on one spelling (#58).
    aging = repository.job_aging()
    oldest = aging["oldest_pending"]
    metrics.gauge(
        OLDEST_JOB_AGE,
        0.0 if oldest is None else max(0.0, time.time() - float(oldest)),
    )
    metrics.gauge(DEAD_LETTER_DEPTH, float(stats.get("dead", 0)))

