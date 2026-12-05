"""Durable job queue helper.

The repository owns the `jobs` table; this wrapper gives the service and worker
a small, typed API for enqueue/claim/complete/fail/recover.
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

from .repository import Repository, normalize_job_priority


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
        priority: Any = None,
        now: Optional[float] = None,
    ) -> Dict[str, Any]:
        current = time.time() if now is None else now
        return self.repository.enqueue_job(
            {
                "tenant_id": tenant_id,
                "type": job_type,
                "payload": dict(payload or {}),
                "max_attempts": max(1, int(max_attempts)),
                "priority": normalize_job_priority(priority),
                "available_at": current + max(0.0, float(delay)),
                "created_at": current,
            }
        )

    def claim(
        self, *, lease: float = 300.0, now: Optional[float] = None
    ) -> Optional[Dict[str, Any]]:
        return self.repository.claim_job(
            time.time() if now is None else now, lease
        )

    def claim_batch(
        self,
        *,
        batch: int = 10,
        lease: float = 300.0,
        now: Optional[float] = None,
        aging: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        """Claim up to ``batch`` jobs, ordered by urgency and tenant fairness."""

        return self.repository.claim_jobs(
            time.time() if now is None else now,
            lease,
            batch=max(0, int(batch)),
            aging=aging,
        )

    def replay_dead(
        self,
        *,
        tenant_id: Optional[str] = None,
        limit: int = 100,
        now: Optional[float] = None,
    ) -> int:
        return self.repository.replay_dead_jobs(
            tenant_id=tenant_id,
            limit=max(0, int(limit)),
            now=now,
        )

    def oldest_pending_age(self, now: Optional[float] = None) -> float:
        return self.repository.oldest_pending_age(
            time.time() if now is None else now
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
        self, *, limit: int = 50, status: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        return self.repository.list_jobs(limit, status)
