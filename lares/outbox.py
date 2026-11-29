"""Opt-in outbox dispatcher: claim, deliver, record offsets, retry, DLQ.

Nothing here runs unless a caller constructs :class:`Dispatcher` and calls
:meth:`Dispatcher.run_once` (the ``lares events dispatch`` verb is the only
production entry point in this slice). Existing callers keep their behaviour.

Delivery is at-least-once: a handler may run again after a lease expires. The
``(consumer, event_id)`` offset makes that harmless for idempotent handlers,
and an already-recorded offset skips the handler while still completing the
row, so a claimed event is never stranded.
"""

from __future__ import annotations

import time
from typing import Any, Callable, Dict, Mapping, Optional

DEFAULT_MAX_ATTEMPTS = 5
DEFAULT_BACKOFF = 2.0
DEFAULT_LEASE_SECONDS = 60.0
DEFAULT_BATCH = 10

Handler = Callable[[Dict[str, Any]], Any]


class Dispatcher:
    """Deliver events to handlers; dead-letter at ``attempts >= max_attempts``."""

    def __init__(
        self,
        repo: Any,
        handlers: Mapping[str, Handler],
        *,
        consumer: str = "dispatcher",
        lease_seconds: float = DEFAULT_LEASE_SECONDS,
        max_attempts: int = DEFAULT_MAX_ATTEMPTS,
        backoff: float = DEFAULT_BACKOFF,
        batch: int = DEFAULT_BATCH,
        now: Optional[Callable[[], float]] = None,
    ) -> None:
        if not str(consumer or "").strip():
            raise ValueError("dispatcher requires a consumer name")
        self.repo = repo
        self.handlers = dict(handlers)
        self.consumer = str(consumer)
        self.lease_seconds = float(lease_seconds)
        self.max_attempts = max(1, int(max_attempts))
        self.backoff = max(0.0, float(backoff))
        self.batch = max(1, int(batch))
        self._now = now or time.time

    def _clock(self) -> float:
        return float(self._now())

    def run_once(self) -> int:
        """Deliver one batch; expired leases are reclaimed by the claim itself."""

        delivered = 0
        claimed = self.repo.claim_outbox_events(
            self.consumer,
            self.batch,
            self.lease_seconds,
            now=self._clock(),
            max_attempts=self.max_attempts,
        )
        for event in claimed:
            event_id = str(event["id"])
            if self.repo.outbox_offset_recorded(self.consumer, event_id):
                # The side effect already happened before a crash; keep the row
                # moving instead of re-running the handler.
                self.repo.complete_outbox_event(self.consumer, event_id, now=self._clock())
                continue
            handler = self.handlers.get(str(event.get("type")))
            if handler is None:
                self._fail(event, "no handler for type " + str(event.get("type")))
                continue
            try:
                handler(event)
            except Exception as error:  # handler failure is data, not a crash
                self._fail(event, error)
                continue
            self.repo.record_outbox_offset(self.consumer, event_id, now=self._clock())
            if self.repo.complete_outbox_event(self.consumer, event_id, now=self._clock()):
                delivered += 1
        return delivered

    def _fail(self, event: Dict[str, Any], error: Any) -> None:
        attempts = int(event.get("attempts") or 0)
        retry_at: Optional[float] = None
        if attempts < self.max_attempts:
            retry_at = self._clock() + self.backoff * (2 ** max(0, attempts - 1))
        self.repo.fail_outbox_event(
            self.consumer,
            str(event["id"]),
            error=str(error),
            retry_at=retry_at,
            now=self._clock(),
        )
