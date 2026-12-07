"""Opt-in outbox dispatcher: claim, deliver, record offsets, retry, DLQ.

Nothing runs unless a caller constructs :class:`Dispatcher` or invokes
``lares events dispatch``. A dispatcher is always bound to one tenant: the
constructor requires ``tenant_id`` and every claim carries it, so one
dispatcher can never deliver another tenant's event to its handler. Delivery is
at-least-once; the ``(consumer, event_id)`` offset keeps that harmless and an
already-recorded offset skips the handler while still completing the row, so
nothing is stranded.

A delivery runs inside the trace its producer stamped on the envelope
(``trace_id``: a W3C ``traceparent`` or a bare 32-hex trace id), so the handler's
spans hang off the turn that produced the event. An envelope without a usable
trace id runs untraced, and the binding is released before the offset is
recorded (#522).

With ``atomic=True`` the handler, its offset and the row completion share one
repository transaction. A process that dies mid-handler leaves neither the
side effect nor the offset behind, so the redelivery is still exactly-once.
That promise needs a repository that really has durable transactions, so the
constructor refuses ``atomic=True`` on an adapter that lacks
``durable_transactions`` instead of silently downgrading to at-least-once.
"""

from __future__ import annotations

import contextlib
import re
import time
from typing import Any, Callable, Dict, Iterator, Mapping, Optional

from .tracing import TraceContext, bind_trace, new_span_id, parse_traceparent

DEFAULT_MAX_ATTEMPTS, DEFAULT_BACKOFF = 5, 2.0
DEFAULT_LEASE_SECONDS, DEFAULT_BATCH = 60.0, 10
Handler = Callable[[Dict[str, Any]], Any]
BARE_TRACE_ID_RE = re.compile(r"^[0-9a-f]{32}$")


def _envelope_trace(event: Mapping[str, Any]) -> Optional[TraceContext]:
    """Resolve the trace an envelope carries, or ``None`` when it carries none.

    A producer stores either a W3C ``traceparent`` or a bare 32-hex trace id in
    ``trace_id`` (#76). A ``traceparent`` keeps the producer's span as the
    parent; a bare id starts a fresh span under the same trace; anything else
    (empty, malformed, all-zero) runs untraced, exactly as before (#522).
    """

    raw = str(event.get("trace_id") or "").strip()
    if not raw:
        return None
    parsed = parse_traceparent(raw)
    if parsed is not None:
        return parsed
    lowered = raw.lower()
    if not BARE_TRACE_ID_RE.match(lowered):
        return None
    if set(lowered) == {"0"}:
        # W3C trace-context treats an all-zero trace id as invalid, and
        # ``parse_traceparent`` already refuses it; a bare id means the same
        # thing, so it runs untraced rather than binding a zero trace (#538).
        return None
    return TraceContext(trace_id=lowered, span_id=new_span_id())


@contextlib.contextmanager
def _bound_to_envelope(event: Mapping[str, Any]) -> Iterator[None]:
    """Bind the envelope trace around one handler call; unbind afterwards."""

    resolved = _envelope_trace(event)
    if resolved is None:
        yield
        return
    with bind_trace(resolved):
        yield


class Dispatcher:
    """Deliver events to handlers; dead-letter at ``attempts >= max_attempts``."""

    def __init__(
        self,
        repo: Any,
        handlers: Mapping[str, Handler],
        *,
        tenant_id: str,
        consumer: str = "dispatcher",
        lease_seconds: float = DEFAULT_LEASE_SECONDS,
        max_attempts: int = DEFAULT_MAX_ATTEMPTS,
        backoff: float = DEFAULT_BACKOFF,
        batch: int = DEFAULT_BATCH,
        atomic: bool = False,
        now: Optional[Callable[[], float]] = None,
    ) -> None:
        if not str(consumer or "").strip():
            raise ValueError("dispatcher requires a consumer name")
        tenant = str(tenant_id or "").strip()
        if not tenant:
            raise ValueError("dispatcher requires a tenant (tenant_required)")
        if atomic and not getattr(repo, "durable_transactions", False):
            raise ValueError(
                "atomic dispatch requires a repository with durable_transactions"
            )
        self.repo, self.handlers, self.consumer = repo, dict(handlers), str(consumer)
        self.tenant_id = tenant
        self.lease_seconds, self.backoff = float(lease_seconds), max(0.0, float(backoff))
        self.max_attempts, self.batch = max(1, int(max_attempts)), max(1, int(batch))
        self.atomic = bool(atomic)
        self._now = now or time.time

    def _clock(self) -> float:
        return float(self._now())

    def _transactional(self) -> bool:
        return self.atomic

    def run_once(self) -> int:
        """Deliver one batch; expired leases are reclaimed by the claim itself."""

        delivered = 0
        claimed = self.repo.claim_outbox_events(
            self.consumer, self.batch, self.lease_seconds,
            now=self._clock(), max_attempts=self.max_attempts,
            tenant_id=self.tenant_id)
        for event in claimed:
            event_id = str(event["id"])
            if self.repo.outbox_offset_recorded(self.consumer, event_id):
                # The side effect already happened before a crash; keep the row
                # moving instead of re-running the handler.
                self.repo.complete_outbox_event(
                    self.consumer, event_id, now=self._clock())
                continue
            handler = self.handlers.get(str(event.get("type")))
            if handler is None:
                self._fail(event, "no handler for type " + str(event.get("type")))
                continue
            if self._transactional():
                try:
                    with self.repo.transaction():
                        with _bound_to_envelope(event):
                            handler(event)
                        self.repo.record_outbox_offset(
                            self.consumer, event_id, now=self._clock())
                        completed = self.repo.complete_outbox_event(
                            self.consumer, event_id, now=self._clock())
                except Exception as error:  # handler failure is data, not a crash
                    self._fail(event, error)
                    continue
                if completed:
                    delivered += 1
                continue
            try:
                with _bound_to_envelope(event):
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
            self.consumer, str(event["id"]), error=str(error),
            retry_at=retry_at, now=self._clock())
