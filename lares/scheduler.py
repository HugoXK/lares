"""Reference proactive scheduler.

The scheduler scans conversations, finds ones that have been idle long enough,
builds a `check_in` candidate, and records the decision through the normal
proactive policy. Delivery (push/websocket) is a separate adapter.
"""

from __future__ import annotations

import os
import socket
import time
from dataclasses import asdict, dataclass
from typing import Callable, Optional, Sequence

from .proactive import Candidate
from .service import App

# One name for the whole loop, so every process of this command contends for
# the same row. It names the schedule, never a subject: the lease table is
# process bookkeeping only, which is the premise of its DSAR exemption (#509).
TICK_LEASE_NAME = "worker.tick"


def process_owner() -> str:
    """An opaque identity for this process: its host and pid, nothing about who."""

    host = socket.gethostname().split(".", 1)[0] or "localhost"
    return f"{host}:{os.getpid()}"


@dataclass
class SchedulerResult:
    scanned: int = 0
    eligible: int = 0
    selected: int = 0
    recorded: int = 0


@dataclass
class TickOutcome:
    """What one leased tick did: it scanned, or another process held the name."""

    ran: bool
    owner: str
    holder: Optional[str] = None
    result: Optional[SchedulerResult] = None

    def skip_line(self) -> str:
        """The one line a refused tick prints; it is not an error."""

        return (
            f"skipped: {TICK_LEASE_NAME} "
            f"held by {self.holder or 'another process'}"
        )


class ProactiveScheduler:
    def __init__(
        self,
        app: App,
        *,
        min_idle: float = 24 * 3600,
        max_per_day: int = 1,
        quiet: Sequence[int] = (22, 8),
        tz_offset_hours: float = 0.0,
        lease_owner: Optional[str] = None,
    ) -> None:
        self.app = app
        self.min_idle = max(0.0, float(min_idle))
        self.max_per_day = max(0, int(max_per_day))
        self.quiet = (int(quiet[0]), int(quiet[1]))
        self.tz_offset_hours = float(tz_offset_hours)
        # Opaque by construction (#509, Security): host and pid, so the lease
        # row can never carry a subject id.
        self.lease_owner = lease_owner or process_owner()

    def tick(self, now: Optional[float] = None) -> SchedulerResult:
        now = self.app.now() if now is None else now
        result = SchedulerResult()

        for conversation in self.app.repo.list_conversations():
            result.scanned += 1
            messages = self.app.repo.list_messages(conversation["id"])
            if not messages:
                continue

            last = max(float(message["created_at"]) for message in messages)
            if now - last < self.min_idle:
                continue
            result.eligible += 1

            relationship = self.app.repo.get_relationship(
                conversation["character_id"], conversation["user_id"]
            )
            affinity = float(relationship["affinity"]) if relationship else 0.0
            candidate = Candidate(
                kind="check_in",
                relationship_gain=0.6 + affinity * 0.5,
                event_value=0.5,
                interruption_cost=0.4,
                cost=0.1,
                scheduled_at=now,
            )
            decision = self.app.decide_proactive(
                {
                    "candidates": [asdict(candidate)],
                    "state": {
                        "quiet": list(self.quiet),
                        "max_per_day": self.max_per_day,
                        "sent_today": 0,
                        "tz_offset_hours": self.tz_offset_hours,
                    },
                    "character_id": conversation["character_id"],
                    "user_id": conversation["user_id"],
                },
                now=now,
            )
            if decision["selected"]:
                result.selected += 1
                result.recorded += 1

        return result

    def tick_leased(
        self,
        *,
        ttl_seconds: float = 600.0,
        now: Optional[float] = None,
    ) -> TickOutcome:
        """One tick under ``worker.tick``; a refused tick is a normal outcome.

        Two processes on one database would otherwise scan the same
        conversations in the same window and both record a ``check_in``. The
        holder releases in ``finally``, so a raising scan does not wedge the
        name until the deadline, and a loser increments the skip counter that
        makes a split brain visible on ``/metrics`` rather than only in logs.
        """

        now = self.app.now() if now is None else now
        if not self.app.repo.acquire_lease(
            TICK_LEASE_NAME,
            self.lease_owner,
            float(ttl_seconds),
            now=now,
        ):
            self.app.metrics.inc("lares_worker_tick_skipped_total")
            return TickOutcome(
                ran=False,
                owner=self.lease_owner,
                holder=self.app.repo.lease_holder(TICK_LEASE_NAME, now=now),
            )
        try:
            return TickOutcome(
                ran=True,
                owner=self.lease_owner,
                result=self.tick(now=now),
            )
        finally:
            self.app.repo.release_lease(
                TICK_LEASE_NAME, self.lease_owner, now=now
            )

    def run_forever(
        self,
        interval: float = 300.0,
        *,
        lease_ttl: Optional[float] = None,
        on_skip: Optional[Callable[[TickOutcome], None]] = None,
        stop: Optional[Callable[[], bool]] = None,
    ) -> None:
        ttl = float(interval) * 2 if lease_ttl is None else float(lease_ttl)
        while stop is None or not stop():
            outcome = self.tick_leased(ttl_seconds=ttl)
            if not outcome.ran and on_skip is not None:
                on_skip(outcome)
            time.sleep(max(1.0, float(interval)))
