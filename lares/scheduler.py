"""Reference proactive scheduler.

The scheduler scans conversations, finds ones that have been idle long enough,
builds a `check_in` candidate, and records the decision through the normal
proactive policy. Delivery (push/websocket) is a separate adapter.
"""

from __future__ import annotations

import hashlib
import os
import socket
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from datetime import time as wall_time
from typing import Callable, Optional, Sequence
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError, available_timezones

from .proactive import Candidate
from .service import App

# One name for the whole loop, so every process of this command contends for
# the same row. It names the schedule, never a subject: the lease table is
# process bookkeeping only, which is the premise of its DSAR exemption (#509).
TICK_LEASE_NAME = "worker.tick"

# Deterministic anti-herd jitter inside the first five minutes of a window.
JITTER_SPAN_SECONDS = 300.0


class UnknownTimezone(ValueError):
    """An IANA name this process cannot resolve and does not have to guess."""


def resolve_timezone(name: Optional[str]) -> tuple[Optional[ZoneInfo], str]:
    """Resolve an IANA name, or report that only the legacy offset is available.

    ``available_timezones()`` is the authority when the platform ships tzdata.
    A host with none cannot validate any name, so it falls back to the fixed
    offset instead of rejecting every zone, and the result says so.
    """

    text = str(name or "").strip()
    if not text:
        return None, "offset"
    try:
        known = available_timezones()
    except Exception:
        known = set()
    if known and text not in known:
        raise UnknownTimezone(f"unknown timezone: {text}")
    try:
        return ZoneInfo(text), "iana"
    except ZoneInfoNotFoundError:
        if not known:
            return None, "offset-fallback"
        raise UnknownTimezone(f"unknown timezone: {text}")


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
    decisions: int = 0
    now: float = 0.0
    timezone: Optional[str] = None
    timezone_source: str = "offset"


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
        timezone: Optional[str] = None,
        jitter_seconds: float = JITTER_SPAN_SECONDS,
        lease_owner: Optional[str] = None,
    ) -> None:
        self.app = app
        self.min_idle = max(0.0, float(min_idle))
        self.max_per_day = max(0, int(max_per_day))
        self.quiet = (int(quiet[0]), int(quiet[1]))
        self.tz_offset_hours = float(tz_offset_hours)
        self.timezone_name = str(timezone).strip() if timezone else None
        self.zone, self.timezone_source = resolve_timezone(self.timezone_name)
        self.jitter_seconds = max(0.0, float(jitter_seconds))
        # Opaque by construction (#509, Security): host and pid, so the lease
        # row can never carry a subject id.
        self.lease_owner = lease_owner or process_owner()

    def _offset_hours(self, now: float) -> float:
        """The local UTC offset at ``now``; an IANA zone owns DST here."""

        if self.zone is None:
            return self.tz_offset_hours
        offset = datetime.fromtimestamp(now, tz=self.zone).utcoffset()
        return 0.0 if offset is None else offset.total_seconds() / 3600.0

    @staticmethod
    def _jitter_fraction(conversation_id: str, window_key: str) -> float:
        """A stable fraction in ``[0, 1)`` from the conversation and window."""

        digest = hashlib.sha256(
            f"{conversation_id}:{window_key}".encode("utf-8")
        ).digest()
        return int.from_bytes(digest[:8], "big") / float(1 << 64)

    def _window(self, conversation_id: str, now: float) -> tuple[Optional[str], float]:
        """The allowed local window containing ``now`` and this user's send instant.

        The key is the local window start. Two replicas, and both occurrences of
        a repeated DST hour, land on the same key; a window that has not begun
        yet returns ``(None, 0.0)`` so a tick before the allowed hours sends
        nothing.
        """

        assert self.zone is not None
        local = datetime.fromtimestamp(now, tz=self.zone)
        start_hour, end_hour = self.quiet[0] % 24, self.quiet[1] % 24
        for delta in (-1, 0, 1):
            day = local.date() + timedelta(days=delta)
            if start_hour == end_hour:
                start = datetime.combine(day, wall_time(0), tzinfo=self.zone)
                end = datetime.combine(
                    day + timedelta(days=1), wall_time(0), tzinfo=self.zone
                )
            else:
                quiet_start = datetime.combine(
                    day, wall_time(start_hour), tzinfo=self.zone
                )
                quiet_end = datetime.combine(
                    day, wall_time(end_hour), tzinfo=self.zone
                )
                if quiet_start < quiet_end:
                    start = quiet_end
                    end = datetime.combine(
                        day + timedelta(days=1),
                        wall_time(start_hour),
                        tzinfo=self.zone,
                    )
                else:
                    start, end = quiet_end, quiet_start
            if start <= local < end:
                span = min(self.jitter_seconds, (end - start).total_seconds())
                key = start.isoformat()
                return key, start.timestamp() + span * self._jitter_fraction(
                    conversation_id, key
                )
        return None, 0.0

    @staticmethod
    def _window_marker(conversation_id: str, window_key: str) -> str:
        """The marker id for one conversation's window; stable across restarts.

        The id is derived, not random, because the uniqueness that makes the
        reservation atomic is the primary key: every process, and every retry
        after a crash, computes the same id for the same window (#764).
        """

        digest = hashlib.sha256(
            f"{conversation_id}:{window_key}".encode("utf-8")
        ).hexdigest()
        return "pro_sched_" + digest[:24]

    def _reserve_window(
        self, conversation: dict, window_key: str, now: float
    ) -> bool:
        """Claim this conversation's window before deciding, one statement.

        The old order wrote the marker after ``decide_proactive`` had already
        stored the decision, so a process that died in between re-sent the
        next tick. Reserving first means a crash costs at most one unsent
        window, never a duplicate. ``False`` means another tick already owns
        the window.
        """

        return self.app.repo.reserve_proactive(
            {
                "id": self._window_marker(str(conversation["id"]), window_key),
                "character_id": conversation["character_id"],
                "user_id": conversation["user_id"],
                "kind": "scheduler.tick",
                "payload": {
                    "conversation_id": conversation["id"],
                    "window_key": window_key,
                    "timezone": self.timezone_name,
                },
                "decision": {},
                "created_at": now,
            }
        )

    def tick(self, now: Optional[float] = None) -> SchedulerResult:
        now = self.app.now() if now is None else now
        result = SchedulerResult(
            now=now,
            timezone=self.timezone_name,
            timezone_source=self.timezone_source,
        )
        offset_hours = self._offset_hours(now)

        for conversation in self.app.repo.list_conversations():
            result.scanned += 1
            messages = self.app.repo.list_messages(conversation["id"])
            if not messages:
                continue

            last = max(float(message["created_at"]) for message in messages)
            if now - last < self.min_idle:
                continue
            result.eligible += 1

            window_key = None
            if self.zone is not None:
                window_key, send_at = self._window(str(conversation["id"]), now)
                if window_key is None or now < send_at:
                    continue
                if not self._reserve_window(conversation, window_key, now):
                    continue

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
                        "tz_offset_hours": offset_hours,
                    },
                    "character_id": conversation["character_id"],
                    "user_id": conversation["user_id"],
                },
                now=now,
            )
            if decision["selected"]:
                result.selected += 1
                result.recorded += 1
                result.decisions += 1
            elif window_key is not None:
                # The reservation must not burn a window the policy declined:
                # release it so a later tick in the same window can try again,
                # which is what the pre-reservation code did by retrying.
                self.app.repo.release_proactive(
                    self._window_marker(str(conversation["id"]), window_key)
                )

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
