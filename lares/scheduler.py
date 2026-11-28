"""Reference proactive scheduler.

The scheduler scans conversations, finds ones that have been idle long enough,
builds a `check_in` candidate, and records the decision through the normal
proactive policy. Delivery (push/websocket) is a separate adapter.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import Callable, Optional, Sequence

from .proactive import Candidate
from .service import App


@dataclass
class SchedulerResult:
    scanned: int = 0
    eligible: int = 0
    selected: int = 0
    recorded: int = 0


class ProactiveScheduler:
    def __init__(
        self,
        app: App,
        *,
        min_idle: float = 24 * 3600,
        max_per_day: int = 1,
        quiet: Sequence[int] = (22, 8),
        tz_offset_hours: float = 0.0,
    ) -> None:
        self.app = app
        self.min_idle = max(0.0, float(min_idle))
        self.max_per_day = max(0, int(max_per_day))
        self.quiet = (int(quiet[0]), int(quiet[1]))
        self.tz_offset_hours = float(tz_offset_hours)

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

    def run_forever(
        self,
        interval: float = 300.0,
        *,
        stop: Optional[Callable[[], bool]] = None,
    ) -> None:
        while stop is None or not stop():
            self.tick()
            time.sleep(max(1.0, float(interval)))
