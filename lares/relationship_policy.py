"""Deterministic relationship transitions (#29).

Maps event type + state + history + clock to a bounded delta with turn dedupe,
same-type minimum interval, daily diminishing returns on benefits only, and one
partial repair after harm inside ``repair_window``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, Mapping, Optional

RELATIONSHIP_POLICY_VERSION = "relationship-transition/1"
DAY_SECONDS = 86400.0
MIN_TRANSITION_INTERVAL = 300.0
REPAIR_WINDOW_SECONDS = 24 * 3600.0
DIMINISHING_FLOOR = 0.125
REPAIR_TRIGGERS = frozenset({"conflict", "promise_broken", "boundary_violation"})

#: Base deltas per event type; every dimension is clamped by the repository.
TRANSITION_DELTAS: Dict[str, Dict[str, float]] = {
    "promise_kept": {"trust": 0.05, "tension": -0.02},
    "promise_broken": {"trust": -0.12, "tension": 0.10},
    "vulnerability": {"intimacy": 0.06, "trust": 0.02},
    "conflict": {"trust": -0.06, "tension": 0.15},
    "repair": {"trust": 0.10, "tension": -0.25},
    "boundary_violation": {"trust": -0.15, "intimacy": -0.05, "tension": 0.20},
    "milestone": {"trust": 0.04, "intimacy": 0.05},
}


@dataclass(frozen=True)
class Transition:
    """One deterministic policy outcome, applied or skipped."""

    event_type: str
    delta: Dict[str, float] = field(default_factory=dict)
    applied: bool = False
    reason: str = "applied"
    multiplier: float = 1.0

    def decision_scores(self) -> Dict[str, float]:
        return {"multiplier": float(self.multiplier)} | {f"delta_{key}": float(value) for key, value in sorted(self.delta.items())}


def _beneficial(dimension: str, value: float) -> bool:
    return value < 0.0 if dimension == "tension" else value > 0.0


def _at(event: Mapping[str, Any]) -> float:
    return float(event.get("created_at") or 0.0)


def _repair_ready(events: list, now: float, repair_window: float) -> bool:
    recent = [index for index, event in enumerate(events)
              if event.get("type") in REPAIR_TRIGGERS and _at(event) <= now]
    if not recent:
        return False
    latest = recent[-1]
    age = now - _at(events[latest])
    if age < 0.0 or age > repair_window:
        return False
    return not any(event.get("type") == "repair" and _at(event) <= now
                   for event in events[latest + 1:])


def plan_transition(
    event_type: str,
    state: Mapping[str, Any],
    events: Iterable[Mapping[str, Any]],
    *,
    now: float,
    source_turn: int,
    conversation_id: Optional[str] = None,
    min_interval: float = MIN_TRANSITION_INTERVAL,
    repair_window: float = REPAIR_WINDOW_SECONDS,
    day_seconds: float = DAY_SECONDS,
) -> Transition:
    """Compute the deterministic transition for one event, or why it is skipped."""

    base = TRANSITION_DELTAS.get(event_type)
    if base is None:
        raise ValueError(f"unknown relationship event type: {event_type}")
    ordered = sorted((dict(event) for event in events),
                     key=lambda event: (_at(event), str(event.get("id") or "")))
    for prior in ordered:
        # A reset event uses the sentinel source_turn=0/conversation_id=None
        # for replay bookkeeping; it must not shadow a real turn-zero event.
        if (prior.get("type") != "reset"
                and int(prior.get("source_turn", -1)) == source_turn
                and prior.get("conversation_id") == conversation_id):
            return Transition(event_type, {}, False, "duplicate", 0.0)
    if event_type == "repair":
        tension = float((state or {}).get("tension") or 0.0)
        if tension <= 0.0 or not _repair_ready(ordered, float(now), float(repair_window)):
            return Transition(event_type, {}, False, "repair_not_applicable", 0.0)
    last_same = max((_at(prior) for prior in ordered
                     if prior.get("type") == event_type and _at(prior) <= float(now)),
                    default=None)
    if last_same is not None and float(now) - last_same < float(min_interval):
        return Transition(event_type, {}, False, "min_interval", 0.0)
    prior_today = sum(
        1 for prior in ordered if prior.get("type") == event_type
        and float(now) - float(day_seconds) <= _at(prior) <= float(now))
    multiplier = max(DIMINISHING_FLOOR, 0.5 ** prior_today)
    delta = {
        dimension: round(amount * multiplier if _beneficial(dimension, amount) else amount, 6)
        for dimension, amount in base.items()}
    return Transition(event_type, delta, True, "applied", round(multiplier, 6))
