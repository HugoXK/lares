"""Proactive companion policy: utility, quiet hours, and budgets.

A character that messages first is only pleasant if it understands the cost of
interrupting. The policy is deliberately boring: a utility score, quiet hours,
a daily cap, a minimum gap, and an opt-in switch.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence

DEFAULT_WEIGHTS = (1.0, 1.0, 1.5, 0.5)


@dataclass
class Candidate:
    """A message the character could send."""

    kind: str
    relationship_gain: float
    event_value: float
    interruption_cost: float
    cost: float
    scheduled_at: float


def utility(candidate: Candidate, weights: Sequence[float] = DEFAULT_WEIGHTS) -> float:
    """Score a candidate. Higher is better."""

    w_gain, w_event, w_interrupt, w_cost = weights
    return (
        w_gain * candidate.relationship_gain
        + w_event * candidate.event_value
        - w_interrupt * candidate.interruption_cost
        - w_cost * candidate.cost
    )


def in_quiet_hours(
    timestamp: float,
    start_hour: int = 22,
    end_hour: int = 8,
    tz_offset_hours: float = 0.0,
) -> bool:
    """Return whether ``timestamp`` falls inside a local quiet window."""

    hour = ((timestamp / 3600.0) + tz_offset_hours) % 24.0
    start = start_hour % 24
    end = end_hour % 24
    if start == end:
        return False
    if start < end:
        return start <= hour < end
    return hour >= start or hour < end


def select(
    candidates: Iterable[Candidate],
    now: float,
    *,
    weights: Sequence[float] = DEFAULT_WEIGHTS,
    max_per_day: int = 2,
    sent_today: int = 0,
    min_gap: float = 4 * 3600,
    last_sent_at: Optional[float] = None,
    quiet: Sequence[int] = (22, 8),
    tz_offset_hours: float = 0.0,
    opt_in: bool = True,
    threshold: float = 0.0,
) -> List[Candidate]:
    """Select the messages worth sending right now."""

    if not opt_in or sent_today >= max_per_day:
        return []
    if in_quiet_hours(now, quiet[0], quiet[1], tz_offset_hours):
        return []
    if last_sent_at is not None and now - last_sent_at < min_gap:
        return []

    remaining = max(0, max_per_day - sent_today)
    ranked = sorted(candidates, key=lambda candidate: utility(candidate, weights), reverse=True)

    selected: List[Candidate] = []
    for candidate in ranked:
        if utility(candidate, weights) <= threshold:
            continue
        selected.append(candidate)
        if len(selected) >= remaining:
            break
    return selected
