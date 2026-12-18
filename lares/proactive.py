"""Proactive companion policy: utility, quiet hours, budgets, and fatigue.

A character that messages first is only pleasant if it understands the cost of
interrupting. The policy is deliberately boring: a utility score, quiet hours,
a daily cap, a minimum gap, an opt-in switch, and a fatigue score that grows
with every send and decays while the character stays quiet.

Everything here is pure and deterministic: the caller passes ``now`` and a
:class:`FatigueState`, so the policy can be replayed in tests with a fixed
clock. Nothing reads the wall clock and nothing needs a background job.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence

from .dependency import review as review_dependency

DEFAULT_WEIGHTS = (1.0, 1.0, 1.5, 0.5)

#: Utility coefficients for the relationship dimensions (both in [0, 1]).
RELATIONSHIP_TRUST_WEIGHT = 0.5
RELATIONSHIP_TENSION_WEIGHT = 1.0

#: Per-relationship threshold adjustment: a trusted pair is easier to reach,
#: a tense pair needs a stronger reason. Both dimensions are bounded [0, 1],
#: so the adjustment stays inside [-0.05, +0.15] around the caller's base
#: threshold instead of stacking unbounded penalties.
RELATIONSHIP_THRESHOLD_TRUST_DISCOUNT = 0.05
RELATIONSHIP_THRESHOLD_TENSION_PREMIUM = 0.15

#: Fatigue added by one proactive send, before decay.
DEFAULT_FATIGUE_INCREMENT = 0.25

#: Fatigue at or above this stops proactive sends.
DEFAULT_FATIGUE_THRESHOLD = 0.8

#: Half-life of the fatigue score, in seconds (12 hours).
FATIGUE_HALF_LIFE = 12 * 3600.0


@dataclass
class Candidate:
    """A message the character could send."""

    kind: str
    relationship_gain: float
    event_value: float
    interruption_cost: float
    cost: float
    scheduled_at: float
    #: Outbound copy, when the scheduler has already drafted it. An empty
    #: string means the candidate carries no text and the guard cannot judge
    #: it; the send path still has to screen the final text before delivery.
    copy: str = ""
    #: Decayed relationship posture supplied by the service (never the request).
    trust: float = 0.0
    tension: float = 0.0


def relationship_utility(candidate: Candidate) -> float:
    """Contribution of decayed trust and tension to one candidate's utility."""

    return (
        RELATIONSHIP_TRUST_WEIGHT * _clamp(candidate.trust)
        - RELATIONSHIP_TENSION_WEIGHT * _clamp(candidate.tension)
    )


def relationship_threshold(
    base: float = 0.0, *, trust: float = 0.0, tension: float = 0.0
) -> float:
    """Effective utility floor for one relationship at its decayed posture.

    The caller's base threshold (including an explicit per-decision override)
    is preserved at neutral and shifted by at most ``-0.05`` for trust and
    ``+0.15`` for tension. Out-of-range dimensions are clamped, so a corrupt
    relationship row cannot move the floor arbitrarily.
    """

    adjustment = (
        -RELATIONSHIP_THRESHOLD_TRUST_DISCOUNT * _clamp(trust)
        + RELATIONSHIP_THRESHOLD_TENSION_PREMIUM * _clamp(tension)
    )
    return round(float(base) + adjustment, 6)


def utility(candidate: Candidate, weights: Sequence[float] = DEFAULT_WEIGHTS) -> float:
    """Score a candidate. Higher is better."""

    w_gain, w_event, w_interrupt, w_cost = weights
    return (
        w_gain * candidate.relationship_gain
        + w_event * candidate.event_value
        - w_interrupt * candidate.interruption_cost
        - w_cost * candidate.cost
        + relationship_utility(candidate)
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


def _clamp(score: float) -> float:
    return min(1.0, max(0.0, score))


@dataclass
class FatigueState:
    """How tired of being interrupted the user is, and when we last measured."""

    score: float
    updated_at: float


def decay(state: FatigueState, now: float) -> float:
    """Return the fatigue score carried forward to ``now``.

    The score halves every :data:`FATIGUE_HALF_LIFE` seconds of quiet. The
    function is pure, so the same ``(state, now)`` always gives the same value,
    and it is monotone in ``now``: later is never more fatigued.
    """

    base = _clamp(state.score)
    if now <= state.updated_at:
        return base
    elapsed = now - state.updated_at
    return _clamp(base * 0.5 ** (elapsed / FATIGUE_HALF_LIFE))


def fatigue_after_send(
    state: FatigueState,
    now: float,
    increment: float = DEFAULT_FATIGUE_INCREMENT,
) -> FatigueState:
    """Return the fatigue state after sending one proactive message at ``now``."""

    return FatigueState(score=_clamp(decay(state, now) + increment), updated_at=now)


@dataclass
class Decision:
    """Why one candidate was or was not selected, in enough detail to debug it."""

    reason: str
    utility: float
    fatigue: float
    mute_until: Optional[float]
    snooze_until: Optional[float]
    quiet: bool
    candidate_kind: Optional[str]
    candidate: Optional[Candidate] = None


def decide(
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
    fatigue: Optional[FatigueState] = None,
    fatigue_threshold: float = DEFAULT_FATIGUE_THRESHOLD,
    mute_until: Optional[float] = None,
    snooze_until: Optional[float] = None,
) -> List[Decision]:
    """Explain the proactive policy decision for every candidate.

    The gates are checked in a fixed order, and the first one that fires names
    the decision: ``opt_out``, ``muted``, ``snoozed``, ``quiet_hours``,
    ``budget``, ``gap``, ``fatigued``, ``threshold``, ``dependency``, then
    ``selected``.

    Mute and snooze windows that have already elapsed are treated as unset, so
    no cleanup job is needed to end them.
    """

    active_mute = mute_until if mute_until is not None and now < mute_until else None
    active_snooze = snooze_until if snooze_until is not None and now < snooze_until else None
    quiet_now = in_quiet_hours(now, quiet[0], quiet[1], tz_offset_hours)
    fatigue_score = decay(fatigue, now) if fatigue is not None else 0.0
    remaining = max(0, max_per_day - sent_today)

    ranked = sorted(candidates, key=lambda candidate: utility(candidate, weights), reverse=True)
    decisions: List[Decision] = []
    for candidate in ranked:
        score = utility(candidate, weights)
        reason = "selected"
        if not opt_in:
            reason = "opt_out"
        elif active_mute is not None:
            reason = "muted"
        elif active_snooze is not None:
            reason = "snoozed"
        elif quiet_now:
            reason = "quiet_hours"
        elif remaining <= 0:
            reason = "budget"
        elif last_sent_at is not None and now - last_sent_at < min_gap:
            reason = "gap"
        elif fatigue_score >= fatigue_threshold:
            reason = "fatigued"
        elif score <= threshold:
            reason = "threshold"
        elif candidate.copy and not review_dependency(candidate.copy).allowed:
            reason = "dependency"
        else:
            remaining -= 1
        decisions.append(
            Decision(
                reason=reason,
                utility=score,
                fatigue=fatigue_score,
                mute_until=active_mute,
                snooze_until=active_snooze,
                quiet=quiet_now,
                candidate_kind=candidate.kind,
                candidate=candidate if reason == "selected" else None,
            )
        )
    return decisions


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
    fatigue: Optional[FatigueState] = None,
    fatigue_threshold: float = DEFAULT_FATIGUE_THRESHOLD,
    mute_until: Optional[float] = None,
    snooze_until: Optional[float] = None,
) -> List[Candidate]:
    """Select the messages worth sending right now."""

    decisions = decide(
        candidates,
        now,
        weights=weights,
        max_per_day=max_per_day,
        sent_today=sent_today,
        min_gap=min_gap,
        last_sent_at=last_sent_at,
        quiet=quiet,
        tz_offset_hours=tz_offset_hours,
        opt_in=opt_in,
        threshold=threshold,
        fatigue=fatigue,
        fatigue_threshold=fatigue_threshold,
        mute_until=mute_until,
        snooze_until=snooze_until,
    )
    return [
        decision.candidate
        for decision in decisions
        if decision.reason == "selected" and decision.candidate is not None
    ]

