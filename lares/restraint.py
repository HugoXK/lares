"""Restraint: the cap that makes proactivity safe, and the sends that prove it.

Selection asks which candidate is worth sending; restraint asks whether this
user may be interrupted again today. It is separate from :mod:`lares.proactive`
because the selector is pure and stateless, while restraint reads the sends
already stored for the user and records a verdict for every candidate.

Everything here is deterministic: ``now`` is passed in, quiet hours come from
:func:`lares.proactive.in_quiet_hours` (the one implementation), and a working
ledger makes same-second candidates share one count.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from .proactive import Candidate, in_quiet_hours, utility

SENT = "sent"
SUPPRESSED = "suppressed"
REASONS = ("daily_cap", "type_cap", "quiet_hours", "utility_below_floor")
SECONDS_PER_DAY = 24 * 3600.0


@dataclass(frozen=True)
class Policy:
    """What restraint may do for one decision."""

    daily_cap: int = 3
    type_caps: Mapping[str, int] = field(default_factory=dict)
    utility_floor: float = 0.0
    quiet: Tuple[int, int] = (22, 8)
    tz_offset_hours: float = 0.0


#: A send from before restraint that never recorded its candidate kind.
UNKNOWN_KIND = ""


@dataclass(frozen=True)
class LedgerEntry:
    """One send that already counts against a cap.

    ``kind`` is ``UNKNOWN_KIND`` for a pre-restraint row, which carried only
    ``reason_code``: such a send still consumed the day's budget, and it counts
    against a per-type cap too, because the type it consumed is not recoverable
    and guessing "check_in" would silently let a type cap be exceeded.
    """

    kind: str
    created_at: float


@dataclass(frozen=True)
class Verdict:
    """The outcome for one candidate and, when suppressed, its reason."""

    candidate: Candidate
    outcome: str
    reason: Optional[str] = None

    def as_record(self) -> Dict[str, Any]:
        return {
            "kind": self.candidate.kind,
            "utility": utility(self.candidate),
            "outcome": self.outcome,
            "reason": self.reason,
        }


def day_bounds(now: float, tz_offset_hours: float = 0.0) -> Tuple[float, float]:
    """The local calendar day containing ``now``, as epoch-second bounds.

    ``tz_offset_hours`` is the fixed offset the scheduler already gives quiet
    hours. DST belongs to #36; this is a day boundary, not a tz database.
    """

    offset = float(tz_offset_hours) * 3600.0
    start = ((float(now) + offset) // SECONDS_PER_DAY) * SECONDS_PER_DAY - offset
    return start, start + SECONDS_PER_DAY


def entries_from_rows(
    rows: Iterable[Dict[str, Any]], *, since: float, until: float
) -> List[LedgerEntry]:
    """Flatten stored decision rows into the sends inside the day window.

    New rows carry ``payload.restraint_outcomes``. A row from before restraint
    that composed a message (``reason_code == "sent"``) still counts as one
    send; it has no candidate kind, so it is recorded as ``UNKNOWN_KIND`` and
    counts against every per-type cap rather than being attributed to one that
    may be wrong. A suppressed outcome never consumed budget, so it is not an
    entry.
    """

    entries: List[LedgerEntry] = []
    for row in rows:
        created = float(row.get("created_at") or 0.0)
        if not since <= created < until:
            continue
        payload = row.get("payload") or {}
        outcomes = payload.get("restraint_outcomes")
        if isinstance(outcomes, list) and outcomes:
            for item in outcomes:
                if isinstance(item, dict) and item.get("outcome") == SENT:
                    entries.append(
                        LedgerEntry(str(item.get("kind") or "check_in"), created)
                    )
        elif payload.get("reason_code") == SENT:
            entries.append(
                LedgerEntry(str(payload.get("kind") or UNKNOWN_KIND), created)
            )
    return entries


def allow(
    candidate: Candidate,
    ledger: Sequence[LedgerEntry],
    policy: Policy,
    now: float,
) -> Verdict:
    """Judge one candidate; the first gate that fires names the reason.

    Quiet hours win over utility, then the utility floor, the day cap, and the
    per-type cap. The ledger is filtered to the local day before counting.
    """

    score = utility(candidate)
    if in_quiet_hours(now, policy.quiet[0], policy.quiet[1], policy.tz_offset_hours):
        return Verdict(candidate, SUPPRESSED, "quiet_hours")
    if score <= policy.utility_floor:
        return Verdict(candidate, SUPPRESSED, "utility_below_floor")

    start, until = day_bounds(now, policy.tz_offset_hours)
    sent = [entry for entry in ledger if start <= entry.created_at < until]
    if len(sent) >= max(0, int(policy.daily_cap)):
        return Verdict(candidate, SUPPRESSED, "daily_cap")
    kind_cap = policy.type_caps.get(candidate.kind)
    if kind_cap is not None and (
        sum(
            1
            for entry in sent
            if entry.kind == candidate.kind or entry.kind == UNKNOWN_KIND
        )
        >= max(0, int(kind_cap))
    ):
        return Verdict(candidate, SUPPRESSED, "type_cap")
    return Verdict(candidate, SENT)


def evaluate(
    candidates: Iterable[Candidate],
    ledger: Sequence[LedgerEntry],
    policy: Policy,
    now: float,
) -> List[Verdict]:
    """Rank by utility and judge against one working ledger.

    A send is appended to the working ledger immediately, so a batch of
    same-second candidates cannot all pass a cap of one.
    """

    ranked = sorted(candidates, key=utility, reverse=True)
    working = list(ledger)
    verdicts: List[Verdict] = []
    for candidate in ranked:
        verdict = allow(candidate, working, policy, now)
        verdicts.append(verdict)
        if verdict.outcome == SENT:
            working.append(LedgerEntry(candidate.kind, now))
    return verdicts


def audit(rows: Iterable[Dict[str, Any]], *, user_id: str) -> Dict[str, Any]:
    """Summarise recorded outcomes for one user, grouped by reason."""

    decisions: List[Dict[str, Any]] = []
    counts: Dict[str, int] = {}
    sent = suppressed = 0
    for row in rows:
        if str(row.get("user_id") or "") != user_id:
            continue
        created_at = float(row.get("created_at") or 0.0)
        payload = row.get("payload") or {}
        outcomes = payload.get("restraint_outcomes")
        if isinstance(outcomes, list) and outcomes:
            items = outcomes
        elif payload.get("reason_code") == SENT:
            # Pre-restraint rows carried only reason_code; they still count as
            # a sent candidate, exactly as entries_from_rows() treats them.
            items = [
                {
                    "kind": payload.get("kind"),
                    "utility": payload.get("utility"),
                    "outcome": SENT,
                    "reason": None,
                }
            ]
        else:
            continue
        for item in items:
            if not isinstance(item, dict):
                continue
            outcome = str(item.get("outcome") or "")
            reason = item.get("reason")
            if outcome == SENT:
                sent += 1
            elif outcome == SUPPRESSED:
                suppressed += 1
                key = str(reason or "unknown")
                counts[key] = counts.get(key, 0) + 1
            else:
                continue
            decisions.append(
                {
                    "created_at": created_at,
                    "kind": item.get("kind"),
                    "utility": item.get("utility"),
                    "outcome": outcome,
                    "reason": reason,
                }
            )
    return {
        "user_id": user_id,
        "candidates": sent + suppressed,
        "sent": sent,
        "suppressed": suppressed,
        "reasons": dict(sorted(counts.items())),
        "decisions": decisions,
    }
