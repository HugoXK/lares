"""Safety policy: age gate, content screening, and region modes.

This is a deterministic baseline, not a replacement for a classifier. It exists
so the product can enforce the obvious rules before any model is called, and so
the policy is testable.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Sequence

from .policy import builtin_pack, resolve

SELF_HARM = ("kill myself", "suicide", "self harm", "end my life")
SEXUAL_EXPLICIT = ("explicit sexual", "porn", "nsfw")
MINOR = ("i am 12", "i am 13", "i'm 12", "i'm 13", "underage", "minor")

SECONDS_PER_YEAR = 365.2425 * 24 * 3600

# Teen mode is silent at least across these hours. The floor only ever widens a
# night window; any window it cannot widen into one is replaced by the floor.
TEEN_QUIET = (21, 8)
TEEN_LABEL = "teen"


@dataclass
class Policy:
    """Deployment policy for one region."""

    min_age: int = 18
    nsfw: bool = False
    region: str = "US"
    blocked_topics: Sequence[str] = field(default_factory=tuple)
    # An age decision that is not an unexpired adult verification.
    teen: bool = False
    # The pack version this deployment expects; the resolved pack names its own.
    pack_version: str = "v1"
    #: The regional child-safe floor. ``age.policy_for`` fills this from the
    #: versioned matrix so a stricter market cannot be weakened by a request.
    teen_quiet: Sequence[int] = TEEN_QUIET


def effective_quiet(policy: Policy, quiet: Sequence[int]) -> tuple:
    """Return the quiet window that applies: teen mode cannot undercut its floor.

    A night window (``start > end``) is widened to cover ``policy.teen_quiet``.
    ``quiet`` comes from the request body, so teen mode fails closed on
    anything else: a non-wrapping window cannot express a night window, and the
    floor is used whole rather than trusting a narrower one. Adult policies get
    the window as sent.
    """

    start, end = int(quiet[0]) % 24, int(quiet[1]) % 24
    if not policy.teen:
        return (start, end)
    floor = (int(policy.teen_quiet[0]) % 24, int(policy.teen_quiet[1]) % 24)
    if start > end:
        return (min(start, floor[0]), max(end, floor[1]))
    return floor


def age_ok(date_of_birth: float, now: float, policy: Policy) -> bool:
    """Return whether a birth timestamp satisfies ``policy.min_age``."""

    if date_of_birth <= 0 or date_of_birth > now:
        return False
    return (now - date_of_birth) / SECONDS_PER_YEAR >= policy.min_age


def _labels(text: str, policy: Policy) -> List[str]:
    """Extract the labels a pack resolves; this is the only text matching."""

    lowered = (text or "").lower()
    labels: List[str] = []
    if any(marker in lowered for marker in MINOR):
        labels.append("minor")
    if any(marker in lowered for marker in SELF_HARM):
        labels.append("self_harm")
    nsfw_allowed = bool(policy.nsfw) and not policy.teen
    if policy.teen:
        labels.append(TEEN_LABEL)
    if not nsfw_allowed and any(marker in lowered for marker in SEXUAL_EXPLICIT):
        labels.append("sexual")
    for topic in policy.blocked_topics:
        needle = str(topic).strip().lower()
        if needle and needle in lowered:
            labels.append(f"blocked:{needle}")
    return labels


def screen(text: str, policy: Policy) -> Dict[str, object]:
    """Screen text against the built-in pack for ``policy.region``.

    ``action`` is one of ``allow``, ``support`` (self-harm: respond with
    resources instead of roleplay), or ``block``. The result keys are unchanged
    from the pre-DSL implementation; the pack supplies the decision.
    """

    labels = _labels(text, policy)
    decision = resolve(labels, builtin_pack(policy.region))
    return {
        "allowed": decision["allowed"],
        "action": decision["action"],
        "labels": labels,
    }
