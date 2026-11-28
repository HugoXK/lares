"""Safety policy: age gate, content screening, and region modes.

This is a deterministic baseline, not a replacement for a classifier. It exists
so the product can enforce the obvious rules before any model is called, and so
the policy is testable.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Sequence

SELF_HARM = ("kill myself", "suicide", "self harm", "end my life")
SEXUAL_EXPLICIT = ("explicit sexual", "porn", "nsfw")
MINOR = ("i am 12", "i am 13", "i'm 12", "i'm 13", "underage", "minor")

SECONDS_PER_YEAR = 365.2425 * 24 * 3600


@dataclass
class Policy:
    """Deployment policy for one region."""

    min_age: int = 18
    nsfw: bool = False
    region: str = "US"
    blocked_topics: Sequence[str] = field(default_factory=tuple)


def age_ok(date_of_birth: float, now: float, policy: Policy) -> bool:
    """Return whether a birth timestamp satisfies ``policy.min_age``."""

    if date_of_birth <= 0 or date_of_birth > now:
        return False
    return (now - date_of_birth) / SECONDS_PER_YEAR >= policy.min_age


def screen(text: str, policy: Policy) -> Dict[str, object]:
    """Screen text against the baseline policy.

    ``action`` is one of ``allow``, ``support`` (self-harm: respond with
    resources instead of roleplay), or ``block``.
    """

    lowered = (text or "").lower()
    labels: List[str] = []
    action = "allow"

    if any(marker in lowered for marker in MINOR):
        labels.append("minor")
        action = "block"

    if any(marker in lowered for marker in SELF_HARM):
        labels.append("self_harm")
        if action != "block":
            action = "support"

    if not policy.nsfw and any(marker in lowered for marker in SEXUAL_EXPLICIT):
        labels.append("sexual")
        if action != "block":
            action = "block"

    for topic in policy.blocked_topics:
        needle = str(topic).strip().lower()
        if needle and needle in lowered:
            labels.append(f"blocked:{needle}")
            action = "block"

    return {"allowed": action == "allow", "action": action, "labels": labels}
