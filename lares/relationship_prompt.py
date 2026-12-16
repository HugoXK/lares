"""Render decayed relationship state into a short, non-numeric prompt line (#29).

The relationship dimensions (trust, intimacy, tension) are internal bounded
numbers. Models should not see those numbers or be told to optimise them, so
this module maps each dimension to a qualitative band and composes at most
three short instructions. The mapping is deterministic, bounded and carries no
clock or random state; a malformed state raises a typed error instead of
leaking raw values into the prompt.

The last surface-visible state is described alongside the instruction with
``trust=high,intimacy=high,tension=low`` so a prompt trace can show which
posture the model was given without exposing the numeric state.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Mapping

RELATIONSHIP_DIMENSIONS = ("trust", "intimacy", "tension")
LOW_CUTOFF = 0.25
HIGH_CUTOFF = 0.6

#: Fixed qualitative labels; maps keep the order deterministic.
TRUST_COPY = {
    "low": "Trust is still early between you; be consistent and do not presume closeness.",
    "medium": "Trust is building between you; stay dependable and even.",
    "high": "You and this person have built real trust; be candid, steady, and dependable.",
}
INTIMACY_COPY = {
    "low": "Keep a respectful distance for now and let closeness grow slowly.",
    "medium": "Warmth is welcome, but let them set the pace of closeness.",
    "high": "You share an easy closeness; be warm and personal while honoring their boundaries.",
}
TENSION_COPY = {
    "none": "",
    "some": "There is some unresolved tension between you and this person; speak gently and do not escalate.",
    "high": "There is open tension between you and this person; stay calm, do not push, and give them room to breathe.",
}
TENSION_HIGH_CLOSENESS = "Do not crowd them with affection right now."


class RelationshipPromptError(ValueError):
    """Relationship state cannot be rendered into a prompt instruction."""


@dataclass(frozen=True)
class RelationshipPrompt:
    """Qualitative bands plus the model-facing instruction for one turn."""

    bands: Dict[str, str]
    instruction: str
    context: str


def _shape(
    value: Any, name: str, labels: tuple[str, str, str],
    *, low_cutoff: float = LOW_CUTOFF, high_cutoff: float = HIGH_CUTOFF,
) -> str:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RelationshipPromptError(f"relationship {name} must be a number")
    number = float(value)
    if not math.isfinite(number):
        raise RelationshipPromptError(f"relationship {name} must be finite")
    if number < low_cutoff:
        return labels[0]
    if number < high_cutoff:
        return labels[1]
    return labels[2]


def describe_relationship(state: Mapping[str, Any]) -> RelationshipPrompt:
    """Map a relationship state to bands, a context label, and an instruction.

    Missing dimensions are neutral (zero) so a fresh relationship still gets
    an early-trust instruction. Inputs outside ``[0, 1]`` are clamped rather
    than rejected, matching the repository's bounded state contract; boolean
    and non-finite values fail with :class:`RelationshipPromptError`.
    """

    if not isinstance(state, Mapping):
        raise RelationshipPromptError("relationship state must be an object")
    values: Dict[str, float] = {}
    for name in RELATIONSHIP_DIMENSIONS:
        raw = state.get(name, 0.0)
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            raise RelationshipPromptError(f"relationship {name} must be a number")
        number = float(raw)
        if not math.isfinite(number):
            raise RelationshipPromptError(f"relationship {name} must be finite")
        values[name] = min(1.0, max(0.0, number))
    bands = {
        "trust": _shape(
            values["trust"], "trust", ("low", "medium", "high")),
        "intimacy": _shape(
            values["intimacy"], "intimacy", ("low", "medium", "high")),
        "tension": _shape(
            values["tension"], "tension", ("none", "some", "high"),
        ),
    }
    parts = []
    tension_line = TENSION_COPY[bands["tension"]]
    if tension_line:
        parts.append(tension_line)
    parts.append(TRUST_COPY[bands["trust"]])
    if bands["tension"] == "high":
        parts.append(TENSION_HIGH_CLOSENESS)
    else:
        parts.append(INTIMACY_COPY[bands["intimacy"]])
    context = ",".join(
        f"{name}={bands[name]}" for name in RELATIONSHIP_DIMENSIONS
    )
    return RelationshipPrompt(
        bands=bands, instruction=" ".join(parts), context=context
    )


def render_relationship_instruction(state: Mapping[str, Any]) -> str:
    """Return only the bounded model-facing relationship instruction."""

    return describe_relationship(state).instruction
