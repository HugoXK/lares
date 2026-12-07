"""Persistent Lar runtime: mood, energy, affinity, and life events.

The runtime is the smallest proof that a character can keep a state between
turns. It is deterministic when given a seeded ``random.Random``.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import List, Optional


def _clamp(value: float) -> float:
    return max(0.0, min(1.0, value))


@dataclass
class LarState:
    """The durable state of one character."""

    lar_id: str
    mood: float = 0.6
    energy: float = 0.7
    affinity: float = 0.1
    last_interaction_at: float = 0.0
    last_tick_at: float = 0.0
    pending: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "lar_id": self.lar_id,
            "mood": self.mood,
            "energy": self.energy,
            "affinity": self.affinity,
            "last_interaction_at": self.last_interaction_at,
            "last_tick_at": self.last_tick_at,
            "pending": list(self.pending),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "LarState":
        return cls(
            lar_id=str(data["lar_id"]),
            mood=float(data.get("mood", 0.6)),
            energy=float(data.get("energy", 0.7)),
            affinity=float(data.get("affinity", 0.1)),
            last_interaction_at=float(data.get("last_interaction_at", 0.0)),
            last_tick_at=float(data.get("last_tick_at", 0.0)),
            pending=list(data.get("pending") or []),
        )


def tick(
    state: LarState,
    now: float,
    *,
    hours: float = 1.0,
    rng: Optional[random.Random] = None,
) -> LarState:
    """Advance the character's life by ``hours``.

    Energy drifts down with time and recovers with good mood. Mood wanders
    slowly. Affinity decays unless the user interacts. A character with energy
    may generate a low-frequency life event for a later proactive message.
    """

    rng = rng or random.Random(0)
    dt = max(0.0, hours)

    state.energy = _clamp(
        state.energy - 0.03 * dt + (0.05 * dt if state.mood > 0.6 else 0.0)
    )
    state.mood = _clamp(state.mood + rng.uniform(-0.02, 0.02) * dt)
    state.affinity = _clamp(state.affinity - 0.001 * dt)
    state.last_tick_at = now

    if state.energy > 0.6 and rng.random() < min(0.9, 0.05 * dt):
        state.pending.append(f"life-event:{int(now)}")

    return state


def interact(
    state: LarState,
    now: float,
    *,
    sentiment: float = 0.0,
) -> LarState:
    """Record an interaction. ``sentiment`` is in ``[-1, 1]``."""

    signal = max(-1.0, min(1.0, sentiment))
    state.affinity = _clamp(state.affinity + 0.01 + 0.02 * signal)
    state.mood = _clamp(state.mood + 0.02 * signal)
    state.energy = _clamp(state.energy + 0.01)
    state.last_interaction_at = now
    if state.pending:
        state.pending.pop(0)
    return state
