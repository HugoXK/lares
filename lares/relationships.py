"""Read models for the three-dimension relationship state (#29).

The store keeps relationship events with a JSON ``delta_json`` column and a
deterministic decay view. Every read-facing surface should decode that column
once, report the decayed dimensions for an explicit clock, and cap the recent
event window without hiding how many events exist.
"""

from __future__ import annotations

import json
import math
import time
from typing import Any, Dict, List

from .repository import RELATIONSHIP_DIMENSIONS

#: Default and maximum number of recent events returned by a read model.
DEFAULT_EVENT_LIMIT = 20
MAX_EVENT_LIMIT = 200


class RelationshipQueryError(ValueError):
    """A caller-supplied relationship read parameter is out of range."""


def check_event_limit(limit: Any) -> int:
    """Validate the recent-event window; bad input is a loud error."""

    try:
        value = int(limit)
    except (TypeError, ValueError):
        raise RelationshipQueryError("limit must be an integer")
    if value < 0 or value > MAX_EVENT_LIMIT:
        raise RelationshipQueryError(
            f"limit must be between 0 and {MAX_EVENT_LIMIT}"
        )
    return value


def event_view(event: Dict[str, Any]) -> Dict[str, Any]:
    """Decode one stored event into the stable read shape.

    ``delta_json`` is the storage column, not an API field: exporting it
    verbatim nests one JSON document inside another. Invalid JSON degrades to
    an empty delta rather than breaking the whole relationship read.
    """

    raw = event.get("delta_json")
    if isinstance(raw, str):
        try:
            delta = json.loads(raw)
        except ValueError:
            delta = {}
    elif isinstance(raw, dict):
        delta = raw
    else:
        delta = {}
    if not isinstance(delta, dict):
        delta = {}
    return {
        "id": event.get("id"),
        "type": event.get("type"),
        "delta": delta,
        "source_turn": event.get("source_turn"),
        "conversation_id": event.get("conversation_id"),
        "created_at": event.get("created_at"),
    }


def _neutral_state(character_id: str, user_id: str) -> Dict[str, Any]:
    state: Dict[str, Any] = {
        "character_id": character_id,
        "user_id": user_id,
        "affinity": 0.0,
        "level": 0,
        "interactions": 0,
        "last_interaction_at": None,
        "updated_at": None,
    }
    for dimension in RELATIONSHIP_DIMENSIONS:
        state[dimension] = 0.0
    return state


def relationship_view(
    repository: Any,
    character_id: str,
    user_id: str,
    *,
    now: float,
    limit: int = DEFAULT_EVENT_LIMIT,
) -> Dict[str, Any]:
    """Return stored state, decayed dimensions, and the recent event window.

    Reads do not write: a missing relationship reports neutral state with
    ``events_total == 0``. The newest ``limit`` events are returned in
    chronological order; ``events_total`` always counts the full log so a
    capped window is never mistaken for the whole history.
    """

    window = check_event_limit(limit)
    stored = repository.get_relationship(character_id, user_id)
    state = dict(stored) if stored else _neutral_state(character_id, user_id)
    decayed = repository.decayed_relationship(character_id, user_id, now)
    events: List[Dict[str, Any]] = repository.list_relationship_events(
        character_id, user_id
    )
    recent = [event_view(event) for event in events[-window:]] if window else []
    return {
        **state,
        "as_of": float(now),
        "decayed": {
            dimension: float(decayed[dimension])
            for dimension in RELATIONSHIP_DIMENSIONS
        },
        "events": recent,
        "events_total": len(events),
        "event_limit": window,
    }


def _stamp(value: Any) -> str:
    try:
        return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(float(value)))
    except (TypeError, ValueError, OverflowError, OSError):
        return "-"


def _delta_text(delta: Dict[str, Any]) -> str:
    parts: List[str] = []
    for key in sorted(delta):
        value = delta[key]
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            if math.isfinite(float(value)):
                parts.append(f"{key}={float(value):+.3f}")
                continue
        parts.append(f"{key}={value}")
    return " ".join(parts)


def format_relationship(view: Dict[str, Any]) -> str:
    """Render a read model for operators as state plus readable history."""

    decayed = view["decayed"]
    lines = [
        f"character: {view['character_id']}",
        f"user: {view['user_id']}",
        "state: trust={:.3f} intimacy={:.3f} tension={:.3f}".format(
            view["trust"], view["intimacy"], view["tension"]
        ),
        "decayed: trust={:.3f} intimacy={:.3f} tension={:.3f}".format(
            decayed["trust"], decayed["intimacy"], decayed["tension"]
        ),
        "affinity: {:.3f}  level: {}  interactions: {}".format(
            float(view["affinity"]), view["level"], view["interactions"]
        ),
        "as_of: {}".format(_stamp(view["as_of"])),
    ]
    recent = view["events"]
    lines.append(
        "events: {} shown of {} (limit {})".format(
            len(recent), view["events_total"], view["event_limit"]
        )
    )
    for event in recent:
        delta = _delta_text(event["delta"])
        line = "  {}  {}  turn={}".format(
            _stamp(event["created_at"]), event["type"], event["source_turn"]
        )
        if event.get("conversation_id"):
            line += "  conversation={}".format(event["conversation_id"])
        if delta:
            line += "  " + delta
        lines.append(line)
    return "\n".join(lines)


def as_json(view: Dict[str, Any]) -> str:
    """Stable JSON serialisation shared by CLI output and tests."""

    return json.dumps(view, ensure_ascii=False, sort_keys=True)
