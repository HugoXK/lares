"""Operator audit of one relationship: event log, state curve, decay (#29)."""

from __future__ import annotations

import json
import math
import time
from typing import Any, Dict, List

from .repository import RELATIONSHIP_DIMENSIONS

DEFAULT_AUDIT_LIMIT = 200
MAX_AUDIT_LIMIT = 5000

class RelationshipAuditError(ValueError):
    """A caller-supplied relationship audit parameter is invalid."""

def _finite(value: Any, name: str) -> float:
    try:
        number = float(value)
        if not math.isfinite(number):
            raise ValueError
    except (TypeError, ValueError):
        raise RelationshipAuditError(f"{name} must be a finite number")
    return number

def _check_limit(limit: Any) -> int:
    if isinstance(limit, bool) or not isinstance(limit, int):
        raise RelationshipAuditError("limit must be an integer")
    if not 0 <= limit <= MAX_AUDIT_LIMIT:
        raise RelationshipAuditError(f"limit must be between 0 and {MAX_AUDIT_LIMIT}")
    return limit

def _delta(event: Dict[str, Any]) -> Dict[str, Any]:
    raw = event.get("delta_json")
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except ValueError:
            raw = {}
    return raw if isinstance(raw, dict) else {}

def _number(value: Any) -> float:
    if isinstance(value, bool):
        return 0.0
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    return number if math.isfinite(number) else 0.0

def _neutral(character_id: str, user_id: str) -> Dict[str, Any]:
    state: Dict[str, Any] = {
        "character_id": character_id, "user_id": user_id, "affinity": 0.0,
        "level": 0, "interactions": 0, "last_interaction_at": None, "updated_at": None}
    state.update({dimension: 0.0 for dimension in RELATIONSHIP_DIMENSIONS})
    return state

def build_relationship_audit(
    repository: Any, character_id: str, user_id: str, *, tenant_id: str,
    now: float, limit: int = DEFAULT_AUDIT_LIMIT, half_life: float = 604800.0
) -> Dict[str, Any]:
    """Replay the event log as a clamped state curve without writing.

    Events carry decoded deltas and cumulative state from neutral, matching
    ``apply_event`` clamping; stored state and decay at ``now`` sit beside it.
    """

    window = _check_limit(limit)
    clock = _finite(now, "now")
    life = _finite(half_life, "half_life")
    if life <= 0.0:
        raise RelationshipAuditError("half_life must be positive")
    stored = repository.get_relationship(character_id, user_id)
    state = dict(stored) if stored else _neutral(character_id, user_id)
    decayed = repository.decayed_relationship(character_id, user_id, clock, life)
    running = {dimension: 0.0 for dimension in RELATIONSHIP_DIMENSIONS}
    full: List[Dict[str, Any]] = []
    for event in repository.list_relationship_events(character_id, user_id):
        delta = _delta(event)
        for dimension in RELATIONSHIP_DIMENSIONS:
            running[dimension] = min(
                1.0, max(0.0, running[dimension] + _number(delta.get(dimension))))
        full.append({
            "id": event.get("id"), "type": event.get("type"), "delta": delta,
            "source_turn": event.get("source_turn"),
            "conversation_id": event.get("conversation_id"),
            "created_at": event.get("created_at"), "state_after": dict(running),
        })
    shown = full[-window:] if window else []
    decayed_dims = {d: float(decayed[d]) for d in RELATIONSHIP_DIMENSIONS}
    return {
        "character_id": character_id, "user_id": user_id, "tenant_id": tenant_id,
        "as_of": clock, "half_life": life,
        "relationship_exists": stored is not None, "state": state,
        "decayed": decayed_dims, "events_total": len(full),
        "event_limit": window, "truncated": len(full) > window, "events": shown,
    }

def _safe(value: object) -> str:
    return "".join(
        char if char.isprintable() else
        (f"\\x{ord(char):02x}" if ord(char) <= 0xFF else
         f"\\u{ord(char):04x}" if ord(char) <= 0xFFFF else
         f"\\U{ord(char):08x}")
        for char in str(value))

def _stamp(value: Any) -> str:
    try:
        return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(float(value)))
    except (TypeError, ValueError, OverflowError, OSError):
        return "-"

def _delta_text(delta: Dict[str, Any]) -> str:
    parts: List[str] = []
    for key in sorted(delta):
        value = delta[key]
        if isinstance(value, (int, float)) and not isinstance(value, bool) \
                and math.isfinite(float(value)):
            parts.append(f"{key}={float(value):+.3f}")
        else:
            parts.append(f"{key}={_safe(value)}")
    return " ".join(parts)

def render_relationship_audit(report: Dict[str, Any], *, as_json: bool = False) -> str:
    if as_json:
        return json.dumps(report, ensure_ascii=False, sort_keys=True)
    state, decayed = report["state"], report["decayed"]
    updated = state.get("updated_at")
    lines = [
        f"character: {_safe(report['character_id'])}",
        f"user: {_safe(report['user_id'])}",
        f"tenant: {_safe(report['tenant_id'])}",
        "state: trust={:.3f} intimacy={:.3f} tension={:.3f} updated={}".format(
            state["trust"], state["intimacy"], state["tension"],
            _stamp(updated) if updated is not None else "-"),
        ("decayed: trust={:.3f} intimacy={:.3f} tension={:.3f} "
         "as_of={:.0f} half_life={:g}").format(
            decayed["trust"], decayed["intimacy"], decayed["tension"],
            report["as_of"], report["half_life"]),
        "events: {} shown of {} (limit {})".format(
            len(report["events"]), report["events_total"], report["event_limit"]),
    ]
    if report["truncated"]:
        lines.append("truncated: yes -- older events are not shown")
    for event in report["events"]:
        after = event["state_after"]
        lines.append(
            "  {}  {:<16} turn={}  conv={}  delta={}  "
            "state=trust={:.3f},intimacy={:.3f},tension={:.3f}".format(
                _stamp(event["created_at"]), _safe(event["type"]),
                event["source_turn"], _safe(event["conversation_id"] or "-"),
                _delta_text(event["delta"]) or "-",
                after["trust"], after["intimacy"], after["tension"]))
    return "\n".join(lines)
