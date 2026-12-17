"""P52 (#55): explicit memory tools, and the one envelope they all return.

An agent tool is not a second memory path. Search delegates to the same ranked
read chat uses; a write goes through the same admission pipeline. This module
only owns the stable surface: the call id, the decision names, the argument
hash that makes an audit row answer "which call" without storing its text, and
the envelope every tool returns.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from typing import Any, Dict, Mapping, Optional, Sequence

#: The audit event every call appends. A constant (not an inline literal) so
#: the webhook catalog's emitter scan finds it and the name is not typo-prone.
TOOL_EVENT_TYPE = "tool_call"
MEMORY_TOOL_NAMES = ("search", "write", "correct", "forget")
DECISIONS = ("written", "pending_approval", "rejected", "capped", "not_written")
MAX_CALL_ID = 128
CALL_ID_PREFIX = "call_"
#: An event keeps ids, never the memory body: the argument can be the secret.
MAX_EVENT_MEMORY_IDS = 50
#: A runaway agent stops at N accepted writes for one turn. The service reads
#: the cap from config; this is the documented default.
DEFAULT_WRITES_PER_TURN = 3
#: Decisions that consume a per-turn write slot. A rejected or capped call
#: wrote nothing, so it must not count against the next attempt.
WRITE_DECISIONS = ("written", "pending_approval")


def new_call_id() -> str:
    """A fresh id for one tool call; the caller may supply its own."""

    return CALL_ID_PREFIX + uuid.uuid4().hex


def argument_hash(arguments: Mapping[str, Any]) -> str:
    """SHA-256 over canonical JSON, so the audit row can be matched, not read."""

    text = json.dumps(arguments, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def envelope(
    *,
    tool: str,
    decision: str,
    call_id: str,
    reason: str,
    memory_id: Optional[str] = None,
    provenance: Optional[Mapping[str, Any]] = None,
    **extra: Any,
) -> Dict[str, Any]:
    """The five keys every tool answers with, plus the tool's own payload.

    ``decision`` is validated here rather than at each call site: a typo in a
    handler must fail loudly instead of reaching a client as a new state.
    """

    if tool not in MEMORY_TOOL_NAMES:
        raise ValueError("unknown memory tool: %s" % tool)
    if decision not in DECISIONS:
        raise ValueError("unknown tool decision: %s" % decision)
    payload: Dict[str, Any] = {
        "tool": tool,
        "call_id": str(call_id),
        "decision": decision,
        "memory_id": memory_id,
        "provenance": dict(provenance) if provenance is not None else None,
        "reason": str(reason),
    }
    payload.update(extra)
    return payload


def event_payload(
    *,
    tool: str,
    call_id: str,
    decision: str,
    arguments: Mapping[str, Any],
    latency_ms: float,
    memory_ids: Sequence[str] = (),
    reason: Optional[str] = None,
    turn: Optional[int] = None,
    writes_this_turn: Optional[int] = None,
) -> Dict[str, Any]:
    """What the ``tool_call`` audit event carries: never the argument text.

    ``turn`` is the resolved provenance turn, not a caller string, so the
    per-turn write cap can count accepted writes without trusting a header.
    ``writes_this_turn`` is the running count this event leaves behind, so the
    cap reads one row instead of paging the whole conversation: a fixed page
    would let a burst of cheap refused calls push the accepted writes out of
    the window and reset the budget.
    """

    return {
        "tool": tool,
        "call_id": str(call_id),
        "decision": decision,
        "argument_hash": argument_hash(arguments),
        "latency_ms": round(float(latency_ms), 3),
        "memory_ids": [str(value) for value in list(memory_ids)[:MAX_EVENT_MEMORY_IDS]],
        "reason": str(reason) if reason is not None else None,
        "turn": None if turn is None else int(turn),
        "writes_this_turn": None if writes_this_turn is None else int(writes_this_turn),
    }
