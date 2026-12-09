"""P46b-2e: rewrite pre-switch plaintext payloads through the sealing wrappers.

Sealing is forward-only: a row that predates ``LARES_AT_REST=seal`` stays
plaintext until something writes it again. This module reads the *raw* rows
that still lack the prefix, then writes each through the sealed repository, so
the traffic path and the migration use the same transformation.

Resumability falls out of the predicate: a rewritten row no longer matches, so
an interrupted run is safe to start again. Writes use the erase-safe variants,
so a backfill cannot resurrect a row erased while it ran.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Tuple

from .atrest import PREFIX

DEFAULT_BATCH = 200
_PREFIX_LENGTH = len(PREFIX)

_MESSAGES = (
    "SELECT m.id, m.conversation_id, m.role, m.text, m.turn, m.engine, "
    "m.created_at, m.meta FROM messages m "
    "LEFT JOIN conversations c ON m.conversation_id = c.id "
    "WHERE substr(m.text, 1, ?) <> ?"
)
_MESSAGES_TENANT = " AND c.tenant_id = ?"

_MEMORIES = (
    "SELECT m.* FROM memories m "
    "LEFT JOIN characters c ON m.character_id = c.id "
    "WHERE substr(m.text, 1, ?) <> ?"
)
_MEMORIES_TENANT = " AND COALESCE(c.tenant_id, 'default') = ?"

_TRACES = (
    "SELECT t.turn_id FROM turn_traces t WHERE "
    "(substr(t.spans_json, 1, ?) <> ? OR "
    "(t.prompt_preview IS NOT NULL AND substr(t.prompt_preview, 1, ?) <> ?))"
)
_TRACES_TENANT = " AND t.tenant_id = ?"


def _where(base: str, tenant_predicate: str, tenant_id: Optional[str]) -> Tuple[str, List[Any]]:
    params: List[Any] = [_PREFIX_LENGTH, PREFIX]
    if "prompt_preview" in base:
        params.extend([_PREFIX_LENGTH, PREFIX])
    if tenant_id is not None:
        return base + tenant_predicate, params + [tenant_id]
    return base, params


def _count(repository: Any, base: str, predicate: str, tenant_id: Optional[str]) -> int:
    sql, params = _where(base, predicate, tenant_id)
    row = repository._fetchone("SELECT COUNT(*) AS n FROM (" + sql + ") AS q", params)
    return int(row["n"])


def _message(row: Any) -> Dict[str, Any]:
    return {
        "id": row["id"],
        "conversation_id": row["conversation_id"],
        "role": row["role"],
        "text": row["text"],
        "turn": int(row["turn"]),
        "engine": row["engine"],
        "created_at": float(row["created_at"]),
        "meta": json.loads(row["meta"] or "{}"),
    }


def _page(repository: Any, base: str, predicate: str, tenant_id: Optional[str], batch: int):
    sql, params = _where(base, predicate, tenant_id)
    return repository._fetchall(sql + " LIMIT ?", params + [int(batch)])


def backfill(
    raw: Any,
    sealed: Any,
    *,
    tenant_id: Optional[str] = None,
    batch: int = DEFAULT_BATCH,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Rewrite legacy payload rows; return how many of each were handled."""

    if batch <= 0:
        raise ValueError("batch must be positive")
    report: Dict[str, Any] = {
        "dry_run": bool(dry_run),
        "tenant_id": tenant_id,
        "messages": 0,
        "memories": 0,
        "traces": 0,
    }
    if dry_run:
        report["messages"] = _count(raw, _MESSAGES, _MESSAGES_TENANT, tenant_id)
        report["memories"] = _count(raw, _MEMORIES, _MEMORIES_TENANT, tenant_id)
        report["traces"] = _count(raw, _TRACES, _TRACES_TENANT, tenant_id)
        return report

    attempted: set = set()
    attempted_memories: set = set()
    attempted_traces: set = set()

    while True:
        rows = [
            row
            for row in _page(raw, _MESSAGES, _MESSAGES_TENANT, tenant_id, batch)
            if row["id"] not in attempted
        ]
        if not rows:
            break
        for row in rows:
            attempted.add(row["id"])
            if sealed.append_message_if_conversation_exists(_message(row)):
                report["messages"] += 1

    while True:
        rows = [
            row
            for row in _page(raw, _MEMORIES, _MEMORIES_TENANT, tenant_id, batch)
            if row["id"] not in attempted_memories
        ]
        if not rows:
            break
        for row in rows:
            attempted_memories.add(row["id"])
            memory = raw._memory_from_row(row)
            if sealed.save_memory_if_present(memory):
                report["memories"] += 1

    while True:
        rows = [
            row
            for row in _page(raw, _TRACES, _TRACES_TENANT, tenant_id, batch)
            if row["turn_id"] not in attempted_traces
        ]
        if not rows:
            break
        for row in rows:
            attempted_traces.add(row["turn_id"])
            trace = sealed.get_turn_trace(row["turn_id"])
            if trace is None:
                continue
            if sealed.merge_turn_trace_if_conversation_exists(trace) is not None:
                report["traces"] += 1

    return report
