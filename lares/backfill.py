"""P46b-2e: rewrite pre-switch plaintext payloads through the sealing wrappers.

Sealing is forward-only: a row that predates ``LARES_AT_REST=seal`` stays
plaintext until something writes it again. This module reads the *raw* rows
that still lack the prefix, then writes each through the sealed repository, so
the traffic path and the migration use the same transformation.

Resumability is a keyset cursor, not a set of attempted ids: each page asks for
``id > last_seen`` and the last id of the page becomes the next cursor, so a row
the write refuses can never be fetched twice and can never starve the rows
behind it. A refusal is counted in ``skipped`` rather than swallowed, because
"nothing left to do" and "everything left was refused" are different answers to
an operator.

Writes use the erase-safe variants, so a backfill cannot resurrect a row erased
while it ran.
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

# Every id column the cursor touches is TEXT (``messages.id``, ``memories.id``,
# ``turn_traces.turn_id``), so an empty string is a cursor before the first row.
_FIRST = ""


def _where(
    base: str,
    tenant_predicate: str,
    tenant_id: Optional[str],
    *,
    prefix_pairs: int = 1,
) -> Tuple[str, List[Any]]:
    """Bind the prefix predicate(s) and, when asked, the tenant.

    ``prefix_pairs`` is passed by the caller instead of sniffing the SQL for
    ``prompt_preview``: a tenant value or an alias that happens to contain that
    word used to shift the bind list and mis-bind the query silently.
    """

    params: List[Any] = []
    for _ in range(prefix_pairs):
        params.extend([_PREFIX_LENGTH, PREFIX])
    sql = base
    if tenant_id is not None:
        sql += tenant_predicate
        params.append(tenant_id)
    return sql, params


def _count(
    repository: Any,
    base: str,
    predicate: str,
    tenant_id: Optional[str],
    *,
    prefix_pairs: int = 1,
) -> int:
    sql, params = _where(
        base, predicate, tenant_id, prefix_pairs=prefix_pairs
    )
    row = repository._fetchone("SELECT COUNT(*) AS n FROM (" + sql + ") AS q", params)
    return int(row["n"])


def _page(
    repository: Any,
    base: str,
    predicate: str,
    tenant_id: Optional[str],
    *,
    column: str,
    after: str,
    batch: int,
    prefix_pairs: int = 1,
):
    """One page strictly after ``after``, ordered by the cursor column."""

    sql, params = _where(
        base, predicate, tenant_id, prefix_pairs=prefix_pairs
    )
    sql += " AND %s > ? ORDER BY %s LIMIT ?" % (column, column)
    return repository._fetchall(sql, params + [after, int(batch)])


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
        "skipped": {"messages": 0, "memories": 0, "traces": 0},
    }
    if dry_run:
        report["messages"] = _count(raw, _MESSAGES, _MESSAGES_TENANT, tenant_id)
        report["memories"] = _count(raw, _MEMORIES, _MEMORIES_TENANT, tenant_id)
        report["traces"] = _count(
            raw, _TRACES, _TRACES_TENANT, tenant_id, prefix_pairs=2
        )
        return report

    cursor = _FIRST
    while True:
        rows = _page(
            raw,
            _MESSAGES,
            _MESSAGES_TENANT,
            tenant_id,
            column="m.id",
            after=cursor,
            batch=batch,
        )
        if not rows:
            break
        for row in rows:
            cursor = row["id"]
            if sealed.append_message_if_conversation_exists(_message(row)):
                report["messages"] += 1
            else:
                report["skipped"]["messages"] += 1

    cursor = _FIRST
    while True:
        rows = _page(
            raw,
            _MEMORIES,
            _MEMORIES_TENANT,
            tenant_id,
            column="m.id",
            after=cursor,
            batch=batch,
        )
        if not rows:
            break
        for row in rows:
            cursor = row["id"]
            memory = raw._memory_from_row(row)
            if sealed.save_memory_if_present(memory):
                report["memories"] += 1
            else:
                report["skipped"]["memories"] += 1

    cursor = _FIRST
    while True:
        rows = _page(
            raw,
            _TRACES,
            _TRACES_TENANT,
            tenant_id,
            column="t.turn_id",
            after=cursor,
            batch=batch,
            prefix_pairs=2,
        )
        if not rows:
            break
        for row in rows:
            cursor = row["turn_id"]
            trace = sealed.get_turn_trace(row["turn_id"])
            if trace is None:
                report["skipped"]["traces"] += 1
                continue
            if sealed.merge_turn_trace_if_conversation_exists(trace) is not None:
                report["traces"] += 1
            else:
                report["skipped"]["traces"] += 1

    return report
