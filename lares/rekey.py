"""P46b-3b: re-seal a tenant's rows under the current key.

Rotation changes the current key without touching stored bytes; the frame's
``key_id`` keeps old rows readable through the retired history. Rekeying is the
second half: read each row through the sealed repository (which opens with the
id the row carries) and write it back (which seals with the current id). Once
it finishes the retired key can be dropped from the file, and a shred removes
only the current generation.

Reads and writes both go through the wrapping repository on purpose: the same
open path that serves traffic decides whether a row still needs converting, and
the same write path supplies the current key. The scan is per tenant and
rewrites the whole set, so an interrupted run is safe to repeat -- the second
pass simply re-seals the rows it already converted. Writes use the erase-safe
variants, so a row erased while the rekey runs is refused instead of
resurrected.
"""

from __future__ import annotations

from typing import Any, Dict, List, Set

DEFAULT_BATCH = 200

_CONVERSATIONS = "SELECT id FROM conversations WHERE tenant_id = ?"
_MEMORIES = (
    "SELECT m.id FROM memories m "
    "LEFT JOIN characters c ON m.character_id = c.id "
    "WHERE COALESCE(c.tenant_id, 'default') = ?"
)
_TRACES = "SELECT turn_id FROM turn_traces WHERE tenant_id = ?"


def _count(repository: Any, sql: str, tenant_id: str) -> int:
    row = repository._fetchone(
        "SELECT COUNT(*) AS n FROM (" + sql + ") AS q", (tenant_id,)
    )
    return int(row["n"])


def _page(repository: Any, sql: str, tenant_id: str, batch: int) -> List[Any]:
    return repository._fetchall(sql + " LIMIT ?", (tenant_id, int(batch)))


def _rekey_messages(raw: Any, sealed: Any, tenant_id: str, batch: int) -> int:
    """Replace each conversation's opened messages with freshly sealed ones."""

    rewritten = 0
    seen: Set[str] = set()
    while True:
        conversations = [
            row["id"]
            for row in _page(raw, _CONVERSATIONS, tenant_id, batch)
            if row["id"] not in seen
        ]
        if not conversations:
            break
        for conversation_id in conversations:
            seen.add(conversation_id)
            messages = sealed.list_messages(conversation_id)
            if not messages:
                continue
            # ``replace_messages`` checks the conversation inside its write
            # transaction, so an erase that lands in this window wins.
            if sealed.replace_messages(conversation_id, messages):
                rewritten += len(messages)
    return rewritten


def _rekey_memories(raw: Any, sealed: Any, tenant_id: str, batch: int) -> int:
    rewritten = 0
    seen: Set[str] = set()
    while True:
        memories = [
            row["id"]
            for row in _page(raw, _MEMORIES, tenant_id, batch)
            if row["id"] not in seen
        ]
        if not memories:
            break
        for memory_id in memories:
            seen.add(memory_id)
            memory = sealed.get_memory(memory_id, tenant_id=tenant_id)
            if memory is not None and sealed.save_memory_if_present(memory):
                rewritten += 1
    return rewritten


def _rekey_traces(raw: Any, sealed: Any, tenant_id: str, batch: int) -> int:
    rewritten = 0
    seen: Set[str] = set()
    while True:
        traces = [
            row["turn_id"]
            for row in _page(raw, _TRACES, tenant_id, batch)
            if row["turn_id"] not in seen
        ]
        if not traces:
            break
        for turn_id in traces:
            seen.add(turn_id)
            trace = sealed.get_turn_trace(turn_id, tenant_id=tenant_id)
            if trace is None:
                continue
            # Merge re-seals spans and the prompt preview under the current
            # key, and refuses when the conversation was erased meanwhile.
            if sealed.merge_turn_trace_if_conversation_exists(trace) is not None:
                rewritten += 1
    return rewritten


def rekey(
    raw: Any,
    sealed: Any,
    tenant_id: str,
    *,
    batch: int = DEFAULT_BATCH,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Re-seal every payload row of ``tenant_id`` under the current key."""

    if batch <= 0:
        raise ValueError("batch must be positive")
    report: Dict[str, Any] = {
        "tenant_id": tenant_id,
        "dry_run": bool(dry_run),
        "messages": 0,
        "memories": 0,
        "traces": 0,
    }
    if dry_run:
        report["messages"] = _count(
            raw,
            "SELECT m.id FROM messages m "
            "LEFT JOIN conversations c ON m.conversation_id = c.id "
            "WHERE c.tenant_id = ?",
            tenant_id,
        )
        report["memories"] = _count(raw, _MEMORIES, tenant_id)
        report["traces"] = _count(raw, _TRACES, tenant_id)
        return report

    report["messages"] = _rekey_messages(raw, sealed, tenant_id, batch)
    report["memories"] = _rekey_memories(raw, sealed, tenant_id, batch)
    report["traces"] = _rekey_traces(raw, sealed, tenant_id, batch)
    return report
