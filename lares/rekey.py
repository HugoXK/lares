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
pages by a keyset cursor (``id > last_seen ORDER BY id LIMIT batch``), so it
reaches every row regardless of how many a page holds; an interrupted run is
safe to repeat -- the second pass simply re-seals the rows it already converted. Writes use the erase-safe
variants, so a row erased while the rekey runs is refused instead of
resurrected.
"""

from __future__ import annotations

from typing import Any, Dict, List

DEFAULT_BATCH = 200

_CONVERSATIONS = "SELECT id FROM conversations WHERE tenant_id = ?"
_MEMORIES = (
    "SELECT m.id FROM memories m "
    "LEFT JOIN characters c ON m.character_id = c.id "
    "WHERE COALESCE(c.tenant_id, 'default') = ?"
)
_TRACES = "SELECT turn_id FROM turn_traces WHERE tenant_id = ?"
# Keyset pages: each pass continues after the last id it saw, so a page that
# the re-seal did not itself change cannot pin the scan to its first rows.
_CONVERSATION_PAGE = _CONVERSATIONS + " AND id > ? ORDER BY id LIMIT ?"
_MEMORY_PAGE = _MEMORIES + " AND m.id > ? ORDER BY m.id LIMIT ?"
_TRACE_PAGE = _TRACES + " AND turn_id > ? ORDER BY turn_id LIMIT ?"


def _count(repository: Any, sql: str, tenant_id: str) -> int:
    row = repository._fetchone(
        "SELECT COUNT(*) AS n FROM (" + sql + ") AS q", (tenant_id,)
    )
    return int(row["n"])


def _page(
    repository: Any, sql: str, tenant_id: str, after: str, batch: int
) -> List[Any]:
    return repository._fetchall(sql, (tenant_id, after, int(batch)))


def _rekey_messages(raw: Any, sealed: Any, tenant_id: str, batch: int) -> int:
    """Replace each conversation's opened messages with freshly sealed ones."""

    rewritten = 0
    after = ""
    while True:
        conversations = [
            row["id"]
            for row in _page(raw, _CONVERSATION_PAGE, tenant_id, after, batch)
        ]
        if not conversations:
            break
        for conversation_id in conversations:
            messages = sealed.list_messages(conversation_id)
            if not messages:
                continue
            # ``replace_messages`` checks the conversation inside its write
            # transaction, so an erase that lands in this window wins.
            if sealed.replace_messages(conversation_id, messages):
                rewritten += len(messages)
        after = conversations[-1]
    return rewritten


def _rekey_memories(raw: Any, sealed: Any, tenant_id: str, batch: int) -> int:
    rewritten = 0
    after = ""
    while True:
        memories = [
            row["id"] for row in _page(raw, _MEMORY_PAGE, tenant_id, after, batch)
        ]
        if not memories:
            break
        for memory_id in memories:
            memory = sealed.get_memory(memory_id, tenant_id=tenant_id)
            if memory is not None and sealed.save_memory_if_present(memory):
                rewritten += 1
        after = memories[-1]
    return rewritten


def _rekey_traces(raw: Any, sealed: Any, tenant_id: str, batch: int) -> int:
    rewritten = 0
    after = ""
    while True:
        traces = [
            row["turn_id"]
            for row in _page(raw, _TRACE_PAGE, tenant_id, after, batch)
        ]
        if not traces:
            break
        for turn_id in traces:
            trace = sealed.get_turn_trace(turn_id, tenant_id=tenant_id)
            if trace is None:
                continue
            # Merge re-seals spans and the prompt preview under the current
            # key, and refuses when the conversation was erased meanwhile.
            if sealed.merge_turn_trace_if_conversation_exists(trace) is not None:
                rewritten += 1
        after = traces[-1]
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
