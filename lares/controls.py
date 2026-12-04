"""Deterministic do-not-remember pattern primitives (P17 / #20).

Normalising a rule, matching it on token boundaries, and advising when it is too
broad. No model call or network round trip happens here, so a provider outage
cannot change whether a rule matches.

The undo section (#300) is the other half of the P17 controls: one write is
reversible for a bounded window, and the decision is made from the stored
journal with an injected clock, so it is replayable.
"""

from __future__ import annotations

import time
import uuid
from typing import Any, Dict, Iterable, Optional, Set

from .memory import (
    UNDO_META_KEY,
    Memory,
    restore_undo_snapshot,
    tokens,
    undo_snapshot,
)

# Configuration, not a document: bound it so a client cannot write an unbounded rule.
MAX_PATTERN_LENGTH = 200

# Audit policy tags, versioned so a later score change is distinguishable.
PATTERN_POLICY = "do-not-remember"
PATTERN_POLICY_VERSION = "1"

# Accepted but flagged, since it would suppress nearly all later facts.
_BROAD_WORDS = frozenset({"all", "anything", "every", "everything", "my", "the", "you"})


def normalize_pattern(text: str) -> str:
    """Case-fold and collapse whitespace so matching is deterministic."""

    return " ".join(str(text or "").casefold().split())


def pattern_tokens(pattern: str) -> Set[str]:
    """Content tokens of a pattern (shared stemmer with retrieval)."""

    return set(tokens(normalize_pattern(pattern)))


def pattern_matches(pattern: str, text: str) -> bool:
    """Every content token of ``pattern`` occurs in ``text`` (``tea`` ≠ ``teapot``)."""

    wanted = pattern_tokens(pattern)
    return bool(wanted) and wanted <= set(tokens(text))


def pattern_warning(pattern: str) -> Optional[str]:
    """Warning for a probably-too-broad pattern; never blocks the write."""

    normalized = normalize_pattern(pattern)
    if normalized in _BROAD_WORDS:
        return "pattern is a common word and may suppress unrelated memories"
    content = pattern_tokens(normalized)
    if not content:
        return "pattern has no searchable words"
    if len(content) == 1:
        word = next(iter(content))
        if len(word) <= 4 and len(normalized) <= 4:
            return "single short token is likely to match unrelated memories"
    return None



# ---------------------------------------------------------------- undo (#300)
# A write is reversible for a bounded window: the record's existing ``meta``
# carries the write instant and the state it replaced, so undo needs no new
# column and no history table. Exactly ``UNDO_WINDOW_SECONDS`` after the write
# is still inside; one second later it is not.
UNDO_WINDOW_SECONDS = 24 * 3600

# The undo appends one row to the repository's event journal, next to the
# ``memory.tombstoned`` entries the service already writes. The undone record
# keeps no audit field: that is what lets the readback equal the pre-write state.
UNDO_EVENT_TYPE = "memory.undone"

UNDO_NOTHING = "undo_nothing"
UNDO_EXPIRED = "undo_expired"


class UndoError(Exception):
    """A documented refusal; ``code`` is stable and machine-readable."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        memory_id: Optional[str] = None,
        written_at: Optional[float] = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.memory_id = memory_id
        self.written_at = written_at

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ok": False,
            "code": self.code,
            "message": self.message,
            "memory_id": self.memory_id,
            "written_at": self.written_at,
        }


def _undo_journal(memory: Memory) -> Optional[Dict[str, Any]]:
    """The live undo journal of a written record, when it has one."""

    journal = memory.meta.get(UNDO_META_KEY)
    if not isinstance(journal, dict) or "before" not in journal:
        return None
    try:
        float(journal["written_at"])
    except (KeyError, TypeError, ValueError):
        return None
    return journal


def write_memory(
    repository: Any,
    memory: Memory,
    *,
    now: Optional[float] = None,
) -> Memory:
    """Save one write, journaling the state it replaces.

    ``before`` is ``None`` when the write created the record, so undo removes
    it; otherwise undo puts the snapshot back. The journal is replaced on every
    write, never nested, so "the last write" stays a single entry.
    """

    existing = repository.get_memory(memory.id)
    memory.meta[UNDO_META_KEY] = {
        "written_at": time.time() if now is None else float(now),
        "before": None if existing is None else undo_snapshot(existing),
    }
    repository.save_memory(memory)
    return memory


def latest_written(memories: Iterable[Memory]) -> Optional[Memory]:
    """The most recent journaled record, or ``None``; ties break on the id."""

    newest: Optional[Memory] = None
    newest_key: Optional[tuple] = None
    for memory in memories:
        journal = _undo_journal(memory)
        if journal is None:
            continue
        key = (float(journal["written_at"]), memory.id)
        if newest_key is None or key > newest_key:
            newest, newest_key = memory, key
    return newest


def undo_last_write(
    repository: Any,
    *,
    now: Optional[float] = None,
    window: float = UNDO_WINDOW_SECONDS,
    character_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Undo the most recent write, inside the bounded window.

    Returns ``action == "restore"`` with the restored record, or
    ``action == "delete"`` with ``memory is None`` when the write created the
    record and undo removed it. ``trace.id`` is the ``memory.undone`` event row.
    Raises :class:`UndoError` with ``UNDO_NOTHING`` when no undo record exists and
    with ``UNDO_EXPIRED`` once the window has closed; both write nothing.

    ``now`` is the injected clock, never a sleep. ``character_id`` narrows the
    search; by default the newest write in the store is the candidate.
    """

    instant = time.time() if now is None else float(now)
    target = latest_written(
        repository.list_memories(character_id=character_id, include_all=True)
    )
    journal = _undo_journal(target) if target is not None else None
    if target is None or journal is None:
        raise UndoError(
            UNDO_NOTHING,
            "nothing to undo: no memory carries an undo record",
        )
    written_at = float(journal["written_at"])
    age = instant - written_at
    if age > window:
        raise UndoError(
            UNDO_EXPIRED,
            "undo window expired: written {:.0f}s ago (window {:.0f}s)".format(
                age, window
            ),
            memory_id=target.id,
            written_at=written_at,
        )

    before = journal["before"]
    if before is None:
        repository.delete_memory(target.id)
        repository.delete_embeddings([target.id])
        action = "delete"
    else:
        restore_undo_snapshot(target, before)
        repository.save_memory(target)
        action = "restore"
    event_id = "evt_" + uuid.uuid4().hex[:16]
    repository.append_event(
        {
            "id": event_id,
            "type": UNDO_EVENT_TYPE,
            "created_at": instant,
            "payload": {
                "memory_id": target.id,
                "kind": target.kind,
                "action": action,
                "written_at": written_at,
                "age_seconds": round(age, 6),
                "window_seconds": float(window),
                "character_id": target.meta.get("character_id"),
                "user_id": target.meta.get("user_id"),
            },
        }
    )
    return {
        "ok": True,
        "action": action,
        "memory": target.to_dict() if action == "restore" else None,
        "memory_id": target.id,
        "written_at": written_at,
        "age_seconds": round(age, 6),
        "window_seconds": float(window),
        "trace": {"id": event_id, "type": UNDO_EVENT_TYPE},
    }
