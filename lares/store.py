"""SQLite-backed store for memories and Lar state.

The reference store uses only the standard library. It is intentionally small:
the production service will replace it with Postgres + pgvector, but the schema
and access pattern stay the same.
"""

from __future__ import annotations

import json
import sqlite3
from typing import Iterable, List, Optional

from .memory import Memory
from .runtime import LarState

SCHEMA = """
CREATE TABLE IF NOT EXISTS memories (
    id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    text TEXT NOT NULL,
    importance REAL NOT NULL,
    confidence REAL NOT NULL,
    created_at REAL NOT NULL,
    last_accessed_at REAL NOT NULL,
    last_decayed_at REAL NOT NULL,
    branch_id TEXT NOT NULL,
    source_turn INTEGER NOT NULL,
    source_id TEXT,
    status TEXT NOT NULL,
    keywords TEXT NOT NULL,
    parent_id TEXT,
    meta TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_memories_branch ON memories(branch_id, status);

CREATE TABLE IF NOT EXISTS lar_state (
    lar_id TEXT PRIMARY KEY,
    payload TEXT NOT NULL
);
"""


class Store:
    """A tiny SQLite store for the reference runtime."""

    def __init__(self, path: str = ":memory:") -> None:
        self.connection = sqlite3.connect(path)
        self.connection.row_factory = sqlite3.Row
        self.connection.executescript(SCHEMA)

    def close(self) -> None:
        self.connection.close()

    def add_memory(self, memory: Memory) -> None:
        self.connection.execute(
            """
            INSERT OR REPLACE INTO memories (
                id, kind, text, importance, confidence, created_at,
                last_accessed_at, last_decayed_at, branch_id, source_turn,
                source_id, status, keywords, parent_id, meta
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                memory.id,
                memory.kind,
                memory.text,
                memory.importance,
                memory.confidence,
                memory.created_at,
                memory.last_accessed_at,
                memory.last_decayed_at,
                memory.branch_id,
                memory.source_turn,
                memory.source_id,
                memory.status,
                json.dumps(memory.keywords),
                memory.parent_id,
                json.dumps(memory.meta),
            ),
        )
        self.connection.commit()

    def add_memories(self, memories: Iterable[Memory]) -> None:
        for memory in memories:
            self.add_memory(memory)

    def memories(self, branch: Optional[str] = None) -> List[Memory]:
        if branch is None:
            rows = self.connection.execute("SELECT * FROM memories").fetchall()
        else:
            rows = self.connection.execute(
                "SELECT * FROM memories WHERE branch_id = ?", (branch,)
            ).fetchall()

        result: List[Memory] = []
        for row in rows:
            data = dict(row)
            data["keywords"] = json.loads(data["keywords"] or "[]")
            data["meta"] = json.loads(data["meta"] or "{}")
            result.append(Memory.from_dict(data))
        return result

    def save_state(self, state: LarState) -> None:
        self.connection.execute(
            "INSERT OR REPLACE INTO lar_state (lar_id, payload) VALUES (?, ?)",
            (state.lar_id, json.dumps(state.to_dict())),
        )
        self.connection.commit()

    def get_state(self, lar_id: str) -> Optional[LarState]:
        row = self.connection.execute(
            "SELECT payload FROM lar_state WHERE lar_id = ?", (lar_id,)
        ).fetchone()
        if row is None:
            return None
        return LarState.from_dict(json.loads(row["payload"]))
