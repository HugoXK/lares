"""SQLite-backed store for memories and Lar state, plus API key accessors.

The reference store uses only the standard library. It is intentionally small:
the production service will replace it with Postgres + pgvector, but the schema
and access pattern stay the same.

The API key accessors at the bottom take a repository adapter (``SqliteRepository``
or ``PostgresRepository``) rather than a raw connection: both adapters expose the
same bound-parameter ``_execute``/``_execute_count``/``_fetchone`` helpers, so
one implementation covers both dialects and the adapter keeps its commit and
lock rules. They never return the secret; the scrypt digest is returned so the
caller can verify it.
"""

from __future__ import annotations

import json
import sqlite3
import time
import uuid
from typing import Any, Dict, Iterable, List, Optional

from . import apikeys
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


# ------------------------------------------------------------------ api keys
#: v13 column order; ``lookup_by_prefix`` reads exactly these names so the
#: result works for ``sqlite3.Row`` and for psycopg's ``dict_row`` alike.
API_KEY_COLUMNS = (
    "id",
    "tenant_id",
    "key_prefix",
    "key_hash",
    "scopes_json",
    "created_at",
    "revoked_at",
    "last_used_at",
    # v14 metadata (P05a): nullable for rows minted before the step.
    "name",
    "expires_at",
    "created_by",
)
_SELECT_RECORD = "SELECT " + ", ".join(API_KEY_COLUMNS) + " FROM api_keys"


class ApiKeyPrefixConflict(ValueError):
    """A minted prefix already exists; the minting slice retries with a new one."""


def _is_unique_violation(exc: BaseException) -> bool:
    """Adapter-neutral uniqueness test without importing psycopg.

    SQLite raises ``IntegrityError`` for several constraint kinds, so the
    message has to say ``UNIQUE``; psycopg raises ``UniqueViolation`` whose
    ``sqlstate`` is ``23505``. The class-name check covers drivers that expose
    neither attribute.
    """

    if isinstance(exc, sqlite3.IntegrityError):
        return "UNIQUE" in str(exc).upper()
    if getattr(exc, "sqlstate", None) == "23505":
        return True
    return "UniqueViolation" in type(exc).__name__


def _tenant(tenant_id: Optional[str]) -> str:
    return str(tenant_id or "default")


def _decode_api_key(row: Any) -> Dict[str, Any]:
    record = {name: row[name] for name in API_KEY_COLUMNS}
    record["scopes"] = json.loads(record.pop("scopes_json") or "[]")
    return record


def create_key_record(
    repository: Any,
    *,
    tenant_id: str,
    key_prefix: str,
    key_hash: str,
    scopes: Iterable[str],
    now: Optional[float] = None,
    key_id: Optional[str] = None,
    name: Optional[str] = None,
    expires_at: Optional[float] = None,
    created_by: Optional[str] = None,
) -> Dict[str, Any]:
    """Insert one ``api_keys`` row and return it; the plaintext never enters.

    ``name``/``expires_at``/``created_by`` land in the v14 metadata columns;
    every one is nullable so a row minted against v13 stays valid.
    """

    tenant = _tenant(tenant_id)
    prefix = str(key_prefix or "")
    if not prefix:
        raise ValueError("an API key prefix is required")
    created = time.time() if now is None else float(now)
    values = (
        key_id or ("key_" + uuid.uuid4().hex),
        tenant,
        prefix,
        str(key_hash),
        json.dumps(list(apikeys.normalize_scopes(scopes))),
        created,
        str(name) if name is not None else None,
        None if expires_at is None else float(expires_at),
        str(created_by) if created_by is not None else None,
    )
    try:
        repository._execute(
            "INSERT INTO api_keys "
            "(id, tenant_id, key_prefix, key_hash, scopes_json, created_at, "
            "name, expires_at, created_by) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            values,
        )
    except Exception as exc:
        if not _is_unique_violation(exc):
            raise
        # The driver message names the constraint (and on some drivers the
        # values); only the public prefix goes into ours.
        raise ApiKeyPrefixConflict(
            f"api_key prefix {prefix!r} already exists"
        ) from exc
    stored = lookup_by_prefix(repository, tenant_id=tenant, key_prefix=prefix)
    if stored is None:
        raise RuntimeError(f"api_key {values[0]!r} vanished after insert")
    return stored


def lookup_by_prefix(
    repository: Any, *, tenant_id: str, key_prefix: str
) -> Optional[Dict[str, Any]]:
    """The tenant's live-or-revoked row for one prefix, or ``None``.

    The caller still has to verify the secret and call ``principal_for``: this
    hands back the digest, never a principal.
    """

    row = repository._fetchone(
        _SELECT_RECORD + " WHERE tenant_id = ? AND key_prefix = ?",
        (_tenant(tenant_id), str(key_prefix)),
    )
    return None if row is None else _decode_api_key(row)


def revoke_key(
    repository: Any, *, tenant_id: str, key_id: str, now: Optional[float] = None
) -> bool:
    """Stamp ``revoked_at`` once; ``True`` only when this call revoked the row."""

    changed = repository._execute_count(
        "UPDATE api_keys SET revoked_at = ? "
        "WHERE tenant_id = ? AND id = ? AND revoked_at IS NULL",
        (
            time.time() if now is None else float(now),
            _tenant(tenant_id),
            str(key_id),
        ),
    )
    return changed > 0


def touch_last_used(
    repository: Any, *, tenant_id: str, key_id: str, now: Optional[float] = None
) -> bool:
    """Record successful use of a live key; a revoked row is never touched."""

    changed = repository._execute_count(
        "UPDATE api_keys SET last_used_at = ? "
        "WHERE tenant_id = ? AND id = ? AND revoked_at IS NULL",
        (
            time.time() if now is None else float(now),
            _tenant(tenant_id),
            str(key_id),
        ),
    )
    return changed > 0


def lookup_by_prefix_any(
    repository: Any, key_prefix: str
) -> Optional[Dict[str, Any]]:
    """The row for one prefix, without a tenant filter.

    The prefix column is UNIQUE across tenants (v13), and the bearer token is
    the only place the prefix appears, so the auth path cannot know the tenant
    before it has read the row. Every accessor that *writes* stays
    tenant-scoped.
    """

    row = repository._fetchone(
        _SELECT_RECORD + " WHERE key_prefix = ?", (str(key_prefix),)
    )
    return None if row is None else _decode_api_key(row)


def list_key_records(repository: Any, *, tenant_id: str) -> List[Dict[str, Any]]:
    rows = repository._fetchall(
        _SELECT_RECORD + " WHERE tenant_id = ? ORDER BY created_at, id",
        (_tenant(tenant_id),),
    )
    return [_decode_api_key(row) for row in rows]
