"""Postgres repository adapter.

The adapter shares the `Repository` contract with `SqliteRepository` and is
verified by the same contract tests when ``LARES_TEST_POSTGRES_DSN`` is set.
It requires the optional ``psycopg`` dependency::

    pip install "lares[postgres]"

The SQL is deliberately conservative (TEXT, DOUBLE PRECISION, explicit upserts)
so it behaves the same as the SQLite reference.
"""

from __future__ import annotations

import json
import threading
import time
import uuid
from typing import Any, Dict, List, Optional, Sequence, Union

from .memory import Memory
from .repository import SqliteRepository, _idempotency_keys_for_user

POSTGRES_SCHEMA = [
    """
    CREATE TABLE IF NOT EXISTS schema_migrations (
        version INTEGER PRIMARY KEY,
        applied_at DOUBLE PRECISION NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS characters (
        id TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        card TEXT NOT NULL,
        created_at DOUBLE PRECISION NOT NULL,
        tenant_id TEXT NOT NULL DEFAULT 'default'
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_characters_tenant ON characters(tenant_id, created_at)",
    """
    CREATE TABLE IF NOT EXISTS conversations (
        id TEXT PRIMARY KEY,
        character_id TEXT NOT NULL,
        user_id TEXT NOT NULL,
        branch_id TEXT NOT NULL,
        parent_id TEXT,
        turn INTEGER NOT NULL,
        created_at DOUBLE PRECISION NOT NULL,
        tenant_id TEXT NOT NULL DEFAULT 'default'
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_conversations_character ON conversations(character_id)",
    "CREATE INDEX IF NOT EXISTS idx_conversations_tenant ON conversations(tenant_id, created_at)",
    """
    CREATE TABLE IF NOT EXISTS messages (
        id TEXT PRIMARY KEY,
        conversation_id TEXT NOT NULL,
        role TEXT NOT NULL,
        text TEXT NOT NULL,
        turn INTEGER NOT NULL,
        engine TEXT,
        created_at DOUBLE PRECISION NOT NULL,
        meta TEXT NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_messages_conversation ON messages(conversation_id)",
    """
    CREATE TABLE IF NOT EXISTS memories (
        id TEXT PRIMARY KEY,
        kind TEXT NOT NULL,
        text TEXT NOT NULL,
        importance DOUBLE PRECISION NOT NULL,
        confidence DOUBLE PRECISION NOT NULL,
        created_at DOUBLE PRECISION NOT NULL,
        last_accessed_at DOUBLE PRECISION NOT NULL,
        last_decayed_at DOUBLE PRECISION NOT NULL,
        branch_id TEXT NOT NULL,
        source_turn INTEGER NOT NULL,
        source_id TEXT,
        status TEXT NOT NULL,
        keywords TEXT NOT NULL,
        parent_id TEXT,
        meta TEXT NOT NULL,
        character_id TEXT,
        user_id TEXT
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_memories_character_branch
    ON memories(character_id, branch_id, status)
    """,
    """
    CREATE TABLE IF NOT EXISTS relationships (
        character_id TEXT NOT NULL,
        user_id TEXT NOT NULL,
        affinity DOUBLE PRECISION NOT NULL,
        level INTEGER NOT NULL,
        interactions INTEGER NOT NULL,
        last_interaction_at DOUBLE PRECISION,
        PRIMARY KEY (character_id, user_id)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS lar_state (
        lar_id TEXT PRIMARY KEY,
        payload TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS events (
        id TEXT PRIMARY KEY,
        session_id TEXT,
        type TEXT NOT NULL,
        payload TEXT NOT NULL,
        created_at DOUBLE PRECISION NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_events_session ON events(session_id)",
    """
    CREATE TABLE IF NOT EXISTS proactive_events (
        id TEXT PRIMARY KEY,
        character_id TEXT NOT NULL,
        user_id TEXT NOT NULL,
        kind TEXT NOT NULL,
        payload TEXT NOT NULL,
        decision TEXT NOT NULL,
        created_at DOUBLE PRECISION NOT NULL
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_proactive_character
    ON proactive_events(character_id)
    """,
    """
    CREATE TABLE IF NOT EXISTS subscriptions (
        tenant_id TEXT NOT NULL DEFAULT 'default',
        user_id TEXT NOT NULL,
        plan TEXT NOT NULL,
        status TEXT NOT NULL,
        expires_at DOUBLE PRECISION,
        updated_at DOUBLE PRECISION NOT NULL,
        PRIMARY KEY (tenant_id, user_id)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS transactions (
        id TEXT PRIMARY KEY,
        tenant_id TEXT NOT NULL DEFAULT 'default',
        user_id TEXT NOT NULL,
        sku TEXT NOT NULL,
        amount DOUBLE PRECISION NOT NULL,
        currency TEXT NOT NULL,
        provider TEXT NOT NULL,
        status TEXT NOT NULL,
        created_at DOUBLE PRECISION NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_transactions_user ON transactions(user_id)",
    "CREATE INDEX IF NOT EXISTS idx_transactions_tenant "
    "ON transactions(tenant_id, user_id, created_at)",
    """
    CREATE TABLE IF NOT EXISTS moderation_logs (
        id TEXT PRIMARY KEY,
        tenant_id TEXT NOT NULL DEFAULT 'default',
        content_type TEXT NOT NULL,
        content_id TEXT,
        action TEXT NOT NULL,
        labels TEXT NOT NULL,
        reporter_id TEXT,
        reason TEXT,
        created_at DOUBLE PRECISION NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_moderation_tenant "
    "ON moderation_logs(tenant_id, created_at)",
    """
    CREATE TABLE IF NOT EXISTS blocks (
        tenant_id TEXT NOT NULL DEFAULT 'default',
        user_id TEXT NOT NULL,
        target_id TEXT NOT NULL,
        created_at DOUBLE PRECISION NOT NULL,
        PRIMARY KEY (tenant_id, user_id, target_id)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS idempotency_keys (
        key TEXT PRIMARY KEY,
        method TEXT NOT NULL,
        path TEXT NOT NULL,
        status INTEGER NOT NULL,
        response TEXT NOT NULL,
        created_at DOUBLE PRECISION NOT NULL,
        body_hash TEXT NOT NULL DEFAULT '',
        expires_at DOUBLE PRECISION
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS jobs (
        id TEXT PRIMARY KEY,
        tenant_id TEXT NOT NULL DEFAULT 'default',
        type TEXT NOT NULL,
        payload TEXT NOT NULL,
        status TEXT NOT NULL,
        attempts INTEGER NOT NULL DEFAULT 0,
        max_attempts INTEGER NOT NULL DEFAULT 3,
        available_at DOUBLE PRECISION NOT NULL,
        locked_at DOUBLE PRECISION,
        error TEXT,
        created_at DOUBLE PRECISION NOT NULL,
        updated_at DOUBLE PRECISION NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_jobs_claim ON jobs(status, available_at)",
    """
    CREATE TABLE IF NOT EXISTS webhook_events (
        id TEXT PRIMARY KEY,
        provider TEXT NOT NULL,
        event_id TEXT NOT NULL,
        tenant_id TEXT NOT NULL DEFAULT 'default',
        type TEXT NOT NULL,
        payload TEXT NOT NULL,
        status TEXT NOT NULL,
        created_at DOUBLE PRECISION NOT NULL,
        UNIQUE(provider, event_id)
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_webhook_tenant "
    "ON webhook_events(tenant_id, created_at)",
    """
    CREATE TABLE IF NOT EXISTS memory_embeddings (
        memory_id TEXT PRIMARY KEY,
        model TEXT NOT NULL,
        vector TEXT NOT NULL,
        updated_at DOUBLE PRECISION NOT NULL
    )
    """,
]

TRUNCATE_TABLES = (
    "memories, messages, conversations, characters, relationships, lar_state, "
    "events, proactive_events, subscriptions, transactions, moderation_logs, "
    "blocks, idempotency_keys, jobs, webhook_events, memory_embeddings"
)


def upsert_sql(
    table: str,
    columns: Sequence[str],
    conflict: Union[str, Sequence[str]],
) -> str:
    """Build a Postgres upsert with a correctly shaped conflict target.

    ``conflict`` is either one column or a sequence. A composite target must be
    ``ON CONFLICT (a, b)`` — wrapping it twice is a syntax error, so normalize
    before interpolating.
    """

    if isinstance(conflict, str):
        raw = conflict.strip()
        if raw.startswith("(") and raw.endswith(")"):
            raw = raw[1:-1]
        conflict_columns = tuple(
            part.strip() for part in raw.split(",") if part.strip()
        )
    else:
        conflict_columns = tuple(conflict)
    placeholders = ", ".join("?" for _ in columns)
    updates = ", ".join(
        f"{column} = EXCLUDED.{column}"
        for column in columns
        if column not in conflict_columns
    )
    statement = (
        f"INSERT INTO {table} ({', '.join(columns)}) "
        f"VALUES ({placeholders}) "
        f"ON CONFLICT ({', '.join(conflict_columns)}) "
    )
    if not updates:
        return statement + "DO NOTHING"
    return statement + f"DO UPDATE SET {updates}"


class PostgresRepository(SqliteRepository):
    """Durable Postgres adapter sharing the SQLite contract."""

    def __init__(self, dsn: str) -> None:
        try:
            import psycopg
            from psycopg.rows import dict_row
        except ImportError as error:  # pragma: no cover - optional dependency
            raise RuntimeError(
                "Postgres support requires 'psycopg[binary]'; "
                "install with: pip install 'lares[postgres]'"
            ) from error

        self.dsn = dsn
        self.path = dsn
        self._lock = threading.RLock()
        self._connection = psycopg.connect(
            dsn, row_factory=dict_row, autocommit=True
        )
        self._migrate()

    # ------------------------------------------------------------- connection
    def _migrate(self) -> None:
        with self._lock:
            with self._connection.cursor() as cursor:
                for statement in POSTGRES_SCHEMA:
                    cursor.execute(statement)
                cursor.execute(
                    "ALTER TABLE idempotency_keys "
                    "ADD COLUMN IF NOT EXISTS body_hash TEXT NOT NULL DEFAULT ''"
                )
                cursor.execute(
                    "ALTER TABLE idempotency_keys "
                    "ADD COLUMN IF NOT EXISTS expires_at DOUBLE PRECISION"
                )
                cursor.execute(
                    "ALTER TABLE characters "
                    "ADD COLUMN IF NOT EXISTS tenant_id TEXT NOT NULL DEFAULT 'default'"
                )
                cursor.execute(
                    "ALTER TABLE conversations "
                    "ADD COLUMN IF NOT EXISTS tenant_id TEXT NOT NULL DEFAULT 'default'"
                )
                cursor.execute(
                    "CREATE INDEX IF NOT EXISTS idx_characters_tenant "
                    "ON characters(tenant_id, created_at)"
                )
                cursor.execute(
                    "CREATE INDEX IF NOT EXISTS idx_conversations_tenant "
                    "ON conversations(tenant_id, created_at)"
                )
                cursor.execute(
                    "INSERT INTO schema_migrations (version, applied_at) "
                    "VALUES (2, %s) ON CONFLICT (version) DO NOTHING",
                    (time.time(),),
                )
                cursor.execute(
                    "INSERT INTO schema_migrations (version, applied_at) "
                    "VALUES (3, %s) ON CONFLICT (version) DO NOTHING",
                    (time.time(),),
                )
                cursor.execute(
                    "SELECT MAX(version) AS version FROM schema_migrations"
                )
                current_row = cursor.fetchone()
                current = int((current_row or {}).get("version") or 0)
                if current < 4:
                    cursor.execute(
                        "ALTER TABLE subscriptions "
                        "ADD COLUMN IF NOT EXISTS tenant_id TEXT NOT NULL DEFAULT 'default'"
                    )
                    cursor.execute(
                        "ALTER TABLE transactions "
                        "ADD COLUMN IF NOT EXISTS tenant_id TEXT NOT NULL DEFAULT 'default'"
                    )
                    cursor.execute(
                        "ALTER TABLE moderation_logs "
                        "ADD COLUMN IF NOT EXISTS tenant_id TEXT NOT NULL DEFAULT 'default'"
                    )
                    cursor.execute(
                        "ALTER TABLE blocks "
                        "ADD COLUMN IF NOT EXISTS tenant_id TEXT NOT NULL DEFAULT 'default'"
                    )
                    cursor.execute(
                        "ALTER TABLE subscriptions "
                        "DROP CONSTRAINT IF EXISTS subscriptions_pkey"
                    )
                    cursor.execute(
                        "ALTER TABLE subscriptions "
                        "ADD PRIMARY KEY (tenant_id, user_id)"
                    )
                    cursor.execute(
                        "ALTER TABLE blocks DROP CONSTRAINT IF EXISTS blocks_pkey"
                    )
                    cursor.execute(
                        "ALTER TABLE blocks "
                        "ADD PRIMARY KEY (tenant_id, user_id, target_id)"
                    )
                    cursor.execute(
                        "CREATE INDEX IF NOT EXISTS idx_transactions_tenant "
                        "ON transactions(tenant_id, user_id, created_at)"
                    )
                    cursor.execute(
                        "CREATE INDEX IF NOT EXISTS idx_moderation_tenant "
                        "ON moderation_logs(tenant_id, created_at)"
                    )
                cursor.execute(
                    "INSERT INTO schema_migrations (version, applied_at) "
                    "VALUES (4, %s) ON CONFLICT (version) DO NOTHING",
                    (time.time(),),
                )
                cursor.execute(
                    "INSERT INTO schema_migrations (version, applied_at) "
                    "VALUES (5, %s) ON CONFLICT (version) DO NOTHING",
                    (time.time(),),
                )
                cursor.execute(
                    "INSERT INTO schema_migrations (version, applied_at) "
                    "VALUES (6, %s) ON CONFLICT (version) DO NOTHING",
                    (time.time(),),
                )
                cursor.execute(
                    "CREATE TABLE IF NOT EXISTS memory_embeddings ("
                    "memory_id TEXT PRIMARY KEY, "
                    "model TEXT NOT NULL, "
                    "vector TEXT NOT NULL, "
                    "updated_at DOUBLE PRECISION NOT NULL)"
                )
                cursor.execute(
                    "INSERT INTO schema_migrations (version, applied_at) "
                    "VALUES (7, %s) ON CONFLICT (version) DO NOTHING",
                    (time.time(),),
                )
                cursor.execute(
                    "INSERT INTO schema_migrations (version, applied_at) "
                    "VALUES (7, %s) ON CONFLICT (version) DO NOTHING",
                    (time.time(),),
                )

    def reset(self) -> None:
        with self._lock:
            with self._connection.cursor() as cursor:
                cursor.execute(f"TRUNCATE {TRUNCATE_TABLES}")

    def _execute(self, sql: str, params: Sequence[Any] = ()) -> None:
        with self._lock:
            with self._connection.cursor() as cursor:
                cursor.execute(sql.replace("?", "%s"), params)

    def _fetchone(self, sql: str, params: Sequence[Any] = ()) -> Optional[Dict[str, Any]]:
        with self._lock:
            with self._connection.cursor() as cursor:
                cursor.execute(sql.replace("?", "%s"), params)
                return cursor.fetchone()

    def _fetchall(self, sql: str, params: Sequence[Any] = ()) -> List[Dict[str, Any]]:
        with self._lock:
            with self._connection.cursor() as cursor:
                cursor.execute(sql.replace("?", "%s"), params)
                return list(cursor.fetchall())

    def _upsert(
        self,
        table: str,
        columns: Sequence[str],
        conflict: Union[str, Sequence[str]],
        values: Sequence[Any],
    ) -> None:
        self._execute(upsert_sql(table, columns, conflict), values)

    # -------------------------------------------------------------- characters
    def save_character(self, character: Dict[str, Any]) -> None:
        self._upsert(
            "characters",
            ("id", "name", "card", "created_at", "tenant_id"),
            "id",
            (
                character["id"],
                character["name"],
                json.dumps(character["card"], ensure_ascii=False),
                float(character["created_at"]),
                character.get("tenant_id", "default"),
            ),
        )

    # ------------------------------------------------------------ conversations
    def save_conversation(self, conversation: Dict[str, Any]) -> None:
        self._upsert(
            "conversations",
            (
                "id",
                "character_id",
                "user_id",
                "branch_id",
                "parent_id",
                "turn",
                "created_at",
                "tenant_id",
            ),
            "id",
            (
                conversation["id"],
                conversation["character_id"],
                conversation["user_id"],
                conversation["branch_id"],
                conversation.get("parent_id"),
                int(conversation["turn"]),
                float(conversation["created_at"]),
                conversation.get("tenant_id", "default"),
            ),
        )

    def append_message(self, message: Dict[str, Any]) -> None:
        self._upsert(
            "messages",
            (
                "id",
                "conversation_id",
                "role",
                "text",
                "turn",
                "engine",
                "created_at",
                "meta",
            ),
            "id",
            (
                message["id"],
                message["conversation_id"],
                message["role"],
                message["text"],
                int(message.get("turn", 0)),
                message.get("engine"),
                float(message["created_at"]),
                json.dumps(message.get("meta", {}), ensure_ascii=False),
            ),
        )

    def replace_messages(
        self, conversation_id: str, messages: Sequence[Dict[str, Any]]
    ) -> None:
        self._execute(
            "DELETE FROM messages WHERE conversation_id = ?", (conversation_id,)
        )
        for message in messages:
            self.append_message(message)

    def list_messages(self, conversation_id: str) -> List[Dict[str, Any]]:
        rows = self._fetchall(
            "SELECT * FROM messages WHERE conversation_id = ? "
            "ORDER BY turn ASC, CASE role WHEN 'user' THEN 0 ELSE 1 END, id ASC",
            (conversation_id,),
        )
        return [self._message_from_row(row) for row in rows]

    # ---------------------------------------------------------------- memories
    def save_memory(self, memory: Memory) -> None:
        self._upsert(
            "memories",
            (
                "id",
                "kind",
                "text",
                "importance",
                "confidence",
                "created_at",
                "last_accessed_at",
                "last_decayed_at",
                "branch_id",
                "source_turn",
                "source_id",
                "status",
                "keywords",
                "parent_id",
                "meta",
                "character_id",
                "user_id",
            ),
            "id",
            (
                memory.id,
                memory.kind,
                memory.text,
                float(memory.importance),
                float(memory.confidence),
                float(memory.created_at),
                float(memory.last_accessed_at),
                float(memory.last_decayed_at),
                memory.branch_id,
                int(memory.source_turn),
                memory.source_id,
                memory.status,
                json.dumps(memory.keywords, ensure_ascii=False),
                memory.parent_id,
                json.dumps(memory.meta, ensure_ascii=False),
                memory.meta.get("character_id"),
                memory.meta.get("user_id"),
            ),
        )

    # ------------------------------------------------------------ relationships
    def save_relationship(self, relationship: Dict[str, Any]) -> None:
        self._upsert(
            "relationships",
            (
                "character_id",
                "user_id",
                "affinity",
                "level",
                "interactions",
                "last_interaction_at",
            ),
            ("character_id", "user_id"),
            (
                relationship["character_id"],
                relationship["user_id"],
                float(relationship["affinity"]),
                int(relationship["level"]),
                int(relationship["interactions"]),
                relationship.get("last_interaction_at"),
            ),
        )

    # ------------------------------------------------------------------- state
    def save_state(self, state: Any) -> None:
        self._upsert(
            "lar_state",
            ("lar_id", "payload"),
            "lar_id",
            (state.lar_id, json.dumps(state.to_dict(), ensure_ascii=False)),
        )

    # ------------------------------------------------------------------ events
    def append_event(self, event: Dict[str, Any]) -> None:
        self._upsert(
            "events",
            ("id", "session_id", "type", "payload", "created_at"),
            "id",
            (
                event.get("id") or ("evt_" + uuid.uuid4().hex[:16]),
                event.get("session_id"),
                event["type"],
                json.dumps(event.get("payload", {}), ensure_ascii=False),
                float(event.get("created_at", time.time())),
            ),
        )

    def list_events(self, session_id: Optional[str] = None, limit: int = 100) -> List[Dict[str, Any]]:
        if limit <= 0:
            return []
        if session_id is None:
            rows = self._fetchall(
                "SELECT * FROM events ORDER BY created_at DESC, id DESC LIMIT ?",
                (int(limit),),
            )
        else:
            rows = self._fetchall(
                "SELECT * FROM events WHERE session_id = ? "
                "ORDER BY created_at DESC, id DESC LIMIT ?",
                (session_id, int(limit)),
            )
        return [
            {
                "id": row["id"],
                "session_id": row["session_id"],
                "type": row["type"],
                "payload": json.loads(row["payload"] or "{}"),
                "created_at": row["created_at"],
            }
            for row in rows
        ]

    # -------------------------------------------------------------- proactive
    def append_proactive(self, event: Dict[str, Any]) -> None:
        self._upsert(
            "proactive_events",
            ("id", "character_id", "user_id", "kind", "payload", "decision", "created_at"),
            "id",
            (
                event.get("id") or ("pro_" + uuid.uuid4().hex[:16]),
                event["character_id"],
                event["user_id"],
                event["kind"],
                json.dumps(event.get("payload", {}), ensure_ascii=False),
                json.dumps(event.get("decision", {}), ensure_ascii=False),
                float(event.get("created_at", time.time())),
            ),
        )

    def list_proactive(self, character_id: str, limit: int = 50) -> List[Dict[str, Any]]:
        if limit <= 0:
            return []
        rows = self._fetchall(
            "SELECT * FROM proactive_events WHERE character_id = ? "
            "ORDER BY created_at DESC, id DESC LIMIT ?",
            (character_id, int(limit)),
        )
        return [
            {
                "id": row["id"],
                "character_id": row["character_id"],
                "user_id": row["user_id"],
                "kind": row["kind"],
                "payload": json.loads(row["payload"] or "{}"),
                "decision": json.loads(row["decision"] or "{}"),
                "created_at": row["created_at"],
            }
            for row in rows
        ]

    # ---------------------------------------------------------------- billing
    def save_subscription(self, subscription: Dict[str, Any]) -> None:
        self._upsert(
            "subscriptions",
            ("tenant_id", "user_id", "plan", "status", "expires_at", "updated_at"),
            ("tenant_id", "user_id"),
            (
                subscription.get("tenant_id", "default"),
                subscription["user_id"],
                subscription["plan"],
                subscription["status"],
                subscription.get("expires_at"),
                float(subscription.get("updated_at", time.time())),
            ),
        )

    def append_transaction(self, transaction: Dict[str, Any]) -> None:
        self._upsert(
            "transactions",
            ("id", "tenant_id", "user_id", "sku", "amount", "currency", "provider", "status", "created_at"),
            "id",
            (
                transaction.get("id") or ("txn_" + uuid.uuid4().hex[:16]),
                transaction.get("tenant_id", "default"),
                transaction["user_id"],
                transaction["sku"],
                float(transaction["amount"]),
                transaction.get("currency", "USD"),
                transaction.get("provider", "internal"),
                transaction.get("status", "succeeded"),
                float(transaction.get("created_at", time.time())),
            ),
        )

    def list_transactions(
        self,
        user_id: str,
        tenant_id: Optional[str] = None,
        limit: int = 50,
    ) -> List[Dict[str, Any]]:
        if limit <= 0:
            return []
        if tenant_id is None:
            rows = self._fetchall(
                "SELECT * FROM transactions WHERE user_id = ? "
                "ORDER BY created_at DESC, id DESC LIMIT ?",
                (user_id, int(limit)),
            )
        else:
            rows = self._fetchall(
                "SELECT * FROM transactions WHERE tenant_id = ? AND user_id = ? "
                "ORDER BY created_at DESC, id DESC LIMIT ?",
                (tenant_id, user_id, int(limit)),
            )
        return [
            {
                "id": row["id"],
                "tenant_id": row["tenant_id"],
                "user_id": row["user_id"],
                "sku": row["sku"],
                "amount": row["amount"],
                "currency": row["currency"],
                "provider": row["provider"],
                "status": row["status"],
                "created_at": row["created_at"],
            }
            for row in rows
        ]

    # ------------------------------------------------------------- moderation
    def append_moderation(self, log: Dict[str, Any]) -> None:
        self._upsert(
            "moderation_logs",
            ("id", "tenant_id", "content_type", "content_id", "action", "labels", "reporter_id", "reason", "created_at"),
            "id",
            (
                log.get("id") or ("mod_" + uuid.uuid4().hex[:16]),
                log.get("tenant_id", "default"),
                log["content_type"],
                log.get("content_id"),
                log["action"],
                json.dumps(log.get("labels", []), ensure_ascii=False),
                log.get("reporter_id"),
                log.get("reason"),
                float(log.get("created_at", time.time())),
            ),
        )

    def list_moderation(
        self, limit: int = 100, tenant_id: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        if limit <= 0:
            return []
        if tenant_id is None:
            rows = self._fetchall(
                "SELECT * FROM moderation_logs "
                "ORDER BY created_at DESC, id DESC LIMIT ?",
                (int(limit),),
            )
        else:
            rows = self._fetchall(
                "SELECT * FROM moderation_logs WHERE tenant_id = ? "
                "ORDER BY created_at DESC, id DESC LIMIT ?",
                (tenant_id, int(limit)),
            )
        return [
            {
                "id": row["id"],
                "tenant_id": row["tenant_id"],
                "content_type": row["content_type"],
                "content_id": row["content_id"],
                "action": row["action"],
                "labels": json.loads(row["labels"] or "[]"),
                "reporter_id": row["reporter_id"],
                "reason": row["reason"],
                "created_at": row["created_at"],
            }
            for row in rows
        ]

    def add_block(
        self, user_id: str, target_id: str, tenant_id: Optional[str] = None
    ) -> None:
        self._upsert(
            "blocks",
            ("tenant_id", "user_id", "target_id", "created_at"),
            ("tenant_id", "user_id", "target_id"),
            (tenant_id or "default", user_id, target_id, time.time()),
        )

    # -------------------------------------------------------------- embeddings
    def save_embedding(
        self, memory_id: str, model: str, vector: Sequence[float]
    ) -> None:
        self._upsert(
            "memory_embeddings",
            ("memory_id", "model", "vector", "updated_at"),
            "memory_id",
            (
                memory_id,
                model,
                json.dumps([float(value) for value in vector]),
                time.time(),
            ),
        )

    # -------------------------------------------------------------------- jobs
    def enqueue_job(self, job: Dict[str, Any]) -> Dict[str, Any]:
        value = self._normalize_job(job)
        self._upsert(
            "jobs",
            (
                "id",
                "tenant_id",
                "type",
                "payload",
                "status",
                "attempts",
                "max_attempts",
                "available_at",
                "locked_at",
                "error",
                "created_at",
                "updated_at",
            ),
            "id",
            self._job_params(value),
        )
        return value

    # --------------------------------------------------------------- webhooks
    def record_webhook_event(
        self,
        provider: str,
        event_id: str,
        tenant_id: str,
        event_type: str,
        payload: Dict[str, Any],
    ) -> bool:
        with self._lock:
            with self._connection.cursor() as cursor:
                cursor.execute(
                    "INSERT INTO webhook_events "
                    "(id, provider, event_id, tenant_id, type, payload, status, created_at) "
                    "VALUES (%s, %s, %s, %s, %s, %s, %s, %s) "
                    "ON CONFLICT (provider, event_id) DO NOTHING",
                    (
                        "wh_" + uuid.uuid4().hex[:16],
                        provider,
                        event_id,
                        tenant_id,
                        event_type,
                        json.dumps(payload, ensure_ascii=False),
                        "processed",
                        time.time(),
                    ),
                )
                return cursor.rowcount > 0

    # ------------------------------------------------------------- idempotency
    def save_idempotency(
        self,
        key: str,
        method: str,
        path: str,
        status: int,
        response: Dict[str, Any],
        body_hash: str = "",
        ttl: int = 86400,
    ) -> None:
        now = time.time()
        self._upsert(
            "idempotency_keys",
            ("key", "method", "path", "status", "response", "created_at", "body_hash", "expires_at"),
            "key",
            (
                key,
                method,
                path,
                int(status),
                json.dumps(response, ensure_ascii=False),
                now,
                body_hash,
                now + ttl,
            ),
        )

    # ------------------------------------------------------------------- DSAR
    def hard_delete_user_data(
        self, user_id: str, marker: Optional[Dict[str, Any]] = None
    ) -> Dict[str, int]:
        """Erase every row belonging to ``user_id``. DSAR only; no tombstones.

        The connection runs with ``autocommit=True``, so an explicit
        transaction block is required: the deletes, the idempotency-response
        sweep, and the optional ``marker`` event commit together or not at all.
        """

        statements = (
            (
                "embeddings",
                "DELETE FROM memory_embeddings WHERE memory_id IN "
                "(SELECT id FROM memories WHERE (meta::jsonb ->> 'user_id') = %s)",
                (user_id,),
            ),
            (
                "events",
                "DELETE FROM events WHERE type != 'dsar.erased' "
                "AND (session_id IN "
                "(SELECT id FROM conversations WHERE user_id = %s) "
                "OR (payload::jsonb ->> 'user_id') = %s)",
                (user_id, user_id),
            ),
            (
                "messages",
                "DELETE FROM messages WHERE conversation_id IN "
                "(SELECT id FROM conversations WHERE user_id = %s)",
                (user_id,),
            ),
            ("conversations", "DELETE FROM conversations WHERE user_id = %s", (user_id,)),
            (
                "memories",
                "DELETE FROM memories WHERE (meta::jsonb ->> 'user_id') = %s",
                (user_id,),
            ),
            ("relationships", "DELETE FROM relationships WHERE user_id = %s", (user_id,)),
            ("transactions", "DELETE FROM transactions WHERE user_id = %s", (user_id,)),
            (
                "moderation",
                "DELETE FROM moderation_logs WHERE reporter_id = %s",
                (user_id,),
            ),
            (
                "blocks",
                "DELETE FROM blocks WHERE user_id = %s",
                (user_id,),
            ),
            (
                "subscriptions",
                "DELETE FROM subscriptions WHERE user_id = %s",
                (user_id,),
            ),
            (
                "proactive",
                "DELETE FROM proactive_events WHERE user_id = %s",
                (user_id,),
            ),
        )

        erased: Dict[str, int] = {}
        with self._lock:
            with self._connection.transaction():
                with self._connection.cursor() as cursor:
                    cursor.execute(
                        "SELECT id FROM conversations WHERE user_id = %s",
                        (user_id,),
                    )
                    conversation_ids = [row["id"] for row in cursor.fetchall()]
                    cursor.execute(
                        "SELECT id FROM messages WHERE conversation_id IN "
                        "(SELECT id FROM conversations WHERE user_id = %s)",
                        (user_id,),
                    )
                    message_ids = [row["id"] for row in cursor.fetchall()]
                    for name, sql, params in statements:
                        cursor.execute(sql, params)
                        erased[name] = max(0, cursor.rowcount)
                    cursor.execute("SELECT key, response FROM idempotency_keys")
                    entries = []
                    for row in cursor.fetchall():
                        try:
                            response = json.loads(row["response"])
                        except (TypeError, ValueError):
                            # Keep rows that cannot be inspected: erase must
                            # never delete another user's cache on bad JSON.
                            continue
                        entries.append((row["key"], response))
                    keys = _idempotency_keys_for_user(
                        entries, user_id, conversation_ids, message_ids
                    )
                    for key in keys:
                        cursor.execute(
                            "DELETE FROM idempotency_keys WHERE key = %s",
                            (key,),
                        )
                    erased["idempotency"] = len(keys)
                    if marker is not None:
                        payload = dict(marker.get("payload") or {})
                        payload["erased"] = erased
                        cursor.execute(
                            upsert_sql(
                                "events",
                                ("id", "session_id", "type", "payload", "created_at"),
                                "id",
                            ).replace("?", "%s"),
                            (
                                marker.get("id")
                                or ("evt_" + uuid.uuid4().hex[:16]),
                                marker.get("session_id"),
                                marker["type"],
                                json.dumps(payload, ensure_ascii=False),
                                float(marker.get("created_at", time.time())),
                            ),
                        )
        return erased

