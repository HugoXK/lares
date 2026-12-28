"""Postgres repository adapter.

The adapter shares the `Repository` contract with `SqliteRepository` and is
verified by the same contract tests when ``LARES_TEST_POSTGRES_DSN`` is set.
It requires the optional ``psycopg`` dependency::

    pip install "lares[postgres]"

The SQL is deliberately conservative (TEXT, DOUBLE PRECISION, explicit upserts)
so it behaves the same as the SQLite reference.
"""

from __future__ import annotations

import hashlib
import json
import os
import queue
import re
import sys
import threading
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple, Union

from .dsar import ERASED_WEBHOOK_PAYLOAD, event_owner_predicate, normalise_scopes
from .errors import BadRequest
from .memory import Memory, memory_scope, memory_scope_id, memory_trust_tier
from .migrations import (
    POSTGRES_MIGRATION_STEPS,
    POSTGRES_V5_TABLE,
    POSTGRES_V6_TABLE,
    POSTGRES_V7_TABLE,
    pending_migrations,
    persona_spec_from_card,
    steps,
)
from .repository import (
    _USAGE_GROUP_BY,
    _USAGE_GROUP_BY_HELP,
    DEFAULT_MAX_FILTER_RESULTS,
    DEFAULT_MAX_IDS_PER_CALL,
    MIGRATION_LOCK_KEY,
    OUTBOX_FIELDS,
    MigrationLockBusy,
    SqliteRepository,
    _assert_evidence,
    _bulk_bound,
    _idempotency_keys_for_user,
    _json_references_user,
    _memory_input,
    _normalize_outbox_event,
    _normalize_turn_retrieval,
    _normalize_turn_trace,
    _normalize_usage_record,
    _outbox_event_type,
    _outbox_list_tenant,
    _outbox_since,
    _outbox_tenant,
    _PersonaBulkConflict,
    _proactive_ledger_record,
    _relationship_record,
    _usage_bucket,
    aging_sql_params,
    encode_stream_frame_payload,
    migration_checksum,
    migration_checksum_verdict,
    migration_lock_wait,
    model_price_changed,
    normalize_currency,
    normalize_model_price,
)
from .tracing import merge_trace_records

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
        tenant_id TEXT NOT NULL DEFAULT 'default',
        persona_version_id TEXT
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
        trust DOUBLE PRECISION NOT NULL DEFAULT 0.0,
        intimacy DOUBLE PRECISION NOT NULL DEFAULT 0.0,
        tension DOUBLE PRECISION NOT NULL DEFAULT 0.0,
        updated_at DOUBLE PRECISION NOT NULL DEFAULT 0.0,
        PRIMARY KEY (character_id, user_id)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS relationship_events (
        id TEXT PRIMARY KEY,
        character_id TEXT NOT NULL,
        user_id TEXT NOT NULL,
        type TEXT NOT NULL,
        delta_json TEXT NOT NULL,
        source_turn INTEGER NOT NULL,
        conversation_id TEXT,
        created_at DOUBLE PRECISION NOT NULL
    )
    """,
    # #29: a database opened before the migration step added the column still
    # has the three-column table, and Postgres resolves the index columns before
    # it consults ``IF NOT EXISTS`` -- so the add must come first or every open
    # of such a database dies in ``__init__`` before ``_migrate()`` can run.
    "ALTER TABLE relationship_events "
    "ADD COLUMN IF NOT EXISTS conversation_id TEXT",
    "CREATE UNIQUE INDEX IF NOT EXISTS idx_relationship_events_turn "
    "ON relationship_events(character_id, user_id, conversation_id, source_turn)",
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
    POSTGRES_V5_TABLE,
    POSTGRES_V6_TABLE,
    POSTGRES_V7_TABLE,
    # P01b-3 (#3): the outbox objects are created by migration step 8 now, on
    # the same checksummed ladder as every other table.
    """
    CREATE TABLE IF NOT EXISTS usage_records (
        id TEXT PRIMARY KEY,
        tenant_id TEXT NOT NULL DEFAULT 'default',
        user_id TEXT,
        character_id TEXT,
        conversation_id TEXT,
        turn_id TEXT,
        trace_id TEXT,
        attempt INTEGER NOT NULL DEFAULT 1,
        provider TEXT NOT NULL,
        model TEXT NOT NULL,
        prompt_tokens INTEGER NOT NULL DEFAULT 0,
        completion_tokens INTEGER NOT NULL DEFAULT 0,
        cached_tokens INTEGER NOT NULL DEFAULT 0,
        reasoning_tokens INTEGER NOT NULL DEFAULT 0,
        cost_micros INTEGER NOT NULL DEFAULT 0,
        currency TEXT NOT NULL DEFAULT 'usd',
        price_version TEXT NOT NULL,
        estimated INTEGER NOT NULL DEFAULT 1,
        status TEXT NOT NULL DEFAULT 'ok',
        error_class TEXT,
        latency_ms INTEGER NOT NULL DEFAULT 0,
        created_at DOUBLE PRECISION NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_usage_tenant_created "
    "ON usage_records(tenant_id, created_at)",
    "CREATE INDEX IF NOT EXISTS idx_usage_user_created "
    "ON usage_records(user_id, created_at)",
    "CREATE INDEX IF NOT EXISTS idx_usage_conversation "
    "ON usage_records(conversation_id, turn_id)",
    # #242 F1: both indexes are also part of steps 5/6 so their DDL is hashed,
    # but a guarded step never re-runs on an up-to-date database — a dropped
    # index, a partial restore or a pre-#230 database therefore stayed
    # index-less forever, and the drift detector cannot see DDL it never
    # hashed. Re-assert both on every open, exactly like the v7 behaviour.
    "CREATE INDEX IF NOT EXISTS idx_jobs_claim "
    "ON jobs(status, available_at)",
    "CREATE INDEX IF NOT EXISTS idx_webhook_tenant "
    "ON webhook_events(tenant_id, created_at)",
    """
    CREATE TABLE IF NOT EXISTS model_prices (
        model TEXT NOT NULL,
        version TEXT NOT NULL,
        input_per_mtok INTEGER NOT NULL DEFAULT 0,
        output_per_mtok INTEGER NOT NULL DEFAULT 0,
        cached_per_mtok INTEGER NOT NULL DEFAULT 0,
        currency TEXT NOT NULL DEFAULT 'usd',
        effective_at DOUBLE PRECISION NOT NULL DEFAULT 0,
        PRIMARY KEY (model, version)
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_model_prices_effective "
    "ON model_prices(model, effective_at)",
    "CREATE INDEX IF NOT EXISTS idx_usage_tenant_character_created "
    "ON usage_records(tenant_id, character_id, created_at)",
    """
    CREATE TABLE IF NOT EXISTS turn_traces (
        turn_id TEXT PRIMARY KEY,
        tenant_id TEXT NOT NULL DEFAULT 'default',
        user_id TEXT,
        conversation_id TEXT,
        turn INTEGER NOT NULL DEFAULT 0,
        trace_id TEXT NOT NULL,
        spans_json TEXT NOT NULL,
        prompt_hash TEXT,
        prompt_preview TEXT,
        status TEXT NOT NULL DEFAULT 'ok',
        created_at DOUBLE PRECISION NOT NULL,
        updated_at DOUBLE PRECISION NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_turn_traces_tenant_created "
    "ON turn_traces(tenant_id, created_at)",
    "CREATE INDEX IF NOT EXISTS idx_turn_traces_user_created "
    "ON turn_traces(user_id, created_at)",
    "CREATE INDEX IF NOT EXISTS idx_turn_traces_conversation "
    "ON turn_traces(conversation_id, turn)",
    "CREATE INDEX IF NOT EXISTS idx_turn_traces_trace "
    "ON turn_traces(trace_id)",
    """
    CREATE TABLE IF NOT EXISTS turn_retrievals (
        turn_id TEXT PRIMARY KEY,
        tenant_id TEXT NOT NULL DEFAULT 'default',
        user_id TEXT,
        conversation_id TEXT,
        turn INTEGER NOT NULL DEFAULT 0,
        query_hash TEXT NOT NULL,
        candidate_count INTEGER NOT NULL DEFAULT 0,
        selected_count INTEGER NOT NULL DEFAULT 0,
        truncated INTEGER NOT NULL DEFAULT 0,
        dense INTEGER NOT NULL DEFAULT 0,
        candidates_json TEXT NOT NULL,
        created_at DOUBLE PRECISION NOT NULL,
        updated_at DOUBLE PRECISION NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_turn_retrievals_tenant_created "
    "ON turn_retrievals(tenant_id, created_at)",
    "CREATE INDEX IF NOT EXISTS idx_turn_retrievals_user_created "
    "ON turn_retrievals(user_id, created_at)",
    "CREATE INDEX IF NOT EXISTS idx_turn_retrievals_conversation "
    "ON turn_retrievals(conversation_id, turn)",
    """
    CREATE TABLE IF NOT EXISTS memory_patterns (
        id TEXT PRIMARY KEY,
        tenant_id TEXT NOT NULL DEFAULT 'default',
        user_id TEXT NOT NULL,
        pattern TEXT NOT NULL,
        warning TEXT,
        created_at DOUBLE PRECISION NOT NULL,
        meta JSONB NOT NULL
    )
    """,
    "CREATE UNIQUE INDEX IF NOT EXISTS idx_memory_patterns_unique "
    "ON memory_patterns(tenant_id, user_id, pattern)",
    "CREATE INDEX IF NOT EXISTS idx_memory_patterns_user "
    "ON memory_patterns(tenant_id, user_id, created_at)",
    # #625 P07c-1: shared replay window (see repository.STREAM_REPLAY_SCHEMA).
    """
    CREATE TABLE IF NOT EXISTS stream_frames (
        tenant_id TEXT NOT NULL,
        turn_id TEXT NOT NULL,
        seq INTEGER NOT NULL,
        event TEXT NOT NULL,
        payload TEXT NOT NULL,
        created_at DOUBLE PRECISION NOT NULL,
        PRIMARY KEY (tenant_id, turn_id, seq)
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_stream_frames_created "
    "ON stream_frames(created_at)",
    """
    CREATE TABLE IF NOT EXISTS proactive_deliveries (
        id TEXT PRIMARY KEY, decision_id TEXT NOT NULL, tenant_id TEXT NOT NULL,
        user_id TEXT NOT NULL, character_id TEXT NOT NULL, channel TEXT NOT NULL,
        dedupe_key TEXT NOT NULL UNIQUE, state TEXT NOT NULL, attempts INTEGER NOT NULL,
        last_error TEXT, created_at DOUBLE PRECISION NOT NULL,
        delivered_at DOUBLE PRECISION
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_proactive_deliveries_tenant "
    "ON proactive_deliveries(tenant_id, created_at)",
    # #46 (P43): the quarantined upload and its scan evidence. Keyed per tenant
    # for dedupe and by uploader for DSAR erase; ``content`` is BYTEA here.
    """
    CREATE TABLE IF NOT EXISTS media_assets (
        id TEXT PRIMARY KEY, tenant_id TEXT NOT NULL,
        user_id TEXT NOT NULL DEFAULT '', sha256 TEXT NOT NULL, mime TEXT NOT NULL,
        size BIGINT NOT NULL, state TEXT NOT NULL,
        scan_labels TEXT NOT NULL DEFAULT '[]', decision TEXT NOT NULL DEFAULT '',
        decision_reason TEXT NOT NULL DEFAULT '', content BYTEA NOT NULL,
        created_at DOUBLE PRECISION NOT NULL, decided_at DOUBLE PRECISION,
        retention_until DOUBLE PRECISION NOT NULL,
        UNIQUE (tenant_id, sha256)
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_media_assets_tenant_state "
    "ON media_assets(tenant_id, state)",
    "CREATE INDEX IF NOT EXISTS idx_media_assets_retention "
    "ON media_assets(tenant_id, retention_until)",
    """
    CREATE TABLE IF NOT EXISTS scenes (
        id TEXT PRIMARY KEY, conversation_id TEXT NOT NULL, world_id TEXT,
        turn_policy TEXT NOT NULL, created_at DOUBLE PRECISION NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_scenes_conversation "
    "ON scenes(conversation_id)",
    """
    CREATE TABLE IF NOT EXISTS scene_members (
        scene_id TEXT NOT NULL, character_id TEXT NOT NULL,
        role TEXT NOT NULL, joined_at DOUBLE PRECISION NOT NULL,
        PRIMARY KEY (scene_id, character_id)
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_scene_members_character "
    "ON scene_members(character_id)",
    """
    CREATE TABLE IF NOT EXISTS inbox_items (
        id TEXT PRIMARY KEY,
        decision_id TEXT NOT NULL,
        tenant_id TEXT NOT NULL,
        user_id TEXT NOT NULL,
        character_id TEXT NOT NULL,
        created_at DOUBLE PRECISION NOT NULL,
        read_at DOUBLE PRECISION,
        dismissed_at DOUBLE PRECISION,
        snoozed_until DOUBLE PRECISION,
        state TEXT NOT NULL,
        UNIQUE (tenant_id, user_id, decision_id)
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_inbox_items_user "
    "ON inbox_items(tenant_id, user_id, created_at)",
    """
    CREATE TABLE IF NOT EXISTS persona_versions (
        id TEXT PRIMARY KEY,
        character_id TEXT NOT NULL,
        semver TEXT NOT NULL,
        spec_hash TEXT NOT NULL,
        spec_json TEXT NOT NULL,
        rules_hash TEXT NOT NULL,
        created_at DOUBLE PRECISION NOT NULL,
        created_by TEXT NOT NULL,
        notes TEXT NOT NULL
    )
    """,
    "CREATE UNIQUE INDEX IF NOT EXISTS idx_persona_versions_spec "
    "ON persona_versions(character_id, spec_hash) "
    "WHERE notes NOT LIKE 'rollback:%'",
    """
    CREATE TABLE IF NOT EXISTS persona_experiments (
        id TEXT PRIMARY KEY,
        character_id TEXT NOT NULL,
        name TEXT NOT NULL,
        definition_hash TEXT NOT NULL,
        definition_json TEXT NOT NULL,
        created_at DOUBLE PRECISION NOT NULL,
        created_by TEXT NOT NULL,
        UNIQUE(character_id, name)
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_persona_experiments_character "
    "ON persona_experiments(character_id, created_at)",
    """
    CREATE TABLE IF NOT EXISTS persona_exposures (
        id TEXT PRIMARY KEY,
        experiment_id TEXT NOT NULL,
        conversation_id TEXT NOT NULL,
        arm TEXT NOT NULL,
        persona_version_id TEXT NOT NULL,
        algorithm TEXT NOT NULL,
        experiment_hash TEXT NOT NULL,
        created_at DOUBLE PRECISION NOT NULL,
        UNIQUE(experiment_id, conversation_id)
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_persona_exposures_conversation "
    "ON persona_exposures(conversation_id, created_at)",
    """
    CREATE TABLE IF NOT EXISTS voice_exemplars (
        id TEXT PRIMARY KEY,
        character_id TEXT NOT NULL,
        scene_tags TEXT NOT NULL,
        text TEXT NOT NULL,
        source TEXT NOT NULL,
        consent INTEGER NOT NULL,
        style_json TEXT NOT NULL,
        created_at DOUBLE PRECISION NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_voice_exemplars_character "
    "ON voice_exemplars(character_id, scene_tags)",
]
#: The advisory key that serialises every ledger append (#47). ``seq`` is
#: allocated globally (``MAX(seq) + 1`` over the whole table), so the lock must
#: be global too: a per-tenant key lets two tenants appending through two
#: replicas read the same maximum and collide on the primary key. Over-
#: serialising every append is the cost of a sequence that is global by design.
AUDIT_SEQ_LOCK_KEY = 0x4C4152455331  # "LARES1"

TRUNCATE_TABLES = (
    "memories, messages, conversations, characters, relationships, lar_state, "
    "events, proactive_events, subscriptions, transactions, moderation_logs, "
    "blocks, idempotency_keys, jobs, webhook_events, webhook_endpoints, "
    "webhook_deliveries, memory_embeddings, "
    "outbox, outbox_consumers, usage_records, model_prices, turn_traces, "
    "turn_records, rate_limit_buckets, concurrency_leases, turn_retrievals, "
    "memory_patterns, "
    "api_keys, proactive_prefs, write_decisions, episodes, episode_memories, "
    "queue_tenants, lore_entries, memory_shares, proactive_deliveries, scenes, "
    "scene_members, inbox_items, memory_approvals, leases, feature_flags, stream_frames, "
    "proactive_decisions, proactive_outcomes, persona_versions, worlds, "
    "world_facts, character_knowledge, relationship_events, "
    "audit_ledger, voice_exemplars, media_assets, media_reviews, "
    "persona_experiments, persona_exposures"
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


#: pgvector indexes a fixed-dimension vector, so each dimension gets its own
#: partial index. Pure, so the plan is testable without a server.
EMBEDDING_INDEX_KINDS = ("hnsw", "ivfflat")
MAX_EMBEDDING_DIM = 2000
MAX_IVFFLAT_LISTS = 32768
HNSW_M_MIN, HNSW_M_MAX = 2, 100
HNSW_EF_CONSTRUCTION_MIN, HNSW_EF_CONSTRUCTION_MAX = 4, 1000


def embedding_index_ddl(
    dimension: int,
    *,
    tenant_id: Optional[str] = None,
    kind: str = "hnsw",
    lists: int = 100,
    concurrent: bool = True,
    m: int = 16,
    ef_construction: int = 64,
) -> Tuple[str, str]:
    """Validate the knobs and render ``(index_name, ddl)`` for one dimension.

    With ``tenant_id`` the index is a partial index for that tenant alone. The
    name carries a deterministic digest of the id, and the predicate carries the
    id as an escaped literal, so a hostile tenant id reaches neither the
    identifier nor the SQL syntax.
    """

    name_kind = str(kind or "").strip().lower()
    if name_kind not in EMBEDDING_INDEX_KINDS:
        raise ValueError(
            "embedding index kind must be one of " + ", ".join(EMBEDDING_INDEX_KINDS)
        )
    dim = int(dimension)
    if dim < 1 or dim > MAX_EMBEDDING_DIM:
        raise ValueError(
            f"embedding index dimension must be 1..{MAX_EMBEDDING_DIM}, got {dim}"
        )
    count = int(lists)
    if name_kind == "ivfflat" and (count < 1 or count > MAX_IVFFLAT_LISTS):
        raise ValueError(
            f"ivfflat lists must be 1..{MAX_IVFFLAT_LISTS}, got {count}"
        )
    suffix = ""
    predicate = f"WHERE embedding_dim = {dim}"
    if tenant_id is not None:
        tenant = str(tenant_id)
        if not tenant.strip():
            raise ValueError("embedding index tenant_id must not be empty")
        digest = hashlib.sha256(tenant.encode("utf-8")).hexdigest()[:12]
        suffix = f"_t{digest}"
        literal = tenant.replace("'", "''")
        predicate = f"WHERE tenant_id = '{literal}' AND embedding_dim = {dim}"
    name = f"idx_memory_embeddings_{name_kind}_{dim}{suffix}"
    modifier = "CONCURRENTLY " if concurrent else ""
    if name_kind == "ivfflat":
        with_clause = f"WITH (lists = {count}) "
    else:
        try:
            hnsw_m = int(m)
            hnsw_ef_construction = int(ef_construction)
        except (TypeError, ValueError) as error:
            raise ValueError(
                "hnsw m and ef_construction must be integers"
            ) from error
        if not HNSW_M_MIN <= hnsw_m <= HNSW_M_MAX:
            raise ValueError(
                f"hnsw m must be {HNSW_M_MIN}..{HNSW_M_MAX}, got {hnsw_m}"
            )
        if not (
            HNSW_EF_CONSTRUCTION_MIN
            <= hnsw_ef_construction
            <= HNSW_EF_CONSTRUCTION_MAX
        ):
            raise ValueError(
                "hnsw ef_construction must be "
                f"{HNSW_EF_CONSTRUCTION_MIN}..{HNSW_EF_CONSTRUCTION_MAX}, "
                f"got {hnsw_ef_construction}"
            )
        with_clause = (
            f"WITH (m = {hnsw_m}, ef_construction = {hnsw_ef_construction}) "
        )
    ddl = (
        f"CREATE INDEX {modifier}IF NOT EXISTS {name} "
        f"ON memory_embeddings USING {name_kind} "
        f"((\"vector\"::vector({dim})) vector_cosine_ops) "
        f"{with_clause}"
        f"{predicate}"
    )
    return name, ddl


# --------------------------------------------------------------- connection pool
# #57 P54: one long-lived connection is not safe behind a transaction-mode
# pooler - it pins the backend to whatever database the pooler picked, and a
# process that grows a second worker has no ceiling. The pool is stdlib only so
# the core keeps its zero-dependency promise.
POOL_SIZE_ENV = "LARES_PG_POOL_SIZE"
POOL_TIMEOUT_ENV = "LARES_PG_POOL_TIMEOUT"
POOL_MODE_ENV = "LARES_PG_POOL_MODE"
DEFAULT_POOL_SIZE = 5
DEFAULT_POOL_TIMEOUT = 5.0
POOL_MODES = ("session", "transaction")


class PoolTimeout(RuntimeError):
    """No connection became available within ``LARES_PG_POOL_TIMEOUT``."""

    def __init__(self, size: int, timeout: float) -> None:
        super().__init__(
            f"postgres pool exhausted: all {size} connections are in use after "
            f"{timeout:g}s ({POOL_SIZE_ENV}/{POOL_TIMEOUT_ENV}); raise the size or "
            f"shorten the leases"
        )
        self.size = size
        self.timeout = timeout


@dataclass(frozen=True)
class PoolSettings:
    """What the pool will do, resolved from the environment and validated once."""

    size: int = DEFAULT_POOL_SIZE
    timeout: float = DEFAULT_POOL_TIMEOUT
    mode: str = "session"

    def describe(self) -> str:
        return (
            f"postgres pool: size={self.size} timeout={self.timeout:g}s mode={self.mode}"
        )


def pool_settings(environ: Optional[Mapping[str, str]] = None) -> PoolSettings:
    """Read and validate the three knobs; a bad value is refused, never defaulted."""

    env = os.environ if environ is None else environ

    raw_size = str(env.get(POOL_SIZE_ENV, DEFAULT_POOL_SIZE)).strip()
    try:
        size = int(raw_size)
    except ValueError:
        raise BadRequest(f"{POOL_SIZE_ENV} must be an integer, got {raw_size!r}") from None
    if size < 1:
        raise BadRequest(f"{POOL_SIZE_ENV} must be at least 1, got {size}")

    raw_timeout = str(env.get(POOL_TIMEOUT_ENV, DEFAULT_POOL_TIMEOUT)).strip()
    try:
        timeout = float(raw_timeout)
    except ValueError:
        raise BadRequest(
            f"{POOL_TIMEOUT_ENV} must be a number of seconds, got {raw_timeout!r}"
        ) from None
    if timeout <= 0:
        raise BadRequest(f"{POOL_TIMEOUT_ENV} must be greater than 0, got {timeout:g}")

    mode = str(env.get(POOL_MODE_ENV, "session")).strip().lower() or "session"
    if mode not in POOL_MODES:
        raise BadRequest(
            f"{POOL_MODE_ENV} must be one of {', '.join(POOL_MODES)}, got {mode!r}"
        )
    return PoolSettings(size=size, timeout=timeout, mode=mode)


class _ConnectionPool:
    """A bounded, blocking pool of connections that are always returned.

    ``acquire`` blocks at most ``timeout`` seconds and then raises
    ``PoolTimeout`` naming the size, so the failure says what to change instead
    of looking like a hang. ``release`` never raises: a connection whose
    ``close`` fails is dropped, because losing a connection must not take down
    the request that was only trying to give it back.
    """

    def __init__(self, connect: Any, size: int, timeout: float) -> None:
        self._connect = connect
        self._size = size
        self._timeout = timeout
        self._idle: "queue.LifoQueue[Any]" = queue.LifoQueue()
        self._lock = threading.Lock()
        self._created = 0
        self._in_use = 0
        self._closed = False

    def acquire(self) -> Any:
        deadline = time.monotonic() + self._timeout
        while True:
            with self._lock:
                if self._closed:
                    raise RuntimeError("the postgres pool is closed")
            try:
                connection = self._idle.get_nowait()
            except queue.Empty:
                with self._lock:
                    room = self._created < self._size
                    if room:
                        self._created += 1
                if room:
                    try:
                        connection = self._connect()
                    except BaseException:
                        with self._lock:
                            self._created -= 1
                        raise
                    with self._lock:
                        self._in_use += 1
                    return connection
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise PoolTimeout(self._size, self._timeout) from None
                try:
                    connection = self._idle.get(timeout=remaining)
                except queue.Empty:
                    raise PoolTimeout(self._size, self._timeout) from None
            with self._lock:
                self._in_use += 1
            return connection

    def release(self, connection: Any) -> None:
        with self._lock:
            self._in_use = max(0, self._in_use - 1)
            closed = self._closed
        if closed:
            self._discard(connection)
            return
        self._idle.put(connection)

    def _discard(self, connection: Any) -> None:
        try:
            connection.close()
        except Exception:  # pragma: no cover - a failing close is already lost
            pass

    def recycle(self, connect: Any = None) -> None:
        """Drop idle connections and optionally change how new ones are made.

        This is what a credential rotation needs, and it is also how a test
        replaces every connection with a failing proxy: the pool hands out
        nothing that predates the call.
        """

        with self._lock:
            if connect is not None:
                self._connect = connect
        while True:
            try:
                self._discard(self._idle.get_nowait())
            except queue.Empty:
                return

    def close(self) -> None:
        with self._lock:
            self._closed = True
        while True:
            try:
                self._discard(self._idle.get_nowait())
            except queue.Empty:
                return

    def stats(self) -> Dict[str, int]:
        with self._lock:
            return {
                "size": self._size,
                "created": self._created,
                "in_use": self._in_use,
            }


class PostgresRepository(SqliteRepository):
    """Durable Postgres adapter sharing the SQLite contract."""

    _BULK_MEMORY_TENANT_SQL = (
        "CASE WHEN COALESCE((m.meta::jsonb ->> 'character_id'), '') = '' "
        "THEN COALESCE(NULLIF((m.meta::jsonb ->> 'tenant_id'), ''), 'default') "
        "ELSE COALESCE(NULLIF((SELECT c.tenant_id FROM characters c "
        "WHERE c.id = (m.meta::jsonb ->> 'character_id')), ''), 'default') END"
    )
    _BULK_MEMORY_LOCK_SQL = " FOR UPDATE"

    def __init__(
        self,
        dsn: str,
        *,
        apply_migrations: bool = True,
        at_rest: Optional[Any] = None,
        embedding_hnsw_ef_search: int = 40,
        max_ids_per_call: int = DEFAULT_MAX_IDS_PER_CALL,
        max_filter_results: int = DEFAULT_MAX_FILTER_RESULTS,
    ) -> None:
        self.max_ids_per_call = _bulk_bound("max_ids_per_call", max_ids_per_call)
        self.max_filter_results = _bulk_bound(
            "max_filter_results", max_filter_results
        )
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
        self._at_rest = at_rest
        try:
            self._embedding_hnsw_ef_search = int(embedding_hnsw_ef_search)
        except (TypeError, ValueError) as error:
            raise ValueError(
                "embedding_hnsw_ef_search must be an integer >= 1"
            ) from error
        if self._embedding_hnsw_ef_search < 1:
            raise ValueError("embedding_hnsw_ef_search must be an integer >= 1")
        self._transaction_depth = 0
        self._local = threading.local()
        self.pool = pool_settings()
        self._drr_ready: Optional[bool] = None
        options: Dict[str, Any] = {"row_factory": dict_row, "autocommit": True}
        if self.pool.mode == "transaction":
            # A transaction-mode pooler cannot keep a server-side PREPARE, so
            # psycopg must never emit one (#57).
            options["prepare_threshold"] = None

        def connect() -> Any:
            return psycopg.connect(dsn, **options)

        self._connections = _ConnectionPool(
            connect, self.pool.size, self.pool.timeout
        )
        print(self.pool.describe(), file=sys.stderr)
        # #224 review: one drift line per version per open, not per migrate.
        self._reported_drift: set[int] = set()
        if apply_migrations:
            try:
                self._migrate()
            except BaseException:
                # A refused migration leaves an unusable repository; do not
                # leak the pool (or its server-side advisory lock) on the way
                # out. ``close`` never raises, so the original error survives.
                self._connections.close()
                raise
        # #461: one probe per open, one line, and every read decides from the
        # recorded answer. The extension is either there or it is not; asking
        # per query would pay a catalog read on the retrieval path and could
        # answer differently mid-process.
        self._embedding_mode: str = self._probe_embedding_index_mode()
        print(
            "lares: embedding index mode "
            f"{self._embedding_mode} "
            f"(pgvector {'available' if self._embedding_mode == 'pgvector' else 'absent'})",
            file=sys.stderr,
        )

    # ------------------------------------------------------------- connection
    @contextmanager
    def _lease(self) -> Iterator[Any]:
        """One connection, released even when the body raises.

        Inside a transaction the thread already holds a connection and the
        lease reuses it: acquiring a second one would deadlock a pool of size
        one, which is exactly the size the tests use.
        """

        pinned = getattr(self._local, "connection", None)
        if pinned is not None:
            yield pinned
            return
        connection = self._connections.acquire()
        try:
            yield connection
        finally:
            self._connections.release(connection)

    @contextmanager
    def _transaction_scope(self) -> Iterator[Any]:
        """A transaction block that pins its connection for the whole block."""

        pinned = getattr(self._local, "connection", None)
        if pinned is not None:
            with pinned.transaction():
                yield pinned
            return
        with self._lease() as connection:
            self._local.connection = connection
            try:
                with connection.transaction():
                    yield connection
            finally:
                self._local.connection = None

    def pool_status(self) -> Dict[str, Any]:
        """Facts ``lares db check`` reports about this process's pool (#57)."""

        return {
            "size": self.pool.size,
            "timeout": self.pool.timeout,
            "mode": self.pool.mode,
            **self._connections.stats(),
        }

    def close(self) -> None:
        self._connections.close()

    def _migrate(self) -> None:
        """Apply the Postgres steps while holding the advisory lock (#226)."""

        if not self._acquire_migration_lock(migration_lock_wait()):
            raise MigrationLockBusy(
                "migration lock busy: another process is migrating"
            )
        try:
            self._apply_migrations()
        finally:
            self._release_migration_lock()

    def _acquire_migration_lock(self, wait: float) -> bool:
        """``pg_try_advisory_lock`` polled for up to ``wait`` seconds (#226).

        Postgres has no deadline on a blocking ``pg_advisory_lock`` long enough
        to be safe at startup, so the try form is polled and the caller decides
        what a timeout means.
        """

        deadline = time.monotonic() + wait
        while True:
            row = self._fetchone(
                "SELECT pg_try_advisory_lock(?) AS locked",
                (MIGRATION_LOCK_KEY,),
            )
            if row and row["locked"] is True:
                return True
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.05)

    def _release_migration_lock(self) -> None:
        self._fetchall(
            "SELECT pg_advisory_unlock(?) AS released",
            (MIGRATION_LOCK_KEY,),
        )

    def _apply_migrations(self) -> None:
        # #232: validate before the bootstrap statements, same contract as the
        # SQLite adapter: a broken registry runs no SQL at all.
        registry = steps()
        with self._lock:
            with self._lease() as connection, connection.cursor() as cursor:
                for statement in POSTGRES_SCHEMA:
                    cursor.execute(statement)
                self._ensure_checksum_column(cursor)
                # #206: additive, unversioned column on databases that
                # predate it; replayed on every open like the index
                # re-asserts above.
                cursor.execute(
                    "ALTER TABLE usage_records "
                    "ADD COLUMN IF NOT EXISTS currency TEXT NOT NULL DEFAULT 'usd'"
                )
                cursor.execute(
                    "SELECT MAX(version) AS version FROM schema_migrations"
                )
                current_row = cursor.fetchone()
                current = int((current_row or {}).get("version") or 0)
                # P01b-3 (#3): a database built before the outbox had a
                # Postgres step carries both tables but no v8 row. Adoption is
                # safe only because the step's own post-check proves the shape
                # first; a missing table still fails loudly here.
                self._adopt_legacy_steps(connection, cursor, registry, current)
                # #232: the same one-walk registry as SQLite. A recorded
                # version is never re-run, which is why the two index
                # re-asserts live in POSTGRES_SCHEMA (``#242``), replayed on
                # every open, instead of relying on a guarded step.
                for step in registry:
                    if not step.postgres_statements or step.version <= current:
                        continue
                    # #397 review: ``autocommit`` commits each statement, so
                    # recording before the check made a refused shape durable:
                    # the next open saw MAX(version) at the step and skipped it.
                    # The step now runs its SQL, proves the post-condition and
                    # only then records the row, all inside one explicit
                    # transaction. A refused step leaves neither its effects
                    # nor its version behind.
                    with connection.transaction():
                        step.up(cursor)
                        step.post_check(cursor)
                        self._record_postgres_migration(cursor, step.version)
                self._report_postgres_schema_drift(cursor)

    def _ensure_checksum_column(self, cursor: Any) -> None:
        """Add the nullable column once, guarded like the other ALTERs (#224)."""
        cursor.execute(
            "SELECT 1 FROM information_schema.columns "
            "WHERE table_schema = current_schema() "
            "AND table_name = 'schema_migrations' AND column_name = 'checksum'"
        )
        if cursor.fetchone() is None:
            cursor.execute(
                "ALTER TABLE schema_migrations ADD COLUMN checksum TEXT"
            )

    def _adopt_legacy_steps(
        self, connection: Any, cursor: Any, registry: Any, current: int
    ) -> None:
        """Record a step a pre-ladder baseline already built (#3).

        Only a step with a post-check and with Postgres text is adopted, and
        only below the recorded tip: the check has to prove the objects exist
        before the row can claim the step ran. A failing check aborts the open
        inside its transaction, the same loud failure ``db migrate`` gives.
        """

        cursor.execute("SELECT version FROM schema_migrations")
        recorded = {int(row["version"]) for row in cursor.fetchall()}
        for step in registry:
            if (
                step.version > current
                or step.version in recorded
                or not step.postgres_statements
                or step.check_fn is None
            ):
                continue
            with connection.transaction():
                step.post_check(cursor)
                self._record_postgres_migration(cursor, step.version)

    def _record_postgres_migration(self, cursor: Any, version: int) -> None:
        cursor.execute(
            "INSERT INTO schema_migrations (version, applied_at, checksum) "
            "VALUES (%s, %s, %s) ON CONFLICT (version) DO NOTHING",
            (
                version,
                time.time(),
                migration_checksum(POSTGRES_MIGRATION_STEPS[version]),
            ),
        )

    def _report_postgres_schema_drift(self, cursor: Any) -> None:
        """Same contract as SQLite: one stderr line, no repair, still open."""
        cursor.execute(
            "SELECT version, checksum FROM schema_migrations ORDER BY version"
        )
        for row in cursor.fetchall():
            version = int(row["version"])
            if version in self._reported_drift:
                continue
            if (
                migration_checksum_verdict(
                    version, row["checksum"], POSTGRES_MIGRATION_STEPS
                )
                != "drift"
            ):
                continue
            expected = migration_checksum(POSTGRES_MIGRATION_STEPS[version])
            self._reported_drift.add(version)
            print(
                f"schema drift: version {int(row['version'])} "
                f"recorded {row['checksum']} expected {expected}",
                file=sys.stderr,
            )

    def reset(self) -> None:
        with self._lock:
            with self._lease() as connection, connection.cursor() as cursor:
                cursor.execute(f"TRUNCATE {TRUNCATE_TABLES}")

    def _execute(self, sql: str, params: Sequence[Any] = ()) -> None:
        with self._lock:
            with self._lease() as connection, connection.cursor() as cursor:
                cursor.execute(sql.replace("?", "%s"), params)

    def _audit_serialize(self, tenant_id: str) -> None:
        """Serialise the ledger's ``seq`` allocation with one global lock (#47).

        Two things must be held together: the tenant tail read (``prev_hash``)
        and the global ``MAX(seq) + 1``. ``SELECT ... FOR UPDATE`` cannot lock a
        tail row that does not exist, so the first two appends of a tenant would
        both read :data:`GENESIS`; and because ``seq`` is global, a per-tenant
        lock would let two tenants on two replicas read the same maximum and
        collide on the primary key. One constant advisory key covers both, is
        held to the end of the transaction and released even when the insert
        fails. ``tenant_id`` stays in the signature because SQLite's
        ``BEGIN IMMEDIATE`` path has the same call shape.
        """

        self._execute("SELECT pg_advisory_xact_lock(?)", (AUDIT_SEQ_LOCK_KEY,))

    def _execute_count(self, sql: str, params: Sequence[Any] = ()) -> int:
        with self._lock:
            with self._lease() as connection, connection.cursor() as cursor:
                cursor.execute(sql.replace("?", "%s"), params)
                return max(0, cursor.rowcount)

    def _fetchone(self, sql: str, params: Sequence[Any] = ()) -> Optional[Dict[str, Any]]:
        with self._lock:
            with self._lease() as connection, connection.cursor() as cursor:
                cursor.execute(sql.replace("?", "%s"), params)
                return cursor.fetchone()

    def _fetchall(self, sql: str, params: Sequence[Any] = ()) -> List[Dict[str, Any]]:
        with self._lock:
            with self._lease() as connection, connection.cursor() as cursor:
                cursor.execute(sql.replace("?", "%s"), params)
                return list(cursor.fetchall())

    def _run_ddl(self, sql: str) -> None:
        """Run DDL without the adapter lock, so reads keep flowing.

        ``CREATE INDEX CONCURRENTLY`` must not hold the per-process lock for
        the length of a table build: reads use their own pooled connection.
        """

        with self._lease() as connection, connection.cursor() as cursor:
            cursor.execute(sql)

    def _schema_table_exists(self) -> bool:
        rows = self._fetchall(
            "SELECT 1 FROM information_schema.tables "
            "WHERE table_schema = current_schema() "
            "AND table_name = 'schema_migrations'"
        )
        return bool(rows)

    def _recorded_versions(self) -> Optional[List[int]]:
        """Versions in ``schema_migrations``, or ``None`` when the table is absent."""

        if not self._schema_table_exists():
            return None
        return [
            int(row["version"])
            for row in self._fetchall(
                "SELECT version FROM schema_migrations ORDER BY version"
            )
        ]

    def pending_migrations(self) -> List[Dict[str, Any]]:
        """Postgres steps ``schema_migrations`` does not record yet (#225)."""

        recorded = self._recorded_versions()
        return pending_migrations(
            () if recorded is None else recorded, sorted(POSTGRES_MIGRATION_STEPS)
        )

    @classmethod
    def migration_plan(cls, dsn: str) -> Dict[str, Any]:
        """``{"current": int, "pending": [...]}`` without migrating (#225)."""

        repository = cls(dsn, apply_migrations=False)
        try:
            recorded = repository._recorded_versions()
        finally:
            repository.close()
        if recorded is None:
            return {
                "current": 0,
                "pending": pending_migrations(
                    (), sorted(POSTGRES_MIGRATION_STEPS)
                ),
            }
        return {
            "current": max(recorded, default=0),
            "pending": pending_migrations(
                recorded, sorted(POSTGRES_MIGRATION_STEPS)
            ),
        }

    # P06f (#8): the same three-method repair contract as SQLite, with the
    # Postgres placeholder and conflict syntax.
    def recorded_migrations(self) -> List[Dict[str, Any]]:
        return [
            {"version": int(row["version"]), "checksum": row["checksum"]}
            for row in self._fetchall(
                "SELECT version, checksum FROM schema_migrations ORDER BY version"
            )
        ]

    def record_migration_row(
        self, version: int, name: str, checksum: str, applied_at: float
    ) -> None:
        del name  # the Postgres ledger records version, time and digest only.
        self._execute(
            "INSERT INTO schema_migrations (version, applied_at, checksum) "
            "VALUES (%s, %s, %s) ON CONFLICT (version) DO NOTHING",
            (int(version), float(applied_at), str(checksum)),
        )

    def set_migration_checksum(self, version: int, checksum: str) -> None:
        self._execute_count(
            "UPDATE schema_migrations SET checksum = %s WHERE version = %s",
            (str(checksum), int(version)),
        )

    def schema_status(self) -> Dict[str, Any]:
        """Schema facts ``lares db check`` reports (#105).

        ``SqliteRepository.schema_status`` enumerates ``sqlite_master``, which
        Postgres does not have, and the CLI cannot tell the adapters apart by
        attribute presence — so this adapter answers for itself through the
        Postgres catalog. Postgres keeps its own forward-only migration list,
        including its own v8 outbox step (#3), so its latest version is its own
        tip and it has no pending step to report.
        """
        names = {
            row["table_name"]
            for row in self._fetchall(
                "SELECT table_name FROM information_schema.tables "
                "WHERE table_schema = current_schema()"
            )
        }
        version = self.schema_version()
        return {
            "schema_version": version,
            "latest_version": version,
            "pending_steps": 0,
            "outbox_tables": [
                name for name in ("outbox", "outbox_consumers") if name in names
            ],
            # #57: the mode is reported here as well as logged at startup, so a
            # deployment cannot believe it is on a transaction pooler while the
            # process opened session connections.
            "pool": self.pool_status(),
            # #224: one verdict per recorded step; every key above is unchanged.
            "migrations": [
                {
                    "version": int(row["version"]),
                    "checksum": migration_checksum_verdict(
                        row["version"], row["checksum"], POSTGRES_MIGRATION_STEPS
                    ),
                }
                for row in self._fetchall(
                    "SELECT version, checksum FROM schema_migrations "
                    "ORDER BY version"
                )
            ],
        }

    @contextmanager
    def transaction(self) -> Iterator["PostgresRepository"]:
        """One real transaction; the SQLite override sends BEGIN IMMEDIATE.

        The depth check is inside the lock: ``_transaction_depth`` is shared by
        the repository, so a second thread must wait for the first transaction
        to finish rather than read another thread's depth as a nested call.
        ``_lock`` is reentrant, so a real nested call still raises.
        """

        with self._lock:
            if self._transaction_depth:
                raise RuntimeError(
                    "nested repository transactions are not supported"
                )
            with self._transaction_scope():
                self._transaction_depth = 1
                try:
                    yield self
                finally:
                    self._transaction_depth = 0

    def _upsert(
        self,
        table: str,
        columns: Sequence[str],
        conflict: Union[str, Sequence[str]],
        values: Sequence[Any],
    ) -> None:
        self._execute(upsert_sql(table, columns, conflict), values)

    # -------------------------------------------------------------- characters
    _PERSONA_INSERT_IGNORE = (
        "INSERT INTO persona_versions "
        "(id, character_id, semver, spec_hash, spec_json, rules_hash, "
        "created_at, created_by, notes) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?) "
        "ON CONFLICT DO NOTHING"
    )
    _PERSONA_EXPERIMENT_INSERT_IGNORE = (
        "INSERT INTO persona_experiments "
        "(id, character_id, name, definition_hash, definition_json, "
        "created_at, created_by) VALUES (?, ?, ?, ?, ?, ?, ?) "
        "ON CONFLICT DO NOTHING"
    )
    _PERSONA_EXPOSURE_INSERT_IGNORE = (
        "INSERT INTO persona_exposures "
        "(id, experiment_id, conversation_id, arm, persona_version_id, "
        "algorithm, experiment_hash, created_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT DO NOTHING"
    )

    def lock_persona_experiment(self, character_id: str, name: str) -> None:
        """Serialise one definition's create-or-reuse across connections."""
        self._fetchone(
            "SELECT pg_advisory_xact_lock(hashtext(?))",
            (f"persona-experiment:{character_id}:{name}",),
        )

    def _lock_persona_character(self, character_id: str) -> None:
        # #28: a reviewed apply reads the current base, then inserts; two
        # connections can otherwise both pass the base check and create
        # different versions with the same semver. Held to transaction end.
        self._fetchone(
            "SELECT pg_advisory_xact_lock(hashtext(?))",
            (f"persona-patch:{character_id}",),
        )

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
        self.save_persona_version(
            character_id=character["id"],
            spec=persona_spec_from_card(character.get("card")),
            notes="character saved",
        )

    # ------------------------------------------------------------ conversations
    def save_conversation_turn(
        self, conversation_id: str, *, tenant_id: str, turn: int
    ) -> bool:
        return self._execute_count(
            "UPDATE conversations SET turn = ?, "
            "persona_version_id = CASE WHEN persona_version_id IS NULL THEN ("
            "SELECT id FROM persona_versions "
            "WHERE character_id = conversations.character_id "
            "ORDER BY created_at DESC, id DESC LIMIT 1) "
            "ELSE persona_version_id END "
            "WHERE id = ? AND tenant_id = ?",
            (int(turn), conversation_id, str(tenant_id or "default")),
        ) > 0

    def compare_and_set_conversation_persona(self, conversation_id: str, *, tenant_id: str, expected: Optional[str], target: str) -> bool:
        return self._execute_count(
            "UPDATE conversations SET persona_version_id = ? "
            "WHERE id = ? AND tenant_id = ? "
            "AND persona_version_id IS NOT DISTINCT FROM ?",
            (target, conversation_id, str(tenant_id or "default"), expected),
        ) > 0

    def bulk_upgrade_conversation_persona(
        self, character_id: str, *, tenant_id: str,
        expected: Mapping[str, Optional[str]], target: str,
    ) -> bool:
        try:
            with self.transaction():
                for conversation_id in sorted(expected):
                    if not self._execute_count(
                        "UPDATE conversations SET persona_version_id = ? "
                        "WHERE id = ? AND tenant_id = ? AND character_id = ? "
                        "AND persona_version_id IS NOT DISTINCT FROM ?",
                        (target, str(conversation_id),
                         str(tenant_id or "default"), character_id,
                         expected[conversation_id]),
                    ):
                        raise _PersonaBulkConflict(str(conversation_id))
        except _PersonaBulkConflict:
            return False
        return True

    def save_conversation(self, conversation: Dict[str, Any]) -> None:
        pin = self._resolve_conversation_pin(conversation)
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
                "persona_version_id",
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
                pin,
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

    def append_message_if_conversation_exists(
        self, message: Dict[str, Any]
    ) -> bool:
        """Append only while the conversation row is still there (#582).

        Same shape as the SQLite adapter: the predicate travels with the
        insert, so the store evaluates both rather than trusting a read the
        caller took earlier. An erase that already committed makes the
        ``WHERE EXISTS`` false and nothing is written.

        The residual this statement does not cover on this adapter is ordering,
        not the predicate: a concurrent erase whose ``messages`` sweep has
        already run inside its transaction can commit after this insert and
        leave the row orphaned. Closing that needs a foreign key on
        ``messages.conversation_id`` with ``ON DELETE CASCADE``, which is a
        schema change plus an ADR, so it is filed rather than smuggled in here.
        """

        return (
            self._execute_count(
                "INSERT INTO messages "
                "(id, conversation_id, role, text, turn, engine, created_at, meta) "
                "SELECT ?, ?, ?, ?, ?, ?, ?, ? "
                "WHERE EXISTS (SELECT 1 FROM conversations WHERE id = ?) "
                "ON CONFLICT (id) DO UPDATE SET conversation_id = EXCLUDED.conversation_id, "
                "role = EXCLUDED.role, text = EXCLUDED.text, turn = EXCLUDED.turn, "
                "engine = EXCLUDED.engine, created_at = EXCLUDED.created_at, "
                "meta = EXCLUDED.meta",
                (
                    message["id"],
                    message["conversation_id"],
                    message["role"],
                    message["text"],
                    int(message.get("turn", 0)),
                    message.get("engine"),
                    float(message["created_at"]),
                    json.dumps(message.get("meta", {}), ensure_ascii=False),
                    message["conversation_id"],
                ),
            )
            > 0
        )

    def replace_messages(
        self, conversation_id: str, messages: Sequence[Dict[str, Any]]
    ) -> bool:
        """Replace the list only while the conversation row is still there.

        ``#583``: the route reads the messages, calls the model, then writes
        the list back. The existence check is taken under the same transaction
        that writes, and the row lock (``FOR UPDATE``) makes a concurrent
        ``hard_delete_user_data`` either commit first -- no row, nothing
        written, ``False`` -- or wait for this transaction and then sweep the
        replaced list with the conversation.

        The residual this does not cover on this adapter is ordering, not the
        predicate: an erase whose ``messages`` sweep has already run inside its
        transaction can commit after this one and leave the rows orphaned.
        Closing that needs the FK/``ON DELETE CASCADE`` schema change plus its
        ADR, so it is filed rather than smuggled in here, exactly as
        ``append_message_if_conversation_exists`` documents.
        """

        with self._lock:
            with self._transaction_scope() as connection:
                with connection.cursor() as cursor:
                    cursor.execute(
                        "SELECT 1 FROM conversations WHERE id = %s FOR UPDATE",
                        (conversation_id,),
                    )
                    if cursor.fetchone() is None:
                        return False
                self._execute(
                    "DELETE FROM messages WHERE conversation_id = ?",
                    (conversation_id,),
                )
                for message in messages:
                    self.append_message(message)
        return True

    def list_messages(self, conversation_id: str) -> List[Dict[str, Any]]:
        rows = self._fetchall(
            "SELECT * FROM messages WHERE conversation_id = ? "
            "ORDER BY turn ASC, CASE role WHEN 'user' THEN 0 ELSE 1 END, id ASC",
            (conversation_id,),
        )
        return [self._message_from_row(row) for row in rows]

    # ---------------------------------------------------------------- memories
    # One column order for both the upsert and the conditional update below:
    # they write the same row, so they must not drift apart (#606).
    MEMORY_COLUMNS: Tuple[str, ...] = (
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
        "event_time",
        "valid_from",
        "valid_to",
        "superseded_by",
        "temporal_confidence",
        "tombstoned_at",
        "scope",
        "scope_id",
        "source_trust",
        "provenance_ref",
    )

    def _memory_values(self, memory: Memory) -> Tuple[Any, ...]:
        return (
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
            None if memory.event_time is None else float(memory.event_time),
            float(memory.valid_from),
            None if memory.valid_to is None else float(memory.valid_to),
            memory.superseded_by,
            float(memory.temporal_confidence),
            None if memory.tombstoned_at is None else float(memory.tombstoned_at),
            memory_scope(memory),
            str(memory_scope_id(memory) or ""),
            memory_trust_tier(memory),
            (
                None
                if memory.meta.get("provenance_ref") is None
                else str(memory.meta.get("provenance_ref"))
            ),
        )

    def save_memory(
        self, memory: Memory | Mapping[str, Any], *, require_evidence: bool = False
    ) -> None:
        memory = _memory_input(memory)
        if require_evidence:
            _assert_evidence(memory)
        self._upsert(
            "memories", self.MEMORY_COLUMNS, "id", self._memory_values(memory)
        )

    def save_memory_if_present(self, memory: Memory) -> bool:
        """Update one relic only while the row exists; never insert it (#606).

        The SQLite adapter holds a connection and checks inside its ``_lock``.
        This one has a pool, and one ``UPDATE ... WHERE id = ?`` is already the
        atomic pair the contract asks for: there is no separate existence check
        for a concurrent erase to slip past, and a row an erase removed is not
        re-inserted (the upsert in ``save_memory`` would). ``_execute_count``
        reports the touched rows, so ``False`` means this call wrote nothing it
        needs to undo.
        """

        columns = self.MEMORY_COLUMNS
        assignments = ", ".join(
            f"{column} = ?" for column in columns if column != "id"
        )
        params = tuple(
            value
            for column, value in zip(columns, self._memory_values(memory))
            if column != "id"
        ) + (memory.id,)
        return (
            self._execute_count(
                f"UPDATE memories SET {assignments} WHERE id = ?", params
            )
            > 0
        )

    def _replace_row(
        self,
        table: str,
        columns: Sequence[str],
        values: Sequence[Any],
        conflict: str = "id",
    ) -> None:
        """Postgres has no ``INSERT OR REPLACE``; share the SQLite contract."""

        self._upsert(table, columns, conflict, values)

    def link_episode_memory(self, episode_id: str, memory_id: str) -> None:
        """Link idempotently; all columns are the conflict target, so DO NOTHING."""

        self._upsert(
            "episode_memories",
            ("episode_id", "memory_id"),
            ("episode_id", "memory_id"),
            (episode_id, memory_id),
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
                "trust",
                "intimacy",
                "tension",
                "updated_at",
            ),
            ("character_id", "user_id"),
            tuple(_relationship_record(relationship)[field] for field in (
                "character_id", "user_id", "affinity", "level", "interactions",
                "last_interaction_at", "trust", "intimacy", "tension", "updated_at",
            )),
        )

    def _lock_relationship(self, character_id: str, user_id: str) -> None:
        # Subject lock first coordinates with DSAR erase (#664); the pair lock serialises applies.
        self._lock_subject(user_id)
        self._fetchone(
            "SELECT pg_advisory_xact_lock(hashtext(?))",
            (f"relationship:{character_id}\x1f{user_id}",),
        )

    def _lock_existing_relationship(
        self, character_id: str, user_id: str
    ) -> Optional[Dict[str, Any]]:
        # #29/#664: DSAR hard_delete_user_data holds _lock_subject(user_id)
        # before deleting relationship_events and relationships. Without the
        # same advisory lock here, an erase that ran between the row lock and
        # commit could miss the reset event and leave it orphaned after the
        # relationship row was deleted.
        self._lock_subject(user_id)
        row = self._fetchone(
            "SELECT character_id FROM relationships "
            "WHERE character_id = ? AND user_id = ? FOR UPDATE",
            (character_id, user_id),
        )
        return self.get_relationship(character_id, user_id) if row else None

    # ------------------------------------------------------------------- state
    def save_state(self, state: Any) -> None:
        self._upsert(
            "lar_state",
            ("lar_id", "payload"),
            "lar_id",
            (state.lar_id, json.dumps(state.to_dict(), ensure_ascii=False)),
        )

    # ------------------------------------------------------------------ events
    def append_event(self, event: Dict[str, Any]) -> Dict[str, Any]:
        event_id = event.get("id") or ("evt_" + uuid.uuid4().hex[:16])
        self._upsert(
            "events",
            ("id", "session_id", "type", "payload", "created_at"),
            "id",
            (
                event_id,
                event.get("session_id"),
                event["type"],
                json.dumps(event.get("payload", {}), ensure_ascii=False),
                float(event.get("created_at", time.time())),
            ),
        )
        return self.get_event(event_id)  # type: ignore[return-value]

    def list_events(
        self,
        session_id: Optional[str] = None,
        limit: int = 100,
        owner_id: Optional[str] = None,
        event_type: Optional[str] = None,
        subject: Optional[str] = None,
        since: Optional[float] = None,
        until: Optional[float] = None,
        actions: Optional[Sequence[str]] = None,
    ) -> List[Dict[str, Any]]:
        if limit <= 0:
            return []
        window, window_params = self._event_window(since, until)
        clauses: List[str] = list(window)
        params: List[Any] = list(window_params)
        if owner_id is not None:
            clauses.append(
                event_owner_predicate("?", "(payload::jsonb ->> 'user_id')")
            )
            params.extend([owner_id, owner_id])
        elif session_id is not None:
            clauses.append("session_id = ?")
            params.append(session_id)
        if event_type is not None:
            clauses.append("type = ?")
            params.append(event_type)
        if subject is not None:
            clauses.append("(payload::jsonb ->> 'subject') = ?")
            params.append(subject)
        if actions is not None:
            allowed = list(actions)
            if not allowed:
                return []
            marks = ", ".join("?" for _ in allowed)
            clauses.append(f"(payload::jsonb ->> 'action') IN ({marks})")
            params.extend(allowed)
        sql = "SELECT * FROM events"
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        rows = self._fetchall(
            f"{sql} ORDER BY created_at DESC, id DESC LIMIT ?",
            (*params, int(limit)),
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

    # ------------------------------------------------------------------ outbox
    def _outbox_upsert(self, stored: Dict[str, Any]) -> None:
        sql = upsert_sql("outbox", OUTBOX_FIELDS, "id").replace("?", "%s")
        params = tuple(
            json.dumps(stored[field], ensure_ascii=False)
            if field == "payload" else stored[field]
            for field in OUTBOX_FIELDS
        )
        self._execute(sql, params)

    def append_outbox_event(self, event: Dict[str, Any]) -> Dict[str, Any]:
        stored = _normalize_outbox_event(event)
        with self._lock:
            if self._transaction_depth:
                self._outbox_upsert(stored)
            else:
                with self._transaction_scope():
                    self._outbox_upsert(stored)
        return stored

    def claim_outbox_events(self, consumer: str, limit: int = 10,
                            lease_seconds: float = 60.0, *,
                            now: Optional[float] = None,
                            max_attempts: Optional[int] = None,
                            tenant_id: Optional[str] = None) -> List[Dict[str, Any]]:
        if not str(consumer or "").strip():
            raise BadRequest("outbox consumer requires a name")
        tenant = _outbox_tenant(tenant_id)
        if self._transaction_depth:
            raise RuntimeError("cannot claim outbox events inside a transaction")
        current = time.time() if now is None else float(now)
        cap = None if max_attempts is None else max(0, int(max_attempts))
        sql = (
            "UPDATE outbox SET attempts = attempts + 1, locked_by = %s, "
            "locked_at = %s, lease_expires_at = %s WHERE id IN ("
            "SELECT id FROM outbox WHERE published_at IS NULL "
            "AND available_at <= %s AND (lease_expires_at IS NULL "
            "OR lease_expires_at <= %s) "
            "AND tenant_id = %s "
            + ("AND attempts < %s " if cap is not None else "")
            + "ORDER BY available_at, id LIMIT %s FOR UPDATE SKIP LOCKED) RETURNING *")
        params: List[Any] = [str(consumer), current,
                             current + float(lease_seconds), current, current, tenant]
        if cap is not None:
            params.append(cap)
        params.append(max(0, int(limit)))
        rows = self._fetchall(sql, tuple(params))
        for row in rows:
            payload = row["payload"]
            row["payload"] = json.loads(payload) if isinstance(payload, str) else payload
            row["attempts"] = int(row["attempts"])
        return rows

    def record_outbox_offset(self, consumer: str, event_id: str, *,
                             now: Optional[float] = None) -> bool:
        cursor = self._execute_count(
            "INSERT INTO outbox_consumers (consumer, event_id, consumed_at) "
            "VALUES (%s, %s, %s) ON CONFLICT DO NOTHING",
            (str(consumer), str(event_id),
             time.time() if now is None else float(now)),
        )
        return cursor > 0

    def outbox_offset_recorded(self, consumer: str, event_id: str) -> bool:
        return self._fetchone(
            "SELECT 1 FROM outbox_consumers WHERE consumer = %s AND event_id = %s",
            (str(consumer), str(event_id)),
        ) is not None

    def complete_outbox_event(self, consumer: str, event_id: str, *,
                              now: Optional[float] = None) -> bool:
        current = time.time() if now is None else float(now)
        return self._execute_count(
            "UPDATE outbox SET published_at = %s, locked_by = NULL, "
            "locked_at = NULL, lease_expires_at = NULL "
            "WHERE id = %s AND locked_by = %s "
            "AND lease_expires_at IS NOT NULL AND lease_expires_at > %s",
            (current, str(event_id), str(consumer), current),
        ) > 0

    def fail_outbox_event(self, consumer: str, event_id: str, *, error: str,
                          retry_at: Optional[float] = None,
                          now: Optional[float] = None) -> bool:
        current = time.time() if now is None else float(now)
        return self._execute_count(
            "UPDATE outbox SET last_error = %s, available_at = %s, "
            "locked_by = NULL, locked_at = NULL, lease_expires_at = NULL "
            "WHERE id = %s AND locked_by = %s "
            "AND lease_expires_at IS NOT NULL AND lease_expires_at > %s",
            (str(error)[:500],
             current if retry_at is None else float(retry_at),
             str(event_id), str(consumer), current),
        ) > 0

    def replay_outbox_event(self, event_id: str, *,
                            now: Optional[float] = None,
                            tenant_id: Optional[str] = None) -> bool:
        tenant = _outbox_tenant(tenant_id)
        current = time.time() if now is None else float(now)
        sql = (
            "UPDATE outbox SET attempts = 0, last_error = NULL, "
            "available_at = %s, locked_by = NULL, locked_at = NULL, "
            "lease_expires_at = NULL WHERE id = %s AND published_at IS NULL "
            "AND tenant_id = %s"
        )
        params: List[Any] = [current, str(event_id), tenant]
        return self._execute_count(sql, tuple(params)) > 0

    def replay_outbox_events(self, *, since: Optional[float] = None,
                             event_type: Optional[str] = None,
                             tenant_id: Optional[str] = None, limit: int = 50,
                             now: Optional[float] = None) -> List[str]:
        tenant = _outbox_tenant(tenant_id)
        wanted_type = _outbox_event_type(event_type)
        stamp = _outbox_since(since)
        current = time.time() if now is None else float(now)
        sql = "SELECT id FROM outbox WHERE published_at IS NULL AND tenant_id = %s"
        params: List[Any] = [tenant]
        if wanted_type is not None:
            sql += " AND type = %s"
            params.append(wanted_type)
        if stamp is not None:
            sql += " AND occurred_at >= %s"
            params.append(stamp)
        sql += " ORDER BY available_at, id LIMIT %s"
        params.append(max(0, int(limit)))
        with self.transaction():
            ids = [str(row["id"]) for row in self._fetchall(sql, tuple(params))]
            for event_id in ids:
                self._execute(
                    "UPDATE outbox SET attempts = 0, last_error = NULL, "
                    "available_at = %s, locked_by = NULL, locked_at = NULL, "
                    "lease_expires_at = NULL "
                    "WHERE id = %s AND published_at IS NULL",
                    (current, event_id),
                )
        return ids

    def list_outbox_events(self, *, limit: int = 50, dead_letter: bool = False,
                           max_attempts: int = 5, tenant_id: Optional[str] = None,
                           event_type: Optional[str] = None,
                           since: Optional[float] = None,
                           all_tenants: bool = False) -> List[Dict[str, Any]]:
        tenant = _outbox_list_tenant(tenant_id, all_tenants)
        wanted_type = _outbox_event_type(event_type)
        stamp = _outbox_since(since)
        sql = "SELECT * FROM outbox WHERE published_at IS NULL"
        params: List[Any] = []
        if tenant is not None:
            sql += " AND tenant_id = %s"
            params.append(tenant)
        if wanted_type is not None:
            sql += " AND type = %s"
            params.append(wanted_type)
        if stamp is not None:
            sql += " AND occurred_at >= %s"
            params.append(stamp)
        if dead_letter:
            sql += " AND attempts >= %s AND last_error IS NOT NULL"
            params.append(int(max_attempts))
        sql += " ORDER BY available_at, id LIMIT %s"
        params.append(max(0, int(limit)))
        values = []
        for row in self._fetchall(sql, tuple(params)):
            value = dict(row)
            payload = value["payload"]
            try:
                value["payload"] = json.loads(payload) if isinstance(payload, str) else payload
            except (TypeError, ValueError):
                raise BadRequest("corrupt payload for event " + str(value["id"]))
            value["attempts"] = int(value["attempts"])
            values.append(value)
        return values


    # -------------------------------------------------------------- proactive
    def append_proactive(self, event: Dict[str, Any]) -> None:
        created_at = float(event.get("created_at", time.time()))
        event_id = event.get("id") or ("pro_" + uuid.uuid4().hex[:16])
        self._upsert(
            "proactive_events",
            ("id", "character_id", "user_id", "kind", "payload", "decision", "created_at"),
            "id",
            (
                event_id,
                event["character_id"],
                event["user_id"],
                event["kind"],
                json.dumps(event.get("payload", {}), ensure_ascii=False),
                json.dumps(event.get("decision", {}), ensure_ascii=False),
                created_at,
            ),
        )
        if event.get("kind") == "decision" and event.get("user_id") and event.get("character_id"):
            tenant = (self.get_character(str(event["character_id"])) or {}).get("tenant_id")
            self.log_proactive_decision(_proactive_ledger_record(
                dict(event, id=event_id, created_at=created_at), str(tenant or "default")))

    def reserve_proactive(self, event: Dict[str, Any]) -> bool:
        # ``ON CONFLICT DO NOTHING`` makes the reservation one statement; the
        # rowcount says whether this caller created the marker.
        return (
            self._execute_count(
                "INSERT INTO proactive_events "
                "(id, character_id, user_id, kind, payload, decision, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?) ON CONFLICT (id) DO NOTHING",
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
            > 0
        )

    def release_proactive(self, event_id: str) -> None:
        self._execute(
            "DELETE FROM proactive_events WHERE id = ?", (str(event_id),)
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

    # ------------------------------------------------------------------ usage
    def append_usage_record(self, record: Dict[str, Any]) -> Dict[str, Any]:
        value = _normalize_usage_record(record)
        self._upsert(
            "usage_records",
            (
                "id",
                "tenant_id",
                "user_id",
                "character_id",
                "conversation_id",
                "turn_id",
                "trace_id",
                "attempt",
                "provider",
                "model",
                "prompt_tokens",
                "completion_tokens",
                "cached_tokens",
                "reasoning_tokens",
                "cost_micros",
                "currency",
                "price_version",
                "estimated",
                "status",
                "error_class",
                "latency_ms",
                "created_at",
            ),
            "id",
            (
                value["id"],
                value["tenant_id"],
                value["user_id"],
                value["character_id"],
                value["conversation_id"],
                value["turn_id"],
                value["trace_id"],
                value["attempt"],
                value["provider"],
                value["model"],
                value["prompt_tokens"],
                value["completion_tokens"],
                value["cached_tokens"],
                value["reasoning_tokens"],
                value["cost_micros"],
                value["currency"],
                value["price_version"],
                value["estimated"],
                value["status"],
                value["error_class"],
                value["latency_ms"],
                value["created_at"],
            ),
        )
        return value

    def list_usage_records(
        self,
        tenant_id: Optional[str] = None,
        user_id: Optional[str] = None,
        conversation_id: Optional[str] = None,
        since: Optional[float] = None,
        until: Optional[float] = None,
        limit: int = 1000,
    ) -> List[Dict[str, Any]]:
        if limit <= 0:
            return []
        clauses = []
        params: List[Any] = []
        for column, value in (
            ("tenant_id", tenant_id),
            ("user_id", user_id),
            ("conversation_id", conversation_id),
        ):
            if value is not None:
                clauses.append(f"{column} = ?")
                params.append(value)
        if since is not None:
            clauses.append("created_at >= ?")
            params.append(float(since))
        if until is not None:
            clauses.append("created_at <= ?")
            params.append(float(until))
        where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        params.append(int(limit))
        rows = self._fetchall(
            "SELECT * FROM usage_records" + where +
            " ORDER BY created_at DESC, id DESC LIMIT ?",
            tuple(params),
        )
        return [
            {
                "id": row["id"],
                "tenant_id": row["tenant_id"],
                "user_id": row["user_id"],
                "character_id": row["character_id"],
                "conversation_id": row["conversation_id"],
                "turn_id": row["turn_id"],
                "trace_id": row["trace_id"],
                "attempt": row["attempt"],
                "provider": row["provider"],
                "model": row["model"],
                "prompt_tokens": row["prompt_tokens"],
                "completion_tokens": row["completion_tokens"],
                "cached_tokens": row["cached_tokens"],
                "reasoning_tokens": row["reasoning_tokens"],
                "cost_micros": row["cost_micros"],
                "currency": row["currency"],
                "price_version": row["price_version"],
                "estimated": row["estimated"],
                "status": row["status"],
                "error_class": row["error_class"],
                "latency_ms": row["latency_ms"],
                "created_at": row["created_at"],
            }
            for row in rows
        ]

    def usage_totals(
        self,
        tenant_id: str,
        since: Optional[float] = None,
        until: Optional[float] = None,
        group_by: str = "model",
    ) -> List[Dict[str, Any]]:
        """Aggregate in SQL: a ledger report must never load the whole table."""

        key_name = str(group_by or "model")
        if key_name not in _USAGE_GROUP_BY:
            raise BadRequest("usage group_by must be " + _USAGE_GROUP_BY_HELP)
        column = {
            "model": "model",
            "provider": "provider",
            "status": "status",
            "character": "COALESCE(character_id, 'unknown')",
            "day": "to_char(to_timestamp(created_at) AT TIME ZONE 'UTC', "
            "'YYYY-MM-DD')",
            "month": "to_char(to_timestamp(created_at) AT TIME ZONE 'UTC', "
            "'YYYY-MM')",
        }[key_name]
        clauses = ["tenant_id = %s"]
        params: List[Any] = [tenant_id]
        if since is not None:
            clauses.append("created_at >= %s")
            params.append(float(since))
        if until is not None:
            clauses.append("created_at <= %s")
            params.append(float(until))
        rows = self._fetchall(
            f"SELECT {column} AS group_key, COUNT(*) AS records, "
            "COALESCE(SUM(prompt_tokens), 0) AS prompt_tokens, "
            "COALESCE(SUM(completion_tokens), 0) AS completion_tokens, "
            "COALESCE(SUM(cached_tokens), 0) AS cached_tokens, "
            "COALESCE(SUM(reasoning_tokens), 0) AS reasoning_tokens, "
            "COALESCE(SUM(cost_micros), 0) AS cost_micros, "
            "COALESCE(SUM(CASE WHEN estimated != 0 THEN 1 ELSE 0 END), 0) "
            "AS estimated_records, "
            "COALESCE(SUM(CASE WHEN estimated != 0 THEN cost_micros ELSE 0 END), 0) "
            "AS estimated_cost_micros, "
            "COALESCE(SUM(CASE WHEN status = 'error' THEN 1 ELSE 0 END), 0) "
            "AS error_records, "
            "COALESCE(SUM(CASE WHEN status != 'ok' THEN 1 ELSE 0 END), 0) "
            "AS unbilled_records, "
            "currency AS currency "
            "FROM usage_records WHERE " + " AND ".join(clauses) + " "
            "GROUP BY group_key, currency ORDER BY group_key, currency",
            tuple(params),
        )
        return [_usage_bucket(row) for row in rows]

    def list_usage_tenants(
        self,
        since: Optional[float] = None,
        until: Optional[float] = None,
    ) -> List[str]:
        clauses = []
        params: List[Any] = []
        if since is not None:
            clauses.append("created_at >= %s")
            params.append(float(since))
        if until is not None:
            clauses.append("created_at <= %s")
            params.append(float(until))
        where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        rows = self._fetchall(
            "SELECT DISTINCT tenant_id FROM usage_records" + where +
            " ORDER BY tenant_id",
            tuple(params),
        )
        return [str(row["tenant_id"]) for row in rows]

    def list_model_prices(self) -> List[Dict[str, Any]]:
        rows = self._fetchall(
            "SELECT * FROM model_prices "
            "ORDER BY model, effective_at, version",
            (),
        )
        return [
            {
                "model": row["model"],
                "version": row["version"],
                "input_per_mtok": int(row["input_per_mtok"]),
                "output_per_mtok": int(row["output_per_mtok"]),
                "cached_per_mtok": int(row["cached_per_mtok"]),
                "currency": row["currency"],
                "effective_at": float(row["effective_at"]),
            }
            for row in rows
        ]

    def upsert_model_price(self, record: Dict[str, Any]) -> Dict[str, Any]:
        value = normalize_model_price(record)
        rows = self._fetchall(
            "SELECT * FROM model_prices WHERE model = ? AND version = ?",
            (value["model"], value["version"]),
        )
        if rows:
            row = rows[0]
            existing = {
                "model": row["model"],
                "version": row["version"],
                "input_per_mtok": int(row["input_per_mtok"]),
                "output_per_mtok": int(row["output_per_mtok"]),
                "cached_per_mtok": int(row["cached_per_mtok"]),
                "currency": row["currency"],
                "effective_at": float(row["effective_at"]),
            }
            if model_price_changed(existing, value):
                raise BadRequest(
                    f"model price {value['model']} version {value['version']} "
                    "already exists with different values; publish a new version"
                )
            return existing
        self._upsert(
            "model_prices",
            (
                "model",
                "version",
                "input_per_mtok",
                "output_per_mtok",
                "cached_per_mtok",
                "currency",
                "effective_at",
            ),
            "model, version",
            (
                value["model"],
                value["version"],
                value["input_per_mtok"],
                value["output_per_mtok"],
                value["cached_per_mtok"],
                value["currency"],
                value["effective_at"],
            ),
        )
        return value
    def usage_spend(
        self,
        tenant_id: str,
        character_id: Optional[str] = None,
        since: Optional[float] = None,
        until: Optional[float] = None,
        currency: Optional[str] = None,
    ) -> int:
        clauses = ["tenant_id = %s"]
        params: List[Any] = [tenant_id]
        if character_id is not None:
            clauses.append("character_id = %s")
            params.append(character_id)
        if currency is not None:
            clauses.append("currency = %s")
            params.append(normalize_currency(currency))
        if since is not None:
            clauses.append("created_at >= %s")
            params.append(float(since))
        if until is not None:
            clauses.append("created_at <= %s")
            params.append(float(until))
        row = self._fetchone(
            "SELECT COALESCE(SUM(cost_micros), 0) AS total FROM usage_records "
            "WHERE " + " AND ".join(clauses),
            tuple(params),
        )
        return int(row["total"]) if row is not None else 0

    # -------------------------------------------------------------- provenance
    def _turn_trace_row(self, row: Mapping[str, Any]) -> Dict[str, Any]:
        raw = self._open_trace_spans(row)
        return {
            "turn_id": row["turn_id"],
            "tenant_id": row["tenant_id"],
            "user_id": row["user_id"],
            "conversation_id": row["conversation_id"],
            "turn": int(row["turn"]),
            "trace_id": row["trace_id"],
            "spans": json.loads(raw) if isinstance(raw, str) else raw,
            "prompt_hash": row["prompt_hash"],
            "prompt_preview": row["prompt_preview"],
            "status": row["status"],
            "created_at": float(row["created_at"]),
            "updated_at": float(row["updated_at"]),
        }

    def save_turn_trace(self, trace: Dict[str, Any]) -> Dict[str, Any]:
        value = _normalize_turn_trace(trace)
        self._upsert(
            "turn_traces",
            (
                "turn_id",
                "tenant_id",
                "user_id",
                "conversation_id",
                "turn",
                "trace_id",
                "spans_json",
                "prompt_hash",
                "prompt_preview",
                "status",
                "created_at",
                "updated_at",
            ),
            "turn_id",
            (
                value["turn_id"],
                value["tenant_id"],
                value["user_id"],
                value["conversation_id"],
                value["turn"],
                value["trace_id"],
                self._trace_spans_json(value),
                value["prompt_hash"],
                value["prompt_preview"],
                value["status"],
                value["created_at"],
                value["updated_at"],
            ),
        )
        return value

    def get_turn_trace(
        self, turn_id: str, tenant_id: Optional[str] = None
    ) -> Optional[Dict[str, Any]]:
        clause = " WHERE turn_id = ?"
        params: List[Any] = [str(turn_id)]
        if tenant_id is not None:
            clause += " AND tenant_id = ?"
            params.append(tenant_id)
        row = self._fetchone(
            "SELECT * FROM turn_traces" + clause, tuple(params)
        )
        return self._turn_trace_row(row) if row is not None else None

    def merge_turn_trace(self, trace: Dict[str, Any]) -> Dict[str, Any]:
        value = _normalize_turn_trace(trace)
        # psycopg nests ``connection.transaction()`` as a savepoint, so this is
        # also safe when a caller already holds an outer transaction.
        with self._lock:
            with self._transaction_scope():
                row = self._fetchone(
                    "SELECT * FROM turn_traces WHERE turn_id = ? FOR UPDATE",
                    (value["turn_id"],),
                )
                if row is not None:
                    value = _normalize_turn_trace(
                        merge_trace_records(self._turn_trace_row(row), value)
                    )
                self.save_turn_trace(value)
        return value

    def _user_erased_since(
        self, user_id: Optional[str], created_at: float
    ) -> bool:
        """Whether a DSAR erase for ``user_id`` landed at/after a trace began.

        The ``dsar.erased`` marker is written in the erase transaction and
        carries the subject in ``payload.user_id``; a marker at or after the
        trace's start means the row is the last copy of an erased tool call
        (#592).
        """

        if not user_id:
            return False
        row = self._fetchone(
            "SELECT 1 AS present FROM events "
            "WHERE type = 'dsar.erased' "
            "AND (payload::jsonb ->> 'user_id') = ? "
            "AND created_at >= ? LIMIT 1",
            (str(user_id), float(created_at or 0.0)),
        )
        return row is not None

    def _lock_subject(self, user_id: Optional[str]) -> None:
        """Serialise one subject's erase against a trace write (#664).

        Postgres runs both sides under READ COMMITTED, where a statement
        snapshot taken before the erase commits still misses the
        ``dsar.erased`` marker. Both ``hard_delete_user_data`` and this sink
        take the same transaction-scoped advisory lock on the subject id, so
        the erase and the write cannot interleave: the loser of the lock sees
        the other's committed state (a marker to refuse, or a row to sweep).
        """

        if not user_id:
            return
        self._fetchone(
            "SELECT pg_advisory_xact_lock(hashtext(?))", (str(user_id),)
        )

    def _merge_turn_trace_without_conversation(
        self, value: Dict[str, Any]
    ) -> Optional[Dict[str, Any]]:
        """Write a conversation-less trace with the erase predicate in the insert.

        #664: same shape as the SQLite adapter. ``_user_erased_since`` is only
        an early exit; the statement that stores the row repeats the marker
        predicate, and both it and ``hard_delete_user_data`` hold the subject
        advisory lock, so no erase can commit between the check and the write.
        """

        user_id = value.get("user_id")
        created_at = float(value["created_at"] or 0.0)
        with self._lock:
            with self._transaction_scope():
                self._lock_subject(user_id)
                row = self._fetchone(
                    "SELECT * FROM turn_traces WHERE turn_id = ? FOR UPDATE",
                    (value["turn_id"],),
                )
                if row is not None:
                    value = _normalize_turn_trace(
                        merge_trace_records(self._turn_trace_row(row), value)
                    )
                written = self._execute_count(
                    "INSERT INTO turn_traces "
                    "(turn_id, tenant_id, user_id, conversation_id, turn, "
                    "trace_id, spans_json, prompt_hash, prompt_preview, status, "
                    "created_at, updated_at) "
                    "SELECT ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ? "
                    "WHERE NOT EXISTS ("
                    "SELECT 1 FROM events WHERE type = 'dsar.erased' "
                    "AND (payload::jsonb ->> 'user_id') = ? "
                    "AND created_at >= ?) "
                    "ON CONFLICT (turn_id) DO UPDATE SET "
                    "tenant_id = EXCLUDED.tenant_id, "
                    "user_id = EXCLUDED.user_id, "
                    "conversation_id = EXCLUDED.conversation_id, "
                    "turn = EXCLUDED.turn, "
                    "trace_id = EXCLUDED.trace_id, "
                    "spans_json = EXCLUDED.spans_json, "
                    "prompt_hash = EXCLUDED.prompt_hash, "
                    "prompt_preview = EXCLUDED.prompt_preview, "
                    "status = EXCLUDED.status, "
                    "created_at = EXCLUDED.created_at, "
                    "updated_at = EXCLUDED.updated_at",
                    (
                        value["turn_id"],
                        value["tenant_id"],
                        user_id,
                        None,
                        value["turn"],
                        value["trace_id"],
                        self._trace_spans_json(value),
                        value["prompt_hash"],
                        value["prompt_preview"],
                        value["status"],
                        value["created_at"],
                        value["updated_at"],
                        user_id,
                        created_at,
                    ),
                )
        if written <= 0:
            return None
        return value

    def merge_turn_trace_if_conversation_exists(
        self, trace: Dict[str, Any]
    ) -> Optional[Dict[str, Any]]:
        """Merge the trace only while its conversation row exists (#582).

        Same shape as the SQLite adapter: the predicate is part of the insert,
        so the store evaluates the existence and the write in one statement
        rather than trusting a read the caller took earlier. ``None`` means the
        conversation was already gone when the statement ran, which is what
        keeps ``prompt_preview`` out of the subject's export after an erase.

        The residual ordering -- a trace committed after an erase has swept
        ``turn_traces`` but before it deletes the conversation -- is closed by
        the cascading foreign key from migration v41 (ADR 0017): the insert
        takes a key-share lock on the conversation row, the erase's delete
        waits for it, and the cascade removes the trace. If the delete wins the
        lock instead, the insert raises a foreign-key violation (``23503``)
        after the delete commits; this returns ``None`` for that race so the
        caller drops the trace exactly as for an already-missing conversation.
        """

        value = _normalize_turn_trace(trace)
        conversation_id = value.get("conversation_id")
        if conversation_id is None:
            # #592: ``user_id`` is the only anchor for a conversation-less
            # trace. The ``dsar.erased`` marker survives the erase, so a marker
            # created at/after the trace began means the row is the last copy
            # of an erased tool call and must not land. #664: the read is only
            # an early exit; the insert below carries the same predicate.
            if self._user_erased_since(
                value.get("user_id"), value["created_at"]
            ):
                return None
            return self._merge_turn_trace_without_conversation(value)
        try:
            with self._lock:
                with self._transaction_scope():
                    row = self._fetchone(
                        "SELECT * FROM turn_traces WHERE turn_id = ? FOR UPDATE",
                        (value["turn_id"],),
                    )
                    if row is not None:
                        value = _normalize_turn_trace(
                            merge_trace_records(self._turn_trace_row(row), value)
                        )
                    written = self._execute_count(
                        "INSERT INTO turn_traces "
                        "(turn_id, tenant_id, user_id, conversation_id, turn, "
                        "trace_id, spans_json, prompt_hash, prompt_preview, status, "
                        "created_at, updated_at) "
                        "SELECT ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ? "
                        "WHERE EXISTS (SELECT 1 FROM conversations WHERE id = ?) "
                        "ON CONFLICT (turn_id) DO UPDATE SET "
                        "tenant_id = EXCLUDED.tenant_id, "
                        "user_id = EXCLUDED.user_id, "
                        "conversation_id = EXCLUDED.conversation_id, "
                        "turn = EXCLUDED.turn, "
                        "trace_id = EXCLUDED.trace_id, "
                        "spans_json = EXCLUDED.spans_json, "
                        "prompt_hash = EXCLUDED.prompt_hash, "
                        "prompt_preview = EXCLUDED.prompt_preview, "
                        "status = EXCLUDED.status, "
                        "created_at = EXCLUDED.created_at, "
                        "updated_at = EXCLUDED.updated_at",
                        (
                            value["turn_id"],
                            value["tenant_id"],
                            value["user_id"],
                            value["conversation_id"],
                            value["turn"],
                            value["trace_id"],
                            self._trace_spans_json(value),
                            value["prompt_hash"],
                            value["prompt_preview"],
                            value["status"],
                            value["created_at"],
                            value["updated_at"],
                            conversation_id,
                        ),
                    )
        except Exception as error:
            if getattr(error, "sqlstate", None) == "23503":
                return None
            raise
        if written <= 0:
            return None
        return value

    def list_turn_traces(
        self,
        tenant_id: Optional[str] = None,
        user_id: Optional[str] = None,
        conversation_id: Optional[str] = None,
        since: Optional[float] = None,
        until: Optional[float] = None,
        limit: int = 1000,
    ) -> List[Dict[str, Any]]:
        if limit <= 0:
            return []
        clauses: List[str] = []
        params: List[Any] = []
        for column, value in (
            ("tenant_id", tenant_id),
            ("user_id", user_id),
            ("conversation_id", conversation_id),
        ):
            if value is not None:
                clauses.append(f"{column} = ?")
                params.append(value)
        if since is not None:
            clauses.append("created_at >= ?")
            params.append(float(since))
        if until is not None:
            clauses.append("created_at <= ?")
            params.append(float(until))
        where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        params.append(int(limit))
        rows = self._fetchall(
            "SELECT * FROM turn_traces" + where +
            " ORDER BY created_at DESC, turn_id DESC LIMIT ?",
            tuple(params),
        )
        return [self._turn_trace_row(row) for row in rows]

    # ---------------------------------------------------------------- pruning
    def prune_events(self, before: float, keep_types: Sequence[str] = ()) -> int:
        """#47: the inherited sweep runs on SQLite's ``_connection``, which this
        pool does not have; the statement itself stays identical."""

        keep = [str(item) for item in keep_types]
        return self._execute_count(
            "DELETE FROM events WHERE created_at < ? AND type NOT IN ("
            + ", ".join("?" for _ in keep or ["__none__"])
            + ")",
            (float(before), *(keep or ["__none__"])),
        )

    def prune_jobs(self, before: float, statuses: Sequence[str] = ()) -> int:
        """#47: same inherited-adapter gap as :meth:`prune_events`."""

        wanted = [str(item) for item in statuses] or ["done", "dead", "failed"]
        return self._execute_count(
            "DELETE FROM jobs WHERE updated_at < ? AND status IN ("
            + ", ".join("?" for _ in wanted)
            + ")",
            (float(before), *wanted),
        )

    def prune_turn_traces(self, before: float) -> int:
        with self._lock:
            with self._lease() as connection:
                with connection.cursor() as cursor:
                    cursor.execute(
                        "DELETE FROM turn_traces WHERE created_at < %s",
                        (float(before),),
                    )
                    removed = max(0, cursor.rowcount)
                connection.commit()
        return removed

    # ------------------------------------------------------- shared replay
    def append_stream_frame(
        self,
        tenant_id: str,
        turn_id: str,
        seq: int,
        event: str,
        payload: Any,
        created_at: float,
    ) -> None:
        """Upsert one frame; Postgres has no ``INSERT OR REPLACE`` (#625)."""

        if int(seq) < 0:
            raise BadRequest("stream frame seq must be non-negative")
        encoded = encode_stream_frame_payload(payload)
        self._upsert(
            "stream_frames",
            ("tenant_id", "turn_id", "seq", "event", "payload", "created_at"),
            ("tenant_id", "turn_id", "seq"),
            (
                str(tenant_id),
                str(turn_id),
                int(seq),
                str(event),
                encoded,
                float(created_at),
            ),
        )

    def _turn_retrieval_row(self, row: Mapping[str, Any]) -> Dict[str, Any]:
        return {
            "turn_id": row["turn_id"],
            "tenant_id": row["tenant_id"],
            "user_id": row["user_id"],
            "conversation_id": row["conversation_id"],
            "turn": int(row["turn"]),
            "query_hash": row["query_hash"],
            "candidate_count": int(row["candidate_count"]),
            "selected_count": int(row["selected_count"]),
            "truncated": bool(row["truncated"]),
            "dense": bool(row["dense"]),
            "candidates": (
                json.loads(row["candidates_json"])
                if isinstance(row["candidates_json"], str)
                else row["candidates_json"]
            ),
            "created_at": float(row["created_at"]),
            "updated_at": float(row["updated_at"]),
        }

    def save_turn_retrieval(self, record: Dict[str, Any]) -> Dict[str, Any]:
        value = _normalize_turn_retrieval(record)
        self._upsert(
            "turn_retrievals",
            (
                "turn_id",
                "tenant_id",
                "user_id",
                "conversation_id",
                "turn",
                "query_hash",
                "candidate_count",
                "selected_count",
                "truncated",
                "dense",
                "candidates_json",
                "created_at",
                "updated_at",
            ),
            "turn_id",
            (
                value["turn_id"],
                value["tenant_id"],
                value["user_id"],
                value["conversation_id"],
                value["turn"],
                value["query_hash"],
                value["candidate_count"],
                value["selected_count"],
                1 if value["truncated"] else 0,
                1 if value["dense"] else 0,
                json.dumps(value["candidates"], ensure_ascii=False),
                value["created_at"],
                value["updated_at"],
            ),
        )
        return value

    def get_turn_retrieval(
        self, turn_id: str, tenant_id: Optional[str] = None
    ) -> Optional[Dict[str, Any]]:
        clause = " WHERE turn_id = ?"
        params: List[Any] = [str(turn_id)]
        if tenant_id is not None:
            clause += " AND tenant_id = ?"
            params.append(tenant_id)
        row = self._fetchone(
            "SELECT * FROM turn_retrievals" + clause, tuple(params)
        )
        return self._turn_retrieval_row(row) if row is not None else None

    def list_turn_retrievals(
        self,
        tenant_id: Optional[str] = None,
        user_id: Optional[str] = None,
        conversation_id: Optional[str] = None,
        since: Optional[float] = None,
        until: Optional[float] = None,
        limit: int = 1000,
    ) -> List[Dict[str, Any]]:
        if limit <= 0:
            return []
        clauses: List[str] = []
        params: List[Any] = []
        for column, value in (
            ("tenant_id", tenant_id),
            ("user_id", user_id),
            ("conversation_id", conversation_id),
        ):
            if value is not None:
                clauses.append(f"{column} = ?")
                params.append(value)
        if since is not None:
            clauses.append("created_at >= ?")
            params.append(float(since))
        if until is not None:
            clauses.append("created_at <= ?")
            params.append(float(until))
        where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        params.append(int(limit))
        rows = self._fetchall(
            "SELECT * FROM turn_retrievals" + where +
            " ORDER BY created_at DESC, turn_id DESC LIMIT ?",
            tuple(params),
        )
        return [self._turn_retrieval_row(row) for row in rows]

    def prune_turn_retrievals(self, before: float) -> int:
        with self._lock:
            with self._lease() as connection:
                with connection.cursor() as cursor:
                    cursor.execute(
                        "DELETE FROM turn_retrievals WHERE created_at < %s",
                        (float(before),),
                    )
                    removed = max(0, cursor.rowcount)
                connection.commit()
        return removed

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

    def list_blocks(
        self, user_id: str, limit: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        if limit is not None and limit <= 0:
            return []
        sql = (
            "SELECT tenant_id, user_id, target_id, created_at FROM blocks "
            "WHERE user_id = ? "
            "ORDER BY created_at DESC, tenant_id ASC, target_id ASC"
        )
        params: List[Any] = [user_id]
        if limit is not None:
            sql += " LIMIT ?"
            params.append(int(limit))
        return self._fetchall(sql, params)

    # -------------------------------------------------------------- embeddings
    def _probe_embedding_index_mode(self) -> str:
        """``pgvector`` when the ``vector`` extension is installed, else ``json``.

        The probe reads the catalog through the same pool every other read
        uses; it does not patch or guess at the driver. A catalog that cannot
        be read is the absent branch: a deployment without the extension is
        the normal case, not an error.
        """

        try:
            row = self._fetchone(
                "SELECT 1 AS present FROM pg_extension WHERE extname = ?",
                ("vector",),
            )
        except Exception:  # pragma: no cover - defensive: catalog unavailable
            return "json"
        return "pgvector" if row is not None else "json"

    def embedding_index_mode(self) -> str:
        """Which read path answers embedding scans: ``json`` or ``pgvector``."""

        return self._embedding_mode

    def ensure_embedding_index(
        self,
        dimension: int,
        *,
        tenant_id: Optional[str] = None,
        kind: str = "hnsw",
        lists: int = 100,
        concurrent: bool = True,
        m: int = 16,
        ef_construction: int = 64,
        ef_search: int = 40,
    ) -> Dict[str, Any]:
        """Create the ANN index for one embedding dimension, or report why not.

        pgvector indexes a fixed-dimension vector, so the JSON text is cast to
        ``vector(<dim>)`` in a partial index over ``embedding_dim = <dim>``;
        the read uses the same cast so the planner can pick it. With
        ``tenant_id`` the plan targets that tenant's partial index only: the
        validity check, the drop of an invalid build and the report all use the
        tenant-named index, so a rebuild never touches the global one or another
        tenant's. Without the extension this is a no-op that reports
        ``mode: json``.
        """

        try:
            effective_ef_search = int(ef_search)
        except (TypeError, ValueError) as error:
            raise ValueError(
                "hnsw ef_search must be an integer >= 1"
            ) from error
        if effective_ef_search < 1:
            raise ValueError("hnsw ef_search must be an integer >= 1")
        self._embedding_hnsw_ef_search = effective_ef_search
        name, ddl = embedding_index_ddl(
            dimension,
            tenant_id=tenant_id,
            kind=kind,
            lists=lists,
            concurrent=concurrent,
            m=m,
            ef_construction=ef_construction,
        )
        dim = int(dimension)
        tenant = None if tenant_id is None else str(tenant_id)
        if self._embedding_mode != "pgvector":
            return {
                "mode": "json",
                "kind": str(kind).lower(),
                "dimension": dim,
                "tenant_id": tenant,
                "index": None,
                "created": False,
                "rebuilt": False,
                "reason": "pgvector extension is not installed",
            }
        existing = self._fetchone(
            "SELECT i.indisvalid AS valid FROM pg_index i "
            "JOIN pg_class c ON c.oid = i.indexrelid "
            "WHERE c.relname = ?",
            (name,),
        )
        if existing is not None and existing.get("valid"):
            return {
                "mode": "pgvector",
                "kind": str(kind).lower(),
                "dimension": dim,
                "tenant_id": tenant,
                "index": name,
                "created": False,
                "rebuilt": False,
                "reason": "index already present",
            }
        rebuilt = existing is not None
        if rebuilt:
            # An invalid index is left behind by a failed concurrent build;
            # drop it before retrying, or every retry fails the same way.
            self._run_ddl(
                f"DROP INDEX {'CONCURRENTLY ' if concurrent else ''}"
                f"IF EXISTS {name}"
            )
        self._run_ddl(ddl)
        return {
            "mode": "pgvector",
            "kind": str(kind).lower(),
            "dimension": dim,
            "tenant_id": tenant,
            "index": name,
            "created": True,
            "rebuilt": rebuilt,
            "reason": "created",
        }

    def drop_embedding_index(self, index_name: str, *, concurrent: bool = True) -> bool:
        """Drop one embedding index on pgvector; refuse anything not ours."""
        name = str(index_name)
        if re.fullmatch(r"idx_memory_embeddings_[a-z0-9_]+", name) is None:
            raise ValueError(f"invalid embedding index name: {index_name!r}")
        if self._embedding_mode != "pgvector":
            return False
        self._run_ddl(
            f"DROP INDEX {'CONCURRENTLY ' if concurrent else ''}IF EXISTS {name}")
        return True

    def exact_embedding_scan(
        self, tenant_id: str, vector: Sequence[float], k: int, *, model: str,
        ef_search: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        limit = int(k)
        if self._embedding_mode == "pgvector" and ef_search is not None:
            ef_search = int(ef_search)
            if ef_search < 1:
                raise ValueError("ef_search must be an integer >= 1")
        if limit <= 0:
            return []
        if self._embedding_mode != "pgvector":
            # The JSON path is the SQLite body: one implementation, and a
            # server without the extension never takes a different route.
            return super().exact_embedding_scan(
                tenant_id, vector, limit, model=model, ef_search=ef_search
            )
        if ef_search is None:
            ef_search = self._embedding_hnsw_ef_search
        values = [float(value) for value in vector]
        # The stored column stays TEXT (a typed column needs a fixed dimension
        # and a migration); the per-dimension cast matches both the read and
        # the partial HNSW/IVFFlat index, so the planner can use it without
        # changing what is stored.
        dimension = len(values)
        literal = json.dumps(values)
        # ``hnsw.ef_search`` is a transaction-local pgvector setting. Apply it
        # in the same transaction as the scan so a pooled connection cannot
        # hand the setting to the next query, and the planner sees it for this
        # ``<=>`` read. JSON mode never reaches this branch.
        with self._transaction_scope():
            self._execute(f"SET LOCAL hnsw.ef_search = {ef_search}")
            rows = self._fetchall(
                "SELECT e.memory_id AS memory_id, "
                f"(e.vector::vector({dimension}) <=> ?::vector({dimension})) AS distance "
                "FROM memory_embeddings e "
                "JOIN memories m ON m.id = e.memory_id "
                "WHERE e.tenant_id = ? AND e.model = ? "
                "AND e.embedding_dim = ? "
                "ORDER BY distance ASC, e.memory_id ASC "
                "LIMIT ?",
                (literal, str(tenant_id), model, dimension, limit),
            )
        return [
            {"memory_id": row["memory_id"], "score": 1.0 - float(row["distance"])}
            for row in rows
        ]

    def save_embedding(
        self, memory_id: str, model: str, vector: Sequence[float]
    ) -> None:
        values = [float(value) for value in vector]
        # The shared guard keeps the identity rule identical to SQLite; only
        # the write differs (ON CONFLICT instead of INSERT OR REPLACE).
        self._reject_embedding_identity(memory_id, model, len(values))
        tenant = self._embedding_tenant(memory_id) or ""
        self._upsert(
            "memory_embeddings",
            (
                "tenant_id",
                "memory_id",
                "model",
                "vector",
                "updated_at",
                "embedding_dim",
                "index_version",
            ),
            ("tenant_id", "memory_id", "model"),
            (
                tenant,
                memory_id,
                model,
                json.dumps(values),
                time.time(),
                len(values),
                "json",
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
                "priority",
                "dead_at",
                "last_error",
                "attempt_errors",
            ),
            "id",
            self._job_params(value),
        )
        return value

    def claim_job(
        self,
        now: float,
        lease: float = 300,
        skip_tenants: Sequence[str] = (),
    ) -> Optional[Dict[str, Any]]:
        """Same order as SQLite, in Postgres's scalar functions.

        ``MIN(a, b)``/``MAX(a, b)`` are SQLite's two-argument scalars; Postgres
        spells them ``LEAST``/``GREATEST``, so the inherited statement would
        raise instead of ordering. The arithmetic is otherwise identical, and
        the contract tests assert the same fixture order on all three adapters.
        """

        # Same tenant exclusion as SQLite, and for the same reason: the
        # filter has to run before LIMIT, or a batch skips its own winner
        # (#58). This adapter keeps its own copy of the statement because of
        # LEAST/GREATEST, so the contract test is what keeps the two honest.
        skipped = [str(tenant) for tenant in skip_tenants]
        filter_sql = ""
        if skipped:
            # Same COALESCE as SQLite: an empty tenant is the default tenant
            # everywhere else in the code, so the skip has to read it that way
            # (#58 review, F2). Qualified for the DRR join below.
            filter_sql = (
                " AND COALESCE(NULLIF(jobs.tenant_id, ''), 'default') NOT IN ("
                + ", ".join("?" for _ in skipped)
                + ")"
            )
        aging = aging_sql_params(now)
        parameters = (aging[0], *skipped, *aging[1:])
        drr = self._drr_enabled()
        table = "jobs LEFT JOIN queue_tenants ON queue_tenants.tenant_id = " \
            "COALESCE(NULLIF(jobs.tenant_id, ''), 'default')" if drr else "jobs"
        deficit_sql = " + COALESCE(queue_tenants.deficit, 0.0)" if drr else ""
        with self._lock:
            row = self._fetchone(
                "SELECT jobs.* FROM " + table + " WHERE jobs.status = 'pending' "
                "AND jobs.available_at <= ?" + filter_sql + " "
                "ORDER BY (jobs.priority + LEAST(?, GREATEST(0.0, (? - "
                "jobs.created_at) / ?))" + deficit_sql + ") "
                "DESC, jobs.available_at ASC, jobs.created_at ASC LIMIT 1",
                parameters,
            )
            if row is None:
                return None
            self._execute(
                "UPDATE jobs SET status = 'running', locked_at = ?, "
                "attempts = attempts + 1, updated_at = ? WHERE id = ?",
                (now, now, row["id"]),
            )
            if drr:
                tenant = str(row["tenant_id"] or "default")
                self._execute(
                    "INSERT INTO queue_tenants (tenant_id, deficit, updated_at) "
                    "VALUES (?, -1.0, ?) ON CONFLICT (tenant_id) DO UPDATE SET "
                    "deficit = queue_tenants.deficit - 1.0, "
                    "updated_at = EXCLUDED.updated_at",
                    (tenant, now),
                )
            updated = self._fetchone("SELECT * FROM jobs WHERE id = ?", (row["id"],))
            return self._job_from_row(updated) if updated else None

    def patch_job_payload(self, job_id: str, patch: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        if not patch:
            return self.get_job(str(job_id))
        with self._lock:
            changed = self._execute_count(
                "UPDATE jobs SET payload = (payload::jsonb || CAST(? AS jsonb))::text, "
                "updated_at = ? WHERE id = ?",
                (json.dumps(patch, ensure_ascii=False), time.time(), str(job_id)),
            )
        return self.get_job(str(job_id)) if changed else None

    def credit_queue_tenants(self, now: float, amount: float = 1.0) -> int:
        """Same credits as SQLite, in Postgres's upsert dialect."""

        if not self._drr_enabled():
            return 0
        with self._lock:
            self._execute(
                "INSERT INTO queue_tenants (tenant_id, deficit, updated_at) "
                "SELECT COALESCE(NULLIF(tenant_id, ''), 'default'), 0.0, ? "
                "FROM jobs WHERE status = 'pending' GROUP BY 1 "
                "ON CONFLICT (tenant_id) DO NOTHING",
                (now,),
            )
            credited = self._execute_count(
                "UPDATE queue_tenants SET "
                "deficit = LEAST(0.0, deficit + ?), updated_at = ? "
                "WHERE tenant_id IN (SELECT COALESCE(NULLIF(tenant_id, ''), "
                "'default') FROM jobs WHERE status = 'pending')",
                (float(amount), now),
            )
            self._execute(
                "DELETE FROM queue_tenants WHERE tenant_id NOT IN "
                "(SELECT COALESCE(NULLIF(tenant_id, ''), 'default') FROM jobs "
                "WHERE status = 'pending')"
            )
            return credited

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
            with self._lease() as connection, connection.cursor() as cursor:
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
        # #235 review F3: same contract as the SQLite sibling — a legacy cache
        # write inserts a completed row and never resets an in-flight one.
        self._execute(
            "INSERT INTO idempotency_keys "
            "(key, method, path, status, response, created_at, body_hash, "
            "expires_at, state, status_code, response_headers, completed_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'completed', ?, '{}', ?) "
            "ON CONFLICT (key) DO UPDATE SET "
            "method = EXCLUDED.method, path = EXCLUDED.path, "
            "status = EXCLUDED.status, response = EXCLUDED.response, "
            "created_at = EXCLUDED.created_at, body_hash = EXCLUDED.body_hash, "
            "expires_at = EXCLUDED.expires_at, status_code = EXCLUDED.status_code, "
            "response_headers = '{}', completed_at = EXCLUDED.completed_at "
            "WHERE idempotency_keys.state <> 'in_flight'",
            (
                key,
                method,
                path,
                int(status),
                json.dumps(response, ensure_ascii=False),
                now,
                body_hash,
                now + ttl,
                int(status),
                now,
            ),
        )

    # ------------------------------------------------------------------- DSAR
    def _hard_delete_scoped(
        self,
        user_id: str,
        scopes: Sequence[str],
        marker: Optional[Dict[str, Any]],
    ) -> Dict[str, int]:
        """Erase only the subject's relics in ``scopes``, atomically (#466)."""

        erased: Dict[str, int] = {}
        with self._lock:
            with self._transaction_scope() as connection:
                # #664: shared with the conversation-less trace sink.
                self._lock_subject(user_id)
                with connection.cursor() as cursor:
                    cursor.execute(
                        "SELECT id FROM memories WHERE "
                        "(meta::jsonb ->> 'user_id') = %s AND scope = ANY(%s)",
                        (user_id, list(scopes)),
                    )
                    memory_ids = [row["id"] for row in cursor.fetchall()]
                    if memory_ids:
                        cursor.execute(
                            "DELETE FROM memory_shares WHERE memory_id = ANY(%s)",
                            (memory_ids,),
                        )
                        erased["shares"] = max(0, cursor.rowcount)
                        cursor.execute(
                            "DELETE FROM memory_embeddings "
                            "WHERE memory_id = ANY(%s)",
                            (memory_ids,),
                        )
                        erased["embeddings"] = max(0, cursor.rowcount)
                        # A decision row stores the relic's raw text; the
                        # whole-subject erase deletes it by memory id and the
                        # scoped erase must not leave the text behind (#466).
                        cursor.execute(
                            "DELETE FROM write_decisions "
                            "WHERE memory_id = ANY(%s)",
                            (memory_ids,),
                        )
                        erased["write_decisions"] = max(0, cursor.rowcount)
                        cursor.execute(
                            "DELETE FROM memories WHERE id = ANY(%s)",
                            (memory_ids,),
                        )
                        erased["memories"] = max(0, cursor.rowcount)
                    else:
                        erased.update(
                            {
                                "memories": 0,
                                "embeddings": 0,
                                "shares": 0,
                                "write_decisions": 0,
                            }
                        )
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

    def hard_delete_user_data(
        self,
        user_id: str,
        marker: Optional[Dict[str, Any]] = None,
        *,
        scopes: Optional[Sequence[str]] = None,
    ) -> Dict[str, int]:
        """Erase every row belonging to ``user_id``. DSAR only; no tombstones.

        The connection runs with ``autocommit=True``, so an explicit
        transaction block is required: the deletes, the idempotency-response
        sweep, and the optional ``marker`` event commit together or not at all.

        ``scopes`` narrows the erase to relics in those scopes (#466).
        """

        scopes = normalise_scopes(scopes)
        if scopes is not None:
            return self._hard_delete_scoped(user_id, scopes, marker)

        statements = (
            (
                "approvals",
                "DELETE FROM memory_approvals WHERE user_id = %s",
                (user_id,),
            ),
            (
                "media_reviews",
                "DELETE FROM media_reviews WHERE asset_id IN "
                "(SELECT id FROM media_assets WHERE user_id = %s)",
                (user_id,),
            ),
            (
                "media_assets",
                "DELETE FROM media_assets WHERE user_id = %s",
                (user_id,),
            ),
            (
                "usage",
                "DELETE FROM usage_records WHERE user_id = %s OR conversation_id IN "
                "(SELECT id FROM conversations WHERE user_id = %s)",
                (user_id, user_id),
            ),
            (
                "traces",
                "DELETE FROM turn_traces WHERE user_id = %s OR conversation_id IN "
                "(SELECT id FROM conversations WHERE user_id = %s)",
                (user_id, user_id),
            ),
            (
                "retrievals",
                "DELETE FROM turn_retrievals WHERE user_id = %s OR conversation_id IN "
                "(SELECT id FROM conversations WHERE user_id = %s)",
                (user_id, user_id),
            ),
            (
                "turn_records",
                "DELETE FROM turn_records WHERE user_id = %s OR conversation_id IN "
                "(SELECT id FROM conversations WHERE user_id = %s)",
                (user_id, user_id),
            ),
            (
                "patterns",
                "DELETE FROM memory_patterns WHERE user_id = %s",
                (user_id,),
            ),
            (
                "embeddings",
                "DELETE FROM memory_embeddings WHERE memory_id IN "
                "(SELECT id FROM memories WHERE (meta::jsonb ->> 'user_id') = %s)",
                (user_id,),
            ),
            (
                "webhook_deliveries",
                "DELETE FROM webhook_deliveries WHERE event_id IN "
                "(SELECT id FROM events WHERE type != 'dsar.erased' AND "
                + event_owner_predicate("%s", "(payload::jsonb ->> 'user_id')")
                + ")",
                (user_id, user_id),
            ),
            (
                "events",
                "DELETE FROM events WHERE type != 'dsar.erased' AND "
                + event_owner_predicate("%s", "(payload::jsonb ->> 'user_id')"),
                (user_id, user_id),
            ),
            (
                "episode_memories",
                "DELETE FROM episode_memories WHERE episode_id IN "
                "(SELECT id FROM episodes WHERE conversation_id IN "
                "(SELECT id FROM conversations WHERE user_id = %s))",
                (user_id,),
            ),
            (
                "episodes",
                "DELETE FROM episodes WHERE conversation_id IN "
                "(SELECT id FROM conversations WHERE user_id = %s)",
                (user_id,),
            ),
            (
                "write_decisions",
                "DELETE FROM write_decisions WHERE user_id = %s OR "
                "conversation_id IN (SELECT id FROM conversations "
                "WHERE user_id = %s) OR memory_id IN "
                "(SELECT id FROM memories WHERE (meta::jsonb ->> 'user_id') = %s)",
                (user_id, user_id, user_id),
            ),
            (
                "messages",
                "DELETE FROM messages WHERE conversation_id IN "
                "(SELECT id FROM conversations WHERE user_id = %s)",
                (user_id,),
            ),
            (
                "stream_frames",
                "DELETE FROM stream_frames WHERE EXISTS ("
                "SELECT 1 FROM conversations c WHERE c.user_id = %s AND "
                "left(stream_frames.turn_id, length(c.id) + 1) = c.id || ':')",
                (user_id,),
            ),
            (
                "scene_members",
                "DELETE FROM scene_members WHERE scene_id IN "
                "(SELECT id FROM scenes WHERE conversation_id IN "
                "(SELECT id FROM conversations WHERE user_id = %s))",
                (user_id,),
            ),
            (
                "scenes",
                "DELETE FROM scenes WHERE conversation_id IN "
                "(SELECT id FROM conversations WHERE user_id = %s)",
                (user_id,),
            ),
            (
                "conversations",
                "DELETE FROM persona_exposures WHERE conversation_id IN "
                "(SELECT id FROM conversations WHERE user_id = %s)",
                (user_id,),
            ),
            ("conversations", "DELETE FROM conversations WHERE user_id = %s", (user_id,)),
            (
                "shares",
                "DELETE FROM memory_shares WHERE "
                "(grantee_kind = 'user' AND grantee_id = %s) OR "
                "granted_by = %s OR memory_id IN "
                "(SELECT id FROM memories "
                "WHERE (meta::jsonb ->> 'user_id') = %s)",
                (user_id, user_id, user_id),
            ),
            (
                "memories",
                "DELETE FROM memories WHERE (meta::jsonb ->> 'user_id') = %s",
                (user_id,),
            ),
            ("relationships", "DELETE FROM relationship_events WHERE user_id = %s", (user_id,)),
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
                "proactive_prefs",
                "DELETE FROM proactive_prefs WHERE user_id = %s",
                (user_id,),
            ),
            (
                "subscriptions",
                "DELETE FROM subscriptions WHERE user_id = %s",
                (user_id,),
            ),
            (
                "proactive",
                "DELETE FROM proactive_outcomes WHERE decision_id IN "
                "(SELECT id FROM proactive_decisions WHERE user_id = %s)",
                (user_id,),
            ),
            (
                "proactive",
                "DELETE FROM proactive_decisions WHERE user_id = %s",
                (user_id,),
            ),
            (
                "proactive",
                "DELETE FROM proactive_events WHERE user_id = %s",
                (user_id,),
            ),
            (
                "proactive_deliveries",
                "DELETE FROM proactive_deliveries WHERE user_id = %s",
                (user_id,),
            ),
            (
                "inbox_items",
                "DELETE FROM inbox_items WHERE user_id = %s",
                (user_id,),
            ),
        )

        erased: Dict[str, int] = {}
        with self._lock:
            with self._transaction_scope() as connection:
                # #664: the trace sink takes the same lock, so an erase cannot
                # commit between a conversation-less trace's check and write.
                self._lock_subject(user_id)
                with connection.cursor() as cursor:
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
                        erased[name] = erased.get(name, 0) + max(0, cursor.rowcount)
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
                    cursor.execute("SELECT id, payload FROM outbox")
                    outbox_ids = []
                    for row in cursor.fetchall():
                        payload = row["payload"]
                        if isinstance(payload, str):
                            try:
                                payload = json.loads(payload)
                            except (TypeError, ValueError):
                                # Keep rows that cannot be inspected: erase
                                # must never delete another user's event on
                                # bad JSON, exactly like the SQLite sweep.
                                continue
                        if _json_references_user(
                            payload, user_id, conversation_ids + message_ids
                        ):
                            outbox_ids.append(row["id"])
                    if outbox_ids:
                        cursor.execute(
                            "DELETE FROM outbox_consumers WHERE event_id = ANY(%s)",
                            (outbox_ids,),
                        )
                        cursor.execute(
                            "DELETE FROM outbox WHERE id = ANY(%s)", (outbox_ids,)
                        )
                    erased["outbox"] = len(outbox_ids)
                    cursor.execute("SELECT id, payload FROM jobs")
                    job_ids = []
                    for row in cursor.fetchall():
                        payload = row["payload"]
                        if isinstance(payload, str):
                            try:
                                payload = json.loads(payload)
                            except (TypeError, ValueError):
                                # Keep rows that cannot be inspected: erase
                                # must never delete a job on unreadable JSON,
                                # exactly like the outbox sweep above.
                                continue
                        if _json_references_user(
                            payload, user_id, conversation_ids + message_ids
                        ):
                            job_ids.append(row["id"])
                    if job_ids:
                        cursor.execute(
                            "DELETE FROM jobs WHERE id = ANY(%s)", (job_ids,)
                        )
                    erased["jobs"] = len(job_ids)
                    cursor.execute("SELECT id, payload FROM webhook_events")
                    webhook_ids = []
                    for row in cursor.fetchall():
                        try:
                            payload = json.loads(row["payload"] or "{}")
                        except (TypeError, ValueError):
                            # Keep rows that cannot be inspected: erase must
                            # never rewrite a delivery it cannot attribute.
                            continue
                        if _json_references_user(
                            payload, user_id, conversation_ids + message_ids
                        ):
                            webhook_ids.append(row["id"])
                    webhook_stub = json.dumps(ERASED_WEBHOOK_PAYLOAD, ensure_ascii=False)
                    for webhook_id in webhook_ids:
                        cursor.execute(
                            "UPDATE webhook_events SET payload = %s WHERE id = %s",
                            (webhook_stub, webhook_id),
                        )
                    erased["webhook_events"] = len(webhook_ids)
                    # #612: the one table a subject erase cannot reach is still
                    # counted, so the marker carries one key per real table.
                    # ``lar_state`` is keyed by character and has no user column
                    # (``dsar.ERASE_EXEMPTIONS``), so this zero is structural,
                    # not a missing count: a non-zero value only becomes possible
                    # when a sweep names the characters the erase touched, which
                    # is a different path (G3, #120).
                    erased["lar_state"] = 0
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

