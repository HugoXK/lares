"""Ordered migration registry: one entry per forward-only step (#232).

The ladders in ``SqliteRepository`` and ``PostgresRepository`` used to carry a
version number inside an ``INSERT``, inline SQL and no name, so the two copies
had to agree by hand and nothing could enumerate the steps. This module is the
single ordered source; the adapters only walk it.

Each entry keeps the exact SQL text the card's ladder executed before. ``#224``
hashes that text into ``schema_migrations.checksum``, so a byte edit here reads
as drift on every existing database: move constants, never rewrite DDL.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import (
    Any,
    Callable,
    Dict,
    Iterable,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Union,
)

SCHEMA_V1 = """
CREATE TABLE IF NOT EXISTS characters (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    card TEXT NOT NULL,
    created_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS conversations (
    id TEXT PRIMARY KEY,
    character_id TEXT NOT NULL,
    user_id TEXT NOT NULL,
    branch_id TEXT NOT NULL,
    parent_id TEXT,
    turn INTEGER NOT NULL,
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_conversations_character ON conversations(character_id);

CREATE TABLE IF NOT EXISTS messages (
    id TEXT PRIMARY KEY,
    conversation_id TEXT NOT NULL,
    role TEXT NOT NULL,
    text TEXT NOT NULL,
    turn INTEGER NOT NULL,
    engine TEXT,
    created_at REAL NOT NULL,
    meta TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_messages_conversation ON messages(conversation_id);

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
    meta TEXT NOT NULL,
    character_id TEXT,
    user_id TEXT
);
CREATE INDEX IF NOT EXISTS idx_memories_character_branch
    ON memories(character_id, branch_id, status);

CREATE TABLE IF NOT EXISTS relationships (
    character_id TEXT NOT NULL,
    user_id TEXT NOT NULL,
    affinity REAL NOT NULL,
    level INTEGER NOT NULL,
    interactions INTEGER NOT NULL,
    last_interaction_at REAL,
    PRIMARY KEY (character_id, user_id)
);

CREATE TABLE IF NOT EXISTS lar_state (
    lar_id TEXT PRIMARY KEY,
    payload TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS events (
    id TEXT PRIMARY KEY,
    session_id TEXT,
    type TEXT NOT NULL,
    payload TEXT NOT NULL,
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_events_session ON events(session_id);

CREATE TABLE IF NOT EXISTS proactive_events (
    id TEXT PRIMARY KEY,
    character_id TEXT NOT NULL,
    user_id TEXT NOT NULL,
    kind TEXT NOT NULL,
    payload TEXT NOT NULL,
    decision TEXT NOT NULL,
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_proactive_character ON proactive_events(character_id);

CREATE TABLE IF NOT EXISTS subscriptions (
    user_id TEXT PRIMARY KEY,
    plan TEXT NOT NULL,
    status TEXT NOT NULL,
    expires_at REAL,
    updated_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS transactions (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    sku TEXT NOT NULL,
    amount REAL NOT NULL,
    currency TEXT NOT NULL,
    provider TEXT NOT NULL,
    status TEXT NOT NULL,
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_transactions_user ON transactions(user_id);

CREATE TABLE IF NOT EXISTS moderation_logs (
    id TEXT PRIMARY KEY,
    content_type TEXT NOT NULL,
    content_id TEXT,
    action TEXT NOT NULL,
    labels TEXT NOT NULL,
    reporter_id TEXT,
    reason TEXT,
    created_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS blocks (
    user_id TEXT NOT NULL,
    target_id TEXT NOT NULL,
    created_at REAL NOT NULL,
    PRIMARY KEY (user_id, target_id)
);

CREATE TABLE IF NOT EXISTS idempotency_keys (
    key TEXT PRIMARY KEY,
    method TEXT NOT NULL,
    path TEXT NOT NULL,
    status INTEGER NOT NULL,
    response TEXT NOT NULL,
    created_at REAL NOT NULL
);
"""

OUTBOX_SCHEMA = """
CREATE TABLE IF NOT EXISTS outbox (
    id TEXT PRIMARY KEY, tenant_id TEXT NOT NULL DEFAULT 'default',
    type TEXT NOT NULL, version INTEGER NOT NULL DEFAULT 1,
    occurred_at REAL NOT NULL, trace_id TEXT NOT NULL DEFAULT '',
    causation_id TEXT NOT NULL DEFAULT '', payload TEXT NOT NULL,
    attempts INTEGER NOT NULL DEFAULT 0, available_at REAL NOT NULL,
    locked_by TEXT, locked_at REAL, lease_expires_at REAL,
    published_at REAL, last_error TEXT
);
CREATE INDEX IF NOT EXISTS idx_outbox_pending ON outbox(published_at, available_at);
CREATE TABLE IF NOT EXISTS outbox_consumers (
    consumer TEXT NOT NULL, event_id TEXT NOT NULL, consumed_at REAL NOT NULL,
    PRIMARY KEY (consumer, event_id)
);
"""

# #224: each Postgres step's DDL lives in one constant, so the text executed
# and the text hashed are the same object. Frozen: whitespace edits change the
# recorded digest. The tables themselves are created up front like before.
POSTGRES_V5_TABLE = """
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
    """
POSTGRES_V6_TABLE = """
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
    """
POSTGRES_V7_TABLE = """
    CREATE TABLE IF NOT EXISTS memory_embeddings (
        memory_id TEXT PRIMARY KEY,
        model TEXT NOT NULL,
        vector TEXT NOT NULL,
        updated_at DOUBLE PRECISION NOT NULL
    )
    """
# P01b-3 (#3): the three outbox objects now have their own numbered Postgres
# step, the counterpart of the SQLite v8 text. A fresh database creates them
# here; a database built by the old flat baseline already has them, so the
# statements stay ``IF NOT EXISTS`` and the open adopts the step once its
# post-check proves both tables exist.
POSTGRES_V8_OUTBOX = (
    """
    CREATE TABLE IF NOT EXISTS outbox (
        id TEXT PRIMARY KEY, tenant_id TEXT NOT NULL DEFAULT 'default',
        type TEXT NOT NULL, version INTEGER NOT NULL DEFAULT 1,
        occurred_at DOUBLE PRECISION NOT NULL, trace_id TEXT NOT NULL DEFAULT '',
        causation_id TEXT NOT NULL DEFAULT '', payload JSONB NOT NULL,
        attempts INTEGER NOT NULL DEFAULT 0, available_at DOUBLE PRECISION NOT NULL,
        locked_by TEXT, locked_at DOUBLE PRECISION,
        lease_expires_at DOUBLE PRECISION, published_at DOUBLE PRECISION,
        last_error TEXT
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_outbox_pending ON outbox(published_at, available_at)",
    "CREATE TABLE IF NOT EXISTS outbox_consumers (consumer TEXT NOT NULL, "
    "event_id TEXT NOT NULL, consumed_at DOUBLE PRECISION NOT NULL, "
    "PRIMARY KEY (consumer, event_id))",
)

# #234: same forward-only step as the SQLite ladder. v8 is now on both ladders;
# v9 keeps its own text because the two adapters hash different dialects.
POSTGRES_V9_RATE_LIMIT = (
    "CREATE TABLE IF NOT EXISTS rate_limit_buckets ("
    " bucket_key TEXT PRIMARY KEY, tokens DOUBLE PRECISION NOT NULL,"
    " updated_at DOUBLE PRECISION NOT NULL)",
    "CREATE TABLE IF NOT EXISTS concurrency_leases ("
    " tenant_id TEXT NOT NULL, slot INTEGER NOT NULL, holder TEXT NOT NULL,"
    " expires_at DOUBLE PRECISION NOT NULL, PRIMARY KEY (tenant_id, slot))",
)

# #38 / P35a-2: per-user proactive preferences, one row per
# ``(tenant_id, user_id)``. The fatigue policy already lives in
# ``lares/proactive.py`` (P35a-1); this is its durable store.
MIGRATION_V11_PROACTIVE_PREFS = """
CREATE TABLE IF NOT EXISTS proactive_prefs (
    user_id TEXT NOT NULL,
    tenant_id TEXT NOT NULL DEFAULT 'default',
    fatigue REAL NOT NULL DEFAULT 0.0,
    fatigue_updated_at REAL NOT NULL DEFAULT 0.0,
    mute_until REAL,
    snooze_until REAL,
    last_feedback TEXT,
    PRIMARY KEY (tenant_id, user_id)
);
"""

POSTGRES_V11_PROACTIVE_PREFS = (
    "CREATE TABLE IF NOT EXISTS proactive_prefs ("
    " user_id TEXT NOT NULL, tenant_id TEXT NOT NULL DEFAULT 'default',"
    " fatigue DOUBLE PRECISION NOT NULL DEFAULT 0.0,"
    " fatigue_updated_at DOUBLE PRECISION NOT NULL DEFAULT 0.0,"
    " mute_until DOUBLE PRECISION, snooze_until DOUBLE PRECISION,"
    " last_feedback TEXT, PRIMARY KEY (tenant_id, user_id))",
)

# #20: unique per user, so create is idempotent without a read-then-write race.
MIGRATION_V12_PATTERNS = """
CREATE TABLE IF NOT EXISTS memory_patterns (
    id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL DEFAULT 'default',
    user_id TEXT NOT NULL,
    pattern TEXT NOT NULL,
    warning TEXT,
    created_at REAL NOT NULL,
    meta TEXT NOT NULL
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_memory_patterns_unique
    ON memory_patterns(tenant_id, user_id, pattern);
"""

POSTGRES_V12_PATTERNS = (
    "CREATE TABLE IF NOT EXISTS memory_patterns ("
    " id TEXT PRIMARY KEY, tenant_id TEXT NOT NULL DEFAULT 'default',"
    " user_id TEXT NOT NULL, pattern TEXT NOT NULL, warning TEXT,"
    " created_at DOUBLE PRECISION NOT NULL, meta TEXT NOT NULL)",
    "CREATE UNIQUE INDEX IF NOT EXISTS idx_memory_patterns_unique "
    "ON memory_patterns(tenant_id, user_id, pattern)",
)

# P05a-2 (#7): hashed, scoped API keys. ``key_prefix`` is the public lookup
# handle, so it is unique across tenants; every accessor still filters on
# ``tenant_id`` so a prefix alone cannot read another tenant's row. The secret
# is never stored, only the scrypt digest ``lares/apikeys.py`` produced.
# v12 is already taken by the memory-pattern store (#20), so this step is v13.
MIGRATION_V13_API_KEYS = """
CREATE TABLE IF NOT EXISTS api_keys (
    id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL DEFAULT 'default',
    key_prefix TEXT NOT NULL UNIQUE,
    key_hash TEXT NOT NULL,
    scopes_json TEXT NOT NULL,
    created_at REAL NOT NULL,
    revoked_at REAL,
    last_used_at REAL
);
CREATE INDEX IF NOT EXISTS idx_api_keys_tenant ON api_keys(tenant_id);
"""

POSTGRES_V13_API_KEYS = (
    "CREATE TABLE IF NOT EXISTS api_keys ("
    " id TEXT PRIMARY KEY, tenant_id TEXT NOT NULL DEFAULT 'default',"
    " key_prefix TEXT NOT NULL UNIQUE, key_hash TEXT NOT NULL,"
    " scopes_json TEXT NOT NULL, created_at DOUBLE PRECISION NOT NULL,"
    " revoked_at DOUBLE PRECISION, last_used_at DOUBLE PRECISION)",
    "CREATE INDEX IF NOT EXISTS idx_api_keys_tenant ON api_keys(tenant_id)",
)

# #53: outbound webhook endpoints and their delivery ledger. ``secret_hash`` is
# a display/audit digest of ``secret``; nothing reads it on the send path and no
# uniqueness is enforced on it (ADR 0006). ``secret`` is retained because an
# outbound signature needs the key itself, not a one-way hash.
MIGRATION_V14_WEBHOOKS = """
CREATE TABLE IF NOT EXISTS webhook_endpoints (
    id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL DEFAULT 'default',
    url TEXT NOT NULL,
    secret_hash TEXT NOT NULL,
    secret TEXT NOT NULL,
    events TEXT NOT NULL DEFAULT '[]',
    active INTEGER NOT NULL DEFAULT 1,
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_webhook_endpoints_tenant
    ON webhook_endpoints(tenant_id, active);
CREATE TABLE IF NOT EXISTS webhook_deliveries (
    id TEXT PRIMARY KEY,
    endpoint_id TEXT NOT NULL,
    event_id TEXT NOT NULL,
    idempotency_key TEXT NOT NULL UNIQUE,
    attempt INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'pending',
    response_code INTEGER,
    response_snippet TEXT NOT NULL DEFAULT '',
    next_attempt_at REAL,
    created_at REAL NOT NULL,
    delivered_at REAL,
    replay_count INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_webhook_deliveries_status
    ON webhook_deliveries(status, next_attempt_at);
CREATE INDEX IF NOT EXISTS idx_webhook_deliveries_endpoint
    ON webhook_deliveries(endpoint_id, created_at);
"""

POSTGRES_V14_WEBHOOKS = (
    "CREATE TABLE IF NOT EXISTS webhook_endpoints ("
    " id TEXT PRIMARY KEY, tenant_id TEXT NOT NULL DEFAULT 'default',"
    " url TEXT NOT NULL, secret_hash TEXT NOT NULL, secret TEXT NOT NULL,"
    " events TEXT NOT NULL DEFAULT '[]',"
    " active INTEGER NOT NULL DEFAULT 1,"
    " created_at DOUBLE PRECISION NOT NULL)",
    "CREATE INDEX IF NOT EXISTS idx_webhook_endpoints_tenant "
    "ON webhook_endpoints(tenant_id, active)",
    "CREATE TABLE IF NOT EXISTS webhook_deliveries ("
    " id TEXT PRIMARY KEY, endpoint_id TEXT NOT NULL, event_id TEXT NOT NULL,"
    " idempotency_key TEXT NOT NULL UNIQUE,"
    " attempt INTEGER NOT NULL DEFAULT 0,"
    " status TEXT NOT NULL DEFAULT 'pending', response_code INTEGER,"
    " response_snippet TEXT NOT NULL DEFAULT '',"
    " next_attempt_at DOUBLE PRECISION,"
    " created_at DOUBLE PRECISION NOT NULL,"
    " delivered_at DOUBLE PRECISION,"
    " replay_count INTEGER NOT NULL DEFAULT 0)",
    "CREATE INDEX IF NOT EXISTS idx_webhook_deliveries_status "
    "ON webhook_deliveries(status, next_attempt_at)",
    "CREATE INDEX IF NOT EXISTS idx_webhook_deliveries_endpoint "
    "ON webhook_deliveries(endpoint_id, created_at)",
)

# #12 P10a: the temporal columns that let a relic carry the time it is *about*
# (``event_time``) and the half-open window it is true in
# (``valid_from`` <= t < ``valid_to``). ``valid_to`` is NULL while a relic is
# still current; supersession closes the window instead of deleting the row, so
# an ``as_of`` read can still answer "what did we believe last week?".
# ``temporal_confidence`` is 0 for backfilled rows: a pre-v15 relic has a
# window (its creation instant) but nobody ever asserted when it happened.
MIGRATION_V15_MEMORIES = (
    "ALTER TABLE memories ADD COLUMN event_time REAL",
    "ALTER TABLE memories ADD COLUMN valid_from REAL",
    "ALTER TABLE memories ADD COLUMN valid_to REAL",
    "ALTER TABLE memories ADD COLUMN superseded_by TEXT",
    "ALTER TABLE memories ADD COLUMN temporal_confidence REAL NOT NULL DEFAULT 0",
    "ALTER TABLE memories ADD COLUMN tombstoned_at REAL",
    "UPDATE memories SET valid_from = COALESCE(event_time, created_at) "
    "WHERE valid_from IS NULL",
    # A pre-v15 supersession left only the pointer in ``meta`` and no window
    # end; promote the pointer into the new column, then close the row at the
    # successor's start. A historical read after both statements then sees
    # only the newer one instead of both.
    "UPDATE memories SET superseded_by = "
    "json_extract(meta, '$.superseded_by') "
    "WHERE superseded_by IS NULL AND status = 'superseded' "
    "AND json_extract(meta, '$.superseded_by') IS NOT NULL",
    "UPDATE memories SET valid_to = ("
    "SELECT successor.valid_from FROM memories AS successor "
    "WHERE successor.id = memories.superseded_by) "
    "WHERE valid_to IS NULL AND superseded_by IS NOT NULL",
    "CREATE INDEX IF NOT EXISTS idx_memories_valid_window "
    "ON memories(character_id, branch_id, valid_from, valid_to)",
    "CREATE TABLE IF NOT EXISTS write_decisions ("
    " id TEXT PRIMARY KEY, tenant_id TEXT NOT NULL DEFAULT 'default',"
    " character_id TEXT, branch_id TEXT, memory_id TEXT,"
    " conversation_id TEXT, user_id TEXT,"
    " action TEXT NOT NULL, reason_code TEXT NOT NULL, text TEXT NOT NULL,"
    " scores_json TEXT NOT NULL, supersedes TEXT,"
    " source_turn INTEGER NOT NULL DEFAULT 0, created_at REAL NOT NULL)",
    "CREATE INDEX IF NOT EXISTS idx_write_decisions_tenant "
    "ON write_decisions(tenant_id, created_at)",
    "CREATE INDEX IF NOT EXISTS idx_write_decisions_memory "
    "ON write_decisions(memory_id)",
    "CREATE INDEX IF NOT EXISTS idx_write_decisions_conversation "
    "ON write_decisions(conversation_id)",
    "CREATE TABLE IF NOT EXISTS episodes ("
    " id TEXT PRIMARY KEY, tenant_id TEXT NOT NULL DEFAULT 'default',"
    " conversation_id TEXT NOT NULL, character_id TEXT,"
    " branch_id TEXT NOT NULL DEFAULT 'main', ordinal INTEGER NOT NULL,"
    " started_at REAL NOT NULL, ended_at REAL NOT NULL,"
    " turn_start INTEGER NOT NULL, turn_end INTEGER NOT NULL,"
    " boundary_reason TEXT NOT NULL, meta TEXT NOT NULL,"
    " UNIQUE(tenant_id, conversation_id, ordinal))",
    "CREATE INDEX IF NOT EXISTS idx_episodes_conversation "
    "ON episodes(tenant_id, conversation_id, ordinal)",
    "CREATE TABLE IF NOT EXISTS episode_memories ("
    " episode_id TEXT NOT NULL, memory_id TEXT NOT NULL,"
    " PRIMARY KEY (episode_id, memory_id))",
    "CREATE INDEX IF NOT EXISTS idx_episode_memories_memory "
    "ON episode_memories(memory_id)",
)

POSTGRES_V15_MEMORIES = (
    "ALTER TABLE memories ADD COLUMN IF NOT EXISTS event_time DOUBLE PRECISION",
    "ALTER TABLE memories ADD COLUMN IF NOT EXISTS valid_from DOUBLE PRECISION",
    "ALTER TABLE memories ADD COLUMN IF NOT EXISTS valid_to DOUBLE PRECISION",
    "ALTER TABLE memories ADD COLUMN IF NOT EXISTS superseded_by TEXT",
    "ALTER TABLE memories ADD COLUMN IF NOT EXISTS temporal_confidence "
    "DOUBLE PRECISION NOT NULL DEFAULT 0",
    "ALTER TABLE memories ADD COLUMN IF NOT EXISTS tombstoned_at DOUBLE PRECISION",
    "UPDATE memories SET valid_from = COALESCE(event_time, created_at) "
    "WHERE valid_from IS NULL",
    "UPDATE memories SET superseded_by = (meta::jsonb ->> 'superseded_by') "
    "WHERE superseded_by IS NULL AND status = 'superseded' "
    "AND (meta::jsonb ->> 'superseded_by') IS NOT NULL",
    "UPDATE memories SET valid_to = successor.valid_from "
    "FROM memories AS successor "
    "WHERE memories.superseded_by = successor.id AND memories.valid_to IS NULL",
    "CREATE INDEX IF NOT EXISTS idx_memories_valid_window "
    "ON memories(character_id, branch_id, valid_from, valid_to)",
    "CREATE TABLE IF NOT EXISTS write_decisions ("
    " id TEXT PRIMARY KEY, tenant_id TEXT NOT NULL DEFAULT 'default',"
    " character_id TEXT, branch_id TEXT, memory_id TEXT,"
    " conversation_id TEXT, user_id TEXT,"
    " action TEXT NOT NULL, reason_code TEXT NOT NULL, text TEXT NOT NULL,"
    " scores_json TEXT NOT NULL, supersedes TEXT,"
    " source_turn INTEGER NOT NULL DEFAULT 0,"
    " created_at DOUBLE PRECISION NOT NULL)",
    "CREATE INDEX IF NOT EXISTS idx_write_decisions_tenant "
    "ON write_decisions(tenant_id, created_at)",
    "CREATE INDEX IF NOT EXISTS idx_write_decisions_memory "
    "ON write_decisions(memory_id)",
    "CREATE INDEX IF NOT EXISTS idx_write_decisions_conversation "
    "ON write_decisions(conversation_id)",
    "CREATE TABLE IF NOT EXISTS episodes ("
    " id TEXT PRIMARY KEY, tenant_id TEXT NOT NULL DEFAULT 'default',"
    " conversation_id TEXT NOT NULL, character_id TEXT,"
    " branch_id TEXT NOT NULL DEFAULT 'main', ordinal INTEGER NOT NULL,"
    " started_at DOUBLE PRECISION NOT NULL, ended_at DOUBLE PRECISION NOT NULL,"
    " turn_start INTEGER NOT NULL, turn_end INTEGER NOT NULL,"
    " boundary_reason TEXT NOT NULL, meta TEXT NOT NULL,"
    " UNIQUE(tenant_id, conversation_id, ordinal))",
    "CREATE INDEX IF NOT EXISTS idx_episodes_conversation "
    "ON episodes(tenant_id, conversation_id, ordinal)",
    "CREATE TABLE IF NOT EXISTS episode_memories ("
    " episode_id TEXT NOT NULL, memory_id TEXT NOT NULL,"
    " PRIMARY KEY (episode_id, memory_id))",
    "CREATE INDEX IF NOT EXISTS idx_episode_memories_memory "
    "ON episode_memories(memory_id)",)

MIGRATION_V16_JOBS = (
    "ALTER TABLE jobs ADD COLUMN priority INTEGER NOT NULL DEFAULT 0",
    "ALTER TABLE jobs ADD COLUMN dead_at REAL",
    "ALTER TABLE jobs ADD COLUMN last_error TEXT",
    "ALTER TABLE jobs ADD COLUMN attempt_errors TEXT",
    "CREATE INDEX IF NOT EXISTS idx_jobs_priority "
    "ON jobs(status, priority DESC, available_at)",
    "CREATE INDEX IF NOT EXISTS idx_jobs_tenant "
    "ON jobs(status, tenant_id, available_at)",
)

#: v17: per-tenant deficit counters for claim fairness (#58). ``deficit`` is
#: credits, not a queue: a tenant gains one per rotation and loses one per
#: claim, so it accumulates a claim on future turns instead of restarting each
#: tick. A tenant with no row is treated as 0 and created on its first claim.
MIGRATION_V17_QUEUE_TENANTS = (
    "CREATE TABLE IF NOT EXISTS queue_tenants ("
    "tenant_id TEXT PRIMARY KEY, "
    "deficit REAL NOT NULL DEFAULT 0, "
    "updated_at REAL NOT NULL DEFAULT 0)"
)

# v18 (#31 slice 1): Tavern world-info entries as rows. The table and index are
# written once and both dialects run that same text, so a column cannot exist on
# one adapter and be missing on the other. The version lives in one constant:
# the slice that loses the race for 18 moves one line and rebases.
LORE_MIGRATION_VERSION = 18
LORE_ENTRIES_TABLE_SQL = (
    "CREATE TABLE IF NOT EXISTS lore_entries ("
    "id TEXT PRIMARY KEY,"
    "character_id TEXT NOT NULL,"
    "keys_json TEXT NOT NULL DEFAULT '[]',"
    "secondary_keys_json TEXT NOT NULL DEFAULT '[]',"
    "content TEXT NOT NULL,"
    "priority INTEGER NOT NULL DEFAULT 0,"
    "position TEXT NOT NULL DEFAULT 'after',"
    "recursive INTEGER NOT NULL DEFAULT 0,"
    "enabled INTEGER NOT NULL DEFAULT 1,"
    "embedding_json TEXT,"
    "ordinal INTEGER NOT NULL DEFAULT 0,"
    "created_at DOUBLE PRECISION NOT NULL)"
)
LORE_ENTRIES_INDEX_SQL = (
    "CREATE INDEX IF NOT EXISTS idx_lore_entries_character "
    "ON lore_entries(character_id, priority DESC, ordinal ASC)"
)
POSTGRES_V18_LORE = (LORE_ENTRIES_TABLE_SQL, LORE_ENTRIES_INDEX_SQL)
MIGRATION_V18_LORE = ";\n".join(POSTGRES_V18_LORE) + ";"

# #403 (slice 1 of #372): the four facts a relic needs to be admitted and found
# again without guessing - the scope that owns it, the id inside that scope, the
# provenance tier that says how far it is trusted, and a reference back to the
# source it came from. They were derivable from ``meta`` before, but a derivation
# cannot be indexed, cannot be NOT NULL, and changes meaning the moment someone
# edits ``meta``; retrieval orders by scope, so the column is the honest home. The
# backfill below reproduces that derivation statement for statement - declared
# scope (after lower/strip) wins, then conversation, then world, then the
# character - and ``test_the_backfill_agrees_with_memory_scope`` holds the two
# together over a corpus of ``meta`` shapes.
#
# ``scope_id`` carries ``''`` for a row that predates any owning id. That is a
# sentinel, not a licence: a relic written from now on names its owner, so only
# migrated rows can be ownerless and they stay readable.
#
# ``memory_embeddings`` gains the identity of the vector it stores: a stored
# vector is comparable only to a query vector from the same model at the same
# dimension, and ``index_version`` says which read path wrote it.
_V19_MEMORY_TRUST_STATEMENTS = (
    "ALTER TABLE memories ADD COLUMN scope TEXT NOT NULL DEFAULT 'character'",
    "ALTER TABLE memories ADD COLUMN scope_id TEXT NOT NULL DEFAULT ''",
    "ALTER TABLE memories ADD COLUMN source_trust TEXT NOT NULL "
    "DEFAULT 'extracted'",
    "ALTER TABLE memories ADD COLUMN provenance_ref TEXT",
    # The data backfill is not SQL: it runs in Python (``_backfill_v19``) so it
    # calls the same ``memory_scope`` / ``memory_scope_id`` /
    # ``memory_trust_tier`` helpers the readers derive with. A hand-written SQL
    # copy of that derivation drifted on the shapes imported data actually has -
    # a declared scope with a trailing newline, ``world_id: ""``, ``0``/``false``
    # as a provenance id, a non-array vector - and a backfill runs once, so every
    # drift is frozen forever. The SQL below is only what SQL is needed for:
    # columns and indexes.
    "CREATE INDEX IF NOT EXISTS idx_memories_scope "
    "ON memories(scope, scope_id)",
    "CREATE INDEX IF NOT EXISTS idx_memories_trust ON memories(source_trust)",
    "ALTER TABLE memory_embeddings ADD COLUMN embedding_dim INTEGER",
    "ALTER TABLE memory_embeddings ADD COLUMN index_version TEXT",
)
# One script, not a tuple of statements: ``Migration.up`` hands
# ``statements[0]`` to ``executescript``, so a multi-element tuple would run only
# its first statement on SQLite and then record the step as applied.
MIGRATION_V19_MEMORY_TRUST = ";\n".join(_V19_MEMORY_TRUST_STATEMENTS) + ";"

# v20 (#462): a share is a grant, not a copy. The relic keeps its own scope and
# owner; the row here only says who else may read it. ``revoked_at`` is a
# timestamp rather than a delete so a citation can still say what was readable
# when it was recorded, and so an erase of the grantee cannot silently change
# the past. ``UNIQUE`` covers a revoked row too: re-granting revives it (the
# ``revoked_at`` clears) instead of accumulating one row per grant cycle.
_V20_MEMORY_SHARES_STATEMENTS = (
    "CREATE TABLE IF NOT EXISTS memory_shares ("
    "id TEXT PRIMARY KEY, "
    "tenant_id TEXT NOT NULL, "
    "memory_id TEXT NOT NULL, "
    "grantee_kind TEXT NOT NULL, "
    "grantee_id TEXT NOT NULL, "
    "granted_by TEXT NOT NULL, "
    "granted_at REAL NOT NULL, "
    "revoked_at REAL, "
    "UNIQUE (memory_id, grantee_kind, grantee_id))",
    "CREATE INDEX IF NOT EXISTS idx_memory_shares_memory "
    "ON memory_shares(tenant_id, memory_id)",
    "CREATE INDEX IF NOT EXISTS idx_memory_shares_grantee "
    "ON memory_shares(tenant_id, grantee_kind, grantee_id)",
)
MIGRATION_V20_MEMORY_SHARES = ";\n".join(_V20_MEMORY_SHARES_STATEMENTS) + ";"

POSTGRES_V20_MEMORY_SHARES = (
    "CREATE TABLE IF NOT EXISTS memory_shares ("
    "id TEXT PRIMARY KEY, "
    "tenant_id TEXT NOT NULL, "
    "memory_id TEXT NOT NULL, "
    "grantee_kind TEXT NOT NULL, "
    "grantee_id TEXT NOT NULL, "
    "granted_by TEXT NOT NULL, "
    "granted_at DOUBLE PRECISION NOT NULL, "
    "revoked_at DOUBLE PRECISION, "
    "UNIQUE (memory_id, grantee_kind, grantee_id))",
    "CREATE INDEX IF NOT EXISTS idx_memory_shares_memory "
    "ON memory_shares(tenant_id, memory_id)",
    "CREATE INDEX IF NOT EXISTS idx_memory_shares_grantee "
    "ON memory_shares(tenant_id, grantee_kind, grantee_id)",
)

# v21 (#3): the outbox relay now claims and reads by ``tenant_id`` first, then
# ``type`` / ``occurred_at``, and the queue scan orders a tenant's ready rows by
# ``available_at``. The v8 table predates those predicates, so its only index
# (``published_at, available_at``) cannot serve a tenant-scoped claim without
# touching every other tenant's rows. v8 is frozen because #224 hashes its text;
# adding the indexes here keeps every existing database forward-only.
OUTBOX_TENANT_INDEXES = (
    "CREATE INDEX IF NOT EXISTS idx_outbox_tenant_type "
    "ON outbox(tenant_id, type, occurred_at)",
    "CREATE INDEX IF NOT EXISTS idx_outbox_tenant_available "
    "ON outbox(tenant_id, available_at)",
)
MIGRATION_V21_OUTBOX_INDEXES = ";\n".join(OUTBOX_TENANT_INDEXES) + ";"
# #7 (P05a-4): the expiry ``apikeys.mint_key`` has produced since #280. v13 is
# frozen, so this is an additive column rather than an edit to its DDL. NULL is
# "never expires", which is what every row written before this step means.
MIGRATION_V22_API_KEY_EXPIRY = (
    "ALTER TABLE api_keys ADD COLUMN expires_at REAL",
)
POSTGRES_V22_API_KEY_EXPIRY = (
    "ALTER TABLE api_keys ADD COLUMN IF NOT EXISTS expires_at DOUBLE PRECISION",
)
# #508 (P76a): one named single-writer lease. v9's ``concurrency_leases`` is a
# ``(tenant, slot)`` semaphore nothing reads; a long-lived loop needs a name it
# can claim so two processes never tick the same schedule. ``expires_at`` is
# epoch seconds, so a crashed holder frees the name by passing its deadline:
# no reaper and no clock of its own. A renewal overwrites the row.
MIGRATION_V23_LEASES = (
    "CREATE TABLE IF NOT EXISTS leases ("
    "name TEXT PRIMARY KEY, owner TEXT NOT NULL, expires_at REAL NOT NULL)",
)
POSTGRES_V23_LEASES = (
    "CREATE TABLE IF NOT EXISTS leases ("
    " name TEXT PRIMARY KEY, owner TEXT NOT NULL,"
    " expires_at DOUBLE PRECISION NOT NULL)",
)
# #67: an operator changes behaviour without a deploy. The registry of known
# flags lives in code (``lares/flags.py``), so a typo cannot become a flag; this
# table only holds the overrides. ``enabled`` is INTEGER on both engines rather
# than BOOLEAN so one row shape reads back the same on SQLite and Postgres.
MIGRATION_V24_FEATURE_FLAGS = (
    "CREATE TABLE IF NOT EXISTS feature_flags ("
    "name TEXT PRIMARY KEY, "
    "enabled INTEGER NOT NULL, "
    "updated_at DOUBLE PRECISION NOT NULL, "
    "updated_by TEXT NOT NULL)",
)
POSTGRES_V24_FEATURE_FLAGS = MIGRATION_V24_FEATURE_FLAGS
# P14b-1 (#623): the vector store is keyed by the tenant and model that
# produced the vector, so a relic holds one vector per model and the tenant is
# a column the scan filters in SQL. SQLite cannot alter a primary key, so the
# step rebuilds the table (replay-safe); an orphan keeps the ``''`` sentinel.
# The tenant is derived from ``memories.character_id`` here while the runtime
# path derives it from ``memories.meta.character_id``; ``save_memory`` writes
# both from the same memory, so they agree for every row this app wrote. A row
# that hand-sets them differently freezes the column value into the vector's
# tenant, which is the value the migration can see.
MIGRATION_V25_EMBEDDING_KEYS = """
DROP TABLE IF EXISTS memory_embeddings_v25;
CREATE TABLE memory_embeddings_v25 (
    tenant_id TEXT NOT NULL DEFAULT '',
    memory_id TEXT NOT NULL,
    model TEXT NOT NULL,
    vector TEXT NOT NULL,
    updated_at REAL NOT NULL,
    embedding_dim INTEGER,
    index_version TEXT,
    PRIMARY KEY (tenant_id, memory_id, model)
);
INSERT OR REPLACE INTO memory_embeddings_v25
    (tenant_id, memory_id, model, vector, updated_at,
     embedding_dim, index_version)
SELECT CASE WHEN m.id IS NULL THEN ''
            ELSE COALESCE(c.tenant_id, 'default') END,
       e.memory_id, e.model, e.vector, e.updated_at,
       e.embedding_dim, e.index_version
FROM memory_embeddings e
LEFT JOIN memories m ON m.id = e.memory_id
LEFT JOIN characters c ON c.id = m.character_id;
DROP TABLE memory_embeddings;
ALTER TABLE memory_embeddings_v25 RENAME TO memory_embeddings;
CREATE INDEX IF NOT EXISTS idx_memory_embeddings_tenant
    ON memory_embeddings(tenant_id, model);
"""
# P27a (#30): a shared world, the facts it holds, and who may know each fact.
# Visibility is checked in SQL, not by a Python-side filter that a second
# caller can forget: only ``public`` is free; every other level is absent
# unless an explicit ``knows = 1`` edge names the reading character.
# ``valid_from`` and ``valid_to`` are nullable epoch seconds; a fact with no
# end is still true.
MIGRATION_V32_WORLD = """
CREATE TABLE IF NOT EXISTS worlds (
    id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    name TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS world_facts (
    id TEXT PRIMARY KEY,
    world_id TEXT NOT NULL,
    fact TEXT NOT NULL,
    visibility TEXT NOT NULL
        CHECK (visibility IN ('public', 'faction', 'private', 'secret')),
    valid_from REAL,
    valid_to REAL
);
CREATE INDEX IF NOT EXISTS idx_world_facts_world ON world_facts(world_id);
CREATE TABLE IF NOT EXISTS character_knowledge (
    character_id TEXT NOT NULL,
    fact_id TEXT NOT NULL,
    knows INTEGER NOT NULL,
    source TEXT NOT NULL,
    PRIMARY KEY (character_id, fact_id)
);
"""
# Postgres keeps the same shape with a double-precision timeline so a future
# ``valid_from`` cannot round down into the present on a float4 column. One
# statement per element: ``Migration.up`` executes each on its own, and a
# multi-command string only survives today because psycopg3 falls back to the
# simple protocol when nothing is bound - the first parameterised change to
# this step would fail with "cannot insert multiple commands into a prepared
# statement".
_V32_WORLD_STATEMENTS = (
    "CREATE TABLE IF NOT EXISTS worlds ("
    "id TEXT PRIMARY KEY, tenant_id TEXT NOT NULL, name TEXT NOT NULL)",
    "CREATE TABLE IF NOT EXISTS world_facts ("
    "id TEXT PRIMARY KEY, world_id TEXT NOT NULL, fact TEXT NOT NULL, "
    "visibility TEXT NOT NULL "
    "CHECK (visibility IN ('public', 'faction', 'private', 'secret')), "
    "valid_from DOUBLE PRECISION, valid_to DOUBLE PRECISION)",
    "CREATE INDEX IF NOT EXISTS idx_world_facts_world ON world_facts(world_id)",
    "CREATE TABLE IF NOT EXISTS character_knowledge ("
    "character_id TEXT NOT NULL, fact_id TEXT NOT NULL, knows INTEGER NOT NULL, "
    "source TEXT NOT NULL, PRIMARY KEY (character_id, fact_id))",
)
POSTGRES_V32_WORLD = _V32_WORLD_STATEMENTS
# Postgres can move a primary key in place, so it keeps one table: add the
# column, derive the tenant with the same join the SQLite script uses, then
# swap the constraint. Every statement is replay-safe.
POSTGRES_V25_EMBEDDING_KEYS = (
    "ALTER TABLE memory_embeddings "
    "ADD COLUMN IF NOT EXISTS tenant_id TEXT NOT NULL DEFAULT ''",
    "UPDATE memory_embeddings e SET tenant_id = "
    "CASE WHEN m.id IS NULL THEN '' "
    "ELSE COALESCE(c.tenant_id, 'default') END "
    "FROM memories m LEFT JOIN characters c ON c.id = m.character_id "
    "WHERE m.id = e.memory_id",
    "ALTER TABLE memory_embeddings "
    "DROP CONSTRAINT IF EXISTS memory_embeddings_pkey",
    "ALTER TABLE memory_embeddings "
    "ADD PRIMARY KEY (tenant_id, memory_id, model)",
    "CREATE INDEX IF NOT EXISTS idx_memory_embeddings_tenant "
    "ON memory_embeddings(tenant_id, model)",
)
_V26_DELIVERY_STATEMENTS = (
    "CREATE TABLE IF NOT EXISTS proactive_deliveries ("
    "id TEXT PRIMARY KEY, decision_id TEXT NOT NULL, "
    "tenant_id TEXT NOT NULL, user_id TEXT NOT NULL, "
    "character_id TEXT NOT NULL, channel TEXT NOT NULL, "
    "dedupe_key TEXT NOT NULL UNIQUE, state TEXT NOT NULL, "
    "attempts INTEGER NOT NULL, last_error TEXT, created_at DOUBLE PRECISION NOT NULL, "
    "delivered_at DOUBLE PRECISION)",
    "CREATE INDEX IF NOT EXISTS idx_proactive_deliveries_tenant "
    "ON proactive_deliveries(tenant_id, created_at)",
)
MIGRATION_V26_DELIVERIES = ";\n".join(_V26_DELIVERY_STATEMENTS) + ";"
POSTGRES_V26_DELIVERIES = _V26_DELIVERY_STATEMENTS

# P30a (#33): a scene is a shared transcript; tenant ownership is the
# conversation's, so the scene row carries no duplicate tenant column.
# v26 went to proactive_deliveries (#712), so scenes take v27.
_V27_SCENE_STATEMENTS = (
    "CREATE TABLE IF NOT EXISTS scenes ("
    "id TEXT PRIMARY KEY, conversation_id TEXT NOT NULL, world_id TEXT, "
    "turn_policy TEXT NOT NULL, created_at DOUBLE PRECISION NOT NULL)",
    "CREATE INDEX IF NOT EXISTS idx_scenes_conversation "
    "ON scenes(conversation_id)",
)
MIGRATION_V27_SCENES = ";\n".join(_V27_SCENE_STATEMENTS) + ";"
POSTGRES_V27_SCENES = _V27_SCENE_STATEMENTS

# v28 (#40): the proactive inbox. One row per delivered decision; ``state`` is
# the lifecycle ("unread", "read", "dismissed", "snoozed", "started") and the
# timestamps record the first transition, never a delete. The unique key is
# (tenant, user, decision) so a redelivery updates the existing item instead of
# stacking a second one. No message text: title/body arrive with the API slice.
_V28_INBOX_STATEMENTS = (
    "CREATE TABLE IF NOT EXISTS inbox_items ("
    "id TEXT PRIMARY KEY, "
    "decision_id TEXT NOT NULL, "
    "tenant_id TEXT NOT NULL, "
    "user_id TEXT NOT NULL, "
    "character_id TEXT NOT NULL, "
    "created_at DOUBLE PRECISION NOT NULL, "
    "read_at DOUBLE PRECISION, "
    "dismissed_at DOUBLE PRECISION, "
    "snoozed_until DOUBLE PRECISION, "
    "state TEXT NOT NULL, "
    "UNIQUE (tenant_id, user_id, decision_id))",
    "CREATE INDEX IF NOT EXISTS idx_inbox_items_user "
    "ON inbox_items(tenant_id, user_id, created_at)",
)
MIGRATION_V28_INBOX = ";\n".join(_V28_INBOX_STATEMENTS) + ";"
POSTGRES_V28_INBOX = _V28_INBOX_STATEMENTS

# P52 (#55): a tool decision is stored before anybody is asked, so a crash
# cannot turn "pending" into a silent write.
MIGRATION_V29_APPROVALS = """
CREATE TABLE IF NOT EXISTS memory_approvals (
    id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL DEFAULT 'default',
    user_id TEXT,
    character_id TEXT NOT NULL DEFAULT '',
    tool TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',
    created_at REAL NOT NULL,
    expires_at REAL NOT NULL,
    resolved_at REAL
);
CREATE INDEX IF NOT EXISTS idx_memory_approvals_pending
    ON memory_approvals(tenant_id, status, expires_at);
CREATE INDEX IF NOT EXISTS idx_memory_approvals_user
    ON memory_approvals(user_id, created_at);
CREATE INDEX IF NOT EXISTS idx_memory_approvals_character
    ON memory_approvals(tenant_id, character_id, created_at);
"""
POSTGRES_V29_APPROVALS = (
    "CREATE TABLE IF NOT EXISTS memory_approvals ("
    " id TEXT PRIMARY KEY, tenant_id TEXT NOT NULL DEFAULT 'default',"
    " user_id TEXT, character_id TEXT NOT NULL DEFAULT '',"
    " tool TEXT NOT NULL, payload_json TEXT NOT NULL,"
    " status TEXT NOT NULL DEFAULT 'pending',"
    " created_at DOUBLE PRECISION NOT NULL,"
    " expires_at DOUBLE PRECISION NOT NULL, resolved_at DOUBLE PRECISION)",
    "CREATE INDEX IF NOT EXISTS idx_memory_approvals_pending "
    "ON memory_approvals(tenant_id, status, expires_at)",
    "CREATE INDEX IF NOT EXISTS idx_memory_approvals_user "
    "ON memory_approvals(user_id, created_at)",
    "CREATE INDEX IF NOT EXISTS idx_memory_approvals_character "
    "ON memory_approvals(tenant_id, character_id, created_at)",
)

# #34 / P31a: the proactive decision/outcome ledger; outcomes are one row per
# decision and propensity is logged so off-policy scoring works from row one.
MIGRATION_V30_PROACTIVE_LEDGER = """
CREATE TABLE IF NOT EXISTS proactive_decisions (
    id TEXT PRIMARY KEY, tenant_id TEXT NOT NULL, user_id TEXT NOT NULL,
    character_id TEXT NOT NULL, context_json TEXT NOT NULL, utility REAL NOT NULL,
    action TEXT NOT NULL, propensity REAL NOT NULL, model_version TEXT NOT NULL,
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_proactive_decisions_created ON proactive_decisions(created_at);
CREATE INDEX IF NOT EXISTS idx_proactive_decisions_tenant ON proactive_decisions(tenant_id, created_at);
CREATE TABLE IF NOT EXISTS proactive_outcomes (
    decision_id TEXT PRIMARY KEY, outcome TEXT NOT NULL, latency REAL, created_at REAL NOT NULL
);
"""
POSTGRES_V30_PROACTIVE_LEDGER = (
    "CREATE TABLE IF NOT EXISTS proactive_decisions (id TEXT PRIMARY KEY, "
    "tenant_id TEXT NOT NULL, user_id TEXT NOT NULL, character_id TEXT NOT NULL, "
    "context_json TEXT NOT NULL, utility DOUBLE PRECISION NOT NULL, action TEXT NOT NULL, "
    "propensity DOUBLE PRECISION NOT NULL, model_version TEXT NOT NULL, "
    "created_at DOUBLE PRECISION NOT NULL)",
    "CREATE INDEX IF NOT EXISTS idx_proactive_decisions_created ON proactive_decisions(created_at)",
    "CREATE INDEX IF NOT EXISTS idx_proactive_decisions_tenant ON proactive_decisions(tenant_id, created_at)",
    "CREATE TABLE IF NOT EXISTS proactive_outcomes (decision_id TEXT PRIMARY KEY, "
    "outcome TEXT NOT NULL, latency DOUBLE PRECISION, created_at DOUBLE PRECISION NOT NULL)",
)

MIGRATION_V31_PERSONA = """
CREATE TABLE IF NOT EXISTS persona_versions (
    id TEXT PRIMARY KEY,
    character_id TEXT NOT NULL,
    semver TEXT NOT NULL,
    spec_hash TEXT NOT NULL,
    spec_json TEXT NOT NULL,
    rules_hash TEXT NOT NULL,
    created_at REAL NOT NULL,
    created_by TEXT NOT NULL,
    notes TEXT NOT NULL
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_persona_versions_spec
    ON persona_versions(character_id, spec_hash)
    WHERE notes NOT LIKE 'rollback:%';
"""
MIGRATION_V31_CONVERSATION = (
    "ALTER TABLE conversations ADD COLUMN persona_version_id TEXT",
)
POSTGRES_V31_PERSONA = (
    "CREATE TABLE IF NOT EXISTS persona_versions ("
    "id TEXT PRIMARY KEY, character_id TEXT NOT NULL, semver TEXT NOT NULL, "
    "spec_hash TEXT NOT NULL, spec_json TEXT NOT NULL, rules_hash TEXT NOT NULL, "
    "created_at DOUBLE PRECISION NOT NULL, created_by TEXT NOT NULL, "
    "notes TEXT NOT NULL)",
    "CREATE UNIQUE INDEX IF NOT EXISTS idx_persona_versions_spec "
    "ON persona_versions(character_id, spec_hash) "
    "WHERE notes NOT LIKE 'rollback:%'",
    "ALTER TABLE conversations ADD COLUMN IF NOT EXISTS persona_version_id TEXT",
)

# P26a (#29): the three relationship dimensions are bounded floats with a
# neutral value at 0.0. The event log is append-only and unique per
# (character, user, source turn), so a replayed turn cannot double-apply.
MIGRATION_V33_RELATIONSHIP = """
CREATE TABLE IF NOT EXISTS relationship_events (
    id TEXT PRIMARY KEY,
    character_id TEXT NOT NULL,
    user_id TEXT NOT NULL,
    type TEXT NOT NULL,
    delta_json TEXT NOT NULL,
    source_turn INTEGER NOT NULL,
    conversation_id TEXT,
    created_at REAL NOT NULL
);
DROP INDEX IF EXISTS idx_relationship_events_turn;
CREATE UNIQUE INDEX IF NOT EXISTS idx_relationship_events_turn
    ON relationship_events(character_id, user_id, conversation_id, source_turn);
"""
POSTGRES_V33_RELATIONSHIP = (
    "ALTER TABLE relationships ADD COLUMN IF NOT EXISTS trust "
    "DOUBLE PRECISION NOT NULL DEFAULT 0.0",
    "ALTER TABLE relationships ADD COLUMN IF NOT EXISTS intimacy "
    "DOUBLE PRECISION NOT NULL DEFAULT 0.0",
    "ALTER TABLE relationships ADD COLUMN IF NOT EXISTS tension "
    "DOUBLE PRECISION NOT NULL DEFAULT 0.0",
    "ALTER TABLE relationships ADD COLUMN IF NOT EXISTS updated_at "
    "DOUBLE PRECISION NOT NULL DEFAULT 0.0",
    "UPDATE relationships SET updated_at = COALESCE(last_interaction_at, 0.0) "
    "WHERE updated_at = 0.0",
    "ALTER TABLE relationship_events ADD COLUMN IF NOT EXISTS conversation_id TEXT",
    "CREATE TABLE IF NOT EXISTS relationship_events ("
    "id TEXT PRIMARY KEY, character_id TEXT NOT NULL, user_id TEXT NOT NULL, "
    "type TEXT NOT NULL, delta_json TEXT NOT NULL, "
    "source_turn INTEGER NOT NULL, conversation_id TEXT, "
    "created_at DOUBLE PRECISION NOT NULL)",
    "DROP INDEX IF EXISTS idx_relationship_events_turn",
    "CREATE UNIQUE INDEX IF NOT EXISTS idx_relationship_events_turn "
    "ON relationship_events(character_id, user_id, conversation_id, source_turn)",
)


def _sqlite_up_v33(conn: SqliteMigrationConnection) -> None:
    columns = _sqlite_columns(conn, "relationships")
    for column in ("trust", "intimacy", "tension", "updated_at"):
        if column not in columns:
            conn.execute(
                f"ALTER TABLE relationships ADD COLUMN {column} "
                "REAL NOT NULL DEFAULT 0.0"
            )
    # The backfill only touches rows the upgrade has not stamped: a row whose
    # last_interaction_at is NULL keeps 0.0, and an already-written updated_at
    # is left alone (#29 review).
    conn.execute(
        "UPDATE relationships SET updated_at = COALESCE(last_interaction_at, 0.0) "
        "WHERE updated_at = 0.0"
    )
    # A database created from a baseline that predates #29 already has
    # ``relationship_events`` without ``conversation_id``; SQLite has no
    # ``ADD COLUMN IF NOT EXISTS``, so the column is added only when it is
    # missing. The step then drops the old three-column index and rebuilds the
    # four-column one, which would otherwise fail on the missing column.
    events = _sqlite_columns(conn, "relationship_events")
    if events and "conversation_id" not in events:
        conn.execute("ALTER TABLE relationship_events ADD COLUMN conversation_id TEXT")
    conn.executescript(MIGRATION_V33_RELATIONSHIP)


def _sqlite_has_turn_trace_cascade(conn: SqliteMigrationConnection) -> bool:
    """Whether ``turn_traces`` already cascades to its conversation parent."""

    rows = conn.execute("PRAGMA foreign_key_list(turn_traces)").fetchall()
    for row in rows:
        if (
            row[2] == "conversations"
            and row[3] == "conversation_id"
            and str(row[6]).upper() == "CASCADE"
        ):
            return True
    return False


def _sqlite_up_v41(conn: SqliteMigrationConnection) -> None:
    """Rebuild ``turn_traces`` with a cascading conversation foreign key.

    The migration runs before the additive ``TRACE_SCHEMA`` bootstrap on a
    fresh database, so the table can be absent; in that case create it with the
    constraint and indexes. On an existing table SQLite cannot add the
    constraint in place: rename the old table, create the new shape, copy only
    rows that have no conversation or whose parent still exists (the earlier
    erase residue), drop the old table and recreate the indexes. A replay over
    a table that already carries the cascade is a no-op apart from reasserting
    the indexes.
    """

    if not _table_exists(conn, "turn_traces"):
        conn.executescript(MIGRATION_V41_TURN_TRACES)
        return
    if _sqlite_has_turn_trace_cascade(conn):
        for statement in TURN_TRACES_INDEX_SQL:
            conn.execute(statement)
        return
    conn.execute("DROP TABLE IF EXISTS turn_traces_legacy")
    conn.execute("ALTER TABLE turn_traces RENAME TO turn_traces_legacy")
    conn.execute(TURN_TRACES_TABLE_SQL)
    conn.execute(
        f"INSERT INTO turn_traces ({_TURN_TRACE_COLUMNS}) "
        f"SELECT {_TURN_TRACE_COLUMNS} FROM turn_traces_legacy "
        "WHERE conversation_id IS NULL OR EXISTS ("
        "SELECT 1 FROM conversations WHERE conversations.id = "
        "turn_traces_legacy.conversation_id)"
    )
    conn.execute("DROP TABLE turn_traces_legacy")
    for statement in TURN_TRACES_INDEX_SQL:
        conn.execute(statement)


def _sqlite_up_v42(conn: SqliteMigrationConnection) -> None:
    """Build the FTS5 lexical index and backfill every active relic (#882).

    Each statement is executed on its own: the triggers contain internal
    semicolons, so the generic ``executescript`` splitter would cut them in
    half. Replaying the step is harmless (``IF NOT EXISTS`` plus a full
    rebuild of the index from ``memories``).
    """

    for statement in MIGRATION_V42_MEMORY_FTS:
        conn.execute(statement)


# P53a (#56): one replayable record per settled turn. The hashes cover the
# stored (redacted) text, and the unique key is the turn identity, so a retried
# finalisation updates the record instead of leaving two answers. JSON payloads
# are text so a direct adapter read cannot depend on a driver's decoder. SQLite
# gives ``DOUBLE PRECISION`` REAL affinity, so one statement list serves both
# dialects; the SQLite script is its joined form.
_TURN_RECORD_STATEMENTS = (
    "CREATE TABLE IF NOT EXISTS turn_records ("
    " id TEXT PRIMARY KEY,"
    " tenant_id TEXT NOT NULL DEFAULT 'default',"
    " user_id TEXT,"
    " conversation_id TEXT NOT NULL,"
    " turn INTEGER NOT NULL,"
    " character_id TEXT NOT NULL,"
    " persona_version TEXT,"
    " prompt_text TEXT NOT NULL,"
    " prompt_hash TEXT NOT NULL,"
    " retrieval_json TEXT NOT NULL DEFAULT '[]',"
    " params_json TEXT NOT NULL DEFAULT '{}',"
    " tool_calls_json TEXT NOT NULL DEFAULT '[]',"
    " usage_json TEXT NOT NULL DEFAULT '{}',"
    " output_text TEXT NOT NULL,"
    " output_hash TEXT NOT NULL,"
    " redacted INTEGER NOT NULL DEFAULT 0,"
    " created_at DOUBLE PRECISION NOT NULL)",
    "CREATE UNIQUE INDEX IF NOT EXISTS idx_turn_records_turn"
    " ON turn_records(tenant_id, conversation_id, turn)",
    "CREATE INDEX IF NOT EXISTS idx_turn_records_tenant_created"
    " ON turn_records(tenant_id, created_at)",
    "CREATE INDEX IF NOT EXISTS idx_turn_records_user_created"
    " ON turn_records(user_id, created_at)",
    "CREATE INDEX IF NOT EXISTS idx_turn_records_conversation"
    " ON turn_records(conversation_id, turn)",
)
MIGRATION_V34_TURN_RECORDS = ";\n".join(_TURN_RECORD_STATEMENTS)
POSTGRES_V34_TURN_RECORDS = _TURN_RECORD_STATEMENTS

# #47 (P44): the tamper-evident audit chain. ``seq`` is the adapter's global
# identity and the hash binds it, so the store allocates it under the same
# serialised step that reads the tenant tail. The index serves the tail read
# (``tenant_id`` newest first) and a tenant-scoped range export.
MIGRATION_V35_AUDIT = ";".join(
    (
        "CREATE TABLE IF NOT EXISTS audit_ledger ("
        "seq INTEGER PRIMARY KEY AUTOINCREMENT,"
        " tenant_id TEXT NOT NULL,"
        " event_type TEXT NOT NULL,"
        " actor TEXT NOT NULL,"
        " payload_json TEXT NOT NULL,"
        " prev_hash TEXT NOT NULL,"
        " hash TEXT NOT NULL,"
        " created_at REAL NOT NULL)",
        "CREATE INDEX IF NOT EXISTS audit_ledger_tenant_seq "
        "ON audit_ledger (tenant_id, seq)",
    )
)
POSTGRES_V35_AUDIT = (
    "CREATE TABLE IF NOT EXISTS audit_ledger ("
    " seq BIGSERIAL PRIMARY KEY,"
    " tenant_id TEXT NOT NULL,"
    " event_type TEXT NOT NULL,"
    " actor TEXT NOT NULL,"
    " payload_json TEXT NOT NULL,"
    " prev_hash TEXT NOT NULL,"
    " hash TEXT NOT NULL,"
    " created_at DOUBLE PRECISION NOT NULL)",
    "CREATE INDEX IF NOT EXISTS audit_ledger_tenant_seq "
    "ON audit_ledger (tenant_id, seq)",
)

# v36 (#27): the voice exemplar bank. One row is a sanitised, consented text
# sample tagged with the scenes it fits; ``style_json`` stores
# ``compute_style_vector`` as a sorted-key JSON object so selection compares
# vectors without re-reading text. The row carries no user id (the character is
# the scope), and ``consent`` is INTEGER on both engines so one row shape reads
# back the same everywhere. Only ``consent = 1`` is selectable.
_V36_VOICE_EXEMPLAR_STATEMENTS = (
    "CREATE TABLE IF NOT EXISTS voice_exemplars ("
    "id TEXT PRIMARY KEY, "
    "character_id TEXT NOT NULL, "
    "scene_tags TEXT NOT NULL, "
    "text TEXT NOT NULL, "
    "source TEXT NOT NULL, "
    "consent INTEGER NOT NULL, "
    "style_json TEXT NOT NULL, "
    "created_at DOUBLE PRECISION NOT NULL)",
    "CREATE INDEX IF NOT EXISTS idx_voice_exemplars_character "
    "ON voice_exemplars(character_id, scene_tags)",
)
MIGRATION_V36_VOICE_EXEMPLARS = (
    ";\n".join(_V36_VOICE_EXEMPLAR_STATEMENTS) + ";"
)
POSTGRES_V36_VOICE_EXEMPLARS = _V36_VOICE_EXEMPLAR_STATEMENTS
# #46 (P43): media is unsafe until a scan approves it. The asset row keeps the
# bytes and the scan evidence in one place so a review, an erase or a retention
# sweep is one statement. ``sha256`` is unique per tenant, not globally: a
# dedupe hit must never hand tenant B the id of tenant A's upload. ``user_id``
# is the DSAR key; ``tenant_id`` is the access-control key, so neither can be
# derived from the other. ``content`` is BLOB (SQLite) / BYTEA (Postgres).
# Main took v26..v36 while this branch waited, so the store lands as v37.
MIGRATION_V37_MEDIA = """
CREATE TABLE IF NOT EXISTS media_assets (
    id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    user_id TEXT NOT NULL DEFAULT '',
    sha256 TEXT NOT NULL,
    mime TEXT NOT NULL,
    size INTEGER NOT NULL,
    state TEXT NOT NULL,
    scan_labels TEXT NOT NULL DEFAULT '[]',
    decision TEXT NOT NULL DEFAULT '',
    decision_reason TEXT NOT NULL DEFAULT '',
    content BLOB NOT NULL,
    created_at REAL NOT NULL,
    decided_at REAL,
    retention_until REAL NOT NULL,
    UNIQUE (tenant_id, sha256)
);
CREATE INDEX IF NOT EXISTS idx_media_assets_tenant_state
    ON media_assets(tenant_id, state);
CREATE INDEX IF NOT EXISTS idx_media_assets_retention
    ON media_assets(tenant_id, retention_until);
"""
POSTGRES_V37_MEDIA = (
    "CREATE TABLE IF NOT EXISTS media_assets ("
    "id TEXT PRIMARY KEY, tenant_id TEXT NOT NULL, "
    "user_id TEXT NOT NULL DEFAULT '', sha256 TEXT NOT NULL, mime TEXT NOT NULL, "
    "size BIGINT NOT NULL, state TEXT NOT NULL, "
    "scan_labels TEXT NOT NULL DEFAULT '[]', decision TEXT NOT NULL DEFAULT '', "
    "decision_reason TEXT NOT NULL DEFAULT '', content BYTEA NOT NULL, "
    "created_at DOUBLE PRECISION NOT NULL, decided_at DOUBLE PRECISION, "
    "retention_until DOUBLE PRECISION NOT NULL, UNIQUE (tenant_id, sha256))",
    "CREATE INDEX IF NOT EXISTS idx_media_assets_tenant_state "
    "ON media_assets(tenant_id, state)",
    "CREATE INDEX IF NOT EXISTS idx_media_assets_retention "
    "ON media_assets(tenant_id, retention_until)",
)
# #46 (P43): the review chain. The evidence is append-only: a row is written
# once with who decided what, on which asset, and when it was opened, and a
# later save resolves the same row in place (state, decision, note, decided_at)
# on one column whitelist shared by every adapter. The asset row keeps the
# current state, and this table keeps the path, so ``lares audit media --asset``
# can reconstruct it without rewriting who reviewed what. ``decision_id`` is the audit handle; ``tenant_id`` keeps a queue
# query inside one tenant even when two tenants store the same digest.
MIGRATION_V38_MEDIA_REVIEWS = """
CREATE TABLE IF NOT EXISTS media_reviews (
    id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    asset_id TEXT NOT NULL,
    queue TEXT NOT NULL,
    state TEXT NOT NULL,
    reviewer TEXT NOT NULL,
    decision TEXT NOT NULL,
    note TEXT NOT NULL DEFAULT '',
    decision_id TEXT NOT NULL,
    created_at REAL NOT NULL,
    decided_at REAL
);
CREATE INDEX IF NOT EXISTS idx_media_reviews_queue
    ON media_reviews(tenant_id, queue, state, created_at);
CREATE INDEX IF NOT EXISTS idx_media_reviews_asset
    ON media_reviews(tenant_id, asset_id, created_at);
"""
POSTGRES_V38_MEDIA_REVIEWS = (
    "CREATE TABLE IF NOT EXISTS media_reviews ("
    "id TEXT PRIMARY KEY, tenant_id TEXT NOT NULL, asset_id TEXT NOT NULL, "
    "queue TEXT NOT NULL, state TEXT NOT NULL, reviewer TEXT NOT NULL, "
    "decision TEXT NOT NULL, note TEXT NOT NULL DEFAULT '', "
    "decision_id TEXT NOT NULL, created_at DOUBLE PRECISION NOT NULL, "
    "decided_at DOUBLE PRECISION)",
    "CREATE INDEX IF NOT EXISTS idx_media_reviews_queue "
    "ON media_reviews(tenant_id, queue, state, created_at)",
    "CREATE INDEX IF NOT EXISTS idx_media_reviews_asset "
    "ON media_reviews(tenant_id, asset_id, created_at)",
)

# P25g (#28): immutable experiment definitions (unique by character and name)
# plus one exposure per (experiment, conversation), so replay is idempotent.
MIGRATION_V39_PERSONA_EXPERIMENTS = """
CREATE TABLE IF NOT EXISTS persona_experiments (
    id TEXT PRIMARY KEY,
    character_id TEXT NOT NULL,
    name TEXT NOT NULL,
    definition_hash TEXT NOT NULL,
    definition_json TEXT NOT NULL,
    created_at REAL NOT NULL,
    created_by TEXT NOT NULL,
    UNIQUE(character_id, name)
);
CREATE INDEX IF NOT EXISTS idx_persona_experiments_character
    ON persona_experiments(character_id, created_at);
CREATE TABLE IF NOT EXISTS persona_exposures (
    id TEXT PRIMARY KEY,
    experiment_id TEXT NOT NULL,
    conversation_id TEXT NOT NULL,
    arm TEXT NOT NULL,
    persona_version_id TEXT NOT NULL,
    algorithm TEXT NOT NULL,
    experiment_hash TEXT NOT NULL,
    created_at REAL NOT NULL,
    UNIQUE(experiment_id, conversation_id)
);
CREATE INDEX IF NOT EXISTS idx_persona_exposures_conversation
    ON persona_exposures(conversation_id, created_at);
"""
_V39_PERSONA_EXPERIMENTS_STATEMENTS = (
    "CREATE TABLE IF NOT EXISTS persona_experiments ("
    "id TEXT PRIMARY KEY, character_id TEXT NOT NULL, name TEXT NOT NULL, "
    "definition_hash TEXT NOT NULL, definition_json TEXT NOT NULL, "
    "created_at DOUBLE PRECISION NOT NULL, created_by TEXT NOT NULL, "
    "UNIQUE(character_id, name))",
    "CREATE INDEX IF NOT EXISTS idx_persona_experiments_character "
    "ON persona_experiments(character_id, created_at)",
    "CREATE TABLE IF NOT EXISTS persona_exposures ("
    "id TEXT PRIMARY KEY, experiment_id TEXT NOT NULL, "
    "conversation_id TEXT NOT NULL, arm TEXT NOT NULL, "
    "persona_version_id TEXT NOT NULL, algorithm TEXT NOT NULL, "
    "experiment_hash TEXT NOT NULL, created_at DOUBLE PRECISION NOT NULL, "
    "UNIQUE(experiment_id, conversation_id))",
    "CREATE INDEX IF NOT EXISTS idx_persona_exposures_conversation "
    "ON persona_exposures(conversation_id, created_at)",
)
POSTGRES_V39_PERSONA_EXPERIMENTS = _V39_PERSONA_EXPERIMENTS_STATEMENTS

# P30a (#33): the cast is a join row; ``role`` is free text the turn picker
# reads, and the primary key makes re-joining a character idempotent.
_V40_SCENE_MEMBER_STATEMENTS = (
    "CREATE TABLE IF NOT EXISTS scene_members ("
    "scene_id TEXT NOT NULL, character_id TEXT NOT NULL, role TEXT NOT NULL, "
    "joined_at DOUBLE PRECISION NOT NULL, PRIMARY KEY (scene_id, character_id))",
    "CREATE INDEX IF NOT EXISTS idx_scene_members_character "
    "ON scene_members(character_id)",
)
MIGRATION_V40_SCENE_MEMBERS = ";\n".join(_V40_SCENE_MEMBER_STATEMENTS) + ";"
POSTGRES_V40_SCENE_MEMBERS = _V40_SCENE_MEMBER_STATEMENTS

# #603 / ADR 0017: ``turn_traces.conversation_id`` becomes a foreign key to
# ``conversations(id)`` with ``ON DELETE CASCADE``, so the erase's conversation
# delete is the single cascade point instead of relying on a separate sweep
# that a concurrent trace insert can race. SQLite cannot add a foreign key in
# place, so v41 rebuilds the table, copying only rows whose conversation still
# exists (or that carry no conversation at all), and recreates the indexes.
_TURN_TRACE_COLUMNS = (
    "turn_id, tenant_id, user_id, conversation_id, turn, trace_id, "
    "spans_json, prompt_hash, prompt_preview, status, created_at, updated_at"
)
TURN_TRACES_TABLE_SQL = (
    "CREATE TABLE IF NOT EXISTS turn_traces ("
    " turn_id TEXT PRIMARY KEY,"
    " tenant_id TEXT NOT NULL DEFAULT 'default',"
    " user_id TEXT,"
    " conversation_id TEXT,"
    " turn INTEGER NOT NULL DEFAULT 0,"
    " trace_id TEXT NOT NULL,"
    " spans_json TEXT NOT NULL,"
    " prompt_hash TEXT,"
    " prompt_preview TEXT,"
    " status TEXT NOT NULL DEFAULT 'ok',"
    " created_at REAL NOT NULL,"
    " updated_at REAL NOT NULL,"
    " FOREIGN KEY (conversation_id) REFERENCES conversations(id)"
    " ON DELETE CASCADE"
    ")"
)
TURN_TRACES_INDEX_SQL = (
    "CREATE INDEX IF NOT EXISTS idx_turn_traces_tenant_created "
    "ON turn_traces(tenant_id, created_at)",
    "CREATE INDEX IF NOT EXISTS idx_turn_traces_user_created "
    "ON turn_traces(user_id, created_at)",
    "CREATE INDEX IF NOT EXISTS idx_turn_traces_conversation "
    "ON turn_traces(conversation_id, turn)",
    "CREATE INDEX IF NOT EXISTS idx_turn_traces_trace "
    "ON turn_traces(trace_id)",
)
MIGRATION_V41_TURN_TRACES = (
    ";\n".join((TURN_TRACES_TABLE_SQL,) + TURN_TRACES_INDEX_SQL) + ";"
)
_POSTGRES_V41_ORPHAN_DELETE = """DO $$
DECLARE
    removed integer;
BEGIN
    DELETE FROM turn_traces AS t
    WHERE t.conversation_id IS NOT NULL
      AND NOT EXISTS (
          SELECT 1 FROM conversations AS c WHERE c.id = t.conversation_id
      );
    GET DIAGNOSTICS removed = ROW_COUNT;
    RAISE NOTICE 'v41 turn_traces removed % orphan row(s)', removed;
END
$$"""
_POSTGRES_V41_CASCADE_FK = """DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1
        FROM pg_constraint c
        JOIN pg_class t ON t.oid = c.conrelid
        JOIN pg_namespace n ON n.oid = t.relnamespace
        WHERE c.conname = 'turn_traces_conversation_fk'
          AND t.relname = 'turn_traces'
          AND n.nspname = current_schema()
          AND c.contype = 'f'
    ) THEN
        ALTER TABLE turn_traces
            ADD CONSTRAINT turn_traces_conversation_fk
            FOREIGN KEY (conversation_id) REFERENCES conversations(id)
            ON DELETE CASCADE;
    END IF;
END
$$"""
POSTGRES_V41_TURN_TRACES = (
    _POSTGRES_V41_ORPHAN_DELETE,
    _POSTGRES_V41_CASCADE_FK,
)

# #882 / P13d: the lexical leg can be served by the store's own index behind
# BM25. SQLite gets an FTS5 table kept in sync by triggers on the memory and
# character write paths, so create, text/status/tenant updates, tombstone,
# restore, delete and erase never leave a stale row behind. The default
# retrieval path stays on the Python tokenizer until an operator opts in.
MEMORY_FTS_TABLE_SQL = (
    "CREATE VIRTUAL TABLE IF NOT EXISTS memory_fts USING fts5("
    "memory_id UNINDEXED, tenant_id UNINDEXED, text, "
    "tokenize='porter unicode61')"
)


def _v42_tenant_expr(alias: str) -> str:
    """SQL for the tenant a memory path resolves to, matching memory_tenant."""

    return (
        "COALESCE(NULLIF((SELECT c.tenant_id FROM characters c "
        "WHERE c.id = CAST(json_extract("
        f"{alias}.meta, '$.character_id') AS TEXT)), ''), 'default')"
    )


_V42_MEMORY_FTS_TRIGGERS = (
    f"""CREATE TRIGGER IF NOT EXISTS memories_fts_ai AFTER INSERT ON memories
BEGIN
  DELETE FROM memory_fts WHERE memory_id = NEW.id;
  INSERT INTO memory_fts(memory_id, tenant_id, text)
  SELECT NEW.id, {_v42_tenant_expr('NEW')}, NEW.text
  WHERE NEW.status = 'active';
END""",
    f"""CREATE TRIGGER IF NOT EXISTS memories_fts_au
AFTER UPDATE OF text, meta, character_id, status ON memories
BEGIN
  DELETE FROM memory_fts WHERE memory_id = NEW.id;
  INSERT INTO memory_fts(memory_id, tenant_id, text)
  SELECT NEW.id, {_v42_tenant_expr('NEW')}, NEW.text
  WHERE NEW.status = 'active';
END""",
    """CREATE TRIGGER IF NOT EXISTS memories_fts_ad AFTER DELETE ON memories
BEGIN
  DELETE FROM memory_fts WHERE memory_id = OLD.id;
END""",
    """CREATE TRIGGER IF NOT EXISTS characters_fts_ai AFTER INSERT ON characters
BEGIN
  UPDATE memory_fts
     SET tenant_id = COALESCE(NULLIF(NEW.tenant_id, ''), 'default')
   WHERE memory_id IN (
       SELECT m.id FROM memories m
       WHERE m.status = 'active'
         AND CAST(json_extract(m.meta, '$.character_id') AS TEXT) = NEW.id
   );
END""",
    """CREATE TRIGGER IF NOT EXISTS characters_fts_au
AFTER UPDATE OF tenant_id ON characters
BEGIN
  UPDATE memory_fts
     SET tenant_id = COALESCE(NULLIF(NEW.tenant_id, ''), 'default')
   WHERE memory_id IN (
       SELECT m.id FROM memories m
       WHERE m.status = 'active'
         AND CAST(json_extract(m.meta, '$.character_id') AS TEXT) = NEW.id
   );
END""",
    """CREATE TRIGGER IF NOT EXISTS characters_fts_ad AFTER DELETE ON characters
BEGIN
  UPDATE memory_fts SET tenant_id = 'default'
   WHERE memory_id IN (
       SELECT m.id FROM memories m
       WHERE m.status = 'active'
         AND CAST(json_extract(m.meta, '$.character_id') AS TEXT) = OLD.id
   );
END""",
)
_V42_FTS_TRIGGER_NAMES = (
    "memories_fts_ai",
    "memories_fts_au",
    "memories_fts_ad",
    "characters_fts_ai",
    "characters_fts_au",
    "characters_fts_ad",
)
MIGRATION_V42_MEMORY_FTS = (
    MEMORY_FTS_TABLE_SQL,
) + _V42_MEMORY_FTS_TRIGGERS + (
    "DELETE FROM memory_fts",
    "INSERT INTO memory_fts(memory_id, tenant_id, text) "
    f"SELECT m.id, {_v42_tenant_expr('m')}, m.text "
    "FROM memories m WHERE m.status = 'active'",
)
POSTGRES_V42_LEXICAL = (
    "ALTER TABLE memories ADD COLUMN IF NOT EXISTS text_tsv tsvector "
    "GENERATED ALWAYS AS (to_tsvector('english', COALESCE(text, ''))) STORED",
    "CREATE INDEX IF NOT EXISTS idx_memories_text_tsv "
    "ON memories USING GIN (text_tsv)",
)

POSTGRES_V19_MEMORY_TRUST = (
    "ALTER TABLE memories ADD COLUMN IF NOT EXISTS scope TEXT NOT NULL "
    "DEFAULT 'character'",
    "ALTER TABLE memories ADD COLUMN IF NOT EXISTS scope_id TEXT NOT NULL "
    "DEFAULT ''",
    "ALTER TABLE memories ADD COLUMN IF NOT EXISTS source_trust TEXT NOT NULL "
    "DEFAULT 'extracted'",
    "ALTER TABLE memories ADD COLUMN IF NOT EXISTS provenance_ref TEXT",
    "CREATE INDEX IF NOT EXISTS idx_memories_scope "
    "ON memories(scope, scope_id)",
    "CREATE INDEX IF NOT EXISTS idx_memories_trust ON memories(source_trust)",
    "ALTER TABLE memory_embeddings "
    "ADD COLUMN IF NOT EXISTS embedding_dim INTEGER",
    "ALTER TABLE memory_embeddings "
    "ADD COLUMN IF NOT EXISTS index_version TEXT",
)

# #224: the SQL each recorded version introduced, in execution order. A fresh
# database records these digests; rows written before the column existed stay
# NULL and report ``unverified``.
POSTGRES_MIGRATION_STEPS: Dict[int, Tuple[str, ...]] = {
    2: (
        "ALTER TABLE idempotency_keys "
        "ADD COLUMN IF NOT EXISTS body_hash TEXT NOT NULL DEFAULT ''",
        "ALTER TABLE idempotency_keys "
        "ADD COLUMN IF NOT EXISTS expires_at DOUBLE PRECISION",
    ),
    3: (
        "ALTER TABLE characters "
        "ADD COLUMN IF NOT EXISTS tenant_id TEXT NOT NULL DEFAULT 'default'",
        "ALTER TABLE conversations "
        "ADD COLUMN IF NOT EXISTS tenant_id TEXT NOT NULL DEFAULT 'default'",
        "CREATE INDEX IF NOT EXISTS idx_characters_tenant "
        "ON characters(tenant_id, created_at)",
        "CREATE INDEX IF NOT EXISTS idx_conversations_tenant "
        "ON conversations(tenant_id, created_at)",
    ),
    4: (
        "ALTER TABLE subscriptions "
        "ADD COLUMN IF NOT EXISTS tenant_id TEXT NOT NULL DEFAULT 'default'",
        "ALTER TABLE transactions "
        "ADD COLUMN IF NOT EXISTS tenant_id TEXT NOT NULL DEFAULT 'default'",
        "ALTER TABLE moderation_logs "
        "ADD COLUMN IF NOT EXISTS tenant_id TEXT NOT NULL DEFAULT 'default'",
        "ALTER TABLE blocks "
        "ADD COLUMN IF NOT EXISTS tenant_id TEXT NOT NULL DEFAULT 'default'",
        "ALTER TABLE subscriptions "
        "DROP CONSTRAINT IF EXISTS subscriptions_pkey",
        "ALTER TABLE subscriptions "
        "ADD PRIMARY KEY (tenant_id, user_id)",
        "ALTER TABLE blocks DROP CONSTRAINT IF EXISTS blocks_pkey",
        "ALTER TABLE blocks "
        "ADD PRIMARY KEY (tenant_id, user_id, target_id)",
        "CREATE INDEX IF NOT EXISTS idx_transactions_tenant "
        "ON transactions(tenant_id, user_id, created_at)",
        "CREATE INDEX IF NOT EXISTS idx_moderation_tenant "
        "ON moderation_logs(tenant_id, created_at)",
    ),
    5: (
        POSTGRES_V5_TABLE,
        "CREATE INDEX IF NOT EXISTS idx_jobs_claim "
        "ON jobs(status, available_at)",
    ),
    6: (
        POSTGRES_V6_TABLE,
        "CREATE INDEX IF NOT EXISTS idx_webhook_tenant "
        "ON webhook_events(tenant_id, created_at)",
    ),
    7: (POSTGRES_V7_TABLE,),
    8: POSTGRES_V8_OUTBOX,
    9: POSTGRES_V9_RATE_LIMIT,
    # #235: the idempotency row gains its reservation lifecycle; the backfill
    # turns rows written by the old cache-only writer into completed replays.
    10: (
        "ALTER TABLE idempotency_keys "
        "ADD COLUMN IF NOT EXISTS state TEXT NOT NULL DEFAULT 'completed'",
        "ALTER TABLE idempotency_keys ADD COLUMN IF NOT EXISTS status_code INTEGER",
        "ALTER TABLE idempotency_keys ADD COLUMN IF NOT EXISTS response_headers TEXT",
        "ALTER TABLE idempotency_keys ADD COLUMN IF NOT EXISTS owner TEXT",
        "ALTER TABLE idempotency_keys "
        "ADD COLUMN IF NOT EXISTS lease_expires_at DOUBLE PRECISION",
        "ALTER TABLE idempotency_keys "
        "ADD COLUMN IF NOT EXISTS completed_at DOUBLE PRECISION",
        "UPDATE idempotency_keys SET status_code = status "
        "WHERE status_code IS NULL",
    ),
    11: POSTGRES_V11_PROACTIVE_PREFS,
    12: POSTGRES_V12_PATTERNS,
    13: POSTGRES_V13_API_KEYS,
    14: POSTGRES_V14_WEBHOOKS,
    15: POSTGRES_V15_MEMORIES,
    16: (
        "ALTER TABLE jobs ADD COLUMN IF NOT EXISTS "
        "priority INTEGER NOT NULL DEFAULT 0",
        "ALTER TABLE jobs ADD COLUMN IF NOT EXISTS dead_at DOUBLE PRECISION",
        "ALTER TABLE jobs ADD COLUMN IF NOT EXISTS last_error TEXT",
        "ALTER TABLE jobs ADD COLUMN IF NOT EXISTS attempt_errors TEXT",
        "CREATE INDEX IF NOT EXISTS idx_jobs_priority "
        "ON jobs(status, priority DESC, available_at)",
        "CREATE INDEX IF NOT EXISTS idx_jobs_tenant "
        "ON jobs(status, tenant_id, available_at)",
    ),
    17: (
        "CREATE TABLE IF NOT EXISTS queue_tenants ("
        "tenant_id TEXT PRIMARY KEY, "
        "deficit DOUBLE PRECISION NOT NULL DEFAULT 0, "
        "updated_at DOUBLE PRECISION NOT NULL DEFAULT 0)",
    ),
    18: POSTGRES_V18_LORE,
    19: POSTGRES_V19_MEMORY_TRUST,
    20: POSTGRES_V20_MEMORY_SHARES,
}

# #224: one tuple per forward-only step. The text that executes and the text
# that is hashed are the same constant, so the digest is reproducible on the
# next open. These constants are frozen: even whitespace edits change the
# hash of every step that used them.
MIGRATION_V2_SQL = (
    "ALTER TABLE idempotency_keys "
    "ADD COLUMN body_hash TEXT NOT NULL DEFAULT ''",
    "ALTER TABLE idempotency_keys ADD COLUMN expires_at REAL",
)
MIGRATION_V3_SQL = (
    "ALTER TABLE characters "
    "ADD COLUMN tenant_id TEXT NOT NULL DEFAULT 'default'",
    "ALTER TABLE conversations "
    "ADD COLUMN tenant_id TEXT NOT NULL DEFAULT 'default'",
    "CREATE INDEX IF NOT EXISTS idx_characters_tenant "
    "ON characters(tenant_id, created_at)",
    "CREATE INDEX IF NOT EXISTS idx_conversations_tenant "
    "ON conversations(tenant_id, created_at)",
)
MIGRATION_V4_TABLES = """
CREATE TABLE IF NOT EXISTS subscriptions_v4 (
    tenant_id TEXT NOT NULL DEFAULT 'default',
    user_id TEXT NOT NULL,
    plan TEXT NOT NULL,
    status TEXT NOT NULL,
    expires_at REAL,
    updated_at REAL NOT NULL,
    PRIMARY KEY (tenant_id, user_id)
);
INSERT OR IGNORE INTO subscriptions_v4
    (tenant_id, user_id, plan, status, expires_at, updated_at)
    SELECT 'default', user_id, plan, status, expires_at, updated_at
    FROM subscriptions;
DROP TABLE subscriptions;
ALTER TABLE subscriptions_v4 RENAME TO subscriptions;

CREATE TABLE IF NOT EXISTS blocks_v4 (
    tenant_id TEXT NOT NULL DEFAULT 'default',
    user_id TEXT NOT NULL,
    target_id TEXT NOT NULL,
    created_at REAL NOT NULL,
    PRIMARY KEY (tenant_id, user_id, target_id)
);
INSERT OR IGNORE INTO blocks_v4
    (tenant_id, user_id, target_id, created_at)
    SELECT 'default', user_id, target_id, created_at FROM blocks;
DROP TABLE blocks;
ALTER TABLE blocks_v4 RENAME TO blocks;
"""
MIGRATION_V4_ALTERS = (
    "ALTER TABLE transactions "
    "ADD COLUMN tenant_id TEXT NOT NULL DEFAULT 'default'",
    "ALTER TABLE moderation_logs "
    "ADD COLUMN tenant_id TEXT NOT NULL DEFAULT 'default'",
    "CREATE INDEX IF NOT EXISTS idx_transactions_tenant "
    "ON transactions(tenant_id, user_id, created_at)",
    "CREATE INDEX IF NOT EXISTS idx_moderation_tenant "
    "ON moderation_logs(tenant_id, created_at)",
)
MIGRATION_V5_TABLES = """
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL DEFAULT 'default',
    type TEXT NOT NULL,
    payload TEXT NOT NULL,
    status TEXT NOT NULL,
    attempts INTEGER NOT NULL DEFAULT 0,
    max_attempts INTEGER NOT NULL DEFAULT 3,
    available_at REAL NOT NULL,
    locked_at REAL,
    error TEXT,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_jobs_claim
    ON jobs(status, available_at);
"""
MIGRATION_V6_TABLES = """
CREATE TABLE IF NOT EXISTS webhook_events (
    id TEXT PRIMARY KEY,
    provider TEXT NOT NULL,
    event_id TEXT NOT NULL,
    tenant_id TEXT NOT NULL DEFAULT 'default',
    type TEXT NOT NULL,
    payload TEXT NOT NULL,
    status TEXT NOT NULL,
    created_at REAL NOT NULL,
    UNIQUE(provider, event_id)
);
CREATE INDEX IF NOT EXISTS idx_webhook_tenant
    ON webhook_events(tenant_id, created_at);
"""
MIGRATION_V7_TABLES = """
CREATE TABLE IF NOT EXISTS memory_embeddings (
    memory_id TEXT PRIMARY KEY,
    model TEXT NOT NULL,
    vector TEXT NOT NULL,
    updated_at REAL NOT NULL
);
"""

# #234: the shared bucket store and the concurrency leases P04c will enforce.
# Leases are created here but nothing takes one yet: a reaper and a request-path
# caller are separate slices, so an empty table is the correct state.
MIGRATION_V9_RATE_LIMIT = """
CREATE TABLE IF NOT EXISTS rate_limit_buckets (
    bucket_key TEXT PRIMARY KEY,
    tokens REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS concurrency_leases (
    tenant_id TEXT NOT NULL,
    slot INTEGER NOT NULL,
    holder TEXT NOT NULL,
    expires_at REAL NOT NULL,
    PRIMARY KEY (tenant_id, slot)
);
"""

# #235: the idempotency cache becomes a reservation. SQLite has no
# ``ADD COLUMN IF NOT EXISTS``, so the adder below checks ``PRAGMA
# table_info`` first; the statements stay listed here because #224 hashes this
# exact text into ``schema_migrations``.
MIGRATION_V10_IDEMPOTENCY = (
    "ALTER TABLE idempotency_keys "
    "ADD COLUMN state TEXT NOT NULL DEFAULT 'completed'",
    "ALTER TABLE idempotency_keys ADD COLUMN status_code INTEGER",
    "ALTER TABLE idempotency_keys ADD COLUMN response_headers TEXT",
    "ALTER TABLE idempotency_keys ADD COLUMN owner TEXT",
    "ALTER TABLE idempotency_keys ADD COLUMN lease_expires_at REAL",
    "ALTER TABLE idempotency_keys ADD COLUMN completed_at REAL",
    "UPDATE idempotency_keys SET status_code = status WHERE status_code IS NULL",
)


class SqliteMigrationConnection:
    """The two calls a SQLite step body needs.

    A bare ``sqlite3.Connection`` cannot be handed to the registry: since
    ``#226`` every script runs through ``SqliteRepository._exec_script``, which
    splits on ``;`` inside the caller's transaction. ``executescript`` would
    commit the migration lock away between steps. This adapter keeps that
    guarantee and marks the connection as SQLite for :meth:`Migration.up`.
    """

    def __init__(
        self,
        execute: Callable[[str], Any],
        executescript: Callable[[str], None],
    ) -> None:
        self._execute = execute
        self._executescript = executescript

    def execute(self, sql: str, parameters: Any = ()) -> Any:
        """Run one statement, with bound parameters when a step needs them.

        The data backfill reads a row and writes it back, so it cannot be an
        ``executescript`` of literals without building SQL from stored text.
        """

        if parameters:
            return self._execute(sql, parameters)
        return self._execute(sql)

    def executescript(self, script: str) -> None:
        self._executescript(script)


@dataclass(frozen=True)
class Migration:
    """One step: version, name, the SQL it runs, and its post-condition."""

    version: int
    name: str
    statements: Tuple[str, ...]
    postgres_statements: Tuple[str, ...] = ()
    sqlite_up: Optional[Callable[[SqliteMigrationConnection], None]] = None
    postgres_up: Optional[Callable[[Any], None]] = None
    check_fn: Optional[Callable[[Any], None]] = None

    def up(self, conn: Any) -> None:
        """Run the step: SQLite adapter, or a Postgres cursor one call at a time.

        The two dialects keep their own frozen text because ``#224`` hashes it
        into the row this step writes; neither list is derived from the other.
        """

        if hasattr(conn, "executescript"):
            if self.sqlite_up is not None:
                self.sqlite_up(conn)
            else:
                conn.executescript(self.statements[0])
            return
        for statement in self.postgres_statements:
            conn.execute(statement)
        if self.postgres_up is not None:
            self.postgres_up(conn)

    def post_check(self, conn: Any) -> None:
        """Assert the step's post-condition; a no-op unless one is declared."""

        if self.check_fn is not None:
            self.check_fn(conn)


def _sqlite_columns(conn: SqliteMigrationConnection, table: str) -> set:
    # ``PRAGMA table_info`` yields (cid, name, type, notnull, dflt_value, pk):
    # index 1 is the column name. Index 0 is the cid, which never matches a
    # name and would make every partial-column guard try the ALTER again.
    return {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}


def _canonical_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _canonical_value(value[k]) for k in sorted(value, key=str)}
    if isinstance(value, (list, tuple)):
        return [_canonical_value(item) for item in value]
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("spec contains a non-finite float")
        return 0.0 if value == 0.0 else (int(value) if value.is_integer() else value)
    return value


def canonical_spec_json(spec: Any) -> str:
    return json.dumps(
        _canonical_value(spec), sort_keys=True, separators=(",", ":"),
        ensure_ascii=False,
    )


def canonical_spec_hash(spec: Any) -> str:
    return hashlib.sha256(canonical_spec_json(spec).encode("utf-8")).hexdigest()


def persona_spec_from_card(card: Any) -> Dict[str, Any]:
    if not isinstance(card, dict):
        return {}
    spec = card.get("spec") if isinstance(card.get("spec"), dict) else card
    data = spec.get("data") if isinstance(spec.get("data"), dict) else spec
    if isinstance(data, dict) and "persona_drift" in data:
        # Runtime drift history is persisted on a native card but is not part
        # of the persona a version pins; saving a sample must not mint a new
        # persona version.
        data = {key: value for key, value in data.items() if key != "persona_drift"}
    return data


def _semver_tuple(semver: Any) -> Tuple[int, int, int]:
    try:
        parts = tuple(int(part) for part in str(semver).split(".")[:3])
    except (TypeError, ValueError):
        return (0, 0, 0)
    return parts if len(parts) == 3 else (0, 0, 0)


def latest_persona_spec(rows: Iterable[Mapping[str, Any]]) -> Any:
    """The spec of the highest-semver version, or ``None`` when absent."""

    ordered = list(rows)
    if not ordered:
        return None
    row = max(
        ordered,
        key=lambda item: (
            _semver_tuple(item.get("semver")),
            float(item.get("created_at") or 0.0),
        ),
    )
    return row.get("spec")


def _semver_is_mapping(value: Any) -> bool:
    return isinstance(value, Mapping)


def _semver_is_list(value: Any) -> bool:
    return isinstance(value, (list, tuple))


def _semver_container_kind(value: Any) -> str:
    if _semver_is_mapping(value):
        return "mapping"
    if _semver_is_list(value):
        return "list"
    return "scalar"


def _semver_list_key(value: Any) -> str:
    try:
        return canonical_spec_json(value)
    except (TypeError, ValueError):
        return repr(value)


def _semver_mapping_identity(value: Mapping) -> Optional[str]:
    if "id" not in value or value["id"] is None:
        return None
    return _semver_list_key(value["id"])


def _semver_pair_containers(
    previous: List[Any], current: List[Any], kind: str
) -> List[Tuple[Any, Any]]:
    """Pair edited containers only when they share stable identity.

    Mapping entries are paired by the canonical value of their ``id`` key.
    Entries without an ``id``, or with different ids, are treated as a
    removal and an addition rather than an in-place edit.
    """

    if kind != "mapping":
        left = sorted(previous, key=_semver_list_key)
        right = sorted(current, key=_semver_list_key)
        return list(zip(left, right))

    old_by_identity: Dict[str, List[Any]] = {}
    new_by_identity: Dict[str, List[Any]] = {}
    for item in previous:
        identity = _semver_mapping_identity(item)
        if identity is not None:
            old_by_identity.setdefault(identity, []).append(item)
    for item in current:
        identity = _semver_mapping_identity(item)
        if identity is not None:
            new_by_identity.setdefault(identity, []).append(item)

    pairs: List[Tuple[Any, Any]] = []
    for identity in sorted(set(old_by_identity) & set(new_by_identity)):
        old_bucket = sorted(old_by_identity[identity], key=_semver_list_key)
        new_bucket = sorted(new_by_identity[identity], key=_semver_list_key)
        pairs.extend(zip(old_bucket, new_bucket))
    return pairs


def _semver_mapping_bump(previous: Mapping, current: Mapping) -> str:
    removed = set(previous) - set(current)
    if removed:
        return "major"
    bump = "minor" if set(current) - set(previous) else "patch"
    for key in set(previous) & set(current):
        nested = _semver_value_bump(previous[key], current[key])
        if nested == "major":
            return "major"
        if nested == "minor":
            bump = "minor"
    return bump


def _semver_value_bump(previous: Any, current: Any) -> str:
    old_kind = _semver_container_kind(previous)
    new_kind = _semver_container_kind(current)
    if old_kind != new_kind:
        return "major"
    if old_kind == "mapping":
        return _semver_mapping_bump(previous, current)
    if old_kind == "list":
        return _semver_list_bump(previous, current)
    return "patch"


def _semver_list_bump(previous: Sequence, current: Sequence) -> str:
    old_items = list(previous)
    new_items = list(current)
    old_keys = [_semver_list_key(item) for item in old_items]
    new_keys = [_semver_list_key(item) for item in new_items]

    # Remove exact multiset matches first so duplicates and reordering are
    # count-aware; what remains is either added/removed or edited in place.
    remaining_new = Counter(new_keys)
    old_left: List[Any] = []
    for item, key in zip(old_items, old_keys):
        if remaining_new[key] > 0:
            remaining_new[key] -= 1
        else:
            old_left.append(item)
    remaining_old = Counter(old_keys)
    new_left: List[Any] = []
    for item, key in zip(new_items, new_keys):
        if remaining_old[key] > 0:
            remaining_old[key] -= 1
        else:
            new_left.append(item)

    if not old_left and not new_left:
        return "patch"

    bump = "patch"
    for item in old_left:
        if _semver_container_kind(item) == "scalar":
            return "major"
    for item in new_left:
        if _semver_container_kind(item) == "scalar":
            bump = "minor"

    for kind in ("mapping", "list"):
        old_group = [item for item in old_left
                     if _semver_container_kind(item) == kind]
        new_group = [item for item in new_left
                     if _semver_container_kind(item) == kind]
        if not old_group and not new_group:
            continue
        pairs = _semver_pair_containers(old_group, new_group, kind)
        if len(old_group) > len(pairs):
            return "major"
        if len(new_group) > len(pairs):
            bump = "minor"
        for old, new in pairs:
            nested = _semver_value_bump(old, new)
            if nested == "major":
                return "major"
            if nested == "minor":
                bump = "minor"
    return bump


def persona_semver_bump(previous: Any, current: Any) -> str:
    """Classify a spec change as ``major``, ``minor``, or ``patch`` (#28).

    Removing a key/list entry (including one duplicate occurrence) or changing
    a container type, at the top level or nested, is incompatible (major);
    adding a key/list entry is compatible (minor); changing scalar values or
    order is a patch. Nested mappings and lists, including mappings inside
    lists, are inspected recursively; list mappings are paired only when they
    share the same ``id``.
    """

    return _semver_value_bump(previous, current)

def next_persona_semver(
    semvers: Iterable[str], previous: Any = None, spec: Any = None
) -> str:
    """Next version: initial 1.0.0, otherwise bump from the spec diff."""

    best = (0, 0, 0)
    for semver in semvers:
        best = max(best, _semver_tuple(semver))
    if best == (0, 0, 0):
        return "1.0.0"
    bump = persona_semver_bump(previous, spec) if previous is not None else "patch"
    if bump == "major":
        return "%d.0.0" % (best[0] + 1)
    if bump == "minor":
        return "%d.%d.0" % (best[0], best[1] + 1)
    return "%d.%d.%d" % (best[0], best[1], best[2] + 1)


def persona_version_id(character_id: str, spec_hash: str) -> str:
    return "pv_" + hashlib.sha256(f"{character_id}:{spec_hash}".encode()).hexdigest()[:16]


def _v26_backfill_rows(rows: Iterable[Any], get: Any) -> Iterable[Tuple[Any, ...]]:
    for row in rows:
        raw = get(row, "card", 1)
        try:
            card = json.loads(raw) if isinstance(raw, str) else raw
        except (TypeError, ValueError):
            card = {}
        spec = persona_spec_from_card(card)
        spec_hash = canonical_spec_hash(spec)
        yield (
            persona_version_id(get(row, "id", 0), spec_hash),
            get(row, "id", 0),
            spec_hash,
            canonical_spec_json(spec),
            canonical_spec_hash({"canon": spec.get("canon", []),
                                 "canon_rules": spec.get("canon_rules", {})}),
            float(get(row, "created_at", 2) or 0.0),
        )


def _sqlite_up_v31(conn: SqliteMigrationConnection) -> None:
    conn.executescript(MIGRATION_V31_PERSONA)
    if "persona_version_id" not in _sqlite_columns(conn, "conversations"):
        conn.execute(MIGRATION_V31_CONVERSATION[0])
    rows = conn.execute("SELECT id, card, created_at FROM characters").fetchall()
    for values in _v26_backfill_rows(rows, lambda row, key, index: row[index]):
        conn.execute(
            "INSERT OR IGNORE INTO persona_versions (id, character_id, semver, "
            "spec_hash, spec_json, rules_hash, created_at, created_by, notes) "
            "VALUES (?, ?, '1.0.0', ?, ?, ?, ?, 'migration', 'backfilled')",
            values,
        )


def _backfill_v31_postgres(conn: Any) -> None:
    conn.execute("SELECT id, card, created_at FROM characters")
    for values in _v26_backfill_rows(conn.fetchall(), _v19_row):
        conn.execute(
            "INSERT INTO persona_versions (id, character_id, semver, spec_hash, "
            "spec_json, rules_hash, created_at, created_by, notes) "
            "VALUES (%s, %s, '1.0.0', %s, %s, %s, %s, 'migration', 'backfilled') "
            "ON CONFLICT DO NOTHING",
            values,
        )


def _sqlite_up_v2(conn: SqliteMigrationConnection) -> None:
    columns = _sqlite_columns(conn, "idempotency_keys")
    if "body_hash" not in columns:
        conn.execute(MIGRATION_V2_SQL[0])
    if "expires_at" not in columns:
        conn.execute(MIGRATION_V2_SQL[1])


def _sqlite_up_v3(conn: SqliteMigrationConnection) -> None:
    if "tenant_id" not in _sqlite_columns(conn, "characters"):
        conn.execute(MIGRATION_V3_SQL[0])
    if "tenant_id" not in _sqlite_columns(conn, "conversations"):
        conn.execute(MIGRATION_V3_SQL[1])
    conn.execute(MIGRATION_V3_SQL[2])
    conn.execute(MIGRATION_V3_SQL[3])


def _sqlite_up_v4(conn: SqliteMigrationConnection) -> None:
    conn.executescript(MIGRATION_V4_TABLES)
    if "tenant_id" not in _sqlite_columns(conn, "transactions"):
        conn.execute(MIGRATION_V4_ALTERS[0])
    if "tenant_id" not in _sqlite_columns(conn, "moderation_logs"):
        conn.execute(MIGRATION_V4_ALTERS[1])
    conn.execute(MIGRATION_V4_ALTERS[2])
    conn.execute(MIGRATION_V4_ALTERS[3])


def _sqlite_up_v10(conn: SqliteMigrationConnection) -> None:
    """Add only missing v10 columns, then always run the backfill (#235).

    A test fixture (or a partially migrated database) can carry some of the
    six columns already; replaying the step is then safe, while a database
    that has none gets all of them.
    """

    columns = _sqlite_columns(conn, "idempotency_keys")
    names = (
        "state",
        "status_code",
        "response_headers",
        "owner",
        "lease_expires_at",
        "completed_at",
    )
    for name, statement in zip(names, MIGRATION_V10_IDEMPOTENCY[:-1]):
        if name not in columns:
            conn.execute(statement)
    conn.execute(MIGRATION_V10_IDEMPOTENCY[-1])


def _sqlite_up_v16(conn: SqliteMigrationConnection) -> None:
    """Add only the v16 columns a replay is missing, then always index.

    ``ALTER TABLE ... ADD COLUMN`` is not idempotent in SQLite, and a replayed
    fixture can already carry some of the four columns; the indexes are
    ``IF NOT EXISTS`` so they can run unconditionally.
    """

    names = ("priority", "dead_at", "last_error", "attempt_errors")
    columns = _sqlite_columns(conn, "jobs")
    for name, statement in zip(names, MIGRATION_V16_JOBS[:4]):
        if name not in columns:
            conn.execute(statement)
    for statement in MIGRATION_V16_JOBS[4:]:
        conn.execute(statement)


# ``ALTER TABLE <table> ADD COLUMN [IF NOT EXISTS] <column> ...``; matched rather
# than split on whitespace so a reworded statement fails loudly instead of
# skipping the existence check and dying on "duplicate column name".
_V19_ADD_COLUMN = re.compile(
    r"ALTER TABLE (?P<table>\w+) ADD COLUMN (?:IF NOT EXISTS )?(?P<column>\w+)"
)


class _MetaOnly:
    """The one attribute the derivation helpers read, and nothing else.

    ``memory_scope`` and friends are typed against ``Memory`` but only touch
    ``.meta``; building a real ``Memory`` here would need a kind and a text a
    relic that is already stored does not have to supply.
    """

    __slots__ = ("meta",)

    def __init__(self, meta: Dict[str, Any]) -> None:
        self.meta = meta


def _v19_frozen(meta: Dict[str, Any]) -> Tuple[str, str, str, Optional[str]]:
    """The four v19 values for one stored ``meta``, from the live helpers.

    This is the whole point of the Python backfill: the column and the reader
    cannot disagree afterwards, because there is one derivation. ``scope_id``
    is a ``NOT NULL`` sentinel (``''``) rather than NULL, and ``provenance_ref``
    is stored the way ``repository.save_memory`` stores it - a string, with a
    structured value stringified - so a migrated row is indistinguishable from
    a fresh one.
    """

    from .memory import memory_scope, memory_scope_id, memory_trust_tier

    shim = _MetaOnly(dict(meta))
    scope = memory_scope(shim)
    scope_id = memory_scope_id(shim)
    trust = memory_trust_tier(shim)
    ref = meta.get("provenance_ref")
    if ref is not None and not isinstance(ref, str):
        ref = str(ref)
    return scope, str(scope_id or ""), trust, ref


def _v19_vector_dim(vector: Any) -> Optional[int]:
    """The dimension a stored vector really has, or ``None``.

    A JSON string that is not an array (``{"a": 1}``) has no dimension; writing
    ``0`` there would be a lie a reader could divide by. MySQL-free and
    dialect-free, which is also why SQLite and Postgres now agree.
    """

    if isinstance(vector, list):
        return len(vector)
    if not isinstance(vector, str):
        return None
    try:
        parsed = json.loads(vector)
    except (TypeError, ValueError):
        return None
    return len(parsed) if isinstance(parsed, list) else None


def _v19_meta(text: Any) -> Optional[Dict[str, Any]]:
    """Parse a stored ``meta``, or ``None`` when it is not a JSON object."""

    if isinstance(text, dict):
        return text
    if not isinstance(text, str):
        return None
    try:
        parsed = json.loads(text)
    except (TypeError, ValueError):
        return None
    return parsed if isinstance(parsed, dict) else None


def _backfill_v19_sqlite(conn: SqliteMigrationConnection) -> None:
    """Freeze the v19 columns for existing rows by running the derivation."""

    rows = conn.execute("SELECT id, meta FROM memories").fetchall()
    for memory_id, raw in rows:
        meta = _v19_meta(raw)
        if meta is None:
            continue
        scope, scope_id, trust, ref = _v19_frozen(meta)
        conn.execute(
            "UPDATE memories SET scope = ?, scope_id = ?, source_trust = ?, "
            "provenance_ref = ? WHERE id = ?",
            (scope, scope_id, trust, ref, memory_id),
        )
    for memory_id, vector in conn.execute(
        "SELECT memory_id, vector FROM memory_embeddings"
    ).fetchall():
        conn.execute(
            "UPDATE memory_embeddings SET embedding_dim = ?, index_version = ? "
            "WHERE memory_id = ?",
            (_v19_vector_dim(vector), "json", memory_id),
        )


def _v19_row(row: Any, column: str, index: int) -> Any:
    """Read one column whether the cursor yields a mapping or a tuple.

    Unpacking a ``dict_row`` mapping positionally hands back the column names,
    so the Postgres backfill wrote nothing at all (#433).
    """

    if isinstance(row, dict):
        return row[column]
    return row[index]


def _backfill_v19_postgres(conn: Any) -> None:
    """The same derivation, through the same helpers, on a Postgres cursor."""

    conn.execute("SELECT id, meta FROM memories")
    for row in conn.fetchall():
        meta = _v19_meta(_v19_row(row, "meta", 1))
        if meta is None:
            continue
        memory_id = _v19_row(row, "id", 0)
        scope, scope_id, trust, ref = _v19_frozen(meta)
        conn.execute(
            "UPDATE memories SET scope = %s, scope_id = %s, source_trust = %s, "
            "provenance_ref = %s WHERE id = %s",
            (scope, scope_id, trust, ref, memory_id),
        )
    conn.execute("SELECT memory_id, vector FROM memory_embeddings")
    for row in conn.fetchall():
        memory_id = _v19_row(row, "memory_id", 0)
        conn.execute(
            "UPDATE memory_embeddings SET embedding_dim = %s, "
            "index_version = %s WHERE memory_id = %s",
            (_v19_vector_dim(_v19_row(row, "vector", 1)), "json", memory_id),
        )


def _sqlite_up_v19(conn: SqliteMigrationConnection) -> None:
    """Add only missing v19 columns, then always backfill and index.

    SQLite has no ``ADD COLUMN IF NOT EXISTS``, and a replayed fixture - a
    database whose ``schema_migrations`` was rolled back over a schema that
    already carries some of the columns - would otherwise die on
    "duplicate column name". Each ``ALTER`` is therefore conditional on
    ``PRAGMA table_info``, and the backfill runs unconditionally because it is
    idempotent: it recomputes every row from the same ``meta`` with the same
    helpers, so a second run writes the values the first one wrote.
    """

    present = {
        "memories": _sqlite_columns(conn, "memories"),
        "memory_embeddings": _sqlite_columns(conn, "memory_embeddings"),
    }
    for statement in _V19_MEMORY_TRUST_STATEMENTS:
        match = _V19_ADD_COLUMN.match(statement)
        if match is not None:
            table, column = match.group("table"), match.group("column")
            if column in present.get(table, set()):
                continue
            present.setdefault(table, set()).add(column)
        conn.execute(statement)
    _backfill_v19_sqlite(conn)


def _sqlite_up_v22(conn: SqliteMigrationConnection) -> None:
    """Add ``expires_at`` only when it is missing.

    The v19 replay case applies here too: SQLite has no ``ADD COLUMN IF NOT
    EXISTS``, and a database whose ``schema_migrations`` lags a schema that
    already carries the column must not die on "duplicate column name".
    """

    if "expires_at" not in _sqlite_columns(conn, "api_keys"):
        conn.execute(MIGRATION_V22_API_KEY_EXPIRY[0])


def _sqlite_up_v15(conn: SqliteMigrationConnection) -> None:
    """Add only missing v15 columns, then always backfill and build tables.

    A database can carry some of the six columns already (a replayed fixture,
    or a hand-built test schema); replaying the step must then finish the rest
    instead of failing on "duplicate column name".
    """

    names = ("event_time", "valid_from", "valid_to", "superseded_by",
             "temporal_confidence", "tombstoned_at")
    columns = _sqlite_columns(conn, "memories")
    for name, statement in zip(names, MIGRATION_V15_MEMORIES[:6]):
        if name not in columns:
            conn.execute(statement)
    for statement in MIGRATION_V15_MEMORIES[6:]:
        conn.execute(statement)


def _memory_timeline_exists(conn: Any) -> None:
    """v15 post-check: the temporal column and the three new tables exist."""

    if hasattr(conn, "executescript"):
        names = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            )
        }
        columns = _sqlite_columns(conn, "memories")
    else:
        conn.execute(
            "SELECT tablename FROM pg_tables WHERE schemaname = current_schema()"
        )
        names = {row["tablename"] for row in conn.fetchall()}
        conn.execute(
            "SELECT column_name FROM information_schema.columns "
            "WHERE table_schema = current_schema() AND table_name = 'memories'"
        )
        columns = {row["column_name"] for row in conn.fetchall()}
    missing = [
        table
        for table in ("write_decisions", "episodes", "episode_memories")
        if table not in names
    ]
    if "valid_from" not in columns:
        missing.append("memories.valid_from")
    if missing:
        raise RuntimeError(f"migration 15 post-check: missing {missing}")


#: v17's exact shipped shape. ``CREATE TABLE IF NOT EXISTS`` is a no-op when
#: any table already carries the name, so the post-check cannot trust the name:
#: the claim path needs a text key, non-null real counters and their defaults.
_QUEUE_TENANT_COLUMNS = ("tenant_id", "deficit", "updated_at")
_QUEUE_TENANT_SQLITE_TYPES = {
    "tenant_id": "TEXT",
    "deficit": "REAL",
    "updated_at": "REAL",
}
_QUEUE_TENANT_POSTGRES_TYPES = {
    "tenant_id": "text",
    "deficit": "double precision",
    "updated_at": "double precision",
}


def _queue_tenant_zero_default(value: Any) -> bool:
    """Whether a catalog default is the shipped ``DEFAULT 0``.

    SQLite hands back the declaration text (``"0"``); Postgres hands back an
    expression that may keep a cast (``"0"`` or ``"'0'::double precision"``).
    Both are the same default, so compare the numeric value instead of text.
    """

    if value is None:
        return False
    text = str(value).strip()
    if "::" in text:
        text = text.split("::", 1)[0].strip()
    text = text.strip("()").strip("'\"")
    try:
        return float(text) == 0.0
    except ValueError:
        return False


def _queue_tenant_shape_problems(
    actual_types: Dict[str, str],
    not_null: Dict[str, bool],
    defaults: Dict[str, Any],
    primary_key: Sequence[str],
    expected_types: Dict[str, str],
) -> List[str]:
    """Every way a pre-existing ``queue_tenants`` differs from v17's shape.

    Extra columns are refused as well: the shipped step creates exactly these
    three, so an unrelated column means the table came from somewhere else and
    its writer may not satisfy the claim path's ``ON CONFLICT(tenant_id)``.
    """

    problems = [
        f"queue_tenants.{column}"
        for column in _QUEUE_TENANT_COLUMNS
        if column not in actual_types
    ]
    problems.extend(
        f"queue_tenants.{column} (unexpected column)"
        for column in sorted(set(actual_types) - set(_QUEUE_TENANT_COLUMNS))
    )
    for column, expected in expected_types.items():
        if column not in actual_types:
            continue
        if actual_types[column] != expected:
            problems.append(
                f"queue_tenants.{column} has type {actual_types[column]!r}, "
                f"expected {expected!r}"
            )
        if column == "tenant_id":
            continue
        if not not_null.get(column):
            problems.append(f"queue_tenants.{column} must be NOT NULL")
        if not _queue_tenant_zero_default(defaults.get(column)):
            problems.append(f"queue_tenants.{column} must default to 0")
    if list(primary_key) != ["tenant_id"]:
        problems.append(
            f"queue_tenants primary key is {list(primary_key)!r}, "
            "expected ['tenant_id']"
        )
    return problems


def _queue_tenants_exists(conn: Any) -> None:
    """v17 post-check: the deficit table exists with the shipped shape.

    The step is one ``CREATE TABLE IF NOT EXISTS``, so a database that already
    had a table by that name would look migrated while missing a primary key,
    a type or a default the claim path writes through. Read columns, declared
    types, nullability, defaults and the primary key on both dialects; an
    unrelated extra column is refused too, because only the shipped step
    creates this table and its writer expects exactly these three columns.
    """

    if hasattr(conn, "executescript"):
        rows = list(conn.execute("PRAGMA table_info(queue_tenants)"))
        if not rows:
            raise RuntimeError(
                "migration 17 post-check: missing ['queue_tenants']"
            )
        actual_types = {
            str(row[1]): str(row[2]).strip().upper() for row in rows
        }
        not_null = {str(row[1]): bool(row[3]) for row in rows}
        defaults = {str(row[1]): row[4] for row in rows}
        primary_key = [
            str(row[1]) for row in sorted(rows, key=lambda row: row[5]) if row[5]
        ]
        expected_types = _QUEUE_TENANT_SQLITE_TYPES
    else:
        conn.execute(
            "SELECT column_name, data_type, is_nullable, column_default "
            "FROM information_schema.columns "
            "WHERE table_schema = current_schema() "
            "AND table_name = 'queue_tenants' "
            "ORDER BY ordinal_position"
        )
        rows = conn.fetchall()
        if not rows:
            raise RuntimeError(
                "migration 17 post-check: missing ['queue_tenants']"
            )
        actual_types = {
            str(row["column_name"]): str(row["data_type"]).strip().lower()
            for row in rows
        }
        not_null = {
            str(row["column_name"]): row["is_nullable"] == "NO" for row in rows
        }
        defaults = {
            str(row["column_name"]): row["column_default"] for row in rows
        }
        # ``information_schema`` has the columns but not the column order of a
        # multi-column key; pg_constraint plus WITH ORDINALITY keeps it.
        conn.execute(
            "SELECT a.attname AS column_name "
            "FROM pg_constraint AS c "
            "JOIN pg_class AS t ON t.oid = c.conrelid "
            "JOIN pg_namespace AS n ON n.oid = t.relnamespace "
            "JOIN LATERAL unnest(c.conkey) WITH ORDINALITY AS k(attnum, ord) "
            "ON TRUE "
            "JOIN pg_attribute AS a "
            "ON a.attrelid = t.oid AND a.attnum = k.attnum "
            "WHERE n.nspname = current_schema() "
            "AND t.relname = 'queue_tenants' AND c.contype = 'p' "
            "ORDER BY k.ord"
        )
        primary_key = [str(row["column_name"]) for row in conn.fetchall()]
        expected_types = _QUEUE_TENANT_POSTGRES_TYPES

    problems = _queue_tenant_shape_problems(
        actual_types, not_null, defaults, primary_key, expected_types
    )
    if problems:
        raise RuntimeError(
            "migration 17 post-check: " + "; ".join(problems)
        )


def _table_exists(conn: Any, name: str) -> bool:
    if hasattr(conn, "executescript"):
        rows = conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
        return name in {row[0] for row in rows}
    conn.execute(
        "SELECT tablename FROM pg_tables WHERE schemaname = current_schema()"
    )
    return name in {row["tablename"] for row in conn.fetchall()}


def _memory_shares_exist(conn: Any) -> None:
    """v20 post-check: the step recorded last really built ``memory_shares``."""

    if not _table_exists(conn, "memory_shares"):
        raise RuntimeError("v20 did not build memory_shares")


def _proactive_deliveries_exist(conn: Any) -> None:
    """v26 post-check: the step recorded last really built the ledger."""

    if not _table_exists(conn, "proactive_deliveries"):
        raise RuntimeError("v26 did not build proactive_deliveries")


def _scenes_exist(conn: Any) -> None:
    """v27 post-check: the step recorded last really built ``scenes``."""

    if hasattr(conn, "executescript"):
        rows = conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
        names = {row[0] for row in rows}
    else:
        conn.execute(
            "SELECT tablename FROM pg_tables WHERE schemaname = current_schema()"
        )
        names = {row["tablename"] for row in conn.fetchall()}
    if "scenes" not in names:
        raise RuntimeError("v27 did not build scenes")


def _scene_members_exist(conn: Any) -> None:
    """v40 post-check: the step recorded last really built ``scene_members``."""

    if hasattr(conn, "executescript"):
        rows = conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
        names = {row[0] for row in rows}
    else:
        conn.execute(
            "SELECT tablename FROM pg_tables WHERE schemaname = current_schema()"
        )
        names = {row["tablename"] for row in conn.fetchall()}
    if "scene_members" not in names:
        raise RuntimeError("v40 did not build scene_members")


def _turn_traces_cascade_exists(conn: Any) -> None:
    """v41 post-check: ``turn_traces`` cascades from its conversation parent."""

    if not _table_exists(conn, "turn_traces"):
        raise RuntimeError("v41 post-check: turn_traces table is missing")
    if hasattr(conn, "executescript"):
        rows = conn.execute("PRAGMA foreign_key_list(turn_traces)").fetchall()
        present = any(
            row[2] == "conversations"
            and row[3] == "conversation_id"
            and str(row[6]).upper() == "CASCADE"
            for row in rows
        )
    else:
        conn.execute(
            "SELECT c.confdeltype FROM pg_constraint c "
            "JOIN pg_class t ON t.oid = c.conrelid "
            "JOIN pg_namespace n ON n.oid = t.relnamespace "
            "WHERE c.conname = 'turn_traces_conversation_fk' "
            "AND t.relname = 'turn_traces' "
            "AND n.nspname = current_schema() AND c.contype = 'f'"
        )
        rows = conn.fetchall()
        present = any(
            (row.get("confdeltype") if isinstance(row, dict) else row[0]) == "c"
            for row in rows
        )
    if not present:
        raise RuntimeError(
            "v41 did not add the cascading turn_traces conversation foreign key"
        )


def _lexical_backend_exists(conn: Any) -> None:
    """v42 post-check: the SQLite FTS index or the Postgres tsvector exists."""

    if hasattr(conn, "executescript"):
        table_rows = conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table'"
        ).fetchall()
        if "memory_fts" not in {row[0] for row in table_rows}:
            raise RuntimeError("v42 post-check: memory_fts table is missing")
        trigger_rows = conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'trigger'"
        ).fetchall()
        names = {row[0] for row in trigger_rows}
        missing = [name for name in _V42_FTS_TRIGGER_NAMES if name not in names]
        if missing:
            raise RuntimeError(
                f"v42 post-check: missing FTS trigger(s) {missing}"
            )
    else:
        conn.execute(
            "SELECT column_name FROM information_schema.columns "
            "WHERE table_schema = current_schema() "
            "AND table_name = 'memories' AND column_name = 'text_tsv'"
        )
        if not conn.fetchall():
            raise RuntimeError(
                "v42 post-check: memories.text_tsv column is missing"
            )
        conn.execute(
            "SELECT indexname FROM pg_indexes WHERE schemaname = current_schema() "
            "AND tablename = 'memories' "
            "AND indexname = 'idx_memories_text_tsv'"
        )
        if not conn.fetchall():
            raise RuntimeError(
                "v42 post-check: idx_memories_text_tsv index is missing"
            )


def _inbox_items_exist(conn: Any) -> None:
    """v28 post-check: the step recorded last really built ``inbox_items``."""

    if hasattr(conn, "executescript"):
        rows = conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
        names = {row[0] for row in rows}
    else:
        conn.execute(
            "SELECT tablename FROM pg_tables WHERE schemaname = current_schema()"
        )
        names = {row["tablename"] for row in conn.fetchall()}
    if "inbox_items" not in names:
        raise RuntimeError("v28 did not build inbox_items")


def _voice_exemplars_exist(conn: Any) -> None:
    """v26 post-check: the step recorded last really built ``voice_exemplars``."""

    if hasattr(conn, "executescript"):
        rows = conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
        names = {row[0] for row in rows}
    else:
        conn.execute(
            "SELECT tablename FROM pg_tables WHERE schemaname = current_schema()"
        )
        names = {row["tablename"] for row in conn.fetchall()}
    if "voice_exemplars" not in names:
        raise RuntimeError("v26 did not build voice_exemplars")


def _persona_experiments_exist(conn: Any) -> None:
    """v39 post-check: the experiment catalog and exposure ledger exist."""

    missing = [
        name
        for name in ("persona_experiments", "persona_exposures")
        if not _table_exists(conn, name)
    ]
    if missing:
        raise RuntimeError(f"v39 post-check: missing table(s) {missing}")


def _outbox_tables_exist(conn: Any) -> None:
    """v8 post-check: the outbox step recorded last really built both tables."""

    missing = [
        name
        for name in ("outbox", "outbox_consumers")
        if not _table_exists(conn, name)
    ]
    if missing:
        raise RuntimeError(f"migration 8 post-check: missing table(s) {missing}")


# The head the registry must reach. It is a literal, deliberately: a registry
# that lost its last step would otherwise validate against its own length and
# migrate a database that is quietly one version short (#232 pin 5). Bumping the
# schema means adding the step *and* moving this number; one edit alone fails
# loudly on every use.
SCHEMA_VERSION = 42

STEPS: Tuple[Migration, ...] = (
    Migration(1, "core schema", (SCHEMA_V1,)),
    Migration(
        2,
        "idempotency key expiry",
        MIGRATION_V2_SQL,
        POSTGRES_MIGRATION_STEPS[2],
        sqlite_up=_sqlite_up_v2,
    ),
    Migration(
        3,
        "tenant columns on characters and conversations",
        MIGRATION_V3_SQL,
        POSTGRES_MIGRATION_STEPS[3],
        sqlite_up=_sqlite_up_v3,
    ),
    Migration(
        4,
        "tenant keys on subscriptions and blocks",
        (MIGRATION_V4_TABLES,) + MIGRATION_V4_ALTERS,
        POSTGRES_MIGRATION_STEPS[4],
        sqlite_up=_sqlite_up_v4,
    ),
    Migration(5, "durable jobs", (MIGRATION_V5_TABLES,), POSTGRES_MIGRATION_STEPS[5]),
    Migration(
        6, "webhook events", (MIGRATION_V6_TABLES,), POSTGRES_MIGRATION_STEPS[6]
    ),
    Migration(
        7,
        "memory embeddings",
        (MIGRATION_V7_TABLES,),
        POSTGRES_MIGRATION_STEPS[7],
    ),
    Migration(
        8,
        "outbox",
        (OUTBOX_SCHEMA,),
        POSTGRES_MIGRATION_STEPS[8],
        check_fn=_outbox_tables_exist,
    ),
    Migration(
        9,
        "rate limit buckets and concurrency leases",
        (MIGRATION_V9_RATE_LIMIT,),
        POSTGRES_MIGRATION_STEPS[9],
    ),
    Migration(
        10,
        "idempotency reservation lifecycle",
        MIGRATION_V10_IDEMPOTENCY,
        POSTGRES_MIGRATION_STEPS[10],
        sqlite_up=_sqlite_up_v10,
    ),
    Migration(
        11,
        "proactive preferences",
        (MIGRATION_V11_PROACTIVE_PREFS,),
        POSTGRES_MIGRATION_STEPS[11],
    ),
    Migration(
        12,
        "memory patterns",
        (MIGRATION_V12_PATTERNS,),
        POSTGRES_MIGRATION_STEPS[12],
    ),
    Migration(
        13,
        "scoped api keys",
        (MIGRATION_V13_API_KEYS,),
        POSTGRES_MIGRATION_STEPS[13],
    ),
    Migration(
        14,
        "webhook endpoints and deliveries",
        (MIGRATION_V14_WEBHOOKS,),
        POSTGRES_MIGRATION_STEPS[14],
    ),
    Migration(
        15,
        "memory timeline, write decisions, episodes",
        MIGRATION_V15_MEMORIES,
        POSTGRES_MIGRATION_STEPS[15],
        sqlite_up=_sqlite_up_v15,
        check_fn=_memory_timeline_exists,
    ),
    Migration(
        16,
        "job priority and dead letters",
        MIGRATION_V16_JOBS,
        POSTGRES_MIGRATION_STEPS[16],
        sqlite_up=_sqlite_up_v16,
    ),
    Migration(
        17,
        "queue tenant deficits",
        (MIGRATION_V17_QUEUE_TENANTS,),
        POSTGRES_MIGRATION_STEPS[17],
        check_fn=_queue_tenants_exists,
    ),
    Migration(
        LORE_MIGRATION_VERSION,
        "lore entries",
        (MIGRATION_V18_LORE,),
        POSTGRES_MIGRATION_STEPS[LORE_MIGRATION_VERSION],
    ),
    Migration(
        19,
        "memory scope, trust and embedding identity",
        (MIGRATION_V19_MEMORY_TRUST,),
        POSTGRES_MIGRATION_STEPS[19],
        sqlite_up=_sqlite_up_v19,
        postgres_up=_backfill_v19_postgres,
    ),
    Migration(
        20,
        "memory shares",
        (MIGRATION_V20_MEMORY_SHARES,),
        POSTGRES_MIGRATION_STEPS[20],
        check_fn=_memory_shares_exist,
    ),
    Migration(
        21,
        "outbox tenant indexes",
        (MIGRATION_V21_OUTBOX_INDEXES,),
        OUTBOX_TENANT_INDEXES,
    ),
    Migration(
        22,
        "api key expiry",
        MIGRATION_V22_API_KEY_EXPIRY,
        POSTGRES_V22_API_KEY_EXPIRY,
        sqlite_up=_sqlite_up_v22,
    ),
    Migration(
        23,
        "named leases",
        MIGRATION_V23_LEASES,
        POSTGRES_V23_LEASES,
    ),
    Migration(
        24,
        "feature flag overrides",
        MIGRATION_V24_FEATURE_FLAGS,
        POSTGRES_V24_FEATURE_FLAGS,
    ),
    Migration(
        25,
        "tenant and model keyed embeddings",
        (MIGRATION_V25_EMBEDDING_KEYS,),
        POSTGRES_V25_EMBEDDING_KEYS,
    ),
    Migration(
        26,
        "proactive delivery ledger",
        (MIGRATION_V26_DELIVERIES,),
        POSTGRES_V26_DELIVERIES,
        check_fn=_proactive_deliveries_exist,
    ),
    Migration(
        27,
        "multi-character scenes",
        (MIGRATION_V27_SCENES,),
        POSTGRES_V27_SCENES,
        check_fn=_scenes_exist,
    ),
    Migration(
        28,
        "proactive inbox items",
        (MIGRATION_V28_INBOX,),
        POSTGRES_V28_INBOX,
        check_fn=_inbox_items_exist,
    ),
    Migration(
        29,
        "memory write approvals",
        (MIGRATION_V29_APPROVALS,),
        POSTGRES_V29_APPROVALS,
    ),
    Migration(
        30,
        "proactive decision and outcome ledger",
        (MIGRATION_V30_PROACTIVE_LEDGER,),
        POSTGRES_V30_PROACTIVE_LEDGER,
    ),
    Migration(
        31,
        "immutable persona versions and conversation pinning",
        (MIGRATION_V31_PERSONA,) + MIGRATION_V31_CONVERSATION,
        POSTGRES_V31_PERSONA,
        sqlite_up=_sqlite_up_v31,
        postgres_up=_backfill_v31_postgres,
    ),
    Migration(
        32,
        "world facts and character knowledge",
        (MIGRATION_V32_WORLD,),
        POSTGRES_V32_WORLD,
    ),
    Migration(
        33,
        "relationship state and append-only events",
        (MIGRATION_V33_RELATIONSHIP,),
        POSTGRES_V33_RELATIONSHIP,
        sqlite_up=_sqlite_up_v33,
    ),
    Migration(
        34,
        "replayable turn records",
        (MIGRATION_V34_TURN_RECORDS,),
        POSTGRES_V34_TURN_RECORDS,
    ),
    Migration(
        35,
        "audit ledger",
        (MIGRATION_V35_AUDIT,),
        POSTGRES_V35_AUDIT,
    ),
    Migration(
        36,
        "voice exemplars",
        (MIGRATION_V36_VOICE_EXEMPLARS,),
        POSTGRES_V36_VOICE_EXEMPLARS,
        check_fn=_voice_exemplars_exist,
    ),
    Migration(
        37,
        "media quarantine store",
        (MIGRATION_V37_MEDIA,),
        POSTGRES_V37_MEDIA,
    ),
    Migration(
        38,
        "media review chain",
        (MIGRATION_V38_MEDIA_REVIEWS,),
        POSTGRES_V38_MEDIA_REVIEWS,
    ),
    Migration(
        39,
        "persona experiments and exposure ledger",
        (MIGRATION_V39_PERSONA_EXPERIMENTS,),
        POSTGRES_V39_PERSONA_EXPERIMENTS,
        check_fn=_persona_experiments_exist,
    ),
    Migration(
        40,
        "scene cast",
        (MIGRATION_V40_SCENE_MEMBERS,),
        POSTGRES_V40_SCENE_MEMBERS,
        check_fn=_scene_members_exist,
    ),
    Migration(
        41,
        "cascading turn traces",
        (MIGRATION_V41_TURN_TRACES,),
        POSTGRES_V41_TURN_TRACES,
        sqlite_up=_sqlite_up_v41,
        check_fn=_turn_traces_cascade_exists,
    ),
    Migration(
        42,
        "lexical memory search backend",
        MIGRATION_V42_MEMORY_FTS,
        POSTGRES_V42_LEXICAL,
        sqlite_up=_sqlite_up_v42,
        check_fn=_lexical_backend_exists,
    ),
)


def validate_steps(steps: Sequence[Migration]) -> None:
    """Refuse a registry that is short a step, duplicated or out of order.

    A gap means a later step would run against a schema the missing one should
    have built; the registry raises instead of silently skipping (#232). This
    also runs on every use, so a patched ``STEPS`` is rejected too.
    """

    versions = [step.version for step in steps]
    expected = list(range(1, SCHEMA_VERSION + 1))
    if versions != expected:
        raise RuntimeError(
            "migration registry must be exactly 1..SCHEMA_VERSION, strictly "
            f"increasing and duplicate-free; expected {expected}, got {versions}"
        )


def steps() -> Tuple[Migration, ...]:
    """The registry, re-validated on every use.

    Both adapters walk this, never ``STEPS`` directly: a test (or a future
    plugin) that patches ``STEPS`` must be refused before one SQL statement
    runs, not after the import already passed (#232).
    """

    validate_steps(STEPS)
    return STEPS


validate_steps(STEPS)

# #224 reads these maps for digests and drift verdicts; both derive from the
# registry, so a step's SQL and the text hashed for its row cannot diverge.
MIGRATION_STEPS: Dict[int, Tuple[str, ...]] = {
    step.version: step.statements for step in STEPS
}
MIGRATION_NAMES: Dict[int, str] = {step.version: step.name for step in STEPS}
POSTGRES_MIGRATION_STEPS: Dict[int, Tuple[str, ...]] = {
    step.version: step.postgres_statements
    for step in STEPS
    if step.postgres_statements
}


def migration_checksum(statements: Union[str, Sequence[str]]) -> str:
    """Lowercase hex sha256 of the exact SQL text a migration step executes.

    A step built from several statements hashes their joined text in order, so
    the digest is reproducible from ``MIGRATION_STEPS`` alone (#224).
    """

    text = statements if isinstance(statements, str) else "\n".join(statements)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def migration_checksum_verdict(
    version: int, stored: Optional[str], steps: Dict[int, Tuple[str, ...]]
) -> str:
    """``ok`` / ``drift`` / ``unverified`` for one ``schema_migrations`` row.

    A ``NULL`` checksum is a row applied before #224, never an error. An empty
    string is not ``NULL``, so it is ``drift`` instead of a silent legacy row.
    A version this code does not know is unverified: its text cannot be
    recomputed here.
    """

    expected = steps.get(int(version))
    if stored is None or expected is None:
        return "unverified"
    return "ok" if stored == migration_checksum(expected) else "drift"


def pending_migrations(
    applied: Iterable[int],
    versions: Optional[Iterable[int]] = None,
) -> List[Dict[str, Any]]:
    """``{"version", "name"}`` for every registry step not recorded (#225).

    Replaces the ``SCHEMA_VERSION - version`` subtraction: a deleted
    intermediate row stays pending even though a later step is applied. The
    step list is the registry itself, so a new ``Migration`` becomes pending
    without a second literal range to update (#232). ``versions`` narrows the
    ladder to the steps one adapter records (``db plan`` passes the Postgres
    one).
    """

    ladder = list(steps())
    if versions is not None:
        wanted = {int(version) for version in versions}
        ladder = [step for step in ladder if step.version in wanted]
    recorded = {int(version) for version in applied}
    return [
        {"version": step.version, "name": step.name}
        for step in ladder
        if step.version not in recorded
    ]


# ------------------------------------------------------------------ db repair
# P06f (#8): two drift kinds are safe to repair without guessing:
#
# * ``missing_row`` -- a gap below the highest recorded version. The ladder is
#   forward-only, so a later version cannot have run without this one; the row
#   can be re-inserted with the digest of the text that is in the registry.
# * ``stale_checksum`` -- the stored digest matches one this project shipped
#   before (a formatting-only edit). Any other mismatch is unrepairable: it may
#   be a hotfix someone ran by hand, and re-recording it would make
#   ``db check`` lie about what the database actually ran.
#
# Add the previous digest to ``HISTORICAL_CHECKSUMS`` when a release reformats
# already-shipped SQL; until then the map is empty on purpose.
HISTORICAL_CHECKSUMS: Dict[int, Tuple[str, ...]] = {}


def migration_location(version: int) -> str:
    """``<file>:<line>`` of the ``Migration(<version>, ...)`` entry.

    An unrepairable finding names this location so an operator can open the
    exact step instead of searching the registry by number.
    """

    import inspect
    import os

    path = inspect.getsourcefile(Migration) or "lares/migrations.py"
    label = f"{os.path.basename(os.path.dirname(path))}/{os.path.basename(path)}"
    try:
        with open(path, "r", encoding="utf-8") as handle:
            lines = handle.readlines()
    except OSError:  # pragma: no cover - source always present
        return f"{label}:?"
    previous = ""
    for number, line in enumerate(lines, start=1):
        stripped = line.strip()
        if stripped.startswith(f"Migration({int(version)},"):
            return f"{label}:{number}"
        # The multi-line form keeps the version on the line after ``Migration(``.
        if previous.strip() == "Migration(" and stripped.startswith(
            f"{int(version)},"
        ):
            return f"{label}:{number}"
        previous = line
    # A step whose version is a named constant (#31: the number is one literal
    # so a rebase moves one line) has no ``Migration(17,`` text to find. Its
    # name is unique across the registry, so the same call is located by it.
    name = MIGRATION_NAMES.get(int(version))
    if name:
        needle = f'"{name}",'
        for index, line in enumerate(lines, start=1):
            if line.strip().endswith(needle):
                return f"{label}:{index}"
    return f"{label}:?"


def schema_repair_plan(
    repository: Any,
    steps_map: Optional[Dict[int, Tuple[str, ...]]] = None,
) -> Dict[str, Any]:
    """What ``db repair`` would change; reads only.

    ``drift`` is ledger damage this command may repair; ``pending`` is every
    step above the recorded head, which only ``db migrate`` may apply.

    ``steps_map`` is the adapter's own recorded ladder (SQLite and Postgres
    hash different text), so the expected digest is the one that adapter will
    write, never a best-effort recomputation.
    """

    expected_steps = MIGRATION_STEPS if steps_map is None else steps_map
    recorded_rows = repository.recorded_migrations()
    recorded = {
        int(row["version"]): row.get("checksum") for row in recorded_rows
    }
    findings: List[Dict[str, Any]] = []

    for version in sorted(recorded):
        if version > SCHEMA_VERSION or version not in expected_steps:
            findings.append(
                {
                    "version": version,
                    "kind": "unknown_version",
                    "repairable": False,
                    "detail": (
                        f"schema_migrations records version {version}, which this "
                        f"build (v{SCHEMA_VERSION}) does not know"
                    ),
                    "location": migration_location(version),
                }
            )

    highest = max(recorded, default=0)
    # Iterate the adapter's own ladder, not the integer range: Postgres starts at
    # v2, so a range walk reports a permanent ``missing_row`` finding for v1
    # that no one can repair and that makes ``apply_schema_repair`` refuse every
    # run (#8). A step the ladder does not list is not a row this database was
    # ever supposed to have.
    for version in sorted(
        step for step in expected_steps if 1 <= step <= highest and step not in recorded
    ):
        findings.append(
            {
                "version": version,
                "kind": "missing_row",
                "repairable": True,
                "detail": (
                    f"version {version} is below the recorded head v{highest} but "
                    "has no schema_migrations row"
                ),
                "location": migration_location(version),
            }
        )

    for version in sorted(recorded):
        stored = recorded[version]
        expected = expected_steps.get(version)
        if stored is None or expected is None:
            continue
        current = migration_checksum(expected)
        if stored == current:
            continue
        historical = HISTORICAL_CHECKSUMS.get(version, ())
        repairable = stored in historical
        findings.append(
            {
                "version": version,
                "kind": "stale_checksum",
                "repairable": repairable,
                "detail": (
                    f"version {version} recorded {stored!r}, expected {current!r}"
                    + (
                        " (matches a shipped baseline)"
                        if repairable
                        else " (not a shipped baseline; refusing to re-record it)"
                    )
                ),
                "location": migration_location(version),
            }
        )

    # Steps this database never recorded and this command must not fabricate:
    # recording a row without running its SQL would make ``db check`` claim a
    # schema the database does not have. A lost head row and a database that
    # simply has not been migrated look identical in the ledger, so both are
    # reported as pending instead of drift (#339 B1).
    pending = [
        {
            "version": version,
            "kind": "pending_step",
            "location": migration_location(version),
        }
        for version in range(highest + 1, SCHEMA_VERSION + 1)
        if version in expected_steps
    ]

    return {
        "current": highest,
        "latest_version": SCHEMA_VERSION,
        "drift": findings,
        "pending": pending,
        "repairable": any(finding["repairable"] for finding in findings),
        "unrepairable": any(not finding["repairable"] for finding in findings),
    }


def apply_schema_repair(
    repository: Any,
    plan: Optional[Dict[str, Any]] = None,
    *,
    now: Optional[float] = None,
    steps_map: Optional[Dict[int, Tuple[str, ...]]] = None,
    names: Optional[Dict[int, str]] = None,
) -> Dict[str, Any]:
    """Apply only the repairable findings; unrepairable ones are left alone.

    The caller refuses the whole run when ``plan["unrepairable"]`` is true, so
    this function never touches a database whose drift it does not understand.
    """

    import time as _time

    if plan is None:
        plan = schema_repair_plan(repository, steps_map)
    if plan.get("unrepairable"):
        raise RuntimeError("refusing to repair a database with unrepairable drift")
    expected_steps = MIGRATION_STEPS if steps_map is None else steps_map
    names_map = MIGRATION_NAMES if names is None else names
    time_stamp = _time.time() if now is None else float(now)
    repaired: List[Dict[str, Any]] = []
    for finding in plan.get("drift", []):
        version = int(finding["version"])
        if not finding.get("repairable"):
            continue
        if finding["kind"] == "missing_row":
            repository.record_migration_row(
                version,
                names_map.get(version, ""),
                migration_checksum(expected_steps[version]),
                time_stamp,
            )
        elif finding["kind"] == "stale_checksum":
            repository.set_migration_checksum(
                version, migration_checksum(expected_steps[version])
            )
        else:  # pragma: no cover - plan only emits the two kinds
            continue
        repaired.append({"version": version, "kind": finding["kind"]})
    return {
        "repaired": repaired,
        "after": schema_repair_plan(repository, steps_map),
    }
