"""Persistence ports and adapters.

``Repository`` is the storage port. ``InMemoryRepository`` keeps tests fast;
``SqliteRepository`` is the durable local adapter. The SQLite schema is a
deliberate subset of the production Postgres model, with the same access
pattern, so swapping adapters does not change the service.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import re
import sqlite3
import sys
import threading
import time
import unicodedata
import uuid
from contextlib import contextmanager
from typing import (
    Any,
    Callable,
    Dict,
    Iterable,
    Iterator,
    List,
    Mapping,
    Optional,
    Protocol,
    Sequence,
    Tuple,
)
from urllib.parse import urlsplit

from .audit import (
    GENESIS,
    MAX_AUDIT_FIELD_CHARS,
    is_ledger_token,
    make_entry,
    payload_problem,
)
from .controls import MAX_PATTERN_LENGTH, normalize_pattern, pattern_warning
from .dsar import ERASED_WEBHOOK_PAYLOAD, event_owner_predicate, normalise_scopes
from .errors import BadRequest, EmbeddingDimensionMismatch
from .experiments import assignment_record, parse_experiment
from .extractor import evidence_error
from .memory import (
    Memory,
    cosine,
    memory_scope,
    memory_scope_id,
    memory_trust_tier,
)

# ``MIGRATION_NAMES`` and ``SCHEMA_V1`` are re-exported for callers that still
# import them from here: #232 moved the definitions, not the public names.
from .migrations import MIGRATION_NAMES as MIGRATION_NAMES
from .migrations import (
    MIGRATION_STEPS,
    OUTBOX_SCHEMA,
    SCHEMA_VERSION,
    TURN_TRACES_INDEX_SQL,
    TURN_TRACES_TABLE_SQL,
    SqliteMigrationConnection,
    canonical_spec_hash,
    canonical_spec_json,
    latest_persona_spec,
    migration_checksum,
    migration_checksum_verdict,
    next_persona_semver,
    pending_migrations,
    persona_spec_from_card,
    steps,
)
from .migrations import SCHEMA_V1 as SCHEMA_V1
from .persona_patch import (
    PersonaPatchError as PersonaPatchError,
)
from .persona_patch import (
    merge_persona_spec,
    normalize_persona_patch,
    patch_changes,
    persona_patch_review_hash,
)
from .relationship_policy import plan_transition
from .runtime import LarState
from .store import _is_unique_violation
from .tracing import merge_trace_records
from .usage import (
    model_price_changed,
    normalize_currency,
    normalize_model_price,
)
from .validation import MAX_TEXT
from .webhooks import delivery_key

# Bumped for #105: the outbox tables moved out of the unversioned bootstrap so
# a restored or partially migrated database reaches them through ``_migrate()``
# alone, not only through ``__init__``'s additive ``executescript``.
# Bumped for #234: the shared rate-limit buckets and concurrency leases are a
# forward-only step too, so a replica cannot meet a table its ladder never ran.
# The literal now lives in ``migrations`` next to the registry it must match, so
# a truncated step list is refused instead of silently migrating one version
# short (#232); this module re-exports it for its existing callers.


def _json_references_user(
    value: Any, user_id: str, related_ids: Sequence[str] = ()
) -> bool:
    """Report whether stored JSON belongs to ``user_id``.

    Matching is structural, never a raw substring search: only a ``user_id``
    field (or ``client_reference_id``, the payments fallback the Stripe handler
    itself reads) equal to ``user_id``, or an identifier field whose value is
    one of ``related_ids`` (the subject's conversation and message ids), counts.
    A cached response for another user whose prose merely mentions the subject
    is therefore preserved.
    """

    related = set(related_ids)

    def matches(node: Any) -> bool:
        if isinstance(node, dict):
            for key, child in node.items():
                if key in ("user_id", "client_reference_id") and child == user_id:
                    return True
                if (
                    isinstance(child, str)
                    and child in related
                    and (key == "id" or key.endswith("_id"))
                ):
                    return True
                if key == "ids" or key.endswith("_ids"):
                    if isinstance(child, (list, tuple)) and any(
                        isinstance(item, str) and item in related
                        for item in child
                    ):
                        return True
                if matches(child):
                    return True
            return False
        if isinstance(node, (list, tuple)):
            return any(matches(item) for item in node)
        return False

    return matches(value)


def _idempotency_keys_for_user(
    entries: Iterable[Tuple[str, Any]],
    user_id: str,
    conversation_ids: Sequence[str] = (),
    message_ids: Sequence[str] = (),
) -> List[str]:
    """Select cached idempotency responses that reference the subject."""

    related_ids = list(conversation_ids) + list(message_ids)
    return [
        key
        for key, response in entries
        if _json_references_user(response, user_id, related_ids)
    ]

OUTBOX_FIELDS = (
    "id", "tenant_id", "type", "version", "occurred_at", "trace_id", "causation_id",
    "payload", "attempts", "available_at", "locked_by", "locked_at", "lease_expires_at",
    "published_at", "last_error",
)

# P02 ledger. Additive bootstrap for the same reason as the outbox: the
# checksummed migration engine is #8, and #105 owns the schema-version bump.
USAGE_SCHEMA = """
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
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_usage_tenant_created
    ON usage_records(tenant_id, created_at);
CREATE INDEX IF NOT EXISTS idx_usage_user_created
    ON usage_records(user_id, created_at);
CREATE INDEX IF NOT EXISTS idx_usage_conversation
    ON usage_records(conversation_id, turn_id);
CREATE TABLE IF NOT EXISTS model_prices (
    model TEXT NOT NULL,
    version TEXT NOT NULL,
    input_per_mtok INTEGER NOT NULL DEFAULT 0,
    output_per_mtok INTEGER NOT NULL DEFAULT 0,
    cached_per_mtok INTEGER NOT NULL DEFAULT 0,
    currency TEXT NOT NULL DEFAULT 'usd',
    effective_at REAL NOT NULL DEFAULT 0,
    PRIMARY KEY (model, version)
);
CREATE INDEX IF NOT EXISTS idx_model_prices_effective
    ON model_prices(model, effective_at);
CREATE INDEX IF NOT EXISTS idx_usage_tenant_character_created
    ON usage_records(tenant_id, character_id, created_at);
"""



# Fixed 64-bit key for the Postgres migration advisory lock (#226). One process
# migrates at a time and the value never changes between releases.
MIGRATION_LOCK_KEY = 0x6C617265732D6D69


# Queue v2 (#58). A pending job's effective priority is its declared
# ``priority`` plus one point per ``QUEUE_AGING_SECONDS`` it has waited, capped
# at ``QUEUE_AGING_CAP``. Coarse by design: the reward for waiting must be
# cheaper than the interval between claims, or every job ages into the same
# class and the priority column decides nothing.
QUEUE_AGING_SECONDS = float(os.environ.get("LARES_QUEUE_AGING_SECONDS") or 300.0)
QUEUE_AGING_CAP = float(os.environ.get("LARES_QUEUE_AGING_CAP") or 10.0)

DEFAULT_MAX_IDS_PER_CALL = 200
DEFAULT_MAX_FILTER_RESULTS = 500

#: How many *distinct tenants* one claim rotation serves before it restarts.
#: The rotation is the unit of tenant fairness: within it a tenant that has
#: already been served is skipped, so one tenant's bulk work cannot fill it
#: (#58). It is not a cap on claims per tick — that stays ``Worker.tick``'s
#: ``max_jobs``, and a single-tenant backlog claims up to that many. A bad
#: value falls back to the default instead of raising at import in a module
#: everything imports.
def _env_positive_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(float(raw))
    except ValueError:
        return default
    return max(1, value)

#: ``LARES_QUEUE_DRR`` turns persisted tenant deficits on or off. On by default
#: *only* once the schema carries ``queue_tenants`` (v17): the flag is a
#: fallback to the shipped rotation, not an override of the schema, so a
#: database that never migrated keeps claiming exactly as before.
def _env_flag(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off")


QUEUE_DRR = _env_flag("LARES_QUEUE_DRR", True)


QUEUE_BATCH = _env_positive_int("LARES_QUEUE_BATCH", 10)


def effective_priority(
    priority: Any,
    created_at: Any,
    now: float,
    *,
    aging: float = QUEUE_AGING_SECONDS,
    cap: float = QUEUE_AGING_CAP,
) -> float:
    """``priority`` plus its aging bonus, floored at the declared value.

    Both adapters call this (SQLite expresses the same arithmetic in SQL), and
    the tests assert they agree on the same fixture. A non-positive ``aging``
    disables aging rather than dividing by zero.
    """

    base = float(priority or 0)
    if aging <= 0:
        return base
    # ``created_at or now`` would read a legitimate timestamp of ``0.0`` as
    # missing and hand the job an aging bonus it never earned; an epoch-0
    # fixture is exactly how the contract tests pin the SQL arithmetic.
    if created_at is None:
        created_at = now
    waited = max(0.0, float(now) - float(created_at))
    return base + min(float(cap), waited / float(aging))


def aging_sql_params(now: float) -> tuple[float, float, float, float]:
    """The SQL spelling of :func:`effective_priority`, as ``claim_job`` binds it.

    ``QUEUE_AGING_SECONDS or 1.0`` was the first spelling and it turned the
    documented "non-positive disables aging" into the *harshest* aging: zero
    became a one-second divisor, so every waiting job collected the full cap.
    A disabled knob must mean exactly zero bonus, so the boundary value is
    carried in the cap (``MIN(0.0, ...)`` is 0.0) and the divisor is left at a
    harmless 1.0. Returning the tuple keeps SQLite and Postgres on one
    arithmetic instead of two.
    """

    if QUEUE_AGING_SECONDS <= 0:
        return (now, 0.0, now, 1.0)
    return (now, QUEUE_AGING_CAP, now, QUEUE_AGING_SECONDS)


class MigrationLockBusy(RuntimeError):
    """Another process holds the migration lock beyond the wait (#226)."""


class PersonaVersionNotFound(LookupError):
    """No persona version has the requested id (#28)."""

    def __init__(self, version_id: str) -> None:
        super().__init__(f"persona version not found: {version_id}")
        self.version_id = version_id


class PersonaPatchConflict(ValueError):
    """A persona patch does not match its reviewed preview or current base (#28)."""

    def __init__(self, message: str = "persona patch conflicts with current state") -> None:
        super().__init__(message)


class _PersonaBulkConflict(Exception):
    """A bulk persona CAS lost a race; the caller rolls back the batch."""
class PersonaExperimentNotFound(LookupError):
    """No persona experiment has the requested character and name (#28)."""

    def __init__(self, name: str) -> None:
        super().__init__(f"persona experiment not found: {name}")
        self.name = name


class PersonaExperimentConflict(ValueError):
    """An experiment name is already bound to a different definition (#28)."""

    def __init__(self, name: str) -> None:
        super().__init__(
            f"persona experiment {name!r} already exists with a different "
            "definition"
        )
        self.name = name


class PersonaExposureConflict(ValueError):
    """A stored exposure disagrees with the deterministic assignment (#28)."""

    def __init__(self, name: str) -> None:
        super().__init__(
            f"stored persona exposure for {name!r} disagrees with assignment"
        )
        self.name = name


class ExemplarIdConflict(ValueError):
    """An exemplar id is already owned by another character."""

    def __init__(
        self, exemplar_id: str, character_id: Optional[str] = None
    ) -> None:
        owner = f" by character {character_id}" if character_id else ""
        super().__init__(f"exemplar id {exemplar_id!r} is already owned{owner}")
        self.exemplar_id = exemplar_id
        self.character_id = character_id


def migration_lock_wait(default: float = 30.0) -> float:
    """Seconds a migrator waits for the lock, from ``LARES_MIGRATION_LOCK_WAIT``."""

    raw = os.getenv("LARES_MIGRATION_LOCK_WAIT")
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw)
    except ValueError:
        return default
    return value if value > 0 else 0.0


def pending_migration_steps(
    applied: Iterable[int],
    versions: Optional[Iterable[int]] = None,
) -> List[Dict[str, Any]]:
    """Steps in ``versions`` (default: the SQLite ladder) not yet recorded.

    The ladder is the registry in :mod:`lares.migrations` (#232), so a new
    step becomes pending without a second literal range to update. Derived
    from the rows in ``schema_migrations``, never from ``SCHEMA_VERSION -
    version``: a deleted intermediate row stays pending even though a later
    step is applied (#225).
    """

    return pending_migrations(applied, versions)


# P03 local provenance. Additive bootstrap for the same reason as the ledger:
# the checksummed migration engine is #8. A turn row is bounded by the
# collector before it reaches this port; the adapter still validates the shape
# so a caller cannot store an unbounded blob.
TRACE_SCHEMA = (
    ";\n".join((TURN_TRACES_TABLE_SQL,) + TURN_TRACES_INDEX_SQL) + ";"
)

# P16 retrieval inspection. The service writes one immutable snapshot per chat
# turn; it is the evidence behind citations, not the retrieval corpus. Bounded
# on both sides (candidates and bytes) so a pathological pool cannot turn one
# turn into an unbounded write.
RETRIEVAL_SCHEMA = """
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
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_turn_retrievals_tenant_created
    ON turn_retrievals(tenant_id, created_at);
CREATE INDEX IF NOT EXISTS idx_turn_retrievals_user_created
    ON turn_retrievals(user_id, created_at);
CREATE INDEX IF NOT EXISTS idx_turn_retrievals_conversation
    ON turn_retrievals(conversation_id, turn);
"""

MAX_TRACE_SPANS = 128
MAX_TRACE_PAYLOAD_BYTES = 256 * 1024
MAX_RETRIEVAL_CANDIDATES = 200
MAX_RETRIEVAL_PAYLOAD_BYTES = 512 * 1024
RETRIEVAL_DROP_REASONS = ("budget", "top_k", "window")

# P17 memory controls. Do-not-remember rules are per tenant/user configuration,
# not audit history, so they live in their own additive table. ``pattern`` is
# the normalized rule; ``warning`` records the broadness advice shown when the
# rule was created. The unique key makes create idempotent without a read-then-
# write race.
PATTERN_SCHEMA = """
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
CREATE INDEX IF NOT EXISTS idx_memory_patterns_user
    ON memory_patterns(tenant_id, user_id, created_at);
"""

MAX_PATTERN_ROW_LENGTH = 200

# #625 P07c-1: the shared SSE replay window. The process-local window in
# ``server.StreamReplay`` stays the hot path; these rows are the copy a second
# replica can read after a load balancer moves the client. The key includes the
# tenant: a turn id is guessable, so the tenant is part of the lookup, not a
# post-read check. Nothing writes or reads this table yet: P07c-1b wires the
# writer and the reader, and only then can a turn whose frames aged out be told
# apart from one that never existed (``StreamReplay`` bounds that tombstone with
# ``max_gone``; this table would need the same bound).
STREAM_REPLAY_SCHEMA = """
CREATE TABLE IF NOT EXISTS stream_frames (
    tenant_id TEXT NOT NULL,
    turn_id TEXT NOT NULL,
    seq INTEGER NOT NULL,
    event TEXT NOT NULL,
    payload TEXT NOT NULL,
    created_at REAL NOT NULL,
    PRIMARY KEY (tenant_id, turn_id, seq)
);
CREATE INDEX IF NOT EXISTS idx_stream_frames_created
    ON stream_frames(created_at);
"""

MAX_STREAM_FRAME_PAYLOAD = 256 * 1024


def encode_stream_frame_payload(payload: Any) -> str:
    """JSON-encode one frame payload, capped by its UTF-8 size (#639 F3).

    The cap counts the bytes actually stored, not code points: a CJK frame of
    200k characters is ~600k bytes, so a ``len(str)`` check would let it pass
    while the changelog promises 256 KiB. Both SQL adapters and the in-memory
    one call this, so the contract cannot drift per adapter.
    """

    encoded = json.dumps(payload, ensure_ascii=False)
    if len(encoded.encode("utf-8")) > MAX_STREAM_FRAME_PAYLOAD:
        raise BadRequest("stream frame payload is too large")
    return encoded


_TRACE_SPANS_KIND = "trace_spans"


def _normalize_turn_trace(trace: Dict[str, Any]) -> Dict[str, Any]:
    """Validate one provenance row.

    The collector already caps spans; this is the port's own bound so a direct
    adapter caller cannot write an unbounded trace. Malformed rows are a
    ``BadRequest`` rather than a silently empty trace.
    """

    if not isinstance(trace, dict):
        raise BadRequest("turn trace must be an object")
    turn_id = str(trace.get("turn_id") or "").strip()
    trace_id = str(trace.get("trace_id") or "").strip()
    if not turn_id or not trace_id:
        raise BadRequest("turn trace requires turn_id and trace_id")
    if not re.match(r"^[0-9a-f]{32}$", trace_id):
        raise BadRequest("turn trace trace_id must be 32 lowercase hex characters")
    spans = trace.get("spans")
    if not isinstance(spans, list):
        raise BadRequest("turn trace spans must be a list")
    if len(spans) > MAX_TRACE_SPANS:
        raise BadRequest("turn trace has too many spans")
    cleaned_spans: List[Dict[str, Any]] = []
    for span in spans:
        if not isinstance(span, dict):
            raise BadRequest("turn trace span must be an object")
        name = str(span.get("name") or "").strip()
        span_id = str(span.get("span_id") or "").strip()
        if not name or not span_id:
            raise BadRequest("turn trace span requires name and span_id")
        attributes = span.get("attributes") or {}
        if not isinstance(attributes, dict):
            raise BadRequest("turn trace span attributes must be an object")
        cleaned_spans.append(
            {
                "name": name,
                "span_id": span_id,
                "parent_span_id": span.get("parent_span_id"),
                "trace_id": str(span.get("trace_id") or trace_id),
                "started_at": float(span.get("started_at") or 0.0),
                "ended_at": (
                    float(span["ended_at"])
                    if span.get("ended_at") is not None
                    else None
                ),
                "duration_ms": max(0.0, float(span.get("duration_ms") or 0.0)),
                "status": str(span.get("status") or "ok"),
                "attributes": copy.deepcopy(attributes),
            }
        )
    status = str(trace.get("status") or "ok")
    if status not in ("ok", "error", "slow"):
        raise BadRequest("turn trace status must be ok, error, or slow")
    value = {
        "turn_id": turn_id,
        "tenant_id": str(trace.get("tenant_id") or "default"),
        "user_id": (
            str(trace["user_id"]) if trace.get("user_id") not in (None, "") else None
        ),
        "conversation_id": (
            str(trace["conversation_id"])
            if trace.get("conversation_id") not in (None, "")
            else None
        ),
        "turn": max(0, int(trace.get("turn") or 0)),
        "trace_id": trace_id,
        "spans": cleaned_spans,
        "prompt_hash": (
            str(trace["prompt_hash"]) if trace.get("prompt_hash") else None
        ),
        "prompt_preview": (
            str(trace["prompt_preview"]) if trace.get("prompt_preview") else None
        ),
        "status": status,
        "created_at": (
            float(trace["created_at"])
            if trace.get("created_at") is not None
            else time.time()
        ),
        "updated_at": (
            float(trace["updated_at"])
            if trace.get("updated_at") is not None
            else time.time()
        ),
    }
    try:
        encoded = json.dumps(value, ensure_ascii=False).encode("utf-8")
    except (TypeError, ValueError) as error:
        raise BadRequest("turn trace must be JSON serialisable") from error
    if len(encoded) > MAX_TRACE_PAYLOAD_BYTES:
        raise BadRequest("turn trace exceeds the size cap")
    return value


def _optional_text(value: Any) -> Optional[str]:
    return str(value) if value not in (None, "") else None


def _turn_record_json(
    record: Dict[str, Any], key: str, default: Any, expected: type
) -> Any:
    value = record.get(key, default)
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError as error:
            raise BadRequest(f"turn record {key} must be valid JSON") from error
    if not isinstance(value, expected):
        raise BadRequest(f"turn record {key} has the wrong shape")
    return copy.deepcopy(value)


def _turn_record_id(tenant_id: str, conversation_id: str, turn: int) -> str:
    """The row key for one turn, with the separator escaped.

    The uniqueness contract is the ``(tenant, conversation, turn)`` triple, so a
    component that itself contains ``:`` must not be able to produce the same
    key as a different triple (#56 review F2): ``conv:a`` + turn 1 and ``conv``
    + turn ``a:1`` are different rows.
    """

    parts = (tenant_id, conversation_id, str(turn))
    return ":".join(
        part.replace("%", "%25").replace(":", "%3A") for part in parts
    )


def _normalize_turn_record(record: Dict[str, Any]) -> Dict[str, Any]:
    """Validate one replayable turn record and recompute its text hashes."""

    if not isinstance(record, dict):
        raise BadRequest("turn record must be an object")
    conversation_id = str(record.get("conversation_id") or "").strip()
    character_id = str(record.get("character_id") or "").strip()
    # #56 review F3: 1.9 and True used to become turn 1, so a caller could
    # overwrite the real turn 1 instead of being told the number is wrong.
    turn = record.get("turn")
    if isinstance(turn, bool) or not isinstance(turn, int):
        raise BadRequest("turn record turn must be an integer")
    if not conversation_id or not character_id or turn <= 0:
        raise BadRequest(
            "turn record requires conversation_id, character_id and a positive turn"
        )
    prompt_text = str(record.get("prompt_text") or "")
    output_text = str(record.get("output_text") or "")
    tenant_id = str(record.get("tenant_id") or "default")
    value = {
        "id": _turn_record_id(tenant_id, conversation_id, turn),
        "tenant_id": tenant_id,
        "user_id": _optional_text(record.get("user_id")),
        "conversation_id": conversation_id,
        "turn": turn,
        "character_id": character_id,
        "persona_version": _optional_text(record.get("persona_version")),
        "prompt_text": prompt_text,
        "prompt_hash": hashlib.sha256(prompt_text.encode("utf-8")).hexdigest(),
        "retrieval": _turn_record_json(record, "retrieval", [], list),
        "params": _turn_record_json(record, "params", {}, dict),
        "tool_calls": _turn_record_json(record, "tool_calls", [], list),
        "usage": _turn_record_json(record, "usage", {}, dict),
        "output_text": output_text,
        "output_hash": hashlib.sha256(output_text.encode("utf-8")).hexdigest(),
        "redacted": bool(record.get("redacted")),
        "created_at": float(
            record["created_at"]
            if record.get("created_at") is not None
            else time.time()
        ),
    }
    try:
        json.dumps(value, ensure_ascii=False)
    except (TypeError, ValueError) as error:
        raise BadRequest("turn record must be JSON serialisable") from error
    return value


def _normalize_turn_retrieval(record: Dict[str, Any]) -> Dict[str, Any]:
    """Validate one retrieval snapshot.

    The service already bounds the candidate list; this is the port's own
    guarantee so a direct adapter caller cannot write an unbounded blob. A
    malformed candidate is rejected rather than silently dropped: the snapshot
    is citation evidence, and a quiet loss would make the inspection endpoint
    lie.
    """

    if not isinstance(record, dict):
        raise BadRequest("turn retrieval must be an object")
    turn_id = str(record.get("turn_id") or "").strip()
    if not turn_id:
        raise BadRequest("turn retrieval requires turn_id")
    query_hash = str(record.get("query_hash") or "").strip()
    if not query_hash:
        raise BadRequest("turn retrieval requires query_hash")
    candidates = record.get("candidates")
    if not isinstance(candidates, list):
        raise BadRequest("turn retrieval candidates must be a list")
    if len(candidates) > MAX_RETRIEVAL_CANDIDATES:
        raise BadRequest("turn retrieval has too many candidates")
    cleaned: List[Dict[str, Any]] = []
    selected_count = 0
    for candidate in candidates:
        if not isinstance(candidate, dict):
            raise BadRequest("turn retrieval candidate must be an object")
        memory_id = str(candidate.get("memory_id") or "").strip()
        if not memory_id:
            raise BadRequest("turn retrieval candidate requires memory_id")
        # The candidate body is deliberately not persisted: it already lives
        # in ``memories``, and a second copy would survive a DSAR erase. A
        # caller that still sends ``text`` is accepted and ignored, so the
        # stored row never grows a body.
        components = candidate.get("components") or {}
        if not isinstance(components, dict):
            raise BadRequest("turn retrieval components must be an object")
        matched = candidate.get("matched_terms") or []
        if not isinstance(matched, list):
            raise BadRequest("turn retrieval matched_terms must be a list")
        matched_terms = [str(term)[:128] for term in matched[:20]]
        reason = str(candidate.get("reason") or "")[:512]
        dropped = candidate.get("dropped_reason")
        if dropped is not None and dropped not in RETRIEVAL_DROP_REASONS:
            raise BadRequest("turn retrieval has an unknown drop reason")
        selected = bool(candidate.get("selected"))
        if selected:
            selected_count += 1
        cleaned.append(
            {
                "memory_id": memory_id,
                "kind": str(candidate.get("kind") or "fact"),
                "branch_id": str(candidate.get("branch_id") or "main"),
                "source_turn": max(0, int(candidate.get("source_turn") or 0)),
                "source_id": (
                    str(candidate["source_id"])
                    if candidate.get("source_id") not in (None, "")
                    else None
                ),
                "status": str(candidate.get("status") or "active"),
                "rank": max(0, int(candidate.get("rank") or 0)),
                "selected": selected,
                "dropped_reason": dropped,
                "score": float(candidate.get("score") or 0.0),
                "components": copy.deepcopy(components),
                "matched_terms": matched_terms,
                "reason": reason,
            }
        )
    try:
        encoded = json.dumps(cleaned, ensure_ascii=False).encode("utf-8")
    except (TypeError, ValueError) as error:
        raise BadRequest("turn retrieval must be JSON serialisable") from error
    if len(encoded) > MAX_RETRIEVAL_PAYLOAD_BYTES:
        raise BadRequest("turn retrieval exceeds the size cap")
    return {
        "turn_id": turn_id,
        "tenant_id": str(record.get("tenant_id") or "default"),
        "user_id": (
            str(record["user_id"])
            if record.get("user_id") not in (None, "")
            else None
        ),
        "conversation_id": (
            str(record["conversation_id"])
            if record.get("conversation_id") not in (None, "")
            else None
        ),
        "turn": max(0, int(record.get("turn") or 0)),
        "query_hash": query_hash,
        "candidate_count": max(
            0,
            int(
                record["candidate_count"]
                if record.get("candidate_count") is not None
                else len(cleaned)
            ),
        ),
        "selected_count": selected_count,
        "truncated": bool(record.get("truncated")),
        "dense": bool(record.get("dense")),
        "candidates": cleaned,
        "created_at": float(
            record["created_at"]
            if record.get("created_at") is not None
            else time.time()
        ),
        "updated_at": (
            float(record["updated_at"])
            if record.get("updated_at") is not None
            else time.time()
        ),
    }


PROACTIVE_FEEDBACK_VALUES = ("dismiss", "mute", "report")


def _normalize_proactive_prefs(record: Dict[str, Any]) -> Dict[str, Any]:
    """Validate one per-user proactive control row (#38 / P35a-2).

    The policy layer owns what the numbers mean; the port guarantees the shape
    every adapter stores: ``fatigue`` in ``[0, 1]``, absolute Unix timestamps,
    and one feedback word. Unknown keys are rejected, not dropped.
    """

    if not isinstance(record, dict):
        raise BadRequest("proactive prefs must be an object")
    allowed = {
        "user_id",
        "tenant_id",
        "fatigue",
        "fatigue_updated_at",
        "mute_until",
        "snooze_until",
        "last_feedback",
    }
    unknown = sorted(set(record) - allowed)
    if unknown:
        raise BadRequest(f"unknown proactive prefs field(s): {unknown}")
    user_id = str(record.get("user_id") or "").strip()
    if not user_id:
        raise BadRequest("proactive prefs require user_id")
    tenant_id = str(record.get("tenant_id") or "default").strip() or "default"
    fatigue = record.get("fatigue", 0.0)
    if isinstance(fatigue, bool) or not isinstance(fatigue, (int, float)):
        raise BadRequest("proactive prefs fatigue must be a number")
    fatigue = float(fatigue)
    if not 0.0 <= fatigue <= 1.0:
        raise BadRequest("proactive prefs fatigue must be within 0..1")
    updated_at = record.get("fatigue_updated_at", 0.0)
    if isinstance(updated_at, bool) or not isinstance(updated_at, (int, float)):
        raise BadRequest("proactive prefs fatigue_updated_at must be a timestamp")
    timestamps: Dict[str, Optional[float]] = {}
    for name in ("mute_until", "snooze_until"):
        value = record.get(name)
        if value is not None:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise BadRequest(f"proactive prefs {name} must be a timestamp")
            value = float(value)
        timestamps[name] = value
    feedback = record.get("last_feedback")
    if feedback is not None:
        feedback = str(feedback)
        if feedback not in PROACTIVE_FEEDBACK_VALUES:
            raise BadRequest(
                "proactive prefs last_feedback must be dismiss, mute or report"
            )
    return {
        "user_id": user_id,
        "tenant_id": tenant_id,
        "fatigue": fatigue,
        "fatigue_updated_at": float(updated_at),
        "mute_until": timestamps["mute_until"],
        "snooze_until": timestamps["snooze_until"],
        "last_feedback": feedback,
    }


# #34 / P31a: the decision/outcome ledger. The fixed-rule policy records the
# action it chose with propensity 1.0; reward weights are configuration and their
# version travels with every report so a stored estimate is explainable.
PROACTIVE_OUTCOMES = ("reply", "ignore", "mute", "unsubscribe")
PROACTIVE_REWARD_WEIGHTS = {"reply": 1.0, "ignore": 0.0, "mute": -3.0,
                            "unsubscribe": -10.0}

def proactive_reward_config() -> Tuple[Dict[str, float], int]:
    """Reward weights and their version, overridable from the environment."""
    weights = dict(PROACTIVE_REWARD_WEIGHTS)
    raw = os.getenv("LARES_PROACTIVE_REWARD_WEIGHTS")
    if raw:
        try:
            weights.update({str(k): float(v) for k, v in json.loads(raw).items()})
        except (AttributeError, TypeError, ValueError) as error:
            raise BadRequest(f"invalid LARES_PROACTIVE_REWARD_WEIGHTS: {error}")
    try:
        return weights, int(os.getenv("LARES_PROACTIVE_REWARD_VERSION", "1"))
    except ValueError:
        raise BadRequest("LARES_PROACTIVE_REWARD_VERSION must be an integer")


def _normalize_proactive_decision(record: Dict[str, Any]) -> Dict[str, Any]:
    """Validate one logged decision; the policy layer owns the numbers."""
    allowed = {"id", "tenant_id", "user_id", "character_id", "context_json",
               "utility", "action", "propensity", "model_version", "created_at"}
    if not isinstance(record, dict) or set(record) - allowed:
        raise BadRequest("invalid proactive decision fields")
    if any(not str(record.get(name) or "").strip()
           for name in ("user_id", "character_id", "action")):
        raise BadRequest("proactive decision needs user_id, character_id and action")
    context = record.get("context_json", {})
    if not isinstance(context, dict):
        raise BadRequest("proactive decision context_json must be an object")
    try:
        utility = float(record.get("utility", 0.0))
        propensity = float(record.get("propensity", 1.0))
        created_at = float(record.get("created_at", time.time()))
    except (TypeError, ValueError):
        raise BadRequest("proactive decision numbers must be numeric")
    if not (math.isfinite(utility) and math.isfinite(created_at) and 0 < propensity <= 1):
        raise BadRequest("proactive decision needs finite numbers and 0 < propensity <= 1")
    return {"id": str(record.get("id") or "pd_" + uuid.uuid4().hex[:16]),
            "tenant_id": str(record.get("tenant_id") or "default"),
            "user_id": str(record["user_id"]), "character_id": str(record["character_id"]),
            "context_json": copy.deepcopy(context), "utility": utility,
            "action": str(record["action"]), "propensity": propensity,
            "model_version": str(record.get("model_version") or "rules-v1"),
            "created_at": created_at}


def _normalize_proactive_outcome(
    decision_id: Any, outcome: Any, latency: Any, created_at: Any
) -> Dict[str, Any]:
    # The acceptance script passes the logged object as well as its id.
    if isinstance(decision_id, dict):
        decision_id = decision_id.get("id")
    if not str(decision_id or "").strip() or outcome not in PROACTIVE_OUTCOMES:
        raise BadRequest("proactive outcome needs a decision id and reply|ignore|mute|unsubscribe")
    try:
        latency_value = None if latency is None else float(latency)
        created = float(created_at if created_at is not None else time.time())
    except (TypeError, ValueError):
        raise BadRequest("proactive outcome latency and created_at must be numbers")
    if (latency_value is not None and (latency_value < 0 or not math.isfinite(latency_value))) \
            or not math.isfinite(created):
        raise BadRequest("proactive outcome latency must be non-negative and finite")
    return {"decision_id": str(decision_id), "outcome": str(outcome),
            "latency": latency_value, "created_at": created}


def _proactive_ips_report(
    decisions: Sequence[Dict[str, Any]], outcomes: Mapping[str, Dict[str, Any]]
) -> Dict[str, Any]:
    """Realised rates and the IPS estimate over decisions that have an outcome."""
    weights, version = proactive_reward_config()
    counts = {name: 0 for name in PROACTIVE_OUTCOMES}
    rewards: List[float] = []
    for decision in decisions:
        outcome = outcomes.get(str(decision["id"]))
        if outcome is not None:
            counts[outcome["outcome"]] += 1
            rewards.append(weights[outcome["outcome"]] / float(decision["propensity"]))
    decided = len(rewards)
    ips = sum(rewards) / decided if decided else 0.0
    half = 0.0
    if decided > 1:
        variance = sum((value - ips) ** 2 for value in rewards) / (decided - 1)
        half = 1.96 * math.sqrt(variance / decided)
    return {"decisions": len(decisions), "decided": decided,
            "pending": len(decisions) - decided,
            "outcome_rate": counts["reply"] / decided if decided else 0.0,
            "ips": ips, "ips_ci": (ips - half, ips + half),
            "weights_version": version, "outcomes": counts}


def _proactive_ledger_record(event: Dict[str, Any], tenant_id: str) -> Dict[str, Any]:
    """Derive one ledger row from the decision event the service already writes."""
    decision, payload = event.get("decision") or {}, event.get("payload") or {}
    selected = decision.get("selected") or []
    kind = str(payload.get("kind") or (selected[0].get("kind") if selected else "") or "none")
    utilities = {row.get("kind"): row.get("utility")
                 for row in decision.get("utilities") or [] if isinstance(row, dict)}
    utility = utilities.get(kind)
    if utility is None:
        known = [float(value) for value in utilities.values() if value is not None]
        utility = max(known) if known else 0.0
    return {"id": str(event["id"]), "tenant_id": str(tenant_id),
            "user_id": str(event["user_id"]), "character_id": str(event["character_id"]),
            "context_json": {"candidates": payload.get("candidates"),
                             "reason_code": payload.get("reason_code"),
                             "restraint": payload.get("restraint_outcomes")},
            "utility": utility, "action": kind, "propensity": 1.0,
            "model_version": "rules-v1",
            "created_at": float(event.get("created_at") or time.time())}


def _memory_pattern_key(value: Dict[str, Any]) -> Tuple[str, str, str]:
    return (value["tenant_id"], value["user_id"], value["pattern"])


def _normalize_memory_pattern(record: Dict[str, Any]) -> Dict[str, Any]:
    """Validate one rule; a broad one is accepted with a warning, malformed is not."""

    if not isinstance(record, dict):
        raise BadRequest("memory pattern must be an object")
    pattern = normalize_pattern(record.get("pattern"))
    if not pattern:
        raise BadRequest("pattern is required")
    if len(pattern) > MAX_PATTERN_LENGTH:
        raise BadRequest("pattern is capped at {} characters".format(MAX_PATTERN_LENGTH))
    user_id = str(record.get("user_id") or "").strip()
    if not user_id:
        raise BadRequest("user_id is required")
    meta = record.get("meta")
    if meta is None:
        meta = {}
    if not isinstance(meta, dict):
        raise BadRequest("meta must be an object")
    warning = record.get("warning") or pattern_warning(pattern)
    created = record.get("created_at")
    return {
        "id": str(record.get("id") or "pat_" + uuid.uuid4().hex),
        "tenant_id": str(record.get("tenant_id") or "default"),
        "user_id": user_id,
        "pattern": pattern,
        "warning": str(warning) if warning else None,
        "created_at": float(created) if created is not None else time.time(),
        "meta": copy.deepcopy(meta),
    }


APPROVAL_TOOLS = ("search", "write", "correct", "forget")
MAX_APPROVAL_PAYLOAD_BYTES = 65536


def _normalize_memory_approval(record: Dict[str, Any]) -> Dict[str, Any]:
    """Validate one new tool decision; create is always ``pending``.

    Accepting an ``approved`` row here would let any caller forge a decision
    without a resolution, so the transition is not a create concern at all.
    """

    if not isinstance(record, dict):
        raise BadRequest("memory approval must be an object")
    tool = str(record.get("tool") or "").strip().lower()
    if tool not in APPROVAL_TOOLS:
        raise BadRequest("memory approval tool must be one of %s" % (APPROVAL_TOOLS,))
    payload = record.get("payload")
    payload = {} if payload is None else payload
    if not isinstance(payload, dict):
        raise BadRequest("memory approval payload must be an object")
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    if len(encoded.encode("utf-8")) > MAX_APPROVAL_PAYLOAD_BYTES:
        raise BadRequest("memory approval payload is too large")
    created = float(record.get("created_at") or time.time())
    expires = float(record.get("expires_at") or created + 86400.0)
    if expires <= created:
        raise BadRequest("memory approval must expire after it was created")
    return {
        "id": str(record.get("id") or "appr_" + uuid.uuid4().hex),
        "tenant_id": str(record.get("tenant_id") or "default"),
        "user_id": str(record["user_id"]) if record.get("user_id") else None,
        "character_id": str(record.get("character_id") or ""),
        "tool": tool,
        "payload": copy.deepcopy(payload),
        "status": "pending",
        "created_at": created,
        "expires_at": expires,
        "resolved_at": None,
    }


def _memory_approval_row(row: Mapping[str, Any]) -> Dict[str, Any]:
    try:
        payload = json.loads(row["payload_json"] or "{}")
    except (TypeError, ValueError):
        payload = {}
    value = {key: row[key] for key in (
        "id", "tenant_id", "user_id", "character_id", "tool", "status"
    )}
    value.update(
        payload=payload if isinstance(payload, dict) else {},
        created_at=float(row["created_at"]),
        expires_at=float(row["expires_at"]),
        resolved_at=(
            float(row["resolved_at"]) if row["resolved_at"] is not None else None
        ),
    )
    return value


def _outbox_payload_has_foreign_tenant(value: Any, tenant_id: str) -> bool:
    if isinstance(value, dict):
        return any((key == "tenant_id" and str(item) != tenant_id)
                   or _outbox_payload_has_foreign_tenant(item, tenant_id)
                   for key, item in value.items())
    if isinstance(value, (list, tuple)):
        return any(
            _outbox_payload_has_foreign_tenant(item, tenant_id) for item in value
        )
    return False


WRITE_DECISION_ACTIONS = ("written", "skipped", "superseded", "rejected")
EPISODE_BOUNDARY_REASONS = (
    "conversation_start",
    "time_gap",
    "topic_shift",
    "max_turns",
    "rebuild",
)


def _assert_evidence(memory: Memory) -> None:
    """Refuse an extraction-written relic that cannot point at a turn span.

    Direct writes (fixtures, imports, rollback) keep working: only the caller
    that claims a relic came from a chat turn passes ``require_evidence``.
    """

    reason = evidence_error((memory.meta or {}).get("evidence"))
    if reason is not None:
        raise BadRequest(f"{reason}: memory {memory.id}")


def _meta_object(raw: Any) -> Dict[str, Any]:
    """A memory's ``meta`` decoded as a mapping, or ``{}`` when unreadable."""

    try:
        value = json.loads(raw or "{}")
    except (TypeError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def _meta_tenant(
    meta: Optional[Dict[str, Any]],
    character_tenant: Callable[[str], Optional[str]],
) -> str:
    """The tenant of one memory: character path, explicit meta, default."""

    character_id = (meta or {}).get("character_id")
    if character_id:
        return str(character_tenant(str(character_id)) or "default")
    explicit = (meta or {}).get("tenant_id")
    return str(explicit) if explicit not in (None, "") else "default"


def memory_tenant(
    memory: Memory, character_tenant: Callable[[str], Optional[str]]
) -> str:
    """The tenant of a memory: character path, explicit meta, or ``default``.

    A character path is authoritative: it was written under
    ``meta["character_id"]`` -> ``characters.tenant_id``. A memory with no
    character may carry an explicit ``meta["tenant_id"]``. A row that names
    neither, or whose character is gone, falls back to the same ``default`` the
    write side uses (``auth.current_tenant``), so a dangling row is never
    attributed to a tenant that merely asked for it.

    ``character_tenant`` is the adapter's character lookup. Keeping the rule
    here means the SQL and in-memory adapters cannot drift apart.
    """

    return _meta_tenant(memory.meta, character_tenant)


class _MemoryView(Memory):
    def __getitem__(self, key: str) -> Any:
        return {"pinned": bool(self.meta.get("pinned")), **self.to_dict()}[key]

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Memory) and self.to_dict() == other.to_dict()


def _memory_input(value: Any) -> Memory:
    if isinstance(value, Memory):
        return value
    if not isinstance(value, Mapping):
        raise TypeError("memory must be a Memory or a mapping")
    data = dict(value)
    tenant_id = data.pop("tenant_id", None)
    pinned = data.pop("pinned", None)
    data.setdefault("kind", "fact")
    memory = Memory.from_dict(data)
    if tenant_id not in (None, ""):
        memory.meta["tenant_id"] = str(tenant_id)
    if pinned is not None:
        memory.meta["pinned"] = bool(pinned)
    return memory


def _bulk_bound(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name}: must be a positive integer")
    return value


def _bulk_requested(tenant_id: Any, ids: Any, limit: int) -> List[str]:
    if not isinstance(tenant_id, str) or not tenant_id.strip():
        raise ValueError("tenant_id: must be a non-empty string")
    if isinstance(ids, (str, bytes)) or not isinstance(ids, Iterable):
        raise ValueError("ids: must be a sequence of memory ids")
    raw = list(ids)
    if len(raw) > limit:
        raise ValueError(f"max_ids_per_call: at most {limit} ids per call")
    if not raw or any(not isinstance(i, str) or not i.strip() for i in raw):
        raise ValueError("ids: must be non-empty strings")
    return list(dict.fromkeys(raw))


def _bulk_patch_fields(patch: Any) -> Dict[str, Any]:
    if not isinstance(patch, Mapping):
        raise ValueError("patch: must be a mapping")
    unknown = sorted(set(patch) - {"text", "importance", "pinned"})
    if unknown:
        raise ValueError("patch: unknown fields: " + ", ".join(unknown))
    clean: Dict[str, Any] = {}
    if "text" in patch:
        text = patch["text"]
        if not isinstance(text, str) or not text.strip() or len(text) > MAX_TEXT:
            raise ValueError("patch.text: must be a non-empty bounded string")
        clean["text"] = text
    if "importance" in patch:
        importance = patch["importance"]
        if (isinstance(importance, bool)
                or not isinstance(importance, (int, float))
                or not 0.0 <= float(importance) <= 1.0):
            raise ValueError("patch.importance: must be within [0, 1]")
        clean["importance"] = float(importance)
    if "pinned" in patch:
        if not isinstance(patch["pinned"], bool):
            raise ValueError("patch.pinned: must be a boolean")
        clean["pinned"] = patch["pinned"]
    if not clean:
        raise ValueError("patch: must name text, importance or pinned")
    return clean


def _apply_bulk_patch(memory: Memory, patch: Mapping[str, Any]) -> None:
    for field in ("text", "importance"):
        if field in patch:
            setattr(memory, field, patch[field])
    if "pinned" in patch:
        if patch["pinned"]:
            memory.meta["pinned"] = True
        else:
            memory.meta.pop("pinned", None)


def _bulk_result(
    updated: Sequence[str] = (),
    deleted: Sequence[str] = (),
    not_found: Sequence[str] = (),
) -> Dict[str, Any]:
    return {
        "updated": list(updated), "deleted": list(deleted),
        "not_found": list(not_found),
        "rejected": [{"id": i, "reason": "not_found"} for i in not_found],
    }


def rank_embedding_rows(
    rows: Iterable[Tuple[str, Sequence[float]]], vector: Sequence[float], k: int
) -> List[Dict[str, Any]]:
    """Rank stored vectors against a query by cosine, descending.

    The exact scan is the reference every later index has to agree with, so it
    is one function: the adapters only supply the tenant's rows and the
    ordering/tie-break cannot differ between them. Ties break on the memory id
    so a re-run answers the same order.
    """

    limit = int(k)
    if limit <= 0:
        return []
    query = [float(value) for value in vector]
    scored = [
        {"memory_id": str(memory_id), "score": cosine(query, [float(v) for v in values])}
        for memory_id, values in rows
    ]
    scored.sort(key=lambda row: (-float(row["score"]), row["memory_id"]))
    return scored[:limit]


def _normalize_write_decision(record: Dict[str, Any]) -> Dict[str, Any]:
    """Validate one admission decision before it reaches a durable log.

    A decision is evidence: it must carry an action from the closed set, a
    reason code, and the text it judged. ``scores_json`` is serialized here so
    both adapters store the same bytes.
    """

    if not isinstance(record, dict):
        raise BadRequest("write decision must be an object")
    action = str(record.get("action") or "")
    if action not in WRITE_DECISION_ACTIONS:
        raise BadRequest(f"unknown write decision action: {action!r}")
    reason_code = str(record.get("reason_code") or "").strip()
    if not reason_code:
        raise BadRequest("write decision requires a reason_code")
    text = record.get("text")
    if not isinstance(text, str):
        raise BadRequest("write decision requires text")
    scores = record.get("scores") or {}
    if not isinstance(scores, dict):
        raise BadRequest("write decision scores must be an object")
    created_at = float(record.get("created_at", time.time()))
    return {
        "id": str(record.get("id") or ("wd_" + uuid.uuid4().hex[:16])),
        "tenant_id": str(record.get("tenant_id") or "default"),
        "character_id": record.get("character_id"),
        "branch_id": record.get("branch_id"),
        "memory_id": record.get("memory_id"),
        "conversation_id": record.get("conversation_id"),
        "user_id": record.get("user_id"),
        "action": action,
        "reason_code": reason_code,
        "text": text,
        "scores_json": json.dumps(scores, ensure_ascii=False, sort_keys=True),
        "supersedes": record.get("supersedes"),
        "source_turn": int(record.get("source_turn") or 0),
        "created_at": created_at,
    }


def _normalize_episode(record: Dict[str, Any]) -> Dict[str, Any]:
    """Validate an episode row; ordinals and turn ranges must be sane."""

    if not isinstance(record, dict):
        raise BadRequest("episode must be an object")
    conversation_id = str(record.get("conversation_id") or "").strip()
    if not conversation_id:
        raise BadRequest("episode requires a conversation_id")
    ordinal = int(record.get("ordinal", -1))
    if ordinal < 0:
        raise BadRequest("episode ordinal must be >= 0")
    turn_start = int(record.get("turn_start", -1))
    turn_end = int(record.get("turn_end", -1))
    if turn_start < 0 or turn_end < turn_start:
        raise BadRequest("episode turn range is invalid")
    started_at = float(record.get("started_at", 0.0))
    ended_at = float(record.get("ended_at", 0.0))
    if ended_at < started_at:
        raise BadRequest("episode ends before it starts")
    boundary_reason = str(record.get("boundary_reason") or "")
    if boundary_reason not in EPISODE_BOUNDARY_REASONS:
        raise BadRequest(f"unknown episode boundary: {boundary_reason!r}")
    meta = record.get("meta") or {}
    if not isinstance(meta, dict):
        raise BadRequest("episode meta must be an object")
    return {
        "id": str(record.get("id") or ("ep_" + uuid.uuid4().hex[:16])),
        "tenant_id": str(record.get("tenant_id") or "default"),
        "conversation_id": conversation_id,
        "character_id": record.get("character_id"),
        "branch_id": str(record.get("branch_id") or "main"),
        "ordinal": ordinal,
        "started_at": started_at,
        "ended_at": ended_at,
        "turn_start": turn_start,
        "turn_end": turn_end,
        "boundary_reason": boundary_reason,
        "meta": json.dumps(meta, ensure_ascii=False, sort_keys=True),
    }


def _normalize_outbox_event(event: Dict[str, Any]) -> Dict[str, Any]:
    """Validate an envelope and stamp the fields the bus owns."""

    payload = event.get("payload") if isinstance(event, dict) else None
    if not isinstance(payload, dict):
        raise BadRequest("outbox payload must be an object")
    if not str(event.get("type") or "").strip():
        raise BadRequest("outbox event requires a type")
    user_id = payload.get("user_id")
    if not isinstance(user_id, str) or not user_id:
        raise BadRequest("outbox payload must carry user_id")
    tenant_id = str(event.get("tenant_id") or "").strip() or OUTBOX_DEFAULT_TENANT
    if _outbox_payload_has_foreign_tenant(payload, tenant_id):
        raise BadRequest("outbox payload carries another tenant's id")
    try:
        json.dumps(payload, ensure_ascii=False)
    except (TypeError, ValueError):
        raise BadRequest("outbox payload must be JSON serialisable")
    occurred_at = float(event.get("occurred_at") or time.time())
    return {
        "id": str(event.get("id") or ("obx_" + uuid.uuid4().hex[:16])),
        "type": str(event["type"]).strip(),
        "version": int(event.get("version", 1)),
        "tenant_id": tenant_id,
        "occurred_at": occurred_at,
        "trace_id": str(event.get("trace_id") or ""),
        "causation_id": str(event.get("causation_id") or ""),
        "payload": copy.deepcopy(payload),
        "attempts": 0,
        "available_at": occurred_at,
        "locked_by": None,
        "locked_at": None,
        "lease_expires_at": None,
        "published_at": None,
        "last_error": None,
    }


#: The tenant storage stamps on an envelope that names none, and the tenant a
#: query without ``tenant_id`` reads. The outbox column default and the query
#: rule must be the same value; ``all_tenants`` is the only read that escapes it.
OUTBOX_DEFAULT_TENANT = "default"

#: The default budget for dead-lettering an outbox row in readiness reporting.
#: It is the outbox dispatcher's default (``lares/outbox.py:DEFAULT_MAX_ATTEMPTS``,
#: 5), not the webhook worker's (3): the dispatcher is what claims outbox rows.
#: A deployment that runs ``lares outbox --max-attempts N`` passes the same N as
#: ``max_attempts`` (``/ready`` reads ``LARES_OUTBOX_MAX_ATTEMPTS``, default 5),
#: so the two cannot disagree about which rows are stranded.
OUTBOX_DEAD_LETTER_ATTEMPTS = 5


def _outbox_tenant(tenant_id: Any) -> str:
    """The one tenant sentinel storage and every query agree on.

    An envelope that names no tenant is stored as ``OUTBOX_DEFAULT_TENANT`` (the
    column default). A query that omits the tenant therefore means that same
    tenant, never "every tenant": the old ``None``-as-wildcard rule let an
    unscoped claim pick up tenants ``a`` and ``b`` even though storage had
    stamped their rows differently. All-tenant inspection is an explicit,
    read-only opt-in on ``list_outbox_events``.
    """

    if tenant_id is None:
        return OUTBOX_DEFAULT_TENANT
    value = str(tenant_id).strip()
    if not value:
        raise BadRequest("outbox tenant_id must be a non-empty string")
    return value


def _outbox_list_tenant(tenant_id: Any, all_tenants: bool) -> Optional[str]:
    """The list filter: one tenant, or ``None`` only when asked for explicitly."""

    if all_tenants:
        if tenant_id is not None and str(tenant_id).strip():
            raise BadRequest(
                "outbox all_tenants cannot be combined with tenant_id"
            )
        return None
    return _outbox_tenant(tenant_id)


def _outbox_event_type(event_type: Any) -> Optional[str]:
    if event_type is None:
        return None
    value = str(event_type).strip()
    if not value:
        raise BadRequest("outbox event type must be a non-empty string")
    return value


def _outbox_since(since: Any) -> Optional[float]:
    if since is None:
        return None
    try:
        value = float(since)
    except (TypeError, ValueError):
        raise BadRequest("outbox since must be a timestamp")
    if not math.isfinite(value):
        raise BadRequest("outbox since must be a finite timestamp")
    return value


def _identified(record: Dict[str, Any], prefix: str) -> Dict[str, Any]:
    value = copy.deepcopy(record)
    value.setdefault("id", prefix + uuid.uuid4().hex[:16])
    value.setdefault("created_at", time.time())
    return value


def _conversation_record(payload: Dict[str, Any]) -> Dict[str, Any]:
    character_id = str(payload.get("character_id") or "")
    if not character_id:
        raise ValueError("character_id must be a non-empty string")
    return {
        "id": str(payload.get("id") or "conv_" + uuid.uuid4().hex[:12]),
        "character_id": character_id,
        "user_id": str(payload.get("user_id") or "user"),
        "branch_id": str(payload.get("branch_id") or "main"),
        "parent_id": payload.get("parent_id"),
        "turn": int(payload.get("turn") or 0),
        "created_at": float(payload.get("created_at") or time.time()),
        "tenant_id": str(payload.get("tenant_id") or "default"),
        "persona_version_id": payload.get("persona_version_id"),
    }


def _persona_version_record(
    character_id: str,
    spec: Dict[str, Any],
    *,
    semver: str,
    created_by: str,
    notes: str,
) -> Dict[str, Any]:
    rule_policy = spec.get("canon_policy")
    rule_inputs: Dict[str, Any] = {
        "canon": spec.get("canon", []),
        "canon_rules": spec.get("canon_rules", {}),
    }
    if rule_policy:
        rule_inputs["canon_policy"] = rule_policy
    return {
        "id": "pv_" + uuid.uuid4().hex[:16],
        "character_id": character_id,
        "semver": semver,
        "spec_hash": canonical_spec_hash(spec),
        "spec": copy.deepcopy(spec),
        "spec_json": canonical_spec_json(spec),
        "rules_hash": canonical_spec_hash(rule_inputs),
        "created_at": time.time(),
        "created_by": created_by,
        "notes": notes,
    }


_PERSONA_FIELDS = (
    "id", "character_id", "semver", "spec_hash", "spec_json", "rules_hash",
    "created_at", "created_by", "notes",
)


class _PersonaVersionStore:
    """The contract both adapters share; subclasses supply four row operations."""

    def _persona_get(self, version_id: str) -> Optional[Dict[str, Any]]:
        raise NotImplementedError

    def _persona_rows(self, character_id: str) -> List[Dict[str, Any]]:
        raise NotImplementedError

    def _persona_find(
        self, character_id: str, spec_hash: str
    ) -> Optional[Dict[str, Any]]:
        raise NotImplementedError

    def _persona_insert(self, record: Dict[str, Any]) -> None:
        raise NotImplementedError

    def _validated_persona_pin(
        self, conversation: Dict[str, Any], pin: Any
    ) -> Optional[str]:
        """A supplied pin must name a version this character actually has."""

        if not pin:
            return None
        row = self._persona_get(str(pin))
        if row is None or row["character_id"] != conversation["character_id"]:
            raise PersonaVersionNotFound(str(pin))
        return str(pin)

    def _resolve_conversation_pin(
        self, conversation: Dict[str, Any]
    ) -> Optional[str]:
        """Keep an existing pin; a supplied or new one must be a real version."""

        character_id = str(conversation.get("character_id") or "")
        if not character_id:
            raise ValueError("character_id must be a non-empty string")
        supplied = self._validated_persona_pin(
            conversation, conversation.get("persona_version_id")
        )
        if supplied is not None:
            return supplied
        stored = self._stored_conversation_pin(
            conversation["id"], conversation.get("tenant_id")
        )
        if stored:
            return str(stored)
        versions = self.list_persona_versions(character_id)
        return versions[-1]["id"] if versions else None


    def create_conversation(
        self, payload: Dict[str, Any]
    ) -> Optional[Dict[str, Any]]:
        conversation = _conversation_record(payload)
        self.save_conversation(conversation)
        return self.get_conversation(
            conversation["id"], tenant_id=conversation["tenant_id"]
        )

    def save_persona_version(
        self, *, character_id: str, spec: Dict[str, Any],
        created_by: str = "system", notes: str = "",
        semver: Optional[str] = None,
    ) -> Dict[str, Any]:
        character_id = str(character_id or "")
        if not character_id or not isinstance(spec, dict):
            raise ValueError("character_id must be set, spec an object")
        if str(notes or "").startswith("rollback:"):
            raise ValueError("stored notes cannot use the reserved 'rollback:' prefix")
        existing = self._persona_find(character_id, canonical_spec_hash(spec))
        if existing is not None:
            return existing
        rows = self._persona_rows(character_id)
        semver = semver or next_persona_semver(
            (row["semver"] for row in rows),
            previous=latest_persona_spec(rows), spec=spec,
        )
        record = _persona_version_record(
            character_id,
            spec,
            semver=semver,
            created_by=created_by,
            notes=notes,
        )
        self._persona_insert(record)
        stored = self._persona_find(character_id, record["spec_hash"])
        if stored is None:
            raise RuntimeError("persona version insert was ignored without a row")
        return stored

    def get_persona_version(self, version_id: str) -> Dict[str, Any]:
        row = self._persona_get(version_id)
        if row is None:
            raise PersonaVersionNotFound(version_id)
        return row

    def list_persona_versions(self, character_id: str) -> List[Dict[str, Any]]:
        return sorted(self._persona_rows(character_id),
                      key=lambda row: (row["created_at"], row["id"]))

    def _lock_persona_character(self, character_id: str) -> None:
        """Serialise reviewed patch applies per character in this adapter."""

        return None

    def _patch_preview(
        self, character_id: str, base_version_id: str, patch: Any
    ) -> Dict[str, Any]:
        character_id = str(character_id or "")
        if not character_id:
            raise ValueError("character_id must be a non-empty string")
        base = self.get_persona_version(str(base_version_id or ""))
        if base["character_id"] != character_id:
            raise PersonaVersionNotFound(str(base_version_id))
        rows = self.list_persona_versions(character_id)
        if not rows or rows[-1]["id"] != base["id"]:
            raise PersonaPatchConflict(
                "base persona version is no longer current; preview again"
            )
        clean = normalize_persona_patch(patch)
        candidate = merge_persona_spec(base["spec"], clean)
        spec_hash = canonical_spec_hash(candidate)
        existing = None
        for row in rows:
            if row["spec_hash"] == spec_hash and not str(
                row.get("notes") or ""
            ).startswith("rollback:"):
                existing = row
                break
        semver = (
            existing["semver"] if existing is not None
            else next_persona_semver(
                (row["semver"] for row in rows),
                previous=latest_persona_spec(rows), spec=candidate,
            )
        )
        reviewed = persona_patch_review_hash(
            character_id, base["id"], base["spec_hash"], clean, spec_hash
        )
        return {
            "character_id": character_id,
            "base_version_id": base["id"],
            "base_spec_hash": base["spec_hash"],
            "patch": clean,
            "spec": candidate,
            "spec_hash": spec_hash,
            "changes": patch_changes(base["spec"], candidate),
            "semver": semver,
            "existing_version_id": existing["id"] if existing is not None else None,
            "reviewed_hash": reviewed,
        }

    def preview_persona_patch(
        self, character_id: str, base_version_id: str, patch: Any
    ) -> Dict[str, Any]:
        """Read-only preview of a patch, bound to a reviewable hash (#28)."""

        return self._patch_preview(character_id, base_version_id, patch)

    def apply_persona_patch(
        self, character_id: str, base_version_id: str, patch: Any, *,
        reviewed_hash: str, created_by: str = "system", notes: str = "",
    ) -> Dict[str, Any]:
        """Apply only the exact patch a reviewer previewed (#28)."""

        if not isinstance(reviewed_hash, str) or not reviewed_hash.strip():
            raise PersonaPatchConflict("reviewed_hash is required")
        with self.transaction():
            self._lock_persona_character(str(character_id or ""))
            preview = self._patch_preview(character_id, base_version_id, patch)
            if preview["reviewed_hash"] != reviewed_hash.strip():
                raise PersonaPatchConflict(
                    "patch does not match the reviewed preview; preview again"
                )
            if preview["existing_version_id"] is not None:
                return self.get_persona_version(preview["existing_version_id"])
            return self.save_persona_version(
                character_id=preview["character_id"],
                spec=preview["spec"],
                semver=preview["semver"],
                created_by=created_by,
                notes=notes,
            )


_PERSONA_EXPERIMENT_FIELDS = (
    "id", "character_id", "name", "definition_hash", "definition_json",
    "created_at", "created_by",
)
_PERSONA_EXPOSURE_FIELDS = (
    "id", "experiment_id", "conversation_id", "arm",
    "persona_version_id", "algorithm", "experiment_hash", "created_at",
)


def _persona_experiment_record(
    character_id: str, experiment: Any, created_by: str
) -> Dict[str, Any]:
    definition = {
        "name": experiment.name,
        "salt": experiment.salt,
        "arms": [
            {"name": a.name, "persona_version_id": a.persona_version_id,
             "weight": a.weight}
            for a in experiment.arms
        ],
    }
    return {
        "id": "pex_" + uuid.uuid4().hex[:16],
        "character_id": character_id, "name": experiment.name,
        "definition_hash": experiment.definition_hash,
        "definition": definition,
        "definition_json": json.dumps(
            definition, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ),
        "created_at": time.time(), "created_by": str(created_by or "system"),
    }


class _PersonaExperimentStore:
    """Immutable experiment definitions shared by both adapters (#28)."""

    def lock_persona_experiment(self, character_id: str, name: str) -> None:
        """Serialise experiment definition creation per character and name.

        The in-memory adapter is thread-unsafe and SQLite writes under BEGIN
        IMMEDIATE; Postgres runs concurrent connections, so it overrides this
        with a transaction-scoped advisory lock.
        """
        return None

    def _experiment_rows(self, character_id: str) -> List[Dict[str, Any]]:
        raise NotImplementedError
    def _experiment_find(
        self, character_id: str, name: str
    ) -> Optional[Dict[str, Any]]:
        raise NotImplementedError
    def _experiment_insert(self, record: Dict[str, Any]) -> None:
        raise NotImplementedError
    def save_persona_experiment(
        self, *, character_id: str, payload: Mapping[str, Any],
        created_by: str = "system",
    ) -> Dict[str, Any]:
        character_id = str(character_id or "")
        if not character_id:
            raise ValueError("character_id must be a non-empty string")
        experiment = parse_experiment(payload)
        for arm in experiment.arms:
            version = self.get_persona_version(arm.persona_version_id)
            if version["character_id"] != character_id:
                raise PersonaVersionNotFound(arm.persona_version_id)
        existing = self._experiment_find(character_id, experiment.name)
        if existing is not None:
            if existing["definition_hash"] != experiment.definition_hash:
                raise PersonaExperimentConflict(experiment.name)
            return existing
        record = _persona_experiment_record(
            character_id, experiment, created_by
        )
        self._experiment_insert(record)
        stored = self._experiment_find(character_id, experiment.name)
        if stored is None:
            raise RuntimeError("persona experiment insert was ignored without a row")
        if stored["definition_hash"] != experiment.definition_hash:
            raise PersonaExperimentConflict(experiment.name)
        return stored
    def get_persona_experiment(
        self, character_id: str, name: str
    ) -> Dict[str, Any]:
        row = self._experiment_find(str(character_id or ""), str(name or ""))
        if row is None:
            raise PersonaExperimentNotFound(str(name))
        return row
    def list_persona_experiments(self, character_id: str) -> List[Dict[str, Any]]:
        return sorted(
            self._experiment_rows(str(character_id or "")),
            key=lambda row: (row["created_at"], row["id"]),
        )
    def _exposure_find(
        self, experiment_id: str, conversation_id: str
    ) -> Optional[Dict[str, Any]]:
        raise NotImplementedError
    def _exposure_rows(self, experiment_id: str) -> List[Dict[str, Any]]:
        raise NotImplementedError
    def _exposure_insert(self, record: Dict[str, Any]) -> None:
        raise NotImplementedError
    def record_persona_exposure(
        self, *, character_id: str, name: str, conversation_id: str,
        tenant_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        experiment_row = self.get_persona_experiment(character_id, name)
        experiment = parse_experiment(experiment_row["definition"])
        if experiment.definition_hash != experiment_row["definition_hash"]:
            raise PersonaExposureConflict(experiment_row["name"])
        conversation = self.get_conversation(
            str(conversation_id or ""), tenant_id=tenant_id
        )
        if (
            conversation is None
            or conversation["character_id"] != experiment_row["character_id"]
        ):
            raise BadRequest(
                "conversation not found for this character and tenant"
            )
        stored = self._exposure_find(
            experiment_row["id"], conversation["id"]
        )
        if stored is None:
            assignment = assignment_record(experiment, conversation["id"])
            record = {
                "id": "pxp_" + uuid.uuid4().hex[:16],
                "experiment_id": experiment_row["id"],
                "conversation_id": conversation["id"],
                "arm": assignment["arm"],
                "persona_version_id": assignment["persona_version_id"],
                "algorithm": assignment["algorithm"],
                "experiment_hash": assignment["experiment_hash"],
                "created_at": time.time(),
            }
            self._exposure_insert(record)
            stored = self._exposure_find(
                experiment_row["id"], conversation["id"]
            )
        if stored is None:
            raise RuntimeError("persona exposure insert was ignored without a row")
        expected = assignment_record(experiment, stored["conversation_id"])
        if (
            stored["algorithm"], stored["experiment_hash"],
            stored["arm"], stored["persona_version_id"],
        ) != (
            expected["algorithm"], expected["experiment_hash"],
            expected["arm"], expected["persona_version_id"],
        ):
            raise PersonaExposureConflict(experiment_row["name"])
        return stored
    def get_persona_exposure(
        self, experiment_id: str, conversation_id: str
    ) -> Optional[Dict[str, Any]]:
        return self._exposure_find(
            str(experiment_id or ""), str(conversation_id or "")
        )
    def list_persona_exposures(self, experiment_id: str) -> List[Dict[str, Any]]:
        return sorted(
            self._exposure_rows(str(experiment_id or "")),
            key=lambda row: (row["created_at"], row["id"]),
        )


# P27a (#30): the four visibility levels a world fact may carry. Only
# ``public`` is free: ``faction``, ``private`` and ``secret`` all need an
# explicit knowledge edge, because there is no faction-membership table yet
# and a level nobody enforces is a level that leaks.
WORLD_VISIBILITIES = ("public", "faction", "private", "secret")


def _epoch_or_none(value: Any, field: str) -> Optional[float]:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        raise BadRequest(f"{field} must be epoch seconds or null") from None


def _fact_known(fact: Dict[str, Any], known: bool, as_of: float) -> bool:
    """The one visibility/timeline rule both adapters share (#30)."""

    start, end = fact.get("valid_from"), fact.get("valid_to")
    if (start is not None and float(start) > as_of) or (
        end is not None and float(end) <= as_of
    ):
        return False
    return fact["visibility"] == "public" or known


def _world_row(world: Dict[str, Any]) -> Dict[str, Any]:
    tenant_id = str(world.get("tenant_id") or "").strip()
    name = str(world.get("name") or "").strip()
    if not tenant_id or not name:
        raise BadRequest("a world needs a tenant_id and a name")
    return {
        "id": world.get("id") or ("wld_" + uuid.uuid4().hex[:16]),
        "tenant_id": tenant_id,
        "name": name,
    }


def _world_fact_row(fact: Dict[str, Any]) -> Dict[str, Any]:
    world_id = str(fact.get("world_id") or "")
    text = str(fact.get("fact") or "").strip()
    visibility = str(fact.get("visibility") or "")
    if not world_id or not text:
        raise BadRequest("a fact needs a world_id and text")
    if visibility not in WORLD_VISIBILITIES:
        raise BadRequest("visibility must be one of " + ", ".join(WORLD_VISIBILITIES))
    valid_from = _epoch_or_none(fact.get("valid_from"), "valid_from")
    valid_to = _epoch_or_none(fact.get("valid_to"), "valid_to")
    if valid_from is not None and valid_to is not None and valid_from > valid_to:
        # #30 review: an inverted window would be stored and then never match
        # the ``valid_from <= now < valid_to`` predicate, which is a silent
        # hole. Refuse it at write time instead.
        raise BadRequest("valid_from must not be after valid_to")
    return {
        "id": fact.get("id") or ("wfact_" + uuid.uuid4().hex[:16]),
        "world_id": world_id, "fact": text, "visibility": visibility,
        "valid_from": valid_from, "valid_to": valid_to,
    }


def _knowledge_row(knowledge: Dict[str, Any]) -> Dict[str, Any]:
    character_id = str(knowledge.get("character_id") or "")
    fact_id = str(knowledge.get("fact_id") or "")
    source = str(knowledge.get("source") or "").strip()
    if not character_id or not fact_id or not source:
        raise BadRequest("knowledge needs a character_id, fact_id and source")
    return {"character_id": character_id, "fact_id": fact_id,
            "knows": bool(knowledge.get("knows")), "source": source}


def _timeline_order(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    rows.sort(key=lambda row: (
        row.get("valid_from") is not None, row.get("valid_from") or 0.0, row["id"]))
    return rows


RELATIONSHIP_DIMENSIONS = ("trust", "intimacy", "tension")
RELATIONSHIP_NEUTRAL = 0.0
RELATIONSHIP_HALF_LIFE = 604800.0
RELATIONSHIP_EVENT_TYPES = frozenset(
    {"promise_kept", "promise_broken", "vulnerability", "conflict", "repair",
     "boundary_violation", "milestone"}
)
#: Recorded by an explicit, confirmed reset; never accepted by ``apply_event``.
RELATIONSHIP_RESET_EVENT = "reset"


class RelationshipAuditError(RuntimeError):
    """The reset audit callback failed, so the reset transaction was rolled back."""



def _relationship_bound(value: Any) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("relationship dimensions must be finite")
    return min(1.0, max(RELATIONSHIP_NEUTRAL, number))


def _relationship_record(payload: Dict[str, Any]) -> Dict[str, Any]:
    record = {
        "character_id": str(payload["character_id"]),
        "user_id": str(payload["user_id"]),
        "affinity": float(payload.get("affinity") or 0.0),
        "level": int(payload.get("level") or 0),
        "interactions": int(payload.get("interactions") or 0),
        "last_interaction_at": payload.get("last_interaction_at"),
        "updated_at": float(payload.get("updated_at") or 0.0),
    }
    for dimension in RELATIONSHIP_DIMENSIONS:
        record[dimension] = _relationship_bound(payload.get(dimension) or 0.0)
    return record


class _RelationshipStore:
    """The three-dimension state machine shared by the durable adapters."""

    def _relationship_event_rows(
        self, character_id: str, user_id: str
    ) -> List[Dict[str, Any]]:
        raise NotImplementedError

    def _relationship_event_seen(
        self, character_id: str, user_id: str, source_turn: int,
        conversation_id: Optional[str] = None,
    ) -> bool:
        raise NotImplementedError

    def _insert_relationship_event(self, event: Dict[str, Any]) -> None:
        raise NotImplementedError

    def _lock_relationship(self, character_id: str, user_id: str) -> None:
        """Serialise concurrent applies; ``BEGIN IMMEDIATE`` covers SQLite."""

    def _lock_existing_relationship(
        self, character_id: str, user_id: str
    ) -> Optional[Dict[str, Any]]:
        """Lock only an existing row; Postgres overrides to avoid upserting."""

        self._lock_relationship(character_id, user_id)
        return self.get_relationship(character_id, user_id)

    def reset_relationship(
        self,
        character_id: str,
        user_id: str,
        *,
        confirmed: bool = False,
        actor: str = "system",
        reason: str = "",
        now: Optional[float] = None,
        audit: Optional[Callable[[Dict[str, Any]], Optional[str]]] = None,
    ) -> Optional[Dict[str, Any]]:
        """Reset one relationship to neutral and append an auditable event.

        Requires ``confirmed is True`` plus a non-empty actor and reason, and
        returns ``None`` without writing when no relationship exists. The
        state write, the reset event and any ``audit`` decision share one
        locked transaction; ``audit`` receives the reset result and must
        return a decision id or ``None``, which raises
        :class:`RelationshipAuditError` and rolls the reset back. Existing
        events remain append-only, and their delta is the negative of the
        stored state so replaying the log lands back at neutral.
        """

        if confirmed is not True:
            raise ValueError("relationship reset requires explicit confirmation")
        clean_actor = str(actor or "").strip()
        clean_reason = str(reason or "").strip()
        if not clean_actor:
            raise ValueError("relationship reset requires an actor")
        if not clean_reason:
            raise ValueError("relationship reset requires a reason")
        stamp = time.time() if now is None else float(now)
        if not math.isfinite(stamp):
            raise ValueError("relationship reset time must be finite")
        event_id = "rev_" + uuid.uuid4().hex[:16]
        with self.transaction():
            current = self._lock_existing_relationship(character_id, user_id)
            if current is None:
                return None
            previous = copy.deepcopy(current)
            delta = {
                dimension: -float(current.get(dimension) or 0.0)
                for dimension in RELATIONSHIP_DIMENSIONS
            }
            reset = _relationship_record(
                {
                    "character_id": character_id,
                    "user_id": user_id,
                    "updated_at": stamp,
                }
            )
            self.save_relationship(reset)
            self._insert_relationship_event(
                {
                    "id": event_id,
                    "character_id": character_id,
                    "user_id": user_id,
                    "type": RELATIONSHIP_RESET_EVENT,
                    "delta_json": json.dumps(
                        delta, sort_keys=True, separators=(",", ":")
                    ),
                    "source_turn": 0,
                    "conversation_id": None,
                    "created_at": stamp,
                }
            )
            result = {
                "state": copy.deepcopy(reset),
                "previous": previous,
                "delta": delta,
                "event_id": event_id,
                "actor": clean_actor,
                "reason": clean_reason,
                "reset_at": stamp,
            }
            if audit is not None:
                decision_id = audit(result)
                if not isinstance(decision_id, str) or not decision_id.strip():
                    raise RelationshipAuditError(
                        "relationship reset could not be audited"
                    )
                result["decision_id"] = decision_id
        return result

    def apply_event(
        self,
        character_id: str,
        user_id: str,
        type: str,
        delta: Dict[str, Any],
        source_turn: int,
        conversation_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        if type not in RELATIONSHIP_EVENT_TYPES:
            raise ValueError(f"unknown relationship event type: {type}")
        turn = int(source_turn)
        with self.transaction():
            self._lock_relationship(character_id, user_id)
            if self._relationship_event_seen(
                character_id, user_id, turn, conversation_id
            ):
                state = self.get_relationship(character_id, user_id)
                return copy.deepcopy(state) if state else _relationship_record(
                    {"character_id": character_id, "user_id": user_id}
                )
            state = self.get_relationship(character_id, user_id) or _relationship_record(
                {"character_id": character_id, "user_id": user_id}
            )
            for dimension in RELATIONSHIP_DIMENSIONS:
                state[dimension] = _relationship_bound(
                    state[dimension] + float(delta.get(dimension) or 0.0)
                )
            # #777: the column exists so a reader can tell when the state last
            # moved. Every writer has to stamp it, or a probe that seeds an old
            # value sees the row frozen while trust and interactions advance.
            now = time.time()
            state["updated_at"] = now
            self.save_relationship(state)
            self._insert_relationship_event(
                {
                    "id": "rev_" + uuid.uuid4().hex[:16],
                    "character_id": character_id,
                    "user_id": user_id,
                    "type": type,
                    "delta_json": json.dumps(
                        delta, sort_keys=True, separators=(",", ":")
                    ),
                    "source_turn": turn,
                    "conversation_id": conversation_id,
                    "created_at": now,
                }
            )
        return copy.deepcopy(state)

    def apply_transition(
        self, character_id: str, user_id: str, event_type: str,
        source_turn: int, conversation_id: Optional[str] = None, *,
        now: Optional[float] = None,
    ) -> Tuple[Any, Dict[str, Any]]:
        """Plan and apply one transition under the same relationship lock."""
        turn = int(source_turn)
        stamp = time.time() if now is None else float(now)
        with self.transaction():
            self._lock_relationship(character_id, user_id)
            state = self.get_relationship(character_id, user_id) or _relationship_record(
                {"character_id": character_id, "user_id": user_id})
            transition = plan_transition(
                event_type, state,
                self.list_relationship_events(character_id, user_id),
                now=stamp, source_turn=turn, conversation_id=conversation_id,
            )
            if not transition.applied:
                return transition, copy.deepcopy(state)
            for dimension in RELATIONSHIP_DIMENSIONS:
                state[dimension] = _relationship_bound(
                    state[dimension] + float(transition.delta.get(dimension) or 0.0)
                )
            state["updated_at"] = stamp
            self.save_relationship(state)
            self._insert_relationship_event({
                "id": "rev_" + uuid.uuid4().hex[:16],
                "character_id": character_id, "user_id": user_id,
                "type": event_type,
                "delta_json": json.dumps(transition.delta, sort_keys=True, separators=(",", ":")),
                "source_turn": turn, "conversation_id": conversation_id,
                "created_at": stamp,
            })
        return transition, copy.deepcopy(state)

    def list_relationship_events(
        self, character_id: str, user_id: str
    ) -> List[Dict[str, Any]]:
        rows = self._relationship_event_rows(character_id, user_id)
        return sorted(rows, key=lambda row: (row["created_at"], row["id"]))

    def diff_persona_versions(
        self, old_id: str, new_id: str
    ) -> List[Tuple[str, Any, Any]]:
        old = self.get_persona_version(old_id)["spec"]
        new = self.get_persona_version(new_id)["spec"]
        left = old if isinstance(old, dict) else {"": old}
        right = new if isinstance(new, dict) else {"": new}
        return [(key, left.get(key), right.get(key))
                for key in sorted(set(left) | set(right))
                if left.get(key) != right.get(key)]

    def rollback_persona_version(
        self, character_id: str, version_id: str, *,
        created_by: str = "system", notes: str = "",
    ) -> Dict[str, Any]:
        target = self.get_persona_version(version_id)
        if target["character_id"] != character_id:
            raise PersonaVersionNotFound(version_id)
        rows = self._persona_rows(character_id)
        semver = next_persona_semver(
            (row["semver"] for row in rows),
            previous=latest_persona_spec(rows), spec=target["spec"],
        )
        record = _persona_version_record(
            character_id, target["spec"], semver=semver,
            created_by=created_by,
            notes="rollback:" + version_id + (":" + notes if notes else ""),
        )
        self._persona_insert(record)
        return self.get_persona_version(record["id"])

    def decayed_relationship(
        self, character_id: str, user_id: str, now: float,
        half_life: float = RELATIONSHIP_HALF_LIFE,
    ) -> Dict[str, Any]:
        if float(half_life) <= 0.0:
            raise ValueError("half_life must be positive")
        state = self.get_relationship(character_id, user_id) or _relationship_record(
            {"character_id": character_id, "user_id": user_id}
        )
        elapsed = max(0.0, float(now) - float(state.get("updated_at") or 0.0))
        factor = 0.5 ** (elapsed / float(half_life))
        decayed = copy.deepcopy(state)
        for dimension in RELATIONSHIP_DIMENSIONS:
            decayed[dimension] = _relationship_bound(state[dimension] * factor)
        return decayed


def _validate_webhook_url(url: str) -> str:
    parsed = urlsplit(url or "")
    if parsed.scheme != "https":
        raise BadRequest("webhook endpoint URL must be https")
    if not parsed.hostname:
        raise BadRequest("webhook endpoint URL must have a host")
    if parsed.username or parsed.password:
        raise BadRequest("webhook endpoint URL must not embed credentials")
    return url


def _normalize_webhook_events(events: Any) -> List[str]:
    if isinstance(events, str):
        try:
            events = json.loads(events)
        except ValueError:
            raise BadRequest("webhook events must be a JSON list")
    if not isinstance(events, (list, tuple)) or not events:
        raise BadRequest("webhook endpoint needs at least one event subscription")
    normalized: List[str] = []
    for event in events:
        if not isinstance(event, str) or not event.strip():
            raise BadRequest("webhook event subscriptions must be strings")
        normalized.append(event.strip())
    return normalized


def _public_webhook_endpoint(endpoint: Dict[str, Any]) -> Dict[str, Any]:
    value = copy.deepcopy(endpoint)
    value.pop("secret", None)
    return value


def _webhook_delivery_status(status: str) -> str:
    if status not in ("pending", "delivered", "dead_letter"):
        raise BadRequest(f"unknown webhook delivery status {status!r}")
    return status


def _event_from_row(row: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if row is None:
        return None
    payload = row["payload"]
    if isinstance(payload, str):
        try:
            payload = json.loads(payload)
        except ValueError:
            payload = {}
    return {
        "id": row["id"],
        "session_id": row["session_id"],
        "type": row["type"],
        "payload": payload or {},
        "created_at": row["created_at"],
    }


def _webhook_endpoint_from_row(
    row: Dict[str, Any], *, include_secret: bool
) -> Dict[str, Any]:
    events = row["events"]
    if isinstance(events, str):
        try:
            events = json.loads(events)
        except ValueError:
            events = []
    value = {
        "id": row["id"],
        "tenant_id": row["tenant_id"],
        "url": row["url"],
        "secret_hash": row["secret_hash"],
        "events": list(events or []),
        "active": bool(row["active"]),
        "created_at": row["created_at"],
    }
    if include_secret:
        value["secret"] = row["secret"]
    return value


def _webhook_delivery_from_row(row: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "id": row["id"],
        "endpoint_id": row["endpoint_id"],
        "event_id": row["event_id"],
        "idempotency_key": row["idempotency_key"],
        "attempt": int(row["attempt"]),
        "status": row["status"],
        "response_code": row["response_code"],
        "response_snippet": row["response_snippet"] or "",
        "next_attempt_at": row["next_attempt_at"],
        "created_at": row["created_at"],
        "delivered_at": row["delivered_at"],
        "replay_count": int(row["replay_count"] or 0),
    }


def _normalize_usage_record(record: Dict[str, Any]) -> Dict[str, Any]:
    """Validate and stamp one ledger row.

    Token and cost counters are clamped at zero rather than trusted: a provider
    that reports a negative usage field must not turn into a credit.
    """

    provider = str(record.get("provider") or "").strip()
    model = str(record.get("model") or "").strip()
    price_version = str(record.get("price_version") or "").strip()
    if not provider or not model or not price_version:
        raise BadRequest("usage record requires provider, model, and price_version")
    status = str(record.get("status") or "ok")
    if status not in ("ok", "error", "rejected"):
        raise BadRequest("usage record status must be ok, error, or rejected")
    value = copy.deepcopy(record)
    value.setdefault("id", "use_" + uuid.uuid4().hex[:16])
    value.setdefault("created_at", time.time())
    value.setdefault("tenant_id", "default")
    for field in (
        "attempt",
        "prompt_tokens",
        "completion_tokens",
        "cached_tokens",
        "reasoning_tokens",
        "cost_micros",
        "latency_ms",
    ):
        try:
            value[field] = max(0, int(value.get(field) or 0))
        except (TypeError, ValueError):
            raise BadRequest(f"usage record {field} must be an integer")
    value["attempt"] = max(1, value["attempt"])
    value["estimated"] = 1 if value.get("estimated") else 0
    currency = str(value.get("currency") or "usd").strip().lower()
    if not re.match(r"^[a-z]{3}$", currency):
        raise BadRequest("usage record currency must be a three-letter ISO code")
    value["currency"] = currency
    if status in ("error", "rejected"):
        value["cost_micros"] = 0
    for field in (
        "user_id",
        "character_id",
        "conversation_id",
        "turn_id",
        "trace_id",
        "error_class",
    ):
        raw = value.get(field)
        value[field] = str(raw) if raw not in (None, "") else None
    value["status"] = status
    return value


_USAGE_GROUP_BY = frozenset(
    {"model", "provider", "day", "month", "status", "character"}
)
_USAGE_GROUP_BY_HELP = "model, provider, day, month, status, or character"


def _usage_totals(
    records: Sequence[Dict[str, Any]], group_by: str
) -> List[Dict[str, Any]]:
    key_name = str(group_by or "model")
    if key_name not in _USAGE_GROUP_BY:
        raise BadRequest("usage group_by must be " + _USAGE_GROUP_BY_HELP)
    totals: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for record in records:
        if key_name == "day":
            key = time.strftime(
                "%Y-%m-%d", time.gmtime(float(record.get("created_at", 0.0)))
            )
        elif key_name == "month":
            key = time.strftime(
                "%Y-%m", time.gmtime(float(record.get("created_at", 0.0)))
            )
        elif key_name == "character":
            key = str(record.get("character_id") or "unknown")
        else:
            key = str(record.get(key_name) or "unknown")
        # Currency is part of the key: adding 1 USD to 2 GBP is not 3 of
        # anything, so a bucket always holds exactly one currency.
        currency = str(record.get("currency") or "usd")
        bucket = totals.setdefault(
            (key, currency),
            {
                "group": key,
                "currency": currency,
                "records": 0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "cached_tokens": 0,
                "reasoning_tokens": 0,
                "cost_micros": 0,
                "estimated_records": 0,
                "estimated_cost_micros": 0,
                "error_records": 0,
                "unbilled_records": 0,
            },
        )
        bucket["records"] += 1
        for field in (
            "prompt_tokens",
            "completion_tokens",
            "cached_tokens",
            "reasoning_tokens",
            "cost_micros",
        ):
            bucket[field] += int(record.get(field) or 0)
        if record.get("estimated"):
            bucket["estimated_records"] += 1
            bucket["estimated_cost_micros"] += int(record.get("cost_micros") or 0)
        if record.get("status") == "error":
            bucket["error_records"] += 1
        if record.get("status") != "ok":
            bucket["unbilled_records"] += 1
    return [totals[key] for key in sorted(totals)]


def _usage_bucket(row: Any) -> Dict[str, Any]:
    """Normalize one SQL aggregate row shared by SQLite and Postgres."""

    currency = str(row["currency"] or "usd")
    return {
        "group": str(row["group_key"]),
        "records": int(row["records"]),
        "prompt_tokens": int(row["prompt_tokens"]),
        "completion_tokens": int(row["completion_tokens"]),
        "cached_tokens": int(row["cached_tokens"]),
        "reasoning_tokens": int(row["reasoning_tokens"]),
        "cost_micros": int(row["cost_micros"]),
        "estimated_records": int(row["estimated_records"]),
        "estimated_cost_micros": int(row["estimated_cost_micros"]),
        "error_records": int(row["error_records"]),
        "unbilled_records": int(row["unbilled_records"]),
        "currency": currency,
    }


# #31 slice 1: one lore row per Tavern world-info entry. SQLite and Postgres
# run these same statements (the Postgres adapter only rewrites placeholders),
# and the order is the one activation will read: priority first, then the
# card's own index, then the primary key so two runs cannot disagree.
LORE_INSERT_SQL = (
    "INSERT INTO lore_entries "
    "(id, character_id, keys_json, secondary_keys_json, content, priority, "
    "position, recursive, enabled, embedding_json, ordinal, created_at) "
    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
)
LORE_SELECT_SQL = (
    "SELECT * FROM lore_entries WHERE character_id = ? "
    "ORDER BY priority DESC, ordinal ASC, id ASC"
)
LORE_DELETE_SQL = "DELETE FROM lore_entries WHERE character_id = ?"


def _lore_keys(value: Any) -> List[str]:
    """A card's key list, tolerating the V1 single-string ``key`` field."""

    if value is None:
        return []
    values = [value] if isinstance(value, str) else list(value)
    return [str(item) for item in values if str(item).strip()]


def _lore_position(value: Any) -> str:
    """``0`` before the persona, ``1`` after; a string is copied lowercased."""

    if isinstance(value, str):
        return value.strip().lower()
    return "before" if value == 0 else "after"


def _lore_rows(
    character_id: str, entries: Sequence[Dict[str, Any]]
) -> List[Dict[str, Any]]:
    """Every stored column for every entry; the adapter supplies the clock."""

    now = time.time()
    rows: List[Dict[str, Any]] = []
    for index, entry in enumerate(entries):
        embedding = entry.get("embedding")
        ordinal = entry.get("ordinal")
        rows.append(
            {
                "id": str(entry.get("id") or f"{character_id}:{index}"),
                "character_id": character_id,
                "keys": _lore_keys(entry.get("keys")),
                "secondary_keys": _lore_keys(entry.get("secondary_keys")),
                "content": str(entry.get("content") or ""),
                "priority": int(entry.get("priority") or 0),
                "position": _lore_position(entry.get("position")),
                "recursive": 1 if entry.get("recursive") else 0,
                "enabled": 0 if entry.get("enabled") in (0, False) else 1,
                "embedding": None if embedding is None else [float(v) for v in embedding],
                "ordinal": index if ordinal is None else int(ordinal),
                "created_at": float(entry.get("created_at") or now),
            }
        )
    return rows


def _lore_row(row: Any) -> Dict[str, Any]:
    """One stored row back into the shape ``save_lore_entries`` accepted."""

    embedding = row["embedding_json"]
    return {
        "id": str(row["id"]),
        "character_id": str(row["character_id"]),
        "keys": json.loads(row["keys_json"] or "[]"),
        "secondary_keys": json.loads(row["secondary_keys_json"] or "[]"),
        "content": str(row["content"]),
        "priority": int(row["priority"]),
        "position": str(row["position"]),
        "recursive": int(row["recursive"]),
        "enabled": int(row["enabled"]),
        "embedding": None if embedding is None else json.loads(embedding),
        "ordinal": int(row["ordinal"]),
        "created_at": float(row["created_at"]),
    }


# P32a (#35): one receipt per (decision, channel, dedupe key); a replay never
# bumps ``attempts``, and ``state`` is the lifecycle the card fixes.
DELIVERY_STATES = ("pending", "delivered", "suppressed", "failed")


class DeliveryConflict(RuntimeError):
    """A dedupe key already belongs to another decision or channel."""


def _delivery_row(
    decision_id: str,
    channel: str,
    dedupe_key: str,
    now: Optional[float],
    tenant_id: Optional[str] = None,
    user_id: Optional[str] = None,
    character_id: Optional[str] = None,
    *,
    state: str = "pending",
    attempts: int = 1,
    last_error: Optional[str] = None,
) -> Dict[str, Any]:
    """Validate one receipt and return the adapter-neutral stored shape."""
    for name, value in (
        ("decision_id", decision_id),
        ("channel", channel),
        ("dedupe_key", dedupe_key),
    ):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must be a non-empty string")
    if state not in DELIVERY_STATES:
        raise ValueError(f"state must be one of {DELIVERY_STATES}")
    if not isinstance(attempts, int) or isinstance(attempts, bool) or attempts < 0:
        raise ValueError("attempts must be a non-negative integer")
    return {
        "id": "dlv_" + uuid.uuid4().hex[:16], "decision_id": decision_id,
        "tenant_id": str(tenant_id or ""), "user_id": str(user_id or ""),
        "character_id": str(character_id or ""), "channel": channel,
        "dedupe_key": dedupe_key, "state": state, "attempts": attempts,
        "last_error": last_error, "delivered_at": None,
        "created_at": time.time() if now is None else float(now),
    }


def _delivery_from_row(row: Any) -> Dict[str, Any]:
    """A SQL row back into the shape ``record_delivery`` returns."""
    receipt = dict(row)
    receipt["attempts"] = int(receipt["attempts"])
    receipt["created_at"] = float(receipt["created_at"])
    receipt["delivered_at"] = (
        None if receipt["delivered_at"] is None else float(receipt["delivered_at"])
    )
    return receipt


def _replayed_delivery(
    existing: Dict[str, Any], decision_id: str, channel: str, dedupe_key: str
) -> Dict[str, Any]:
    """Return the stored receipt; a different owner of the key raises."""
    if existing["decision_id"] != decision_id or existing["channel"] != channel:
        raise DeliveryConflict(dedupe_key)
    return existing


# -------------------------------------------------------------------- scenes
# P30a (#33): a scene is a shared transcript owned by its conversation. The
# two supported policies are deterministic; utility/director are follow-ups.
SCENE_TURN_POLICIES = ("round_robin", "user_directed")


def _normalise_scene(scene: Dict[str, Any]) -> Dict[str, Any]:
    """Validate one scene and return the adapter-neutral stored shape."""

    for name in ("id", "conversation_id"):
        value = scene.get(name)
        if not isinstance(value, str) or not value.strip():
            raise BadRequest(f"{name} must be a non-empty string")
    policy = str(scene.get("turn_policy") or "round_robin")
    if policy not in SCENE_TURN_POLICIES:
        raise BadRequest(f"unknown scene turn policy {policy!r}")
    world = scene.get("world_id")
    created = scene.get("created_at")
    return {
        "id": scene["id"],
        "conversation_id": scene["conversation_id"],
        "world_id": None if world in (None, "") else str(world),
        "turn_policy": policy,
        "created_at": time.time() if created is None else float(created),
    }


def _normalise_scene_member(
    scene_id: str, character_id: str, role: str, now: Optional[float]
) -> Dict[str, Any]:
    """Validate one membership and return the adapter-neutral stored shape."""

    for name, value in (("scene_id", scene_id), ("character_id", character_id)):
        if not isinstance(value, str) or not value.strip():
            raise BadRequest(f"{name} must be a non-empty string")
    if not isinstance(role, str) or not role.strip():
        raise BadRequest("role must be a non-empty string")
    return {
        "scene_id": scene_id,
        "character_id": character_id,
        "role": role,
        "joined_at": time.time() if now is None else float(now),
    }


def _scene_from_row(row: Any) -> Dict[str, Any]:
    """A SQL row back into the shape ``save_scene`` accepted."""

    return {
        "id": str(row["id"]),
        "conversation_id": str(row["conversation_id"]),
        "world_id": None if row["world_id"] is None else str(row["world_id"]),
        "turn_policy": str(row["turn_policy"]),
        "created_at": float(row["created_at"]),
    }


# --------------------------------------------------------------------- inbox
# P37a (#40): the proactive inbox store. ``state`` is the lifecycle the card
# fixes; transitions record a first timestamp and never delete the row. The
# row holds no message text -- title/body, pagination and the five routes are
# the follow-up slice -- so an item is ids and timing only.
INBOX_STATES = ("unread", "read", "dismissed", "snoozed", "started")


def _optional_float(value: Any) -> Optional[float]:
    return None if value is None else float(value)


def _normalise_inbox_item(item: Mapping[str, Any]) -> Dict[str, Any]:
    """Validate one inbox row and return the adapter-neutral stored shape."""

    for name in ("decision_id", "tenant_id", "user_id", "character_id"):
        value = item.get(name)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must be a non-empty string")
    state = item.get("state", "unread")
    if state not in INBOX_STATES:
        raise ValueError(f"state must be one of {INBOX_STATES}, got {state!r}")
    created = item.get("created_at")
    return {
        "id": str(item.get("id") or ("inb_" + uuid.uuid4().hex[:16])),
        "decision_id": item["decision_id"],
        "tenant_id": item["tenant_id"],
        "user_id": item["user_id"],
        "character_id": item["character_id"],
        "created_at": time.time() if created is None else float(created),
        "read_at": _optional_float(item.get("read_at")),
        "dismissed_at": _optional_float(item.get("dismissed_at")),
        "snoozed_until": _optional_float(item.get("snoozed_until")),
        "state": state,
    }


def _filter_inbox(
    rows: Sequence[Mapping[str, Any]], state: Optional[str], now: float
) -> List[Dict[str, Any]]:
    """Visible rows: dismissed hidden unless asked for, live snoozes hidden."""

    visible = []
    for row in rows:
        if state is None:
            if row["state"] == "dismissed":
                continue
            until = row["snoozed_until"]
            if row["state"] == "snoozed" and until is not None and until > now:
                continue
        elif row["state"] != state:
            continue
        visible.append(dict(row))
    return visible


def _inbox_from_row(row: Mapping[str, Any]) -> Dict[str, Any]:
    """A SQL row back into the shape ``save_inbox_item`` accepted."""

    return {
        "id": str(row["id"]),
        "decision_id": str(row["decision_id"]),
        "tenant_id": str(row["tenant_id"]),
        "user_id": str(row["user_id"]),
        "character_id": str(row["character_id"]),
        "created_at": float(row["created_at"]),
        "read_at": _optional_float(row["read_at"]),
        "dismissed_at": _optional_float(row["dismissed_at"]),
        "snoozed_until": _optional_float(row["snoozed_until"]),
        "state": str(row["state"]),
    }

# --------------------------------------------------------------- voice style
# P24a (#27): a deterministic, dependency-free description of how a character
# sounds. The feature set is fixed at seven: the card counts them, and a bank
# row stores the vector as JSON so two rows compare without re-reading text.
# Tokenising is a Unicode word regex, so a CJK run is one token: coarse, but
# stable and offline. Two consequences are deliberate and stored as-is: every
# CJK sentence is under four tokens, so ``fragment_rate`` is 1.0 for CJK text,
# and ``signature_ngrams`` treats a whole run as a single item.
_STYLE_SCALARS = (
    "lexical_diversity",
    "mean_sentence_length",
    "fragment_rate",
    "emoji_rate",
    "punctuation_rate",
    "formality",
)
STYLE_FEATURES = _STYLE_SCALARS + ("signature_ngrams",)

_INFORMAL = frozenset(
    "yeah yep nah gonna wanna gotta kinda sorta lol omg dude hey hi ok okay "
    "ain't can't don't i'm it's that's we're you're they're isn't won't "
    "didn't doesn't couldn't wouldn't shouldn't haven't hasn't hadn't".split()
)
_WORD = re.compile(r"[^\W_]+(?:['\u2019][^\W_]+)*", re.UNICODE)
# A sentence ends at ASCII punctuation only when whitespace follows it, so
# "3.14" and "Dr. Smith" stay one sentence; a CJK ender ends it directly,
# because those scripts do not put a space before the next sentence (#27).
_SENTENCE = re.compile(r"(?<=[.!?])\s+|(?<=[\u3002\uff01\uff1f])")


def _is_emoji(char: str) -> bool:
    code = ord(char)
    return (
        0x1F000 <= code <= 0x1FAFF
        or 0x2600 <= code <= 0x27BF
        or 0xFE00 <= code <= 0xFE0F
    )


def compute_style_vector(text: str) -> Dict[str, Any]:
    """The seven-feature voice vector for ``text`` (P24a, #27).

    Six features are plain numbers in ``[0, 1]`` except
    ``mean_sentence_length``; ``signature_ngrams`` is the three most frequent
    bigrams, tie-broken alphabetically. Nothing here reads the clock, draws a
    random number or iterates a set into output, so the same string returns the
    same dict — in this process and in a fresh one.
    """

    source = str(text or "")
    # Fold U+2019 to the ASCII apostrophe before matching: "_WORD" keeps the
    # typographic form inside a token, so without this "Don\u2019t" is a token
    # that "_INFORMAL" does not list and the same sentence scores 0.5 more
    # formal than "Don't" on a ranked axis (CR at f101a03c, F2).
    tokens = [
        token.lower().replace("\u2019", "'") for token in _WORD.findall(source)
    ]
    sentences = [
        part.strip() for part in _SENTENCE.split(source.strip()) if part.strip()
    ]
    characters = len(source)

    def ratio(count: int, total: int) -> float:
        return round(count / total, 4) if total else 0.0

    fragments = sum(
        1 for sentence in sentences if len(_WORD.findall(sentence)) < 4
    )
    informal = sum(1 for token in tokens if token in _INFORMAL)
    bigrams: Dict[str, int] = {}
    for first, second in zip(tokens, tokens[1:]):
        key = f"{first} {second}"
        bigrams[key] = bigrams.get(key, 0) + 1
    return {
        "lexical_diversity": ratio(len(set(tokens)), len(tokens)),
        "mean_sentence_length": (
            ratio(len(tokens), len(sentences)) if sentences else 0.0
        ),
        "fragment_rate": ratio(fragments, len(sentences)),
        "emoji_rate": ratio(
            sum(1 for char in source if _is_emoji(char)), characters
        ),
        "punctuation_rate": ratio(
            sum(
                1
                for char in source
                if unicodedata.category(char).startswith("P")
            ),
            characters,
        ),
        "formality": (
            round(1.0 - ratio(informal, len(tokens)), 4) if tokens else 0.0
        ),
        "signature_ngrams": [
            key
            for key, _count in sorted(
                bigrams.items(), key=lambda item: (-item[1], item[0])
            )[:3]
        ],
    }


# Sentence length is the only feature on a different scale; dividing by twenty
# makes one feature's distance comparable to the others.
_STYLE_SCALES = {"mean_sentence_length": 20.0}


def _style_numbers(vector: Mapping[str, Any]) -> List[float]:
    numbers: List[float] = []
    for key in _STYLE_SCALARS:
        try:
            value = float((vector or {}).get(key, 0.0) or 0.0)
        except (TypeError, ValueError):
            value = 0.0
        numbers.append(value / _STYLE_SCALES.get(key, 1.0))
    return numbers


def style_similarity(left: Mapping[str, Any], right: Mapping[str, Any]) -> float:
    """``1 / (1 + distance)`` over the six scalars; 1.0 means identical.

    ``signature_ngrams`` is descriptive, not ranked: n-gram overlap would make
    two rows that share a stock phrase look alike even when their rhythm
    differs, which is the failure mode exemplars exist to avoid.
    """

    pairs = zip(_style_numbers(left), _style_numbers(right))
    distance = math.sqrt(sum((a - b) ** 2 for a, b in pairs))
    return round(1.0 / (1.0 + distance), 4)


def score_style(reply: str, target: Any) -> Dict[str, Any]:
    """Score one reply against a target style (P24b, #27).

    ``target`` is either the text to compare against or a style vector already
    computed by :func:`compute_style_vector`. ``similarity`` uses the same
    ``1 / (1 + distance)`` as exemplar ranking; ``mismatches`` lists at most
    three features with a non-zero scaled distance, so an operator can see
    what to fix without reading all six scalars. Deterministic for one pair.
    """

    reply_style = compute_style_vector(reply)
    target_style = (
        dict(target)
        if isinstance(target, Mapping)
        else compute_style_vector(str(target or ""))
    )
    left = _style_numbers(reply_style)
    right = _style_numbers(target_style)
    mismatches = []
    for index, key in enumerate(_STYLE_SCALARS):
        scale = _STYLE_SCALES.get(key, 1.0)
        distance = abs(right[index] - left[index])
        if distance:
            mismatches.append(
                {
                    "feature": key,
                    "reply": round(left[index] * scale, 6),
                    "target": round(right[index] * scale, 6),
                    "delta": round(
                        (right[index] - left[index]) * scale, 6
                    ),
                    "distance": round(distance, 6),
                }
            )
    mismatches.sort(key=lambda item: (-item["distance"], item["feature"]))
    return {
        "similarity": style_similarity(reply_style, target_style),
        "mismatches": mismatches[:3],
        "reply_style": reply_style,
        "target_style": target_style,
    }


def _style_centroid(vectors: Sequence[Mapping[str, Any]]) -> Dict[str, float]:
    """Average the six scalars and return them in vector units.

    ``_style_numbers`` divides by ``_STYLE_SCALES`` for ranking, so the mean
    has to be multiplied back before it is handed out: a centroid returned in
    scaled units is scaled twice once ``style_similarity`` sees it, and the
    centroid of a group then scores ~0.5128 against its own members instead of
    1.0 (CR at 7e0652f2, F4).
    """

    rows = [_style_numbers(vector) for vector in vectors]
    if not rows:
        return {}
    return {
        key: sum(row[index] for row in rows)
        / len(rows)
        * _STYLE_SCALES.get(key, 1.0)
        for index, key in enumerate(_STYLE_SCALARS)
    }


def style_feature_gaps(
    left: Mapping[str, Any], right: Mapping[str, Any]
) -> List[Dict[str, Any]]:
    """Per-feature gaps in the scaled units ``style_similarity`` ranks with.

    Largest first, ties by feature name: the ranking explains the score.
    """

    gaps: List[Dict[str, Any]] = []
    for key, left_number, right_number in zip(
        _STYLE_SCALARS, _style_numbers(left), _style_numbers(right)
    ):
        scale = _STYLE_SCALES.get(key, 1.0)
        gaps.append({
            "feature": key, "value": round(left_number * scale, 4),
            "target": round(right_number * scale, 4),
            "gap": round(abs(left_number - right_number), 4),
        })
    gaps.sort(key=lambda item: (-item["gap"], item["feature"]))
    return gaps


def _normalise_exemplar(exemplar: Mapping[str, Any]) -> Dict[str, Any]:
    """Validate one row and return the adapter-neutral stored shape."""

    for name in ("id", "character_id", "text"):
        value = exemplar.get(name)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must be a non-empty string")
    source = exemplar.get("source", "card")
    if source not in ("card", "approved"):
        raise ValueError("source must be 'card' or 'approved'")
    consent = exemplar.get("consent")
    # ``isinstance`` alone lets any integer through, and ``bool(7)`` is a
    # "yes" the caller never said: a count or a rowid would become consent.
    # The documented contract is bool or 0/1, so anything else is refused
    # here, before it can be stored and read back as consent.
    if not isinstance(consent, (bool, int)) or consent not in (0, 1):
        raise ValueError("consent must be a bool or 0/1")
    style = exemplar.get("style_json") or {}
    if isinstance(style, str):
        style = json.loads(style)
    if not isinstance(style, dict):
        raise ValueError("style_json must be a mapping or JSON object")
    tags = exemplar.get("scene_tags") or []
    if isinstance(tags, str):
        tags = [tags]
    clean = [str(tag).strip() for tag in tags if str(tag).strip()]
    created = exemplar.get("created_at")
    return {
        "id": exemplar["id"],
        "character_id": exemplar["character_id"],
        "scene_tags": sorted(dict.fromkeys(clean)),
        "text": exemplar["text"],
        "source": source,
        "consent": bool(consent),
        "style_json": style,
        "created_at": time.time() if created is None else float(created),
    }


def _scene_similarities(
    rows: Sequence[Mapping[str, Any]], scene: str, embedder: Optional[Any]
) -> Dict[str, float]:
    """Best scene-tag similarity per exemplar id; empty without an embedder.

    The vectors are computed here rather than stored: a scene tag is a short
    string, and a stored vector would have to be re-embedded every time the
    embedding model changed. The scene and every distinct tag go out in one
    batched provider call; the OpenAI-compatible provider splits a batch above
    its ``max_batch`` into multiple HTTP requests. A provider that answers
    with the wrong number of vectors, an empty or non-numeric vector, mixed
    dimensions, or a non-finite value raises instead of ranking on a shifted
    or malformed list.
    """

    if embedder is None or not scene:
        return {}
    tags = sorted({str(tag) for row in rows for tag in row.get("scene_tags") or []})
    if not tags:
        return {}
    vectors = list(embedder.embed([scene] + tags))
    if len(vectors) != len(tags) + 1:
        raise ValueError("scene embedding provider returned the wrong vector count")
    dimensions = set()
    for vector in vectors:
        if isinstance(vector, (str, bytes)) or not isinstance(vector, Sequence):
            raise ValueError("scene embedding provider returned a malformed vector")
        if not vector:
            raise ValueError("scene embedding provider returned an empty vector")
        dimensions.add(len(vector))
        for value in vector:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(
                    "scene embedding provider returned a non-numeric vector value"
                )
            if not math.isfinite(float(value)):
                raise ValueError(
                    "scene embedding provider returned a non-finite vector value"
                )
    if len(dimensions) != 1:
        raise ValueError(
            "scene embedding provider returned vectors with mixed dimensions"
        )
    scene_vector, by_tag = vectors[0], dict(zip(tags, vectors[1:]))
    return {
        str(row["id"]): max(
            (
                cosine(scene_vector, by_tag[str(tag)])
                for tag in row.get("scene_tags") or []
            ),
            default=0.0,
        )
        for row in rows
    }


def _rank_exemplars(
    rows: Sequence[Mapping[str, Any]],
    scene: str,
    k: int,
    token_budget: int,
    embedder: Optional[Any] = None,
) -> List[Dict[str, Any]]:
    """Rank a consented bank: scene match, scene similarity, style, recency.

    Without an embedder every scene similarity is ``0.0``, so the order is
    exactly the tag/style/recency order the bank had before: the embedding
    tier only breaks ties the exact tag match left equal, and a scene that no
    tag names stops being an arbitrary style ranking.
    """

    limit, budget = max(0, int(k)), max(0, int(token_budget))
    if not limit or not budget or not rows:
        return []
    centroid = _style_centroid([row.get("style_json") or {} for row in rows])
    scene_scores = _scene_similarities(rows, scene, embedder)
    ranked = sorted(
        (
            (
                [str(tag) for tag in row.get("scene_tags") or []],
                scene_scores.get(str(row["id"]), 0.0),
                style_similarity(row.get("style_json") or {}, centroid),
                float(row.get("created_at") or 0.0),
                str(row["id"]),
                len(str(row.get("text") or "").split()),
                row,
            )
            for row in rows
        ),
        key=lambda item: (
            -item[0].count(scene) if scene else 0,
            -item[1],
            -item[2],
            -item[3],
            item[4],
        ),
    )
    picks: List[Dict[str, Any]] = []
    spent: set = set()
    tokens = 0
    for tags, scene_similarity, similarity, _created, _ident, cost, row in ranked:
        if tokens + cost > budget:
            # The budget filters rows, it does not end the walk: an expensive
            # first pick must not hide the cheap rows behind it.
            continue
        if spent.intersection(tags):
            continue
        pick = dict(row)
        pick.update(
            scene_tags=sorted(tags),
            scene_similarity=scene_similarity,
            style_similarity=similarity,
            tokens=cost,
            reason=(
                f"scene match {tags.count(scene) if scene else 0}; "
                + (
                    f"scene similarity {scene_similarity:.3f}; "
                    if scene_scores
                    else ""
                )
                + f"style {similarity:.3f}; {cost} tokens"
            ),
        )
        picks.append(pick)
        spent.update(tags)
        tokens += cost
        if len(picks) >= limit:
            break
    return picks


def _exemplar_from_row(row: Mapping[str, Any]) -> Dict[str, Any]:
    """A SQL row back into the shape ``save_exemplar`` accepted."""

    return {
        "id": str(row["id"]),
        "character_id": str(row["character_id"]),
        "scene_tags": sorted(json.loads(row["scene_tags"] or "[]")),
        "text": str(row["text"]),
        "source": str(row["source"]),
        "consent": bool(int(row["consent"])),
        "style_json": json.loads(row["style_json"] or "{}"),
        "created_at": float(row["created_at"]),
    }


SHARE_GRANTEE_KINDS = ("user", "character")


def _assert_share_fields(
    tenant_id: str, memory_id: str, grantee_kind: str, grantee_id: str
) -> None:
    """Refuse a share that cannot be found again.

    Every field is part of the row's identity, so an empty one is not a
    permissive default: it would make a grant that no reader can match.
    """

    for name, value in (
        ("tenant_id", tenant_id),
        ("memory_id", memory_id),
        ("grantee_id", grantee_id),
    ):
        if not isinstance(value, str) or not value:
            raise ValueError(f"{name} must be a non-empty string")
    if grantee_kind not in SHARE_GRANTEE_KINDS:
        raise ValueError(
            f"grantee_kind must be one of {SHARE_GRANTEE_KINDS}, "
            f"got {grantee_kind!r}"
        )


def _audit_entry_value(
    entry: Mapping[str, Any],
) -> Tuple[str, str, str, Mapping[str, Any]]:
    """Validate the caller-supplied half of a ledger row (#47).

    ``seq``, ``prev_hash`` and ``hash`` are store-owned: accepting them from the
    caller would let an append choose its own identity and break the chain.
    """

    tenant_id = entry.get("tenant_id")
    event_type = entry.get("event_type")
    actor = entry.get("actor")
    payload = entry.get("payload")
    for name, value in (
        ("tenant_id", tenant_id),
        ("event_type", event_type),
        ("actor", actor),
    ):
        if not isinstance(value, str) or not value:
            raise BadRequest("audit entry needs tenant_id, event_type and actor")
        if len(value) > MAX_AUDIT_FIELD_CHARS:
            raise BadRequest(
                "audit entry %s is %d chars, cap is %d"
                % (name, len(value), MAX_AUDIT_FIELD_CHARS)
            )
    if not is_ledger_token(actor):
        raise BadRequest(
            "audit entry actor must be an identifier or hash, not prose"
        )
    if not isinstance(payload, Mapping):
        raise BadRequest("audit entry payload must be an object")
    problem = payload_problem(payload)
    if problem:
        raise BadRequest("audit entry " + problem)
    return tenant_id, event_type, actor, payload


class Repository(Protocol):
    #: True when replay frames and idempotency leases live in storage another
    #: process can reach (#625 P07c-3). ``/ready`` uses this to report
    #: ``LARES_MODE=distributed`` honestly instead of claiming it works on an
    #: adapter whose state dies with the process.
    shares_state_across_processes: bool

    def save_character(self, character: Dict[str, Any]) -> None: ...
    def get_character(
        self, character_id: str, tenant_id: Optional[str] = None
    ) -> Optional[Dict[str, Any]]: ...
    def list_characters(
        self, tenant_id: Optional[str] = None
    ) -> List[Dict[str, Any]]: ...

    def save_conversation(self, conversation: Dict[str, Any]) -> None: ...
    def save_conversation_turn(
        self, conversation_id: str, *, tenant_id: str, turn: int
    ) -> bool: ...
    def compare_and_set_conversation_persona(
        self, conversation_id: str, *, tenant_id: str,
        expected: Optional[str], target: str,
    ) -> bool: ...
    def bulk_upgrade_conversation_persona(
        self, character_id: str, *, tenant_id: str,
        expected: Mapping[str, Optional[str]], target: str,
    ) -> bool:
        """Atomically apply ``expected`` pins to ``target``; all or nothing."""

    def get_conversation(
        self, conversation_id: str, tenant_id: Optional[str] = None
    ) -> Optional[Dict[str, Any]]: ...
    def list_conversations(
        self, character_id: Optional[str] = None, tenant_id: Optional[str] = None
    ) -> List[Dict[str, Any]]: ...
    def save_scene(self, scene: Dict[str, Any]) -> Dict[str, Any]:
        """Store a scene; its conversation must already exist."""

    def get_scene(
        self, scene_id: str, *, tenant_id: Optional[str] = None
    ) -> Optional[Dict[str, Any]]:
        """One scene; a supplied tenant that differs reads ``None``."""

    def list_scenes(
        self,
        *,
        conversation_id: Optional[str] = None,
        tenant_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Scenes oldest first, optionally by conversation and tenant."""

    def join_scene(
        self,
        scene_id: str,
        character_id: str,
        role: str = "cast",
        now: Optional[float] = None,
        *,
        tenant_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Add or re-role one cast member; the scene and character must exist.

        A supplied tenant scopes both lookups: a foreign scene or character
        reads as missing and is refused before any write. Replaying a join
        keeps the original ``joined_at`` (and therefore cast order) and only
        updates the role.
        """

    def list_scene_members(
        self, scene_id: str, *, tenant_id: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """Cast members oldest first; a foreign tenant reads none."""

    def remove_scene_member(
        self, scene_id: str, character_id: str, *, tenant_id: Optional[str] = None
    ) -> bool:
        """Drop one cast member; ``True`` when a row was removed.

        A foreign tenant cannot remove a member and reads ``False``.
        """

    def create_conversation(
        self, payload: Dict[str, Any]
    ) -> Optional[Dict[str, Any]]: ...
    def save_persona_version(
        self, *, character_id: str, spec: Dict[str, Any],
        created_by: str = "system", notes: str = "",
        semver: Optional[str] = None,
    ) -> Dict[str, Any]: ...
    def get_persona_version(self, version_id: str) -> Dict[str, Any]: ...
    def list_persona_versions(self, character_id: str) -> List[Dict[str, Any]]: ...
    def lock_persona_experiment(self, character_id: str, name: str) -> None: ...
    def preview_persona_patch(
        self, character_id: str, base_version_id: str, patch: Any
    ) -> Dict[str, Any]: ...
    def apply_persona_patch(
        self, character_id: str, base_version_id: str, patch: Any, *,
        reviewed_hash: str, created_by: str = "system", notes: str = "",
    ) -> Dict[str, Any]: ...
    def save_persona_experiment(
        self, *, character_id: str, payload: Mapping[str, Any],
        created_by: str = "system",
    ) -> Dict[str, Any]: ...
    def get_persona_experiment(
        self, character_id: str, name: str
    ) -> Dict[str, Any]: ...
    def list_persona_experiments(self, character_id: str) -> List[Dict[str, Any]]: ...
    def record_persona_exposure(
        self, *, character_id: str, name: str, conversation_id: str,
        tenant_id: Optional[str] = None,
    ) -> Dict[str, Any]: ...
    def get_persona_exposure(
        self, experiment_id: str, conversation_id: str
    ) -> Optional[Dict[str, Any]]: ...
    def list_persona_exposures(self, experiment_id: str) -> List[Dict[str, Any]]: ...
    def diff_persona_versions(
        self, old_id: str, new_id: str
    ) -> List[Tuple[str, Any, Any]]: ...
    def rollback_persona_version(
        self, character_id: str, version_id: str, *,
        created_by: str = "system", notes: str = "",
    ) -> Dict[str, Any]: ...
    def append_message(self, message: Dict[str, Any]) -> None: ...
    def append_message_if_conversation_exists(
        self, message: Dict[str, Any]
    ) -> bool: ...
    def list_messages(self, conversation_id: str) -> List[Dict[str, Any]]: ...
    def replace_messages(
        self, conversation_id: str, messages: Sequence[Dict[str, Any]]
    ) -> bool: ...

    def save_memory(
        self, memory: Memory | Mapping[str, Any], *, require_evidence: bool = False
    ) -> None: ...
    def save_memory_if_present(self, memory: Memory) -> bool: ...
    def grant_share(
        self,
        *,
        tenant_id: str,
        memory_id: str,
        grantee_kind: str,
        grantee_id: str,
        granted_by: str,
        now: Optional[float] = None,
    ) -> None:
        """Let ``grantee_id`` read one relic. A re-grant revives a revoked row."""

    def revoke_share(
        self,
        *,
        tenant_id: str,
        memory_id: str,
        grantee_kind: str,
        grantee_id: str,
        now: Optional[float] = None,
    ) -> bool:
        """Withdraw the grant; ``False`` when there was no live one to withdraw.

        Revocation narrows who may read the relic. It never deletes the relic:
        a share is a permission, not a copy, so nothing the grantee could read
        is lost for its owner.
        """

    def list_shares(
        self,
        *,
        tenant_id: str,
        memory_id: Optional[str] = None,
        grantee_kind: Optional[str] = None,
        grantee_id: Optional[str] = None,
        include_revoked: bool = False,
    ) -> List[Dict[str, Any]]:
        """Shares of a tenant, narrowed by relic or by grantee."""

    def record_delivery(
        self, decision_id: str, channel: str, dedupe_key: str,
        now: Optional[float] = None, *, tenant_id: Optional[str] = None,
        user_id: Optional[str] = None, character_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """One receipt per dedupe key; a replay keeps ``attempts``."""

    def suppress_delivery(
        self, decision_id: str, channel: str, dedupe_key: str, reason: str,
        now: Optional[float] = None, *, tenant_id: Optional[str] = None,
        user_id: Optional[str] = None, character_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Record a suppression receipt, or return an existing one untouched."""

    def get_delivery(
        self, delivery_id: str, *, tenant_id: Optional[str] = None
    ) -> Optional[Dict[str, Any]]:
        """One receipt by id, or ``None``; a foreign tenant reads ``None``."""

    def list_deliveries(
        self, state: Optional[str] = None, *, tenant_id: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """Receipts newest first, optionally by state and tenant."""

    def save_inbox_item(self, item: Dict[str, Any]) -> Dict[str, Any]:
        """Store one proactive inbox item and return the stored shape.

        P32a's ``record_delivery`` will call this once both cards merge; this
        slice seeds items directly and does not depend on it. A redelivery for
        the same (tenant, user, decision) updates the existing row instead of
        writing a second one, and ``state`` defaults to ``unread``.
        """

    def get_inbox_item(
        self,
        inbox_id: str,
        *,
        tenant_id: Optional[str] = None,
        user_id: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """One item by id; the optional owner filters fail closed."""

    def list_inbox_items(
        self,
        *,
        tenant_id: str,
        user_id: str,
        state: Optional[str] = None,
        now: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        """The user's items, newest first.

        ``state=None`` hides dismissed rows and live snoozes; a snooze whose
        ``snoozed_until`` has passed is visible again. An explicit state
        filters exactly and ignores the snooze clock.
        """
    def save_exemplar(self, exemplar: Dict[str, Any]) -> Dict[str, Any]:
        """Store one exemplar by id; ``consent`` gates selection.

        An id already owned by another character is refused with
        :class:`ExemplarIdConflict`: the ownership check and the write are one
        atomic operation at the repository boundary.
        """

    def get_exemplar(self, exemplar_id: str) -> Optional[Dict[str, Any]]:
        """One exemplar, or ``None``."""

    def list_exemplars(
        self, character_id: str, *, include_unconsented: bool = False
    ) -> List[Dict[str, Any]]:
        """A character's bank, oldest first; consent is opt-in even here."""

    def select_exemplars(
        self,
        character_id: str,
        scene: str,
        k: int = 3,
        token_budget: int = 256,
        *,
        embedder: Optional[Any] = None,
    ) -> List[Dict[str, Any]]:
        """Consented picks: scene match, scene similarity, style; one per tag.

        ``embedder`` is any object with ``embed(texts) -> vectors`` (see
        ``lares.embeddings``). Without it the ranking is the exact-tag order
        and every pick carries ``scene_similarity == 0.0``.
        """

    def mark_inbox_read(
        self, inbox_id: str, *, now: Optional[float] = None
    ) -> bool:
        """Mark unread/snoozed read; a repeat leaves ``read_at`` untouched."""

    def dismiss_inbox_item(
        self, inbox_id: str, *, now: Optional[float] = None
    ) -> bool:
        """Dismiss without deleting; a repeat keeps the first timestamp."""

    def snooze_inbox_item(
        self, inbox_id: str, until: float, *, now: Optional[float] = None
    ) -> bool:
        """Hide until ``until``; refuses a missing, dismissed or started row.

        Dismissal and "started" are terminal: snoozing them would rewrite the
        state to ``snoozed``, and the row would then come back once the clock
        passed ``until`` while still carrying ``dismissed_at``. A read row can
        be snoozed -- rescheduling is the point of the verb. A past or equal
        instant raises ``ValueError``, but only for a row that could be
        snoozed: a missing id returns ``False`` first, like every other
        missing-id path in the store.
        """

    def get_memory(
        self, memory_id: str, *, tenant_id: Optional[str] = None
    ) -> Optional[Memory]: ...
    def bulk_patch(
        self, *, tenant_id: str, ids: Sequence[str], patch: Mapping[str, Any]
    ) -> Dict[str, Any]: ...
    def bulk_delete(
        self, *, tenant_id: str, ids: Sequence[str]
    ) -> Dict[str, Any]: ...
    def get_memories(
        self, memory_ids: Sequence[str], *, tenant_id: Optional[str]
    ) -> Dict[str, Memory]:
        """Read many bodies in one bounded query, keyed by memory id."""
    def delete_memory(self, memory_id: str) -> bool: ...
    def list_memories(
        self,
        character_id: Optional[str] = None,
        branch: Optional[str] = None,
        include_all: bool = False,
        as_of: Optional[float] = None,
        shared_ids: Optional[Iterable[str]] = None,
        tenant_id: Optional[str] = None,
    ) -> List[Memory]:
        """Read relics, either as of now or as the store saw them at ``as_of``.

        ``shared_ids`` admits relics another owner granted this reader: they come
        back even though their own ``character_id`` names somebody else, because
        a share is a grant over the source row and never a copy of it (ADR 0011).

        The supplied set is never trusted on its own. An id is admitted only
        when the relic's row resolves to ``tenant_id`` and a live share in that
        tenant names ``character_id`` as the grantee. Missing either binding —
        or a blank/absent ``tenant_id`` — fails closed, so a caller that cannot
        prove the grant reads its own rows and nothing else.

        The current view is status-led and **clock-free**: ``status ==
        "active"`` only (``include_all`` widens it) and the start of the
        validity window is not applied here — the service evaluates that at its
        own clock, which is how a fixed-clock bench and a future-dated relic
        stay consistent. Callers that bypass the service and want "valid now"
        must pass ``as_of``.

        The ``as_of`` view keeps a relic whose window covers that instant, so a
        relic superseded *later* is still readable there. A tombstoned relic is
        not a window: it is excluded at every instant unless the caller asked
        for every status with ``include_all``.

        Implementations return copies, not the stored objects.
        """

    def save_write_decision(self, decision: Dict[str, Any]) -> Dict[str, Any]: ...
    def list_write_decisions(
        self,
        tenant_id: Optional[str] = None,
        action: Optional[str] = None,
        memory_id: Optional[str] = None,
        limit: int = 1000,
    ) -> List[Dict[str, Any]]: ...

    def save_episode(self, episode: Dict[str, Any]) -> Dict[str, Any]: ...
    def get_episode(self, episode_id: str) -> Optional[Dict[str, Any]]: ...
    def list_episodes(
        self, conversation_id: str, tenant_id: Optional[str] = None
    ) -> List[Dict[str, Any]]: ...
    def delete_episodes(
        self, conversation_id: str, tenant_id: Optional[str] = None
    ) -> int: ...
    def link_episode_memory(self, episode_id: str, memory_id: str) -> None: ...
    def list_episode_memories(self, episode_id: str) -> List[str]: ...

    def save_memory_pattern(self, record: Dict[str, Any]) -> Dict[str, Any]: ...
    def list_memory_patterns(
        self,
        tenant_id: Optional[str] = None,
        user_id: Optional[str] = None,
        limit: int = 1000,
    ) -> List[Dict[str, Any]]: ...
    def delete_memory_pattern(self, pattern_id: str) -> bool: ...
    def save_memory_approval(self, record: Dict[str, Any]) -> Dict[str, Any]: ...
    def get_memory_approval(
        self, approval_id: str, tenant_id: Optional[str] = None
    ) -> Optional[Dict[str, Any]]: ...
    def list_memory_approvals(
        self,
        tenant_id: Optional[str] = None,
        *,
        user_id: Optional[str] = None,
        character_id: Optional[str] = None,
        status: Optional[str] = None,
        limit: int = 100,
    ) -> List[Dict[str, Any]]: ...
    def resolve_memory_approval(
        self, approval_id: str, tenant_id: str, status: str, now: float
    ) -> Optional[Dict[str, Any]]: ...
    def expire_memory_approvals(self, now: float) -> int: ...




    def save_relationship(self, relationship: Dict[str, Any]) -> None: ...
    def get_relationship(self, character_id: str, user_id: str) -> Optional[Dict[str, Any]]: ...
    def apply_event(
        self, character_id: str, user_id: str, type: str,
        delta: Dict[str, Any], source_turn: int,
        conversation_id: Optional[str] = None,
    ) -> Dict[str, Any]: ...
    def apply_transition(
        self, character_id: str, user_id: str, event_type: str,
        source_turn: int, conversation_id: Optional[str] = None, *,
        now: Optional[float] = None,
    ) -> Tuple[Any, Dict[str, Any]]: ...
    def list_relationship_events(
        self, character_id: str, user_id: str
    ) -> List[Dict[str, Any]]: ...
    def reset_relationship(
        self,
        character_id: str,
        user_id: str,
        *,
        confirmed: bool = False,
        actor: str = "system",
        reason: str = "",
        now: Optional[float] = None,
    ) -> Optional[Dict[str, Any]]: ...
    def decayed_relationship(
        self, character_id: str, user_id: str, now: float,
        half_life: float = RELATIONSHIP_HALF_LIFE,
    ) -> Dict[str, Any]: ...

    def save_world(self, world: Dict[str, Any]) -> Dict[str, Any]: ...
    def get_world(self, world_id: str, tenant_id: Optional[str] = None) -> Optional[Dict[str, Any]]: ...
    def save_world_fact(
        self, fact: Dict[str, Any], *, tenant_id: str
    ) -> Dict[str, Any]: ...
    def list_world_facts(
        self, world_id: str, *, tenant_id: str
    ) -> List[Dict[str, Any]]: ...
    def save_character_knowledge(self, knowledge: Dict[str, Any]) -> Dict[str, Any]: ...
    def list_character_knowledge(self, character_id: str) -> List[Dict[str, Any]]: ...
    def can_know(
        self, character_id: str, fact_id: str, as_of: float, *, tenant_id: str
    ) -> bool: ...
    def world_facts_for(
        self,
        character_id: str,
        as_of: float,
        *,
        tenant_id: str,
        world_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]: ...
    def world_facts_hidden_for(
        self,
        character_id: str,
        as_of: float,
        *,
        tenant_id: str,
        world_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]: ...

    def save_state(self, state: LarState) -> None: ...
    def get_state(self, lar_id: str) -> Optional[LarState]: ...

    def append_event(self, event: Dict[str, Any]) -> Dict[str, Any]: ...
    def get_event(self, event_id: str) -> Optional[Dict[str, Any]]: ...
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
        """Newest-first events, optionally bounded to ``since <= created_at <= until``.

        The window is applied *before* the limit, in the query: an audit page
        that read the newest N rows and filtered afterwards would silently drop
        everything older than N, which is the exact failure the admin audit
        route is supposed to survive.
        """
        ...

    # #47: the store allocates ``seq`` and the hash, because the hash binds the
    # sequence. A caller supplies the content, never the identity.
    def append_audit(self, entry: Dict[str, Any]) -> Dict[str, Any]: ...
    def iter_audit(
        self,
        from_seq: int = 1,
        to_seq: Optional[int] = None,
        tenant_id: Optional[str] = None,
        limit: Optional[int] = None,
    ) -> List[Dict[str, Any]]: ...

    def append_proactive(self, event: Dict[str, Any]) -> None: ...
    def reserve_proactive(self, event: Dict[str, Any]) -> bool: ...
    def release_proactive(self, event_id: str) -> None: ...
    def list_proactive(self, character_id: str, limit: int = 50) -> List[Dict[str, Any]]: ...
    def list_proactive_for_user(
        self,
        user_id: str,
        *,
        since: Optional[float] = None,
        until: Optional[float] = None,
        limit: int = 1000,
    ) -> List[Dict[str, Any]]: ...

    def save_subscription(self, subscription: Dict[str, Any]) -> None: ...
    def get_subscription(
        self, user_id: str, tenant_id: Optional[str] = None
    ) -> Optional[Dict[str, Any]]: ...
    def append_transaction(self, transaction: Dict[str, Any]) -> None: ...
    def list_transactions(
        self,
        user_id: str,
        tenant_id: Optional[str] = None,
        limit: int = 50,
    ) -> List[Dict[str, Any]]: ...

    def append_usage_record(self, record: Dict[str, Any]) -> Dict[str, Any]: ...
    def list_usage_records(
        self,
        tenant_id: Optional[str] = None,
        user_id: Optional[str] = None,
        conversation_id: Optional[str] = None,
        since: Optional[float] = None,
        until: Optional[float] = None,
        limit: int = 1000,
    ) -> List[Dict[str, Any]]: ...
    def usage_totals(
        self,
        tenant_id: str,
        since: Optional[float] = None,
        until: Optional[float] = None,
        group_by: str = "model",
    ) -> List[Dict[str, Any]]: ...
    def list_usage_tenants(
        self,
        since: Optional[float] = None,
        until: Optional[float] = None,
    ) -> List[str]: ...
    def usage_spend(
        self,
        tenant_id: str,
        character_id: Optional[str] = None,
        since: Optional[float] = None,
        until: Optional[float] = None,
        currency: Optional[str] = None,
    ) -> int: ...

    def list_model_prices(self) -> List[Dict[str, Any]]: ...
    def upsert_model_price(self, record: Dict[str, Any]) -> Dict[str, Any]: ...

    def get_proactive_prefs(
        self, *, tenant_id: str, user_id: str
    ) -> Optional[Dict[str, Any]]: ...
    def save_proactive_prefs(self, record: Dict[str, Any]) -> Dict[str, Any]: ...
    def log_proactive_decision(self, record: Dict[str, Any]) -> Dict[str, Any]: ...
    def get_proactive_decision(self, decision_id: str) -> Optional[Dict[str, Any]]: ...
    def record_proactive_outcome(
        self, decision_id: str, *, outcome: str,
        latency: Optional[float] = None, created_at: Optional[float] = None,
    ) -> Dict[str, Any]: ...
    def list_proactive_decisions(
        self, user_id: str, limit: int = 1000
    ) -> List[Dict[str, Any]]: ...
    def proactive_ips_report(
        self, since: float = 0.0, until: Optional[float] = None,
        tenant_id: Optional[str] = None,
    ) -> Dict[str, Any]: ...

    def save_turn_trace(self, trace: Dict[str, Any]) -> Dict[str, Any]: ...
    def merge_turn_trace(self, trace: Dict[str, Any]) -> Dict[str, Any]: ...
    def merge_turn_trace_if_conversation_exists(
        self, trace: Dict[str, Any]
    ) -> Optional[Dict[str, Any]]:
        """Merge the trace only while its conversation row exists (#582).

        ``None`` means the store refused because the erase got there first,
        which is the answer that keeps ``prompt_preview`` out of
        ``dsar_export``.
        """
    def get_turn_trace(
        self, turn_id: str, tenant_id: Optional[str] = None
    ) -> Optional[Dict[str, Any]]: ...
    def get_turn_traces(
        self, turn_ids: Sequence[str], tenant_id: Optional[str] = None
    ) -> Dict[str, Dict[str, Any]]:
        """Read many traces in one bounded query, keyed by ``turn_id``.

        A message page joins receipts for its assistant turns; reading one
        row per message would N+1 the store. The page already bounds the id
        list, so the adapter can cap the result at the caller's size.
        """
    def list_turn_traces(
        self,
        tenant_id: Optional[str] = None,
        user_id: Optional[str] = None,
        conversation_id: Optional[str] = None,
        since: Optional[float] = None,
        until: Optional[float] = None,
        limit: int = 1000,
    ) -> List[Dict[str, Any]]: ...
    def prune_turn_traces(self, before: float) -> int: ...

    def save_turn_record(self, record: Dict[str, Any]) -> Dict[str, Any]:
        """Upsert one replayable record; hashes are recomputed from the text."""
    def get_turn_record(
        self,
        conversation_id: str,
        turn: int,
        tenant_id: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]: ...
    def list_turn_records(
        self,
        tenant_id: Optional[str] = None,
        conversation_id: Optional[str] = None,
        limit: int = 1000,
    ) -> List[Dict[str, Any]]:
        """Newest-first records, scoped before the limit is applied."""
    def prune_turn_records(self, before: float) -> int: ...

    def save_turn_retrieval(self, record: Dict[str, Any]) -> Dict[str, Any]: ...
    def get_turn_retrieval(
        self, turn_id: str, tenant_id: Optional[str] = None
    ) -> Optional[Dict[str, Any]]: ...
    def get_turn_retrievals(
        self, turn_ids: Sequence[str], tenant_id: Optional[str] = None
    ) -> Dict[str, Dict[str, Any]]:
        """Read many retrieval snapshots in one bounded query, keyed by turn."""
    def list_turn_retrievals(
        self,
        tenant_id: Optional[str] = None,
        user_id: Optional[str] = None,
        conversation_id: Optional[str] = None,
        since: Optional[float] = None,
        until: Optional[float] = None,
        limit: int = 1000,
    ) -> List[Dict[str, Any]]: ...
    def prune_turn_retrievals(self, before: float) -> int: ...
    def append_stream_frame(
        self,
        tenant_id: str,
        turn_id: str,
        seq: int,
        event: str,
        payload: Any,
        created_at: float,
    ) -> None: ...
    def list_stream_frames(
        self, tenant_id: str, turn_id: str, after_seq: int = 0
    ) -> List[Dict[str, Any]]: ...
    def prune_stream_frames(
        self,
        before: float,
        *,
        tenant_id: Optional[str] = None,
        turn_id: Optional[str] = None,
        keep: Optional[int] = None,
    ) -> int: ...
    def drop_stream_frames(self, tenant_id: str, conversation_id: str) -> int: ...

    def append_moderation(self, log: Dict[str, Any]) -> None: ...
    def list_moderation(
        self, limit: int = 100, tenant_id: Optional[str] = None
    ) -> List[Dict[str, Any]]: ...
    def resolve_moderation(
        self,
        content_id: str,
        action: str,
        actor: str = "",
        tenant_id: Optional[str] = None,
    ) -> str: ...
    def add_block(
        self, user_id: str, target_id: str, tenant_id: Optional[str] = None
    ) -> None: ...
    def is_blocked(
        self, user_id: str, target_id: str, tenant_id: Optional[str] = None
    ) -> bool: ...
    def list_blocks(
        self, user_id: str, limit: Optional[int] = None
    ) -> List[Dict[str, Any]]: ...
    def save_media_asset(self, asset: Dict[str, Any]) -> None: ...
    def get_media_asset(
        self, asset_id: str, tenant_id: Optional[str] = None
    ) -> Optional[Dict[str, Any]]: ...
    def find_media_asset(
        self, tenant_id: str, sha256: str
    ) -> Optional[Dict[str, Any]]: ...
    def list_media_assets(
        self, tenant_id: str, state: Optional[str] = None
    ) -> List[Dict[str, Any]]: ...
    def claim_media_asset(
        self,
        asset_id: str,
        tenant_id: str,
        *,
        from_states: Sequence[str],
        to_state: str,
        decision: str,
        decision_reason: str,
        decided_at: float,
    ) -> Optional[Dict[str, Any]]: ...
    def save_media_review(self, review: Dict[str, Any]) -> None: ...
    def get_media_review(
        self, review_id: str, tenant_id: Optional[str] = None
    ) -> Optional[Dict[str, Any]]: ...
    def list_media_reviews(
        self,
        tenant_id: str,
        asset_id: Optional[str] = None,
        queue: Optional[str] = None,
        state: Optional[str] = None,
        limit: int = 100,
    ) -> List[Dict[str, Any]]: ...
    def transition_media_asset(
        self,
        asset_id: str,
        tenant_id: str,
        expected_states: Sequence[str],
        changes: Dict[str, Any],
    ) -> Optional[Dict[str, Any]]: ...
    def get_feature_flag(self, name: str) -> Optional[Dict[str, Any]]: ...
    def set_feature_flag(
        self, name: str, enabled: bool, actor: str = "", now: Optional[float] = None
    ) -> Dict[str, Any]: ...
    def list_feature_flags(self) -> List[Dict[str, Any]]: ...

    def get_idempotency(self, key: str) -> Optional[Dict[str, Any]]: ...
    def save_idempotency(
        self,
        key: str,
        method: str,
        path: str,
        status: int,
        response: Dict[str, Any],
        body_hash: str = "",
        ttl: int = 86400,
    ) -> None: ...
    def begin_idempotency(
        self,
        key: str,
        method: str,
        path: str,
        body_hash: str,
        *,
        ttl: float,
        lease: float,
        owner: str,
    ) -> Dict[str, Any]: ...
    def finish_idempotency(
        self,
        key: str,
        owner: str,
        status: int,
        response: Dict[str, Any],
        headers: Dict[str, str],
        *,
        ttl: float,
    ) -> bool: ...
    def prune_idempotency(self, before: float) -> int: ...

    def enqueue_job(self, job: Dict[str, Any]) -> Dict[str, Any]: ...
    def claim_job(
        self,
        now: float,
        lease: float = 300,
        skip_tenants: Sequence[str] = (),
    ) -> Optional[Dict[str, Any]]: ...
    def credit_queue_tenants(self, now: float, amount: float = 1.0) -> int: ...
    def complete_job(self, job_id: str) -> None: ...
    def fail_job(self, job_id: str, error: str, retry_at: float) -> None: ...
    def replay_dead_jobs(
        self,
        tenant_id: Optional[str] = None,
        limit: int = 50,
        now: Optional[float] = None,
    ) -> int: ...
    def recover_stale_jobs(self, now: float, lease: float = 300) -> int: ...
    def job_stats(self, tenant_id: Optional[str] = None) -> Dict[str, int]: ...
    def job_aging(
        self, tenant_id: Optional[str] = None
    ) -> Dict[str, Any]: ...
    def list_jobs(
        self,
        limit: int = 50,
        status: Optional[str] = None,
        tenant_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]: ...

    def get_job(
        self, job_id: str, tenant_id: Optional[str] = None
    ) -> Optional[Dict[str, Any]]:
        """One job by id, scoped by tenant the way every admin read is.

        ``None`` covers both "no such job" and "not in this tenant": the admin
        route turns both into one 404 so the console cannot be used to test
        whether an id exists in someone else's scope.
        """
        ...

    def update_job_payload(
        self, job_id: str, payload: Dict[str, Any]
    ) -> Optional[Dict[str, Any]]: ...

    def patch_job_payload(
        self, job_id: str, patch: Dict[str, Any]
    ) -> Optional[Dict[str, Any]]:
        """Merge ``patch`` into the stored payload atomically (#871)."""
        ...

    def renew_job_lease(
        self, job_id: str, now: Optional[float] = None
    ) -> bool:
        """Refresh ``locked_at`` on a running job so recovery skips it (#871)."""
        ...

    def retire_dead_job(
        self,
        job_id: str,
        replacement: Dict[str, Any],
        tenant_id: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """Retire a dead job and enqueue its successor in one transition.

        Returns the successor, or ``None`` when the job was not dead in that
        scope by the time the transition ran. ``None`` is the whole point: two
        confirmed replays racing on the same dead job must produce one
        successor and one audit row, not two, and a check-then-write split
        across three calls cannot promise that.
        """
        ...

    # --------------------------------------------------------------- leases
    def acquire_lease(
        self,
        name: str,
        owner: str,
        ttl_seconds: float,
        now: Optional[float] = None,
    ) -> bool:
        """Take the named single-writer lease for ``ttl_seconds``.

        ``True`` means this call holds it: the name was absent or expired, or
        ``owner`` already held it and this call only moved its deadline.
        ``False`` means a different live owner holds it, and the caller must
        not start its loop this round. ``now`` is injected so a caller and its
        tests share one clock instead of reading the wall twice.
        """

    def release_lease(
        self, name: str, owner: str, now: Optional[float] = None
    ) -> bool:
        """Drop a lease ``owner`` still holds; ``False`` when it holds none.

        An already expired lease is not released: the deadline frees it, and
        the next acquirer overwrites the row. Release never touches a row
        another owner wrote, so it cannot hand a name to the wrong process.
        """

    def lease_holder(
        self, name: str, now: Optional[float] = None
    ) -> Optional[str]:
        """The live owner of ``name``, or ``None`` when nobody holds it.

        ``acquire_lease`` only tells a loser that it lost; naming the holder in
        its skip line needs this read (#509). An expired row is not a holder,
        so the answer agrees with the next ``acquire_lease`` that would take
        the name over.
        """

    def record_webhook_event(
        self,
        provider: str,
        event_id: str,
        tenant_id: str,
        event_type: str,
        payload: Dict[str, Any],
    ) -> bool: ...
    def list_webhook_events(
        self, limit: int = 50, tenant_id: Optional[str] = None
    ) -> List[Dict[str, Any]]: ...

    def save_webhook_endpoint(
        self, endpoint: Dict[str, Any]
    ) -> Dict[str, Any]: ...
    def get_webhook_endpoint(
        self, endpoint_id: str
    ) -> Optional[Dict[str, Any]]: ...
    def list_webhook_endpoints(
        self,
        tenant_id: Optional[str] = None,
        active: Optional[bool] = None,
        limit: int = 100,
    ) -> List[Dict[str, Any]]: ...
    def create_webhook_delivery(
        self, delivery: Dict[str, Any]
    ) -> Dict[str, Any]: ...
    def get_webhook_delivery(
        self, delivery_id: str
    ) -> Optional[Dict[str, Any]]: ...
    def list_webhook_deliveries(
        self,
        tenant_id: Optional[str] = None,
        status: Optional[str] = None,
        endpoint_id: Optional[str] = None,
        since: Optional[float] = None,
        limit: int = 100,
    ) -> List[Dict[str, Any]]: ...
    def update_webhook_delivery(
        self, delivery_id: str, **fields: Any
    ) -> Dict[str, Any]: ...

    def stats(self) -> Dict[str, int]: ...
    def list_data_tenants(self) -> List[str]:
        """Tenant ids that own at least one character, conversation, or memory."""

        ...
    def hard_delete_user_data(
        self,
        user_id: str,
        marker: Optional[Dict[str, Any]] = None,
        *,
        scopes: Optional[Sequence[str]] = None,
    ) -> Dict[str, int]: ...
    def save_embedding(
        self, memory_id: str, model: str, vector: Sequence[float]
    ) -> None: ...
    def get_embeddings(
        self, memory_ids: Sequence[str], model: Optional[str] = None
    ) -> Dict[str, List[float]]: ...
    def exact_embedding_scan(
        self, tenant_id: str, vector: Sequence[float], k: int, *, model: str,
        ef_search: Optional[int] = None,
    ) -> List[Dict[str, Any]]: ...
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
    ) -> Dict[str, Any]: ...
    def drop_embedding_index(
        self, index_name: str, *, concurrent: bool = True
    ) -> bool: ...
    def delete_embeddings(self, memory_ids: Sequence[str]) -> None: ...
    def prune_events(self, before: float, keep_types: Sequence[str] = ()) -> int: ...
    def save_lore_entries(
        self, character_id: str, entries: Sequence[Dict[str, Any]]
    ) -> None: ...
    def list_lore_entries(self, character_id: str) -> List[Dict[str, Any]]: ...
    def prune_jobs(self, before: float, statuses: Sequence[str] = ()) -> int: ...
    def close(self) -> None: ...


# #46: the two refusals every media adapter owes its caller. Both are
# ``ValueError`` - a UNIQUE constraint is a caller error, not a driver fault -
# and both are worded once here so the memory and SQL adapters cannot drift.
_MEDIA_DIGEST_TAKEN = "media digest already stored for this tenant"
_MEDIA_ID_TAKEN = "media asset id already stored for another tenant"


class InMemoryRepository(
    _PersonaVersionStore, _PersonaExperimentStore, _RelationshipStore
):
    """Thread-unsafe in-memory adapter for tests and single-process demos."""

    # Its transaction journal covers the outbox only, not domain collections,
    # so atomic dispatch must not treat it as a durable transaction.
    durable_transactions = False
    # A second process cannot see this adapter's frames or leases (#625).
    shares_state_across_processes = False

    def __init__(
        self,
        *,
        max_ids_per_call: int = DEFAULT_MAX_IDS_PER_CALL,
        max_filter_results: int = DEFAULT_MAX_FILTER_RESULTS,
    ) -> None:
        self.max_ids_per_call = _bulk_bound("max_ids_per_call", max_ids_per_call)
        self.max_filter_results = _bulk_bound(
            "max_filter_results", max_filter_results
        )
        self.characters: Dict[str, Dict[str, Any]] = {}
        self.conversations: Dict[str, Dict[str, Any]] = {}
        self.scenes: Dict[str, Dict[str, Any]] = {}
        self.scene_members: Dict[Tuple[str, str], Dict[str, Any]] = {}
        self.persona_versions: Dict[str, Dict[str, Any]] = {}
        self.persona_experiments: Dict[str, Dict[str, Any]] = {}
        self.persona_exposures: Dict[str, Dict[str, Any]] = {}
        self.messages: Dict[str, List[Dict[str, Any]]] = {}
        self.memories: Dict[str, Memory] = {}
        # (tenant, memory, kind, grantee) -> share row; a revoked row stays
        # here with ``revoked_at`` set, because the grant's history is the
        # record of what a citation saw, not the relic itself.
        self.memory_shares: Dict[Tuple[str, str, str, str], Dict[str, Any]] = {}
        self.deliveries: Dict[str, Dict[str, Any]] = {}
        self.inbox_items: Dict[str, Dict[str, Any]] = {}
        # id -> normalised exemplar row; the bank is keyed by character, and a
        # row carries no user id, so the selection is the only read path.
        self.voice_exemplars: Dict[str, Dict[str, Any]] = {}
        self.relationships: Dict[Tuple[str, str], Dict[str, Any]] = {}
        # P27a (#30): worlds are tenant rows; facts carry visibility and a
        # timeline; knowledge is the explicit edge that turns a private/secret
        # fact visible. ``world_facts_for`` reads all three, never a fact alone.
        self.worlds: Dict[str, Dict[str, Any]] = {}
        self.world_facts: Dict[str, Dict[str, Any]] = {}
        self.character_knowledge: Dict[Tuple[str, str], Dict[str, Any]] = {}
        self.relationship_events: Dict[str, Dict[str, Any]] = {}
        self._relationship_lock = threading.RLock()
        self.states: Dict[str, LarState] = {}
        self.events: List[Dict[str, Any]] = []
        self.proactive: List[Dict[str, Any]] = []
        self.subscriptions: Dict[str, Dict[str, Any]] = {}
        self.transactions: List[Dict[str, Any]] = []
        self.moderation: List[Dict[str, Any]] = []
        self.feature_flags: Dict[str, Dict[str, Any]] = {}
        self.media_assets: Dict[str, Dict[str, Any]] = {}
        self.media_reviews: Dict[str, Dict[str, Any]] = {}
        self.blocks: Dict[Tuple[str, str, str], float] = {}
        self.idempotency: Dict[str, Dict[str, Any]] = {}
        self.jobs: Dict[str, Dict[str, Any]] = {}
        # name -> {"name", "owner", "expires_at"}; the named single-writer
        # leases v23 persists, in the adapter that has no SQL (#508).
        self.leases: Dict[str, Dict[str, Any]] = {}
        # tenant -> {"deficit": float, "updated_at": float}; the persisted
        # balance v17 keeps in queue_tenants, in the adapter that has no SQL.
        self.tenant_deficits: Dict[str, Dict[str, float]] = {}
        self.embeddings: Dict[str, Dict[str, Any]] = {}
        self.webhook_events: Dict[Tuple[str, str], Dict[str, Any]] = {}
        self.webhook_endpoints: Dict[str, Dict[str, Any]] = {}
        self.webhook_deliveries: Dict[str, Dict[str, Any]] = {}
        self.outbox: List[Dict[str, Any]] = []
        self.outbox_consumers: Dict[Tuple[str, str], float] = {}
        self.usage_records: List[Dict[str, Any]] = []
        self.model_prices: Dict[Tuple[str, str], Dict[str, Any]] = {}
        self.proactive_prefs: Dict[Tuple[str, str], Dict[str, Any]] = {}
        self.proactive_decisions: Dict[str, Dict[str, Any]] = {}
        self.proactive_outcomes: Dict[str, Dict[str, Any]] = {}
        self.turn_traces: Dict[str, Dict[str, Any]] = {}
        self.turn_records: Dict[str, Dict[str, Any]] = {}
        self.turn_retrievals: Dict[str, Dict[str, Any]] = {}
        # #625: (tenant, turn, seq) -> frame. Every stored seq carries a
        # frame: there is no seq-0 marker row holding a turn open, and a
        # reader paging from the beginning passes ``after_seq=-1`` because
        # ``list_stream_frames`` returns strictly greater seqs.
        self.stream_frames: Dict[Tuple[str, str, int], Dict[str, Any]] = {}
        self.memory_patterns: Dict[str, Dict[str, Any]] = {}
        self.memory_approvals: Dict[str, Dict[str, Any]] = {}
        self.write_decisions: List[Dict[str, Any]] = []
        self.episodes: Dict[str, Dict[str, Any]] = {}
        self.episode_memories: Dict[str, set] = {}
        self.lore_entries: Dict[str, List[Dict[str, Any]]] = {}
        self._outbox_lock = threading.RLock()
        self._list_lock = threading.RLock()
        self._trace_lock = threading.RLock()
        self._episode_lock = threading.RLock()
        # #47: one global sequence, a per-tenant hash chain.
        self.audit_ledger: List[Dict[str, Any]] = []
        self._audit_lock = threading.RLock()

    def recorded_migrations(self) -> List[Dict[str, Any]]:
        """No migration ledger: this adapter has no schema to repair (#8)."""

        return []

    def record_migration_row(
        self, version: int, name: str, checksum: str, applied_at: float
    ) -> None:  # pragma: no cover - unreachable without a ledger
        raise RuntimeError("the in-memory repository has no migration ledger")

    def set_migration_checksum(
        self, version: int, checksum: str
    ) -> None:  # pragma: no cover - unreachable without a ledger
        raise RuntimeError("the in-memory repository has no migration ledger")

    def pending_migrations(self) -> List[Dict[str, Any]]:
        """Every step is pending: this adapter applies no migrations (#225)."""

        return pending_migration_steps(())

    def save_character(self, character: Dict[str, Any]) -> None:
        value = copy.deepcopy(character)
        value.setdefault("tenant_id", "default")
        self.characters[value["id"]] = value
        self.save_persona_version(
            character_id=value["id"],
            spec=persona_spec_from_card(value.get("card")),
            notes="character saved",
        )

    def get_character(
        self, character_id: str, tenant_id: Optional[str] = None
    ) -> Optional[Dict[str, Any]]:
        character = self.characters.get(character_id)
        if character is None:
            return None
        if (
            tenant_id is not None
            and character.get("tenant_id", "default") != tenant_id
        ):
            return None
        return copy.deepcopy(character)

    def list_characters(
        self, tenant_id: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        values = self.characters.values()
        if tenant_id is not None:
            values = [
                character
                for character in values
                if character.get("tenant_id", "default") == tenant_id
            ]
        return [
            copy.deepcopy(character)
            for character in sorted(values, key=lambda item: item["created_at"])
        ]

    def _stored_conversation_pin(
        self, conversation_id: str, tenant_id: Optional[str] = None
    ) -> Optional[str]:
        row = self.conversations.get(conversation_id) or {}
        if tenant_id is not None and str(row.get("tenant_id") or "default") != str(tenant_id):
            return None
        return row.get("persona_version_id")

    def save_conversation(self, conversation: Dict[str, Any]) -> None:
        value = copy.deepcopy(conversation)
        value.setdefault("tenant_id", "default")
        value["persona_version_id"] = self._resolve_conversation_pin(value)
        with self._list_lock:
            self.conversations[value["id"]] = value

    def save_conversation_turn(
        self, conversation_id: str, *, tenant_id: str, turn: int
    ) -> bool:
        """Persist only the turn counter, preserving any concurrent pin write.

        A legacy row whose pin is still ``NULL`` is pinned to the character's
        latest version in the same locked step; an explicit upgrade can never
        be overwritten by a stale conversation snapshot.
        """

        with self._list_lock:
            row = self.conversations.get(str(conversation_id))
            if row is None:
                return False
            if str(row.get("tenant_id") or "default") != str(tenant_id):
                return False
            updated = copy.deepcopy(row)
            updated["turn"] = int(turn)
            if updated.get("persona_version_id") is None:
                versions = self.list_persona_versions(row["character_id"])
                if versions:
                    updated["persona_version_id"] = versions[-1]["id"]
            self.conversations[str(conversation_id)] = updated
            return True

    def compare_and_set_conversation_persona(
        self, conversation_id: str, *, tenant_id: str,
        expected: Optional[str], target: str,
    ) -> bool:
        with self._list_lock:
            row = self.conversations.get(conversation_id)
            if row is None:
                return False
            if str(row.get("tenant_id") or "default") != str(tenant_id):
                return False
            if row.get("persona_version_id") != expected:
                return False
            updated = copy.deepcopy(row)
            updated["persona_version_id"] = target
            self.conversations[conversation_id] = updated
            return True

    def bulk_upgrade_conversation_persona(
        self, character_id: str, *, tenant_id: str,
        expected: Mapping[str, Optional[str]], target: str,
    ) -> bool:
        with self._list_lock:
            rows = {}
            for conversation_id, pin in expected.items():
                row = self.conversations.get(str(conversation_id))
                if (row is None
                        or str(row.get("tenant_id") or "default") != str(tenant_id)
                        or row.get("character_id") != character_id
                        or row.get("persona_version_id") != pin):
                    return False
                rows[str(conversation_id)] = row
            for conversation_id, row in rows.items():
                updated = copy.deepcopy(row)
                updated["persona_version_id"] = target
                self.conversations[conversation_id] = updated
            return True

    def _persona_get(self, version_id: str) -> Optional[Dict[str, Any]]:
        return copy.deepcopy(self.persona_versions.get(version_id))

    def _persona_rows(self, character_id: str) -> List[Dict[str, Any]]:
        return [copy.deepcopy(row) for row in self.persona_versions.values()
                if row["character_id"] == character_id]

    def _persona_find(
        self, character_id: str, spec_hash: str
    ) -> Optional[Dict[str, Any]]:
        for row in self.persona_versions.values():
            if (row["character_id"] == character_id and row["spec_hash"] == spec_hash
                    and not row["notes"].startswith("rollback:")):
                return copy.deepcopy(row)
        return None

    def _persona_insert(self, record: Dict[str, Any]) -> None:
        self.persona_versions[record["id"]] = copy.deepcopy(record)

    def _experiment_rows(self, character_id: str) -> List[Dict[str, Any]]:
        return [
            copy.deepcopy(row)
            for row in self.persona_experiments.values()
            if row["character_id"] == character_id
        ]

    def _experiment_find(
        self, character_id: str, name: str
    ) -> Optional[Dict[str, Any]]:
        for row in self.persona_experiments.values():
            if row["character_id"] == character_id and row["name"] == name:
                return copy.deepcopy(row)
        return None

    def _experiment_insert(self, record: Dict[str, Any]) -> None:
        if self._experiment_find(
            record["character_id"], record["name"]
        ) is not None:
            return
        self.persona_experiments[record["id"]] = copy.deepcopy(record)

    def _exposure_find(
        self, experiment_id: str, conversation_id: str
    ) -> Optional[Dict[str, Any]]:
        for row in self.persona_exposures.values():
            if (
                row["experiment_id"] == experiment_id
                and row["conversation_id"] == conversation_id
            ):
                return copy.deepcopy(row)
        return None

    def _exposure_rows(self, experiment_id: str) -> List[Dict[str, Any]]:
        return [
            copy.deepcopy(row)
            for row in self.persona_exposures.values()
            if row["experiment_id"] == experiment_id
        ]

    def _exposure_insert(self, record: Dict[str, Any]) -> None:
        if self._exposure_find(
            record["experiment_id"], record["conversation_id"]
        ) is None:
            self.persona_exposures[record["id"]] = copy.deepcopy(record)

    def get_conversation(
        self, conversation_id: str, tenant_id: Optional[str] = None
    ) -> Optional[Dict[str, Any]]:
        conversation = self.conversations.get(conversation_id)
        if conversation is None:
            return None
        if (
            tenant_id is not None
            and conversation.get("tenant_id", "default") != tenant_id
        ):
            return None
        return copy.deepcopy(conversation)

    def list_conversations(
        self, character_id: Optional[str] = None, tenant_id: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        values = list(self.conversations.values())
        if character_id is not None:
            values = [value for value in values if value["character_id"] == character_id]
        if tenant_id is not None:
            values = [
                value
                for value in values
                if value.get("tenant_id", "default") == tenant_id
            ]
        return [
            copy.deepcopy(value)
            for value in sorted(values, key=lambda item: item["created_at"])
        ]

    def save_scene(self, scene: Dict[str, Any]) -> Dict[str, Any]:
        value = _normalise_scene(scene)
        if self.get_conversation(value["conversation_id"]) is None:
            raise BadRequest("scene conversation does not exist")
        self.scenes[value["id"]] = value
        return copy.deepcopy(value)

    def get_scene(
        self, scene_id: str, *, tenant_id: Optional[str] = None
    ) -> Optional[Dict[str, Any]]:
        scene = self.scenes.get(str(scene_id))
        if scene is None:
            return None
        if tenant_id is not None:
            conversation = self.conversations.get(scene["conversation_id"]) or {}
            if conversation.get("tenant_id", "default") != tenant_id:
                return None
        return copy.deepcopy(scene)

    def list_scenes(
        self,
        *,
        conversation_id: Optional[str] = None,
        tenant_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        values = [dict(scene) for scene in self.scenes.values()]
        if conversation_id is not None:
            values = [
                value
                for value in values
                if value["conversation_id"] == conversation_id
            ]
        if tenant_id is not None:
            values = [
                value
                for value in values
                if (self.conversations.get(value["conversation_id"]) or {}).get(
                    "tenant_id", "default"
                )
                == tenant_id
            ]
        values.sort(key=lambda value: (value["created_at"], value["id"]))
        return values

    def join_scene(
        self,
        scene_id: str,
        character_id: str,
        role: str = "cast",
        now: Optional[float] = None,
        *,
        tenant_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        if self.get_scene(scene_id, tenant_id=tenant_id) is None:
            raise BadRequest("scene does not exist")
        if self.get_character(character_id, tenant_id=tenant_id) is None:
            raise BadRequest("scene character does not exist")
        row = _normalise_scene_member(scene_id, character_id, role, now)
        existing = self.scene_members.get((scene_id, character_id))
        if existing is not None:
            # Replaying a join is idempotent: keep the first ``joined_at`` so
            # the cast order does not move, and update only the role.
            row["joined_at"] = existing["joined_at"]
        self.scene_members[(scene_id, character_id)] = row
        return copy.deepcopy(row)

    def list_scene_members(
        self, scene_id: str, *, tenant_id: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        if self.get_scene(scene_id, tenant_id=tenant_id) is None:
            return []
        rows = [
            dict(row)
            for row in self.scene_members.values()
            if row["scene_id"] == scene_id
        ]
        rows.sort(key=lambda row: (row["joined_at"], row["character_id"]))
        return rows

    def remove_scene_member(
        self, scene_id: str, character_id: str, *, tenant_id: Optional[str] = None
    ) -> bool:
        if self.get_scene(scene_id, tenant_id=tenant_id) is None:
            return False
        return self.scene_members.pop((scene_id, character_id), None) is not None

    def append_message(self, message: Dict[str, Any]) -> None:
        self.messages.setdefault(message["conversation_id"], []).append(
            copy.deepcopy(message)
        )

    def append_message_if_conversation_exists(
        self, message: Dict[str, Any]
    ) -> bool:
        """Append only while the conversation row is still there (#582).

        The check and the append are one critical section, so an erase that
        runs between them cannot land the message afterwards: whichever takes
        ``_list_lock`` first, the erase either sees the message and pops it
        with its conversation, or removes the conversation first and the
        append refuses. ``hard_delete_user_data`` pops both under this same
        lock, which is what makes the pair an operation rather than a window.
        """

        conversation_id = message["conversation_id"]
        with self._list_lock:
            if conversation_id not in self.conversations:
                return False
            self.messages.setdefault(conversation_id, []).append(
                copy.deepcopy(message)
            )
            return True

    def list_messages(self, conversation_id: str) -> List[Dict[str, Any]]:
        return [copy.deepcopy(message) for message in self.messages.get(conversation_id, [])]

    def replace_messages(
        self, conversation_id: str, messages: Sequence[Dict[str, Any]]
    ) -> bool:
        """Replace the list only while the conversation row is still there.

        ``#583``: ``regenerate`` reads the conversation and its messages, then
        writes the list back after the model call. An erase that lands in that
        window takes the conversation row and its messages with it, and an
        unguarded write would put the messages back into a conversation the
        subject has already erased -- readable through ``list_messages`` and
        the DSAR export.

        The check and the write are one critical section over the same lock
        ``hard_delete_user_data`` takes, so the erase either runs first (and
        this call answers ``False``) or runs after the replaced list (and pops
        it with the conversation). A missing conversation is not an error the
        store raises: the caller decides what to report, which is why this
        returns a boolean rather than throwing.
        """

        with self._list_lock:
            if conversation_id not in self.conversations:
                return False
            self.messages[conversation_id] = [
                copy.deepcopy(message) for message in messages
            ]
            return True

    def save_memory(
        self, memory: Memory | Mapping[str, Any], *, require_evidence: bool = False
    ) -> None:
        memory = _memory_input(memory)
        if require_evidence:
            _assert_evidence(memory)
        self.memories[memory.id] = Memory.from_dict(memory.to_dict())

    def save_memory_if_present(self, memory: Memory) -> bool:
        """Update one relic only while the row exists; never insert it (#606).

        ``save_memory`` is an upsert, so a write that races an erase would put
        the row back. The rollback undo needs to tell "I changed this row" from
        "my write landed after the erase removed it": the return value is that
        answer, and a ``False`` means the caller wrote nothing to undo.
        """

        with self._list_lock:
            if memory.id not in self.memories:
                return False
            self.memories[memory.id] = Memory.from_dict(memory.to_dict())
            return True

    def grant_share(
        self,
        *,
        tenant_id: str,
        memory_id: str,
        grantee_kind: str,
        grantee_id: str,
        granted_by: str,
        now: Optional[float] = None,
    ) -> None:
        _assert_share_fields(tenant_id, memory_id, grantee_kind, grantee_id)
        # #477: a grant is a permission over a relic the caller's tenant can
        # resolve. Without this check a missing id mints a permission for a
        # relic that does not exist.
        if self.get_memory(memory_id, tenant_id=tenant_id) is None:
            raise KeyError(memory_id)
        # The tenant is part of a grant's identity (ADR 0011, decision 1): an
        # existing row for the same (relic, grantee) belongs to one tenant and
        # is never adopted by another. The unique key is not tenant-scoped, so
        # the refusal has to be explicit here as it is in the SQL adapters.
        for (row_tenant, row_memory, row_kind, row_grantee) in self.memory_shares:
            if (
                row_memory == memory_id
                and row_kind == grantee_kind
                and row_grantee == grantee_id
                and row_tenant != tenant_id
            ):
                raise KeyError(memory_id)
        key = (tenant_id, memory_id, grantee_kind, grantee_id)
        stamp = time.time() if now is None else now
        existing = self.memory_shares.get(key)
        if existing is None:
            self.memory_shares[key] = {
                "id": uuid.uuid4().hex,
                "tenant_id": tenant_id,
                "memory_id": memory_id,
                "grantee_kind": grantee_kind,
                "grantee_id": grantee_id,
                "granted_by": granted_by,
                "granted_at": stamp,
                "revoked_at": None,
            }
            return
        existing["granted_by"] = granted_by
        existing["granted_at"] = stamp
        existing["revoked_at"] = None

    def revoke_share(
        self,
        *,
        tenant_id: str,
        memory_id: str,
        grantee_kind: str,
        grantee_id: str,
        now: Optional[float] = None,
    ) -> bool:
        _assert_share_fields(tenant_id, memory_id, grantee_kind, grantee_id)
        row = self.memory_shares.get((tenant_id, memory_id, grantee_kind, grantee_id))
        if row is None or row["revoked_at"] is not None:
            return False
        row["revoked_at"] = time.time() if now is None else now
        return True

    def list_shares(
        self,
        *,
        tenant_id: str,
        memory_id: Optional[str] = None,
        grantee_kind: Optional[str] = None,
        grantee_id: Optional[str] = None,
        include_revoked: bool = False,
    ) -> List[Dict[str, Any]]:
        rows = []
        for row in self.memory_shares.values():
            if row["tenant_id"] != tenant_id:
                continue
            if memory_id is not None and row["memory_id"] != memory_id:
                continue
            if grantee_kind is not None and row["grantee_kind"] != grantee_kind:
                continue
            if grantee_id is not None and row["grantee_id"] != grantee_id:
                continue
            if not include_revoked and row["revoked_at"] is not None:
                continue
            rows.append(dict(row))
        rows.sort(key=lambda row: (row["granted_at"], row["id"]))
        return rows

    def record_delivery(
        self, decision_id: str, channel: str, dedupe_key: str,
        now: Optional[float] = None, *, tenant_id: Optional[str] = None,
        user_id: Optional[str] = None, character_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        row = _delivery_row(
            decision_id, channel, dedupe_key, now, tenant_id, user_id, character_id
        )
        existing = next(
            (dict(item) for item in self.deliveries.values()
             if item["dedupe_key"] == dedupe_key),
            None,
        )
        if existing is not None:
            return _replayed_delivery(existing, decision_id, channel, dedupe_key)
        self.deliveries[row["id"]] = row
        return dict(row)

    def suppress_delivery(
        self, decision_id: str, channel: str, dedupe_key: str, reason: str,
        now: Optional[float] = None, *, tenant_id: Optional[str] = None,
        user_id: Optional[str] = None, character_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("reason must be a non-empty string")
        row = _delivery_row(
            decision_id, channel, dedupe_key, now, tenant_id, user_id,
            character_id, state="suppressed", attempts=0, last_error=reason,
        )
        existing = next(
            (dict(item) for item in self.deliveries.values()
             if item["dedupe_key"] == dedupe_key),
            None,
        )
        if existing is not None:
            return _replayed_delivery(existing, decision_id, channel, dedupe_key)
        self.deliveries[row["id"]] = row
        return dict(row)

    def get_delivery(
        self, delivery_id: str, *, tenant_id: Optional[str] = None
    ) -> Optional[Dict[str, Any]]:
        row = self.deliveries.get(str(delivery_id))
        if row is None or (tenant_id is not None and row["tenant_id"] != tenant_id):
            return None
        return dict(row)

    def list_deliveries(
        self, state: Optional[str] = None, *, tenant_id: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        if state is not None and state not in DELIVERY_STATES:
            raise ValueError(f"state must be one of {DELIVERY_STATES}")
        rows = [
            dict(row)
            for row in self.deliveries.values()
            if (state is None or row["state"] == state)
            and (tenant_id is None or row["tenant_id"] == tenant_id)
        ]
        rows.sort(key=lambda row: (-row["created_at"], row["id"]))
        return rows

    def save_inbox_item(self, item: Dict[str, Any]) -> Dict[str, Any]:
        row = _normalise_inbox_item(item)
        for existing in self.inbox_items.values():
            if (
                existing["tenant_id"] == row["tenant_id"]
                and existing["user_id"] == row["user_id"]
                and existing["decision_id"] == row["decision_id"]
            ):
                existing["character_id"] = row["character_id"]
                return dict(existing)
        self.inbox_items[row["id"]] = row
        return dict(row)

    def get_inbox_item(
        self,
        inbox_id: str,
        *,
        tenant_id: Optional[str] = None,
        user_id: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        row = self.inbox_items.get(str(inbox_id))
        if row is None:
            return None
        if tenant_id is not None and row["tenant_id"] != tenant_id:
            return None
        if user_id is not None and row["user_id"] != user_id:
            return None
        return dict(row)

    def list_inbox_items(
        self,
        *,
        tenant_id: str,
        user_id: str,
        state: Optional[str] = None,
        now: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        stamp = time.time() if now is None else float(now)
        rows = [
            dict(row)
            for row in self.inbox_items.values()
            if row["tenant_id"] == tenant_id and row["user_id"] == user_id
        ]
        visible = _filter_inbox(rows, state, stamp)
        visible.sort(key=lambda row: (-row["created_at"], row["id"]))
        return visible
    def save_exemplar(self, exemplar: Dict[str, Any]) -> Dict[str, Any]:
        row = _normalise_exemplar(exemplar)
        existing = self.voice_exemplars.get(row["id"])
        if existing is not None and existing.get("character_id") != row["character_id"]:
            raise ExemplarIdConflict(row["id"], existing.get("character_id"))
        self.voice_exemplars[row["id"]] = row
        return dict(row)

    def get_exemplar(self, exemplar_id: str) -> Optional[Dict[str, Any]]:
        row = self.voice_exemplars.get(str(exemplar_id))
        return None if row is None else dict(row)

    def list_exemplars(
        self, character_id: str, *, include_unconsented: bool = False
    ) -> List[Dict[str, Any]]:
        rows = [
            dict(row)
            for row in self.voice_exemplars.values()
            if row["character_id"] == character_id
            and (include_unconsented or row["consent"])
        ]
        rows.sort(key=lambda row: (row["created_at"], row["id"]))
        return rows

    def select_exemplars(
        self,
        character_id: str,
        scene: str,
        k: int = 3,
        token_budget: int = 256,
        *,
        embedder: Optional[Any] = None,
    ) -> List[Dict[str, Any]]:
        return _rank_exemplars(
            self.list_exemplars(character_id), scene, k, token_budget, embedder
        )

    def mark_inbox_read(
        self, inbox_id: str, *, now: Optional[float] = None
    ) -> bool:
        row = self.inbox_items.get(str(inbox_id))
        if row is None or row["state"] in ("read", "dismissed", "started"):
            return False
        stamp = time.time() if now is None else float(now)
        if row["read_at"] is None:
            row["read_at"] = stamp
        row["state"] = "read"
        return True

    def dismiss_inbox_item(
        self, inbox_id: str, *, now: Optional[float] = None
    ) -> bool:
        row = self.inbox_items.get(str(inbox_id))
        if row is None or row["state"] == "dismissed":
            return False
        stamp = time.time() if now is None else float(now)
        if row["dismissed_at"] is None:
            row["dismissed_at"] = stamp
        row["state"] = "dismissed"
        return True

    def snooze_inbox_item(
        self, inbox_id: str, until: float, *, now: Optional[float] = None
    ) -> bool:
        row = self.inbox_items.get(str(inbox_id))
        if row is None or row["state"] in ("dismissed", "started"):
            return False
        stamp = time.time() if now is None else float(now)
        until = float(until)
        if until <= stamp:
            raise ValueError("until must be after now")
        row["snoozed_until"] = until
        row["state"] = "snoozed"
        return True

    def get_memory(
        self, memory_id: str, *, tenant_id: Optional[str] = None
    ) -> Optional[Memory]:
        memory = self.memories.get(memory_id)
        if memory is None:
            return None
        if tenant_id is not None:
            owner = memory_tenant(
                memory,
                lambda character_id: (
                    self.characters.get(character_id) or {}
                ).get("tenant_id"),
            )
            if owner != tenant_id:
                return None
        return _MemoryView.from_dict(memory.to_dict())

    def bulk_patch(
        self, *, tenant_id: str, ids: Sequence[str], patch: Mapping[str, Any]
    ) -> Dict[str, Any]:
        requested = _bulk_requested(tenant_id, ids, self.max_ids_per_call)
        clean = _bulk_patch_fields(patch)
        with self._list_lock:
            missing = [
                memory_id for memory_id in requested
                if self.get_memory(memory_id, tenant_id=tenant_id) is None
            ]
            if missing:
                return _bulk_result(not_found=missing)
            before = {
                memory_id: copy.deepcopy(self.memories[memory_id])
                for memory_id in requested
            }
            try:
                for memory_id in requested:
                    memory = self.memories[memory_id]
                    _apply_bulk_patch(memory, clean)
                    self.save_memory(memory)
            except BaseException:
                self.memories.update(before)
                raise
        return _bulk_result(updated=requested)

    def bulk_delete(
        self, *, tenant_id: str, ids: Sequence[str]
    ) -> Dict[str, Any]:
        requested = _bulk_requested(tenant_id, ids, self.max_ids_per_call)
        with self._list_lock:
            missing = [
                memory_id for memory_id in requested
                if self.get_memory(memory_id, tenant_id=tenant_id) is None
            ]
            if missing:
                return _bulk_result(not_found=missing)
            memories = {
                memory_id: copy.deepcopy(self.memories[memory_id])
                for memory_id in requested
            }
            embeddings = {
                memory_id: copy.deepcopy(self.embeddings[memory_id])
                for memory_id in requested
                if memory_id in self.embeddings
            }
            shares = copy.deepcopy(self.memory_shares)
            try:
                for memory_id in requested:
                    self.delete_memory(memory_id)
            except BaseException:
                self.memories.update(memories)
                self.embeddings.update(embeddings)
                self.memory_shares = shares
                raise
        return _bulk_result(deleted=requested)

    def get_memories(
        self, memory_ids: Sequence[str], *, tenant_id: Optional[str]
    ) -> Dict[str, Memory]:
        result: Dict[str, Memory] = {}
        for memory_id in dict.fromkeys(str(item) for item in memory_ids):
            memory = self.get_memory(memory_id, tenant_id=tenant_id)
            if memory is not None:
                result[memory_id] = memory
        return result

    def list_memories(
        self,
        character_id: Optional[str] = None,
        branch: Optional[str] = None,
        include_all: bool = False,
        as_of: Optional[float] = None,
        shared_ids: Optional[Iterable[str]] = None,
        tenant_id: Optional[str] = None,
    ) -> List[Memory]:
        result = []
        shared = frozenset(
            str(memory_id)
            for memory_id in (shared_ids or ())
            if isinstance(memory_id, str) and memory_id.strip()
        )
        # Without a declared tenant there is no row to bind the grant to, so
        # the supplied ids admit nothing. The set is a hint from the caller;
        # the live share row is the authority.
        read_tenant = tenant_id if character_id is not None else None
        # Snapshot the values view first: ``save_memory`` can run on another
        # thread (async extraction) and mutating a dict mid-iteration raises
        # ``RuntimeError: dictionary changed size during iteration`` (#150).
        for memory in list(self.memories.values()):
            if (
                character_id is not None
                and memory.meta.get("character_id") != character_id
                and not self._shared_memory_readable(
                    memory, shared, read_tenant, character_id
                )
            ):
                continue
            if branch is not None and memory.branch_id != branch:
                continue
            if as_of is not None:
                # A tombstone and a quarantined write are refusals, not windows:
                # both hide the relic at every instant. ``include_all`` is the
                # explicit "every status" read.
                if not include_all and memory.status in (
                    "tombstoned",
                    "quarantined",
                ):
                    continue
                if not memory.is_valid_at(as_of):
                    continue
            elif not include_all and memory.status != "active":
                continue
            result.append(Memory.from_dict(memory.to_dict()))
        result.sort(key=lambda item: (item.status != "active", -item.importance))
        return result

    def _shared_memory_readable(
        self,
        memory: Memory,
        shared: frozenset,
        tenant_id: Optional[str],
        character_id: str,
    ) -> bool:
        """Whether a caller-supplied shared id survives the admission checks.

        The id must be in the set, the row must belong to the caller's tenant,
        and a live share in that tenant must name this character as grantee.
        Anything else is refused rather than read.
        """

        if not shared or tenant_id is None or not character_id:
            return False
        if memory.id not in shared:
            return False
        row = self.memory_shares.get(
            (tenant_id, memory.id, "character", character_id)
        )
        if row is None or row["revoked_at"] is not None:
            return False
        return (
            memory_tenant(
                memory,
                lambda owner: (self.characters.get(owner) or {}).get("tenant_id"),
            )
            == tenant_id
        )

    # ---------------------------------------------------- write decisions
    def save_write_decision(self, decision: Dict[str, Any]) -> Dict[str, Any]:
        value = _normalize_write_decision(decision)
        existing = {row["id"]: row for row in self.write_decisions}
        existing[value["id"]] = copy.deepcopy(value)
        self.write_decisions = [existing[key] for key in sorted(existing)]
        return copy.deepcopy(value)

    def list_write_decisions(
        self,
        tenant_id: Optional[str] = None,
        action: Optional[str] = None,
        memory_id: Optional[str] = None,
        limit: int = 1000,
    ) -> List[Dict[str, Any]]:
        rows = [
            copy.deepcopy(row)
            for row in self.write_decisions
            if (tenant_id is None or row["tenant_id"] == tenant_id)
            and (action is None or row["action"] == action)
            and (memory_id is None or row["memory_id"] == memory_id)
        ]
        rows.sort(key=lambda row: (row["created_at"], row["id"]), reverse=True)
        rows = rows[: max(0, int(limit))]
        # Same shape as the SQLite adapter: ``scores`` decoded, no raw JSON.
        for row in rows:
            row["scores"] = json.loads(row.pop("scores_json") or "{}")
        return rows

    # ------------------------------------------------------------- episodes
    def save_episode(self, episode: Dict[str, Any]) -> Dict[str, Any]:
        value = _normalize_episode(episode)
        # ``_normalize_episode`` serialises ``meta`` for the SQL adapters; the
        # in-memory one hands rows back decoded, like SQLite and Postgres do.
        value["meta"] = json.loads(value["meta"])
        with self._episode_lock:
            self.episodes[value["id"]] = copy.deepcopy(value)
        return copy.deepcopy(value)

    def get_episode(self, episode_id: str) -> Optional[Dict[str, Any]]:
        episode = self.episodes.get(episode_id)
        return copy.deepcopy(episode) if episode else None

    def list_episodes(
        self, conversation_id: str, tenant_id: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        rows = [
            copy.deepcopy(row)
            for row in self.episodes.values()
            if row["conversation_id"] == conversation_id
            and (tenant_id is None or row["tenant_id"] == tenant_id)
        ]
        rows.sort(key=lambda row: row["ordinal"])
        return rows

    def delete_episodes(
        self, conversation_id: str, tenant_id: Optional[str] = None
    ) -> int:
        with self._episode_lock:
            doomed = [
                episode_id
                for episode_id, row in self.episodes.items()
                if row["conversation_id"] == conversation_id
                and (tenant_id is None or row["tenant_id"] == tenant_id)
            ]
            for episode_id in doomed:
                self.episodes.pop(episode_id, None)
                self.episode_memories.pop(episode_id, None)
        return len(doomed)

    def link_episode_memory(self, episode_id: str, memory_id: str) -> None:
        with self._episode_lock:
            self.episode_memories.setdefault(episode_id, set()).add(memory_id)

    def list_episode_memories(self, episode_id: str) -> List[str]:
        return sorted(self.episode_memories.get(episode_id, set()))

    def delete_memory(self, memory_id: str) -> bool:
        """Hard delete one relic, its derived embedding and its grants."""

        with self._list_lock:
            removed = self.memories.pop(str(memory_id), None) is not None
            self.embeddings.pop(str(memory_id), None)
            for key in [
                key for key in self.memory_shares if key[1] == str(memory_id)
            ]:
                del self.memory_shares[key]
            return removed

    def save_relationship(self, relationship: Dict[str, Any]) -> None:
        record = _relationship_record(relationship)
        self.relationships[(record["character_id"], record["user_id"])] = record

    def get_relationship(self, character_id: str, user_id: str) -> Optional[Dict[str, Any]]:
        relationship = self.relationships.get((character_id, user_id))
        return _relationship_record(relationship) if relationship else None

    def _relationship_event_rows(
        self, character_id: str, user_id: str
    ) -> List[Dict[str, Any]]:
        return [copy.deepcopy(row) for row in self.relationship_events.values()
                if row["character_id"] == character_id and row["user_id"] == user_id]

    def _relationship_event_seen(
        self, character_id: str, user_id: str, source_turn: int,
        conversation_id: Optional[str] = None,
    ) -> bool:
        return any(
            row["character_id"] == character_id
            and row["user_id"] == user_id
            and row.get("type") != RELATIONSHIP_RESET_EVENT
            and row["source_turn"] == source_turn
            and row.get("conversation_id") == conversation_id
            for row in self.relationship_events.values()
        )

    def _insert_relationship_event(self, event: Dict[str, Any]) -> None:
        self.relationship_events[event["id"]] = copy.deepcopy(event)

    # ------------------------------------------------------- world knowledge
    def save_world(self, world: Dict[str, Any]) -> Dict[str, Any]:
        value = _world_row(world)
        with self._list_lock:
            self.worlds[value["id"]] = copy.deepcopy(value)
        return copy.deepcopy(value)

    def get_world(self, world_id: str, tenant_id: Optional[str] = None) -> Optional[Dict[str, Any]]:
        world = self.worlds.get(world_id)
        if world is None or (tenant_id is not None and world["tenant_id"] != tenant_id):
            return None
        return copy.deepcopy(world)

    def save_world_fact(
        self, fact: Dict[str, Any], *, tenant_id: str
    ) -> Dict[str, Any]:
        value = _world_fact_row(fact)
        # #30 review: the world lookup carries the tenant, so a caller cannot
        # attach a fact to another tenant's world by guessing its id. The same
        # message covers "absent" and "not yours" on purpose.
        if self.get_world(value["world_id"], tenant_id=tenant_id) is None:
            raise BadRequest("unknown world_id")
        with self._list_lock:
            self.world_facts[value["id"]] = copy.deepcopy(value)
        return copy.deepcopy(value)

    def _world_visible(
        self, fact: Dict[str, Any], tenant_id: str, world_id: Optional[str]
    ) -> bool:
        world = self.worlds.get(fact["world_id"])
        return bool(
            world is not None
            and world["tenant_id"] == tenant_id
            and (world_id is None or fact["world_id"] == world_id)
        )

    def list_world_facts(
        self, world_id: str, *, tenant_id: str
    ) -> List[Dict[str, Any]]:
        return _timeline_order([
            copy.deepcopy(fact) for fact in self.world_facts.values()
            if fact["world_id"] == world_id
            and self._world_visible(fact, tenant_id, world_id)
        ])

    def save_character_knowledge(self, knowledge: Dict[str, Any]) -> Dict[str, Any]:
        value = _knowledge_row(knowledge)
        with self._list_lock:
            self.character_knowledge[(value["character_id"], value["fact_id"])] = value
        return copy.deepcopy(value)

    def list_character_knowledge(self, character_id: str) -> List[Dict[str, Any]]:
        rows = [copy.deepcopy(row) for (owner, _), row in self.character_knowledge.items()
                if owner == character_id]
        rows.sort(key=lambda row: row["fact_id"])
        return rows

    def can_know(
        self, character_id: str, fact_id: str, as_of: float, *, tenant_id: str
    ) -> bool:
        fact = self.world_facts.get(fact_id)
        if fact is None or not self._world_visible(fact, tenant_id, None):
            return False
        edge = self.character_knowledge.get((character_id, fact_id))
        return _fact_known(fact, bool(edge and edge["knows"]), float(as_of))

    def world_facts_for(
        self,
        character_id: str,
        as_of: float,
        *,
        tenant_id: str,
        world_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        moment = float(as_of)
        rows = [copy.deepcopy(fact) for fact in self.world_facts.values()
                if self._world_visible(fact, tenant_id, world_id)
                and _fact_known(fact, bool(
                    (edge := self.character_knowledge.get((character_id, fact["id"])))
                    and edge["knows"]), moment)]
        return _timeline_order(rows)

    def world_facts_hidden_for(
        self,
        character_id: str,
        as_of: float,
        *,
        tenant_id: str,
        world_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """The complement of :meth:`world_facts_for` (#30 P27e).

        The output guard needs the facts a character may *not* know, and it
        must never be the set-difference of two queries computed elsewhere:
        the same rule, applied to the same rows, is what keeps the two sides
        from drifting apart.
        """

        moment = float(as_of)
        rows = []
        for fact in self.world_facts.values():
            if not self._world_visible(fact, tenant_id, world_id):
                continue
            edge = self.character_knowledge.get((character_id, fact["id"]))
            if _fact_known(fact, bool(edge and edge["knows"]), moment):
                continue
            rows.append(copy.deepcopy(fact))
        return _timeline_order(rows)

    def save_state(self, state: LarState) -> None:
        self.states[state.lar_id] = LarState.from_dict(state.to_dict())

    def get_state(self, lar_id: str) -> Optional[LarState]:
        state = self.states.get(lar_id)
        return LarState.from_dict(state.to_dict()) if state else None

    def append_event(self, event: Dict[str, Any]) -> Dict[str, Any]:
        value = _identified(event, "evt_")
        with self._list_lock:
            self.events.append(value)
        return copy.deepcopy(value)

    def append_audit(self, entry: Dict[str, Any]) -> Dict[str, Any]:
        tenant_id, event_type, actor, payload = _audit_entry_value(entry)
        with self._audit_lock:
            tail = GENESIS
            for row in reversed(self.audit_ledger):
                if row["tenant_id"] == tenant_id:
                    tail = row["hash"]
                    break
            seq = self.audit_ledger[-1]["seq"] + 1 if self.audit_ledger else 1
            row = make_entry(
                seq=seq,
                tenant_id=tenant_id,
                event_type=event_type,
                actor=actor,
                payload=payload,
                prev_hash=tail,
                created_at=entry.get("created_at"),
            )
            self.audit_ledger.append(row)
        return copy.deepcopy(row)

    def iter_audit(
        self,
        from_seq: int = 1,
        to_seq: Optional[int] = None,
        tenant_id: Optional[str] = None,
        limit: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        with self._audit_lock:
            rows = [
                copy.deepcopy(row)
                for row in self.audit_ledger
                if row["seq"] >= int(from_seq)
                and (to_seq is None or row["seq"] <= int(to_seq))
                and (tenant_id is None or row["tenant_id"] == tenant_id)
            ]
        rows.sort(key=lambda row: row["seq"])
        return rows[: int(limit)] if limit is not None else rows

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
        values = self.events
        if since is not None:
            values = [
                event
                for event in values
                if float(event.get("created_at") or 0.0) >= float(since)
            ]
        if until is not None:
            values = [
                event
                for event in values
                if float(event.get("created_at") or 0.0) <= float(until)
            ]
        if event_type is not None:
            values = [event for event in values if event.get("type") == event_type]
        if subject is not None:
            values = [
                event
                for event in values
                if (event.get("payload") or {}).get("subject") == subject
            ]
        if actions is not None:
            allowed = set(actions)
            values = [
                event
                for event in values
                if (event.get("payload") or {}).get("action") in allowed
            ]
        if owner_id is not None:
            conversation_ids = {
                conversation_id
                for conversation_id, conversation in self.conversations.items()
                if conversation.get("user_id") == owner_id
            }
            values = [
                event
                for event in values
                if event.get("session_id") in conversation_ids
                or (event.get("payload") or {}).get("user_id") == owner_id
            ]
        elif session_id is not None:
            values = [event for event in values if event.get("session_id") == session_id]
        return [copy.deepcopy(event) for event in values[-limit:]][::-1]

    def append_proactive(self, event: Dict[str, Any]) -> None:
        stored = _identified(event, "pro_")
        with self._list_lock:
            self.proactive.append(stored)
        if stored.get("kind") == "decision" and stored.get("user_id") \
                and stored.get("character_id"):
            character = self.get_character(str(stored["character_id"]))
            self.log_proactive_decision(_proactive_ledger_record(
                stored, str((character or {}).get("tenant_id") or "default")
            ))

    def reserve_proactive(self, event: Dict[str, Any]) -> bool:
        value = _identified(event, "pro_")
        with self._list_lock:
            if any(row.get("id") == value["id"] for row in self.proactive):
                return False
            self.proactive.append(copy.deepcopy(value))
            return True

    def release_proactive(self, event_id: str) -> None:
        with self._list_lock:
            self.proactive[:] = [
                row for row in self.proactive if row.get("id") != event_id
            ]

    def list_proactive(self, character_id: str, limit: int = 50) -> List[Dict[str, Any]]:
        if limit <= 0:
            return []
        values = [
            event for event in self.proactive if event.get("character_id") == character_id
        ]
        return [copy.deepcopy(event) for event in values[-limit:]][::-1]

    def list_proactive_for_user(
        self,
        user_id: str,
        *,
        since: Optional[float] = None,
        until: Optional[float] = None,
        limit: int = 1000,
    ) -> List[Dict[str, Any]]:
        if limit <= 0:
            return []
        with self._list_lock:
            values = [
                event
                for event in self.proactive
                if event.get("user_id") == user_id
                and (since is None or float(event.get("created_at") or 0.0) >= since)
                and (until is None or float(event.get("created_at") or 0.0) < until)
            ]
        return [copy.deepcopy(event) for event in values[-limit:]][::-1]

    def save_subscription(self, subscription: Dict[str, Any]) -> None:
        value = copy.deepcopy(subscription)
        value.setdefault("tenant_id", "default")
        self.subscriptions[(value["tenant_id"], value["user_id"])] = value

    def get_subscription(
        self, user_id: str, tenant_id: Optional[str] = None
    ) -> Optional[Dict[str, Any]]:
        if tenant_id is None:
            # Snapshot before iterating: ``save_subscription`` is unlocked, and a
            # writer growing the dict mid-loop raises "dictionary changed size".
            for (_, candidate_user), value in list(self.subscriptions.items()):
                if candidate_user == user_id:
                    return copy.deepcopy(value)
            return None
        subscription = self.subscriptions.get((tenant_id, user_id))
        return copy.deepcopy(subscription) if subscription else None

    def append_transaction(self, transaction: Dict[str, Any]) -> None:
        value = copy.deepcopy(transaction)
        value.setdefault("tenant_id", "default")
        with self._list_lock:
            self.transactions.append(_identified(value, "txn_"))

    def list_transactions(
        self,
        user_id: str,
        tenant_id: Optional[str] = None,
        limit: int = 50,
    ) -> List[Dict[str, Any]]:
        if limit <= 0:
            return []
        values = [
            item
            for item in self.transactions
            if item["user_id"] == user_id
            and (tenant_id is None or item.get("tenant_id", "default") == tenant_id)
        ]
        return [copy.deepcopy(item) for item in values[-limit:]][::-1]

    def append_usage_record(self, record: Dict[str, Any]) -> Dict[str, Any]:
        value = _normalize_usage_record(record)
        with self._list_lock:
            self.usage_records.append(value)
        return copy.deepcopy(value)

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
        with self._list_lock:
            snapshot = list(self.usage_records)
        values = [
            item
            for item in snapshot
            if (tenant_id is None or item.get("tenant_id", "default") == tenant_id)
            and (user_id is None or item.get("user_id") == user_id)
            and (
                conversation_id is None
                or item.get("conversation_id") == conversation_id
            )
            and (since is None or float(item["created_at"]) >= float(since))
            and (until is None or float(item["created_at"]) <= float(until))
        ]
        values.sort(key=lambda item: (float(item["created_at"]), str(item["id"])), reverse=True)
        return [copy.deepcopy(item) for item in values[: int(limit)]]

    def usage_totals(
        self,
        tenant_id: str,
        since: Optional[float] = None,
        until: Optional[float] = None,
        group_by: str = "model",
    ) -> List[Dict[str, Any]]:
        return _usage_totals(
            self.list_usage_records(
                tenant_id=tenant_id, since=since, until=until, limit=1_000_000
            ),
            group_by,
        )

    def list_usage_tenants(
        self,
        since: Optional[float] = None,
        until: Optional[float] = None,
    ) -> List[str]:
        tenants = {
            str(item.get("tenant_id") or "default")
            for item in self.usage_records
            if (since is None or float(item["created_at"]) >= float(since))
            and (until is None or float(item["created_at"]) <= float(until))
        }
        return sorted(tenants)
    def usage_spend(
        self,
        tenant_id: str,
        character_id: Optional[str] = None,
        since: Optional[float] = None,
        until: Optional[float] = None,
        currency: Optional[str] = None,
    ) -> int:
        # A currency is a case-insensitive code: "USD" and "usd" are one
        # currency, and a caller that spells it in capitals must not silently
        # read zero. The ledger itself is written normalized.
        wanted = normalize_currency(currency)
        return sum(
            int(item.get("cost_micros") or 0)
            for item in self.list_usage_records(
                tenant_id=tenant_id,
                since=since,
                until=until,
                limit=1_000_000,
            )
            if (character_id is None or item.get("character_id") == character_id)
            and (
                wanted is None
                or normalize_currency(item.get("currency") or "usd") == wanted
            )
        )

    def list_model_prices(self) -> List[Dict[str, Any]]:
        rows = sorted(
            self.model_prices.values(),
            key=lambda row: (
                str(row["model"]),
                float(row["effective_at"]),
                str(row["version"]),
            ),
        )
        return [copy.deepcopy(row) for row in rows]

    def upsert_model_price(self, record: Dict[str, Any]) -> Dict[str, Any]:
        value = normalize_model_price(record)
        key = (value["model"], value["version"])
        existing = self.model_prices.get(key)
        if existing is not None:
            if model_price_changed(existing, value):
                raise BadRequest(
                    f"model price {key[0]} version {key[1]} already exists with "
                    "different values; publish a new version"
                )
            return copy.deepcopy(existing)
        self.model_prices[key] = value
        return copy.deepcopy(value)

    def get_proactive_prefs(
        self, *, tenant_id: str, user_id: str
    ) -> Optional[Dict[str, Any]]:
        value = self.proactive_prefs.get((str(tenant_id), str(user_id)))
        return copy.deepcopy(value) if value is not None else None

    def save_proactive_prefs(self, record: Dict[str, Any]) -> Dict[str, Any]:
        value = _normalize_proactive_prefs(record)
        self.proactive_prefs[(value["tenant_id"], value["user_id"])] = value
        return copy.deepcopy(value)

    def log_proactive_decision(self, record: Dict[str, Any]) -> Dict[str, Any]:
        value = _normalize_proactive_decision(record)
        with self._list_lock:
            existing = self.proactive_decisions.get(value["id"])
            if existing is not None and existing != value:
                raise BadRequest(f"proactive decision {value['id']} already exists")
            self.proactive_decisions[value["id"]] = value
        return copy.deepcopy(value)

    def get_proactive_decision(self, decision_id: str) -> Optional[Dict[str, Any]]:
        decision_id = decision_id.get("id") if isinstance(decision_id, dict) else decision_id
        with self._list_lock:
            value = self.proactive_decisions.get(str(decision_id))
        return copy.deepcopy(value) if value is not None else None

    def record_proactive_outcome(self, decision_id: str, *, outcome: str,
                                 latency: Optional[float] = None,
                                 created_at: Optional[float] = None) -> Dict[str, Any]:
        value = _normalize_proactive_outcome(decision_id, outcome, latency, created_at)
        with self._list_lock:
            if value["decision_id"] not in self.proactive_decisions:
                raise BadRequest(f"unknown proactive decision: {value['decision_id']}")
            existing = self.proactive_outcomes.get(value["decision_id"])
            if existing is not None:
                if (existing["outcome"], existing["latency"]) != (value["outcome"], value["latency"]):
                    raise BadRequest("proactive outcome already recorded")
                return copy.deepcopy(existing)
            self.proactive_outcomes[value["decision_id"]] = value
        return copy.deepcopy(value)

    def list_proactive_decisions(
        self, user_id: str, limit: int = 1000
    ) -> List[Dict[str, Any]]:
        """The subject's own ledger rows, oldest first, each with its outcome.

        dsar export carries them under ``proactive``; the outcome is joined by
        ``decision_id`` because a row the subject owns cannot be read without
        the judgement it produced.
        """

        with self._list_lock:
            rows = [
                copy.deepcopy(row)
                for row in self.proactive_decisions.values()
                if row.get("user_id") == str(user_id)
            ]
            outcomes = {
                row["decision_id"]: copy.deepcopy(row)
                for row in self.proactive_outcomes.values()
            }
        rows.sort(key=lambda row: (float(row["created_at"]), str(row["id"])))
        bounded = rows[: int(limit)]
        for row in bounded:
            outcome = outcomes.get(str(row["id"]))
            row["outcome"] = outcome["outcome"] if outcome else None
        return bounded

    def proactive_ips_report(self, since: float = 0.0, until: Optional[float] = None,
                             tenant_id: Optional[str] = None) -> Dict[str, Any]:
        with self._list_lock:
            decisions = [copy.deepcopy(row) for row in self.proactive_decisions.values()
                         if float(row["created_at"]) >= float(since)
                         and (until is None or float(row["created_at"]) <= float(until))
                         and (tenant_id is None or row["tenant_id"] == str(tenant_id))]
            outcomes = {row["decision_id"]: {"outcome": row["outcome"]}
                        for row in self.proactive_outcomes.values()}
        return _proactive_ips_report(decisions, outcomes)

    def save_memory_pattern(self, record: Dict[str, Any]) -> Dict[str, Any]:
        value = _normalize_memory_pattern(record)
        with self._list_lock:
            for existing in self.memory_patterns.values():
                if _memory_pattern_key(existing) == _memory_pattern_key(value):
                    return copy.deepcopy(existing)
            self.memory_patterns[value["id"]] = copy.deepcopy(value)
        return copy.deepcopy(value)

    def list_memory_patterns(
        self,
        tenant_id: Optional[str] = None,
        user_id: Optional[str] = None,
        limit: int = 1000,
    ) -> List[Dict[str, Any]]:
        if limit <= 0:
            return []
        with self._list_lock:
            values = list(self.memory_patterns.values())
        rows = [
            value for value in values
            if (tenant_id is None or value["tenant_id"] == tenant_id)
            and (user_id is None or value["user_id"] == user_id)
        ]
        rows.sort(key=lambda value: (value["created_at"], value["id"]))
        return [copy.deepcopy(value) for value in rows[: int(limit)]]

    def delete_memory_pattern(self, pattern_id: str) -> bool:
        with self._list_lock:
            return self.memory_patterns.pop(str(pattern_id), None) is not None

    def save_memory_approval(self, record: Dict[str, Any]) -> Dict[str, Any]:
        value = _normalize_memory_approval(record)
        with self._list_lock:
            return copy.deepcopy(
                self.memory_approvals.setdefault(value["id"], value)
            )

    def get_memory_approval(
        self, approval_id: str, tenant_id: Optional[str] = None
    ) -> Optional[Dict[str, Any]]:
        with self._list_lock:
            row = self.memory_approvals.get(str(approval_id))
            if row is None:
                return None
            if tenant_id is not None and row["tenant_id"] != tenant_id:
                return None
            return copy.deepcopy(row)

    def list_memory_approvals(
        self,
        tenant_id: Optional[str] = None,
        *,
        user_id: Optional[str] = None,
        character_id: Optional[str] = None,
        status: Optional[str] = None,
        limit: int = 100,
    ) -> List[Dict[str, Any]]:
        if limit <= 0:
            return []
        wanted = (
            ("tenant_id", tenant_id),
            ("user_id", user_id),
            ("character_id", character_id),
            ("status", status),
        )
        with self._list_lock:
            rows = [
                copy.deepcopy(row)
                for row in self.memory_approvals.values()
                if all(value is None or row[key] == value for key, value in wanted)
            ]
        rows.sort(key=lambda row: (row["created_at"], row["id"]))
        return rows[: int(limit)]

    def resolve_memory_approval(
        self, approval_id: str, tenant_id: str, status: str, now: float
    ) -> Optional[Dict[str, Any]]:
        if status not in ("approved", "denied"):
            raise BadRequest("an approval resolves to approved or denied")
        with self._list_lock:
            row = self.memory_approvals.get(str(approval_id))
            if row is None or row["tenant_id"] != tenant_id:
                return None
            if row["status"] != "pending":
                return None
            if row["expires_at"] <= float(now):
                row["status"] = "expired"
                row["resolved_at"] = row["expires_at"]
                return None
            row["status"] = status
            row["resolved_at"] = float(now)
            return copy.deepcopy(row)

    def expire_memory_approvals(self, now: float) -> int:
        changed = 0
        with self._list_lock:
            for row in self.memory_approvals.values():
                if row["status"] == "pending" and row["expires_at"] <= float(now):
                    row["status"] = "expired"
                    row["resolved_at"] = row["expires_at"]
                    changed += 1
        return changed



    def save_turn_trace(self, trace: Dict[str, Any]) -> Dict[str, Any]:
        value = _normalize_turn_trace(trace)
        self.turn_traces[value["turn_id"]] = value
        return copy.deepcopy(value)

    def _user_erased_since(
        self, user_id: Optional[str], created_at: float
    ) -> bool:
        """Whether a DSAR erase for ``user_id`` landed at/after a trace began.

        The surviving ``dsar.erased`` marker is the only post-erase signal a
        conversation-less trace can be checked against: a marker created at or
        after the trace started means the tool call began under a subject who
        was erased before the row reached the store (#592).
        """

        if not user_id:
            return False
        floor = float(created_at or 0.0)
        with self._list_lock:
            events = list(self.events)
        return any(
            event.get("type") == "dsar.erased"
            and (event.get("payload") or {}).get("user_id") == user_id
            and float(event.get("created_at") or 0.0) >= floor
            for event in events
        )

    def merge_turn_trace(self, trace: Dict[str, Any]) -> Dict[str, Any]:
        value = _normalize_turn_trace(trace)
        with self._trace_lock:
            existing = self.turn_traces.get(value["turn_id"])
            if existing is not None:
                value = _normalize_turn_trace(
                    merge_trace_records(existing, value)
                )
            self.turn_traces[value["turn_id"]] = value
        return copy.deepcopy(value)

    def merge_turn_trace_if_conversation_exists(
        self, trace: Dict[str, Any]
    ) -> Optional[Dict[str, Any]]:
        """Merge the trace only while its conversation row exists (#582).

        ``None`` means refused. The check and the write are one critical
        section, in the same sense as ``append_message_if_conversation_exists``:
        ``hard_delete_user_data`` drops the conversation under ``_list_lock``
        and then sweeps ``turn_traces`` under this same lock, so an erase that
        gets there first makes the check false, and one that runs afterwards
        sweeps the row this call just wrote -- the sweep selects by
        ``user_id``/``conversation_id``, not by a snapshot taken before it.
        """

        value = _normalize_turn_trace(trace)
        conversation_id = value.get("conversation_id")
        if conversation_id is None:
            # #592: a conversation-less trace has no conversation row to hang
            # the erase guard on, so ``user_id`` is its only ownership anchor.
            # Refuse it when a later ``dsar.erased`` marker proves the subject
            # was gone before this row was written; otherwise the trace would
            # land after the sweep and reappear in the subject's export.
            if self._user_erased_since(
                value.get("user_id"), value["created_at"]
            ):
                return None
            return self.merge_turn_trace(value)
        with self._trace_lock:
            if conversation_id not in self.conversations:
                return None
            existing = self.turn_traces.get(value["turn_id"])
            if existing is not None:
                value = _normalize_turn_trace(
                    merge_trace_records(existing, value)
                )
            self.turn_traces[value["turn_id"]] = value
        return copy.deepcopy(value)

    def get_turn_trace(
        self, turn_id: str, tenant_id: Optional[str] = None
    ) -> Optional[Dict[str, Any]]:
        trace = self.turn_traces.get(str(turn_id))
        if trace is None:
            return None
        if tenant_id is not None and trace.get("tenant_id") != tenant_id:
            return None
        return copy.deepcopy(trace)

    def get_turn_traces(
        self, turn_ids: Sequence[str], tenant_id: Optional[str] = None
    ) -> Dict[str, Dict[str, Any]]:
        result: Dict[str, Dict[str, Any]] = {}
        for turn_id in turn_ids:
            trace = self.turn_traces.get(str(turn_id))
            if trace is None:
                continue
            if tenant_id is not None and trace.get("tenant_id") != tenant_id:
                continue
            result[str(turn_id)] = copy.deepcopy(trace)
        return result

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
        values = [
            trace
            for trace in self.turn_traces.values()
            if (tenant_id is None or trace.get("tenant_id") == tenant_id)
            and (user_id is None or trace.get("user_id") == user_id)
            and (
                conversation_id is None
                or trace.get("conversation_id") == conversation_id
            )
            and (since is None or float(trace["created_at"]) >= float(since))
            and (until is None or float(trace["created_at"]) <= float(until))
        ]
        values.sort(
            key=lambda trace: (float(trace["created_at"]), trace["turn_id"]),
            reverse=True,
        )
        return [copy.deepcopy(trace) for trace in values[: int(limit)]]

    def prune_turn_traces(self, before: float) -> int:
        doomed = [
            turn_id
            for turn_id, trace in self.turn_traces.items()
            if float(trace["created_at"]) < float(before)
        ]
        for turn_id in doomed:
            del self.turn_traces[turn_id]
        return len(doomed)

    def save_turn_record(self, record: Dict[str, Any]) -> Dict[str, Any]:
        value = _normalize_turn_record(record)
        with self._trace_lock:
            self.turn_records[value["id"]] = value
        return copy.deepcopy(value)

    def get_turn_record(
        self,
        conversation_id: str,
        turn: int,
        tenant_id: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        with self._trace_lock:
            for record in self.turn_records.values():
                if (
                    record["conversation_id"] == str(conversation_id)
                    and record["turn"] == int(turn)
                    and (tenant_id is None or record["tenant_id"] == tenant_id)
                ):
                    return copy.deepcopy(record)
        return None

    def list_turn_records(
        self,
        tenant_id: Optional[str] = None,
        conversation_id: Optional[str] = None,
        limit: int = 1000,
    ) -> List[Dict[str, Any]]:
        if limit <= 0:
            return []
        with self._trace_lock:
            values = [
                record
                for record in self.turn_records.values()
                if (tenant_id is None or record["tenant_id"] == tenant_id)
                and (
                    conversation_id is None
                    or record["conversation_id"] == conversation_id
                )
            ]
        values.sort(
            key=lambda record: (float(record["created_at"]), record["id"]),
            reverse=True,
        )
        return [copy.deepcopy(record) for record in values[: int(limit)]]

    def prune_turn_records(self, before: float) -> int:
        with self._trace_lock:
            doomed = [
                record_id
                for record_id, record in self.turn_records.items()
                if float(record["created_at"]) < float(before)
            ]
            for record_id in doomed:
                del self.turn_records[record_id]
        return len(doomed)

    def save_turn_retrieval(self, record: Dict[str, Any]) -> Dict[str, Any]:
        value = _normalize_turn_retrieval(record)
        self.turn_retrievals[value["turn_id"]] = value
        return copy.deepcopy(value)

    def get_turn_retrieval(
        self, turn_id: str, tenant_id: Optional[str] = None
    ) -> Optional[Dict[str, Any]]:
        record = self.turn_retrievals.get(str(turn_id))
        if record is None:
            return None
        if tenant_id is not None and record.get("tenant_id") != tenant_id:
            return None
        return copy.deepcopy(record)

    def get_turn_retrievals(
        self, turn_ids: Sequence[str], tenant_id: Optional[str] = None
    ) -> Dict[str, Dict[str, Any]]:
        result: Dict[str, Dict[str, Any]] = {}
        for turn_id in turn_ids:
            record = self.turn_retrievals.get(str(turn_id))
            if record is None:
                continue
            if tenant_id is not None and record.get("tenant_id") != tenant_id:
                continue
            result[str(turn_id)] = copy.deepcopy(record)
        return result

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
        values = [
            record
            for record in self.turn_retrievals.values()
            if (tenant_id is None or record.get("tenant_id") == tenant_id)
            and (user_id is None or record.get("user_id") == user_id)
            and (
                conversation_id is None
                or record.get("conversation_id") == conversation_id
            )
            and (since is None or float(record["created_at"]) >= float(since))
            and (until is None or float(record["created_at"]) <= float(until))
        ]
        values.sort(
            key=lambda record: (float(record["created_at"]), record["turn_id"]),
            reverse=True,
        )
        return [copy.deepcopy(record) for record in values[: int(limit)]]

    def prune_turn_retrievals(self, before: float) -> int:
        doomed = [
            turn_id
            for turn_id, record in self.turn_retrievals.items()
            if float(record["created_at"]) < float(before)
        ]
        for turn_id in doomed:
            del self.turn_retrievals[turn_id]
        return len(doomed)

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
        if seq < 0:
            raise BadRequest("stream frame seq must be non-negative")
        # Same 256 KiB UTF-8 cap as the SQL adapters, so a caller cannot store
        # a frame here that ``append_stream_frame`` would refuse on SQLite or
        # Postgres (#639 F3/F4).
        encode_stream_frame_payload(payload)
        self.stream_frames[(str(tenant_id), str(turn_id), int(seq))] = {
            "event": str(event),
            "payload": copy.deepcopy(payload),
            "created_at": float(created_at),
        }

    def list_stream_frames(
        self, tenant_id: str, turn_id: str, after_seq: int = 0
    ) -> List[Dict[str, Any]]:
        rows = [
            {"seq": seq, **copy.deepcopy(frame)}
            for (tenant, turn, seq), frame in self.stream_frames.items()
            if tenant == tenant_id and turn == turn_id and seq > int(after_seq)
        ]
        rows.sort(key=lambda row: row["seq"])
        return rows

    def prune_stream_frames(
        self,
        before: float,
        *,
        tenant_id: Optional[str] = None,
        turn_id: Optional[str] = None,
        keep: Optional[int] = None,
    ) -> int:
        doomed = [
            key
            for key, frame in self.stream_frames.items()
            if frame["created_at"] < float(before)
            and (tenant_id is None or key[0] == tenant_id)
            and (turn_id is None or key[1] == turn_id)
        ]
        for key in doomed:
            del self.stream_frames[key]
        removed = len(doomed)
        if keep is not None:
            # ``keep`` is a per-turn budget on the newest frames, applied to
            # every group the filters select — no ``seq == 0`` marker exemption
            # (#639 F2) and no "only when both ids are given" rule (#639 F4),
            # so both adapters answer the same way.
            groups: Dict[Tuple[str, str], List[int]] = {}
            for tenant, turn, seq in self.stream_frames:
                if tenant_id is not None and tenant != tenant_id:
                    continue
                if turn_id is not None and turn != turn_id:
                    continue
                groups.setdefault((tenant, turn), []).append(seq)
            surplus = max(0, int(keep))
            for (group_tenant, group_turn), seqs in groups.items():
                for seq in sorted(seqs, reverse=True)[surplus:]:
                    del self.stream_frames[(group_tenant, group_turn, seq)]
                    removed += 1
        return removed

    def drop_stream_frames(self, tenant_id: str, conversation_id: str) -> int:
        prefix = f"{conversation_id}:"
        doomed = [
            key
            for key in self.stream_frames
            if key[0] == tenant_id and key[1].startswith(prefix)
        ]
        for key in doomed:
            del self.stream_frames[key]
        return len(doomed)

    def append_moderation(self, log: Dict[str, Any]) -> None:
        value = copy.deepcopy(log)
        value.setdefault("tenant_id", "default")
        with self._list_lock:
            self.moderation.append(_identified(value, "mod_"))

    def list_moderation(
        self, limit: int = 100, tenant_id: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        if limit <= 0:
            return []
        values = [
            item
            for item in self.moderation
            if tenant_id is None or item.get("tenant_id", "default") == tenant_id
        ]
        return [copy.deepcopy(item) for item in values[-limit:]][::-1]

    MODERATION_TERMINAL = ("allow", "block")

    def resolve_moderation(
        self,
        content_id: str,
        action: str,
        actor: str = "",
        tenant_id: Optional[str] = None,
    ) -> str:
        """Append one terminal decision for ``content_id``, once.

        The log is append-only, so a resolution is a new row rather than an
        update: the latest row for the content *is* its state. Resolving reads
        that row inside the same lock that appends, so two operators racing
        cannot both win, and the second sees ``already_resolved`` instead of
        silently overwriting what the first decided.
        """

        scope = tenant_id or "default"
        with self._list_lock:
            rows = [
                row
                for row in self.moderation
                if str(row.get("content_id") or "") == str(content_id)
                and str(row.get("tenant_id") or "default") == scope
            ]
            if not rows:
                return "not_found"
            if any(
                str(row.get("action") or "") in self.MODERATION_TERMINAL
                for row in rows
            ):
                return "already_resolved"
            self.moderation.append(
                _identified(
                    {
                        "tenant_id": scope,
                        "content_type": str(rows[-1].get("content_type") or ""),
                        "content_id": str(content_id),
                        "action": action,
                        "labels": [],
                        "reporter_id": actor,
                        "reason": "resolved",
                    },
                    "mod_",
                )
            )
            return "resolved"

    def get_feature_flag(self, name: str) -> Optional[Dict[str, Any]]:
        return copy.deepcopy(self.feature_flags.get(name))

    def set_feature_flag(
        self, name: str, enabled: bool, actor: str = "", now: Optional[float] = None
    ) -> Dict[str, Any]:
        """One row per flag, carrying who flipped it and what it was before.

        The previous value is returned rather than read by the caller first, so
        a concurrent flip cannot make the audit row describe a state that never
        existed.
        """

        with self._list_lock:
            before = self.feature_flags.get(name)
            row = {
                "name": name,
                "enabled": bool(enabled),
                "updated_at": float(now if now is not None else time.time()),
                "updated_by": actor,
            }
            self.feature_flags[name] = row
            return {
                **copy.deepcopy(row),
                "before": None if before is None else bool(before.get("enabled")),
            }

    def list_feature_flags(self) -> List[Dict[str, Any]]:
        with self._list_lock:
            return [copy.deepcopy(self.feature_flags[name]) for name in sorted(self.feature_flags)]

    def save_media_asset(self, asset: Dict[str, Any]) -> None:
        """Store one asset under a global ``id``, deduped per tenant by digest.

        ``(tenant_id, sha256)`` is the dedupe key, so a second row carrying the
        same digest in the same tenant is refused. ``id`` is global: re-using an
        id that belongs to another tenant would silently move that tenant's
        bytes and scan evidence out from under it, so it is refused too.
        """

        row = copy.deepcopy(asset)
        row["content"] = bytes(row["content"])
        row["scan_labels"] = list(row.get("scan_labels") or [])
        with self._list_lock:
            existing = self.media_assets.get(row["id"])
            if existing is not None and existing["tenant_id"] != row["tenant_id"]:
                raise ValueError(_MEDIA_ID_TAKEN)
            for other_id, other in self.media_assets.items():
                if (
                    other_id != row["id"]
                    and other["tenant_id"] == row["tenant_id"]
                    and other["sha256"] == row["sha256"]
                ):
                    raise ValueError(_MEDIA_DIGEST_TAKEN)
            self.media_assets[row["id"]] = row

    def get_media_asset(
        self, asset_id: str, tenant_id: Optional[str] = None
    ) -> Optional[Dict[str, Any]]:
        row = self.media_assets.get(str(asset_id))
        if row is None or (tenant_id is not None and row["tenant_id"] != tenant_id):
            return None
        return copy.deepcopy(row)

    def find_media_asset(
        self, tenant_id: str, sha256: str
    ) -> Optional[Dict[str, Any]]:
        for row in self.media_assets.values():
            if row["tenant_id"] == tenant_id and row["sha256"] == sha256:
                return copy.deepcopy(row)
        return None

    def list_media_assets(
        self, tenant_id: str, state: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        rows = [
            copy.deepcopy(row)
            for row in self.media_assets.values()
            if row["tenant_id"] == tenant_id and (state is None or row["state"] == state)
        ]
        return sorted(rows, key=lambda row: (-row["created_at"], row["id"]))

    def claim_media_asset(
        self,
        asset_id: str,
        tenant_id: str,
        *,
        from_states: Sequence[str],
        to_state: str,
        decision: str,
        decision_reason: str,
        decided_at: float,
    ) -> Optional[Dict[str, Any]]:
        """Move one asset out of ``from_states``, or answer ``None``.

        The decision is taken under the same lock as the read, so of two
        reviewers who both saw a quarantined asset exactly one wins; the loser
        learns it from ``None`` and writes no review row. Compare
        ``resolve_memory_approval``, which resolves through the same rule.
        """

        wanted = tuple(str(state) for state in from_states)
        with self._list_lock:
            row = self.media_assets.get(str(asset_id))
            if row is None or row["tenant_id"] != tenant_id:
                return None
            if row["state"] not in wanted:
                return None
            row["state"] = str(to_state)
            row["decision"] = str(decision)
            row["decision_reason"] = str(decision_reason)
            row["decided_at"] = float(decided_at)
            return copy.deepcopy(row)

    def save_media_review(self, review: Dict[str, Any]) -> None:
        row = copy.deepcopy(review)
        row.setdefault("tenant_id", "default")
        with self._list_lock:
            existing = self.media_reviews.get(row["id"])
            if existing is None:
                self.media_reviews[row["id"]] = row
                return
            # The identity columns are written once: who decided, on which
            # asset, in which queue, and the audit handle are the evidence. A
            # re-save resolves the decision only, on the same column whitelist
            # as the SQL ``ON CONFLICT ... DO UPDATE`` below, and keeps the
            # recorded decision time when the caller carries none.
            merged = copy.deepcopy(existing)
            merged["state"] = row["state"]
            merged["decision"] = row["decision"]
            merged["note"] = row.get("note", "")
            decided_at = row.get("decided_at")
            if decided_at is not None:
                merged["decided_at"] = decided_at
            self.media_reviews[row["id"]] = merged

    def get_media_review(
        self, review_id: str, tenant_id: Optional[str] = None
    ) -> Optional[Dict[str, Any]]:
        row = self.media_reviews.get(str(review_id))
        if row is None or (tenant_id is not None and row["tenant_id"] != tenant_id):
            return None
        return copy.deepcopy(row)

    def list_media_reviews(
        self,
        tenant_id: str,
        asset_id: Optional[str] = None,
        queue: Optional[str] = None,
        state: Optional[str] = None,
        limit: int = 100,
    ) -> List[Dict[str, Any]]:
        rows = [
            copy.deepcopy(row)
            for row in self.media_reviews.values()
            if row["tenant_id"] == tenant_id
            and (asset_id is None or row["asset_id"] == asset_id)
            and (queue is None or row["queue"] == queue)
            and (state is None or row["state"] == state)
        ]
        return sorted(
            rows, key=lambda row: (-row["created_at"], row["id"])
        )[: max(0, int(limit))]

    def transition_media_asset(
        self,
        asset_id: str,
        tenant_id: str,
        expected_states: Sequence[str],
        changes: Dict[str, Any],
    ) -> Optional[Dict[str, Any]]:
        allowed = {
            "state", "scan_labels", "decision", "decision_reason", "decided_at",
        }
        changes = {key: value for key, value in changes.items() if key in allowed}
        if not changes:
            return None
        with self._list_lock:
            row = self.media_assets.get(str(asset_id))
            if (
                row is None
                or row["tenant_id"] != tenant_id
                or row["state"] not in expected_states
            ):
                return None
            row = copy.deepcopy(row)
            row.update(copy.deepcopy(changes))
            self.media_assets[row["id"]] = row
            return copy.deepcopy(row)

    def add_block(
        self, user_id: str, target_id: str, tenant_id: Optional[str] = None
    ) -> None:
        self.blocks[(tenant_id or "default", user_id, target_id)] = time.time()

    def is_blocked(
        self, user_id: str, target_id: str, tenant_id: Optional[str] = None
    ) -> bool:
        if tenant_id is None:
            # Snapshot before iterating: ``add_block`` is unlocked, and a writer
            # growing the mapping mid-loop raises "dictionary changed size".
            return any(
                candidate_user == user_id and candidate_target == target_id
                for (_, candidate_user, candidate_target) in tuple(self.blocks)
            )
        return (tenant_id, user_id, target_id) in self.blocks

    def list_blocks(
        self, user_id: str, limit: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        if limit is not None and limit <= 0:
            return []
        rows = [
            {
                "tenant_id": tenant_id,
                "user_id": owner_id,
                "target_id": target_id,
                "created_at": created_at,
            }
            # Snapshot before iterating: ``add_block`` is unlocked, and a writer
            # growing the mapping mid-loop raises "dictionary changed size".
            for (tenant_id, owner_id, target_id), created_at in tuple(self.blocks.items())
            if owner_id == user_id
        ]
        rows.sort(
            key=lambda row: (
                -row["created_at"],
                row["tenant_id"],
                row["target_id"],
            )
        )
        return rows if limit is None else rows[:limit]

    def get_idempotency(self, key: str) -> Optional[Dict[str, Any]]:
        with self._list_lock:
            value = self.idempotency.get(key)
            if not value:
                return None
            expires_at = value.get("expires_at")
            if expires_at is not None and float(expires_at) < time.time():
                self.idempotency.pop(key, None)
                return None
            result = copy.deepcopy(value)
        # #235: rows written before the lifecycle fields existed stay readable.
        result.setdefault("state", "completed")
        result.setdefault("status_code", result.get("status"))
        result.setdefault("response_headers", {})
        result.setdefault("owner", None)
        result.setdefault("lease_expires_at", None)
        result.setdefault("completed_at", None)
        return result

    def begin_idempotency(
        self,
        key: str,
        method: str,
        path: str,
        body_hash: str,
        *,
        ttl: float,
        lease: float,
        owner: str,
    ) -> Dict[str, Any]:
        """Reserve ``key`` or report why the caller must not run (#235)."""

        now = time.time()
        with self._list_lock:
            row = self.idempotency.get(key)
            if row is not None and float(row.get("expires_at") or 0) < now:
                self.idempotency.pop(key, None)
                row = None
            if row is None:
                self.idempotency[key] = {
                    "key": key,
                    "method": method,
                    "path": path,
                    "status": 0,
                    "response": {},
                    "body_hash": body_hash,
                    "created_at": now,
                    "expires_at": now + float(ttl),
                    "state": "in_flight",
                    "status_code": None,
                    "response_headers": {},
                    "owner": owner,
                    "lease_expires_at": now + float(lease),
                    "completed_at": None,
                }
                return {"outcome": "owner", "owner": owner}
            if row["method"] != method:
                return {"outcome": "method_conflict"}
            if row["path"] != path:
                return {"outcome": "path_conflict"}
            cached_hash = row.get("body_hash") or ""
            if cached_hash and cached_hash != body_hash:
                return {"outcome": "body_conflict"}
            if (row.get("state") or "completed") == "in_flight":
                lease_expires_at = float(row.get("lease_expires_at") or 0)
                if lease_expires_at > now:
                    return {
                        "outcome": "in_flight",
                        "retry_after": lease_expires_at - now,
                    }
                # The previous owner's lease lapsed: take it over instead of
                # answering 409 forever.
                row["owner"] = owner
                row["lease_expires_at"] = now + float(lease)
                return {"outcome": "owner", "owner": owner}
            if (row.get("state") or "completed") == "failed":
                # #235 review F1: a 5xx is transient — re-run instead of
                # replaying it as the final answer for the key.
                row.update(
                    {
                        "state": "in_flight",
                        "status": 0,
                        "status_code": None,
                        "response": {},
                        "response_headers": {},
                        "owner": owner,
                        "lease_expires_at": now + float(lease),
                        "completed_at": None,
                        "expires_at": now + float(ttl),
                    }
                )
                return {"outcome": "owner", "owner": owner}
            return {"outcome": "replay", "row": copy.deepcopy(row)}

    def finish_idempotency(
        self,
        key: str,
        owner: str,
        status: int,
        response: Dict[str, Any],
        headers: Dict[str, str],
        *,
        ttl: float,
    ) -> bool:
        now = time.time()
        with self._list_lock:
            row = self.idempotency.get(key)
            if (
                row is None
                or (row.get("state") or "completed") != "in_flight"
                or row.get("owner") != owner
            ):
                return False
            row.update(
                {
                    "state": "completed" if int(status) < 500 else "failed",
                    "status": int(status),
                    "status_code": int(status),
                    "response": copy.deepcopy(response),
                    "response_headers": dict(headers),
                    "completed_at": now,
                    "expires_at": now + float(ttl),
                }
            )
            return True

    def prune_idempotency(self, before: float) -> int:
        removed = 0
        with self._list_lock:
            for key in list(self.idempotency):
                completed_at = self.idempotency[key].get("completed_at")
                if completed_at is not None and float(completed_at) < float(before):
                    del self.idempotency[key]
                    removed += 1
        return removed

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
        with self._list_lock:
            current = self.idempotency.get(key)
            if current is not None and (
                (current.get("state") or "completed") == "in_flight"
            ):
                # #235 review F3: a legacy cache write must not reset a row a
                # request currently reserves.
                return
            self.idempotency[key] = {
                "key": key,
                "method": method,
                "path": path,
                "status": status,
                "response": copy.deepcopy(response),
                "body_hash": body_hash,
                "created_at": now,
                "expires_at": now + ttl,
                "state": "completed",
                "status_code": int(status),
                "response_headers": {},
                "owner": None,
                "lease_expires_at": None,
                "completed_at": now,
            }

    def enqueue_job(self, job: Dict[str, Any]) -> Dict[str, Any]:
        now = time.time()
        value = copy.deepcopy(job)
        value.setdefault("id", "job_" + uuid.uuid4().hex[:16])
        value.setdefault("tenant_id", "default")
        value.setdefault("status", "pending")
        value.setdefault("attempts", 0)
        value.setdefault("max_attempts", 3)
        value.setdefault("available_at", now)
        value.setdefault("created_at", now)
        value.setdefault("locked_at", None)
        value.setdefault("error", None)
        value.setdefault("priority", 0)
        value.setdefault("dead_at", None)
        value.setdefault("last_error", None)
        value.setdefault("attempt_errors", [])
        value["updated_at"] = now
        with self._list_lock:
            self.jobs[value["id"]] = value
        return copy.deepcopy(value)

    def claim_job(
        self,
        now: float,
        lease: float = 300,
        skip_tenants: Sequence[str] = (),
    ) -> Optional[Dict[str, Any]]:
        # Highest effective priority first; ties keep the old FIFO order, so a
        # queue with no priorities behaves exactly as it did before v16.
        skipped = {str(tenant) for tenant in skip_tenants}
        candidates = sorted(
            (
                job
                for job in list(self.jobs.values())
                if job["status"] == "pending"
                and float(job["available_at"]) <= now
                and str(job.get("tenant_id") or "default") not in skipped
            ),
            key=lambda job: (
                -effective_priority(
                    job.get("priority", 0),
                    job.get("created_at"),
                    now,
                    # Read at claim time, not at import time: a test (or a
                    # process) that turns aging off must move all three
                    # adapters, not only the two that speak SQL.
                    aging=QUEUE_AGING_SECONDS,
                    cap=QUEUE_AGING_CAP,
                )
                - self._tenant_deficit(
                    str(job.get("tenant_id") or "default")
                ),
                float(job["available_at"]),
                float(job["created_at"]),
            ),
        )
        if not candidates:
            return None
        job = candidates[0]
        if QUEUE_DRR:
            tenant = str(job.get("tenant_id") or "default")
            self.tenant_deficits[tenant] = {
                "deficit": self._tenant_deficit(tenant) - 1.0,
                "updated_at": now,
            }
        job["status"] = "running"
        job["locked_at"] = now
        job["attempts"] = int(job["attempts"]) + 1
        job["updated_at"] = now
        return copy.deepcopy(job)

    def _tenant_deficit(self, tenant: str) -> float:
        """Balance for one tenant; 0 when DRR is off or the row is new."""

        if not QUEUE_DRR:
            return 0.0
        return float(self.tenant_deficits.get(tenant, {}).get("deficit", 0.0))

    def credit_queue_tenants(self, now: float, amount: float = 1.0) -> int:
        """Hand one rotation's credit to every tenant with pending work.

        The balance is clamped at 0: credits are a debt the queue owes a
        tenant, never a reserve it can bank against future tenants.
        """

        if not QUEUE_DRR:
            return 0
        pending = {
            str(job.get("tenant_id") or "default")
            for job in self.jobs.values()
            if job["status"] == "pending"
        }
        for tenant in pending:
            current = self.tenant_deficits.get(tenant, {}).get("deficit", 0.0)
            self.tenant_deficits[tenant] = {
                "deficit": min(0.0, float(current) + amount),
                "updated_at": now,
            }
        return len(pending)

    def complete_job(self, job_id: str) -> None:
        job = self.jobs.get(job_id)
        if job is None:
            return
        job["status"] = "done"
        job["locked_at"] = None
        job["updated_at"] = time.time()

    def fail_job(self, job_id: str, error: str, retry_at: float) -> None:
        job = self.jobs.get(job_id)
        if job is None:
            return
        now = time.time()
        job["error"] = error
        job["last_error"] = error
        job["locked_at"] = None
        job["updated_at"] = now
        # Every attempt's error is kept, not only the last one: a dead job is
        # read later by whoever decides whether to replay it (#58).
        job["attempt_errors"] = list(job.get("attempt_errors") or []) + [
            {"attempt": int(job.get("attempts") or 0), "at": now, "error": error}
        ]
        if int(job["attempts"]) >= int(job["max_attempts"]):
            job["status"] = "dead"
            job["dead_at"] = now
        else:
            job["status"] = "pending"
            job["available_at"] = retry_at
            job["dead_at"] = None

    def recover_stale_jobs(self, now: float, lease: float = 300) -> int:
        cutoff = now - lease
        recovered = 0
        for job in list(self.jobs.values()):
            if job["status"] != "running":
                continue
            locked_at = job.get("locked_at")
            if locked_at is None or float(locked_at) < cutoff:
                job["status"] = "pending"
                job["locked_at"] = None
                job["updated_at"] = now
                recovered += 1
        return recovered

    def replay_dead_jobs(
        self,
        tenant_id: Optional[str] = None,
        limit: int = 50,
        now: Optional[float] = None,
    ) -> int:
        """Put dead jobs back on the queue, oldest death first.

        ``attempts`` resets to 0 so a replay gets the full retry budget again;
        ``attempt_errors`` is *kept*, because the point of replaying is that
        someone read the history and decided it was worth another run (#58).
        """

        if limit <= 0:
            return 0
        now = time.time() if now is None else float(now)
        candidates = [
            job
            for job in self.jobs.values()
            if job.get("status") == "dead"
            and (
                tenant_id is None
                or str(job.get("tenant_id") or "default") == str(tenant_id)
            )
        ]
        candidates.sort(key=lambda job: (float(job.get("dead_at") or 0.0), str(job["id"])))
        replayed = 0
        for job in candidates[: int(limit)]:
            job["status"] = "pending"
            job["attempts"] = 0
            job["dead_at"] = None
            job["locked_at"] = None
            job["available_at"] = now
            job["updated_at"] = now
            replayed += 1
        return replayed

    def job_stats(self, tenant_id: Optional[str] = None) -> Dict[str, int]:
        stats: Dict[str, int] = {}
        for job in list(self.jobs.values()):
            if tenant_id is not None and job.get("tenant_id") != tenant_id:
                continue
            status = str(job["status"])
            stats[status] = stats.get(status, 0) + 1
            if status == "pending":
                # Depth, not size: a running or done job is not backlog, and
                # counting it would make the metric rise while the queue
                # drained (#58).
                key = f"priority:{int(job.get('priority', 0) or 0)}"
                stats[key] = stats.get(key, 0) + 1
                tenant = f"tenant:{job.get('tenant_id', 'default')}"
                stats[tenant] = stats.get(tenant, 0) + 1
        return stats

    def job_aging(
        self, tenant_id: Optional[str] = None
    ) -> Dict[str, Any]:
        oldest: Optional[float] = None
        by_priority: Dict[str, float] = {}
        pending = 0
        for job in list(self.jobs.values()):
            if job["status"] != "pending":
                continue
            if tenant_id is not None and job.get("tenant_id") != tenant_id:
                continue
            created = float(job.get("created_at") or 0.0)
            pending += 1
            if oldest is None or created < oldest:
                oldest = created
            key = str(int(job.get("priority", 0) or 0))
            if key not in by_priority or created < by_priority[key]:
                by_priority[key] = created
        return {
            "oldest_pending": oldest,
            "by_priority": by_priority,
            "pending_total": pending,
        }

    def list_jobs(
        self,
        limit: int = 50,
        status: Optional[str] = None,
        tenant_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        if limit <= 0:
            return []
        values = [
            job
            for job in list(self.jobs.values())
            if (status is None or job["status"] == status)
            and (tenant_id is None or job["tenant_id"] == tenant_id)
        ]
        values.sort(key=lambda job: float(job["created_at"]), reverse=True)
        return [copy.deepcopy(job) for job in values[:limit]]

    def get_job(
        self, job_id: str, tenant_id: Optional[str] = None
    ) -> Optional[Dict[str, Any]]:
        with self._list_lock:
            job = self.jobs.get(str(job_id))
            if job is None:
                return None
            if tenant_id is not None and job.get("tenant_id") != tenant_id:
                return None
            return copy.deepcopy(job)

    def update_job_payload(self, job_id: str, payload: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        with self._list_lock:
            job = self.jobs.get(str(job_id))
            if job is None:
                return None
            job["payload"], job["updated_at"] = copy.deepcopy(payload), time.time()
            return copy.deepcopy(job)

    def patch_job_payload(self, job_id: str, patch: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        with self._list_lock:
            job = self.jobs.get(str(job_id))
            if job is None:
                return None
            merged = dict(job.get("payload") or {})
            merged.update(copy.deepcopy(patch))
            job["payload"], job["updated_at"] = merged, time.time()
            return copy.deepcopy(job)

    def renew_job_lease(self, job_id: str, now: Optional[float] = None) -> bool:
        with self._list_lock:
            job = self.jobs.get(str(job_id))
            if job is None or job.get("status") != "running":
                return False
            stamp = time.time() if now is None else float(now)
            job["locked_at"] = job["updated_at"] = stamp
            return True

    def retire_dead_job(
        self,
        job_id: str,
        replacement: Dict[str, Any],
        tenant_id: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        # One lock covers the read and both writes: a second replay thread sees
        # ``done``, not ``dead``, and returns None instead of a second successor.
        with self._list_lock:
            job = self.jobs.get(str(job_id))
            if job is None or job.get("status") != "dead":
                return None
            if tenant_id is not None and job.get("tenant_id") != tenant_id:
                return None
            value = self.enqueue_job(replacement)
            job["status"] = "done"
            job["locked_at"] = None
            job["updated_at"] = time.time()
            return value

    # --------------------------------------------------------------- leases
    def acquire_lease(
        self,
        name: str,
        owner: str,
        ttl_seconds: float,
        now: Optional[float] = None,
    ) -> bool:
        stamp = time.time() if now is None else now
        with self._list_lock:
            row = self.leases.get(name)
            if (
                row is not None
                and float(row["expires_at"]) > stamp
                and row["owner"] != owner
            ):
                return False
            # Absent, expired or ours: one write covers all three, and a
            # renewal is why the expiry is rewritten rather than kept.
            self.leases[name] = {
                "name": name,
                "owner": owner,
                "expires_at": stamp + float(ttl_seconds),
            }
            return True

    def release_lease(
        self, name: str, owner: str, now: Optional[float] = None
    ) -> bool:
        stamp = time.time() if now is None else now
        with self._list_lock:
            row = self.leases.get(name)
            if (
                row is None
                or row["owner"] != owner
                or float(row["expires_at"]) <= stamp
            ):
                return False
            del self.leases[name]
            return True

    def lease_holder(
        self, name: str, now: Optional[float] = None
    ) -> Optional[str]:
        stamp = time.time() if now is None else now
        with self._list_lock:
            row = self.leases.get(name)
            if row is None or float(row["expires_at"]) <= stamp:
                return None
            return str(row["owner"])

    def record_webhook_event(
        self,
        provider: str,
        event_id: str,
        tenant_id: str,
        event_type: str,
        payload: Dict[str, Any],
    ) -> bool:
        key = (provider, event_id)
        if key in self.webhook_events:
            return False
        self.webhook_events[key] = {
            "id": "wh_" + uuid.uuid4().hex[:16],
            "provider": provider,
            "event_id": event_id,
            "tenant_id": tenant_id,
            "type": event_type,
            "payload": copy.deepcopy(payload),
            "status": "processed",
            "created_at": time.time(),
        }
        return True

    def list_webhook_events(
        self, limit: int = 50, tenant_id: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        if limit <= 0:
            return []
        values = [
            event
            for event in self.webhook_events.values()
            if tenant_id is None or event["tenant_id"] == tenant_id
        ]
        values.sort(key=lambda event: float(event["created_at"]), reverse=True)
        return [copy.deepcopy(event) for event in values[:limit]]

    # ------------------------------------------------------- outbound webhooks
    def save_webhook_endpoint(
        self, endpoint: Dict[str, Any]
    ) -> Dict[str, Any]:
        endpoint_id = endpoint.get("id")
        existing = self.webhook_endpoints.get(endpoint_id) if endpoint_id else None
        if endpoint_id is None:
            endpoint_id = "whe_" + uuid.uuid4().hex[:16]
        url = _validate_webhook_url(
            endpoint.get("url", existing.get("url") if existing else "")
        )
        secret = endpoint.get("secret", existing.get("secret") if existing else None)
        if not secret:
            raise BadRequest("webhook endpoint needs a signing secret")
        events = _normalize_webhook_events(
            endpoint.get("events", existing.get("events") if existing else None)
        )
        value = {
            "id": endpoint_id,
            "tenant_id": endpoint.get(
                "tenant_id",
                existing.get("tenant_id", "default") if existing else "default",
            ),
            "url": url,
            "secret_hash": hashlib.sha256(secret.encode("utf-8")).hexdigest(),
            "secret": secret,
            "events": events,
            "active": bool(
                endpoint.get(
                    "active", existing.get("active", True) if existing else True
                )
            ),
            "created_at": float(
                existing.get("created_at", time.time())
                if existing
                else endpoint.get("created_at", time.time())
            ),
        }
        with self._list_lock:
            self.webhook_endpoints[endpoint_id] = value
        return _public_webhook_endpoint(value)

    def get_webhook_endpoint(self, endpoint_id: str) -> Optional[Dict[str, Any]]:
        endpoint = self.webhook_endpoints.get(endpoint_id)
        return copy.deepcopy(endpoint) if endpoint is not None else None

    def list_webhook_endpoints(
        self,
        tenant_id: Optional[str] = None,
        active: Optional[bool] = None,
        limit: int = 100,
    ) -> List[Dict[str, Any]]:
        if limit <= 0:
            return []
        values = [
            endpoint
            for endpoint in self.webhook_endpoints.values()
            if (tenant_id is None or endpoint["tenant_id"] == tenant_id)
            and (active is None or bool(endpoint["active"]) is bool(active))
        ]
        values.sort(key=lambda endpoint: (endpoint["created_at"], endpoint["id"]))
        return [_public_webhook_endpoint(row) for row in values[:limit]]

    def create_webhook_delivery(
        self, delivery: Dict[str, Any]
    ) -> Dict[str, Any]:
        endpoint_id = delivery.get("endpoint_id")
        event_id = delivery.get("event_id")
        if not endpoint_id or not event_id:
            raise BadRequest("webhook delivery needs an endpoint and an event")
        key = delivery.get("idempotency_key") or delivery_key(endpoint_id, event_id)
        for existing in self.webhook_deliveries.values():
            if existing["idempotency_key"] == key:
                return copy.deepcopy(existing)
        created_at = float(delivery.get("created_at", time.time()))
        value = {
            "id": delivery.get("id") or ("whd_" + key[:24]),
            "endpoint_id": endpoint_id,
            "event_id": event_id,
            "idempotency_key": key,
            "attempt": int(delivery.get("attempt", 0)),
            "status": _webhook_delivery_status(delivery.get("status", "pending")),
            "response_code": delivery.get("response_code"),
            "response_snippet": str(delivery.get("response_snippet") or ""),
            "next_attempt_at": delivery.get("next_attempt_at", created_at),
            "created_at": created_at,
            "delivered_at": delivery.get("delivered_at"),
            "replay_count": int(delivery.get("replay_count", 0)),
        }
        with self._list_lock:
            existing_id = self.webhook_deliveries.get(value["id"])
            if existing_id is not None:
                raise BadRequest(f"webhook delivery {value['id']} already exists")
            self.webhook_deliveries[value["id"]] = value
        return copy.deepcopy(value)

    def get_webhook_delivery(self, delivery_id: str) -> Optional[Dict[str, Any]]:
        delivery = self.webhook_deliveries.get(delivery_id)
        return copy.deepcopy(delivery) if delivery is not None else None

    def list_webhook_deliveries(
        self,
        tenant_id: Optional[str] = None,
        status: Optional[str] = None,
        endpoint_id: Optional[str] = None,
        since: Optional[float] = None,
        limit: int = 100,
    ) -> List[Dict[str, Any]]:
        if limit <= 0:
            return []
        values = []
        for delivery in self.webhook_deliveries.values():
            endpoint = self.webhook_endpoints.get(delivery["endpoint_id"]) or {}
            if tenant_id is not None and endpoint.get("tenant_id") != tenant_id:
                continue
            if status is not None and delivery["status"] != status:
                continue
            if endpoint_id is not None and delivery["endpoint_id"] != endpoint_id:
                continue
            if since is not None and float(delivery["created_at"]) < float(since):
                continue
            values.append(delivery)
        values.sort(key=lambda row: (row["created_at"], row["id"]))
        return [copy.deepcopy(row) for row in values[:limit]]

    def update_webhook_delivery(
        self, delivery_id: str, **fields: Any
    ) -> Dict[str, Any]:
        allowed = {
            "attempt",
            "status",
            "response_code",
            "response_snippet",
            "next_attempt_at",
            "delivered_at",
            "replay_count",
        }
        unknown = set(fields) - allowed
        if unknown:
            raise BadRequest(f"unknown webhook delivery fields: {sorted(unknown)}")
        with self._list_lock:
            delivery = self.webhook_deliveries.get(delivery_id)
            if delivery is None:
                raise BadRequest(f"webhook delivery {delivery_id} not found")
            value = copy.deepcopy(delivery)
            for key, item in fields.items():
                if key == "status":
                    item = _webhook_delivery_status(item)
                elif key in ("attempt", "replay_count"):
                    item = int(item)
                elif key == "response_code" and item is not None:
                    item = int(item)
                elif key in ("next_attempt_at", "delivered_at") and item is not None:
                    item = float(item)
                value[key] = item
            self.webhook_deliveries[delivery_id] = value
        return copy.deepcopy(value)

    def get_event(self, event_id: str) -> Optional[Dict[str, Any]]:
        for event in self.events:
            if event.get("id") == event_id:
                return copy.deepcopy(event)
        return None

    def stats(self) -> Dict[str, int]:
        return {
            "characters": len(self.characters),
            "conversations": len(self.conversations),
            "messages": sum(len(items) for items in self.messages.values()),
            "memories": len(self.memories),
            "events": len(self.events),
        }

    def list_data_tenants(self) -> List[str]:
        def character_tenant(character_id: str) -> Optional[str]:
            row = self.characters.get(character_id)
            return str(row.get("tenant_id") or "default") if row else None

        tenants = {
            str(row.get("tenant_id") or "default")
            for row in self.characters.values()
        }
        tenants.update(
            str(row.get("tenant_id") or "default")
            for row in self.conversations.values()
        )
        tenants.update(
            memory_tenant(memory, character_tenant)
            for memory in self.memories.values()
        )
        return sorted(tenants)

    def _hard_delete_scoped(
        self,
        user_id: str,
        scopes: Sequence[str],
        marker: Optional[Dict[str, Any]],
    ) -> Dict[str, int]:
        """Erase only the subject's relics in ``scopes`` (#466).

        A scoped erase is a relic-level erase: a conversation may outlive the
        ``conversation``-scoped facts mined from it, and a profile relic is
        untouched when only ``conversation`` is named. Grants pointing at a
        removed relic go with it; the subject's other grants stay.
        """

        wanted = set(scopes)
        with self._list_lock:
            memory_ids = [
                memory_id
                for memory_id, memory in self.memories.copy().items()
                if memory.meta.get("user_id") == user_id
                and memory_scope(memory) in wanted
            ]
            removed = set(memory_ids)
            share_keys = [
                key for key in self.memory_shares.copy() if key[1] in removed
            ]
            for key in share_keys:
                del self.memory_shares[key]
            embedding_count = sum(
                1 for memory_id in memory_ids if memory_id in self.embeddings
            )
            # A decision row quotes the relic's text, so it is the relic's
            # content too: the whole-subject erase removes it by memory id and
            # a scoped erase must not leave a copy behind (#466).
            before_decisions = len(self.write_decisions)
            self.write_decisions = [
                row
                for row in self.write_decisions
                if row.get("memory_id") not in removed
            ]
            decision_count = before_decisions - len(self.write_decisions)
            for memory_id in memory_ids:
                self.memories.pop(memory_id, None)
                self.embeddings.pop(memory_id, None)
        erased = {
            "memories": len(memory_ids),
            "embeddings": embedding_count,
            "shares": len(share_keys),
            "write_decisions": decision_count,
        }
        if marker is not None:
            payload = dict(marker.get("payload") or {})
            payload["erased"] = erased
            with self._list_lock:
                self.events.append(
                    {
                        "id": marker.get("id") or ("evt_" + uuid.uuid4().hex[:16]),
                        "session_id": marker.get("session_id"),
                        "type": marker["type"],
                        "payload": payload,
                        "created_at": float(marker.get("created_at", time.time())),
                    }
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

        ``marker`` is an optional audit event (``dsar.erased``) written by the
        caller-supplied repository implementations that can do so atomically.
        The in-memory store has no transaction, so it appends the marker after
        the deletions, exactly like the previous service-level behaviour.

        ``scopes`` narrows the erase to relics in those memory scopes (#466).
        Only the selected relics, their embeddings and the grants pointing at
        them are removed; conversations, messages and the subject's relics in
        other scopes stay. ``None`` keeps the whole-subject erase.

        Concurrency: mapping collections are read through an atomic ``.copy()``
        snapshot and the four list collections are rebuilt in place under
        ``_list_lock`` (also taken by their writers), so a row present at the
        snapshot is erased with the subject and a row written after the snapshot
        is still present when the erase returns. The erase never raises on a
        concurrent insert and never drops a row it did not select.
        """

        scopes = normalise_scopes(scopes)
        if scopes is not None:
            return self._hard_delete_scoped(user_id, scopes, marker)

        erased: Dict[str, int] = {}

        conversation_ids = [
            conversation_id
            for conversation_id, conversation in self.conversations.copy().items()
            if conversation.get("user_id") == user_id
        ]
        # P30a (#33): a scene belongs to its conversation and a membership to
        # its scene, so both are selected through the conversation ids.
        scene_ids = [
            scene_id
            for scene_id, scene in self.scenes.copy().items()
            if scene["conversation_id"] in conversation_ids
        ]
        member_keys = [
            key for key in self.scene_members.copy() if key[0] in set(scene_ids)
        ]
        for key in member_keys:
            del self.scene_members[key]
        erased["scene_members"] = len(member_keys)
        for scene_id in scene_ids:
            del self.scenes[scene_id]
        erased["scenes"] = len(scene_ids)

        memory_ids = [
            memory_id
            for memory_id, memory in self.memories.copy().items()
            if memory.meta.get("user_id") == user_id
        ]
        # #462: a grant is deleted before its relic, and the subject's own
        # grants go with it: "who else may read my relics" is their data.
        stale_shares = [
            key
            for key, row in self.memory_shares.copy().items()
            if (
                row["grantee_kind"] == "user" and row["grantee_id"] == user_id
            )
            or row["memory_id"] in memory_ids
            or row["granted_by"] == user_id
        ]
        for key in stale_shares:
            del self.memory_shares[key]
        erased["shares"] = len(stale_shares)

        for memory_id in memory_ids:
            del self.memories[memory_id]
        erased["memories"] = len(memory_ids)

        with self._list_lock:
            media_ids = [
                asset_id
                for asset_id, row in self.media_assets.items()
                if row.get("user_id") == user_id
            ]
            review_ids = [
                review_id
                for review_id, row in self.media_reviews.items()
                if row.get("asset_id") in media_ids
            ]
            for review_id in review_ids:
                del self.media_reviews[review_id]
            for asset_id in media_ids:
                del self.media_assets[asset_id]
        erased["media_reviews"] = len(review_ids)
        erased["media_assets"] = len(media_ids)

        message_ids = [
            message["id"]
            for conversation_id in conversation_ids
            for message in self.messages.get(conversation_id, [])
            if message.get("id")
        ]
        # #582: the conversation row and its messages leave under the lock the
        # append takes, so ``append_message_if_conversation_exists`` cannot
        # insert between this pop and the next. Ordering here is messages then
        # conversation (the count below is the messages row count), and either
        # order is safe once both are inside the same critical section.
        conversation_tenants = {
            conversation_id: str(
                (self.conversations.get(conversation_id) or {}).get(
                    "tenant_id", "default"
                )
            )
            for conversation_id in conversation_ids
        }
        with self._list_lock:
            erased["messages"] = sum(
                len(self.messages.pop(conversation_id, []) or [])
                for conversation_id in conversation_ids
            )
            for conversation_id in conversation_ids:
                self.conversations.pop(conversation_id, None)
            gone = set(conversation_ids)
            for exposure_id in [
                key for key, row in self.persona_exposures.items()
                if row["conversation_id"] in gone
            ]:
                del self.persona_exposures[exposure_id]
        erased["conversations"] = len(conversation_ids)
        # #625: replay frames are addressable by ``<conversation>:<turn>``, so
        # they are selected through the same conversation ids the erase just
        # removed. Tenant is part of the key; read it from the row before the
        # pop above, or fall back to the default this adapter writes.
        erased["stream_frames"] = sum(
            self.drop_stream_frames(
                conversation_tenants[conversation_id], conversation_id
            )
            for conversation_id in conversation_ids
        )

        # P12a rows: an episode is derived from a conversation and its links
        # from the memories it names, so both are selected through the ids
        # erased above. A write decision is selected through the relic it
        # judged, and also through its own conversation/user columns: a
        # rejected candidate was never written, so it has no memory to reach it
        # by while still quoting the refused text.
        erased_conversations = set(conversation_ids)
        erased_memories = set(memory_ids)
        with self._episode_lock:
            episode_ids = [
                episode_id
                for episode_id, episode in self.episodes.copy().items()
                if episode["conversation_id"] in erased_conversations
            ]
            link_count = 0
            for episode_id in episode_ids:
                self.episodes.pop(episode_id, None)
                link_count += len(self.episode_memories.pop(episode_id, set()))
        erased["episodes"] = len(episode_ids)
        erased["episode_memories"] = link_count
        with self._list_lock:
            before_decisions = len(self.write_decisions)
            self.write_decisions = [
                row
                for row in self.write_decisions
                if row.get("memory_id") not in erased_memories
                and row.get("conversation_id") not in erased_conversations
                and row.get("user_id") != user_id
            ]
            erased["write_decisions"] = before_decisions - len(self.write_decisions)

        block_keys = [key for key in list(self.blocks) if key[1] == user_id]
        for key in block_keys:
            self.blocks.pop(key, None)
        erased["blocks"] = len(block_keys)

        idempotency_keys = _idempotency_keys_for_user(
            (
                (key, value.get("response"))
                for key, value in self.idempotency.copy().items()
            ),
            user_id,
            conversation_ids,
            message_ids,
        )
        for key in idempotency_keys:
            del self.idempotency[key]
        erased["idempotency"] = len(idempotency_keys)

        with self._outbox_lock:
            outbox_ids = [
                row["id"]
                for row in self.outbox
                if _json_references_user(
                    row.get("payload"),
                    user_id,
                    conversation_ids + message_ids,
                )
            ]
            if outbox_ids:
                removed = set(outbox_ids)
                self.outbox = [
                    row for row in self.outbox if row["id"] not in removed
                ]
                self.outbox_consumers = {
                    key: value
                    for key, value in self.outbox_consumers.items()
                    if key[1] not in removed
                }
        erased["outbox"] = len(outbox_ids)

        before_usage = len(self.usage_records)
        self.usage_records = [
            record
            for record in self.usage_records
            if record.get("user_id") != user_id
            and record.get("conversation_id") not in conversation_ids
        ]
        erased["usage"] = before_usage - len(self.usage_records)

        before_traces = len(self.turn_traces)
        with self._trace_lock:
            self.turn_traces = {
                turn_id: trace
                for turn_id, trace in self.turn_traces.items()
                if trace.get("user_id") != user_id
                and trace.get("conversation_id") not in conversation_ids
            }
        erased["traces"] = before_traces - len(self.turn_traces)

        before_retrievals = len(self.turn_retrievals)
        self.turn_retrievals = {
            turn_id: record
            for turn_id, record in self.turn_retrievals.items()
            if record.get("user_id") != user_id
            and record.get("conversation_id") not in conversation_ids
        }
        erased["retrievals"] = before_retrievals - len(self.turn_retrievals)
        before_records = len(self.turn_records)
        with self._trace_lock:
            self.turn_records = {
                record_id: record
                for record_id, record in self.turn_records.items()
                if record.get("user_id") != user_id
                and record.get("conversation_id") not in conversation_ids
            }
        erased["turn_records"] = before_records - len(self.turn_records)

        with self._list_lock:
            job_ids = [
                job_id
                for job_id, job in self.jobs.copy().items()
                if _json_references_user(
                    job.get("payload"),
                    user_id,
                    conversation_ids + message_ids,
                )
            ]
            for job_id in job_ids:
                del self.jobs[job_id]
            erased["jobs"] = len(job_ids)

        webhook_erased = 0
        for event in self.webhook_events.values():
            if _json_references_user(
                event.get("payload"), user_id, conversation_ids + message_ids
            ):
                event["payload"] = copy.deepcopy(ERASED_WEBHOOK_PAYLOAD)
                webhook_erased += 1
        erased["webhook_events"] = webhook_erased

        relationship_keys = [
            key for key in list(self.relationships) if key[1] == user_id
        ]
        for key in relationship_keys:
            del self.relationships[key]
        event_ids = [key for key, row in self.relationship_events.items()
                     if row["user_id"] == user_id]
        for key in event_ids:
            del self.relationship_events[key]
        erased["relationships"] = len(relationship_keys) + len(event_ids)

        with self._list_lock:
            removed = [
                index
                for index, transaction in enumerate(self.transactions)
                if transaction.get("user_id") == user_id
            ]
            for index in reversed(removed):
                del self.transactions[index]
            erased["transactions"] = len(removed)

        with self._list_lock:
            removed = [
                index
                for index, log in enumerate(self.moderation)
                if log.get("reporter_id") == user_id
            ]
            for index in reversed(removed):
                del self.moderation[index]
            erased["moderation"] = len(removed)

        subscription_keys = [
            key for key in list(self.subscriptions) if key[1] == user_id
        ]
        for key in subscription_keys:
            del self.subscriptions[key]
        erased["subscriptions"] = len(subscription_keys)

        prefs_keys = [
            key for key in list(self.proactive_prefs) if key[1] == user_id
        ]
        for key in prefs_keys:
            del self.proactive_prefs[key]
        erased["proactive_prefs"] = len(prefs_keys)

        # P32a (#35): receipts name the subject; an unattributed row stays.
        delivery_ids = [
            delivery_id
            for delivery_id, row in self.deliveries.items()
            if user_id and row.get("user_id") == user_id
        ]
        for delivery_id in delivery_ids:
            del self.deliveries[delivery_id]
        erased["proactive_deliveries"] = len(delivery_ids)

        with self._list_lock:
            removed = [
                index
                for index, event in enumerate(self.proactive)
                if event.get("user_id") == user_id
            ]
            for index in reversed(removed):
                del self.proactive[index]
            ledger_ids = [decision_id for decision_id, row
                          in self.proactive_decisions.items() if row.get("user_id") == user_id]
            for decision_id in ledger_ids:
                del self.proactive_decisions[decision_id]
                self.proactive_outcomes.pop(decision_id, None)
            erased["proactive"] = len(removed) + len(ledger_ids)

        # #710: the inbox rows are subject-scoped delivery state over those
        # decisions, so they go with them rather than outliving the erase.
        inbox_keys = [
            key
            for key, row in list(self.inbox_items.items())
            if row.get("user_id") == user_id
        ]
        for key in inbox_keys:
            del self.inbox_items[key]
        erased["inbox_items"] = len(inbox_keys)

        with self._list_lock:
            pattern_ids = [
                pattern_id
                for pattern_id, row in self.memory_patterns.items()
                if row.get("user_id") == user_id
            ]
            for pattern_id in pattern_ids:
                del self.memory_patterns[pattern_id]
            approval_ids = [
                approval_id
                for approval_id, row in self.memory_approvals.items()
                if row.get("user_id") == user_id
            ]
            for approval_id in approval_ids:
                del self.memory_approvals[approval_id]
        erased["patterns"] = len(pattern_ids)
        erased["approvals"] = len(approval_ids)

        surviving_ids = set(self.memories.copy())
        embedding_ids = [
            memory_id
            for memory_id in self.embeddings.copy()
            if memory_id not in surviving_ids
        ]
        for memory_id in embedding_ids:
            del self.embeddings[memory_id]
        erased["embeddings"] = len(embedding_ids)

        session_ids = set(conversation_ids)
        with self._list_lock:
            erased_event_ids = {
                event.get("id")
                for event in self.events
                if event.get("type") != "dsar.erased"
                and (
                    event.get("session_id") in session_ids
                    or (event.get("payload") or {}).get("user_id") == user_id
                )
            }
            delivery_ids = [
                delivery_id
                for delivery_id, delivery in self.webhook_deliveries.copy().items()
                if delivery.get("event_id") in erased_event_ids
            ]
            for delivery_id in delivery_ids:
                del self.webhook_deliveries[delivery_id]
            erased["webhook_deliveries"] = len(delivery_ids)

            removed = [
                index
                for index, event in enumerate(self.events)
                if event.get("type") != "dsar.erased"
                and (
                    event.get("session_id") in session_ids
                    or (event.get("payload") or {}).get("user_id") == user_id
                )
            ]
            for index in reversed(removed):
                del self.events[index]
            erased["events"] = len(removed)
        # #612: the one table a subject erase cannot reach is still counted, so
        # the marker carries one key per real table. ``lar_state`` is keyed by
        # character and has no user column (``dsar.ERASE_EXEMPTIONS``), so this
        # zero is structural, not a missing count: a non-zero value only becomes
        # possible when a sweep names the characters the erase touched, which is
        # a different path (G3, #120).
        erased["lar_state"] = 0
        if marker is not None:
            payload = dict(marker.get("payload") or {})
            payload["erased"] = erased
            with self._list_lock:
                self.events.append(
                    {
                        "id": marker.get("id") or ("evt_" + uuid.uuid4().hex[:16]),
                        "session_id": marker.get("session_id"),
                        "type": marker["type"],
                        "payload": payload,
                        "created_at": float(marker.get("created_at", time.time())),
                    }
                )
        return erased

    # -------------------------------------------------------------- embeddings
    def _embedding_tenant(self, memory_id: str) -> Optional[str]:
        """The tenant that owns this id, or ``None`` for an orphan id."""

        memory = self.memories.get(memory_id)
        if memory is None:
            return None
        return memory_tenant(
            memory,
            lambda character_id: (
                self.characters.get(character_id) or {}
            ).get("tenant_id"),
        )

    def save_embedding(
        self, memory_id: str, model: str, vector: Sequence[float]
    ) -> None:
        values = [float(value) for value in vector]
        tenant = self._embedding_tenant(memory_id) or ""
        if tenant:
            for other_id, models in dict(self.embeddings).items():
                if self._embedding_tenant(other_id) != tenant:
                    continue
                stored = models.get(model)
                if stored is None or len(stored["vector"]) == len(values):
                    continue
                raise EmbeddingDimensionMismatch(
                    model, len(stored["vector"]), model, len(values)
                )
        self.embeddings.setdefault(memory_id, {})[model] = {
            "tenant": tenant,
            "vector": values,
            "updated_at": time.time(),
        }

    def get_embeddings(
        self, memory_ids: Sequence[str], model: Optional[str] = None
    ) -> Dict[str, List[float]]:
        result: Dict[str, List[float]] = {}
        for memory_id in memory_ids:
            models = self.embeddings.get(memory_id)
            if not models:
                continue
            if model is not None:
                stored = models.get(model)
            else:
                stored = max(models.values(), key=lambda row: row["updated_at"])
            if stored is not None:
                result[memory_id] = list(stored["vector"])
        return result

    def delete_embeddings(self, memory_ids: Sequence[str]) -> None:
        for memory_id in memory_ids:
            self.embeddings.pop(memory_id, None)

    def exact_embedding_scan(
        self, tenant_id: str, vector: Sequence[float], k: int, *, model: str,
        ef_search: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        rows = [
            (memory_id, stored["vector"])
            for memory_id, models in list(self.embeddings.items())
            for stored in [models.get(model)]
            if stored is not None and stored["tenant"] == str(tenant_id)
        ]
        return rank_embedding_rows(rows, vector, k)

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
        """The in-memory store scans exactly; there is no ANN index to build."""

        return {
            "mode": "json",
            "kind": str(kind).lower(),
            "dimension": int(dimension),
            "tenant_id": None if tenant_id is None else str(tenant_id),
            "index": None,
            "created": False,
            "rebuilt": False,
            "reason": "exact scan; no ANN index",
        }

    def drop_embedding_index(self, index_name: str, *, concurrent: bool = True) -> bool:
        return False

    # ------------------------------------------------------------------- lore
    def save_lore_entries(
        self, character_id: str, entries: Sequence[Dict[str, Any]]
    ) -> None:
        character = str(character_id)
        rows = _lore_rows(character, entries)
        with self._list_lock:
            self.lore_entries[character] = copy.deepcopy(rows)

    def list_lore_entries(self, character_id: str) -> List[Dict[str, Any]]:
        with self._list_lock:
            rows = copy.deepcopy(self.lore_entries.get(str(character_id), []))
        rows.sort(key=lambda row: (-row["priority"], row["ordinal"], row["id"]))
        return rows

    # ---------------------------------------------------------------- pruning
    def prune_events(self, before: float, keep_types: Sequence[str] = ()) -> int:
        keep = set(keep_types)
        kept: List[Dict[str, Any]] = []
        removed = 0
        # Rebuild and rebind under the same lock as ``hard_delete_user_data``'s
        # index scan/delete (#170): without it a prune landing mid-erase
        # replaces the list the erase's indexes were computed against, so the
        # erase deletes a row it did not select and leaves the doomed one live.
        with self._list_lock:
            for event in self.events:
                if float(event.get("created_at") or 0.0) < before and event.get(
                    "type"
                ) not in keep:
                    removed += 1
                    continue
                kept.append(event)
            self.events = kept
        return removed

    def prune_jobs(self, before: float, statuses: Sequence[str] = ()) -> int:
        wanted = set(statuses) or {"done", "dead", "failed"}
        kept: Dict[str, Dict[str, Any]] = {}
        removed = 0
        # scan and rebind under the same lock ``enqueue_job`` inserts under
        # (#173): otherwise an insert inside the scan raises and an insert
        # between the scan and the rebind is discarded by ``self.jobs = kept``.
        with self._list_lock:
            for job_id, job in self.jobs.items():
                if float(job.get("updated_at") or 0.0) < before and job.get(
                    "status"
                ) in wanted:
                    removed += 1
                    continue
                kept[job_id] = job
            self.jobs = kept
        return removed

    def close(self) -> None:
        return None


    # ------------------------------------------------------------------ outbox
    @contextmanager
    def transaction(self) -> Iterator["InMemoryRepository"]:
        """Roll back the event and outbox journal.

        ``events``, ``outbox`` rows, ``outbox_consumers`` offsets and
        relationship state/events written through this adapter are snapshotted
        (deep copy) and restored when the block raises. The event list joined
        the journal with P01b-2b: a traced turn writes its audit row and outbox
        pointer in one transaction, and an adapter cannot claim that pair is
        atomic while only half of it rolls back. Relationships joined for #29:
        a reset writes state, reset event and audit decision in one transaction,
        so a failed audit must not leave the first two behind. Moderation,
        blocks, subscriptions, transactions, webhook events/deliveries, jobs
        and the audit ledger joined for #47 review F3: a moderation or block
        write, a payment webhook and its ledger row, and a traced event's audit
        row are each one unit on this adapter too. Other InMemoryRepository
        writes (characters, conversations, memories, ...) are still outside
        this journal.
        """

        with self._outbox_lock:
            with self._list_lock:
                events = copy.deepcopy(self.events)
                outbox = copy.deepcopy(self.outbox)
                offsets = copy.deepcopy(self.outbox_consumers)
                relationships = copy.deepcopy(self.relationships)
                relationship_events = copy.deepcopy(self.relationship_events)
                moderation = copy.deepcopy(self.moderation)
                blocks = copy.copy(self.blocks)
                subscriptions = copy.deepcopy(self.subscriptions)
                transactions = copy.deepcopy(self.transactions)
                webhook_events = copy.deepcopy(self.webhook_events)
                webhook_deliveries = copy.deepcopy(self.webhook_deliveries)
                jobs = copy.deepcopy(self.jobs)
            with self._audit_lock:
                audit_ledger = copy.deepcopy(self.audit_ledger)
            try:
                yield self
            except BaseException:
                with self._list_lock:
                    self.events = events
                    self.outbox, self.outbox_consumers = outbox, offsets
                    self.relationships = relationships
                    self.relationship_events = relationship_events
                    self.moderation = moderation
                    self.blocks = blocks
                    self.subscriptions = subscriptions
                    self.transactions = transactions
                    self.webhook_events = webhook_events
                    self.webhook_deliveries = webhook_deliveries
                    self.jobs = jobs
                with self._audit_lock:
                    self.audit_ledger = audit_ledger
                raise

    def append_outbox_event(self, event: Dict[str, Any]) -> Dict[str, Any]:
        stored = _normalize_outbox_event(event)
        with self._outbox_lock:
            self.outbox.append(copy.deepcopy(stored))
        return copy.deepcopy(stored)

    def claim_outbox_events(self, consumer: str, limit: int = 10, lease_seconds: float = 60.0,
                            *, now: Optional[float] = None,
                            max_attempts: Optional[int] = None,
                            tenant_id: Optional[str] = None) -> List[Dict[str, Any]]:
        if not str(consumer or "").strip():
            raise BadRequest("outbox consumer requires a name")
        tenant = _outbox_tenant(tenant_id)
        current = time.time() if now is None else float(now)
        cap = None if max_attempts is None else max(0, int(max_attempts))
        claimed: List[Dict[str, Any]] = []
        with self._outbox_lock:
            for row in self.outbox:
                if len(claimed) >= max(0, int(limit)):
                    break
                if str(row.get("tenant_id") or OUTBOX_DEFAULT_TENANT) != tenant:
                    continue
                if cap is not None and int(row["attempts"]) >= cap:
                    continue
                if row["published_at"] is not None or float(row["available_at"]) > current:
                    continue
                if row.get("lease_expires_at") is not None and float(row["lease_expires_at"]) > current:
                    continue
                row.update(
                    attempts=int(row["attempts"]) + 1,
                    locked_by=consumer,
                    locked_at=current,
                    lease_expires_at=current + float(lease_seconds),
                )
                claimed.append(copy.deepcopy(row))
        return claimed

    def record_outbox_offset(self, consumer: str, event_id: str, *, now: Optional[float] = None) -> bool:
        key = (str(consumer), str(event_id))
        with self._outbox_lock:
            if key in self.outbox_consumers:
                return False
            self.outbox_consumers[key] = time.time() if now is None else float(now)
            return True

    def outbox_offset_recorded(self, consumer: str, event_id: str) -> bool:
        return (str(consumer), str(event_id)) in self.outbox_consumers

    def complete_outbox_event(self, consumer: str, event_id: str, *, now: Optional[float] = None) -> bool:
        """Fenced publish: only the live lease holder may complete the event."""

        current = time.time() if now is None else float(now)
        with self._outbox_lock:
            for row in self.outbox:
                if row["id"] != event_id or row.get("locked_by") != consumer:
                    continue
                expires = row.get("lease_expires_at")
                if expires is None or float(expires) <= current:
                    return False
                row.update(published_at=current, locked_by=None, locked_at=None, lease_expires_at=None)
                return True
        return False

    def fail_outbox_event(self, consumer: str, event_id: str, *, error: str,
                          retry_at: Optional[float] = None,
                          now: Optional[float] = None) -> bool:
        current = time.time() if now is None else float(now)
        with self._outbox_lock:
            for row in self.outbox:
                if row["id"] != event_id or row.get("locked_by") != consumer:
                    continue
                expires = row.get("lease_expires_at")
                if expires is None or float(expires) <= current:
                    return False
                row.update(
                    last_error=str(error)[:500],
                    available_at=current if retry_at is None else float(retry_at),
                    locked_by=None, locked_at=None, lease_expires_at=None,
                )
                return True
        return False

    def replay_outbox_event(self, event_id: str, *, now: Optional[float] = None,
                            tenant_id: Optional[str] = None) -> bool:
        tenant = _outbox_tenant(tenant_id)
        current = time.time() if now is None else float(now)
        with self._outbox_lock:
            for row in self.outbox:
                if row["id"] != event_id or row["published_at"] is not None:
                    continue
                if str(row.get("tenant_id") or OUTBOX_DEFAULT_TENANT) != tenant:
                    continue
                row.update(attempts=0, last_error=None, available_at=current,
                           locked_by=None, locked_at=None, lease_expires_at=None)
                return True
        return False

    def replay_outbox_events(self, *, since: Optional[float] = None,
                             event_type: Optional[str] = None,
                             tenant_id: Optional[str] = None, limit: int = 50,
                             now: Optional[float] = None) -> List[str]:
        tenant = _outbox_tenant(tenant_id)
        wanted_type = _outbox_event_type(event_type)
        stamp = _outbox_since(since)
        current = time.time() if now is None else float(now)
        selected: List[str] = []
        with self._outbox_lock:
            rows = sorted(
                (row for row in self.outbox if row["published_at"] is None),
                key=lambda row: (float(row["available_at"]), str(row["id"])),
            )
            for row in rows:
                if len(selected) >= max(0, int(limit)):
                    break
                if str(row.get("tenant_id") or OUTBOX_DEFAULT_TENANT) != tenant:
                    continue
                if wanted_type is not None and str(row.get("type")) != wanted_type:
                    continue
                if stamp is not None and float(row["occurred_at"]) < stamp:
                    continue
                row.update(attempts=0, last_error=None, available_at=current,
                           locked_by=None, locked_at=None, lease_expires_at=None)
                selected.append(str(row["id"]))
        return selected

    def list_outbox_events(self, *, limit: int = 50, dead_letter: bool = False,
                           max_attempts: int = 5, tenant_id: Optional[str] = None,
                           event_type: Optional[str] = None,
                           since: Optional[float] = None,
                           all_tenants: bool = False) -> List[Dict[str, Any]]:
        tenant = _outbox_list_tenant(tenant_id, all_tenants)
        wanted_type = _outbox_event_type(event_type)
        stamp = _outbox_since(since)
        with self._outbox_lock:
            rows = [copy.deepcopy(row) for row in self.outbox
                    if row["published_at"] is None]
        if tenant is not None:
            rows = [row for row in rows
                    if str(row.get("tenant_id") or OUTBOX_DEFAULT_TENANT) == tenant]
        if wanted_type is not None:
            rows = [row for row in rows if str(row.get("type")) == wanted_type]
        if stamp is not None:
            rows = [row for row in rows if float(row["occurred_at"]) >= stamp]
        if dead_letter:
            rows = [row for row in rows if int(row["attempts"]) >= int(max_attempts)
                    and row.get("last_error")]
        rows.sort(key=lambda row: (float(row["available_at"]), str(row["id"])))
        return rows[: max(0, int(limit))]

    def outbox_backlog(
        self,
        now: Optional[float] = None,
        max_attempts: int = OUTBOX_DEAD_LETTER_ATTEMPTS,
    ) -> Dict[str, Any]:
        """Undispatched depth, dead letters and the oldest row's age.

        Read-only and payload-free: readiness needs a number, not a message.
        ``oldest_age`` is ``None`` when nothing is pending, so a caller can
        tell "empty" apart from "just written at epoch zero". ``max_attempts``
        is the dispatcher's effective budget (#627 review F2); a row at or
        above it is one the running dispatcher will never claim again.
        """

        cap = max(1, int(max_attempts))
        moment = time.time() if now is None else float(now)
        with self._outbox_lock:
            pending = [
                row for row in self.outbox if row.get("published_at") is None
            ]
            dead = [
                row
                for row in pending
                if int(row.get("attempts") or 0) >= cap
                and row.get("last_error")
            ]
            oldest = min(
                (float(row.get("occurred_at") or 0.0) for row in pending),
                default=None,
            )
        return {
            "pending": len(pending),
            "dead_letter": len(dead),
            "oldest_age": (
                None if oldest is None else max(0.0, moment - oldest)
            ),
        }

    def list_outbox_tenants(self) -> List[str]:
        """Tenants holding at least one undispatched row, sorted.

        The worker's dispatcher is tenant-bound, so it needs exactly the tenant
        set that can do work. This is a read-only discovery query: it names no
        payload, and an empty result means no tenant needs a claim.
        """

        with self._outbox_lock:
            return sorted(
                {
                    str(row.get("tenant_id") or OUTBOX_DEFAULT_TENANT)
                    for row in self.outbox
                    if row["published_at"] is None
                }
            )

class SqliteRepository(
    _PersonaVersionStore, _PersonaExperimentStore, _RelationshipStore
):
    """Durable local adapter. One connection, guarded by a re-entrant lock."""

    # BEGIN IMMEDIATE covers domain writes and outbox writes together, which is
    # what lets an atomic dispatch roll back a crashed handler's side effect.
    durable_transactions = True

    # #20 P17a: same tenant order as ``_meta_tenant``, in one SQL predicate.
    _BULK_MEMORY_TENANT_SQL = (
        "CASE WHEN COALESCE(json_extract(m.meta, '$.character_id'), '') = '' "
        "THEN COALESCE(NULLIF(json_extract(m.meta, '$.tenant_id'), ''), 'default') "
        "ELSE COALESCE(NULLIF((SELECT c.tenant_id FROM characters c "
        "WHERE c.id = json_extract(m.meta, '$.character_id')), ''), 'default') END"
    )
    _BULK_MEMORY_LOCK_SQL = ""

    @property
    def shares_state_across_processes(self) -> bool:
        """A file database is reachable by another process; ``:memory:`` is not.

        Postgres inherits this and sets ``path`` to its DSN, so the same
        property answers for both durable adapters (#625 P07c-3).
        """

        return str(getattr(self, "path", ":memory:")) != ":memory:"

    def __init__(
        self,
        path: str = ":memory:",
        *,
        apply_migrations: bool = True,
        read_only: Optional[bool] = None,
        at_rest: Optional[Any] = None,
        max_ids_per_call: int = DEFAULT_MAX_IDS_PER_CALL,
        max_filter_results: int = DEFAULT_MAX_FILTER_RESULTS,
    ) -> None:
        self.max_ids_per_call = _bulk_bound("max_ids_per_call", max_ids_per_call)
        self.max_filter_results = _bulk_bound(
            "max_filter_results", max_filter_results
        )
        # ``read_only`` defaults to the ``apply_migrations`` negation so every
        # existing non-migrating caller (``db plan``) keeps its read-only view
        # (#225). ``db repair --apply`` is the one caller that needs a writable
        # connection that still does not migrate (#339 B1).
        if read_only is None:
            read_only = not apply_migrations
        if apply_migrations and read_only:
            raise ValueError("a migrating repository cannot be read-only")
        self.path = path
        self._lock = threading.RLock()
        # ``None`` keeps plaintext spans for a store that never enabled sealing
        # (and for the read-only admin commands); the factory passes the real
        # seam when ``LARES_AT_REST=seal`` (P46b-2d).
        self._at_rest = at_rest
        self._connection = sqlite3.connect(
            path, check_same_thread=False, timeout=5.0
        )
        self._connection.row_factory = sqlite3.Row
        # #224 review: one drift line per version per open, not per migrate.
        self._reported_drift: set[int] = set()
        # v17 probe, resolved on first claim: a database that never migrated
        # has no queue_tenants and must claim exactly as it did before DRR.
        self._drr_ready: Optional[bool] = None
        with self._lock:
            if path != ":memory:":
                if apply_migrations:
                    try:
                        self._connection.execute("PRAGMA journal_mode=WAL")
                    except sqlite3.OperationalError:
                        # Another opener holds the write lock. The journal mode
                        # is a persistent property of the file, so keep the one
                        # already on disk instead of failing startup (#226).
                        pass
                elif read_only:
                    # ``db plan`` reads a database without touching it (#225).
                    self._connection.execute("PRAGMA query_only=ON")
            self._connection.execute("PRAGMA foreign_keys=ON")
            self._connection.execute("PRAGMA busy_timeout=5000")
            if apply_migrations:
                self._migrate()
                # Additive bootstrap: no versioned migration yet (#8 owns that).
                self._connection.executescript(OUTBOX_SCHEMA)
                self._connection.executescript(USAGE_SCHEMA)
                self._connection.executescript(TRACE_SCHEMA)
                self._connection.executescript(RETRIEVAL_SCHEMA)
                self._connection.executescript(PATTERN_SCHEMA)
                self._connection.executescript(STREAM_REPLAY_SCHEMA)
                self._ensure_column(
                    "usage_records", "currency", "TEXT NOT NULL DEFAULT 'usd'"
                )
                self._connection.commit()
        self._transaction_depth = 0

    def _ensure_column(self, table: str, column: str, ddl: str) -> None:
        """Add a column to a database created before the column existed.

        SQLite has no ``ADD COLUMN IF NOT EXISTS``, so the presence check is
        explicit. ``table``/``column``/``ddl`` are adapter constants, never
        caller input.
        """

        rows = self._connection.execute(
            "PRAGMA table_info(" + table + ")"
        ).fetchall()
        if column not in {str(row["name"]) for row in rows}:
            self._connection.execute(
                "ALTER TABLE " + table + " ADD COLUMN " + column + " " + ddl
            )

    # ------------------------------------------------------------------ schema
    def _migrate(self) -> None:
        """Apply every pending step under one exclusive lock (#226)."""

        if not self._acquire_migration_lock(migration_lock_wait()):
            raise MigrationLockBusy(
                "migration lock busy: another process is migrating"
            )
        try:
            self._apply_migrations()
            self._connection.commit()
        except BaseException:
            self._connection.rollback()
            raise
        finally:
            self._release_migration_lock()
        self._report_schema_drift()

    def _acquire_migration_lock(self, wait: float) -> bool:
        """``BEGIN IMMEDIATE`` retried for up to ``wait`` seconds (#226).

        SQLite has no advisory lock: an immediate write transaction is the only
        cross-process lock that makes a second migrator wait instead of
        interleaving. The busy timeout is lowered so a poll is short, then
        restored before the steps run.
        """

        deadline = time.monotonic() + wait
        self._connection.execute("PRAGMA busy_timeout=250")
        try:
            while True:
                try:
                    self._connection.execute("BEGIN IMMEDIATE")
                    return True
                except sqlite3.OperationalError as error:
                    message = str(error).lower()
                    if "locked" not in message and "busy" not in message:
                        raise
                    if time.monotonic() >= deadline:
                        return False
                    time.sleep(0.05)
        finally:
            self._connection.execute("PRAGMA busy_timeout=5000")

    def _release_migration_lock(self) -> None:
        """End the immediate transaction if the caller left one open."""

        if self._connection.in_transaction:
            self._connection.rollback()

    def _exec_script(self, script: str) -> None:
        """Run a DDL script one statement at a time inside the caller's transaction.

        ``executescript`` commits any open transaction before it runs (sqlite3
        docs), which would drop the migration lock between steps (#226), so the
        loop cannot use it.
        """

        for statement in script.split(";"):
            if statement.strip():
                self._connection.execute(statement)

    def _apply_migrations(self) -> None:
        # #232: validate before the first statement of any kind, so a broken
        # registry cannot leave even the ``schema_migrations`` table behind.
        registry = steps()
        self._connection.execute(
            "CREATE TABLE IF NOT EXISTS schema_migrations ("
            "version INTEGER PRIMARY KEY, applied_at REAL NOT NULL)"
        )
        # #224: the column is added on open and is outside SCHEMA_VERSION. A
        # database migrated before this change keeps NULL on its old rows.
        migration_columns = {
            row["name"]
            for row in self._connection.execute(
                "PRAGMA table_info(schema_migrations)"
            )
        }
        if "checksum" not in migration_columns:
            self._connection.execute(
                "ALTER TABLE schema_migrations ADD COLUMN checksum TEXT"
            )
        row = self._connection.execute(
            "SELECT MAX(version) AS version FROM schema_migrations"
        ).fetchone()
        current = int(row["version"] or 0) if row else 0
        # #232: one walk over the registry. Each step carries the exact text
        # the old ``if current < n`` block executed, so the recorded digest
        # (``#224``) does not move. ``steps()`` re-validates before any DDL:
        # a gap or a duplicate raises instead of skipping a version.
        adapter = SqliteMigrationConnection(
            self._connection.execute, self._exec_script
        )
        for step in registry:
            if step.version <= current:
                continue
            step.up(adapter)
            self._record_migration(step.version)
            step.post_check(adapter)

    def _record_migration(self, version: int) -> None:
        """Store the step row with the digest of the SQL that just ran (#224)."""
        self._connection.execute(
            "INSERT INTO schema_migrations (version, applied_at, checksum) "
            "VALUES (?, ?, ?)",
            (version, time.time(), migration_checksum(MIGRATION_STEPS[version])),
        )

    def _report_schema_drift(self) -> None:
        """One stderr line per drifted row; never repairs, never raises."""
        for row in self._connection.execute(
            "SELECT version, checksum FROM schema_migrations ORDER BY version"
        ).fetchall():
            version = int(row["version"])
            if version in self._reported_drift:
                continue
            if (
                migration_checksum_verdict(version, row["checksum"], MIGRATION_STEPS)
                != "drift"
            ):
                continue
            expected = migration_checksum(MIGRATION_STEPS[version])
            self._reported_drift.add(version)
            print(
                f"schema drift: version {int(row['version'])} "
                f"recorded {row['checksum']} expected {expected}",
                file=sys.stderr,
            )

    def migrate(self) -> None:
        with self._lock:
            self._migrate()

    def schema_version(self) -> int:
        row = self._fetchone(
            "SELECT MAX(version) AS version FROM schema_migrations"
        )
        return int(row["version"] or 0) if row else 0

    # P06f (#8): ``db repair`` reads and repairs the ledger through these
    # three methods, so the SQL stays in the adapter that owns the dialect.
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
        del name  # v1/v2/v3 rows carry no name column; the ledger has no name.
        self._execute(
            "INSERT INTO schema_migrations (version, applied_at, checksum) "
            "VALUES (?, ?, ?) ON CONFLICT(version) DO NOTHING",
            (int(version), float(applied_at), str(checksum)),
        )

    def set_migration_checksum(self, version: int, checksum: str) -> None:
        self._execute_count(
            "UPDATE schema_migrations SET checksum = ? WHERE version = ?",
            (str(checksum), int(version)),
        )

    def _recorded_versions(self) -> Optional[List[int]]:
        """Versions in ``schema_migrations``, or ``None`` when the table is absent.

        Only a really absent table means "empty database". A table that exists
        but cannot be read (locked, read-only, I/O error) must raise: reporting
        it as an empty database told ``db plan`` users the opposite of the truth
        (#225 review B1).
        """

        table = self._fetchone(
            "SELECT name FROM sqlite_master "
            "WHERE type = 'table' AND name = 'schema_migrations'"
        )
        if table is None:
            return None
        return [
            int(row["version"])
            for row in self._fetchall(
                "SELECT version FROM schema_migrations ORDER BY version"
            )
        ]

    def pending_migrations(self) -> List[Dict[str, Any]]:
        """Steps ``schema_migrations`` does not record yet, ascending (#225)."""

        recorded = self._recorded_versions()
        return pending_migration_steps(() if recorded is None else recorded)

    @classmethod
    def migration_plan(cls, path: str) -> Dict[str, Any]:
        """``{"current": int, "pending": [...]}`` without migrating or writing.

        A path that does not exist yet is reported as empty instead of being
        created, so asking what an upgrade would do cannot become a write
        (#225).
        """

        if path != ":memory:" and not os.path.exists(path):
            return {"current": 0, "pending": pending_migration_steps(())}
        repository = cls(path, apply_migrations=False)
        try:
            recorded = repository._recorded_versions()
        finally:
            repository.close()
        if recorded is None:
            return {"current": 0, "pending": pending_migration_steps(())}
        return {
            "current": max(recorded, default=0),
            "pending": pending_migration_steps(recorded),
        }

    def schema_status(self) -> Dict[str, Any]:
        """Schema facts ``lares db check`` reports (#105)."""
        names = {
            row["name"]
            for row in self._fetchall(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            )
        }
        version = self.schema_version()
        return {
            "schema_version": version,
            "latest_version": SCHEMA_VERSION,
            "pending_steps": max(0, SCHEMA_VERSION - version),
            "outbox_tables": [
                name for name in ("outbox", "outbox_consumers") if name in names
            ],
            # #224: one verdict per recorded step; every key above is
            # unchanged so existing parsers keep working.
            "migrations": [
                {
                    "version": int(row["version"]),
                    "checksum": migration_checksum_verdict(
                        row["version"], row["checksum"], MIGRATION_STEPS
                    ),
                }
                for row in self._fetchall(
                    "SELECT version, checksum FROM schema_migrations "
                    "ORDER BY version"
                )
            ],
        }

    def _execute(self, sql: str, params: Sequence[Any] = ()) -> None:
        with self._lock:
            self._connection.execute(sql, params)
            if not self._transaction_depth:
                self._connection.commit()

    def _execute_count(self, sql: str, params: Sequence[Any] = ()) -> int:
        with self._lock:
            cursor = self._connection.execute(sql, params)
            if not self._transaction_depth:
                self._connection.commit()
            return max(0, cursor.rowcount)

    def _fetchone(self, sql: str, params: Sequence[Any] = ()) -> Optional[sqlite3.Row]:
        with self._lock:
            return self._connection.execute(sql, params).fetchone()

    def _fetchall(self, sql: str, params: Sequence[Any] = ()) -> List[sqlite3.Row]:
        with self._lock:
            return self._connection.execute(sql, params).fetchall()

    # -------------------------------------------------------------- characters
    _PERSONA_INSERT_IGNORE = (
        "INSERT OR IGNORE INTO persona_versions "
        "(id, character_id, semver, spec_hash, spec_json, rules_hash, "
        "created_at, created_by, notes) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)"
    )
    _PERSONA_EXPERIMENT_INSERT_IGNORE = (
        "INSERT OR IGNORE INTO persona_experiments "
        "(id, character_id, name, definition_hash, definition_json, "
        "created_at, created_by) VALUES (?, ?, ?, ?, ?, ?, ?)"
    )
    _PERSONA_EXPOSURE_INSERT_IGNORE = (
        "INSERT OR IGNORE INTO persona_exposures "
        "(id, experiment_id, conversation_id, arm, persona_version_id, "
        "algorithm, experiment_hash, created_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?)"
    )

    def save_character(self, character: Dict[str, Any]) -> None:
        self._execute(
            "INSERT OR REPLACE INTO characters "
            "(id, name, card, created_at, tenant_id) VALUES (?, ?, ?, ?, ?)",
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

    @staticmethod
    def _character_from_row(row: sqlite3.Row) -> Dict[str, Any]:
        return {
            "id": row["id"],
            "name": row["name"],
            "card": json.loads(row["card"]),
            "created_at": row["created_at"],
            "tenant_id": row["tenant_id"],
        }

    def get_character(
        self, character_id: str, tenant_id: Optional[str] = None
    ) -> Optional[Dict[str, Any]]:
        if tenant_id is None:
            row = self._fetchone(
                "SELECT * FROM characters WHERE id = ?", (character_id,)
            )
        else:
            row = self._fetchone(
                "SELECT * FROM characters WHERE id = ? AND tenant_id = ?",
                (character_id, tenant_id),
            )
        return self._character_from_row(row) if row else None

    def list_characters(
        self, tenant_id: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        if tenant_id is None:
            rows = self._fetchall("SELECT * FROM characters ORDER BY created_at ASC")
        else:
            rows = self._fetchall(
                "SELECT * FROM characters WHERE tenant_id = ? ORDER BY created_at ASC",
                (tenant_id,),
            )
        return [self._character_from_row(row) for row in rows]

    # ------------------------------------------------------------ conversations
    def _stored_conversation_pin(
        self, conversation_id: str, tenant_id: Optional[str] = None
    ) -> Optional[str]:
        row = self._fetchone(
            "SELECT persona_version_id FROM conversations WHERE id = ? AND tenant_id = ?",
            (conversation_id, str(tenant_id or "default")),
        )
        return row["persona_version_id"] if row else None

    def save_conversation(self, conversation: Dict[str, Any]) -> None:
        pin = self._resolve_conversation_pin(conversation)
        self._execute(
            "INSERT OR REPLACE INTO conversations "
            "(id, character_id, user_id, branch_id, parent_id, turn, created_at, "
            "tenant_id, persona_version_id) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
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
            "WHERE id = ? AND tenant_id = ? AND persona_version_id IS ?",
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
                        "AND persona_version_id IS ?",
                        (target, str(conversation_id),
                         str(tenant_id or "default"), character_id,
                         expected[conversation_id]),
                    ):
                        raise _PersonaBulkConflict(str(conversation_id))
        except _PersonaBulkConflict:
            return False
        return True

    @staticmethod
    def _conversation_from_row(row: sqlite3.Row) -> Dict[str, Any]:
        return {
            "id": row["id"],
            "character_id": row["character_id"],
            "user_id": row["user_id"],
            "branch_id": row["branch_id"],
            "parent_id": row["parent_id"],
            "turn": int(row["turn"]),
            "created_at": row["created_at"],
            "tenant_id": row["tenant_id"],
            "persona_version_id": row["persona_version_id"],
        }

    def get_conversation(
        self, conversation_id: str, tenant_id: Optional[str] = None
    ) -> Optional[Dict[str, Any]]:
        if tenant_id is None:
            row = self._fetchone(
                "SELECT * FROM conversations WHERE id = ?", (conversation_id,)
            )
        else:
            row = self._fetchone(
                "SELECT * FROM conversations WHERE id = ? AND tenant_id = ?",
                (conversation_id, tenant_id),
            )
        return self._conversation_from_row(row) if row else None

    def list_conversations(
        self, character_id: Optional[str] = None, tenant_id: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        clauses = []
        params: List[Any] = []
        if character_id is not None:
            clauses.append("character_id = ?")
            params.append(character_id)
        if tenant_id is not None:
            clauses.append("tenant_id = ?")
            params.append(tenant_id)
        where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        rows = self._fetchall(
            "SELECT * FROM conversations" + where + " ORDER BY created_at ASC",
            params,
        )
        return [self._conversation_from_row(row) for row in rows]

    def save_scene(self, scene: Dict[str, Any]) -> Dict[str, Any]:
        value = _normalise_scene(scene)
        if self.get_conversation(value["conversation_id"]) is None:
            raise BadRequest("scene conversation does not exist")
        self._execute(
            "INSERT INTO scenes (id, conversation_id, world_id, turn_policy, "
            "created_at) VALUES (?,?,?,?,?) "
            "ON CONFLICT (id) DO UPDATE SET "
            "conversation_id = excluded.conversation_id, "
            "world_id = excluded.world_id, "
            "turn_policy = excluded.turn_policy, "
            "created_at = excluded.created_at",
            (
                value["id"],
                value["conversation_id"],
                value["world_id"],
                value["turn_policy"],
                value["created_at"],
            ),
        )
        return value

    def get_scene(
        self, scene_id: str, *, tenant_id: Optional[str] = None
    ) -> Optional[Dict[str, Any]]:
        if tenant_id is None:
            row = self._fetchone("SELECT * FROM scenes WHERE id = ?", (scene_id,))
        else:
            row = self._fetchone(
                "SELECT s.* FROM scenes s JOIN conversations c "
                "ON c.id = s.conversation_id WHERE s.id = ? AND c.tenant_id = ?",
                (scene_id, tenant_id),
            )
        return None if row is None else _scene_from_row(row)

    def list_scenes(
        self,
        *,
        conversation_id: Optional[str] = None,
        tenant_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        clauses: List[str] = []
        params: List[Any] = []
        if conversation_id is not None:
            clauses.append("s.conversation_id = ?")
            params.append(conversation_id)
        if tenant_id is not None:
            clauses.append("c.tenant_id = ?")
            params.append(tenant_id)
        where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        rows = self._fetchall(
            "SELECT s.* FROM scenes s JOIN conversations c "
            "ON c.id = s.conversation_id"
            + where
            + " ORDER BY s.created_at, s.id",
            params,
        )
        return [_scene_from_row(row) for row in rows]

    def join_scene(
        self,
        scene_id: str,
        character_id: str,
        role: str = "cast",
        now: Optional[float] = None,
        *,
        tenant_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        if self.get_scene(scene_id, tenant_id=tenant_id) is None:
            raise BadRequest("scene does not exist")
        if self.get_character(character_id, tenant_id=tenant_id) is None:
            raise BadRequest("scene character does not exist")
        row = _normalise_scene_member(scene_id, character_id, role, now)
        # Replaying a join keeps the original ``joined_at`` and only updates
        # the role, so the existing cast order never moves. The conflict
        # branch deliberately leaves ``joined_at`` alone.
        self._execute(
            "INSERT INTO scene_members (scene_id, character_id, role, joined_at) "
            "VALUES (?,?,?,?) ON CONFLICT (scene_id, character_id) DO UPDATE SET "
            "role = excluded.role",
            (row["scene_id"], row["character_id"], row["role"], row["joined_at"]),
        )
        stored = self._fetchone(
            "SELECT * FROM scene_members WHERE scene_id = ? AND character_id = ?",
            (row["scene_id"], row["character_id"]),
        )
        return dict(stored) if stored is not None else row

    def list_scene_members(
        self, scene_id: str, *, tenant_id: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        if tenant_id is None:
            rows = self._fetchall(
                "SELECT * FROM scene_members WHERE scene_id = ? "
                "ORDER BY joined_at, character_id",
                (scene_id,),
            )
        else:
            rows = self._fetchall(
                "SELECT m.* FROM scene_members m JOIN scenes s "
                "ON s.id = m.scene_id JOIN conversations c "
                "ON c.id = s.conversation_id "
                "WHERE m.scene_id = ? AND c.tenant_id = ? "
                "ORDER BY m.joined_at, m.character_id",
                (scene_id, tenant_id),
            )
        return [dict(row) for row in rows]

    def remove_scene_member(
        self, scene_id: str, character_id: str, *, tenant_id: Optional[str] = None
    ) -> bool:
        if tenant_id is not None and self.get_scene(
            scene_id, tenant_id=tenant_id
        ) is None:
            return False
        return bool(
            self._execute_count(
                "DELETE FROM scene_members WHERE scene_id = ? AND character_id = ?",
                (scene_id, character_id),
            )
        )

    # ------------------------------------------------------- persona versions
    @staticmethod
    def _persona_version_from_row(row: sqlite3.Row) -> Dict[str, Any]:
        return {
            "id": row["id"],
            "character_id": row["character_id"],
            "semver": row["semver"],
            "spec_hash": row["spec_hash"],
            "spec": json.loads(row["spec_json"]),
            "rules_hash": row["rules_hash"],
            "created_at": row["created_at"],
            "created_by": row["created_by"],
            "notes": row["notes"],
        }

    def _persona_get(self, version_id: str) -> Optional[Dict[str, Any]]:
        row = self._fetchone("SELECT * FROM persona_versions WHERE id = ?",
                             (version_id,))
        return self._persona_version_from_row(row) if row else None

    def _persona_rows(self, character_id: str) -> List[Dict[str, Any]]:
        return [
            self._persona_version_from_row(row)
            for row in self._fetchall(
                "SELECT * FROM persona_versions WHERE character_id = ? "
                "ORDER BY created_at ASC, id ASC",
                (character_id,),
            )
        ]

    def _persona_find(
        self, character_id: str, spec_hash: str
    ) -> Optional[Dict[str, Any]]:
        row = self._fetchone(
            "SELECT * FROM persona_versions WHERE character_id = ? "
            "AND spec_hash = ? AND substr(notes, 1, 9) != 'rollback:' "
            "ORDER BY created_at ASC LIMIT 1",
            (character_id, spec_hash),
        )
        return self._persona_version_from_row(row) if row else None

    def _persona_insert(self, record: Dict[str, Any]) -> None:
        self._execute(
            self._PERSONA_INSERT_IGNORE,
            tuple(record[field] for field in _PERSONA_FIELDS),
        )

    @staticmethod
    def _experiment_from_row(row: sqlite3.Row) -> Dict[str, Any]:
        return {
            "id": row["id"],
            "character_id": row["character_id"],
            "name": row["name"],
            "definition_hash": row["definition_hash"],
            "definition": json.loads(row["definition_json"]),
            "definition_json": row["definition_json"],
            "created_at": row["created_at"],
            "created_by": row["created_by"],
        }

    def _experiment_rows(self, character_id: str) -> List[Dict[str, Any]]:
        return [
            self._experiment_from_row(row)
            for row in self._fetchall(
                "SELECT * FROM persona_experiments WHERE character_id = ? "
                "ORDER BY created_at ASC, id ASC",
                (character_id,),
            )
        ]

    def _experiment_find(
        self, character_id: str, name: str
    ) -> Optional[Dict[str, Any]]:
        row = self._fetchone(
            "SELECT * FROM persona_experiments "
            "WHERE character_id = ? AND name = ?",
            (character_id, name),
        )
        return self._experiment_from_row(row) if row else None

    def _experiment_insert(self, record: Dict[str, Any]) -> None:
        self._execute(
            self._PERSONA_EXPERIMENT_INSERT_IGNORE,
            tuple(record[field] for field in _PERSONA_EXPERIMENT_FIELDS),
        )

    @staticmethod
    def _exposure_from_row(row: sqlite3.Row) -> Dict[str, Any]:
        return {
            "id": row["id"],
            "experiment_id": row["experiment_id"],
            "conversation_id": row["conversation_id"],
            "arm": row["arm"],
            "persona_version_id": row["persona_version_id"],
            "algorithm": row["algorithm"],
            "experiment_hash": row["experiment_hash"],
            "created_at": row["created_at"],
        }

    def _exposure_find(
        self, experiment_id: str, conversation_id: str
    ) -> Optional[Dict[str, Any]]:
        row = self._fetchone(
            "SELECT * FROM persona_exposures "
            "WHERE experiment_id = ? AND conversation_id = ?",
            (experiment_id, conversation_id),
        )
        return self._exposure_from_row(row) if row else None

    def _exposure_rows(self, experiment_id: str) -> List[Dict[str, Any]]:
        return [
            self._exposure_from_row(row)
            for row in self._fetchall(
                "SELECT * FROM persona_exposures WHERE experiment_id = ? "
                "ORDER BY created_at ASC, id ASC",
                (experiment_id,),
            )
        ]

    def _exposure_insert(self, record: Dict[str, Any]) -> None:
        self._execute(
            self._PERSONA_EXPOSURE_INSERT_IGNORE,
            tuple(record[field] for field in _PERSONA_EXPOSURE_FIELDS),
        )

    def append_message(self, message: Dict[str, Any]) -> None:
        self._execute(
            "INSERT OR REPLACE INTO messages "
            "(id, conversation_id, role, text, turn, engine, created_at, meta) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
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

        One statement, not a check followed by an insert: the predicate is part
        of the insert, so there is no point at which a caller can observe the
        conversation and then write into it after an erase has taken it. SQLite
        runs one writer at a time, so this statement either lands before the
        erase's transaction (and the erase's own ``DELETE`` sweeps the row) or
        after it commits (and the ``WHERE EXISTS`` is false).

        ``rowcount`` is the store's answer, not a guess from a second read.
        """

        return (
            self._execute_count(
                "INSERT OR REPLACE INTO messages "
                "(id, conversation_id, role, text, turn, engine, created_at, meta) "
                "SELECT ?, ?, ?, ?, ?, ?, ?, ? "
                "WHERE EXISTS (SELECT 1 FROM conversations WHERE id = ?)",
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

    @staticmethod
    def _message_from_row(row: sqlite3.Row) -> Dict[str, Any]:
        return {
            "id": row["id"],
            "conversation_id": row["conversation_id"],
            "role": row["role"],
            "text": row["text"],
            "turn": int(row["turn"]),
            "sequence": int(row["turn"]) * 2
            + (0 if row["role"] == "user" else 1),
            "engine": row["engine"],
            "created_at": row["created_at"],
            "meta": json.loads(row["meta"] or "{}"),
        }

    def list_messages(self, conversation_id: str) -> List[Dict[str, Any]]:
        rows = self._fetchall(
            "SELECT * FROM messages WHERE conversation_id = ? ORDER BY rowid ASC",
            (conversation_id,),
        )
        return [self._message_from_row(row) for row in rows]

    def replace_messages(
        self, conversation_id: str, messages: Sequence[Dict[str, Any]]
    ) -> bool:
        """Replace the list only while the conversation row is still there.

        ``#583``: the route reads the messages, calls the model, then writes
        the list back. An erase that commits inside that window removes the
        conversation and its messages, and an unguarded write would put them
        back. ``BEGIN IMMEDIATE`` takes SQLite's writer lock before the
        existence check, so the erase either commits first (and this returns
        ``False`` with nothing written) or runs after the replaced list and
        sweeps it with the conversation.
        """

        if self._transaction_depth:
            return self._replace_messages_within_transaction(
                conversation_id, messages
            )
        with self.transaction():
            return self._replace_messages_within_transaction(
                conversation_id, messages
            )

    def _replace_messages_within_transaction(
        self, conversation_id: str, messages: Sequence[Dict[str, Any]]
    ) -> bool:
        if (
            self._fetchone(
                "SELECT 1 FROM conversations WHERE id = ?", (conversation_id,)
            )
            is None
        ):
            return False
        self._sqlite_run(
            "DELETE FROM messages WHERE conversation_id = ?", (conversation_id,)
        )
        for message in messages:
            self._sqlite_run(
                "INSERT INTO messages "
                "(id, conversation_id, role, text, turn, engine, created_at, meta) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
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
        return True

    # ---------------------------------------------------------------- memories
    def save_memory(
        self, memory: Memory | Mapping[str, Any], *, require_evidence: bool = False
    ) -> None:
        memory = _memory_input(memory)
        if require_evidence:
            _assert_evidence(memory)
        self._execute(
            # The frozen columns are written from the same derivation the
            # readers use, at the moment of the write: a row written after v19
            # that left them at their defaults would be indistinguishable from a
            # migrated row and would have to be re-derived from ``meta`` later,
            # which is the ambiguity these columns exist to remove.
            "INSERT OR REPLACE INTO memories "
            "(id, kind, text, importance, confidence, created_at, last_accessed_at, "
            "last_decayed_at, branch_id, source_turn, source_id, status, keywords, "
            "parent_id, meta, character_id, user_id, event_time, valid_from, "
            "valid_to, superseded_by, temporal_confidence, tombstoned_at, "
            "scope, scope_id, source_trust, provenance_ref) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, "
            "?, ?, ?, ?, ?, ?, ?)",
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
            ),
        )

    def save_memory_if_present(self, memory: Memory) -> bool:
        """Update one relic only while the row exists; never insert it (#606).

        ``save_memory`` is ``INSERT OR REPLACE``, so a write that races an
        erase would put the row back. The existence check and the write share
        ``_lock`` (an ``RLock``), so a delete on another thread cannot land
        between them and be undone by the upsert. ``False`` means the caller
        wrote nothing it needs to undo.
        """

        with self._lock:
            row = self._connection.execute(
                "SELECT 1 FROM memories WHERE id = ?", (memory.id,)
            ).fetchone()
            if row is None:
                return False
            self.save_memory(memory)
            return True

    @staticmethod
    def _memory_from_row(row: sqlite3.Row) -> Memory:
        data = dict(row)
        data["keywords"] = json.loads(data["keywords"] or "[]")
        data["meta"] = json.loads(data["meta"] or "{}")
        return Memory.from_dict(data)

    def _character_tenant(self, character_id: str) -> Optional[str]:
        """The stored tenant of one character, or ``None`` when it is gone."""

        row = self._fetchone(
            "SELECT tenant_id FROM characters WHERE id = ?", (character_id,)
        )
        return row["tenant_id"] if row is not None else None

    def grant_share(
        self,
        *,
        tenant_id: str,
        memory_id: str,
        grantee_kind: str,
        grantee_id: str,
        granted_by: str,
        now: Optional[float] = None,
    ) -> None:
        _assert_share_fields(tenant_id, memory_id, grantee_kind, grantee_id)
        if self.get_memory(memory_id, tenant_id=tenant_id) is None:
            raise KeyError(memory_id)
        # The unique key is (relic, grantee), so a conflicting row can belong to
        # another tenant. The tenant is part of a grant's identity and is never
        # rewritten: refuse the write instead of adopting the row (#477).
        existing = self._fetchone(
            "SELECT tenant_id FROM memory_shares "
            "WHERE memory_id = ? AND grantee_kind = ? AND grantee_id = ?",
            (memory_id, grantee_kind, grantee_id),
        )
        if existing is not None and existing["tenant_id"] != tenant_id:
            raise KeyError(memory_id)
        stamp = time.time() if now is None else now
        self._execute(
            "INSERT INTO memory_shares "
            "(id, tenant_id, memory_id, grantee_kind, grantee_id, granted_by, "
            "granted_at, revoked_at) VALUES (?, ?, ?, ?, ?, ?, ?, NULL) "
            "ON CONFLICT (memory_id, grantee_kind, grantee_id) DO UPDATE SET "
            "granted_by = excluded.granted_by, granted_at = excluded.granted_at, "
            "revoked_at = NULL "
            "WHERE memory_shares.tenant_id = excluded.tenant_id",
            (
                uuid.uuid4().hex,
                tenant_id,
                memory_id,
                grantee_kind,
                grantee_id,
                granted_by,
                stamp,
            ),
        )

    def revoke_share(
        self,
        *,
        tenant_id: str,
        memory_id: str,
        grantee_kind: str,
        grantee_id: str,
        now: Optional[float] = None,
    ) -> bool:
        _assert_share_fields(tenant_id, memory_id, grantee_kind, grantee_id)
        stamp = time.time() if now is None else now
        return (
            self._execute_count(
                "UPDATE memory_shares SET revoked_at = ? "
                "WHERE tenant_id = ? AND memory_id = ? AND grantee_kind = ? "
                "AND grantee_id = ? AND revoked_at IS NULL",
                (stamp, tenant_id, memory_id, grantee_kind, grantee_id),
            )
            > 0
        )

    def list_shares(
        self,
        *,
        tenant_id: str,
        memory_id: Optional[str] = None,
        grantee_kind: Optional[str] = None,
        grantee_id: Optional[str] = None,
        include_revoked: bool = False,
    ) -> List[Dict[str, Any]]:
        clauses = ["tenant_id = ?"]
        params: List[Any] = [tenant_id]
        if memory_id is not None:
            clauses.append("memory_id = ?")
            params.append(memory_id)
        if grantee_kind is not None:
            clauses.append("grantee_kind = ?")
            params.append(grantee_kind)
        if grantee_id is not None:
            clauses.append("grantee_id = ?")
            params.append(grantee_id)
        if not include_revoked:
            clauses.append("revoked_at IS NULL")
        rows = self._fetchall(
            "SELECT * FROM memory_shares WHERE "
            + " AND ".join(clauses)
            + " ORDER BY granted_at, id",
            tuple(params),
        )
        return [dict(row) for row in rows]

    def _delivery_by_key(self, dedupe_key: str) -> Optional[Dict[str, Any]]:
        row = self._fetchone(
            "SELECT * FROM proactive_deliveries WHERE dedupe_key = ?",
            (dedupe_key,),
        )
        return None if row is None else _delivery_from_row(row)

    def record_delivery(
        self, decision_id: str, channel: str, dedupe_key: str,
        now: Optional[float] = None, *, tenant_id: Optional[str] = None,
        user_id: Optional[str] = None, character_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        row = _delivery_row(
            decision_id, channel, dedupe_key, now, tenant_id, user_id, character_id
        )
        existing = self._delivery_by_key(dedupe_key)
        if existing is not None:
            return _replayed_delivery(existing, decision_id, channel, dedupe_key)
        self._execute(
            "INSERT INTO proactive_deliveries (id, decision_id, tenant_id, "
            "user_id, character_id, channel, dedupe_key, state, attempts, "
            "last_error, created_at, delivered_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?) "
            "ON CONFLICT (dedupe_key) DO NOTHING",
            tuple(row[key] for key in (
                "id", "decision_id", "tenant_id", "user_id", "character_id",
                "channel", "dedupe_key", "state", "attempts", "last_error",
                "created_at", "delivered_at",
            )),
        )
        stored = self._delivery_by_key(dedupe_key)
        if stored is None:  # the unique key or our insert guarantees a row
            raise RuntimeError("delivery receipt vanished after insert")
        return _replayed_delivery(stored, decision_id, channel, dedupe_key)

    def suppress_delivery(
        self, decision_id: str, channel: str, dedupe_key: str, reason: str,
        now: Optional[float] = None, *, tenant_id: Optional[str] = None,
        user_id: Optional[str] = None, character_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("reason must be a non-empty string")
        row = _delivery_row(
            decision_id, channel, dedupe_key, now, tenant_id, user_id,
            character_id, state="suppressed", attempts=0, last_error=reason,
        )
        existing = self._delivery_by_key(dedupe_key)
        if existing is not None:
            return _replayed_delivery(existing, decision_id, channel, dedupe_key)
        self._execute(
            "INSERT INTO proactive_deliveries (id, decision_id, tenant_id, "
            "user_id, character_id, channel, dedupe_key, state, attempts, "
            "last_error, created_at, delivered_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?) "
            "ON CONFLICT (dedupe_key) DO NOTHING",
            tuple(row[key] for key in (
                "id", "decision_id", "tenant_id", "user_id", "character_id",
                "channel", "dedupe_key", "state", "attempts", "last_error",
                "created_at", "delivered_at",
            )),
        )
        stored = self._delivery_by_key(dedupe_key)
        if stored is None:  # the unique key or our insert guarantees a row
            raise RuntimeError("delivery receipt vanished after insert")
        return _replayed_delivery(stored, decision_id, channel, dedupe_key)

    def get_delivery(
        self, delivery_id: str, *, tenant_id: Optional[str] = None
    ) -> Optional[Dict[str, Any]]:
        row = self._fetchone(
            "SELECT * FROM proactive_deliveries WHERE id = ?", (delivery_id,)
        )
        if row is None:
            return None
        receipt = _delivery_from_row(row)
        if tenant_id is not None and receipt["tenant_id"] != tenant_id:
            return None
        return receipt

    def list_deliveries(
        self, state: Optional[str] = None, *, tenant_id: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        if state is not None and state not in DELIVERY_STATES:
            raise ValueError(f"state must be one of {DELIVERY_STATES}")
        clauses: List[str] = []
        params: List[Any] = []
        if state is not None:
            clauses.append("state = ?")
            params.append(state)
        if tenant_id is not None:
            clauses.append("tenant_id = ?")
            params.append(tenant_id)
        where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        rows = self._fetchall(
            "SELECT * FROM proactive_deliveries"
            + where
            + " ORDER BY created_at DESC, id",
            tuple(params),
        )
        return [_delivery_from_row(row) for row in rows]

    def save_inbox_item(self, item: Dict[str, Any]) -> Dict[str, Any]:
        row = _normalise_inbox_item(item)
        existing = self._fetchone(
            "SELECT * FROM inbox_items WHERE tenant_id = ? AND user_id = ? "
            "AND decision_id = ?",
            (row["tenant_id"], row["user_id"], row["decision_id"]),
        )
        if existing is not None:
            self._execute(
                "UPDATE inbox_items SET character_id = ? WHERE id = ?",
                (row["character_id"], existing["id"]),
            )
            return _inbox_from_row(
                self._fetchone(
                    "SELECT * FROM inbox_items WHERE id = ?", (existing["id"],)
                )
            )
        self._execute(
            "INSERT INTO inbox_items (id, decision_id, tenant_id, user_id, "
            "character_id, created_at, read_at, dismissed_at, snoozed_until, "
            "state) VALUES (?,?,?,?,?,?,?,?,?,?) "
            "ON CONFLICT (id) DO UPDATE SET decision_id = excluded.decision_id, "
            "tenant_id = excluded.tenant_id, user_id = excluded.user_id, "
            "character_id = excluded.character_id, "
            "created_at = excluded.created_at, read_at = excluded.read_at, "
            "dismissed_at = excluded.dismissed_at, "
            "snoozed_until = excluded.snoozed_until, state = excluded.state",
            (
                row["id"],
                row["decision_id"],
                row["tenant_id"],
                row["user_id"],
                row["character_id"],
                row["created_at"],
                row["read_at"],
                row["dismissed_at"],
                row["snoozed_until"],
                row["state"],
            ),
        )
        return _inbox_from_row(
            self._fetchone(
                "SELECT * FROM inbox_items WHERE id = ?", (row["id"],)
            )
        )

    def get_inbox_item(
        self,
        inbox_id: str,
        *,
        tenant_id: Optional[str] = None,
        user_id: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        row = self._fetchone(
            "SELECT * FROM inbox_items WHERE id = ?", (inbox_id,)
        )
        if row is None:
            return None
        item = _inbox_from_row(row)
        if tenant_id is not None and item["tenant_id"] != tenant_id:
            return None
        if user_id is not None and item["user_id"] != user_id:
            return None
        return item

    def list_inbox_items(
        self,
        *,
        tenant_id: str,
        user_id: str,
        state: Optional[str] = None,
        now: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        stamp = time.time() if now is None else float(now)
        rows = [
            _inbox_from_row(row)
            for row in self._fetchall(
                "SELECT * FROM inbox_items WHERE tenant_id = ? AND user_id = ? "
                "ORDER BY created_at DESC, id",
                (tenant_id, user_id),
            )
        ]
        return _filter_inbox(rows, state, stamp)
    def save_exemplar(self, exemplar: Dict[str, Any]) -> Dict[str, Any]:
        row = _normalise_exemplar(exemplar)
        updated = self._execute_count(
            "INSERT INTO voice_exemplars (id, character_id, scene_tags, text, "
            "source, consent, style_json, created_at) VALUES (?,?,?,?,?,?,?,?) "
            "ON CONFLICT (id) DO UPDATE SET character_id = excluded.character_id, "
            "scene_tags = excluded.scene_tags, text = excluded.text, "
            "source = excluded.source, consent = excluded.consent, "
            "style_json = excluded.style_json, created_at = excluded.created_at "
            "WHERE voice_exemplars.character_id = excluded.character_id",
            (
                row["id"],
                row["character_id"],
                json.dumps(row["scene_tags"], ensure_ascii=False),
                row["text"],
                row["source"],
                1 if row["consent"] else 0,
                json.dumps(row["style_json"], sort_keys=True, ensure_ascii=False),
                row["created_at"],
            ),
        )
        if not updated:
            existing = self.get_exemplar(row["id"])
            raise ExemplarIdConflict(
                row["id"], existing.get("character_id") if existing else None
            )
        return row

    def get_exemplar(self, exemplar_id: str) -> Optional[Dict[str, Any]]:
        row = self._fetchone(
            "SELECT * FROM voice_exemplars WHERE id = ?", (exemplar_id,)
        )
        return None if row is None else _exemplar_from_row(row)

    def list_exemplars(
        self, character_id: str, *, include_unconsented: bool = False
    ) -> List[Dict[str, Any]]:
        clauses = ["character_id = ?"]
        params: List[Any] = [character_id]
        if not include_unconsented:
            clauses.append("consent = 1")
        rows = self._fetchall(
            "SELECT * FROM voice_exemplars WHERE "
            + " AND ".join(clauses)
            + " ORDER BY created_at, id",
            tuple(params),
        )
        return [_exemplar_from_row(row) for row in rows]

    def select_exemplars(
        self,
        character_id: str,
        scene: str,
        k: int = 3,
        token_budget: int = 256,
        *,
        embedder: Optional[Any] = None,
    ) -> List[Dict[str, Any]]:
        return _rank_exemplars(
            self.list_exemplars(character_id), scene, k, token_budget, embedder
        )

    def mark_inbox_read(
        self, inbox_id: str, *, now: Optional[float] = None
    ) -> bool:
        stamp = time.time() if now is None else float(now)
        return (
            self._execute_count(
                "UPDATE inbox_items SET state = 'read', "
                "read_at = COALESCE(read_at, ?) "
                "WHERE id = ? AND state NOT IN ('read', 'dismissed', 'started')",
                (stamp, inbox_id),
            )
            > 0
        )

    def dismiss_inbox_item(
        self, inbox_id: str, *, now: Optional[float] = None
    ) -> bool:
        stamp = time.time() if now is None else float(now)
        return (
            self._execute_count(
                "UPDATE inbox_items SET state = 'dismissed', "
                "dismissed_at = COALESCE(dismissed_at, ?) "
                "WHERE id = ? AND state != 'dismissed'",
                (stamp, inbox_id),
            )
            > 0
        )

    def snooze_inbox_item(
        self, inbox_id: str, until: float, *, now: Optional[float] = None
    ) -> bool:
        row = self._fetchone("SELECT state FROM inbox_items WHERE id = ?", (inbox_id,))
        if row is None or str(row["state"]) in ("dismissed", "started"):
            return False
        stamp = time.time() if now is None else float(now)
        until = float(until)
        if until <= stamp:
            raise ValueError("until must be after now")
        return (
            self._execute_count(
                "UPDATE inbox_items SET state = 'snoozed', snoozed_until = ? "
                "WHERE id = ? AND state NOT IN ('dismissed', 'started')",
                (until, inbox_id),
            )
            > 0
        )

    def get_memory(
        self, memory_id: str, *, tenant_id: Optional[str] = None
    ) -> Optional[Memory]:
        row = self._fetchone("SELECT * FROM memories WHERE id = ?", (memory_id,))
        if row is None:
            return None
        memory = self._memory_from_row(row)
        # The row's tenant is recomputed from the stored path. ``tenant_id`` is
        # only the caller's claim: when one is declared it can narrow the read,
        # never label the row. ``None`` is a deliberate "no claim" for internal
        # callers; "" matches no owner and is therefore fail-closed.
        if tenant_id is not None and memory_tenant(memory, self._character_tenant) != tenant_id:
            return None
        return _MemoryView.from_dict(memory.to_dict())

    def _bulk_owned_rows(
        self, ids: Sequence[str], tenant_id: str
    ) -> Tuple[List[Any], List[str]]:
        marks = ", ".join("?" for _ in ids)
        sql = (
            "SELECT m.* FROM memories m WHERE m.id IN (" + marks + ") "
            "AND (" + self._BULK_MEMORY_TENANT_SQL + ") = ?"
            + self._BULK_MEMORY_LOCK_SQL
        )
        rows = self._fetchall(sql, (*ids, tenant_id))
        found = {str(row["id"]) for row in rows}
        missing = [memory_id for memory_id in ids if memory_id not in found]
        return rows, missing

    def bulk_patch(
        self, *, tenant_id: str, ids: Sequence[str], patch: Mapping[str, Any]
    ) -> Dict[str, Any]:
        requested = _bulk_requested(tenant_id, ids, self.max_ids_per_call)
        clean = _bulk_patch_fields(patch)
        with self.transaction():
            rows, missing = self._bulk_owned_rows(requested, tenant_id)
            if missing:
                return _bulk_result(not_found=missing)
            for row in rows:
                memory = self._memory_from_row(row)
                _apply_bulk_patch(memory, clean)
                self.save_memory(memory)
        return _bulk_result(updated=requested)

    def bulk_delete(
        self, *, tenant_id: str, ids: Sequence[str]
    ) -> Dict[str, Any]:
        requested = _bulk_requested(tenant_id, ids, self.max_ids_per_call)
        with self.transaction():
            _, missing = self._bulk_owned_rows(requested, tenant_id)
            if missing:
                return _bulk_result(not_found=missing)
            for memory_id in requested:
                self.delete_memory(memory_id)
        return _bulk_result(deleted=requested)

    def get_memories(
        self, memory_ids: Sequence[str], *, tenant_id: Optional[str]
    ) -> Dict[str, Memory]:
        ids = [str(item) for item in memory_ids if str(item)]
        result: Dict[str, Memory] = {}
        for start in range(0, len(ids), 400):
            chunk = ids[start : start + 400]
            marks = ", ".join("?" for _ in chunk)
            rows = self._fetchall(
                f"SELECT * FROM memories WHERE id IN ({marks})", tuple(chunk)
            )
            for row in rows:
                memory = self._memory_from_row(row)
                if tenant_id is not None and (
                    memory_tenant(memory, self._character_tenant) != tenant_id
                ):
                    continue
                result[memory.id] = memory
        return result

    def list_memories(
        self,
        character_id: Optional[str] = None,
        branch: Optional[str] = None,
        include_all: bool = False,
        as_of: Optional[float] = None,
        shared_ids: Optional[Iterable[str]] = None,
        tenant_id: Optional[str] = None,
    ) -> List[Memory]:
        sql = "SELECT * FROM memories WHERE 1=1"
        params: List[Any] = []
        shared = [
            str(memory_id)
            for memory_id in (shared_ids or ())
            if isinstance(memory_id, str) and memory_id.strip()
        ]
        bound = bool(shared) and character_id is not None and tenant_id is not None
        if character_id is not None:
            if bound:
                marks = ", ".join("?" for _ in shared)
                # The EXISTS is the admission point: the row must carry the
                # caller's tenant and a live share naming this character. An
                # id handed in by another character or another tenant matches
                # neither half and stays unreadable.
                sql += (
                    f" AND (character_id = ? OR (id IN ({marks}) AND EXISTS ("
                    "SELECT 1 FROM memory_shares AS share "
                    "WHERE share.tenant_id = ? AND share.memory_id = memories.id "
                    "AND share.grantee_kind = 'character' "
                    "AND share.grantee_id = ? AND share.revoked_at IS NULL)))"
                )
                params.append(character_id)
                params.extend(shared)
                params.extend((tenant_id, character_id))
            else:
                sql += " AND character_id = ?"
                params.append(character_id)
        if branch is not None:
            sql += " AND branch_id = ?"
            params.append(branch)
        if as_of is not None:
            # Read the store as it was at ``as_of``: a relic superseded later
            # is eligible again, and one created later is not. A tombstone and
            # a quarantined write are refusals, not windows, so both are
            # excluded at every instant; ``include_all`` is the explicit
            # "every status" read.
            sql += " AND valid_from <= ? AND (valid_to IS NULL OR valid_to > ?)"
            params.extend((float(as_of), float(as_of)))
            if not include_all:
                sql += " AND status NOT IN ('tombstoned', 'quarantined')"
        elif not include_all:
            sql += " AND status = 'active'"
        sql += " ORDER BY CASE status WHEN 'active' THEN 0 ELSE 1 END, importance DESC"
        rows = self._fetchall(sql, params)
        memories = [self._memory_from_row(row) for row in rows]
        if bound:
            # The share row's tenant is checked in SQL; the relic's own tenant
            # is derived from its character path and checked here, so a row
            # that moved tenant after the grant cannot ride the old permission.
            shared_set = frozenset(shared)
            memories = [
                memory
                for memory in memories
                if memory.meta.get("character_id") == character_id
                or (
                    memory.id in shared_set
                    and memory_tenant(memory, self._character_tenant) == tenant_id
                )
            ]
        return memories

    # ---------------------------------------------------- write decisions
    def _replace_row(
        self,
        table: str,
        columns: Sequence[str],
        values: Sequence[Any],
        conflict: str = "id",
    ) -> None:
        placeholders = ", ".join("?" for _ in columns)
        self._execute(
            f"INSERT OR REPLACE INTO {table} "
            f"({', '.join(columns)}) VALUES ({placeholders})",
            values,
        )

    def save_write_decision(self, decision: Dict[str, Any]) -> Dict[str, Any]:
        value = _normalize_write_decision(decision)
        columns = (
            "id",
            "tenant_id",
            "character_id",
            "branch_id",
            "memory_id",
            "conversation_id",
            "user_id",
            "action",
            "reason_code",
            "text",
            "scores_json",
            "supersedes",
            "source_turn",
            "created_at",
        )
        self._replace_row(
            "write_decisions", columns, tuple(value[column] for column in columns)
        )
        return value

    def list_write_decisions(
        self,
        tenant_id: Optional[str] = None,
        action: Optional[str] = None,
        memory_id: Optional[str] = None,
        limit: int = 1000,
    ) -> List[Dict[str, Any]]:
        sql = "SELECT * FROM write_decisions WHERE 1=1"
        params: List[Any] = []
        if tenant_id is not None:
            sql += " AND tenant_id = ?"
            params.append(tenant_id)
        if action is not None:
            sql += " AND action = ?"
            params.append(action)
        if memory_id is not None:
            sql += " AND memory_id = ?"
            params.append(memory_id)
        sql += " ORDER BY created_at DESC, id DESC LIMIT ?"
        params.append(max(0, int(limit)))
        rows = self._fetchall(sql, params)
        result: List[Dict[str, Any]] = []
        for row in rows:
            value = dict(row)
            value["scores"] = json.loads(value.pop("scores_json") or "{}")
            result.append(value)
        return result

    # ------------------------------------------------------------- episodes
    def save_episode(self, episode: Dict[str, Any]) -> Dict[str, Any]:
        value = _normalize_episode(episode)
        columns = (
            "id",
            "tenant_id",
            "conversation_id",
            "character_id",
            "branch_id",
            "ordinal",
            "started_at",
            "ended_at",
            "turn_start",
            "turn_end",
            "boundary_reason",
            "meta",
        )
        self._replace_row(
            "episodes", columns, tuple(value[column] for column in columns)
        )
        return value

    @staticmethod
    def _episode_from_row(row: Any) -> Dict[str, Any]:
        value = dict(row)
        value["meta"] = json.loads(value.get("meta") or "{}")
        return value

    def get_episode(self, episode_id: str) -> Optional[Dict[str, Any]]:
        row = self._fetchone("SELECT * FROM episodes WHERE id = ?", (episode_id,))
        return self._episode_from_row(row) if row else None

    def list_episodes(
        self, conversation_id: str, tenant_id: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        sql = "SELECT * FROM episodes WHERE conversation_id = ?"
        params: List[Any] = [conversation_id]
        if tenant_id is not None:
            sql += " AND tenant_id = ?"
            params.append(tenant_id)
        sql += " ORDER BY ordinal ASC"
        return [self._episode_from_row(row) for row in self._fetchall(sql, params)]

    def delete_episodes(
        self, conversation_id: str, tenant_id: Optional[str] = None
    ) -> int:
        sql = (
            "DELETE FROM episode_memories WHERE episode_id IN "
            "(SELECT id FROM episodes WHERE conversation_id = ?"
        )
        params: List[Any] = [conversation_id]
        if tenant_id is not None:
            sql += " AND tenant_id = ?"
            params.append(tenant_id)
        sql += ")"
        self._execute(sql, params)
        delete_sql = "DELETE FROM episodes WHERE conversation_id = ?"
        delete_params: List[Any] = [conversation_id]
        if tenant_id is not None:
            delete_sql += " AND tenant_id = ?"
            delete_params.append(tenant_id)
        return self._execute_count(delete_sql, delete_params)

    def link_episode_memory(self, episode_id: str, memory_id: str) -> None:
        self._execute(
            "INSERT OR IGNORE INTO episode_memories (episode_id, memory_id) "
            "VALUES (?, ?)",
            (episode_id, memory_id),
        )

    def list_episode_memories(self, episode_id: str) -> List[str]:
        rows = self._fetchall(
            "SELECT memory_id FROM episode_memories WHERE episode_id = ? "
            "ORDER BY memory_id ASC",
            (episode_id,),
        )
        return [str(row["memory_id"]) for row in rows]
    def delete_memory(self, memory_id: str) -> bool:
        memory_id = str(memory_id)
        if self._transaction_depth:
            return self._delete_memory_rows(memory_id)
        with self.transaction():
            return self._delete_memory_rows(memory_id)

    def _delete_memory_rows(self, memory_id: str) -> bool:
        row = self._fetchone("SELECT id FROM memories WHERE id = ?", (memory_id,))
        if row is None:
            return False
        # #477: a grant must not outlive its relic, and the erase is one write.
        self._execute(
            "DELETE FROM memory_shares WHERE memory_id = ?", (memory_id,)
        )
        self._execute("DELETE FROM memories WHERE id = ?", (memory_id,))
        self._execute(
            "DELETE FROM memory_embeddings WHERE memory_id = ?", (memory_id,)
        )
        return True

    # ------------------------------------------------------------ relationships
    def save_relationship(self, relationship: Dict[str, Any]) -> None:
        self._execute(
            "INSERT OR REPLACE INTO relationships "
            "(character_id, user_id, affinity, level, interactions, "
            "last_interaction_at, trust, intimacy, tension, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            tuple(_relationship_record(relationship)[field] for field in (
                "character_id", "user_id", "affinity", "level", "interactions",
                "last_interaction_at", "trust", "intimacy", "tension", "updated_at",
            )),
        )

    def get_relationship(self, character_id: str, user_id: str) -> Optional[Dict[str, Any]]:
        row = self._fetchone(
            "SELECT * FROM relationships WHERE character_id = ? AND user_id = ?",
            (character_id, user_id),
        )
        if row is None:
            return None
        return _relationship_record(
            {
                "character_id": row["character_id"],
                "user_id": row["user_id"],
                "affinity": row["affinity"],
                "level": row["level"],
                "interactions": row["interactions"],
                "last_interaction_at": row["last_interaction_at"],
                "trust": row["trust"],
                "intimacy": row["intimacy"],
                "tension": row["tension"],
                "updated_at": row["updated_at"],
            }
        )

    def _relationship_event_rows(
        self, character_id: str, user_id: str
    ) -> List[Dict[str, Any]]:
        return [dict(row) for row in self._fetchall(
            "SELECT * FROM relationship_events WHERE character_id = ? "
            "AND user_id = ?", (character_id, user_id))]

    def _relationship_event_seen(
        self, character_id: str, user_id: str, source_turn: int,
        conversation_id: Optional[str] = None,
    ) -> bool:
        sql = (
            "SELECT 1 FROM relationship_events WHERE character_id = ? "
            "AND user_id = ? AND source_turn = ? AND type != ?"
        )
        params: List[Any] = [
            character_id, user_id, source_turn, RELATIONSHIP_RESET_EVENT,
        ]
        # #777: ``source_turn`` is the ordinal *inside a conversation*, so two
        # conversations of the same pair both reach turn 3. The replay key is
        # (character, user, conversation, turn); a NULL conversation id is its
        # own bucket rather than "any conversation". Reset events carry the
        # sentinel turn 0 and are not replayable turn events (#29).
        if conversation_id is None:
            sql += " AND conversation_id IS NULL"
        else:
            sql += " AND conversation_id = ?"
            params.append(conversation_id)
        return self._fetchone(sql, tuple(params)) is not None

    def _insert_relationship_event(self, event: Dict[str, Any]) -> None:
        self._execute(
            "INSERT INTO relationship_events "
            "(id, character_id, user_id, type, delta_json, source_turn, "
            "conversation_id, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            tuple(event[field] for field in (
                "id", "character_id", "user_id", "type", "delta_json",
                "source_turn", "conversation_id", "created_at",
            )),
        )

    # ------------------------------------------------------- world knowledge
    def save_world(self, world: Dict[str, Any]) -> Dict[str, Any]:
        value = _world_row(world)
        self._replace_row("worlds", ("id", "tenant_id", "name"),
                          (value["id"], value["tenant_id"], value["name"]))
        return value

    def get_world(self, world_id: str, tenant_id: Optional[str] = None) -> Optional[Dict[str, Any]]:
        sql, params = "SELECT * FROM worlds WHERE id = ?", [world_id]
        if tenant_id is not None:
            sql, params = sql + " AND tenant_id = ?", [world_id, tenant_id]
        row = self._fetchone(sql, tuple(params))
        return dict(row) if row is not None else None

    def save_world_fact(
        self, fact: Dict[str, Any], *, tenant_id: str
    ) -> Dict[str, Any]:
        value = _world_fact_row(fact)
        if self.get_world(value["world_id"], tenant_id=tenant_id) is None:
            raise BadRequest("unknown world_id")
        self._replace_row(
            "world_facts", ("id", "world_id", "fact", "visibility", "valid_from", "valid_to"),
            (value["id"], value["world_id"], value["fact"], value["visibility"],
             value["valid_from"], value["valid_to"]))
        return value

    def list_world_facts(
        self, world_id: str, *, tenant_id: str
    ) -> List[Dict[str, Any]]:
        # The join is the tenant filter: a world that is not the caller's is
        # indistinguishable from one that never existed.
        return _timeline_order([dict(row) for row in self._fetchall(
            "SELECT f.* FROM world_facts f JOIN worlds w ON w.id = f.world_id "
            "WHERE w.tenant_id = ? AND f.world_id = ?", (tenant_id, world_id))])

    def save_character_knowledge(self, knowledge: Dict[str, Any]) -> Dict[str, Any]:
        value = _knowledge_row(knowledge)
        self._replace_row(
            "character_knowledge", ("character_id", "fact_id", "knows", "source"),
            (value["character_id"], value["fact_id"], int(value["knows"]), value["source"]),
            conflict="character_id, fact_id")
        return value

    def list_character_knowledge(self, character_id: str) -> List[Dict[str, Any]]:
        rows = []
        for row in self._fetchall(
                "SELECT * FROM character_knowledge WHERE character_id = ? ORDER BY fact_id",
                (character_id,)):
            value = dict(row)
            value["knows"] = bool(value["knows"])
            rows.append(value)
        return rows

    def can_know(
        self, character_id: str, fact_id: str, as_of: float, *, tenant_id: str
    ) -> bool:
        fact = self._fetchone(
            "SELECT f.* FROM world_facts f JOIN worlds w ON w.id = f.world_id "
            "WHERE f.id = ? AND w.tenant_id = ?", (fact_id, tenant_id))
        if fact is None:
            return False
        edge = self._fetchone(
            "SELECT knows FROM character_knowledge WHERE character_id = ? AND fact_id = ?",
            (character_id, fact_id))
        return _fact_known(dict(fact), bool(edge and edge["knows"]), float(as_of))

    def world_facts_for(
        self,
        character_id: str,
        as_of: float,
        *,
        tenant_id: str,
        world_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        # The visibility predicate is in the query: a caller that forgets a
        # Python filter still cannot see a secret fact without an edge. The
        # inner join scopes every row to the caller's tenant *and* drops a
        # fact whose world is gone, so an orphan cannot stay visible.
        sql = (
            "SELECT f.* FROM world_facts f "
            "JOIN worlds w ON w.id = f.world_id "
            "LEFT JOIN character_knowledge k "
            "ON k.fact_id = f.id AND k.character_id = ? "
            "WHERE w.tenant_id = ? "
            "AND (f.valid_from IS NULL OR f.valid_from <= ?) "
            "AND (f.valid_to IS NULL OR f.valid_to > ?) "
            "AND (f.visibility = 'public' OR k.knows = 1)"
        )
        params: List[Any] = [
            character_id, tenant_id, float(as_of), float(as_of)
        ]
        if world_id is not None:
            sql, params = sql + " AND f.world_id = ?", params + [world_id]
        return _timeline_order(
            [dict(row) for row in self._fetchall(sql, tuple(params))]
        )

    def world_facts_hidden_for(
        self,
        character_id: str,
        as_of: float,
        *,
        tenant_id: str,
        world_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """The complement of :meth:`world_facts_for` (#30 P27e).

        The predicate is applied in Python through the shared ``_fact_known``
        rule rather than negated in SQL: without an edge ``k.knows`` is NULL,
        ``NOT (NULL)`` is NULL, and a negated query would silently drop exactly
        the rows a guard must see.
        """

        sql = (
            "SELECT f.*, k.knows AS edge_knows FROM world_facts f "
            "JOIN worlds w ON w.id = f.world_id "
            "LEFT JOIN character_knowledge k "
            "ON k.fact_id = f.id AND k.character_id = ? "
            "WHERE w.tenant_id = ?"
        )
        params: List[Any] = [character_id, tenant_id]
        if world_id is not None:
            sql, params = sql + " AND f.world_id = ?", params + [world_id]
        moment = float(as_of)
        rows = []
        for row in self._fetchall(sql, tuple(params)):
            fact = dict(row)
            edge = fact.pop("edge_knows", None)
            if _fact_known(fact, bool(edge), moment):
                continue
            rows.append(fact)
        return _timeline_order(rows)

    # ------------------------------------------------------------------- state
    def save_state(self, state: LarState) -> None:
        self._execute(
            "INSERT OR REPLACE INTO lar_state (lar_id, payload) VALUES (?, ?)",
            (state.lar_id, json.dumps(state.to_dict(), ensure_ascii=False)),
        )

    def get_state(self, lar_id: str) -> Optional[LarState]:
        row = self._fetchone("SELECT payload FROM lar_state WHERE lar_id = ?", (lar_id,))
        if row is None:
            return None
        return LarState.from_dict(json.loads(row["payload"]))

    # ------------------------------------------------------------------ events
    def _insert_event(
        self,
        event: Dict[str, Any],
        erased: Optional[Dict[str, int]] = None,
    ) -> None:
        """Write one event row without committing (caller owns the transaction)."""

        payload = dict(event.get("payload") or {})
        if erased is not None:
            payload["erased"] = erased
        self._connection.execute(
            "INSERT OR REPLACE INTO events (id, session_id, type, payload, created_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (
                event.get("id") or ("evt_" + uuid.uuid4().hex[:16]),
                event.get("session_id"),
                event["type"],
                json.dumps(payload, ensure_ascii=False),
                float(event.get("created_at", time.time())),
            ),
        )

    def append_event(self, event: Dict[str, Any]) -> Dict[str, Any]:
        value = _identified(event, "evt_")
        with self._lock:
            self._insert_event(value)
            if not self._transaction_depth:
                self._connection.commit()
        return self.get_event(value["id"])  # type: ignore[return-value]

    def _audit_serialize(self, tenant_id: str) -> None:
        """Serialise the tail read and insert for ``tenant_id`` (#47).

        SQLite already holds a write lock from ``BEGIN IMMEDIATE`` and Postgres
        overrides this with an advisory transaction lock: ``FOR UPDATE`` cannot
        lock a tail row that does not exist yet, so a tenant's first two rows
        could otherwise both claim :data:`GENESIS`.
        """

        return None

    def append_audit(self, entry: Dict[str, Any]) -> Dict[str, Any]:
        tenant_id, event_type, actor, payload = _audit_entry_value(entry)
        # ``_transaction_depth`` is shared by the repository, so the check must
        # be inside the adapter lock (a second thread has to wait for the
        # first transaction instead of mistaking it for its own nesting).
        with self._lock:
            if self._transaction_depth:
                return self._append_audit_row(
                    tenant_id, event_type, actor, payload, entry
                )
            with self.transaction():
                return self._append_audit_row(
                    tenant_id, event_type, actor, payload, entry
                )

    def _append_audit_row(
        self,
        tenant_id: str,
        event_type: str,
        actor: str,
        payload: Mapping[str, Any],
        entry: Mapping[str, Any],
    ) -> Dict[str, Any]:
        """Insert one ledger row inside the caller's transaction.

        ``append_audit`` joins an existing transaction so a moderation, block,
        payment or traced-event write and its evidence commit or roll back
        together (#47 review F3). The adapter's own transaction supplies the
        serialisation of ``seq`` allocation and the tenant tail read.
        """

        self._audit_serialize(tenant_id)
        tail = self._fetchone(
            "SELECT hash FROM audit_ledger WHERE tenant_id = ? "
            "ORDER BY seq DESC LIMIT 1",
            (tenant_id,),
        )
        next_row = self._fetchone(
            "SELECT COALESCE(MAX(seq), 0) + 1 AS next_seq FROM audit_ledger"
        )
        row = make_entry(
            seq=int(next_row["next_seq"]),
            tenant_id=tenant_id,
            event_type=event_type,
            actor=actor,
            payload=payload,
            prev_hash=(str(tail["hash"]) if tail is not None else GENESIS),
            created_at=entry.get("created_at"),
        )
        self._execute(
            "INSERT INTO audit_ledger "
            "(seq, tenant_id, event_type, actor, payload_json, prev_hash, "
            "hash, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                row["seq"],
                row["tenant_id"],
                row["event_type"],
                row["actor"],
                row["payload_json"],
                row["prev_hash"],
                row["hash"],
                row["created_at"],
            ),
        )
        return row

    def iter_audit(
        self,
        from_seq: int = 1,
        to_seq: Optional[int] = None,
        tenant_id: Optional[str] = None,
        limit: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        sql = "SELECT * FROM audit_ledger WHERE seq >= ?"
        params: List[Any] = [int(from_seq)]
        if to_seq is not None:
            sql += " AND seq <= ?"
            params.append(int(to_seq))
        if tenant_id is not None:
            sql += " AND tenant_id = ?"
            params.append(tenant_id)
        sql += " ORDER BY seq ASC"
        if limit is not None:
            sql += " LIMIT ?"
            params.append(int(limit))
        return [dict(row) for row in self._fetchall(sql, tuple(params))]

    def get_event(self, event_id: str) -> Optional[Dict[str, Any]]:
        return _event_from_row(
            self._fetchone("SELECT * FROM events WHERE id = ?", (event_id,))
        )

    @staticmethod
    def _event_window(
        since: Optional[float], until: Optional[float]
    ) -> Tuple[List[str], List[Any]]:
        """The ``created_at`` bounds as query clauses plus their parameters.

        Shared by both adapters so the audit window is one predicate, written
        once, rather than a filter applied after a page of rows was chosen.
        """

        clauses: List[str] = []
        params: List[Any] = []
        if since is not None:
            clauses.append("created_at >= ?")
            params.append(float(since))
        if until is not None:
            clauses.append("created_at <= ?")
            params.append(float(until))
        return clauses, params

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
                event_owner_predicate("?", "json_extract(payload, '$.user_id')")
            )
            params.extend([owner_id, owner_id])
        elif session_id is not None:
            clauses.append("session_id = ?")
            params.append(session_id)
        if event_type is not None:
            clauses.append("type = ?")
            params.append(event_type)
        if subject is not None:
            clauses.append("json_extract(payload, '$.subject') = ?")
            params.append(subject)
        if actions is not None:
            allowed = list(actions)
            if not allowed:
                return []
            marks = ", ".join("?" for _ in allowed)
            clauses.append(f"json_extract(payload, '$.action') IN ({marks})")
            params.extend(allowed)
        sql = "SELECT * FROM events"
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        rows = self._fetchall(
            f"{sql} ORDER BY rowid DESC LIMIT ?", (*params, int(limit))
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
        created_at = float(event.get("created_at", time.time()))
        event_id = event.get("id") or ("pro_" + uuid.uuid4().hex[:16])
        self._execute(
            "INSERT OR REPLACE INTO proactive_events "
            "(id, character_id, user_id, kind, payload, decision, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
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
        if event.get("kind") == "decision" and event.get("user_id") \
                and event.get("character_id"):
            character = self.get_character(str(event["character_id"]))
            stored = dict(event, id=event_id, created_at=created_at)
            self.log_proactive_decision(_proactive_ledger_record(
                stored, str((character or {}).get("tenant_id") or "default")
            ))

    def reserve_proactive(self, event: Dict[str, Any]) -> bool:
        # ``INSERT OR IGNORE`` on the primary key is the reservation itself:
        # the check and the write are one statement, so two ticks (or two
        # processes) cannot both believe they won the window.
        return (
            self._execute_count(
                "INSERT OR IGNORE INTO proactive_events "
                "(id, character_id, user_id, kind, payload, decision, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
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
        rows = self._fetchall(
            "SELECT * FROM proactive_events WHERE character_id = ? "
            "ORDER BY rowid DESC LIMIT ?",
            (character_id, int(limit)),
        )
        return [self._proactive_row(row) for row in rows]

    def list_proactive_for_user(
        self,
        user_id: str,
        *,
        since: Optional[float] = None,
        until: Optional[float] = None,
        limit: int = 1000,
    ) -> List[Dict[str, Any]]:
        if limit <= 0:
            return []
        clauses = ["user_id = ?"]
        params: List[Any] = [user_id]
        if since is not None:
            clauses.append("created_at >= ?")
            params.append(float(since))
        if until is not None:
            clauses.append("created_at < ?")
            params.append(float(until))
        params.append(int(limit))
        rows = self._fetchall(
            "SELECT * FROM proactive_events WHERE "
            + " AND ".join(clauses)
            + " ORDER BY created_at DESC, id DESC LIMIT ?",
            tuple(params),
        )
        return [self._proactive_row(row) for row in rows]

    @staticmethod
    def _proactive_row(row: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "id": row["id"],
            "character_id": row["character_id"],
            "user_id": row["user_id"],
            "kind": row["kind"],
            "payload": json.loads(row["payload"] or "{}"),
            "decision": json.loads(row["decision"] or "{}"),
            "created_at": row["created_at"],
        }

    # ---------------------------------------------------------------- billing
    def save_subscription(self, subscription: Dict[str, Any]) -> None:
        self._execute(
            "INSERT OR REPLACE INTO subscriptions "
            "(tenant_id, user_id, plan, status, expires_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (
                subscription.get("tenant_id", "default"),
                subscription["user_id"],
                subscription["plan"],
                subscription["status"],
                subscription.get("expires_at"),
                float(subscription.get("updated_at", time.time())),
            ),
        )

    def get_subscription(
        self, user_id: str, tenant_id: Optional[str] = None
    ) -> Optional[Dict[str, Any]]:
        if tenant_id is None:
            row = self._fetchone(
                "SELECT * FROM subscriptions WHERE user_id = ? "
                "ORDER BY updated_at DESC LIMIT 1",
                (user_id,),
            )
        else:
            row = self._fetchone(
                "SELECT * FROM subscriptions WHERE tenant_id = ? AND user_id = ?",
                (tenant_id, user_id),
            )
        if row is None:
            return None
        return {
            "tenant_id": row["tenant_id"],
            "user_id": row["user_id"],
            "plan": row["plan"],
            "status": row["status"],
            "expires_at": row["expires_at"],
            "updated_at": row["updated_at"],
        }

    def append_transaction(self, transaction: Dict[str, Any]) -> None:
        self._execute(
            "INSERT OR REPLACE INTO transactions "
            "(id, tenant_id, user_id, sku, amount, currency, provider, status, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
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
        if tenant_id is None:
            rows = self._fetchall(
                "SELECT * FROM transactions WHERE user_id = ? "
                "ORDER BY rowid DESC LIMIT ?",
                (user_id, int(limit)),
            )
        else:
            rows = self._fetchall(
                "SELECT * FROM transactions WHERE tenant_id = ? AND user_id = ? "
                "ORDER BY rowid DESC LIMIT ?",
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
        self._execute(
            "INSERT OR REPLACE INTO usage_records "
            "(id, tenant_id, user_id, character_id, conversation_id, turn_id, "
            "trace_id, attempt, provider, model, prompt_tokens, completion_tokens, "
            "cached_tokens, reasoning_tokens, cost_micros, currency, price_version, "
            "estimated, "
            "status, error_class, latency_ms, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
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
        """Aggregate in SQL so a report never loads the whole ledger."""

        key_name = str(group_by or "model")
        if key_name not in _USAGE_GROUP_BY:
            raise BadRequest("usage group_by must be " + _USAGE_GROUP_BY_HELP)
        column = {
            "model": "model",
            "provider": "provider",
            "status": "status",
            "character": "COALESCE(character_id, 'unknown')",
            # Truncate to whole seconds first: strftime() rounds a REAL
            # timestamp to milliseconds, so a row written at 23:59:59.9996
            # would otherwise be bucketed into the next day (#210).
            "day": "strftime('%Y-%m-%d', CAST(created_at AS INTEGER), 'unixepoch')",
            "month": "strftime('%Y-%m', CAST(created_at AS INTEGER), 'unixepoch')",
        }[key_name]
        clauses = ["tenant_id = ?"]
        params: List[Any] = [tenant_id]
        if since is not None:
            clauses.append("created_at >= ?")
            params.append(float(since))
        if until is not None:
            clauses.append("created_at <= ?")
            params.append(float(until))
        rows = self._fetchall(
            "SELECT " + column + " AS group_key, COUNT(*) AS records, "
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
            clauses.append("created_at >= ?")
            params.append(float(since))
        if until is not None:
            clauses.append("created_at <= ?")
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
        row = self._connection.execute(
            "SELECT * FROM model_prices WHERE model = ? AND version = ?",
            (value["model"], value["version"]),
        ).fetchone()
        if row is not None:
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
        self._execute(
            "INSERT INTO model_prices "
            "(model, version, input_per_mtok, output_per_mtok, cached_per_mtok, "
            "currency, effective_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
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
    def get_proactive_prefs(
        self, *, tenant_id: str, user_id: str
    ) -> Optional[Dict[str, Any]]:
        row = self._fetchone(
            "SELECT * FROM proactive_prefs WHERE tenant_id = ? AND user_id = ?",
            (str(tenant_id), str(user_id)),
        )
        if row is None:
            return None
        return {
            "user_id": row["user_id"],
            "tenant_id": row["tenant_id"],
            "fatigue": float(row["fatigue"]),
            "fatigue_updated_at": float(row["fatigue_updated_at"]),
            "mute_until": (
                float(row["mute_until"])
                if row["mute_until"] is not None
                else None
            ),
            "snooze_until": (
                float(row["snooze_until"])
                if row["snooze_until"] is not None
                else None
            ),
            "last_feedback": row["last_feedback"],
        }

    def save_proactive_prefs(self, record: Dict[str, Any]) -> Dict[str, Any]:
        value = _normalize_proactive_prefs(record)
        self._execute(
            "INSERT INTO proactive_prefs "
            "(user_id, tenant_id, fatigue, fatigue_updated_at, mute_until, "
            "snooze_until, last_feedback) VALUES (?, ?, ?, ?, ?, ?, ?) "
            "ON CONFLICT(tenant_id, user_id) DO UPDATE SET "
            "fatigue = excluded.fatigue, "
            "fatigue_updated_at = excluded.fatigue_updated_at, "
            "mute_until = excluded.mute_until, "
            "snooze_until = excluded.snooze_until, "
            "last_feedback = excluded.last_feedback",
            (
                value["user_id"],
                value["tenant_id"],
                value["fatigue"],
                value["fatigue_updated_at"],
                value["mute_until"],
                value["snooze_until"],
                value["last_feedback"],
            ),
        )
        return value

    def log_proactive_decision(self, record: Dict[str, Any]) -> Dict[str, Any]:
        value = _normalize_proactive_decision(record)
        self._execute(
            "INSERT INTO proactive_decisions (id, tenant_id, user_id, character_id, "
            "context_json, utility, action, propensity, model_version, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT(id) DO NOTHING",
            (value["id"], value["tenant_id"], value["user_id"], value["character_id"],
             json.dumps(value["context_json"], sort_keys=True, separators=(",", ":")),
             value["utility"], value["action"], value["propensity"],
             value["model_version"], value["created_at"]),
        )
        if self.get_proactive_decision(value["id"]) != value:
            raise BadRequest(f"proactive decision {value['id']} already exists")
        return value

    def get_proactive_decision(self, decision_id: str) -> Optional[Dict[str, Any]]:
        decision_id = decision_id.get("id") if isinstance(decision_id, dict) else decision_id
        row = self._fetchone("SELECT * FROM proactive_decisions WHERE id = ?",
                             (str(decision_id),))
        if row is None:
            return None
        try:
            context = json.loads(row["context_json"] or "{}")
        except (TypeError, ValueError):
            context = {}
        return {"id": row["id"], "tenant_id": row["tenant_id"],
                "user_id": row["user_id"], "character_id": row["character_id"],
                "context_json": context if isinstance(context, dict) else {},
                "utility": float(row["utility"]), "action": row["action"],
                "propensity": float(row["propensity"]),
                "model_version": row["model_version"],
                "created_at": float(row["created_at"])}

    def record_proactive_outcome(self, decision_id: str, *, outcome: str,
                                 latency: Optional[float] = None,
                                 created_at: Optional[float] = None) -> Dict[str, Any]:
        value = _normalize_proactive_outcome(decision_id, outcome, latency, created_at)
        if self.get_proactive_decision(value["decision_id"]) is None:
            raise BadRequest(f"unknown proactive decision: {value['decision_id']}")
        self._execute(
            "INSERT INTO proactive_outcomes (decision_id, outcome, latency, created_at) "
            "VALUES (?, ?, ?, ?) ON CONFLICT(decision_id) DO NOTHING",
            (value["decision_id"], value["outcome"], value["latency"], value["created_at"]),
        )
        row = self._fetchone("SELECT * FROM proactive_outcomes WHERE decision_id = ?",
                             (value["decision_id"],))
        stored = {"decision_id": row["decision_id"], "outcome": row["outcome"],
                  "latency": float(row["latency"]) if row["latency"] is not None else None,
                  "created_at": float(row["created_at"])}
        if (stored["outcome"], stored["latency"]) != (value["outcome"], value["latency"]):
            raise BadRequest("proactive outcome already recorded")
        return stored

    def list_proactive_decisions(
        self, user_id: str, limit: int = 1000
    ) -> List[Dict[str, Any]]:
        """The subject's own ledger rows, oldest first, each with its outcome."""

        rows = self._fetchall(
            "SELECT d.id, d.tenant_id, d.user_id, d.character_id, d.context_json, "
            "d.utility, d.action, d.propensity, d.model_version, d.created_at, "
            "o.outcome AS outcome_value "
            "FROM proactive_decisions d "
            "LEFT JOIN proactive_outcomes o ON o.decision_id = d.id "
            "WHERE d.user_id = ? ORDER BY d.created_at ASC, d.id ASC LIMIT ?",
            (str(user_id), int(limit)),
        )
        out = []
        for row in rows:
            try:
                context = json.loads(row["context_json"] or "{}")
            except (TypeError, ValueError):
                context = {}
            out.append({
                "id": row["id"], "tenant_id": row["tenant_id"],
                "user_id": row["user_id"], "character_id": row["character_id"],
                "context_json": context if isinstance(context, dict) else {},
                "utility": float(row["utility"]), "action": row["action"],
                "propensity": float(row["propensity"]),
                "model_version": row["model_version"],
                "created_at": float(row["created_at"]),
                "outcome": row["outcome_value"],
            })
        return out

    def proactive_ips_report(self, since: float = 0.0, until: Optional[float] = None,
                             tenant_id: Optional[str] = None) -> Dict[str, Any]:
        sql = ("SELECT d.id, d.propensity, o.outcome FROM proactive_decisions d "
               "LEFT JOIN proactive_outcomes o ON o.decision_id = d.id "
               "WHERE d.created_at >= ?")
        params: List[Any] = [float(since)]
        if until is not None:
            sql += " AND d.created_at <= ?"
            params.append(float(until))
        if tenant_id is not None:
            sql += " AND d.tenant_id = ?"
            params.append(str(tenant_id))
        sql += " ORDER BY d.created_at, d.id"
        decisions, outcomes = [], {}
        for row in self._fetchall(sql, tuple(params)):
            decisions.append({"id": row["id"], "propensity": float(row["propensity"])})
            if row["outcome"] is not None:
                outcomes[row["id"]] = {"outcome": row["outcome"]}
        return _proactive_ips_report(decisions, outcomes)

    @staticmethod
    def _memory_pattern_row(row: Any) -> Dict[str, Any]:
        try:
            meta = json.loads(row["meta"] or "{}")
        except (TypeError, ValueError):
            meta = {}
        return {
            "id": row["id"],
            "tenant_id": row["tenant_id"],
            "user_id": row["user_id"],
            "pattern": row["pattern"],
            "warning": row["warning"],
            "created_at": row["created_at"],
            "meta": meta if isinstance(meta, dict) else {},
        }

    def save_memory_pattern(self, record: Dict[str, Any]) -> Dict[str, Any]:
        value = _normalize_memory_pattern(record)
        with self._lock:
            row = self._fetchone(
                "SELECT * FROM memory_patterns "
                "WHERE tenant_id = ? AND user_id = ? AND pattern = ?",
                _memory_pattern_key(value),
            )
            if row is not None:
                return self._memory_pattern_row(row)
            self._execute(
                "INSERT INTO memory_patterns "
                "(id, tenant_id, user_id, pattern, warning, created_at, meta) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    value["id"], value["tenant_id"], value["user_id"],
                    value["pattern"], value["warning"], value["created_at"],
                    json.dumps(value["meta"], ensure_ascii=False, sort_keys=True),
                ),
            )
        return copy.deepcopy(value)

    def list_memory_patterns(
        self,
        tenant_id: Optional[str] = None,
        user_id: Optional[str] = None,
        limit: int = 1000,
    ) -> List[Dict[str, Any]]:
        if limit <= 0:
            return []
        sql = "SELECT * FROM memory_patterns WHERE 1=1"
        params: List[Any] = []
        if tenant_id is not None:
            sql += " AND tenant_id = ?"
            params.append(tenant_id)
        if user_id is not None:
            sql += " AND user_id = ?"
            params.append(user_id)
        sql += " ORDER BY created_at ASC, id ASC LIMIT ?"
        params.append(int(limit))
        return [self._memory_pattern_row(row) for row in self._fetchall(sql, params)]

    def delete_memory_pattern(self, pattern_id: str) -> bool:
        with self._lock:
            existing = self._fetchone(
                "SELECT id FROM memory_patterns WHERE id = ?", (str(pattern_id),)
            )
            if existing is None:
                return False
            self._execute("DELETE FROM memory_patterns WHERE id = ?", (str(pattern_id),))
            return True

    def save_memory_approval(self, record: Dict[str, Any]) -> Dict[str, Any]:
        value = _normalize_memory_approval(record)
        with self._lock:
            existing = self._fetchone(
                "SELECT * FROM memory_approvals WHERE id = ?", (value["id"],)
            )
            if existing is not None:
                return _memory_approval_row(existing)
            self._execute(
                "INSERT INTO memory_approvals "
                "(id, tenant_id, user_id, character_id, tool, payload_json, "
                "status, created_at, expires_at, resolved_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    value["id"], value["tenant_id"], value["user_id"],
                    value["character_id"], value["tool"],
                    json.dumps(value["payload"], ensure_ascii=False, sort_keys=True),
                    value["status"], value["created_at"], value["expires_at"],
                    value["resolved_at"],
                ),
            )
        return copy.deepcopy(value)

    def get_memory_approval(
        self, approval_id: str, tenant_id: Optional[str] = None
    ) -> Optional[Dict[str, Any]]:
        sql = "SELECT * FROM memory_approvals WHERE id = ?"
        params: List[Any] = [str(approval_id)]
        if tenant_id is not None:
            sql += " AND tenant_id = ?"
            params.append(tenant_id)
        row = self._fetchone(sql, tuple(params))
        return _memory_approval_row(row) if row is not None else None

    def list_memory_approvals(
        self,
        tenant_id: Optional[str] = None,
        *,
        user_id: Optional[str] = None,
        character_id: Optional[str] = None,
        status: Optional[str] = None,
        limit: int = 100,
    ) -> List[Dict[str, Any]]:
        if limit <= 0:
            return []
        sql = "SELECT * FROM memory_approvals WHERE 1=1"
        params: List[Any] = []
        for column, value in (
            ("tenant_id", tenant_id),
            ("user_id", user_id),
            ("character_id", character_id),
            ("status", status),
        ):
            if value is not None:
                sql += " AND " + column + " = ?"
                params.append(value)
        sql += " ORDER BY created_at ASC, id ASC LIMIT ?"
        params.append(int(limit))
        return [
            _memory_approval_row(row) for row in self._fetchall(sql, tuple(params))
        ]

    def resolve_memory_approval(
        self, approval_id: str, tenant_id: str, status: str, now: float
    ) -> Optional[Dict[str, Any]]:
        if status not in ("approved", "denied"):
            raise BadRequest("an approval resolves to approved or denied")
        with self._lock:
            # A late decision is recorded as ``expired``, never applied: the
            # window is the promise the person was shown.
            self._execute_count(
                "UPDATE memory_approvals SET status = 'expired', "
                "resolved_at = expires_at WHERE id = ? AND tenant_id = ? "
                "AND status = 'pending' AND expires_at <= ?",
                (str(approval_id), tenant_id, float(now)),
            )
            changed = self._execute_count(
                "UPDATE memory_approvals SET status = ?, resolved_at = ? "
                "WHERE id = ? AND tenant_id = ? AND status = 'pending'",
                (status, float(now), str(approval_id), tenant_id),
            )
            if changed != 1:
                return None
            row = self._fetchone(
                "SELECT * FROM memory_approvals WHERE id = ? AND tenant_id = ?",
                (str(approval_id), tenant_id),
            )
        return _memory_approval_row(row)

    def expire_memory_approvals(self, now: float) -> int:
        return self._execute_count(
            "UPDATE memory_approvals SET status = 'expired', "
            "resolved_at = expires_at "
            "WHERE status = 'pending' AND expires_at <= ?",
            (float(now),),
        )



    def usage_spend(
        self,
        tenant_id: str,
        character_id: Optional[str] = None,
        since: Optional[float] = None,
        until: Optional[float] = None,
        currency: Optional[str] = None,
    ) -> int:
        clauses = ["tenant_id = ?"]
        params: List[Any] = [tenant_id]
        if character_id is not None:
            clauses.append("character_id = ?")
            params.append(character_id)
        if currency is not None:
            clauses.append("currency = ?")
            params.append(normalize_currency(currency))
        if since is not None:
            clauses.append("created_at >= ?")
            params.append(float(since))
        if until is not None:
            clauses.append("created_at <= ?")
            params.append(float(until))
        row = self._fetchone(
            "SELECT COALESCE(SUM(cost_micros), 0) AS total FROM usage_records "
            "WHERE " + " AND ".join(clauses),
            tuple(params),
        )
        return int(row["total"]) if row is not None else 0

    # -------------------------------------------------------------- provenance
    def _trace_spans_json(self, value: Dict[str, Any]) -> str:
        """Serialise spans, sealing the blob when at-rest mode is on.

        The whole JSON string is sealed rather than one span at a time: the
        merge reads a fully opened list, so the adapter keeps its by-id merge
        and the stored column never contains readable attributes.
        """

        encoded = json.dumps(value["spans"], ensure_ascii=False)
        if self._at_rest is None:
            return encoded
        return self._at_rest.seal(
            str(value["tenant_id"]), _TRACE_SPANS_KIND, encoded
        )

    def _open_trace_spans(self, row: Any) -> Any:
        raw = row["spans_json"]
        if self._at_rest is not None and isinstance(raw, str):
            return self._at_rest.open(
                str(row["tenant_id"]), _TRACE_SPANS_KIND, raw
            )
        if (
            self._at_rest is None
            and isinstance(raw, str)
            and not raw.lstrip().startswith(("[", "{"))
        ):
            # A sealed row read without the seam is a deployment mistake, not
            # malformed JSON; say so instead of raising JSONDecodeError.
            raise BadRequest(
                "turn trace is sealed; configure LARES_AT_REST and the tenant key"
            )
        return raw

    def _turn_trace_row(self, row: Any) -> Dict[str, Any]:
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

    def _turn_record_row(self, row: Any) -> Dict[str, Any]:
        record: Dict[str, Any] = {
            key: row[key]
            for key in (
                "id", "tenant_id", "user_id", "conversation_id",
                "character_id", "persona_version", "prompt_text", "prompt_hash",
                "output_text", "output_hash",
            )
        }
        for key in ("retrieval", "params", "tool_calls", "usage"):
            record[key] = json.loads(row[f"{key}_json"])
        record.update(
            turn=int(row["turn"]),
            redacted=bool(row["redacted"]),
            created_at=float(row["created_at"]),
        )
        return record

    def save_turn_trace(self, trace: Dict[str, Any]) -> Dict[str, Any]:
        value = _normalize_turn_trace(trace)
        self._execute(
            "INSERT OR REPLACE INTO turn_traces "
            "(turn_id, tenant_id, user_id, conversation_id, turn, trace_id, "
            "spans_json, prompt_hash, prompt_preview, status, created_at, "
            "updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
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

    def get_turn_traces(
        self, turn_ids: Sequence[str], tenant_id: Optional[str] = None
    ) -> Dict[str, Dict[str, Any]]:
        ids = [str(turn_id) for turn_id in turn_ids if str(turn_id)]
        if not ids:
            return {}
        result: Dict[str, Dict[str, Any]] = {}
        # The page bounds the id list, but chunk anyway so a large page can
        # never cross SQLite's variable limit.
        for start in range(0, len(ids), 400):
            chunk = ids[start : start + 400]
            marks = ", ".join("?" for _ in chunk)
            clause = f" WHERE turn_id IN ({marks})"
            params: List[Any] = list(chunk)
            if tenant_id is not None:
                clause += " AND tenant_id = ?"
                params.append(tenant_id)
            rows = self._fetchall(
                "SELECT * FROM turn_traces" + clause, tuple(params)
            )
            for row in rows:
                trace = self._turn_trace_row(row)
                result[str(trace["turn_id"])] = trace
        return result

    def merge_turn_trace(self, trace: Dict[str, Any]) -> Dict[str, Any]:
        value = _normalize_turn_trace(trace)
        with self.transaction():
            existing = self.get_turn_trace(value["turn_id"])
            if existing is not None:
                value = _normalize_turn_trace(
                    merge_trace_records(existing, value)
                )
            self.save_turn_trace(value)
        return value

    def _user_erased_since(
        self, user_id: Optional[str], created_at: float
    ) -> bool:
        """Whether a DSAR erase for ``user_id`` landed at/after a trace began.

        The ``dsar.erased`` marker persists through the erase and carries the
        subject in ``payload.user_id``; a marker at or after the trace's start
        means the row is the last copy of an erased tool call (#592).
        """

        if not user_id:
            return False
        row = self._fetchone(
            "SELECT 1 AS present FROM events "
            "WHERE type = 'dsar.erased' "
            "AND json_extract(payload, '$.user_id') = ? "
            "AND created_at >= ? LIMIT 1",
            (str(user_id), float(created_at or 0.0)),
        )
        return row is not None

    def _merge_turn_trace_without_conversation(
        self, value: Dict[str, Any]
    ) -> Optional[Dict[str, Any]]:
        """Write a conversation-less trace with the erase predicate in the insert.

        #664: the marker read in ``_user_erased_since`` is advisory only. The
        predicate is repeated inside the INSERT (``WHERE NOT EXISTS``) under
        the same ``BEGIN IMMEDIATE`` that writes the row, so a marker committed
        between the read and the write is observed by the statement that
        stores the row rather than by an earlier read -- the shape the
        conversation path already uses at ``WHERE EXISTS`` above.
        """

        user_id = value.get("user_id")
        created_at = float(value["created_at"] or 0.0)
        with self.transaction():
            existing = self.get_turn_trace(value["turn_id"])
            if existing is not None:
                value = _normalize_turn_trace(
                    merge_trace_records(existing, value)
                )
            written = self._execute_count(
                "INSERT OR REPLACE INTO turn_traces "
                "(turn_id, tenant_id, user_id, conversation_id, turn, trace_id, "
                "spans_json, prompt_hash, prompt_preview, status, created_at, "
                "updated_at) "
                "SELECT ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ? "
                "WHERE NOT EXISTS ("
                "SELECT 1 FROM events WHERE type = 'dsar.erased' "
                "AND json_extract(payload, '$.user_id') = ? "
                "AND created_at >= ?)",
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

        The predicate travels with the insert (``WHERE EXISTS``) inside the
        same transaction that reads the row being merged, so there is no point
        at which this call can see the conversation and then write into it
        after an erase has taken it. ``None`` means the insert matched nothing.
        """

        value = _normalize_turn_trace(trace)
        conversation_id = value.get("conversation_id")
        if conversation_id is None:
            # #592: ``user_id`` is the only anchor for a conversation-less
            # trace. A ``dsar.erased`` marker created at/after the trace began
            # proves the subject was erased before this row was written, so
            # the erase sweep has already run and the row must be refused.
            # The read is an early exit; #664 makes the insert itself carry the
            # same predicate, so a stale answer here cannot store the row.
            if self._user_erased_since(
                value.get("user_id"), value["created_at"]
            ):
                return None
            return self._merge_turn_trace_without_conversation(value)
        with self.transaction():
            existing = self.get_turn_trace(value["turn_id"])
            if existing is not None:
                value = _normalize_turn_trace(
                    merge_trace_records(existing, value)
                )
            written = self._execute_count(
                "INSERT OR REPLACE INTO turn_traces "
                "(turn_id, tenant_id, user_id, conversation_id, turn, trace_id, "
                "spans_json, prompt_hash, prompt_preview, status, created_at, "
                "updated_at) "
                "SELECT ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ? "
                "WHERE EXISTS (SELECT 1 FROM conversations WHERE id = ?)",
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

    def prune_turn_traces(self, before: float) -> int:
        with self._lock:
            cursor = self._connection.execute(
                "DELETE FROM turn_traces WHERE created_at < ?", (float(before),)
            )
            self._connection.commit()
            return max(0, cursor.rowcount)

    def save_turn_record(self, record: Dict[str, Any]) -> Dict[str, Any]:
        value = _normalize_turn_record(record)
        columns = (
            "id",
            "tenant_id",
            "user_id",
            "conversation_id",
            "turn",
            "character_id",
            "persona_version",
            "prompt_text",
            "prompt_hash",
            "retrieval_json",
            "params_json",
            "tool_calls_json",
            "usage_json",
            "output_text",
            "output_hash",
            "redacted",
            "created_at",
        )
        stored = {
            **value,
            "retrieval_json": json.dumps(value["retrieval"], ensure_ascii=False),
            "params_json": json.dumps(value["params"], ensure_ascii=False),
            "tool_calls_json": json.dumps(value["tool_calls"], ensure_ascii=False),
            "usage_json": json.dumps(value["usage"], ensure_ascii=False),
            "redacted": int(value["redacted"]),
        }
        self._replace_row(
            "turn_records", columns, tuple(stored[column] for column in columns)
        )
        return value

    def get_turn_record(
        self,
        conversation_id: str,
        turn: int,
        tenant_id: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        clause = " WHERE conversation_id = ? AND turn = ?"
        params: List[Any] = [str(conversation_id), int(turn)]
        if tenant_id is not None:
            clause += " AND tenant_id = ?"
            params.append(tenant_id)
        row = self._fetchone("SELECT * FROM turn_records" + clause, tuple(params))
        return self._turn_record_row(row) if row is not None else None

    def list_turn_records(
        self,
        tenant_id: Optional[str] = None,
        conversation_id: Optional[str] = None,
        limit: int = 1000,
    ) -> List[Dict[str, Any]]:
        if limit <= 0:
            return []
        clauses: List[str] = []
        params: List[Any] = []
        if tenant_id is not None:
            clauses.append("tenant_id = ?")
            params.append(tenant_id)
        if conversation_id is not None:
            clauses.append("conversation_id = ?")
            params.append(conversation_id)
        where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        params.append(int(limit))
        rows = self._fetchall(
            "SELECT * FROM turn_records" + where +
            " ORDER BY created_at DESC, id DESC LIMIT ?",
            tuple(params),
        )
        return [self._turn_record_row(row) for row in rows]

    def prune_turn_records(self, before: float) -> int:
        return self._execute_count(
            "DELETE FROM turn_records WHERE created_at < ?", (float(before),)
        )

    def _turn_retrieval_row(self, row: Any) -> Dict[str, Any]:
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
            "candidates": json.loads(row["candidates_json"]),
            "created_at": float(row["created_at"]),
            "updated_at": float(row["updated_at"]),
        }

    def save_turn_retrieval(self, record: Dict[str, Any]) -> Dict[str, Any]:
        value = _normalize_turn_retrieval(record)
        self._execute(
            "INSERT OR REPLACE INTO turn_retrievals "
            "(turn_id, tenant_id, user_id, conversation_id, turn, query_hash, "
            "candidate_count, selected_count, truncated, dense, candidates_json, "
            "created_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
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

    def get_turn_retrievals(
        self, turn_ids: Sequence[str], tenant_id: Optional[str] = None
    ) -> Dict[str, Dict[str, Any]]:
        ids = [str(turn_id) for turn_id in turn_ids if str(turn_id)]
        if not ids:
            return {}
        result: Dict[str, Dict[str, Any]] = {}
        for start in range(0, len(ids), 400):
            chunk = ids[start : start + 400]
            marks = ", ".join("?" for _ in chunk)
            clause = f" WHERE turn_id IN ({marks})"
            params: List[Any] = list(chunk)
            if tenant_id is not None:
                clause += " AND tenant_id = ?"
                params.append(tenant_id)
            rows = self._fetchall(
                "SELECT * FROM turn_retrievals" + clause, tuple(params)
            )
            for row in rows:
                record = self._turn_retrieval_row(row)
                result[str(record["turn_id"])] = record
        return result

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
            cursor = self._connection.execute(
                "DELETE FROM turn_retrievals WHERE created_at < ?",
                (float(before),),
            )
            self._connection.commit()
            return max(0, cursor.rowcount)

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
        if int(seq) < 0:
            raise BadRequest("stream frame seq must be non-negative")
        encoded = encode_stream_frame_payload(payload)
        self._execute(
            "INSERT OR REPLACE INTO stream_frames "
            "(tenant_id, turn_id, seq, event, payload, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (
                str(tenant_id),
                str(turn_id),
                int(seq),
                str(event),
                encoded,
                float(created_at),
            ),
        )

    def list_stream_frames(
        self, tenant_id: str, turn_id: str, after_seq: int = 0
    ) -> List[Dict[str, Any]]:
        rows = self._fetchall(
            "SELECT seq, event, payload, created_at FROM stream_frames "
            "WHERE tenant_id = ? AND turn_id = ? AND seq > ? ORDER BY seq ASC",
            (str(tenant_id), str(turn_id), int(after_seq)),
        )
        return [
            {
                "seq": int(row["seq"]),
                "event": str(row["event"]),
                "payload": json.loads(row["payload"]),
                "created_at": float(row["created_at"]),
            }
            for row in rows
        ]

    def prune_stream_frames(
        self,
        before: float,
        *,
        tenant_id: Optional[str] = None,
        turn_id: Optional[str] = None,
        keep: Optional[int] = None,
    ) -> int:
        """Drop frames older than ``before``, then cap each turn at ``keep``.

        ``keep`` keeps the newest ``keep`` frames of every ``(tenant, turn)``
        group the filters select, whether or not both ids are given — the
        in-memory adapter answers identically (#639 F4).

        Survivors are picked with ``ORDER BY seq DESC LIMIT keep`` rather than
        ``MAX(seq) - keep`` arithmetic: seqs need not be contiguous, so
        ``{1, 5, 9}`` with ``keep=2`` keeps ``[5, 9]`` (#639 F1/F4). Only the
        portable helpers are used — ``self._connection`` does not exist on the
        Postgres adapter, which inherits this method, while ``_execute_count``
        and ``_fetchall`` translate ``?`` to ``%s`` there, so both stores run
        this exact code without a copy of the SQL (#639 F1).
        """

        clauses = ["created_at < ?"]
        params: List[Any] = [float(before)]
        if tenant_id is not None:
            clauses.append("tenant_id = ?")
            params.append(str(tenant_id))
        if turn_id is not None:
            clauses.append("turn_id = ?")
            params.append(str(turn_id))
        removed = self._execute_count(
            "DELETE FROM stream_frames WHERE " + " AND ".join(clauses),
            tuple(params),
        )
        if keep is None:
            return removed
        group_clauses: List[str] = []
        group_params: List[Any] = []
        if tenant_id is not None:
            group_clauses.append("tenant_id = ?")
            group_params.append(str(tenant_id))
        if turn_id is not None:
            group_clauses.append("turn_id = ?")
            group_params.append(str(turn_id))
        where = (" WHERE " + " AND ".join(group_clauses)) if group_clauses else ""
        rows = self._fetchall(
            "SELECT tenant_id, turn_id, seq FROM stream_frames"
            + where
            + " ORDER BY tenant_id ASC, turn_id ASC, seq DESC",
            tuple(group_params),
        )
        groups: Dict[Tuple[str, str], List[int]] = {}
        for row in rows:
            groups.setdefault(
                (str(row["tenant_id"]), str(row["turn_id"])), []
            ).append(int(row["seq"]))
        surplus = max(0, int(keep))
        for (group_tenant, group_turn), seqs in groups.items():
            doomed = seqs[surplus:]
            if not doomed:
                continue
            placeholders = ", ".join("?" for _ in doomed)
            removed += self._execute_count(
                "DELETE FROM stream_frames WHERE tenant_id = ? "
                "AND turn_id = ? AND seq IN (" + placeholders + ")",
                (group_tenant, group_turn, *doomed),
            )
        return removed

    def drop_stream_frames(self, tenant_id: str, conversation_id: str) -> int:
        prefix = str(conversation_id) + ":"
        return self._execute_count(
            "DELETE FROM stream_frames WHERE tenant_id = ? "
            "AND substr(turn_id, 1, ?) = ?",
            (str(tenant_id), len(prefix), prefix),
        )

    def append_moderation(self, log: Dict[str, Any]) -> None:
        self._execute(
            "INSERT OR REPLACE INTO moderation_logs "
            "(id, tenant_id, content_type, content_id, action, labels, reporter_id, reason, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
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
        if tenant_id is None:
            rows = self._fetchall(
                "SELECT * FROM moderation_logs ORDER BY rowid DESC LIMIT ?",
                (int(limit),),
            )
        else:
            rows = self._fetchall(
                "SELECT * FROM moderation_logs WHERE tenant_id = ? "
                "ORDER BY rowid DESC LIMIT ?",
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

    def get_feature_flag(self, name: str) -> Optional[Dict[str, Any]]:
        row = self._fetchone(
            "SELECT name, enabled, updated_at, updated_by FROM feature_flags "
            "WHERE name = ?",
            (str(name),),
        )
        if row is None:
            return None
        return {
            "name": row["name"],
            "enabled": bool(row["enabled"]),
            "updated_at": row["updated_at"],
            "updated_by": row["updated_by"],
        }

    def set_feature_flag(
        self, name: str, enabled: bool, actor: str = "", now: Optional[float] = None
    ) -> Dict[str, Any]:
        """Upsert one override and report what it replaced.

        ``ON CONFLICT`` rather than delete-then-insert: the read of ``before``
        and the write commit in one statement pair inside a transaction, so two
        operators flipping the same flag cannot both be told they changed it
        from a value that was already gone.
        """

        stamp = float(now if now is not None else time.time())
        with self.transaction():
            before = self.get_feature_flag(name)
            self._execute(
                "INSERT INTO feature_flags (name, enabled, updated_at, updated_by) "
                "VALUES (?, ?, ?, ?) "
                "ON CONFLICT(name) DO UPDATE SET enabled = excluded.enabled, "
                "updated_at = excluded.updated_at, updated_by = excluded.updated_by",
                (str(name), 1 if enabled else 0, stamp, str(actor)),
            )
            row = self.get_feature_flag(name) or {}
        return {
            **row,
            "before": None if before is None else bool(before.get("enabled")),
        }

    def list_feature_flags(self) -> List[Dict[str, Any]]:
        rows = self._fetchall(
            "SELECT name, enabled, updated_at, updated_by FROM feature_flags "
            "ORDER BY name"
        )
        return [
            {
                "name": row["name"],
                "enabled": bool(row["enabled"]),
                "updated_at": row["updated_at"],
                "updated_by": row["updated_by"],
            }
            for row in rows
        ]

    # ----------------------------------------------------------------- media
    @staticmethod
    def _media_from_row(row: sqlite3.Row) -> Dict[str, Any]:
        return {
            "id": row["id"],
            "tenant_id": row["tenant_id"],
            "user_id": row["user_id"],
            "sha256": row["sha256"],
            "mime": row["mime"],
            "size": int(row["size"]),
            "state": row["state"],
            "scan_labels": json.loads(row["scan_labels"] or "[]"),
            "decision": row["decision"],
            "decision_reason": row["decision_reason"],
            "content": bytes(row["content"]),
            "created_at": row["created_at"],
            "decided_at": row["decided_at"],
            "retention_until": row["retention_until"],
        }

    _MEDIA_COLUMNS = (
        "id", "tenant_id", "user_id", "sha256", "mime", "size", "state",
        "scan_labels", "decision", "decision_reason", "content", "created_at",
        "decided_at", "retention_until",
    )

    def save_media_asset(self, asset: Dict[str, Any]) -> None:
        """Same contract as the memory adapter, enforced by the schema.

        The ``WHERE`` on the upsert makes a cross-tenant id re-use a no-op
        instead of a silent move: the row keeps its original ``tenant_id``, the
        update touches nothing, and the caller gets the same ``ValueError`` the
        memory adapter raises. A duplicate ``(tenant_id, sha256)`` surfaces as
        the driver's UNIQUE violation, translated here so both adapters refuse
        in one vocabulary.
        """

        columns = self._MEDIA_COLUMNS
        updates = ", ".join(f"{name} = excluded.{name}" for name in columns[1:])
        sql = (
            f"INSERT INTO media_assets ({', '.join(columns)}) "
            f"VALUES ({', '.join('?' for _ in columns)}) "
            f"ON CONFLICT(id) DO UPDATE SET {updates} "
            "WHERE media_assets.tenant_id = excluded.tenant_id"
        )
        params = (
            asset["id"],
            asset["tenant_id"],
            asset.get("user_id", ""),
            asset["sha256"],
            asset["mime"],
            int(asset["size"]),
            asset["state"],
            json.dumps(list(asset.get("scan_labels") or [])),
            asset.get("decision", ""),
            asset.get("decision_reason", ""),
            bytes(asset["content"]),
            float(asset["created_at"]),
            asset.get("decided_at"),
            float(asset["retention_until"]),
        )
        try:
            written = self._execute_count(sql, params)
        except Exception as exc:  # re-raised unless it is a uniqueness one
            if _is_unique_violation(exc):
                raise ValueError(_MEDIA_DIGEST_TAKEN) from exc
            raise
        if not written:
            raise ValueError(_MEDIA_ID_TAKEN)

    def get_media_asset(
        self, asset_id: str, tenant_id: Optional[str] = None
    ) -> Optional[Dict[str, Any]]:
        if tenant_id is None:
            row = self._fetchone(
                "SELECT * FROM media_assets WHERE id = ?", (str(asset_id),)
            )
        else:
            row = self._fetchone(
                "SELECT * FROM media_assets WHERE id = ? AND tenant_id = ?",
                (str(asset_id), str(tenant_id)),
            )
        return None if row is None else self._media_from_row(row)

    def find_media_asset(
        self, tenant_id: str, sha256: str
    ) -> Optional[Dict[str, Any]]:
        row = self._fetchone(
            "SELECT * FROM media_assets WHERE tenant_id = ? AND sha256 = ?",
            (str(tenant_id), str(sha256)),
        )
        return None if row is None else self._media_from_row(row)

    def list_media_assets(
        self, tenant_id: str, state: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        if state is None:
            rows = self._fetchall(
                "SELECT * FROM media_assets WHERE tenant_id = ? "
                "ORDER BY created_at DESC, id",
                (str(tenant_id),),
            )
        else:
            rows = self._fetchall(
                "SELECT * FROM media_assets WHERE tenant_id = ? AND state = ? "
                "ORDER BY created_at DESC, id",
                (str(tenant_id), str(state)),
            )
        return [self._media_from_row(row) for row in rows]

    def claim_media_asset(
        self,
        asset_id: str,
        tenant_id: str,
        *,
        from_states: Sequence[str],
        to_state: str,
        decision: str,
        decision_reason: str,
        decided_at: float,
    ) -> Optional[Dict[str, Any]]:
        """One conditional ``UPDATE``: the row either moves or stays put.

        The ``state IN (...)`` predicate is the claim. A loser's update matches
        no row and answers ``None``, so it writes no review row; two interleaved
        decisions cannot both commit because the second one's ``state`` no
        longer matches what it read.
        """

        wanted = tuple(str(state) for state in from_states)
        if not wanted:
            return None
        marks = ", ".join("?" for _ in wanted)
        sql = (
            "UPDATE media_assets SET state = ?, decision = ?, "
            "decision_reason = ?, decided_at = ? "
            f"WHERE id = ? AND tenant_id = ? AND state IN ({marks})"
        )
        params = (
            str(to_state),
            str(decision),
            str(decision_reason),
            float(decided_at),
            str(asset_id),
            str(tenant_id),
            *wanted,
        )
        if not self._execute_count(sql, params):
            return None
        return self.get_media_asset(asset_id, tenant_id)

    @staticmethod
    def _media_review_from_row(row: sqlite3.Row) -> Dict[str, Any]:
        return {
            "id": row["id"],
            "tenant_id": row["tenant_id"],
            "asset_id": row["asset_id"],
            "queue": row["queue"],
            "state": row["state"],
            "reviewer": row["reviewer"],
            "decision": row["decision"],
            "note": row["note"],
            "decision_id": row["decision_id"],
            "created_at": row["created_at"],
            "decided_at": row["decided_at"],
        }

    def save_media_review(self, review: Dict[str, Any]) -> None:
        self._execute(
            "INSERT INTO media_reviews (id, tenant_id, asset_id, queue, state, "
            "reviewer, decision, note, decision_id, created_at, decided_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
            "ON CONFLICT(id) DO UPDATE SET state = excluded.state, "
            "decision = excluded.decision, note = excluded.note, "
            "decided_at = COALESCE(excluded.decided_at, "
            "media_reviews.decided_at)",
            (
                review["id"],
                review.get("tenant_id", "default"),
                review["asset_id"],
                review["queue"],
                review["state"],
                review["reviewer"],
                review["decision"],
                review.get("note", ""),
                review["decision_id"],
                float(review["created_at"]),
                review.get("decided_at"),
            ),
        )

    def get_media_review(
        self, review_id: str, tenant_id: Optional[str] = None
    ) -> Optional[Dict[str, Any]]:
        if tenant_id is None:
            row = self._fetchone(
                "SELECT * FROM media_reviews WHERE id = ?", (str(review_id),)
            )
        else:
            row = self._fetchone(
                "SELECT * FROM media_reviews WHERE id = ? AND tenant_id = ?",
                (str(review_id), str(tenant_id)),
            )
        return None if row is None else self._media_review_from_row(row)

    def list_media_reviews(
        self,
        tenant_id: str,
        asset_id: Optional[str] = None,
        queue: Optional[str] = None,
        state: Optional[str] = None,
        limit: int = 100,
    ) -> List[Dict[str, Any]]:
        clauses = ["tenant_id = ?"]
        params: List[Any] = [str(tenant_id)]
        for column, value in (
            ("asset_id", asset_id),
            ("queue", queue),
            ("state", state),
        ):
            if value is not None:
                clauses.append(f"{column} = ?")
                params.append(str(value))
        params.append(max(0, int(limit)))
        rows = self._fetchall(
            f"SELECT * FROM media_reviews WHERE {' AND '.join(clauses)} "
            "ORDER BY created_at DESC, id LIMIT ?",
            tuple(params),
        )
        return [self._media_review_from_row(row) for row in rows]

    _MEDIA_TRANSITION_FIELDS = frozenset(
        {"state", "scan_labels", "decision", "decision_reason", "decided_at"}
    )

    def transition_media_asset(
        self,
        asset_id: str,
        tenant_id: str,
        expected_states: Sequence[str],
        changes: Dict[str, Any],
    ) -> Optional[Dict[str, Any]]:
        fields = [name for name in changes if name in self._MEDIA_TRANSITION_FIELDS]
        if not fields or not expected_states:
            return None
        values: List[Any] = []
        assignments = []
        for name in fields:
            value = changes[name]
            if name == "scan_labels":
                value = json.dumps(list(value or []))
            assignments.append(f"{name} = ?")
            values.append(value)
        placeholders = ", ".join("?" for _ in expected_states)
        values.extend([str(asset_id), str(tenant_id), *map(str, expected_states)])
        updated = self._execute_count(
            f"UPDATE media_assets SET {', '.join(assignments)} "
            f"WHERE id = ? AND tenant_id = ? AND state IN ({placeholders})",
            tuple(values),
        )
        if updated == 0:
            return None
        return self.get_media_asset(asset_id, tenant_id)

    def resolve_moderation(
        self,
        content_id: str,
        action: str,
        actor: str = "",
        tenant_id: Optional[str] = None,
    ) -> str:
        """Conditional append: one terminal decision per content row.

        Runs inside ``BEGIN IMMEDIATE`` so the read of the latest action and the
        append commit together; a second resolver blocks, then reads the winner's
        row and gets ``already_resolved``. Without the transaction both would
        read ``queued`` and both would append, which is the overwrite this
        method exists to prevent.
        """

        scope = tenant_id or "default"
        with self.transaction():
            row = self._fetchone(
                "SELECT content_type FROM moderation_logs "
                "WHERE content_id = ? AND tenant_id = ? LIMIT 1",
                (str(content_id), scope),
            )
            if row is None:
                return "not_found"
            # Set semantics, not "latest": a terminal decision is terminal, so
            # any allow/block row for this content closes it. That also keeps
            # the query portable — `rowid` is a SQLite-only ordering, and the
            # moderation table has no sequence column on Postgres.
            settled = self._fetchone(
                "SELECT 1 AS hit FROM moderation_logs "
                "WHERE content_id = ? AND tenant_id = ? "
                "AND action IN ('allow', 'block') LIMIT 1",
                (str(content_id), scope),
            )
            if settled is not None:
                return "already_resolved"
            self.append_moderation(
                {
                    "tenant_id": scope,
                    "content_type": str(row["content_type"] or ""),
                    "content_id": str(content_id),
                    "action": action,
                    "labels": [],
                    "reporter_id": actor,
                    "reason": "resolved",
                }
            )
            return "resolved"

    def add_block(
        self, user_id: str, target_id: str, tenant_id: Optional[str] = None
    ) -> None:
        self._execute(
            "INSERT OR REPLACE INTO blocks "
            "(tenant_id, user_id, target_id, created_at) VALUES (?, ?, ?, ?)",
            (tenant_id or "default", user_id, target_id, time.time()),
        )

    def is_blocked(
        self, user_id: str, target_id: str, tenant_id: Optional[str] = None
    ) -> bool:
        if tenant_id is None:
            row = self._fetchone(
                "SELECT 1 FROM blocks WHERE user_id = ? AND target_id = ?",
                (user_id, target_id),
            )
        else:
            row = self._fetchone(
                "SELECT 1 FROM blocks "
                "WHERE tenant_id = ? AND user_id = ? AND target_id = ?",
                (tenant_id, user_id, target_id),
            )
        return row is not None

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
        return [dict(row) for row in self._fetchall(sql, params)]

    # ------------------------------------------------------------- idempotency
    def get_idempotency(self, key: str) -> Optional[Dict[str, Any]]:
        row = self._fetchone("SELECT * FROM idempotency_keys WHERE key = ?", (key,))
        if row is None:
            return None
        expires_at = row["expires_at"]
        if expires_at is not None and float(expires_at) < time.time():
            self._execute("DELETE FROM idempotency_keys WHERE key = ?", (key,))
            return None
        keys = row.keys()
        headers_raw = row["response_headers"] if "response_headers" in keys else None
        try:
            headers = json.loads(headers_raw) if headers_raw else {}
        except (TypeError, ValueError):
            headers = {}
        status_code = row["status_code"] if "status_code" in keys else None
        return {
            "key": row["key"],
            "method": row["method"],
            "path": row["path"],
            "status": int(row["status"]),
            "response": json.loads(row["response"]),
            "body_hash": row["body_hash"] or "",
            "created_at": row["created_at"],
            "expires_at": expires_at,
            # #235 lifecycle; a v8 row read with apply_migrations=False has no
            # such columns and stays usable through the status fallback.
            "state": (row["state"] if "state" in keys else None) or "completed",
            "status_code": None if status_code is None else int(status_code),
            "response_headers": headers,
            "owner": row["owner"] if "owner" in keys else None,
            "lease_expires_at": (
                row["lease_expires_at"] if "lease_expires_at" in keys else None
            ),
            "completed_at": row["completed_at"] if "completed_at" in keys else None,
        }

    def begin_idempotency(
        self,
        key: str,
        method: str,
        path: str,
        body_hash: str,
        *,
        ttl: float,
        lease: float,
        owner: str,
    ) -> Dict[str, Any]:
        """Reserve ``key`` with one conditional insert, then classify (#235)."""

        now = time.time()
        lease_expires_at = now + float(lease)
        params = (
            key,
            method,
            path,
            now,
            body_hash,
            now + float(ttl),
            owner,
            lease_expires_at,
        )
        for _ in range(3):
            inserted = self._execute_count(
                "INSERT INTO idempotency_keys "
                "(key, method, path, status, response, created_at, body_hash, "
                "expires_at, state, owner, lease_expires_at) "
                "VALUES (?, ?, ?, 0, '{}', ?, ?, ?, 'in_flight', ?, ?) "
                "ON CONFLICT (key) DO NOTHING",
                params,
            )
            if inserted:
                return {"outcome": "owner", "owner": owner}
            row = self.get_idempotency(key)
            if row is None:
                # Deleted between the insert and the read: try the insert again.
                continue
            if row["method"] != method:
                return {"outcome": "method_conflict"}
            if row["path"] != path:
                return {"outcome": "path_conflict"}
            cached_hash = row.get("body_hash") or ""
            if cached_hash and cached_hash != body_hash:
                return {"outcome": "body_conflict"}
            if row["state"] == "in_flight":
                current_lease = float(row.get("lease_expires_at") or 0)
                if current_lease > now:
                    return {"outcome": "in_flight", "retry_after": current_lease - now}
                claimed = self._take_over_idempotency(key, owner, lease_expires_at)
                if claimed["outcome"] != "in_flight":
                    return claimed
                continue
            if row["state"] == "failed":
                # #235 review F1: a 5xx is transient — retry it instead of
                # replaying it as the final answer for the key.
                if self._retry_failed_idempotency(
                    key, owner, now, lease_expires_at, float(ttl)
                ):
                    return {"outcome": "owner", "owner": owner}
                continue
            return {"outcome": "replay", "row": row}
        # The key kept changing under us; fail safe and let the caller retry.
        return {"outcome": "in_flight", "retry_after": float(lease)}

    def _take_over_idempotency(
        self, key: str, owner: str, lease_expires_at: float
    ) -> Dict[str, Any]:
        """Claim a reservation whose owner stopped before finalising it."""

        claimed = self._execute_count(
            "UPDATE idempotency_keys SET owner = ?, lease_expires_at = ? "
            "WHERE key = ? AND state = 'in_flight' AND lease_expires_at <= ?",
            (owner, lease_expires_at, key, time.time()),
        )
        if claimed:
            return {"outcome": "owner", "owner": owner}
        row = self.get_idempotency(key)
        if row is None:
            return {
                "outcome": "in_flight",
                "retry_after": max(0.0, lease_expires_at - time.time()),
            }
        # #235 review F2: losing the race means another request holds the row;
        # it is still in flight, not a replayable answer (a replay here would
        # carry status 0, which is not a valid HTTP status).
        if row["state"] == "in_flight":
            held_until = float(row.get("lease_expires_at") or 0)
            return {
                "outcome": "in_flight",
                "retry_after": max(0.0, held_until - time.time()),
            }
        return {"outcome": "replay", "row": row}

    def _retry_failed_idempotency(
        self,
        key: str,
        owner: str,
        now: float,
        lease_expires_at: float,
        ttl: float,
    ) -> bool:
        """Re-claim a row left ``failed`` by a 5xx so the retry re-runs (#235)."""

        claimed = self._execute_count(
            "UPDATE idempotency_keys SET state = 'in_flight', status = 0, "
            "status_code = NULL, response = '{}', response_headers = '{}', "
            "owner = ?, lease_expires_at = ?, completed_at = NULL, expires_at = ? "
            "WHERE key = ? AND state = 'failed'",
            (owner, lease_expires_at, now + float(ttl), key),
        )
        return claimed > 0

    def finish_idempotency(
        self,
        key: str,
        owner: str,
        status: int,
        response: Dict[str, Any],
        headers: Dict[str, str],
        *,
        ttl: float,
    ) -> bool:
        now = time.time()
        finished = self._execute_count(
            "UPDATE idempotency_keys SET state = ?, status = ?, status_code = ?, "
            "response = ?, response_headers = ?, completed_at = ?, expires_at = ? "
            "WHERE key = ? AND state = 'in_flight' AND owner = ?",
            (
                "completed" if int(status) < 500 else "failed",
                int(status),
                int(status),
                json.dumps(response, ensure_ascii=False),
                json.dumps(headers, ensure_ascii=False),
                now,
                now + float(ttl),
                key,
                owner,
            ),
        )
        return finished > 0

    def prune_idempotency(self, before: float) -> int:
        """Drop completed rows older than ``before``; in-flight rows stay."""

        return self._execute_count(
            "DELETE FROM idempotency_keys "
            "WHERE completed_at IS NOT NULL AND completed_at < ?",
            (float(before),),
        )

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
        # #235 review F3: the legacy cache writer must not reset the lifecycle
        # fields of a reservation, so it inserts a completed row and only
        # updates rows that are not in flight.
        self._execute(
            "INSERT INTO idempotency_keys "
            "(key, method, path, status, response, created_at, body_hash, "
            "expires_at, state, status_code, response_headers, completed_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'completed', ?, '{}', ?) "
            "ON CONFLICT (key) DO UPDATE SET "
            "method = excluded.method, path = excluded.path, "
            "status = excluded.status, response = excluded.response, "
            "created_at = excluded.created_at, body_hash = excluded.body_hash, "
            "expires_at = excluded.expires_at, status_code = excluded.status_code, "
            "response_headers = '{}', completed_at = excluded.completed_at "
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

    # ------------------------------------------------------------------- jobs
    @staticmethod
    def _job_from_row(row: Any) -> Dict[str, Any]:
        return {
            "id": row["id"],
            "tenant_id": row["tenant_id"],
            "type": row["type"],
            "payload": json.loads(row["payload"] or "{}"),
            "status": row["status"],
            "attempts": int(row["attempts"]),
            "max_attempts": int(row["max_attempts"]),
            "available_at": row["available_at"],
            "locked_at": row["locked_at"],
            "error": row["error"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "priority": int(row["priority"] or 0),
            "dead_at": row["dead_at"],
            "last_error": row["last_error"],
            "attempt_errors": json.loads(row["attempt_errors"] or "[]"),
        }

    def enqueue_job(self, job: Dict[str, Any]) -> Dict[str, Any]:
        value = self._normalize_job(job)
        self._execute(
            "INSERT OR REPLACE INTO jobs "
            "(id, tenant_id, type, payload, status, attempts, max_attempts, "
            "available_at, locked_at, error, created_at, updated_at, "
            "priority, dead_at, last_error, attempt_errors) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            self._job_params(value),
        )
        return value

    def _normalize_job(self, job: Dict[str, Any]) -> Dict[str, Any]:
        now = time.time()
        value = dict(job)
        value.setdefault("id", "job_" + uuid.uuid4().hex[:16])
        value.setdefault("tenant_id", "default")
        value.setdefault("status", "pending")
        value.setdefault("attempts", 0)
        value.setdefault("max_attempts", 3)
        value.setdefault("available_at", now)
        value.setdefault("created_at", now)
        value.setdefault("locked_at", None)
        value.setdefault("error", None)
        value.setdefault("priority", 0)
        value.setdefault("dead_at", None)
        value.setdefault("last_error", None)
        value.setdefault("attempt_errors", [])
        value["updated_at"] = now
        return value

    def _job_params(self, value: Dict[str, Any]) -> tuple:
        return (
            value["id"],
            value["tenant_id"],
            value["type"],
            json.dumps(value.get("payload", {}), ensure_ascii=False),
            value["status"],
            int(value["attempts"]),
            int(value["max_attempts"]),
            float(value["available_at"]),
            value["locked_at"],
            value["error"],
            float(value["created_at"]),
            float(value["updated_at"]),
            int(value["priority"]),
            value["dead_at"],
            value["last_error"],
            json.dumps(list(value["attempt_errors"] or []), ensure_ascii=False),
        )

    def claim_job(
        self,
        now: float,
        lease: float = 300,
        skip_tenants: Sequence[str] = (),
    ) -> Optional[Dict[str, Any]]:
        # Tenants are skipped in the query, before the LIMIT: filtering the
        # winner out afterwards would have skipped the job and returned
        # nothing while other tenants' work sat in the same batch (#58).
        skipped = [str(tenant) for tenant in skip_tenants]
        filter_sql = ""
        if skipped:
            # COALESCE(NULLIF(...)) because the worker treats a missing or empty
            # tenant as "default" while a row can still carry "": without this
            # the empty-tenant backlog is never matched by the skip and the
            # rotation is bypassed for it (#58 review, F2). ``jobs.`` is
            # qualified because DRR joins ``queue_tenants``, which has a
            # ``tenant_id`` column too.
            filter_sql = (
                " AND COALESCE(NULLIF(jobs.tenant_id, ''), 'default') NOT IN ("
                + ", ".join("?" for _ in skipped)
                + ")"
            )
        # aging_sql_params binds `available_at <= ?` too (its first element is
        # `now`), so the tenant placeholders go between that and the three
        # aging ones; appending them at the end shifts every binding.
        aging = aging_sql_params(now)
        parameters = (aging[0], *skipped, *aging[1:])
        drr = self._drr_enabled()
        table = "jobs LEFT JOIN queue_tenants ON queue_tenants.tenant_id = " \
            "COALESCE(NULLIF(jobs.tenant_id, ''), 'default')" if drr else "jobs"
        deficit_sql = (
            " + COALESCE(queue_tenants.deficit, 0.0)" if drr else ""
        )
        with self._lock:
            row = self._fetchone(
                "SELECT jobs.* FROM " + table + " WHERE jobs.status = 'pending' "
                "AND jobs.available_at <= ?" + filter_sql + " "
                "ORDER BY (jobs.priority + MIN(?, MAX(0.0, (? - "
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
                    "VALUES (?, -1.0, ?) ON CONFLICT(tenant_id) DO UPDATE SET "
                    "deficit = queue_tenants.deficit - 1.0, "
                    "updated_at = excluded.updated_at",
                    (tenant, now),
                )
            updated = self._fetchone(
                "SELECT * FROM jobs WHERE id = ?", (row["id"],)
            )
            return self._job_from_row(updated) if updated else None

    def _drr_enabled(self) -> bool:
        """Whether this database can order by tenant deficits yet.

        The probe costs one ``schema_migrations`` read and is cached: a
        database opened before v17 must not join a table it does not have, and
        a test that migrates after opening is the reason the cache is per
        instance rather than per module.
        """

        if not QUEUE_DRR:
            return False
        if self._drr_ready is None:
            self._drr_ready = self.schema_version() >= 17
        return self._drr_ready

    def credit_queue_tenants(self, now: float, amount: float = 1.0) -> int:
        """Add one rotation's credit to every tenant with pending work.

        Two statements because a tenant that has never claimed has no row yet:
        the insert creates it at 0, the update raises existing rows toward 0
        and never above it. Deficits are a debt, not a bank.
        """

        if not self._drr_enabled():
            return 0
        with self._lock:
            self._execute(
                "INSERT INTO queue_tenants (tenant_id, deficit, updated_at) "
                "SELECT COALESCE(NULLIF(tenant_id, ''), 'default'), 0.0, ? "
                "FROM jobs WHERE status = 'pending' GROUP BY 1 "
                "ON CONFLICT(tenant_id) DO NOTHING",
                (now,),
            )
            credited = self._execute_count(
                "UPDATE queue_tenants SET "
                "deficit = MIN(0.0, deficit + ?), updated_at = ? "
                "WHERE tenant_id IN (SELECT COALESCE(NULLIF(tenant_id, ''), "
                "'default') FROM jobs WHERE status = 'pending')",
                (float(amount), now),
            )
            # A tenant with nothing pending keeps no balance: a stale -1 would
            # be charged against work it queues next week, and the table would
            # grow one dead row per tenant that ever ran a job.
            self._execute(
                "DELETE FROM queue_tenants WHERE tenant_id NOT IN "
                "(SELECT COALESCE(NULLIF(tenant_id, ''), 'default') FROM jobs "
                "WHERE status = 'pending')"
            )
            return credited

    def complete_job(self, job_id: str) -> None:
        self._execute(
            "UPDATE jobs SET status = 'done', locked_at = NULL, updated_at = ? "
            "WHERE id = ?",
            (time.time(), job_id),
        )

    def fail_job(self, job_id: str, error: str, retry_at: float) -> None:
        with self._lock:
            row = self._fetchone(
                "SELECT * FROM jobs WHERE id = ?", (job_id,)
            )
            if row is None:
                return
            now = time.time()
            history = json.loads(row["attempt_errors"] or "[]")
            history.append(
                {"attempt": int(row["attempts"] or 0), "at": now, "error": error}
            )
            encoded = json.dumps(history, ensure_ascii=False)
            if int(row["attempts"]) >= int(row["max_attempts"]):
                self._execute(
                    "UPDATE jobs SET status = 'dead', error = ?, last_error = ?, "
                    "dead_at = ?, attempt_errors = ?, locked_at = NULL, "
                    "updated_at = ? WHERE id = ?",
                    (error, error, now, encoded, now, job_id),
                )
            else:
                self._execute(
                    "UPDATE jobs SET status = 'pending', error = ?, last_error = ?, "
                    "attempt_errors = ?, available_at = ?, dead_at = NULL, "
                    "locked_at = NULL, updated_at = ? WHERE id = ?",
                    (error, error, encoded, retry_at, now, job_id),
                )

    def recover_stale_jobs(self, now: float, lease: float = 300) -> int:
        cutoff = now - lease
        with self._lock:
            row = self._fetchone(
                "SELECT COUNT(*) AS n FROM jobs WHERE status = 'running' "
                "AND (locked_at IS NULL OR locked_at < ?)",
                (cutoff,),
            )
            self._execute(
                "UPDATE jobs SET status = 'pending', locked_at = NULL, "
                "updated_at = ? WHERE status = 'running' "
                "AND (locked_at IS NULL OR locked_at < ?)",
                (now, cutoff),
            )
            return int(row["n"] or 0) if row else 0

    def replay_dead_jobs(
        self,
        tenant_id: Optional[str] = None,
        limit: int = 50,
        now: Optional[float] = None,
    ) -> int:
        if limit <= 0:
            return 0
        now = time.time() if now is None else float(now)
        with self._lock:
            # ``CAST(? AS TEXT)`` rather than a bare ``? IS NULL``: Postgres
            # cannot infer the type of an untyped NULL parameter, and CAST is
            # spelled the same way on both engines.
            return self._execute_count(
                "UPDATE jobs SET status = 'pending', attempts = 0, "
                "dead_at = NULL, locked_at = NULL, available_at = ?, "
                "updated_at = ? WHERE id IN ("
                "SELECT id FROM jobs WHERE status = 'dead' "
                "AND (CAST(? AS TEXT) IS NULL OR tenant_id = CAST(? AS TEXT)) "
                "ORDER BY dead_at ASC, id ASC LIMIT ?)",
                (now, now, tenant_id, tenant_id, int(limit)),
            )

    def job_stats(self, tenant_id: Optional[str] = None) -> Dict[str, int]:
        # The filter is part of every query rather than applied afterwards, so
        # `--tenant` narrows each number including the dead-letter count, and
        # a filtered read never counts another tenant's rows (#58).
        parameters: List[Any] = []
        filtered = ""
        if tenant_id is not None:
            filtered = " WHERE tenant_id = ?"
            parameters.append(tenant_id)
        stats = {
            row["status"]: int(row["n"])
            for row in self._fetchall(
                "SELECT status, COUNT(*) AS n FROM jobs" + filtered
                + " GROUP BY status",
                tuple(parameters),
            )
        }
        # Pending depth per priority and per tenant, matching the in-memory
        # adapter key for key (#58).
        for row in self._fetchall(
            "SELECT priority, COUNT(*) AS n FROM jobs "
            "WHERE status = 'pending'"
            + (" AND tenant_id = ?" if tenant_id is not None else "")
            + " GROUP BY priority",
            tuple(parameters),
        ):
            stats[f"priority:{int(row['priority'] or 0)}"] = int(row["n"])
        for row in self._fetchall(
            "SELECT tenant_id, COUNT(*) AS n FROM jobs "
            "WHERE status = 'pending'"
            + (" AND tenant_id = ?" if tenant_id is not None else "")
            + " GROUP BY tenant_id",
            tuple(parameters),
        ):
            stats[f"tenant:{row['tenant_id']}"] = int(row["n"])
        return stats

    def job_aging(
        self, tenant_id: Optional[str] = None
    ) -> Dict[str, Any]:
        # Timestamps rather than ages: an age computed here would freeze at
        # query time and could only be tested by sleeping. The caller decides
        # what "now" is, so a test can move the clock instead (#58).
        parameters: List[Any] = []
        where = "status = 'pending'"
        if tenant_id is not None:
            where += " AND tenant_id = ?"
            parameters.append(tenant_id)
        rows = self._fetchall(
            "SELECT priority, MIN(created_at) AS oldest, COUNT(*) AS n "
            f"FROM jobs WHERE {where} GROUP BY priority",
            tuple(parameters),
        )
        # MIN() comes back as Decimal on Postgres and as float on SQLite; the
        # contract is a float on every adapter, so normalise here rather than
        # at each call site.
        by_priority = {
            str(int(row["priority"] or 0)): float(row["oldest"]) for row in rows
        }
        pending = sum(int(row["n"]) for row in rows)
        return {
            "oldest_pending": min(by_priority.values()) if by_priority else None,
            "by_priority": by_priority,
            "pending_total": pending,
        }

    def list_jobs(
        self,
        limit: int = 50,
        status: Optional[str] = None,
        tenant_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        if limit <= 0:
            return []
        # The tenant is part of the query, so LIMIT applies to that tenant's
        # rows: filtering after the LIMIT let another tenant's dead letters
        # fill the page and hid this tenant's rows from it (#369).
        conditions = []
        parameters: List[Any] = []
        if status is not None:
            conditions.append("status = ?")
            parameters.append(status)
        if tenant_id is not None:
            conditions.append("tenant_id = ?")
            parameters.append(tenant_id)
        where = (" WHERE " + " AND ".join(conditions)) if conditions else ""
        rows = self._fetchall(
            f"SELECT * FROM jobs{where} ORDER BY created_at DESC, id DESC LIMIT ?",
            (*parameters, int(limit)),
        )
        return [self._job_from_row(row) for row in rows]

    def get_job(
        self, job_id: str, tenant_id: Optional[str] = None
    ) -> Optional[Dict[str, Any]]:
        row = self._fetchone(
            "SELECT * FROM jobs WHERE id = ?", (str(job_id),)
        )
        if row is None:
            return None
        job = self._job_from_row(row)
        if tenant_id is not None and job.get("tenant_id") != tenant_id:
            return None
        return job

    def update_job_payload(self, job_id: str, payload: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        with self._lock:
            if self._fetchone(
                "SELECT id FROM jobs WHERE id = ?", (str(job_id),)
            ) is None:
                return None
            self._execute(
                "UPDATE jobs SET payload = ?, updated_at = ? WHERE id = ?",
                (json.dumps(payload, ensure_ascii=False), time.time(), str(job_id)),
            )
            return self.get_job(str(job_id))

    def patch_job_payload(self, job_id: str, patch: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        if not patch:
            return self.get_job(str(job_id))
        # One json_set statement per write: a concurrent abort and a stage
        # transition both merge into the stored object, so neither clobbers
        # the other's key (#871).
        pairs = []
        params: List[Any] = []
        for key, value in patch.items():
            pairs.append("?, json(?)")
            params.extend((f'$."{str(key).replace(chr(34), "")}"',
                           json.dumps(value, ensure_ascii=False)))
        with self._lock:
            changed = self._execute_count(
                "UPDATE jobs SET payload = json_set(payload, "
                + ", ".join(pairs) + "), updated_at = ? WHERE id = ?",
                (*params, time.time(), str(job_id)),
            )
        return self.get_job(str(job_id)) if changed else None

    def renew_job_lease(self, job_id: str, now: Optional[float] = None) -> bool:
        stamp = time.time() if now is None else float(now)
        with self._lock:
            return self._execute_count(
                "UPDATE jobs SET locked_at = ?, updated_at = ? "
                "WHERE id = ? AND status = 'running'",
                (stamp, stamp, str(job_id)),
            ) > 0

    def retire_dead_job(
        self,
        job_id: str,
        replacement: Dict[str, Any],
        tenant_id: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        # The status test is the write, not a read before it: the UPDATE only
        # matches a row that is still ``dead`` in this tenant, so whichever
        # transaction commits second sees rowcount 0 and writes no successor.
        with self._lock:
            retired = self._execute_count(
                "UPDATE jobs SET status = 'done', locked_at = NULL, updated_at = ? "
                "WHERE id = ? AND status = 'dead' "
                "AND (CAST(? AS TEXT) IS NULL OR tenant_id = CAST(? AS TEXT))",
                (time.time(), str(job_id), tenant_id, tenant_id),
            )
            if retired == 0:
                return None
            # ``enqueue_job`` rather than an inline INSERT: the Postgres adapter
            # overrides it with its own dialect, and only the winner of the
            # UPDATE above reaches this line.
            return self.enqueue_job(replacement)

    # --------------------------------------------------------------- leases
    def acquire_lease(
        self,
        name: str,
        owner: str,
        ttl_seconds: float,
        now: Optional[float] = None,
    ) -> bool:
        # One statement decides the winner (#508 review F1). A read followed by
        # an unconditional write lets two processes both read "expired" and both
        # report a win -- and on Postgres the pair would even read and write on
        # different pooled connections, so the adapter lock hides nothing. The
        # upsert's WHERE *is* the test: absent inserts, expired takes over, our
        # own renews, a live other owner changes no row and rowcount 0 says so.
        stamp = time.time() if now is None else now
        acquired = self._execute_count(
            "INSERT INTO leases (name, owner, expires_at) VALUES (?, ?, ?) "
            "ON CONFLICT(name) DO UPDATE SET owner = excluded.owner, "
            "expires_at = excluded.expires_at "
            "WHERE leases.expires_at <= ? OR leases.owner = excluded.owner",
            (name, owner, stamp + float(ttl_seconds), stamp),
        )
        return acquired > 0

    def release_lease(
        self, name: str, owner: str, now: Optional[float] = None
    ) -> bool:
        stamp = time.time() if now is None else now
        with self._lock:
            released = self._execute_count(
                "DELETE FROM leases WHERE name = ? AND owner = ? "
                "AND expires_at > ?",
                (name, owner, stamp),
            )
        return released > 0

    def lease_holder(
        self, name: str, now: Optional[float] = None
    ) -> Optional[str]:
        stamp = time.time() if now is None else now
        row = self._fetchone(
            "SELECT owner FROM leases WHERE name = ? AND expires_at > ?",
            (name, stamp),
        )
        return None if row is None else str(row["owner"])

    # --------------------------------------------------------------- webhooks
    def record_webhook_event(
        self,
        provider: str,
        event_id: str,
        tenant_id: str,
        event_type: str,
        payload: Dict[str, Any],
    ) -> bool:
        now = time.time()
        with self._lock:
            cursor = self._sqlite_run(
                "INSERT INTO webhook_events "
                "(id, provider, event_id, tenant_id, type, payload, status, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(provider, event_id) DO NOTHING",
                (
                    "wh_" + uuid.uuid4().hex[:16],
                    provider,
                    event_id,
                    tenant_id,
                    event_type,
                    json.dumps(payload, ensure_ascii=False),
                    "processed",
                    now,
                ),
            )
            return cursor.rowcount > 0

    def list_webhook_events(
        self, limit: int = 50, tenant_id: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        if limit <= 0:
            return []
        if tenant_id is None:
            rows = self._fetchall(
                "SELECT * FROM webhook_events ORDER BY created_at DESC, id DESC LIMIT ?",
                (int(limit),),
            )
        else:
            rows = self._fetchall(
                "SELECT * FROM webhook_events WHERE tenant_id = ? "
                "ORDER BY created_at DESC, id DESC LIMIT ?",
                (tenant_id, int(limit)),
            )
        return [
            {
                "id": row["id"],
                "provider": row["provider"],
                "event_id": row["event_id"],
                "tenant_id": row["tenant_id"],
                "type": row["type"],
                "payload": json.loads(row["payload"] or "{}"),
                "status": row["status"],
                "created_at": row["created_at"],
            }
            for row in rows
        ]

    # ------------------------------------------------------- outbound webhooks
    def save_webhook_endpoint(
        self, endpoint: Dict[str, Any]
    ) -> Dict[str, Any]:
        endpoint_id = endpoint.get("id")
        existing = self.get_webhook_endpoint(endpoint_id) if endpoint_id else None
        if endpoint_id is None:
            endpoint_id = "whe_" + uuid.uuid4().hex[:16]
        url = _validate_webhook_url(
            endpoint.get("url", existing.get("url") if existing else "")
        )
        secret = endpoint.get("secret", existing.get("secret") if existing else None)
        if not secret:
            raise BadRequest("webhook endpoint needs a signing secret")
        events = _normalize_webhook_events(
            endpoint.get("events", existing.get("events") if existing else None)
        )
        value = {
            "id": endpoint_id,
            "tenant_id": endpoint.get(
                "tenant_id",
                existing.get("tenant_id", "default") if existing else "default",
            ),
            "url": url,
            "secret_hash": hashlib.sha256(secret.encode("utf-8")).hexdigest(),
            "secret": secret,
            "events": events,
            "active": bool(
                endpoint.get(
                    "active", existing.get("active", True) if existing else True
                )
            ),
            "created_at": float(
                existing.get("created_at", time.time())
                if existing
                else endpoint.get("created_at", time.time())
            ),
        }
        self._execute(
            "INSERT INTO webhook_endpoints "
            "(id, tenant_id, url, secret_hash, secret, events, active, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?) "
            "ON CONFLICT(id) DO UPDATE SET tenant_id = excluded.tenant_id, "
            "url = excluded.url, secret_hash = excluded.secret_hash, "
            "secret = excluded.secret, events = excluded.events, "
            "active = excluded.active",
            (
                value["id"],
                value["tenant_id"],
                value["url"],
                value["secret_hash"],
                value["secret"],
                json.dumps(value["events"], ensure_ascii=False),
                1 if value["active"] else 0,
                value["created_at"],
            ),
        )
        return _public_webhook_endpoint(value)

    def get_webhook_endpoint(self, endpoint_id: str) -> Optional[Dict[str, Any]]:
        row = self._fetchone(
            "SELECT * FROM webhook_endpoints WHERE id = ?", (endpoint_id,)
        )
        return _webhook_endpoint_from_row(row, include_secret=True) if row else None

    def list_webhook_endpoints(
        self,
        tenant_id: Optional[str] = None,
        active: Optional[bool] = None,
        limit: int = 100,
    ) -> List[Dict[str, Any]]:
        if limit <= 0:
            return []
        clauses: List[str] = []
        params: List[Any] = []
        if tenant_id is not None:
            clauses.append("tenant_id = ?")
            params.append(tenant_id)
        if active is not None:
            clauses.append("active = ?")
            params.append(1 if active else 0)
        where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        rows = self._fetchall(
            "SELECT * FROM webhook_endpoints"
            + where
            + " ORDER BY created_at ASC, id ASC LIMIT ?",
            (*params, int(limit)),
        )
        return [
            _webhook_endpoint_from_row(row, include_secret=False) for row in rows
        ]

    def create_webhook_delivery(
        self, delivery: Dict[str, Any]
    ) -> Dict[str, Any]:
        endpoint_id = delivery.get("endpoint_id")
        event_id = delivery.get("event_id")
        if not endpoint_id or not event_id:
            raise BadRequest("webhook delivery needs an endpoint and an event")
        key = delivery.get("idempotency_key") or delivery_key(endpoint_id, event_id)
        existing = self._fetchone(
            "SELECT * FROM webhook_deliveries WHERE idempotency_key = ?", (key,)
        )
        if existing is not None:
            return _webhook_delivery_from_row(existing)
        created_at = float(delivery.get("created_at", time.time()))
        value = {
            "id": delivery.get("id") or ("whd_" + key[:24]),
            "endpoint_id": endpoint_id,
            "event_id": event_id,
            "idempotency_key": key,
            "attempt": int(delivery.get("attempt", 0)),
            "status": _webhook_delivery_status(delivery.get("status", "pending")),
            "response_code": delivery.get("response_code"),
            "response_snippet": str(delivery.get("response_snippet") or ""),
            "next_attempt_at": delivery.get("next_attempt_at", created_at),
            "created_at": created_at,
            "delivered_at": delivery.get("delivered_at"),
            "replay_count": int(delivery.get("replay_count", 0)),
        }
        self._execute(
            "INSERT INTO webhook_deliveries "
            "(id, endpoint_id, event_id, idempotency_key, attempt, status, "
            "response_code, response_snippet, next_attempt_at, created_at, "
            "delivered_at, replay_count) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
            "ON CONFLICT(idempotency_key) DO NOTHING",
            (
                value["id"],
                value["endpoint_id"],
                value["event_id"],
                value["idempotency_key"],
                value["attempt"],
                value["status"],
                value["response_code"],
                value["response_snippet"],
                value["next_attempt_at"],
                value["created_at"],
                value["delivered_at"],
                value["replay_count"],
            ),
        )
        row = self._fetchone(
            "SELECT * FROM webhook_deliveries WHERE idempotency_key = ?", (key,)
        )
        if row is None:
            raise BadRequest("could not store webhook delivery")
        return _webhook_delivery_from_row(row)

    def get_webhook_delivery(self, delivery_id: str) -> Optional[Dict[str, Any]]:
        row = self._fetchone(
            "SELECT * FROM webhook_deliveries WHERE id = ?", (delivery_id,)
        )
        return _webhook_delivery_from_row(row) if row else None

    def list_webhook_deliveries(
        self,
        tenant_id: Optional[str] = None,
        status: Optional[str] = None,
        endpoint_id: Optional[str] = None,
        since: Optional[float] = None,
        limit: int = 100,
    ) -> List[Dict[str, Any]]:
        if limit <= 0:
            return []
        clauses: List[str] = []
        params: List[Any] = []
        if tenant_id is not None:
            clauses.append("e.tenant_id = ?")
            params.append(tenant_id)
        if status is not None:
            clauses.append("d.status = ?")
            params.append(status)
        if endpoint_id is not None:
            clauses.append("d.endpoint_id = ?")
            params.append(endpoint_id)
        if since is not None:
            clauses.append("d.created_at >= ?")
            params.append(float(since))
        where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        rows = self._fetchall(
            "SELECT d.* FROM webhook_deliveries d "
            "JOIN webhook_endpoints e ON e.id = d.endpoint_id"
            + where
            + " ORDER BY d.created_at ASC, d.id ASC LIMIT ?",
            (*params, int(limit)),
        )
        return [_webhook_delivery_from_row(row) for row in rows]

    def update_webhook_delivery(
        self, delivery_id: str, **fields: Any
    ) -> Dict[str, Any]:
        allowed = {
            "attempt",
            "status",
            "response_code",
            "response_snippet",
            "next_attempt_at",
            "delivered_at",
            "replay_count",
        }
        unknown = set(fields) - allowed
        if unknown:
            raise BadRequest(f"unknown webhook delivery fields: {sorted(unknown)}")
        if self.get_webhook_delivery(delivery_id) is None:
            raise BadRequest(f"webhook delivery {delivery_id} not found")
        if "status" in fields:
            _webhook_delivery_status(fields["status"])
        if not fields:
            return self.get_webhook_delivery(delivery_id)  # type: ignore[return-value]
        assignments = ", ".join(f"{name} = ?" for name in fields)
        self._execute(
            f"UPDATE webhook_deliveries SET {assignments} WHERE id = ?",
            (*fields.values(), delivery_id),
        )
        return self.get_webhook_delivery(delivery_id)  # type: ignore[return-value]

    # ------------------------------------------------------------------- meta
    def stats(self) -> Dict[str, int]:
        def count(table: str) -> int:
            row = self._fetchone(f"SELECT COUNT(*) AS n FROM {table}")
            return int(row["n"]) if row else 0

        return {
            "characters": count("characters"),
            "conversations": count("conversations"),
            "messages": count("messages"),
            "memories": count("memories"),
            "events": count("events"),
        }

    def list_data_tenants(self) -> List[str]:
        rows = self._fetchall(
            "SELECT tenant_id FROM ("
            " SELECT tenant_id FROM characters"
            " UNION SELECT tenant_id FROM conversations"
            " UNION SELECT c.tenant_id AS tenant_id FROM memories m"
            " JOIN characters c ON c.id = m.character_id"
            ") WHERE tenant_id IS NOT NULL AND tenant_id <> ''"
            " ORDER BY tenant_id"
        )
        return [str(row["tenant_id"]) for row in rows]

    def _hard_delete_scoped(
        self,
        user_id: str,
        scopes: Sequence[str],
        marker: Optional[Dict[str, Any]],
    ) -> Dict[str, int]:
        """Erase only the subject's relics in ``scopes``, atomically (#466)."""

        erased: Dict[str, int] = {}
        placeholders = ", ".join("?" for _ in scopes)
        with self._lock:
            try:
                memory_ids = [
                    row["id"]
                    for row in self._connection.execute(
                        "SELECT id FROM memories WHERE "
                        "json_extract(meta, '$.user_id') = ? "
                        f"AND scope IN ({placeholders})",
                        (user_id, *scopes),
                    )
                ]
                if memory_ids:
                    id_placeholders = ", ".join("?" for _ in memory_ids)
                    cursor = self._connection.execute(
                        "DELETE FROM memory_shares WHERE memory_id IN "
                        f"({id_placeholders})",
                        tuple(memory_ids),
                    )
                    erased["shares"] = max(0, cursor.rowcount)
                    cursor = self._connection.execute(
                        "DELETE FROM memory_embeddings WHERE memory_id IN "
                        f"({id_placeholders})",
                        tuple(memory_ids),
                    )
                    erased["embeddings"] = max(0, cursor.rowcount)
                    # A decision row stores the relic's raw text; the
                    # whole-subject erase deletes it by memory id and the
                    # scoped erase must not leave the text behind (#466).
                    cursor = self._connection.execute(
                        "DELETE FROM write_decisions WHERE memory_id IN "
                        f"({id_placeholders})",
                        tuple(memory_ids),
                    )
                    erased["write_decisions"] = max(0, cursor.rowcount)
                    cursor = self._connection.execute(
                        "DELETE FROM memories WHERE id IN "
                        f"({id_placeholders})",
                        tuple(memory_ids),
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
                    self._insert_event(marker, erased)
                self._connection.commit()
            except Exception:
                self._connection.rollback()
                raise
        return erased

    def hard_delete_user_data(
        self,
        user_id: str,
        marker: Optional[Dict[str, Any]] = None,
        *,
        scopes: Optional[Sequence[str]] = None,
    ) -> Dict[str, int]:
        """Erase every row belonging to ``user_id``. DSAR only; no tombstones.

        The deletes, the cached-response and outbox sweeps, and the optional
        ``marker`` event share one SQLite transaction: either every table is
        erased and the audit marker lands, or any failure rolls the whole erase
        back. ``marker["payload"]`` gets the per-table ``erased`` counts
        attached before it is stored.

        ``scopes`` narrows the erase to relics in those scopes (#466): only
        memories, their embeddings, the write decisions that quote them and the
        grants pointing at them are removed.
        """

        scopes = normalise_scopes(scopes)
        if scopes is not None:
            return self._hard_delete_scoped(user_id, scopes, marker)

        statements = (
            (
                "approvals",
                "DELETE FROM memory_approvals WHERE user_id = ?",
                (user_id,),
            ),
            (
                "usage",
                "DELETE FROM usage_records WHERE user_id = ? OR conversation_id IN "
                "(SELECT id FROM conversations WHERE user_id = ?)",
                (user_id, user_id),
            ),
            (
                "media_reviews",
                "DELETE FROM media_reviews WHERE asset_id IN "
                "(SELECT id FROM media_assets WHERE user_id = ?)",
                (user_id,),
            ),
            (
                "media_assets",
                "DELETE FROM media_assets WHERE user_id = ?",
                (user_id,),
            ),
            (
                "traces",
                "DELETE FROM turn_traces WHERE user_id = ? OR conversation_id IN "
                "(SELECT id FROM conversations WHERE user_id = ?)",
                (user_id, user_id),
            ),
            (
                "retrievals",
                "DELETE FROM turn_retrievals WHERE user_id = ? OR conversation_id IN "
                "(SELECT id FROM conversations WHERE user_id = ?)",
                (user_id, user_id),
            ),
            (
                "turn_records",
                "DELETE FROM turn_records WHERE user_id = ? OR conversation_id IN "
                "(SELECT id FROM conversations WHERE user_id = ?)",
                (user_id, user_id),
            ),
            (
                "patterns",
                "DELETE FROM memory_patterns WHERE user_id = ?",
                (user_id,),
            ),
            (
                "embeddings",
                "DELETE FROM memory_embeddings WHERE memory_id IN "
                "(SELECT id FROM memories "
                "WHERE json_extract(meta, '$.user_id') = ?)",
                (user_id,),
            ),
            (
                "webhook_deliveries",
                "DELETE FROM webhook_deliveries WHERE event_id IN "
                "(SELECT id FROM events WHERE type != 'dsar.erased' AND "
                + event_owner_predicate("?", "json_extract(payload, '$.user_id')")
                + ")",
                (user_id, user_id),
            ),
            (
                "events",
                "DELETE FROM events WHERE type != 'dsar.erased' AND "
                + event_owner_predicate("?", "json_extract(payload, '$.user_id')"),
                (user_id, user_id),
            ),
            (
                "episode_memories",
                "DELETE FROM episode_memories WHERE episode_id IN "
                "(SELECT id FROM episodes WHERE conversation_id IN "
                "(SELECT id FROM conversations WHERE user_id = ?))",
                (user_id,),
            ),
            (
                "episodes",
                "DELETE FROM episodes WHERE conversation_id IN "
                "(SELECT id FROM conversations WHERE user_id = ?)",
                (user_id,),
            ),
            (
                "write_decisions",
                "DELETE FROM write_decisions WHERE user_id = ? OR "
                "conversation_id IN (SELECT id FROM conversations "
                "WHERE user_id = ?) OR memory_id IN "
                "(SELECT id FROM memories "
                "WHERE json_extract(meta, '$.user_id') = ?)",
                (user_id, user_id, user_id),
            ),
            (
                "messages",
                "DELETE FROM messages WHERE conversation_id IN "
                "(SELECT id FROM conversations WHERE user_id = ?)",
                (user_id,),
            ),
            (
                "stream_frames",
                "DELETE FROM stream_frames WHERE EXISTS ("
                "SELECT 1 FROM conversations c WHERE c.user_id = ? AND "
                "substr(stream_frames.turn_id, 1, length(c.id) + 1) = c.id || ':')",
                (user_id,),
            ),
            (
                "scene_members",
                "DELETE FROM scene_members WHERE scene_id IN "
                "(SELECT id FROM scenes WHERE conversation_id IN "
                "(SELECT id FROM conversations WHERE user_id = ?))",
                (user_id,),
            ),
            (
                "scenes",
                "DELETE FROM scenes WHERE conversation_id IN "
                "(SELECT id FROM conversations WHERE user_id = ?)",
                (user_id,),
            ),
            (
                "conversations",
                "DELETE FROM persona_exposures WHERE conversation_id IN "
                "(SELECT id FROM conversations WHERE user_id = ?)",
                (user_id,),
            ),
            (
                "conversations",
                "DELETE FROM conversations WHERE user_id = ?",
                (user_id,),
            ),
            # #462: a grant is a permission on a relic, never a copy of it, so
            # it is deleted before the relic is: a share left pointing at a
            # deleted memory would be a permission with nothing behind it. Both
            # sides of the grant are the erased person's data - the grants they
            # received and "who else may read my relics" - so a share naming
            # them as grantee or as grantor goes too.
            (
                "shares",
                "DELETE FROM memory_shares WHERE "
                "(grantee_kind = 'user' AND grantee_id = ?) OR granted_by = ? "
                "OR memory_id IN "
                "(SELECT id FROM memories WHERE json_extract(meta, '$.user_id') = ?)",
                (user_id, user_id, user_id),
            ),
            (
                "memories",
                "DELETE FROM memories WHERE json_extract(meta, '$.user_id') = ?",
                (user_id,),
            ),
            (
                "relationships",
                "DELETE FROM relationship_events WHERE user_id = ?",
                (user_id,),
            ),
            (
                "relationships",
                "DELETE FROM relationships WHERE user_id = ?",
                (user_id,),
            ),
            (
                "transactions",
                "DELETE FROM transactions WHERE user_id = ?",
                (user_id,),
            ),
            (
                "moderation",
                "DELETE FROM moderation_logs WHERE reporter_id = ?",
                (user_id,),
            ),
            (
                "blocks",
                "DELETE FROM blocks WHERE user_id = ?",
                (user_id,),
            ),
            (
                "proactive_prefs",
                "DELETE FROM proactive_prefs WHERE user_id = ?",
                (user_id,),
            ),
            (
                "subscriptions",
                "DELETE FROM subscriptions WHERE user_id = ?",
                (user_id,),
            ),
            (
                "proactive",
                "DELETE FROM proactive_outcomes WHERE decision_id IN "
                "(SELECT id FROM proactive_decisions WHERE user_id = ?)",
                (user_id,),
            ),
            (
                "proactive",
                "DELETE FROM proactive_decisions WHERE user_id = ?",
                (user_id,),
            ),
            (
                "proactive",
                "DELETE FROM proactive_events WHERE user_id = ?",
                (user_id,),
            ),
            (
                "proactive_deliveries",
                "DELETE FROM proactive_deliveries WHERE user_id = ?",
                (user_id,),
            ),
            (
                "inbox_items",
                "DELETE FROM inbox_items WHERE user_id = ?",
                (user_id,),
            ),
        )

        erased: Dict[str, int] = {}
        with self._lock:
            try:
                conversation_ids = [
                    row["id"]
                    for row in self._connection.execute(
                        "SELECT id FROM conversations WHERE user_id = ?",
                        (user_id,),
                    )
                ]
                message_ids = [
                    row["id"]
                    for row in self._connection.execute(
                        "SELECT id FROM messages WHERE conversation_id IN "
                        "(SELECT id FROM conversations WHERE user_id = ?)",
                        (user_id,),
                    )
                ]
                for name, sql, params in statements:
                    cursor = self._connection.execute(sql, params)
                    erased[name] = erased.get(name, 0) + max(0, cursor.rowcount)
                entries = []
                for row in self._connection.execute(
                    "SELECT key, response FROM idempotency_keys"
                ):
                    try:
                        response = json.loads(row["response"])
                    except (TypeError, ValueError):
                        # Keep rows that cannot be inspected: erase must never
                        # delete another user's cache because of bad JSON.
                        continue
                    entries.append((row["key"], response))
                keys = _idempotency_keys_for_user(
                    entries, user_id, conversation_ids, message_ids
                )
                for key in keys:
                    self._connection.execute(
                        "DELETE FROM idempotency_keys WHERE key = ?", (key,)
                    )
                erased["idempotency"] = len(keys)
                outbox_ids = []
                has_outbox = self._connection.execute(
                    "SELECT 1 FROM sqlite_master WHERE type = 'table' "
                    "AND name = 'outbox'"
                ).fetchone() is not None
                if has_outbox:
                    for row in self._connection.execute(
                        "SELECT id, payload FROM outbox"
                    ):
                        try:
                            payload = json.loads(row["payload"] or "{}")
                        except (TypeError, ValueError):
                            continue
                        if _json_references_user(
                            payload, user_id, conversation_ids + message_ids
                        ):
                            outbox_ids.append(row["id"])
                    has_offsets = self._connection.execute(
                        "SELECT 1 FROM sqlite_master WHERE type = 'table' "
                        "AND name = 'outbox_consumers'"
                    ).fetchone() is not None
                    for event_id in outbox_ids:
                        self._connection.execute(
                            "DELETE FROM outbox WHERE id = ?", (event_id,)
                        )
                        if has_offsets:
                            self._connection.execute(
                                "DELETE FROM outbox_consumers "
                                "WHERE event_id = ?",
                                (event_id,),
                            )
                erased["outbox"] = len(outbox_ids)
                job_ids = []
                has_jobs = self._connection.execute(
                    "SELECT 1 FROM sqlite_master WHERE type = 'table' "
                    "AND name = 'jobs'"
                ).fetchone() is not None
                if has_jobs:
                    for row in self._connection.execute(
                        "SELECT id, payload FROM jobs"
                    ):
                        try:
                            payload = json.loads(row["payload"] or "{}")
                        except (TypeError, ValueError):
                            # Keep rows that cannot be inspected: erase must
                            # never delete a job on unreadable JSON, exactly
                            # like the outbox sweep above.
                            continue
                        if _json_references_user(
                            payload, user_id, conversation_ids + message_ids
                        ):
                            job_ids.append(row["id"])
                    for job_id in job_ids:
                        self._connection.execute(
                            "DELETE FROM jobs WHERE id = ?", (job_id,)
                        )
                erased["jobs"] = len(job_ids)
                webhook_stub = json.dumps(ERASED_WEBHOOK_PAYLOAD, ensure_ascii=False)
                webhook_erased = 0
                has_webhooks = self._connection.execute(
                    "SELECT 1 FROM sqlite_master WHERE type = 'table' "
                    "AND name = 'webhook_events'"
                ).fetchone() is not None
                if has_webhooks:
                    for row in self._connection.execute(
                        "SELECT id, payload FROM webhook_events"
                    ):
                        try:
                            payload = json.loads(row["payload"] or "{}")
                        except (TypeError, ValueError):
                            # Keep rows that cannot be inspected: erase must
                            # never rewrite a delivery it cannot attribute,
                            # exactly like the outbox sweep above.
                            continue
                        if _json_references_user(
                            payload, user_id, conversation_ids + message_ids
                        ):
                            self._connection.execute(
                                "UPDATE webhook_events SET payload = ? "
                                "WHERE id = ?",
                                (webhook_stub, row["id"]),
                            )
                            webhook_erased += 1
                erased["webhook_events"] = webhook_erased
                # #612: the one table a subject erase cannot reach is still
                # counted, so the marker carries one key per real table.
                # ``lar_state`` is keyed by character and has no user column
                # (``dsar.ERASE_EXEMPTIONS``), so this zero is structural, not a
                # missing count: a non-zero value only becomes possible when a
                # sweep names the characters the erase touched, which is a
                # different path (G3, #120).
                erased["lar_state"] = 0
                if marker is not None:
                    self._insert_event(marker, erased)
                self._connection.commit()
            except Exception:
                self._connection.rollback()
                raise
        return erased

    # -------------------------------------------------------------- embeddings
    def _embedding_tenant(self, memory_id: str) -> Optional[str]:
        """The tenant that owns this id, or ``None`` when no memory is stored."""

        row = self._fetchone("SELECT meta FROM memories WHERE id = ?", (memory_id,))
        if row is None:
            return None
        return _meta_tenant(_meta_object(row["meta"]), self._character_tenant)

    def _reject_embedding_identity(
        self, memory_id: str, model: str, dim: int
    ) -> None:
        """Refuse a dimension that disagrees with this ``(tenant, model)`` row."""

        tenant = self._embedding_tenant(memory_id)
        if tenant is None:
            return
        rows = self._fetchall(
            "SELECT embedding_dim FROM memory_embeddings "
            "WHERE tenant_id = ? AND model = ?",
            (tenant, model),
        )
        for row in rows:
            stored_dim = row["embedding_dim"]
            if stored_dim is None:  # only a manual INSERT can leave it NULL
                continue
            if int(stored_dim) != dim:
                raise EmbeddingDimensionMismatch(
                    model, int(stored_dim), model, dim
                )

    def save_embedding(
        self, memory_id: str, model: str, vector: Sequence[float]
    ) -> None:
        values = [float(value) for value in vector]
        self._reject_embedding_identity(memory_id, model, len(values))
        tenant = self._embedding_tenant(memory_id) or ""
        self._execute(
            "INSERT OR REPLACE INTO memory_embeddings "
            "(tenant_id, memory_id, model, vector, updated_at, "
            "embedding_dim, index_version) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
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

    def get_embeddings(
        self, memory_ids: Sequence[str], model: Optional[str] = None
    ) -> Dict[str, List[float]]:
        result: Dict[str, List[float]] = {}
        ids = list(dict.fromkeys(memory_ids))
        for start in range(0, len(ids), 100):
            chunk = ids[start : start + 100]
            placeholders = ", ".join("?" for _ in chunk)
            clause = f" WHERE memory_id IN ({placeholders})"
            params: List[Any] = list(chunk)
            if model is not None:
                clause += " AND model = ?"
                params.append(model)
            rows = self._fetchall(
                "SELECT memory_id, vector FROM memory_embeddings"
                + clause
                + " ORDER BY updated_at DESC, model",
                tuple(params),
            )
            for row in rows:
                if row["memory_id"] in result:
                    continue  # a newer row for this relic already answered
                try:
                    result[row["memory_id"]] = [
                        float(value) for value in json.loads(row["vector"])
                    ]
                except (ValueError, TypeError):  # pragma: no cover - corrupt row
                    continue
        return result

    def exact_embedding_scan(
        self, tenant_id: str, vector: Sequence[float], k: int, *, model: str,
        ef_search: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        rows = self._fetchall(
            "SELECT e.memory_id AS memory_id, e.vector AS vector "
            "FROM memory_embeddings e "
            "JOIN memories m ON m.id = e.memory_id "
            "WHERE e.tenant_id = ? AND e.model = ?",
            (str(tenant_id), model),
        )
        parsed = []
        for row in rows:
            try:
                values = [
                    float(value) for value in json.loads(row["vector"] or "[]")
                ]
            except (TypeError, ValueError):  # pragma: no cover - corrupt row
                # A row that cannot be read is not a vector: it must not be
                # silently ranked as zero similarity, or a broken write would
                # outrank nothing and nobody would notice.
                continue
            parsed.append((row["memory_id"], values))
        return rank_embedding_rows(parsed, vector, k)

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
        """SQLite keeps the exact scan; only Postgres with pgvector has an ANN."""

        return {
            "mode": "json",
            "kind": str(kind).lower(),
            "dimension": int(dimension),
            "tenant_id": None if tenant_id is None else str(tenant_id),
            "index": None,
            "created": False,
            "rebuilt": False,
            "reason": "exact scan; no ANN index",
        }

    def drop_embedding_index(
        self, index_name: str, *, concurrent: bool = True
    ) -> bool:
        return False

    def delete_embeddings(self, memory_ids: Sequence[str]) -> None:
        ids = list(dict.fromkeys(memory_ids))
        for start in range(0, len(ids), 100):
            chunk = ids[start : start + 100]
            placeholders = ", ".join("?" for _ in chunk)
            self._execute(
                f"DELETE FROM memory_embeddings WHERE memory_id IN ({placeholders})",
                tuple(chunk),
            )

    # ------------------------------------------------------------------- lore
    def _write_lore_rows(
        self, character_id: str, rows: Sequence[Dict[str, Any]]
    ) -> None:
        self._execute(LORE_DELETE_SQL, (character_id,))
        for row in rows:
            embedding = row["embedding"]
            self._execute(
                LORE_INSERT_SQL,
                (
                    row["id"],
                    row["character_id"],
                    json.dumps(row["keys"], ensure_ascii=False),
                    json.dumps(row["secondary_keys"], ensure_ascii=False),
                    row["content"],
                    row["priority"],
                    row["position"],
                    row["recursive"],
                    row["enabled"],
                    (
                        None
                        if embedding is None
                        else json.dumps(embedding, ensure_ascii=False)
                    ),
                    row["ordinal"],
                    row["created_at"],
                ),
            )

    def save_lore_entries(
        self, character_id: str, entries: Sequence[Dict[str, Any]]
    ) -> None:
        """Replace every row of one character; a re-import cannot duplicate."""

        character = str(character_id)
        rows = _lore_rows(character, entries)
        if self._transaction_depth:
            self._write_lore_rows(character, rows)
            return
        with self.transaction():
            self._write_lore_rows(character, rows)

    def list_lore_entries(self, character_id: str) -> List[Dict[str, Any]]:
        return [
            _lore_row(row)
            for row in self._fetchall(LORE_SELECT_SQL, (str(character_id),))
        ]

    # ---------------------------------------------------------------- pruning
    def prune_events(self, before: float, keep_types: Sequence[str] = ()) -> int:
        keep = [str(item) for item in keep_types]
        with self._lock:
            cursor = self._connection.execute(
                "DELETE FROM events WHERE created_at < ? "
                "AND type NOT IN ("
                + ", ".join("?" for _ in keep or ["__none__"])
                + ")",
                (float(before), *(keep or ["__none__"])),
            )
            self._connection.commit()
            return max(0, cursor.rowcount)

    def prune_jobs(self, before: float, statuses: Sequence[str] = ()) -> int:
        wanted = [str(item) for item in statuses] or ["done", "dead", "failed"]
        with self._lock:
            cursor = self._connection.execute(
                "DELETE FROM jobs WHERE updated_at < ? AND status IN ("
                + ", ".join("?" for _ in wanted)
                + ")",
                (float(before), *wanted),
            )
            self._connection.commit()
            return max(0, cursor.rowcount)

    @contextmanager
    def transaction(self) -> Iterator["SqliteRepository"]:
        with self._lock:
            if self._transaction_depth:
                raise RuntimeError("nested repository transactions are not supported")
            self._connection.execute("BEGIN IMMEDIATE")
            self._transaction_depth = 1
            try:
                yield self
                self._connection.commit()
            except BaseException:
                self._connection.rollback()
                raise
            finally:
                self._transaction_depth = 0

    def _sqlite_run(self, sql: str, params: Sequence[Any] = ()) -> sqlite3.Cursor:
        with self._lock:
            cursor = self._connection.execute(sql, params)
            if not self._transaction_depth:
                self._connection.commit()
            return cursor

    def append_outbox_event(self, event: Dict[str, Any]) -> Dict[str, Any]:
        stored = _normalize_outbox_event(event)
        sql = (
            "INSERT OR REPLACE INTO outbox (" + ", ".join(OUTBOX_FIELDS) + ") "
            "VALUES (" + ", ".join("?" for _ in OUTBOX_FIELDS) + ")"
        )
        params = tuple(
            json.dumps(stored[field], ensure_ascii=False)
            if field == "payload" else stored[field]
            for field in OUTBOX_FIELDS
        )
        if self._transaction_depth:
            self._sqlite_run(sql, params)
        else:
            with self.transaction():
                self._sqlite_run(sql, params)
        return stored

    def claim_outbox_events(self, consumer: str, limit: int = 10, lease_seconds: float = 60.0,
                            *, now: Optional[float] = None,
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
            "SELECT id FROM outbox WHERE published_at IS NULL "
            "AND available_at <= ? "
            "AND (lease_expires_at IS NULL OR lease_expires_at <= ?) "
            "AND tenant_id = ? "
        )
        params: List[Any] = [current, current, tenant]
        if cap is not None:
            sql += "AND attempts < ? "
            params.append(cap)
        sql += "ORDER BY available_at, id LIMIT ?"
        params.append(max(0, int(limit)))
        with self._lock:
            self._connection.execute("BEGIN IMMEDIATE")
            try:
                ids = [
                    row["id"] for row in self._connection.execute(sql, tuple(params)).fetchall()
                ]
                claimed = []
                for event_id in ids:
                    self._connection.execute(
                        "UPDATE outbox SET attempts = attempts + 1, locked_by = ?, "
                        "locked_at = ?, lease_expires_at = ? WHERE id = ?",
                        (consumer, current, current + float(lease_seconds), event_id),
                    )
                    row = self._connection.execute(
                        "SELECT * FROM outbox WHERE id = ?", (event_id,)
                    ).fetchone()
                    value = dict(row)
                    value["payload"] = json.loads(value["payload"] or "{}")
                    value["attempts"] = int(value["attempts"])
                    claimed.append(value)
                self._connection.commit()
            except BaseException:
                self._connection.rollback()
                raise
        return claimed

    def record_outbox_offset(self, consumer: str, event_id: str, *, now: Optional[float] = None) -> bool:
        cursor = self._sqlite_run(
            "INSERT OR IGNORE INTO outbox_consumers "
            "(consumer, event_id, consumed_at) VALUES (?, ?, ?)",
            (str(consumer), str(event_id), time.time() if now is None else float(now)),
        )
        return max(0, cursor.rowcount) > 0

    def outbox_offset_recorded(self, consumer: str, event_id: str) -> bool:
        return self._fetchone(
            "SELECT 1 FROM outbox_consumers WHERE consumer = ? AND event_id = ?",
            (str(consumer), str(event_id)),
        ) is not None

    def complete_outbox_event(self, consumer: str, event_id: str, *, now: Optional[float] = None) -> bool:
        """Fenced publish: only the live lease holder may complete the event."""

        cursor = self._sqlite_run(
            "UPDATE outbox SET published_at = ?, locked_by = NULL, locked_at = NULL, "
            "lease_expires_at = NULL WHERE id = ? AND locked_by = ? "
            "AND lease_expires_at IS NOT NULL AND lease_expires_at > ?",
            (time.time() if now is None else float(now), str(event_id), str(consumer),
             time.time() if now is None else float(now)),
        )
        return max(0, cursor.rowcount) > 0

    def fail_outbox_event(self, consumer: str, event_id: str, *, error: str,
                          retry_at: Optional[float] = None,
                          now: Optional[float] = None) -> bool:
        current = time.time() if now is None else float(now)
        cursor = self._sqlite_run(
            "UPDATE outbox SET last_error = ?, available_at = ?, locked_by = NULL, "
            "locked_at = NULL, lease_expires_at = NULL "
            "WHERE id = ? AND locked_by = ? "
            "AND lease_expires_at IS NOT NULL AND lease_expires_at > ?",
            (str(error)[:500], current if retry_at is None else float(retry_at),
             str(event_id), str(consumer), current),
        )
        return max(0, cursor.rowcount) > 0

    def replay_outbox_event(self, event_id: str, *, now: Optional[float] = None,
                            tenant_id: Optional[str] = None) -> bool:
        tenant = _outbox_tenant(tenant_id)
        current = time.time() if now is None else float(now)
        sql = (
            "UPDATE outbox SET attempts = 0, last_error = NULL, available_at = ?, "
            "locked_by = NULL, locked_at = NULL, lease_expires_at = NULL "
            "WHERE id = ? AND published_at IS NULL AND tenant_id = ?"
        )
        params: List[Any] = [current, str(event_id), tenant]
        cursor = self._sqlite_run(sql, tuple(params))
        return max(0, cursor.rowcount) > 0

    def replay_outbox_events(self, *, since: Optional[float] = None,
                             event_type: Optional[str] = None,
                             tenant_id: Optional[str] = None, limit: int = 50,
                             now: Optional[float] = None) -> List[str]:
        tenant = _outbox_tenant(tenant_id)
        wanted_type = _outbox_event_type(event_type)
        stamp = _outbox_since(since)
        current = time.time() if now is None else float(now)
        sql = "SELECT id FROM outbox WHERE published_at IS NULL AND tenant_id = ?"
        params: List[Any] = [tenant]
        if wanted_type is not None:
            sql += " AND type = ?"
            params.append(wanted_type)
        if stamp is not None:
            sql += " AND occurred_at >= ?"
            params.append(stamp)
        sql += " ORDER BY available_at, id LIMIT ?"
        params.append(max(0, int(limit)))
        with self.transaction():
            ids = [str(row["id"]) for row in self._fetchall(sql, tuple(params))]
            for event_id in ids:
                self._sqlite_run(
                    "UPDATE outbox SET attempts = 0, last_error = NULL, available_at = ?, "
                    "locked_by = NULL, locked_at = NULL, lease_expires_at = NULL "
                    "WHERE id = ? AND published_at IS NULL",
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
            sql += " AND tenant_id = ?"
            params.append(tenant)
        if wanted_type is not None:
            sql += " AND type = ?"
            params.append(wanted_type)
        if stamp is not None:
            sql += " AND occurred_at >= ?"
            params.append(stamp)
        if dead_letter:
            sql += " AND attempts >= ? AND last_error IS NOT NULL"
            params.append(int(max_attempts))
        sql += " ORDER BY available_at, id LIMIT ?"
        params.append(max(0, int(limit)))
        rows = self._fetchall(sql, tuple(params))
        values = []
        for row in rows:
            value = dict(row)
            try:
                value["payload"] = json.loads(value["payload"] or "{}")
            except (TypeError, ValueError):
                raise BadRequest("corrupt payload for event " + str(value["id"]))
            value["attempts"] = int(value["attempts"])
            values.append(value)
        return values

    def outbox_backlog(
        self,
        now: Optional[float] = None,
        max_attempts: int = OUTBOX_DEAD_LETTER_ATTEMPTS,
    ) -> Dict[str, Any]:
        """Undispatched depth, dead letters and the oldest row's age.

        Shared by SQLite and Postgres through this class; the SQL is portable
        and reads no payload. ``oldest_age`` is ``None`` when nothing is
        pending. ``max_attempts`` is the dispatcher's effective budget (#627
        review F2), so the count matches what the worker will stop claiming.
        """

        cap = max(1, int(max_attempts))
        moment = time.time() if now is None else float(now)
        row = self._fetchone(
            "SELECT COUNT(*) AS n, MIN(occurred_at) AS oldest FROM outbox "
            "WHERE published_at IS NULL",
            (),
        )
        dead = self._fetchone(
            "SELECT COUNT(*) AS n FROM outbox WHERE published_at IS NULL "
            "AND attempts >= ? AND last_error IS NOT NULL",
            (cap,),
        )
        oldest = row["oldest"] if row is not None else None
        return {
            "pending": int(row["n"]) if row is not None else 0,
            "dead_letter": int(dead["n"]) if dead is not None else 0,
            "oldest_age": (
                None if oldest is None else max(0.0, moment - float(oldest))
            ),
        }

    def list_outbox_tenants(self) -> List[str]:
        """Tenants holding at least one undispatched row, sorted.

        PostgresRepository inherits this implementation; both adapters share
        the outbox contract, so the worker's tenant discovery cannot drift.
        """

        rows = self._fetchall(
            "SELECT DISTINCT tenant_id FROM outbox "
            "WHERE published_at IS NULL ORDER BY tenant_id",
            (),
        )
        return [str(row["tenant_id"]) for row in rows]

    def close(self) -> None:
        with self._lock:
            self._connection.close()
