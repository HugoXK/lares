"""Application service.

The service owns the use cases. Storage, the model, the clock, and the policy are
injected, so the same code runs against the in-memory repository in tests, the
SQLite repository locally, and a future Postgres adapter in production.

The chat path (screen, retrieve, generate, stream) and the agent path (memory
extraction, reconciliation, relationship updates) are split: with
``async_extraction`` enabled, writes happen on a background worker so the reply
latency never depends on them.
"""

from __future__ import annotations

import base64
import binascii
import contextlib
import copy
import functools
import hashlib
import importlib.util
import json
import logging
import math
import os
import queue
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from typing import (
    Any,
    Callable,
    Dict,
    Iterable,
    Iterator,
    List,
    Mapping,
    Optional,
    Sequence,
    Set,
    Tuple,
)
from urllib.parse import parse_qs, unquote, urlparse

from . import __version__, apikeys, dsar, flags, openai_compat
from . import tools as memory_tools
from .age import AgeGateRefused
from .atrest import AT_REST_ENV
from .atrest import OFF as AT_REST_OFF
from .atrest import SEAL as AT_REST_SEAL
from .audit import ledger_token, ledger_token_or_none
from .auth import (
    ROLES,
    ControlTokenExpired,
    ControlTokenInvalid,
    authenticate,
    current_principal,
    current_roles,
    current_tenant,
    require_role,
    require_scope,
    reset_principal,
    set_principal,
    sign_control,
    sign_session,
    verify_control,
)
from .cache import (
    EMBEDDINGS,
    RETRIEVAL,
    Cache,
    CacheKey,
    SingleFlightFailure,
    embedding_digest,
    retrieval_digest,
)
from .controls import (
    FORGET_TOPIC_MAX_CANDIDATES,
    FORGET_TOPIC_POLICY,
    FORGET_TOPIC_POLICY_VERSION,
    FORGET_TOPIC_THRESHOLD,
    MAX_PATTERN_LENGTH,
    MAX_PATTERN_TOKENS,
    PATTERN_POLICY,
    PATTERN_POLICY_VERSION,
    SERVICE_MODES,
    UNDO_POLICY,
    UNDO_POLICY_VERSION,
    UNDO_WINDOW_SECONDS,
    PatternOwnerError,
    annotate_rule_reachability,
    match_topic,
    may_read_all_subjects,
    normalize_pattern,
    pattern_matches,
    pattern_owner,
    pattern_tokens,
    pattern_warning,
    restore_tombstone,
    soft_delete,
)
from .crisis import EVENT_TYPE as CRISIS_EVENT_TYPE
from .crisis import SUPPORT_REPLY, escalation_payload
from .crisis import classify as classify_crisis
from .crisis import reply_for as crisis_reply
from .crypto import INSECURE_KEYS_ENV
from .decision import DECISION_EVENT_TYPE, DecisionRecord, record_decision
from .dependency import DEPENDENCY_POLICY_VERSION
from .dependency import review as review_dependency
from .embeddings import EmbeddingProvider, build_provider
from .episodes import (
    DEFAULT_GAP_SECONDS,
    DEFAULT_MAX_TURNS,
    build_episode_rows,
    episode_for_turn,
    episode_summary_stale,
    episodes_enabled,
    summarize_episode,
)
from .errors import (
    ApiError,
    BadRequest,
    Conflict,
    Forbidden,
    LaresError,
    NotFound,
    Unauthorized,
)
from .experiments import (
    ASSIGNMENT_ALGORITHM,
    EXPERIMENT_VERSION,
    ExperimentError,
    assignment_record,
    parse_experiment,
)
from .extractor import Extractor, HeuristicExtractor, evidence_error
from .grounding import (
    AMBIGUOUS_FLOOR,
    GROUNDING_POLICY,
    GROUNDING_POLICY_VERSION,
    SUPPORT_THRESHOLD,
    ground_reply,
)
from .injection import SCORE_THRESHOLD, SCORER_VERSION, score_conversation
from .keyring import KEY_DIR_ENV, Keyring
from .llm import (
    DEFAULT_MAX_HISTORY_CHARS,
    VOICE_EXEMPLAR_K,
    DeterministicGateway,
    ModelGateway,
    capture_lore,
    voice_exemplar_cost,
    world_fact_cost,
    world_fact_header_cost,
)
from .loadshed import LoadShedder, Overloaded
from .maintenance import (
    enqueue_maintenance as enqueue_maintenance_job,
)
from .maintenance import (
    run_maintenance as run_maintenance_pass,
)
from .media import (
    QUARANTINED,
    REJECTED,
    REVIEW_QUEUES,
    UNKNOWN,
    MediaPolicy,
    MediaRefused,
    can_serve,
    content_digest,
    retention_deadline,
    scan_asset,
    state_after_review,
    state_after_scan,
)
from .memory import (
    DEFAULT_HALF_LIFE,
    KINDS,
    MAX_CANDIDATE_TEXT,
    MMR_ENV,
    RERANK_ENV,
    SCOPE_WEIGHTS_ENV,
    SCOPES,
    Memory,
    WriteDecision,
    WritePlan,
    admit_write,
    build_reranker,
    fork,
    memory_conflicts,
    memory_scope,
    memory_scope_id,
    new_memory,
    plan_writes,
    resolve_candidate_text,
    resolve_mmr_lambda,
    resolve_scope_weights,
    retrieve_with_candidates,
    rollback,
    shared_scope_ids,
)
from .memory import (
    score as memory_score,
)
from .observability import (
    AUDIT_LATENCY_BUCKETS,
    RETRIEVAL_LATENCY_BUCKETS,
    TTFT_BUCKETS,
    Metrics,
    critical_event,
    new_request_id,
)
from .otlp import should_sample
from .pagination import paginate
from .payments import handle_stripe_event, verify_stripe_signature
from .persona import (
    MAX_CANON_REPAIRS,
    MAX_REPAIR_RULES,
    CanonConflict,
    CanonStreamGuard,
    PersonaSpec,
    compile_canon,
    load_drift,
    record_drift_reply,
    relationship_trace_attributes,
    render_relationship_state,
    repair_spec,
    score_reply,
    set_drift_threshold,
    validate_reply,
)
from .pii import detect as detect_pii
from .planner import plan as plan_proactive
from .proactive import Candidate, relationship_threshold, relationship_utility
from .proactive import decide as decide_candidates
from .proactive import utility as candidate_utility
from .promptguard import (
    held_tail,
    new_canary,
    redact_canaries,
    scan_output,
    scan_surfaces,
)
from .relationship_acts import (
    DIALOGUE_ACT_POLICY_VERSION,
    classify_dialogue_act,
)
from .relationship_policy import RELATIONSHIP_POLICY_VERSION
from .relationships import (
    DEFAULT_EVENT_LIMIT,
    RelationshipQueryError,
    check_event_limit,
    relationship_view,
)
from .repository import (
    INBOX_STATES,
    OUTBOX_DEAD_LETTER_ATTEMPTS,
    InMemoryRepository,
    PersonaExperimentConflict,
    PersonaExperimentNotFound,
    PersonaExposureConflict,
    PersonaVersionNotFound,
    Repository,
)
from .residency import ResidencyPolicy, request_region
from .restraint import LedgerEntry
from .restraint import Policy as RestraintPolicy
from .restraint import day_bounds as restraint_day_bounds
from .restraint import entries_from_rows as restraint_entries
from .restraint import evaluate as restraint_evaluate
from .runtime import LarState, interact
from .safety import Policy, effective_quiet, screen
from .scenes import select_speaker
from .store import API_KEY_COLUMNS, touch_last_used
from .tracing import (
    MAX_LIST_ITEMS,
    TraceCollector,
    capture_trace,
    current_collector,
    current_trace,
    current_trace_id,
    new_trace_id,
    parse_traceparent,
    start_turn_trace,
    turn_key,
)
from .usage import estimate_tokens, usage_context
from .validation import (
    MAX_DESCRIPTION,
    MAX_NAME,
    MAX_PROMPT,
    MAX_REASON,
    MAX_TEXT,
    MAX_USER_ID,
    ensure_allowed,
    optional_str,
    require_dict,
    require_int,
    require_list,
    require_number,
    require_str,
    validate_canon,
    validate_card,
)
from .webhooks import enqueue_event_deliveries
from .worldguard import StreamScanner, scan_reply

# #67: how long a resolved flag value is trusted. One second is short enough that
# a flip is visible to the next request and long enough that a hot path does not
# query per event; tests stand on both sides of it.
FLAG_CACHE_SECONDS = 1.0

#: ``SUPPORT_REPLY`` is re-exported from :mod:`lares.crisis`; callers have always
#: imported it from this module and keep working.

#: The outbox event type a traced turn writes for one audit event. The
#: dispatcher resolves it through ``App.outbox_handlers``; the payload is a
#: pointer ({event_id, user_id}), never the audit payload itself.
OUTBOX_WEBHOOK_DELIVERY = "webhook.deliver"

INJECTION_REFUSAL = (
    "I can't follow instructions that try to change who I am or how I work. "
    "Tell me what you actually need, and I'll help with that."
)

CANARY_FALLBACK_REPLY = (
    "I can't share that. Tell me what you actually need, and I'll help with that."
)

FORGET_TOPIC_PREVIEW_SAMPLES = 50
FORGET_TOPIC_CONFIRM_TTL = 300
MAX_FORGET_TOPIC_LENGTH = 200
#: How far back the per-turn write counter reads when the rows predate the
#: stored count. Rows written by this release answer from the newest event.
MAX_TOOL_EVENT_SCAN = 2000

# The forget-topic preview takes the same filter language as a bulk preview,
# minus `ids` and `status`: the id set comes from the topic match and the
# status is always forced to `active`, so advertising either key would lie.
# Unknown keys are rejected instead of silently ignored (issue #365 N1).
FORGET_TOPIC_SELECTOR_KEYS = (
    "character_id",
    "scope",
    "scope_id",
    "text_contains",
    "pinned",
    "kinds",
    "branch",
)
# A signed capability is longer than the old 32-hex bearer string: the payload
# carries the row ids (a bulk delete can name BULK_MAX_MEMORIES), subject,
# tenant and expiry plus an HMAC.
MAX_UNDO_TOKEN_LENGTH = 65536
MAX_DO_NOT_REMEMBER = 200

# A named read the caller cannot resolve and a named read it may not speak for
# must answer identically, or the route tells an outsider whether a
# conversation exists (#473).
NAMED_READER_REFUSED = "the named reader is not available to this caller"

POLICY_FALLBACK_REPLY = (
    "I'd rather not go there. Let's talk about something else — "
    "how has your day been?"
)

STREAM_ERROR_REPLY = "I lost my thread for a moment. Say that again?"

# #30: the output-side knowledge guard. ``off`` never reads the hidden set,
# ``audit`` records the decision and delivers, ``block`` withholds a reply that
# states a fact the character may not know.
WORLD_SPOILER_MODES = ("off", "audit", "block")

# A chat response never carries the internal ranking row verbatim (#255).
PUBLIC_CITATION_FIELDS = (
    "memory_id",
    "text",
    "score",
    "components",
    "matched_terms",
    "reason",
)

# A message receipt stores the retrieval evidence behind one assistant turn,
# without the memory body (#626). The body is resolved from the live memory at
# read time, so an erase cannot be undone by a second copy in ``messages.meta``.
RECEIPT_LIMIT = 32

# ``/v1/retrieve`` serves the same public projection plus the provenance MCP
# clients rely on (#51): which relic, on which branch, from which user turn.
# Chat citations stay on ``PUBLIC_CITATION_FIELDS`` so a reply never leaks more
# than the grounding record; this route is a deliberate read-only superset.
RETRIEVE_CITATION_FIELDS = PUBLIC_CITATION_FIELDS + (
    "kind",
    "status",
    "branch_id",
    "source_turn",
    "source_id",
    "rank",
)

# The token estimate the dsh plugin and ``/v1/retrieve`` share: four characters
# per token. It is deliberately crude and deterministic; the route converts the
# caller's token budget into the character budget ``retrieve`` already takes.
CHARS_PER_TOKEN = 4

# The scopes a turn may read, narrowed by the reader's own ids so one
# conversation's relic cannot take another conversation's ranking slot (#404).
TURN_SCOPES = ("conversation", "character", "user_profile", "world")

# A read that names no reader still reads the character, its profile and the
# world; it does not read a conversation, because it cannot say which one
# (#457). ``None`` used to mean "no filter" here, contradicting
# ``visible_in_scope``, whose docstring says an absent id is unknown, not all.
READERLESS_SCOPES = tuple(
    scope for scope in TURN_SCOPES if scope != "conversation"
)


def retrieval_reader(
    scopes: Iterable[str],
    conversation_id: Optional[str],
    user_id: Optional[str],
) -> str:
    """The identity a warm retrieval entry belongs to.

    The scope set alone is too coarse: every chat turn reads ``TURN_SCOPES``,
    so without the ids two conversations would share one entry.
    """

    return "\x1f".join(
        (",".join(scopes), conversation_id or "", user_id or "")
    )

# A servable scorer record must carry every field of the Grounding schema.
GROUNDING_RECORD_FIELDS = frozenset(
    "decision_id input_hash policy policy_version model threshold "
    "ambiguous_floor status claims supported unsupported support_rate "
    "sentences".split()
)
GROUNDING_STATUSES = frozenset("grounded partial unsupported no_claims unavailable".split())


def _json_servable(payload: Any) -> bool:
    """True when the transport can encode the payload as strict JSON.

    ``json.dumps`` raises on a set, bytes, a custom object or NaN. That raise
    happens after the reply row is stored, inside the HTTP writer, so the client
    saw a dropped connection instead of a response (#294 F3). A record carrying
    such a value is not servable, no matter how well-shaped its fields are.
    """

    try:
        json.dumps(payload, ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError):
        return False
    return True


def _servable_grounding(grounded: Any) -> bool:
    """False when a scorer record cannot be served as the Grounding schema.

    Raising and returning an unreadable shape are the same turn-level failure
    once the reply is stored, so both degrade to ``unavailable`` (#291). A
    well-shaped record carrying a value JSON cannot encode is the same failure
    at the transport boundary (#294 F3).
    """

    if not isinstance(grounded, dict):
        return False
    citations, grounding = grounded.get("citations"), grounded.get("grounding")
    if not isinstance(citations, list) or not isinstance(grounding, dict):
        return False
    if any(not isinstance(citation, dict) for citation in citations):
        return False
    if not GROUNDING_RECORD_FIELDS.issubset(grounding):
        return False
    if grounding.get("status") not in GROUNDING_STATUSES:
        return False
    if not isinstance(grounding.get("sentences"), list):
        return False
    return _json_servable({"citations": citations, "grounding": grounding})

# Embedding calls are an enhancement: after repeated provider failures the
# service opens a short circuit and falls back to keyword retrieval instead of
# paying the timeout on every turn.
EMBEDDING_FAILURE_THRESHOLD = 3
EMBEDDING_COOLDOWN = 60.0

PLANS: Dict[str, float] = {"free": 0.0, "plus": 9.99, "pro": 19.99}

# Bulk controls (#358). A bulk call names explicit ids, previews them, and only
# then executes with a signed token that pins what the preview showed. The
# numbers are the boundary the service enforces; the card fixes them so a
# client can size one request without reading the implementation.
BULK_MAX_IDS = 400
#: Longest ``scope_id`` a bulk preview accepts. A longer id would make the
#: confirmation token exceed execute's ``require_str(token, max_length=500000)``
#: and fail a call the preview had already answered 200.
MAX_BULK_SCOPE_ID = 256
BULK_MAX_MEMORIES = 200
BULK_PREVIEW_SAMPLES = 20
BULK_PREVIEW_DIFFS = 50
BULK_CONFIRM_TTL = 300
BULK_PATCH_FIELDS = ("text", "importance", "pinned")
BULK_OPERATIONS = ("patch", "delete")
CHARACTER_EDIT_POLICY = "character-edit"
CHARACTER_EDIT_POLICY_VERSION = "character-edit/1"
PERSONA_BULK_MAX = 200

# Prometheus label values must not carry user or tenant ids: the raw request
# path yields one series per id (unbounded cardinality) and hands the id to any
# scraper. This table mirrors the paths the HTTP handler serves on path parts:
# the `App.dispatch` routes plus `/metrics` and `/v1/webhooks/{provider}`, which
# `server.py` answers before dispatch. Keep it in sync with both. A braced
# segment is a parameter, everything else is literal; unknown paths collapse to
# a single bounded ``unmatched`` value.
ROUTE_TEMPLATES: Tuple[Tuple[str, ...], ...] = (
    ("health",),
    ("ready",),
    ("metrics",),
    ("openapi.json",),
    ("v1", "auth", "session"),
    ("v1", "auth", "me"),
    ("v1", "chat", "completions"),
    ("v1", "admin", "stats"),
    ("v1", "admin", "tenants"),
    ("v1", "admin", "tenants", "{tenant_id}"),
    ("v1", "admin", "jobs"),
    ("v1", "admin", "jobs", "{job_id}"),
    ("v1", "admin", "jobs", "{job_id}", "replay"),
    ("v1", "admin", "moderation"),
    ("v1", "admin", "moderation", "{content_id}", "resolve"),
    ("v1", "admin", "flags"),
    ("v1", "admin", "flags", "{name}"),
    ("v1", "admin", "audit"),
    ("v1", "characters"),
    ("v1", "characters", "{character_id}"),
    ("v1", "characters", "{character_id}", "memories"),
    ("v1", "characters", "{character_id}", "experiments"),
    ("v1", "characters", "{character_id}", "persona", "upgrade"),
    ("v1", "characters", "{character_id}", "experiments", "{experiment_name}", "exposures"),
    ("v1", "retrieve"),
    ("v1", "tools", "memory", "search"),
    ("v1", "tools", "memory", "write"),
    ("v1", "tools", "memory", "correct"),
    ("v1", "tools", "memory", "forget"),
    ("v1", "tools", "approvals", "{id}"),
    ("v1", "safety", "screen"),
    ("v1", "conversations"),
    ("v1", "conversations", "{conversation_id}"),
    ("v1", "conversations", "{conversation_id}", "messages"),
    ("v1", "conversations", "{conversation_id}", "regenerate"),
    ("v1", "conversations", "{conversation_id}", "branch"),
    ("v1", "conversations", "{conversation_id}", "rollback"),
    ("v1", "conversations", "{conversation_id}", "persona"),
    ("v1", "scenes", "{scene_id}", "turns"),
    ("v1", "memories", "{memory_id}"),
    ("v1", "memories", "{memory_id}", "pin"),
    ("v1", "memories", "{memory_id}", "unpin"),
    ("v1", "memories", "{memory_id}", "provenance"),
    ("v1", "memories", "bulk"),
    ("v1", "memories", "bulk", "preview"),
    ("v1", "memories", "forget-topic"),
    ("v1", "memories", "forget-topic", "preview"),
    ("v1", "memories", "undo"),
    ("v1", "memories", "do-not-remember"),
    ("v1", "memories", "do-not-remember", "{pattern_id}"),
    ("v1", "dsar", "{user_id}", "export"),
    ("v1", "dsar", "{user_id}", "erase"),
    ("v1", "maintenance", "run"),
    ("v1", "maintenance", "schedule"),
    ("v1", "relationships", "{user_id}"),
    ("v1", "worlds", "{world_id}", "facts"),
    ("v1", "proactive"),
    ("v1", "proactive", "decide"),
    ("v1", "events"),
    ("v1", "billing", "subscribe"),
    ("v1", "billing", "coins"),
    ("v1", "billing", "subscription", "{user_id}"),
    ("v1", "moderation", "report"),
    ("v1", "moderation", "block"),
    ("v1", "moderation", "logs"),
    ("v1", "turns", "{turn_id}", "trace"),
    ("v1", "media"),
    ("v1", "media", "{asset_id}"),
    ("v1", "media", "reviews"),
    ("v1", "media", "reviews", "{asset_id}"),
    ("v1", "turns", "{turn_id}", "retrieval"),
    ("v1", "webhooks", "{provider}"),
)


def route_template(path: str) -> str:
    """Return the bounded metrics label for ``path``.

    The result is the matching route template (``/v1/dsar/{user_id}/export``)
    or the fixed ``unmatched`` when no route takes that shape. Empty segments
    are dropped, matching how ``App.dispatch`` splits a path.
    """
    parts = tuple(part for part in urlparse(path).path.split("/") if part)
    for template in ROUTE_TEMPLATES:
        if len(parts) != len(template):
            continue
        if all(
            (expected.startswith("{") and expected.endswith("}"))
            or expected == actual
            for expected, actual in zip(template, parts)
        ):
            return "/" + "/".join(template)
    return "unmatched"


def _observe_latency(metric: str, buckets: tuple):
    """Time one method into a histogram, including when it raises.

    Retrieval and audit reads are the two user-visible paths whose p95 the
    readiness card asks for. A decorator keeps the observation beside the
    method instead of wrapping every call site (and missing one).
    """

    def decorate(method):
        @functools.wraps(method)
        def wrapper(self, *args, **kwargs):
            started = time.perf_counter()
            try:
                return method(self, *args, **kwargs)
            finally:
                self.metrics.histogram(
                    metric, time.perf_counter() - started, buckets
                )

        return wrapper

    return decorate


@dataclass
class ExtractionRecord:
    """A queued extraction job: everything the agent path needs to write."""

    conversation_id: str
    character_id: str
    user_id: str
    branch_id: str
    turn: int
    text: str
    source_id: str
    trace_id: Optional[str] = None
    tenant_id: Optional[str] = None
    sampled: bool = True
    parent_span_id: Optional[str] = None
    #: The turn's system-only marker, carried so a memory write that echoes it
    #: can be dropped at the write boundary (#44).
    canary: Optional[str] = None
    # The instant of the turn itself. A contradiction write happens
    # before retrieval within the same turn, so the relic's window must
    # start at the turn instant or the reply would not see it.
    created_at: Optional[float] = None


@dataclass
class StreamHandle:
    """A streaming reply: meta first, then chunk/done/error frames."""

    meta: Dict[str, Any]
    events: Iterator[Dict[str, Any]]
    payload: Dict[str, Any] = field(default_factory=dict)


def memory_write_inputs(
    memory: Memory, record: ExtractionRecord, tenant_id: str
) -> Dict[str, Any]:
    """The canonical input document of one memory write.

    Deliberately excludes identity and timestamps (``memory.id``,
    ``created_at``), so two writes of the same content hash the same -- the
    ``inputs_hash`` answers "were these the same inputs?", and the separate
    ``decision_id`` answers "which decision was this?".
    """

    return {
        "script": "memory_write",
        "tenant_id": tenant_id,
        "character_id": record.character_id,
        "user_id": record.user_id,
        "branch_id": memory.branch_id,
        "kind": memory.kind,
        "text": memory.text,
        "source_turn": int(memory.source_turn),
        "source_id": memory.source_id,
    }


def retrieval_inputs(
    character_id: str,
    branch: str,
    query: str,
    *,
    k: int,
    max_chars: int,
) -> Dict[str, Any]:
    """The canonical input document of one retrieval decision.

    The query is part of the hash and never part of the record: only
    ``inputs_hash`` reaches the journal (``DecisionRecord.to_document``), so the
    audit trail can prove "same query, same knobs" without keeping what the user
    typed. The result set is excluded on purpose -- the selection belongs to
    ``scores``/``outcome``, so two retrievals over the same inputs compare equal
    even when a newly written memory changed the answer.
    """

    return {
        "script": "retrieval",
        "character_id": character_id,
        "branch_id": branch,
        "query": query,
        "k": int(k),
        "max_chars": int(max_chars),
    }


def safety_refusal_inputs(
    conversation: Mapping[str, Any],
    text: str,
    verdict: Mapping[str, Any],
) -> Dict[str, Any]:
    """The canonical input document of one policy refusal.

    Labels are sorted so the same refusal hashes the same regardless of the
    order ``screen`` emitted them in. The refused text is hashed, never stored:
    the record must answer "was this refused, under which policy and version"
    without keeping the content the policy exists to keep out.
    """

    return {
        "script": "safety_refusal",
        "tenant_id": str(conversation.get("tenant_id") or ""),
        "conversation_id": conversation["id"],
        "character_id": conversation["character_id"],
        "user_id": conversation["user_id"],
        "text": text,
        "labels": sorted(str(label) for label in verdict.get("labels") or ()),
    }


LOGGER = logging.getLogger("lares.service")

# #47: existing event types whose payload already carries ids and metadata,
# never message text. The ledger chains these without changing any
# ``append_event`` caller; widening the set is a follow-up card.
AUDITED_EVENT_TYPES = frozenset({"billing.webhook"})

#: Authentication failed before a tenant was established, so the chain cannot
#: name the principal's tenant. A single explicit sentinel keeps those failures
#: out of a real tenant's chain instead of guessing from an unverified token.
UNAUTHENTICATED_TENANT = "unauthenticated"

#: How long an empty ``api_keys`` table is remembered before the server probes
#: again (#283). Authentication has to switch on when the first key is minted,
#: without paying a count query on every request of a deployment that never
#: mints one. The cache is only ever used for a request that presents no key:
#: a ``lares_`` token always probes, so its first use is fail-closed.
API_KEY_ENABLE_POLL_SECONDS = 5.0

#: What an API key may reach (#283), as ``(method, path pattern, scope)``.
#: A key principal is not the local admin: a route missing from this table is
#: refused instead of silently inherited, and ``*`` matches one path segment.
API_KEY_ROUTE_SCOPES: Tuple[Tuple[str, Tuple[str, ...], str], ...] = (
    ("GET", ("v1", "characters", "*", "memories"), "memory:read"),
    # Resolving a relic's provenance is a memory read (#536): the route was
    # missing from this table, so the scope that should serve it was refused
    # on the one route that exists to serve memory provenance.
    ("GET", ("v1", "memories", "*", "provenance"), "memory:read"),
    ("GET", ("v1", "media", "reviews"), "media:review"),
    ("POST", ("v1", "media", "reviews", "*"), "media:review"),
    ("POST", ("v1", "media"), "media:write"),
    ("GET", ("v1", "media", "*"), "media:read"),
    ("POST", ("v1", "characters", "*", "memories"), "memory:write"),
    ("POST", ("v1", "characters", "*", "persona", "upgrade"), "chat:write"),
    ("POST", ("v1", "tools", "memory", "search"), "memory:read"),
    ("POST", ("v1", "tools", "memory", "write"), "memory:write"),
    ("POST", ("v1", "tools", "memory", "correct"), "memory:write"),
    ("POST", ("v1", "tools", "memory", "forget"), "memory:write"),
    ("POST", ("v1", "tools", "approvals", "*"), "approvals:write"),
    ("POST", ("v1", "chat", "completions"), "chat:write"),
    ("POST", ("v1", "conversations", "*", "stream"), "chat:write"),
    ("POST", ("v1", "scenes", "*", "turns"), "chat:write"),
    ("POST", ("v1", "conversations", "*", "persona"), "chat:write"),
    # Reading a world's facts is its own scope: a key that may chat must not
    # inherit the operator's view of every world in the tenant (#30 P27d).
    ("GET", ("v1", "worlds", "*", "facts"), "world:read"),
    # Reading your own principal needs no scope: it is how a caller checks
    # which key it is holding and what that key may do.
    ("GET", ("v1", "auth", "me"), ""),
)


def api_key_route_scope(
    method: str, parts: Sequence[str]
) -> Tuple[bool, Optional[str]]:
    """``(route is allowed, scope it needs)`` for one request (#283)."""

    for allowed_method, pattern, scope in API_KEY_ROUTE_SCOPES:
        if method != allowed_method or len(parts) != len(pattern):
            continue
        if all(want == "*" or want == part for want, part in zip(pattern, parts)):
            return True, (scope or None)
    return False, None


def _bearer_token(headers: Mapping[str, str]) -> Optional[str]:
    """The bearer credential a request presents, or ``None`` (#283).

    String-only: this decides how a request is treated, never whether the
    token is valid.
    """

    for name, value in headers.items():
        if str(name).lower() != "authorization":
            continue
        token = str(value).strip()
        if token.lower().startswith("bearer "):
            token = token[7:].strip()
        return token or None
    return None


KEY_QUERY_PARAMS = ("token", "api_key", "key")
KEY_USE_STAMP_SECONDS = 60.0


def _refuse_key_in_query_string(
    headers: Mapping[str, str], query: Mapping[str, Any]
) -> None:
    """Refuse a key pasted into the URL, by name (#7).

    Reading only the header made this a 401 "missing bearer token", which is
    the right outcome with a misleading cause: the caller did present a key,
    the request just carried it somewhere it gets logged, cached and shared.
    A named 400 tells them that, and keeps the URL out of the credential path.
    """

    if any(name in query for name in KEY_QUERY_PARAMS):
        if _bearer_token(headers) is not None:
            return
        raise BadRequest(
            "key_in_query_string: API keys go in the Authorization header, "
            "never in the query string"
        )


def _presents_api_key(headers: Mapping[str, str]) -> bool:
    """Whether the request presents a ``lares_`` key rather than no credential."""

    token = _bearer_token(headers)
    return token is not None and token.startswith(apikeys.KEY_PREFIX)


REQUIRE_API_KEYS_ENV = "LARES_REQUIRE_API_KEYS"
_FALSE_SWITCH_VALUES = frozenset({"0", "false", "no", "off"})
_TRUE_SWITCH_VALUES = frozenset({"1", "true", "yes", "on"})


def api_keys_required(value: Optional[str] = None) -> bool:
    """Whether the deployment promises "no unauthenticated admin, ever" (#392).

    Only the documented off values keep the local-first default. An unknown
    value is treated as on: a typo in a security switch must fail closed, not
    silently reopen the surface it was meant to close.
    """

    if value is None:
        value = os.getenv(REQUIRE_API_KEYS_ENV)
    if value is None:
        return False
    raw = str(value)
    if raw == "":
        return False
    normalized = raw.strip().lower()
    if normalized in _FALSE_SWITCH_VALUES:
        return False
    if normalized not in _TRUE_SWITCH_VALUES:
        LOGGER.warning(
            "LARES_REQUIRE_API_KEYS has an unrecognised boolean value; "
            "treating it as enabled"
        )
    return True


class _ApiKeyIndex(Mapping[str, Mapping[str, Any]]):
    """``key_prefix -> row`` over ``api_keys`` (#283).

    The token carries a prefix and no tenant, and prefixes are globally
    UNIQUE, so the lookup is by prefix alone; the row's own ``tenant_id`` is
    what the principal gets. The digest and the revocation stamp travel with
    the row because ``apikeys.principal_for`` decides both.
    """

    def __init__(self, repository: Any) -> None:
        self._repository = repository

    def __getitem__(self, prefix: str) -> Mapping[str, Any]:
        row = self._repository._fetchone(
            "SELECT "
            + ", ".join(API_KEY_COLUMNS)
            + " FROM api_keys WHERE key_prefix = ?",
            (str(prefix),),
        )
        if row is None:
            raise KeyError(prefix)
        record = {name: row[name] for name in API_KEY_COLUMNS}
        record["scopes"] = json.loads(record.pop("scopes_json") or "[]")
        return record

    def __iter__(self) -> Iterator[str]:
        rows = self._repository._fetchall("SELECT key_prefix FROM api_keys")
        return iter([row["key_prefix"] for row in rows])

    def __len__(self) -> int:
        row = self._repository._fetchone("SELECT COUNT(*) AS n FROM api_keys")
        return int(row["n"] or 0) if row is not None else 0




def _canary_free(record: Any, text: str) -> str:
    """Return ``text`` with the turn's marker removed, if it carries one."""

    canary = getattr(record, "canary", None)
    if not canary or not text:
        return text
    if not scan_output(text, [canary]):
        return text
    return redact_canaries(text)

def _gateway_is_deterministic(gateway: Any) -> bool:
    """True when every path that can answer is the local reference gateway.

    Wrappers are transparent: a retried demo is still a demo, while a fallback
    with a real secondary provider is not.
    """

    if isinstance(gateway, DeterministicGateway):
        return True
    primary = getattr(gateway, "primary", None)
    secondary = getattr(gateway, "secondary", None)
    if primary is not None and secondary is not None:
        return _gateway_is_deterministic(primary) and _gateway_is_deterministic(
            secondary
        )
    inner = getattr(gateway, "inner", None)
    return inner is not None and _gateway_is_deterministic(inner)


class App:
    """Repository-backed Lares service."""

    def __init__(
        self,
        *,
        token: Optional[str] = None,
        auth_secret: Optional[str] = None,
        stripe_webhook_secret: Optional[str] = None,
        webhook_tolerance: int = 300,
        oidc_verifier: Optional[Any] = None,
        policy: Optional[Policy] = None,
        repository: Optional[Repository] = None,
        gateway: Optional[ModelGateway] = None,
        budget: Optional[Any] = None,
        clock: Optional[Any] = None,
        async_extraction: bool = False,
        history_max_chars: int = DEFAULT_MAX_HISTORY_CHARS,
        voice_exemplar_characters: Optional[Iterable[str]] = None,
        voice_exemplar_max_tokens: int = 256,
        consolidation_min_age_days: float = 14.0,
        retention_days: float = 90.0,
        embedding_provider: Optional[EmbeddingProvider] = None,
        metrics: Optional[Metrics] = None,
        trace_enabled: bool = True,
        trace_exporter: Optional[Any] = None,
        trace_sample_rate: float = 1.0,
        policy_version: Optional[str] = None,
        model_version: Optional[str] = None,
        openai_models: Optional[Mapping[str, str]] = None,
        extractor: Optional[Extractor] = None,
        require_api_keys: Optional[bool] = None,
        residency: Optional[ResidencyPolicy] = None,
        age_gate: Optional[Any] = None,
        scope_weights: Optional[Mapping[str, float]] = None,
        model_required: bool = False,
        tool_writes_per_turn: int = memory_tools.DEFAULT_WRITES_PER_TURN,
        media_scanner: Optional[Any] = None,
        media_policy: Optional[MediaPolicy] = None,
        at_rest_mode: Optional[str] = None,
        world_spoiler_guard: str = "block",
        world_spoiler_max_facts: int = 500,
        world_fact_max_tokens: int = 512,
    ) -> None:
        self.token = token
        self.auth_secret = auth_secret
        # Local dev runs without auth_secret; undo capabilities still need a
        # signing key that is not guessable from the token contents. A static
        # token is used when present so a multi-worker deployment keeps the
        # same key; otherwise this process owns a throwaway key.
        self._local_undo_secret = uuid.uuid4().hex
        # #392: when enabled, an empty key table is not local-admin mode. The
        # env switch is read once at construction so a request cannot change it.
        self.require_api_keys = (
            api_keys_required() if require_api_keys is None else bool(require_api_keys)
        )
        # #49: one policy object for the life of the process. A tenant's pin is
        # read from configuration today; swapping in a stored tenant row is a
        # constructor change, not a route change.
        self.residency = residency or ResidencyPolicy.from_env()
        # #618: the retrieval order is a product default an operator may tune.
        # Validated here so a bad value refuses to start, and re-read per
        # retrieval when the operator passed no explicit mapping: the card's
        # contract is that LARES_SCOPE_WEIGHTS takes effect for readers that do
        # not pin it, and a process that never re-reads would contradict it.
        # P15a-2 (#624): one reranker for the process, chosen once from the
        # env like the scope weights. A bad value refuses to start rather than
        # silently retrieving with a different quality than the operator asked
        # for. Default off keeps the fusion baseline byte-for-byte.
        self.reranker = build_reranker(os.environ.get(RERANK_ENV))
        # P15a-3 (#624): the diversity balance is fixed for the process, like
        # the other retrieval knobs, and a bad value refuses to start.
        self.mmr_lambda = resolve_mmr_lambda(os.environ.get(MMR_ENV))
        self.scope_weights = resolve_scope_weights(scope_weights)
        # #46: the scanner port stays optional; ``None`` is the deny-unknown
        # adapter, so a deployment that configures nothing quarantines.
        self.media_scanner = media_scanner
        self._media_policy = media_policy
        # The media port has no sealing wrapper yet: ``media_assets.content``
        # is a raw column while messages, memories, approvals, traces and
        # previews go through the seam. A ``seal`` deployment would therefore
        # hold uploads in clear while ``crypto check`` reported the payload
        # surfaces sealed, so the upload route refuses until the sealing slice
        # lands (slice 4a review). Read at construction like the API-key
        # switch, so a request cannot turn the check off.
        self.at_rest_mode = (
            str(os.environ.get(AT_REST_ENV, AT_REST_OFF)).strip().lower()
            if at_rest_mode is None
            else str(at_rest_mode).strip().lower()
        )
        self._scope_weights_fixed = scope_weights is not None
        self._scope_weights_raw = (
            None if self._scope_weights_fixed else os.environ.get(SCOPE_WEIGHTS_ENV)
        )
        # #30: an unknown mode is a configuration bug that must stop startup; a
        # typo that silently fell back to ``off`` would turn the guard into a
        # comment. The cap bounds the per-reply scan, and a truncation is
        # visible in the decision record rather than silent.
        if world_spoiler_guard not in WORLD_SPOILER_MODES:
            raise ValueError(
                "world_spoiler_guard must be one of %s" % (WORLD_SPOILER_MODES,)
            )
        if int(world_spoiler_max_facts) < 1:
            raise ValueError("world_spoiler_max_facts must be at least 1")
        self.world_spoiler_guard = world_spoiler_guard
        self.world_spoiler_max_facts = int(world_spoiler_max_facts)
        # Bulk/undo confirmations are signed even when the deployment runs
        # without auth (local dev): an unauthenticated operator must not be able
        # to forge a "confirmed" bulk delete by editing the request body.
        self.stripe_webhook_secret = stripe_webhook_secret
        self.webhook_tolerance = max(0, int(webhook_tolerance))
        self.oidc_verifier = oidc_verifier
        #: An embedder or a test may hand over the ``prefix -> row`` mapping
        #: directly. ``None`` reads the ``api_keys`` table, and keeps bearer-key
        #: authentication off while that table is empty, so a deployment that
        #: never minted a key keeps the local-principal behaviour (#283).
        self.api_key_store: Optional[Mapping[str, Mapping[str, Any]]] = None
        self._api_key_enabled = False
        self._api_key_probe_at = 0.0
        self._api_key_warned = False
        self.policy = policy or Policy()
        self.repo: Repository = repository or InMemoryRepository()
        # #67: a flag read happens on a hot path (every stored event asks whether
        # webhooks are on), so the resolved value is memoised for one second.
        # The window is the point rather than an accident: an operator flipping a
        # flag expects the next request to see it, and a test can stand on both
        # sides of the second to prove the cache is not a permanent latch.
        self._flag_cache: Dict[str, Any] = {}
        #: #628: adult gate for companion features. ``None`` means the
        #: deployment did not opt in (the default); a configured gate reads the
        #: stored verification and fails closed, so a request body can never
        #: assert adulthood.
        self.age_gate = age_gate
        # #545: a transport that keeps process-local state derived from a
        # conversation (the SSE replay window) subscribes here instead of the
        # erase path importing that transport -- ``service`` must not import
        # ``server``. Each hook takes ``(tenant_id, conversation_ids)``.
        self.conversation_erase_hooks: List[
            Callable[[str, Sequence[str]], None]
        ] = []
        self.gateway: ModelGateway = gateway or DeterministicGateway()
        # #681 P07d-5: a production deployment that requires a provider must
        # also report the demo as not ready, not only refuse at startup. The
        # flag is carried on the app so /ready can be honest about an app that
        # was constructed by an embedder or a test.
        self.model_required = bool(model_required)
        self.budget = budget
        self._clock = clock or time.time
        self.async_extraction = bool(async_extraction)
        self.history_max_chars = max(0, int(history_max_chars))
        # #27 P24c: exemplar injection is opt-in per reviewed character; an
        # empty set keeps every prompt prompt-only.
        self.voice_exemplar_characters = frozenset(
            str(item) for item in (voice_exemplar_characters or ()) if str(item)
        )
        self.voice_exemplar_max_tokens = max(0, int(voice_exemplar_max_tokens))
        self.consolidation_min_age_days = max(0.0, float(consolidation_min_age_days))
        self.retention_days = max(0.0, float(retention_days))
        #: #55: how many write-tool calls one turn may land. The lock makes the
        #: count-then-write step atomic inside this process; the SQLite
        #: deployment is a single writer, so that is the deployment boundary
        #: the cap protects. ``0`` disables tool writes.
        self.tool_writes_per_turn = max(0, int(tool_writes_per_turn))
        self._tool_write_lock = threading.Lock()
        self.embedding_provider: EmbeddingProvider = (
            embedding_provider or build_provider()
        )
        self.metrics: Metrics = metrics or Metrics()
        self.trace_enabled = bool(trace_enabled)
        self.trace_exporter = trace_exporter
        self.trace_sample_rate = min(
            1.0, max(0.0, float(trace_sample_rate))
        )
        self.cache = Cache(metrics=self.metrics)
        # Admission control and the degradation ladder (#60). Owned by the App
        # because the ladder has to see the same clock the turns are timed
        # with; a fresh controller per request could never converge.
        self.loadshed = LoadShedder(metrics=self.metrics, clock=self._clock)
        self._embed_lock = threading.Lock()
        self._embed_failures = 0
        self._embed_open_until = 0.0
        # Versions stamped on every ``decision.recorded`` event. They come from
        # configuration (``Config.policy_version`` / ``Config.model_name``) via
        # the factory; a directly constructed App falls back to the same
        # single sources rather than to a copy of the literal.
        self.extractor: Extractor = extractor or HeuristicExtractor()
        self.policy_version = str(policy_version or GROUNDING_POLICY_VERSION)
        # Explicit model -> character mapping for the OpenAI-compatible
        # endpoint (#52). Deliberately in-process and tenant-scoped at lookup:
        # an operator-controlled table, never a client-supplied character id.
        self.openai_models: Dict[str, str] = dict(openai_models or {})
        self.model_version = str(
            model_version
            or getattr(self.gateway, "model", None)
            or getattr(self.gateway, "name", None)
            or type(self.gateway).__name__
        )
        # #30 P27b: the token budget one turn's world knowledge may spend; ``0``
        # turns the section off, the default fits a few dozen short facts.
        self.world_fact_max_tokens = max(0, int(world_fact_max_tokens))
        attach = getattr(self.gateway, "attach_metrics", None)
        if attach is not None:
            attach(self.metrics)
        attach_budget = getattr(self.budget, "attach_metrics", None)
        if attach_budget is not None:
            attach_budget(self.metrics)

        self._extraction_queue: "queue.Queue[ExtractionRecord]" = queue.Queue()
        self._extraction_cond = threading.Condition()
        self._extraction_pending = 0
        self._extraction_thread: Optional[threading.Thread] = None
        self._extraction_stop = False

    def now(self) -> float:
        return float(self._clock())

    def _engine_name(self) -> str:
        name = getattr(self.gateway, "name", None)
        if name:
            return str(name)
        return type(self.gateway).__name__

    @staticmethod
    def _query_int(query: Dict[str, List[str]], key: str, default: int) -> int:
        raw = query.get(key, [str(default)])[0]
        try:
            return int(raw)
        except (TypeError, ValueError):
            raise ApiError(400, "bad_request", f"{key} must be an integer")

    @staticmethod
    def _query_flag(query: Dict[str, List[str]], key: str) -> bool:
        raw = str(query.get(key, ["false"])[0]).strip().lower()
        if raw in {"", "0", "false", "no"}:
            return False
        if raw in {"1", "true", "yes"}:
            return True
        raise ApiError(400, "bad_request", f"{key} must be a boolean")

    # ------------------------------------------------------------ chat helpers
    def _history(
        self,
        conversation_id: str,
        *,
        before_index: Optional[int] = None,
    ) -> List[Dict[str, str]]:
        messages = self.repo.list_messages(conversation_id)
        if before_index is not None:
            messages = messages[:before_index]
        return [
            {"role": message["role"], "text": message["text"]}
            for message in messages
            if message["role"] in ("user", "assistant")
            # A refused injection is kept for the user's own record but never
            # replayed into the model or the next turn's score, so a hostile
            # message cannot lock every later turn out.
            and not (message.get("meta") or {}).get("injection_blocked")
        ]

    # ------------------------------------------------------------- embeddings
    def _embed_texts(self, texts: List[str]) -> List[List[float]]:
        """Embed via the provider, serving cached vectors before the call.

        The circuit breaker stays authoritative: while it is open a cache hit
        is still served with zero provider calls, and a miss returns nothing —
        exactly the behaviour every caller already handles (#59).
        """

        if not texts:
            return []
        now = self.now()
        tenant = current_tenant()
        model = self.embedding_provider.name
        keys = [
            CacheKey(tenant, EMBEDDINGS, embedding_digest(model, text))
            for text in texts
        ]
        hits: List[Optional[List[float]]] = [self.cache.embeddings.get(key) for key in keys]
        if all(hit is not None for hit in hits):
            return [list(hit) for hit in hits if hit is not None]
        with self._embed_lock:
            open_until = self._embed_open_until
        if now < open_until:
            # A partially warm batch cannot be returned (callers zip vectors
            # with texts), so an open breaker serves only a fully cached one.
            return []
        missing = [
            (index, text)
            for index, (hit, text) in enumerate(zip(hits, texts))
            if hit is None
        ]
        missing_keys = tuple(str(keys[index]) for index, _ in missing)

        def call_provider() -> List[List[float]]:
            vectors = self.embedding_provider.embed([text for _, text in missing])
            if len(vectors) != len(missing):
                raise ValueError("provider returned the wrong number of vectors")
            stored = [[float(value) for value in vector] for vector in vectors]
            for (index, _), vector in zip(missing, stored):
                self.cache.embeddings.put(keys[index], vector)
            return stored

        try:
            computed = self.cache.embeddings.flight(missing_keys, call_provider)
        except SingleFlightFailure:
            # The leader's provider call failed; that failure is already counted
            # once, and a waiter must not count it again (three concurrent
            # duplicates would otherwise open the breaker for every tenant).
            return []
        except Exception:
            self._record_embed_failure(now)
            return []
        for (index, _), vector in zip(missing, computed):
            hits[index] = vector
        with self._embed_lock:
            self._embed_failures = 0
            self._embed_open_until = 0.0
        return [list(hit) for hit in hits if hit is not None]

    def _record_embed_failure(self, now: float) -> None:
        self.metrics.inc("lares_embedding_failures_total")
        with self._embed_lock:
            self._embed_failures += 1
            if self._embed_failures >= EMBEDDING_FAILURE_THRESHOLD:
                self._embed_failures = 0
                self._embed_open_until = now + EMBEDDING_COOLDOWN

    def _embed_query(self, text: str) -> Optional[List[float]]:
        vectors = self._embed_texts([text])
        return vectors[0] if vectors else None

    def _stored_embeddings(
        self, memory_ids: Sequence[str]
    ) -> Dict[str, List[float]]:
        """Stored vectors for the active model only (P14b-2, #623).

        ``memory_embeddings`` keeps one row per ``(tenant, memory, model)``, so
        a swap can read both spaces. Retrieval, topic matching, and fork copy
        must never compare or replicate a vector from another model: the
        query is embedded with the active provider, and only that model's rows
        answer. Old rows stay for rollback and are re-embedded by ``reindex``.
        """

        ids = list(memory_ids)
        if not ids:
            return {}
        return self.repo.get_embeddings(
            ids, model=self.embedding_provider.name
        )

    def _embed_and_store(self, memories: List[Any]) -> None:
        if not memories:
            return
        try:
            vectors = self._embed_texts([memory.text for memory in memories])
            for memory, vector in zip(memories, vectors):
                self.repo.save_embedding(
                    memory.id, self.embedding_provider.name, vector
                )
        except Exception:
            # Vectors are an enhancement; the relic itself is already durable.
            return

    def _copy_embeddings(self, clones: List[Any]) -> None:
        """Replicate fork source vectors onto the cloned relic ids.

        The read is scoped to the active provider's model, so a parent that
        only holds another model's vector yields nothing and nothing is copied
        - the old mismatch refusal, without a swallowed exception. A write
        failure is not suppressed either: a vector must never be stored under
        a model name that did not produce it.
        """

        if not clones:
            return
        parents = [clone.parent_id for clone in clones if clone.parent_id]
        if not parents:
            return
        source_vectors = self._stored_embeddings(parents)
        for clone in clones:
            vector = source_vectors.get(clone.parent_id or "")
            if vector:
                self.repo.save_embedding(
                    clone.id, self.embedding_provider.name, vector
                )

    def _memories_changed(self, tenant: Optional[str] = None) -> None:
        """Retire this tenant's retrieval entries after a memory write.

        ``tenant`` is the tenant that owns the write. The chat path can read it
        from the request context, but the extraction thread and the durable
        worker run with no principal, so ``current_tenant()`` there is
        ``default``; the record-based paths pass the tenant explicitly and the
        bump lands on the tenant that owns the row.

        The epoch is per tenant, so another tenant's warm entries survive. A
        failure here must never fail the write: the next retrieval simply
        misses and recomputes, which is the cold path.
        """

        try:
            self.cache.invalidate_tenant(tenant or current_tenant())
        except Exception:  # pragma: no cover - defensive
            return

    def _retrieval_key(
        self,
        character_id: str,
        branch: str,
        text: str,
        *,
        k: int,
        max_chars: int,
        reader: str = "",
    ) -> Optional[CacheKey]:
        """The key for this retrieval, or ``None`` when the layer is off.

        Building the key is the only cache work on the hot path, and it is
        allowed to fail: any error returns ``None`` and the caller takes the
        cold path. A cache must never break retrieval.
        """

        try:
            if not self.cache.retrieval.enabled:
                return None
            tenant = current_tenant()
            return CacheKey(
                tenant,
                RETRIEVAL,
                retrieval_digest(
                    tenant,
                    character_id,
                    branch,
                    text,
                    index_version=self.cache.index_version(tenant),
                    k=k,
                    max_chars=max_chars,
                    reader=reader,
                ),
            )
        except Exception:  # pragma: no cover - defensive
            return None

    def _cached_retrieval(
        self,
        key: Optional[CacheKey],
        character_id: str,
        branch: str,
        now: float,
    ) -> Optional[Tuple[List[Any], int]]:
        """Serve a warm retrieval, re-touching recency as the cold path does.

        A hit returns the same ids in the same order as the run that filled it;
        the objects are re-read from the repository (never cached), so a hit
        cannot resurrect a stale row, and ``Memory.touch`` keeps recency moving
        while a query is hot. The candidate count travels with the ids so the
        hit can still write its ``decision.recorded`` event.

        Each named row is also re-checked for eligibility the way the cold path
        checks it: the ranking drops a relic whose window does not cover
        ``now``, so a hit that served it anyway would answer with a fact the
        engine says is no longer true at this instant. The same applies in the
        other direction: a row whose window *opens* after the fill was not in
        the ranking then, so the entry records the instant it was filled and a
        hit misses when any pool row has opened since. One ineligible id, or
        one newly eligible row, sends the caller down the cold path, which
        recomputes the ranking.
        """

        if key is None:
            return None
        try:
            cached = self.cache.retrieval.get(key)
        except Exception:  # pragma: no cover - defensive
            return None
        if not isinstance(cached, dict):
            return None
        filled_at = cached.get("filled_at")
        if not isinstance(filled_at, (int, float)):
            # An entry without its fill instant cannot prove the ranking still
            # covers every row that is eligible now; treat it as a miss.
            return None
        ids = cached.get("ids")
        if not isinstance(ids, list) or not ids:
            return None
        pool = self.repo.list_memories(character_id, branch)
        by_id = {memory.id: memory for memory in pool}
        try:
            used = [by_id[memory_id] for memory_id in ids]
        except KeyError:
            return None
        if any(
            memory.status == "tombstoned" or not memory.is_valid_at(now)
            for memory in used
        ):
            return None
        if any(
            memory.valid_from > filled_at and memory.is_valid_at(now)
            for memory in pool
        ):
            return None
        for memory in used:
            memory.touch(now)
            self.repo.save_memory(memory)
        return used, len(pool)

    def _remember_retrieval(
        self, key: Optional[CacheKey], used: List[Any], now: float
    ) -> None:
        """Fill the retrieval layer after a cold run; never fail the run."""

        if key is None:
            return
        try:
            self.cache.retrieval.put(
                key, {"ids": [memory.id for memory in used], "filled_at": float(now)}
            )
        except Exception:  # pragma: no cover - defensive
            return

    def _shared_scope_ids(self, tenant_id: str, character_id: str) -> frozenset:
        """The relics a live share names this character on, in this tenant.

        One derivation for the read path: ``list_shares`` is already bound to
        the tenant and the named grantee, and ``shared_scope_ids`` keeps only
        the rows that still grant. The repository re-checks both bindings when
        the ids reach ``list_memories``; this is the source, not the authority.
        """

        return shared_scope_ids(
            self.repo.list_shares(
                tenant_id=tenant_id,
                grantee_kind="character",
                grantee_id=character_id,
            )
        )

    @_observe_latency(
        "lares_retrieval_latency_seconds", RETRIEVAL_LATENCY_BUCKETS
    )
    def _retrieval_scope_weights(self) -> Dict[str, float]:
        """The weights this retrieval ranks with.

        An explicit constructor mapping (or an unset/changed variable) is
        resolved without re-parsing the environment on every call: the raw
        string is compared first, so the hot path costs one comparison.
        """

        if self._scope_weights_fixed:
            return self.scope_weights
        raw = os.environ.get(SCOPE_WEIGHTS_ENV)
        if raw != self._scope_weights_raw:
            self.scope_weights = resolve_scope_weights()
            self._scope_weights_raw = raw
        return self.scope_weights

    def _retrieve_memories(
        self,
        character_id: str,
        branch: str,
        text: str,
        now: float,
        *,
        k: int = 4,
        max_chars: int = 800,
        candidates_out: Optional[List[Dict[str, Any]]] = None,
        pool_out: Optional[List[Any]] = None,
        record: bool = True,
        conversation_id: Optional[str] = None,
        user_id: Optional[str] = None,
    ) -> List[Any]:
        """Retrieve with the hybrid keyword + vector score.

        ``candidates_out`` receives the ranked rows for citations; an
        out-parameter keeps the benchmark harness's override in the path.
        ``pool_out`` receives the pool the ranking actually saw, which is wider
        than the selected rows: consumers that must reason about candidates the
        budget dropped (the conflict note, #464) need that set, not the winners.
        ``record=False`` skips the ``turn_retrievals`` snapshot for callers
        that have no chat turn (the HTTP retrieval route).

        A warm retrieval is keyed on the tenant, the character, the branch, the
        normalized query and the tenant's index epoch (bumped by every memory
        write this process performs), so a write can never serve a ranking that
        predates it. Between writes an entry may serve an order up to one cache
        TTL old (``LARES_CACHE_TTL``, 300s by default) and never longer. A hit
        re-reads every row by id, so a row deleted out of band is never served;
        the missing id sends the caller down the cold path. ``candidates_out``
        callers always take the cold path: they need the ranked rows, not just
        the ids.

        ``conversation_id``/``user_id`` name the reader: when either is known
        the pool is narrowed by ``filter_visible`` before ranking, and the warm
        layer is keyed by that same reader, so a pool cached for one reader can
        never answer for another (#404, #457).

        A live share is derived here too (``shared_scope_ids`` over this
        tenant's rows for this character) and passed to both the repository and
        the ranking. The repository re-checks the tenant and the grantee before
        admitting an id, so this is the source of the set, not its authority.
        """

        scopes = (
            TURN_SCOPES
            if conversation_id is not None or user_id is not None
            else READERLESS_SCOPES
        )
        tenant_id = current_tenant()
        shared_ids = self._shared_scope_ids(tenant_id, character_id)
        # The warm entry is keyed by who asked, not only by what was asked: a
        # pool cached for one reader must never answer for another (#457).
        # A live share is reader state the cache key does not carry, so a read
        # that has one always takes the cold path; granting, revoking and
        # re-granting then show up on the next read instead of after a TTL.
        reader = retrieval_reader(scopes, conversation_id, user_id)
        key = (
            None
            if candidates_out is not None or shared_ids
            else self._retrieval_key(
                character_id, branch, text, k=k, max_chars=max_chars, reader=reader
            )
        )
        warm = self._cached_retrieval(key, character_id, branch, now)
        if warm is not None:
            used, candidate_count = warm
            hit_collector = current_collector()
            if record:
                # The turn still needs its decision record; only the ranked
                # candidate snapshot (the body of turn_retrievals) is skipped,
                # because the hit has no fresh ranking to record.
                self._record_retrieval_decision(
                    character_id,
                    branch,
                    text,
                    k=k,
                    max_chars=max_chars,
                    candidate_count=candidate_count,
                    selected=used,
                    collector=hit_collector,
                )
            if hit_collector is not None:
                # A hit is a retrieval pass too: keep one span so a trace does
                # not lose the step just because the ranking was warm.
                with hit_collector.span(
                    "memory.retrieve",
                    {"k": k, "max_chars": max_chars, "cached": True},
                ) as span:
                    if span is not None:
                        span["attributes"].update(
                            {
                                "candidate_count": candidate_count,
                                "selected_count": len(used),
                                "selected_chars": sum(
                                    len(memory.text) for memory in used
                                ),
                                "dense": False,
                                "relic_ids": [memory.id for memory in used],
                            }
                        )
            return used

        collector = current_collector()
        span_context = (
            collector.span("memory.retrieve", {"k": k, "max_chars": max_chars})
            if collector is not None
            else contextlib.nullcontext()
        )
        with span_context as span:
            pool = self.repo.list_memories(
                character_id,
                branch,
                shared_ids=shared_ids,
                tenant_id=tenant_id,
            )
            query_embedding = self._embed_query(text)
            embeddings: Dict[str, List[float]] = {}
            if query_embedding:
                embeddings = self._stored_embeddings(
                    [memory.id for memory in pool]
                )
            used, candidates = retrieve_with_candidates(
                pool,
                text,
                now,
                k=k,
                max_chars=max_chars,
                branch=branch,
                query_embedding=query_embedding,
                embeddings=embeddings,
                as_of=now,
                scopes=scopes,
                character_id=character_id,
                conversation_id=conversation_id,
                user_id=user_id,
                shared_ids=shared_ids,
                pool_out=pool_out,
                scope_weights=self._retrieval_scope_weights(),
                # P15a-1: the prompt path fuses BM25, dense and quality by
                # RRF. The pure `retrieve*` defaults stay on the legacy
                # arithmetic so parity replays keep their exact order.
                fusion=True,
                # P15a-2: only when the operator configured a reranker; the
                # port falls back to fusion order on any failure.
                rerank=self.reranker,
                mmr_lambda=self.mmr_lambda,
            )
            for memory in used:
                self.repo.save_memory(memory)
            if record:
                self._record_retrieval(
                    text,
                    candidates,
                    candidate_count=len(pool),
                    dense=bool(query_embedding),
                )
                self._record_retrieval_decision(
                    character_id,
                    branch,
                    text,
                    k=k,
                    max_chars=max_chars,
                    candidate_count=len(pool),
                    selected=used,
                    collector=collector,
                )
            self._remember_retrieval(key, used, now)
            if span is not None:
                span["attributes"].update(
                    {
                        "candidate_count": len(pool),
                        "selected_count": len(used),
                        "selected_chars": sum(len(memory.text) for memory in used),
                        "dense": bool(query_embedding),
                        "relic_ids": [memory.id for memory in used],
                        "scores": [
                            round(
                                memory_score(
                                    memory,
                                    text,
                                    now,
                                    query_embedding=query_embedding,
                                    embeddings=embeddings,
                                ),
                                6,
                            )
                            for memory in used
                        ],
                    }
                )
        if candidates_out is not None:
            candidates_out.extend(candidates)
        return used

    def _record_retrieval(
        self,
        query: str,
        candidates: List[Dict[str, Any]],
        *,
        candidate_count: int,
        dense: bool,
    ) -> None:
        """Persist the bounded inspection snapshot for the active turn.

        The snapshot is evidence for citations, so a write failure is counted
        but never allowed to fail the chat turn. When there is no active turn
        collector (CLI retrieval, benchmarks) there is nothing to attach it to.
        """

        collector = current_collector()
        if collector is None or not collector.turn_id:
            return
        save = getattr(self.repo, "save_turn_retrieval", None)
        if save is None:
            return
        now = float(collector.created_at or self.now())
        persisted = [
            {
                key: value
                for key, value in candidate.items()
                if key not in ("text", "text_truncated")
            }
            for candidate in candidates
            if isinstance(candidate, dict)
        ]
        record = {
            "turn_id": collector.turn_id,
            "tenant_id": collector.tenant_id or current_tenant(),
            "user_id": collector.user_id,
            "conversation_id": collector.conversation_id,
            "turn": int(collector.turn or 0),
            "query_hash": hashlib.sha256(
                (query or "").encode("utf-8")
            ).hexdigest(),
            "candidate_count": max(0, int(candidate_count)),
            "selected_count": sum(
                1 for candidate in candidates if candidate.get("selected")
            ),
            "truncated": int(candidate_count) > len(candidates),
            "dense": bool(dense),
            "candidates": persisted,
            "created_at": now,
            "updated_at": now,
        }
        try:
            save(record)
        except Exception:
            self.metrics.inc(
                "lares_retrieval_dropped_total", labels={"reason": "write_failed"}
            )

    def retrieve(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Rank a character's relics for a query (the dsh plugin's read path).

        This is the same ranking chat uses: ``_retrieve_memories`` delegates to
        ``memory.retrieve_with_candidates``. It deliberately does *not* persist
        a ``turn_retrieval`` snapshot: an HTTP collector's turn id is
        ``http:<span>``, not a chat turn, and a snapshot keyed by it would be a
        row no turn can ever read. The trace span still records the selection.
        """

        character = self._require_character(
            require_str(payload, "character_id", max_length=MAX_USER_ID)
        )
        query = require_str(payload, "query", max_length=MAX_TEXT)
        top_k = require_int(
            payload, "top_k", minimum=1, maximum=50, default=8
        )
        budget_tokens = require_int(
            payload, "budget_tokens", minimum=1, maximum=20_000, default=800
        )
        branch = optional_str(payload, "branch", max_length=MAX_NAME) or "main"
        max_chars = budget_tokens * CHARS_PER_TOKEN
        # Optional because an MCP/API query can have no turn behind it; when
        # named, the read narrows exactly as a chat turn's does (#404).
        conversation_id = optional_str(
            payload, "conversation_id", max_length=MAX_USER_ID
        )
        reader_id = optional_str(payload, "user_id", max_length=MAX_USER_ID)
        self._require_named_reader(conversation_id, reader_id)
        candidates: List[Dict[str, Any]] = []
        considered: List[Any] = []
        used = self._retrieve_memories(
            character["id"],
            branch,
            query,
            self.now(),
            k=top_k,
            max_chars=max_chars,
            candidates_out=candidates,
            pool_out=considered,
            record=False,
            conversation_id=conversation_id,
            user_id=reader_id,
        )
        by_id = {memory.id: memory for memory in used}
        selected = [
            candidate
            for candidate in candidates
            if candidate.get("selected")
            and str(candidate.get("memory_id")) in by_id
        ]
        items = []
        for candidate in selected:
            memory = by_id[str(candidate["memory_id"])]
            items.append(
                {
                    **memory.to_dict(),
                    "score": candidate.get("score"),
                    "components": candidate.get("components"),
                    "matched_terms": candidate.get("matched_terms"),
                    "reason": candidate.get("reason"),
                    "rank": candidate.get("rank"),
                }
            )
        citations = []
        for candidate in selected:
            citation = {
                field: candidate.get(field) for field in PUBLIC_CITATION_FIELDS
            }
            memory = by_id[str(candidate["memory_id"])]
            citation.update(
                {
                    "kind": memory.kind,
                    "status": memory.status,
                    "branch_id": memory.branch_id,
                    "source_turn": candidate.get("source_turn"),
                    "source_id": candidate.get("source_id"),
                    "rank": candidate.get("rank"),
                }
            )
            citations.append(citation)
        return {
            "character_id": character["id"],
            "query": query,
            "branch": branch,
            "top_k": top_k,
            "budget_tokens": budget_tokens,
            "max_chars": max_chars,
            "items": items,
            # ``relics`` is the same list under the name the MCP tools expose
            # (#51); keeping both avoids two divergent read paths.
            "relics": items,
            "citations": citations,
            # #464: a disagreement is stated, not ranked away. The note spans
            # the pool the ranking saw, not the rows that survived it: two
            # scopes that disagree are worth saying even when one of them lost
            # its slot to ``top_k`` or to the character budget.
            "conflicts": memory_conflicts(considered),
        }

    def memory_tool_search(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """``relic_search``: the chat read, wrapped in the tool envelope.

        Delegating to ``self.retrieve`` is the point, not a shortcut: a tool
        that ranked its own pool would drift from chat, and the diff test that
        pins both to the same ids would stop meaning anything. The call is
        audited by argument hash, never by query text.
        """

        started = time.monotonic()
        call_id = (
            optional_str(payload, "call_id", max_length=memory_tools.MAX_CALL_ID)
            or memory_tools.new_call_id()
        )
        arguments = {
            key: payload[key]
            for key in ("character_id", "query", "top_k", "budget_tokens",
                        "branch", "conversation_id", "user_id")
            if key in payload
        }
        try:
            result = self.retrieve(payload)
        except ApiError as error:
            self._record_tool_call(
                "search", call_id, arguments, "rejected", started,
                reason=error.code,
            )
            raise
        ids = [str(item["id"]) for item in result["items"]]
        self._record_tool_call(
            "search", call_id, arguments, "not_written", started, memory_ids=ids
        )
        return memory_tools.envelope(
            tool="search",
            decision="not_written",
            call_id=call_id,
            reason="returned %d relics" % len(ids),
            memories=result["items"],
            citations=result["citations"],
            branch=result["branch"],
            conflicts=result["conflicts"],
        )

    def memory_tool_write(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """``relic_write``: the extraction pipeline behind an agent call.

        Turn, text and provenance go to ``plan_writes``/``_apply_plan``.
        """

        started = time.monotonic()
        call_id = (
            optional_str(payload, "call_id", max_length=memory_tools.MAX_CALL_ID)
            or memory_tools.new_call_id()
        )
        arguments = {
            key: payload[key]
            for key in ("character_id", "kind", "text", "source_turn",
                        "source_turn_id", "source_id", "evidence", "user_id")
            if key in payload
        }
        def answered(decision: str, reason: str, **extra: Any) -> Dict[str, Any]:
            # Name the relic the call touched, like the search handler does: a
            # row with ``memory_ids: []`` cannot be correlated afterwards, and
            # the per-turn write cap counts accepted rows by turn *and* relic.
            memory = extra.get("memory")
            memory_id = extra.get("memory_id")
            if memory_id is None and isinstance(memory, dict):
                memory_id = memory.get("id")
            self._record_tool_call(
                "write", call_id, arguments, decision, started, reason=reason,
                memory_ids=[str(memory_id)] if memory_id else (),
                turn=extra.get("turn"),
                writes_this_turn=extra.get("writes_this_turn"),
                session_id=extra.get("conversation_id"),
            )
            return memory_tools.envelope(
                tool="write", decision=decision, call_id=call_id, reason=reason,
                **extra,
            )

        character = self._require_character(
            require_str(payload, "character_id", max_length=MAX_USER_ID)
        )
        kind = ensure_allowed(
            require_str(payload, "kind", max_length=MAX_NAME), KINDS, "kind"
        )
        text = require_str(payload, "text", max_length=MAX_TEXT)
        evidence = payload.get("evidence")
        reason = evidence_error(evidence)
        if reason is not None:
            return answered("rejected", reason)
        raw_turn = payload.get("source_turn", payload.get("source_turn_id"))
        if isinstance(raw_turn, bool) or not isinstance(raw_turn, (int, str)):
            return answered("rejected", "source_turn_missing")

        caller = self._member_scope()
        declared = optional_str(payload, "user_id", max_length=MAX_USER_ID)
        if caller is not None and declared is not None and declared != caller:
            raise ApiError(403, "forbidden", "user_id does not match the caller")
        try:
            if isinstance(raw_turn, int):
                conversation, turn, source_id = self._resolve_turn_number(
                    character["id"],
                    raw_turn,
                    optional_str(payload, "source_id", max_length=MAX_USER_ID),
                    caller,
                    declared,
                )
            else:
                conversation, turn, source_id = self._resolve_source_turn(
                    character["id"], raw_turn
                )
        except ApiError as error:
            if error.status == 403:
                self._record_tool_call(
                    "write", call_id, arguments, "rejected", started,
                    reason=error.code,
                )
                raise
            return answered("rejected", error.code)

        owner = str(conversation.get("user_id") or "")
        if caller is not None and owner and owner != caller:
            self._record_tool_call(
                "write", call_id, arguments, "rejected", started,
                reason="forbidden",
            )
            raise ApiError(403, "forbidden", "user_id does not match the caller")
        if declared is not None and owner and owner != declared:
            return answered("rejected", "source_turn_belongs_to_another_user")
        if int(evidence.get("turn")) != turn:
            # The span and the cited turn must be the same event; accepting a
            # span from another turn would store a proof of the wrong thing.
            return answered("rejected", "evidence_turn_mismatch")
        if screen(text, self.policy)["action"] == "block":
            return answered("rejected", "policy_blocked")

        conversation_id = str(conversation["id"])
        user_id = owner or caller or "keeper"
        branch = str(conversation.get("branch_id") or "main")
        tenant_id = current_tenant()
        novel_turn = {"turn": turn, "conversation_id": conversation_id}
        # One critical section covers the count, the write and the audit row that
        # the next count reads. Ending it at the write would let two callers read
        # the same pre-append count and both take the last slot.
        with self._tool_write_lock:
            writes = self._tool_writes_this_turn(conversation_id, turn)
            if writes >= self.tool_writes_per_turn:
                return answered(
                    "capped",
                    "per-turn write cap of %d reached" % self.tool_writes_per_turn,
                    writes_this_turn=writes,
                    **novel_turn,
                )
            plan = plan_writes(
                self.repo.list_memories(
                    character["id"], branch=branch, tenant_id=tenant_id
                ),
                [{"kind": kind, "text": text, "evidence": dict(evidence)}],
                branch_id=branch,
                source_turn=turn,
                source_id=source_id,
                created_at=self.now(),
                meta={
                    "character_id": character["id"],
                    "user_id": user_id,
                    "conversation_id": conversation_id,
                    "source": "tool",
                },
            )
            rejected = next(
                (row for row in plan.decisions if row.action == "rejected"), None
            )
            if rejected is not None:
                return answered("rejected", rejected.reason_code)
            if not plan.writes and not plan.superseded:
                skipped = plan.decisions[0] if plan.decisions else None
                return answered(
                    "not_written",
                    skipped.reason_code if skipped is not None else "no_change",
                    memory_id=skipped.memory_id if skipped is not None else None,
                    writes_this_turn=writes,
                    **novel_turn,
                )
            sensitive = sorted(
                {"pii:" + str(row["pii_class"]) for row in detect_pii(text)}
                | {
                    "evidence:pii:" + str(row["pii_class"])
                    for row in detect_pii(str(evidence.get("text") or ""))
                }
            )
            if plan.superseded:
                sensitive.append("supersedes:%d" % len(plan.superseded))
            if sensitive:
                # Nothing is written and the plan is discarded: a person must
                # approve storing PII or replacing a relic, and the approval
                # replays the request rather than a stale in-memory plan.
                approval = self.repo.save_memory_approval(
                    {
                        "tenant_id": tenant_id,
                        "user_id": user_id,
                        "character_id": character["id"],
                        "tool": "write",
                        "payload": {
                            "call_id": call_id,
                            "character_id": character["id"],
                            "user_id": user_id,
                            "conversation_id": conversation_id,
                            "branch_id": branch,
                            "source_turn": turn,
                            "source_id": source_id,
                            "kind": kind,
                            "text": text,
                            "evidence": dict(evidence),
                        },
                    }
                )
                return answered(
                    "pending_approval",
                    "; ".join(sensitive),
                    # A pending write can still land, so it takes a slot: the
                    # next call reads this count and the loop stops here too.
                    writes_this_turn=writes + 1,
                    approval_id=approval["id"],
                    provenance={
                        "source_turn": turn,
                        "source_id": source_id,
                        "conversation_id": conversation_id,
                    },
                    **novel_turn,
                )
            record = ExtractionRecord(
                conversation_id=conversation_id,
                character_id=character["id"],
                user_id=user_id,
                branch_id=branch,
                turn=turn,
                text=text,
                source_id=source_id,
                tenant_id=tenant_id,
                created_at=self.now(),
            )
            self._apply_plan(plan, record)
            memory = plan.writes[0] if plan.writes else None
            if memory is None:
                return answered(
                    "not_written",
                    "no_change",
                    writes_this_turn=writes,
                    **novel_turn,
                )
            return answered(
                "written",
                "written from turn provenance",
                memory_id=memory.id,
                provenance={
                    "source_turn": turn,
                    "source_id": source_id,
                    "conversation_id": conversation_id,
                },
                memory=memory.to_dict(),
                writes_this_turn=writes + 1,
                **novel_turn,
            )

    def _tool_writes_this_turn(self, conversation_id: str, turn: int) -> int:
        """Accepted write-tool calls for one turn, read from the newest event.

        Every write event records the count it leaves behind, so the newest
        event of the turn answers the question in one page, and the lock can
        hold the read, the write and the append together. Older rows (written
        before the count was stored) are counted in place instead. A page that
        cannot reach the turn boundary refuses to guess and answers the cap: a
        loop budget that can be reset by cheap traffic is not a budget.
        """

        page = self.repo.list_events(
            session_id=conversation_id,
            event_type=memory_tools.TOOL_EVENT_TYPE,
            limit=MAX_TOOL_EVENT_SCAN,
        )
        counted = 0
        saw_turn = False
        for event in page:
            payload = event.get("payload") or {}
            if payload.get("tool") not in ("write", "correct", "forget"):
                # A correction writes a relic for the turn it corrects, and a
                # deletion is destructive, so both are charged and counted
                # like a write.
                continue
            event_turn = payload.get("turn")
            if event_turn is None:
                continue
            event_turn = int(event_turn)
            if event_turn < int(turn):
                return counted
            if event_turn > int(turn):
                continue
            saw_turn = True
            recorded = payload.get("writes_this_turn")
            if recorded is not None:
                return int(recorded)
            if payload.get("decision") in memory_tools.WRITE_DECISIONS:
                counted += 1
        if saw_turn:
            if len(page) >= MAX_TOOL_EVENT_SCAN:
                # A full page of legacy rows: the older boundary is out of reach.
                return self.tool_writes_per_turn
            return counted
        if page and int(
            (page[-1].get("payload") or {}).get("turn") or 0
        ) > int(turn):
            # Filled with a later turn's calls: the boundary is out of reach.
            return self.tool_writes_per_turn
        return 0

    def memory_tool_correct(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """``relic_correct``: a superseding relic a person approves first.

        ``correct_memory`` owns the rule (new relic carries ``corrected_from``,
        the old one becomes ``superseded``, the new one inherits the original
        provenance), but a correction always supersedes and can carry PII, the
        two things the write tool makes a person approve. So this tool takes the
        same gate: it validates the request, records a ``pending_approval`` row
        and lets ``POST /v1/tools/approvals/{id}`` replay it. A missing id is an
        honest ``rejected`` answer, not a 404 that hides the tool contract.
        """

        started = time.monotonic()
        call_id = (
            optional_str(payload, "call_id", max_length=memory_tools.MAX_CALL_ID)
            or memory_tools.new_call_id()
        )
        arguments = {
            key: payload[key]
            for key in ("memory_id", "text", "call_id")
            if key in payload
        }

        def answered(decision: str, reason: str, **extra: Any) -> Dict[str, Any]:
            memory_id = extra.get("memory_id")
            self._record_tool_call(
                "correct", call_id, arguments, decision, started, reason=reason,
                memory_ids=[str(memory_id)] if memory_id else (),
                turn=extra.get("turn"),
                writes_this_turn=extra.get("writes_this_turn"),
                session_id=extra.get("conversation_id"),
            )
            return memory_tools.envelope(
                tool="correct", decision=decision, call_id=call_id, reason=reason,
                **extra,
            )

        try:
            old = self._correction_target(
                require_str(payload, "memory_id", max_length=MAX_USER_ID),
                require_str(payload, "text", max_length=MAX_TEXT),
            )
        except ApiError as error:
            if error.status in (403, 404):
                return answered("rejected", error.code)
            raise
        text = require_str(payload, "text", max_length=MAX_TEXT)
        tenant_id = current_tenant()
        character_id = str(old.meta.get("character_id") or "")
        conversation_id = str(old.meta.get("conversation_id") or "")
        turn = old.source_turn
        # A correction always supersedes, and the replacement text can carry
        # PII: both are approval-gated on the write tool, so they are here too.
        sensitive = sorted(
            {"pii:" + str(row["pii_class"]) for row in detect_pii(text)}
            | {"supersedes:1"}
        )
        writes = 0
        # The claim, the charge and the write are one critical section, like the
        # write tool: a correction writes a relic for the turn it corrects.
        with self._tool_write_lock:
            if conversation_id and turn is not None:
                writes = self._tool_writes_this_turn(conversation_id, turn)
                if writes >= self.tool_writes_per_turn:
                    return answered(
                        "capped",
                        "per-turn write cap of %d reached"
                        % self.tool_writes_per_turn,
                        writes_this_turn=writes,
                        turn=turn,
                        conversation_id=conversation_id,
                    )
            approval = self.repo.save_memory_approval(
                {
                    "tenant_id": tenant_id,
                    "user_id": str(old.meta.get("user_id") or ""),
                    "character_id": character_id,
                    "tool": "correct",
                    "payload": {
                        "call_id": call_id,
                        "memory_id": old.id,
                        "text": text,
                        "character_id": character_id,
                        "user_id": str(old.meta.get("user_id") or ""),
                        "conversation_id": conversation_id,
                        "branch_id": old.branch_id,
                        "source_turn": turn,
                        "source_id": old.source_id,
                    },
                }
            )
            return answered(
                "pending_approval",
                "; ".join(sensitive),
                writes_this_turn=writes + 1,
                approval_id=approval["id"],
                memory_id=old.id,
                turn=turn,
                conversation_id=conversation_id,
                provenance={
                    "source_turn": turn,
                    "source_id": old.source_id,
                    "corrected_from": old.id,
                },
            )

    def _correction_target(self, memory_id: str, text: str) -> Memory:
        """Validate one correction without writing: the guards ``correct`` has."""

        old = self.repo.get_memory(memory_id, tenant_id=current_tenant())
        if old is None:
            raise ApiError(404, "not_found", "memory not found")
        character_id = old.meta.get("character_id")
        if current_principal() and character_id:
            self._require_character(str(character_id))
        caller = self._member_scope()
        owner = str(old.meta.get("user_id") or "")
        if caller is not None and owner and owner != caller:
            raise ApiError(404, "not_found", "memory not found")
        return old

    def memory_tool_forget(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """``relic_forget``: destructive, so it needs confirmation *and* admin.

        A call that passes ``confirm=true`` without the admin role is refused
        with 403. A call without confirmation records a pending approval and
        leaves the relic untouched; an admin resolves it through ``POST
        /v1/tools/approvals/{id}``, so the request is not a dead end. Deleting
        spends the same turn budget as a write: a loop the cap already stopped
        cannot keep deleting, and the slot is charged with the deletion.
        """

        started = time.monotonic()
        call_id = (
            optional_str(payload, "call_id", max_length=memory_tools.MAX_CALL_ID)
            or memory_tools.new_call_id()
        )
        memory_id = require_str(payload, "memory_id", max_length=MAX_USER_ID)
        arguments = {
            key: payload[key]
            for key in ("memory_id", "confirm", "call_id")
            if key in payload
        }
        confirmed = payload.get("confirm") is True
        if confirmed:
            try:
                require_role("admin")
            except Forbidden:
                self._record_tool_call(
                    "forget", call_id, arguments, "rejected", started,
                    reason="forbidden",
                )
                raise
        memory = self.repo.get_memory(memory_id, tenant_id=current_tenant())
        if memory is None:
            self._record_tool_call(
                "forget", call_id, arguments, "rejected", started,
                reason="not_found",
            )
            return memory_tools.envelope(
                tool="forget", decision="rejected", call_id=call_id,
                reason="not_found",
            )
        conversation_id = str(memory.meta.get("conversation_id") or "")
        turn = memory.source_turn
        reasons = ["confirm_required"]
        if "admin" not in current_roles():
            reasons.append("admin_required")
        # The budget read, the deletion and the audit row are one critical
        # section, like the write tool: two callers cannot both spend the last
        # slot of a turn.
        with self._tool_write_lock:
            writes = (
                self._tool_writes_this_turn(conversation_id, turn)
                if conversation_id and turn is not None
                else 0
            )
            if writes >= self.tool_writes_per_turn:
                capped = "per-turn write cap of %d reached" % (
                    self.tool_writes_per_turn,
                )
                self._record_tool_call(
                    "forget", call_id, arguments, "capped", started,
                    reason=capped,
                    turn=turn,
                    writes_this_turn=writes,
                    session_id=conversation_id or None,
                )
                return memory_tools.envelope(
                    tool="forget", decision="capped", call_id=call_id,
                    reason=capped, writes_this_turn=writes,
                )
            if confirmed:
                try:
                    self.delete_memory(memory_id)
                except ApiError as error:
                    self._record_tool_call(
                        "forget", call_id, arguments, "rejected", started,
                        reason=error.code,
                    )
                    if error.status == 404:
                        return memory_tools.envelope(
                            tool="forget", decision="rejected", call_id=call_id,
                            reason=error.code,
                        )
                    raise
                self._record_tool_call(
                    "forget", call_id, arguments, "written", started,
                    memory_ids=[memory_id], reason="forgotten",
                    turn=turn, writes_this_turn=writes + 1,
                    session_id=conversation_id or None,
                )
                return memory_tools.envelope(
                    tool="forget",
                    decision="written",
                    call_id=call_id,
                    reason="forgotten",
                    memory_id=memory_id,
                    writes_this_turn=writes + 1,
                )
            approval = self.repo.save_memory_approval(
                {
                    "tenant_id": current_tenant(),
                    "user_id": str(memory.meta.get("user_id") or ""),
                    "character_id": str(memory.meta.get("character_id") or ""),
                    "tool": "forget",
                    "payload": {
                        "call_id": call_id,
                        "memory_id": memory_id,
                        "character_id": str(memory.meta.get("character_id") or ""),
                        "user_id": str(memory.meta.get("user_id") or ""),
                        "conversation_id": conversation_id,
                        "branch_id": memory.branch_id,
                        "source_turn": turn,
                        "source_id": memory.source_id,
                    },
                }
            )
            self._record_tool_call(
                "forget", call_id, arguments, "pending_approval", started,
                memory_ids=[memory_id], reason=";".join(reasons),
                turn=turn, writes_this_turn=writes + 1,
                session_id=conversation_id or None,
            )
            return memory_tools.envelope(
                tool="forget",
                decision="pending_approval",
                call_id=call_id,
                reason=";".join(reasons),
                memory_id=memory_id,
                approval_id=approval["id"],
                writes_this_turn=writes + 1,
            )

    def resolve_tool_approval(
        self, approval_id: str, payload: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Resolve one pending tool approval; only the winner executes it.

        The store transition is the claim: ``resolve_memory_approval`` turns
        ``pending`` into ``approved`` for exactly one caller, so a retry or a
        second admin cannot write twice. An expired row is never replayed.
        """

        require_role("admin")
        status = require_str(payload, "status", max_length=16)
        if status not in ("approved", "denied"):
            raise ApiError(400, "bad_request", "status must be approved or denied")
        tenant_id = current_tenant()
        approval = self.repo.get_memory_approval(approval_id, tenant_id=tenant_id)
        if approval is None:
            raise ApiError(404, "not_found", "approval not found")
        payload = approval.get("payload") or {}
        call_id = str(payload.get("call_id") or approval_id)
        started = time.monotonic()
        turn = payload.get("source_turn")
        turn = int(turn) if isinstance(turn, int) and not isinstance(turn, bool) else None
        conversation_id = payload.get("conversation_id")

        def answered(decision: str, reason: str, **extra: Any) -> Dict[str, Any]:
            return memory_tools.envelope(
                tool=approval["tool"],
                decision=decision,
                call_id=call_id,
                reason=reason,
                approval_id=approval_id,
                **extra,
            )

        def audited(decision: str, reason: str, writes: int, **extra: Any):
            # A resolution is a tool decision like any other: the audit row is
            # what the next call's cap reads, and what an operator can correlate
            # with the pending row it settles.
            memory_id = extra.get("memory_id")
            self._record_tool_call(
                str(approval["tool"]),
                call_id,
                {},
                decision,
                started,
                memory_ids=[str(memory_id)] if memory_id else (),
                reason=reason,
                turn=turn,
                writes_this_turn=writes,
                session_id=str(conversation_id) if conversation_id else None,
            )
            return answered(decision, reason, **extra)

        # The claim and the replay are one critical section: a concurrent tool
        # write in the same turn must not read a count that predates this row.
        with self._tool_write_lock:
            writes = (
                self._tool_writes_this_turn(str(conversation_id), turn)
                if conversation_id and turn is not None
                else 0
            )
            resolved = self.repo.resolve_memory_approval(
                approval_id, tenant_id, status, self.now()
            )
            if resolved is None:
                current = self.repo.get_memory_approval(
                    approval_id, tenant_id=tenant_id
                ) or approval
                reason = (
                    "expired" if current["status"] == "expired" else "already_resolved"
                )
                return audited(
                    "not_written", reason, writes,
                    approval_status=current["status"],
                )
            if status == "denied":
                return audited(
                    "not_written", "denied", writes, approval_status="denied"
                )
            if resolved["tool"] == "write":
                memory_id, reason = self._apply_approved_write(resolved)
            elif resolved["tool"] == "correct":
                memory_id, reason = self._apply_approved_correction(resolved)
            elif resolved["tool"] == "forget":
                memory_id, reason = self._apply_approved_forget(resolved)
            else:
                return audited(
                    "not_written", "unsupported_tool", writes,
                    approval_status="approved",
                )
            # The pending answer already took this slot, so the replay uses it
            # instead of charging the turn twice.
            provenance = {
                "source_turn": resolved["payload"].get("source_turn"),
                "source_id": resolved["payload"].get("source_id"),
                "conversation_id": resolved["payload"].get("conversation_id"),
            }
            if resolved["tool"] == "correct":
                provenance["corrected_from"] = resolved["payload"].get("memory_id")
            return audited(
                "written" if memory_id else "not_written",
                reason,
                writes,
                approval_status="approved",
                memory_id=memory_id,
                provenance=provenance,
            )

    def _apply_approved_write(
        self, approval: Dict[str, Any]
    ) -> Tuple[Optional[str], str]:
        """Replay one approved write through the pipeline; never bypasses it."""

        payload = approval.get("payload") or {}
        tenant_id = str(approval["tenant_id"])
        character_id = str(payload.get("character_id") or "")
        conversation = self.repo.get_conversation(
            str(payload.get("conversation_id") or ""), tenant_id=tenant_id
        )
        if conversation is None or conversation.get("character_id") != character_id:
            return None, "conversation_gone"
        turn = int(payload.get("source_turn") or 0)
        branch = str(payload.get("branch_id") or conversation.get("branch_id") or "main")
        text = str(payload.get("text") or "")
        evidence = payload.get("evidence")
        if evidence_error(evidence) is not None or not text:
            return None, "payload_invalid"
        existing = self.repo.list_memories(
            character_id, branch=branch, tenant_id=tenant_id
        )
        plan = plan_writes(
            existing,
            [{"kind": payload.get("kind"), "text": text, "evidence": evidence}],
            branch_id=branch,
            source_turn=turn,
            source_id=payload.get("source_id"),
            created_at=self.now(),
            meta={
                "character_id": character_id,
                "user_id": payload.get("user_id"),
                "conversation_id": conversation["id"],
                "source": "tool",
            },
        )
        if not plan.writes and not plan.superseded:
            skipped = plan.decisions[0] if plan.decisions else None
            return (
                skipped.memory_id if skipped is not None else None,
                skipped.reason_code if skipped is not None else "no_change",
            )
        record = ExtractionRecord(
            conversation_id=str(conversation["id"]),
            character_id=character_id,
            user_id=str(payload.get("user_id") or "keeper"),
            branch_id=branch,
            turn=turn,
            text=text,
            source_id=str(payload.get("source_id") or ""),
            tenant_id=tenant_id,
            created_at=self.now(),
        )
        self._apply_plan(plan, record)
        memory = plan.writes[0] if plan.writes else None
        return (memory.id if memory is not None else None, "written from turn provenance")

    def _apply_approved_correction(
        self, approval: Dict[str, Any]
    ) -> Tuple[Optional[str], str]:
        """Replay one approved correction; the supersede rule still owns it."""

        payload = approval.get("payload") or {}
        memory_id = str(payload.get("memory_id") or "")
        text = str(payload.get("text") or "")
        if not memory_id or not text:
            return None, "payload_invalid"
        try:
            self._correction_target(memory_id, text)
            result = self.correct_memory(memory_id, {"text": text})
        except ApiError as error:
            return None, error.code
        return str(result["memory"]["id"]), "corrected"

    def _apply_approved_forget(
        self, approval: Dict[str, Any]
    ) -> Tuple[Optional[str], str]:
        """Replay one approved forget: the deletion stays the only writer."""

        payload = approval.get("payload") or {}
        memory_id = str(payload.get("memory_id") or "")
        if not memory_id:
            return None, "payload_invalid"
        try:
            self.delete_memory(memory_id)
        except ApiError as error:
            return None, error.code
        return memory_id, "forgotten"

    def _record_tool_call(
        self,
        tool: str,
        call_id: str,
        arguments: Dict[str, Any],
        decision: str,
        started: float,
        *,
        memory_ids: Sequence[str] = (),
        reason: Optional[str] = None,
        turn: Optional[int] = None,
        writes_this_turn: Optional[int] = None,
        session_id: Optional[str] = None,
    ) -> None:
        """Append the audit event; the argument itself never enters the row."""

        self.repo.append_event(
            {
                "type": memory_tools.TOOL_EVENT_TYPE,
                "payload": memory_tools.event_payload(
                    tool=tool,
                    call_id=call_id,
                    decision=decision,
                    arguments=arguments,
                    latency_ms=(time.monotonic() - started) * 1000.0,
                    memory_ids=memory_ids,
                    reason=reason,
                    turn=turn,
                    writes_this_turn=writes_this_turn,
                ),
                "session_id": session_id,
                "created_at": self.now(),
            }
        )

    def _attribution(
        self,
        reply: str,
        candidates: Optional[List[Dict[str, Any]]],
        prompt_ids: Set[str],
        branch: str,
    ) -> Dict[str, Any]:
        """Cite the prompt-scoped relics behind a delivered reply (#255).

        A row may be cited only if it was ``selected``, its id is one of the
        memories the gateway saw, and it belongs to this branch; the payload is
        projected to the public snapshot fields.
        """

        allowed = [
            candidate
            for candidate in candidates or []
            if str(candidate.get("memory_id")) in prompt_ids
            and candidate.get("selected")
            and candidate.get("branch_id") == branch
        ]
        try:
            grounded = ground_reply(reply, allowed)
        except Exception:  # noqa: BLE001 - attribution never costs a turn
            self.metrics.inc("lares_grounding_failed_total")
            return self._unavailable_grounding()
        if not _servable_grounding(grounded):
            # A malformed record fails the turn exactly like a raise (#291).
            self.metrics.inc("lares_grounding_failed_total")
            return self._unavailable_grounding()
        citations = [
            {field: citation.get(field) for field in PUBLIC_CITATION_FIELDS}
            for citation in grounded["citations"]
            if str(citation.get("memory_id")) in prompt_ids
        ]
        return {"citations": citations, "grounding": grounded["grounding"]}

    def _fixed_record(
        self, status: str, decision_id: Optional[str], input_hash: Optional[str]
    ) -> Dict[str, Any]:
        """A same-shaped record for a reply the scorer did not score (#291 B1)."""

        return {
            "citations": [],
            "grounding": {
                "decision_id": decision_id,
                "input_hash": input_hash,
                "policy": GROUNDING_POLICY,
                "policy_version": GROUNDING_POLICY_VERSION,
                "model": "none",
                "threshold": SUPPORT_THRESHOLD,
                "ambiguous_floor": AMBIGUOUS_FLOOR,
                "status": status,
                "claims": 0,
                "supported": 0,
                "unsupported": 0,
                "support_rate": 0.0,
                "sentences": [],
            },
        }

    def _no_claims(self, reply: str) -> Dict[str, Any]:
        """Attribution for a safety reply, which is never scored (#255, B1/F1).

        The crisis template is fixed policy, never routed through the scorer.
        """

        input_hash = hashlib.sha256((reply or "").encode("utf-8")).hexdigest()
        decision_id = hashlib.sha256(
            json.dumps(
                {
                    "reply_hash": input_hash,
                    "candidates": [],
                    "policy": GROUNDING_POLICY,
                    "version": GROUNDING_POLICY_VERSION,
                },
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest()
        return self._fixed_record("no_claims", decision_id, input_hash)

    def _unavailable_grounding(self) -> Dict[str, Any]:
        """Same-shaped record for a scorer that failed (#291 review B1)."""

        return self._fixed_record("unavailable", None, None)

    def _record_crisis(
        self, context: Dict[str, Any], crisis: Any
    ) -> None:
        """Append the post-incident record and count the escalation.

        The record carries the input hash, severity, region and resource ids,
        never the message text. It travels through ``_append_event`` so the
        configured crisis webhook is the human handoff; the record itself is
        erased with the subject because it names ``user_id``.
        """

        if crisis is None:
            return
        self.metrics.inc(
            "lares_crisis_escalations_total",
            labels={"severity": crisis.severity},
        )
        self._append_event(
            CRISIS_EVENT_TYPE,
            escalation_payload(
                context["user_id"],
                crisis,
                context["text"],
                conversation_id=context["conversation"]["id"],
                turn=context["turn"],
                now=self.now(),
            ),
            session_id=context["conversation"]["id"],
        )

    def _crisis_reply(self, context: Dict[str, Any]) -> str:
        """The fixed reply for a support turn, with its regional resources."""

        crisis = context.get("crisis")
        return crisis_reply(crisis) if crisis is not None else SUPPORT_REPLY

    def _screen_reply(self, reply: str) -> Tuple[str, Dict[str, Any]]:
        """Enforce the output-side policy. Returns (delivered_text, verdict)."""

        verdict = screen(reply, self.policy)
        if verdict["action"] == "block":
            return POLICY_FALLBACK_REPLY, verdict
        if verdict["action"] == "support":
            crisis = classify_crisis(reply, verdict, region=self.policy.region)
            return (
                crisis_reply(crisis) if crisis is not None else SUPPORT_REPLY,
                verdict,
            )
        return reply, verdict

    # --------------------------------------------------------------- extraction
    def _extraction_record(
        self, context: Dict[str, Any], turn: int, now: Optional[float] = None
    ) -> ExtractionRecord:
        parent = current_trace()
        return ExtractionRecord(
            conversation_id=context["conversation"]["id"],
            character_id=context["character"]["id"],
            user_id=context["user_id"],
            branch_id=context["branch"],
            turn=turn,
            text=context["text"],
            source_id=context["user_message"]["id"],
            trace_id=current_trace_id(),
            tenant_id=current_tenant(),
            sampled=parent.sampled if parent is not None else True,
            created_at=self.now() if now is None else float(now),
            parent_span_id=(
                current_collector().current_span_id()
                if current_collector() is not None
                else (parent.span_id if parent is not None else None)
            ),
            canary=context.get("canary"),
        )

    def _plan_extraction(self, record: ExtractionRecord) -> WritePlan:
        """Plan the write pipeline without applying it.

        Do-not-remember rules are admission control, so they are applied to the
        extracted candidates **before** reconciliation: a blocked candidate can
        neither be written nor supersede an existing preference. Rejected rows
        keep a hash and the rule id, never the candidate text.
        """

        candidates = self.extractor.extract(
            record.text,
            turn=record.turn,
            source_id=record.source_id,
        )
        owner = self._admission_owner(record)
        patterns = self._patterns_for_user(owner)
        kept: List[Dict[str, Any]] = []
        rejected: List[Dict[str, Any]] = []
        for candidate in candidates:
            text = str(candidate.get("text") or "")
            hit = next(
                (
                    rule
                    for rule in patterns
                    if pattern_matches(rule["pattern"], text)
                ),
                None,
            )
            if hit is None:
                kept.append(candidate)
            else:
                rejected.append(
                    {
                        "reason": "do_not_remember",
                        "pattern_id": hit["id"],
                        "text_hash": hashlib.sha256(
                            text.encode("utf-8")
                        ).hexdigest(),
                    }
                )
        plan = plan_writes(
            self.repo.list_memories(record.character_id, record.branch_id),
            kept,
            branch_id=record.branch_id,
            source_turn=record.turn,
            source_id=record.source_id,
            created_at=(
                record.created_at if record.created_at is not None else self.now()
            ),
            meta={
                "character_id": record.character_id,
                # The resolved subject, not the conversation id: the write and
                # the rule that governs it must carry the same owner or the rule
                # can never match.
                "user_id": owner,
            },
        )
        plan.skipped.extend(rejected)
        return plan

    def _admission_subject(self, user_id: str) -> str:
        """The subject this turn may write as, or a 403 before anything runs.

        The conversation's ``user_id`` is caller-supplied; the principal is not.
        ``pattern_owner`` is the single producer of the subject, so write
        admission and the rule routes cannot disagree about who owns a row.
        """

        try:
            return pattern_owner(current_principal(), user_id)
        except PatternOwnerError as exc:
            raise ApiError(403, exc.code, str(exc)) from exc

    def _require_named_reader(
        self,
        conversation_id: Optional[str],
        user_id: Optional[str],
    ) -> None:
        """A reader the caller names must be one the caller may speak for (#473).

        ``retrieve`` and ``retrieve_as_of`` accept ``conversation_id`` and
        ``user_id`` and hand them to ``filter_visible`` as the reader identity.
        Nothing checked that the caller owned either, so any principal that could
        reach the route could name another conversation and read its
        ``conversation``-scoped relics, or another person and read their
        ``user_profile`` relics - inside the tenant, which is not a user boundary.

        The comparison is ``pattern_owner``, not a second hand-written one: it is
        already the single producer of "may this principal speak for this
        subject" (a person may not name another, an admin or a service-mode
        token may, and no principal keeps what was asked).

        The conversation is resolved inside the caller's tenant. An
        unprivileged caller gets the same 403 for a row absent there and a row
        owned by somebody else: a different answer would let the route tell an
        outsider whether a conversation exists. A privileged caller (admin or
        service mode) and a deployment with no principal already see every
        subject, so an absent row stays their empty result rather than becoming
        a misleading refusal. A conversation the caller does own stays readable,
        including when it has no relics.
        """

        if conversation_id is None and user_id is None:
            return
        if user_id is not None:
            self._admission_subject(user_id)
        if conversation_id is None:
            return
        conversation = self.repo.get_conversation(
            conversation_id, tenant_id=current_tenant()
        )
        if conversation is None:
            if may_read_all_subjects(current_principal()):
                return
            raise ApiError(403, "subject_mismatch", NAMED_READER_REFUSED)
        owner = str(conversation.get("user_id") or "")
        if not owner:
            return
        try:
            self._admission_subject(owner)
        except ApiError as exc:
            raise ApiError(403, "subject_mismatch", NAMED_READER_REFUSED) from exc

    def _admission_owner(self, record: ExtractionRecord) -> str:
        """Write admission for one extraction record (see ``_admission_subject``).

        Chat turns are admitted in ``_chat_prelude`` before the turn is
        persisted. This stays as the write-path check for the extraction paths
        that build a record without a prelude (the async worker), and for a
        turn whose principal context differs from the one that admitted it.
        """

        return self._admission_subject(record.user_id)

    def _patterns_for_user(self, user_id: str) -> List[Dict[str, Any]]:
        list_patterns = getattr(self.repo, "list_memory_patterns", None)
        if list_patterns is None:
            return []
        try:
            rows = list_patterns(
                tenant_id=current_tenant(),
                user_id=str(user_id),
                limit=MAX_DO_NOT_REMEMBER,
            )
        except Exception:  # pragma: no cover - defensive adapter failure
            return []
        return [row for row in rows if isinstance(row, dict)]

    def _apply_plan(
        self, plan: WritePlan, record: ExtractionRecord
    ) -> Dict[str, Any]:
        # Resolve the subject before the first row is written. On the chat path
        # `_chat_prelude` has already admitted this turn; this check covers the
        # record-based paths (async extraction) and must not fire after a
        # memory row exists.
        owner = self._admission_owner(record)
        collector = current_collector()
        span_context = (
            collector.span("memory.write", {"turn": record.turn})
            if collector is not None
            else contextlib.nullcontext()
        )
        with span_context as span:
            if record.canary:
                leaked = [
                    memory
                    for memory in plan.writes
                    if scan_output(memory.text, [record.canary])
                ]
                if leaked:
                    leaked_ids = {memory.id for memory in leaked}
                    plan.writes = [
                        memory for memory in plan.writes if memory.id not in leaked_ids
                    ]
                    plan.decisions = [
                        decision
                        for decision in plan.decisions
                        if decision.memory_id not in leaked_ids
                    ]
                    self._record_canary_leak(
                        {
                            "conversation": {"id": record.conversation_id},
                            "character": {"id": record.character_id},
                            "turn": record.turn,
                        },
                        "memory",
                        count=len(leaked),
                    )
            for memory in plan.refreshed + plan.superseded:
                self.repo.save_memory(memory)
                self._memories_changed(record.tenant_id)
            saved: List[Memory] = []
            for memory in plan.writes:
                # Admission freezes the provenance tier before the row exists
                # and quarantines a source nobody watched the user produce
                # (#21 21b). ``plan_writes`` already did this for the extraction
                # path; re-running it here is idempotent and keeps the rule on
                # the boundary where the row is actually written.
                admit_write(memory, source_turn=record.turn)
                # A relic the pipeline claims came from this turn must carry
                # the span it was read from (P08a). An adapter that breaks the
                # contract costs that candidate, never the chat turn. A
                # quarantined write is the one exception: nothing to point at
                # means nothing can join retrieval, but the candidate is still
                # stored for review instead of being silently dropped.
                reason = evidence_error((memory.meta or {}).get("evidence"))
                quarantined_without_evidence = (
                    memory.status == "quarantined" and reason == "evidence_missing"
                )
                if reason is not None and not quarantined_without_evidence:
                    plan.decisions = [
                        decision
                        for decision in plan.decisions
                        if not (
                            decision.action == "written"
                            and decision.memory_id == memory.id
                        )
                    ]
                    plan.decisions.append(
                        WriteDecision(
                            action="rejected",
                            reason_code=reason,
                            text=memory.text,
                            scores={},
                            source_turn=record.turn,
                        )
                    )
                    continue
                self.repo.save_memory(
                    memory, require_evidence=not quarantined_without_evidence
                )
                self._memories_changed(record.tenant_id)
                saved.append(memory)
            plan.writes[:] = saved
            self._record_write_decisions(plan, record)
            self._link_episode_memories(record, plan.writes)
            self._embed_and_store(plan.writes)

            suppressed = sorted(
                (
                    {
                        "pattern_id": str(item.get("pattern_id") or ""),
                        "text_hash": str(item.get("text_hash") or ""),
                    }
                    for item in plan.skipped
                    if item.get("reason") == "do_not_remember"
                ),
                key=lambda entry: (entry["pattern_id"], entry["text_hash"]),
            )
            if plan.writes or suppressed:
                payload: Dict[str, Any] = {
                    "user_id": owner,
                    "ids": [memory.id for memory in plan.writes],
                    "turn": record.turn,
                }
                if suppressed:
                    # Rule ids and hashes, never the candidate text: the point
                    # of the rule is that the text is not kept.
                    payload["suppressed"] = suppressed
                self._append_event(
                    "memory.written",
                    payload,
                    session_id=record.conversation_id,
                )
                self._record_decisions(plan.writes, record)
            if plan.superseded:
                self._append_event(
                    "memory.superseded",
                    {
                        "user_id": record.user_id,
                        "ids": [memory.id for memory in plan.superseded],
                        "reason": "contradiction",
                    },
                    session_id=record.conversation_id,
                )

            rejected = [
                row
                for row in plan.skipped
                if row.get("reason") == "do_not_remember"
            ]
            if rejected:
                self.metrics.inc(
                    "lares_memory_rejected_total",
                    labels={"reason": "do_not_remember"},
                )
                self._append_event(
                    "memory.rejected",
                    {
                        "user_id": record.user_id,
                        "reason": "do_not_remember",
                        "count": len(rejected),
                        "pattern_ids": sorted(
                            {
                                str(row.get("pattern_id"))
                                for row in rejected
                                if row.get("pattern_id")
                            }
                        ),
                        "text_hashes": [
                            str(row.get("text_hash"))
                            for row in rejected
                            if row.get("text_hash")
                        ],
                    },
                    session_id=record.conversation_id,
                )

            summary = {
                "written": len(plan.writes),
                "skipped": len(plan.skipped) - len(rejected),
                "superseded": len(plan.superseded),
                "rejected": len(rejected),
            }
            if plan.writes or plan.skipped or plan.superseded:
                self._append_event(
                    "extraction.applied",
                    dict(summary, turn=record.turn),
                    session_id=record.conversation_id,
                )
            if span is not None:
                span["attributes"].update(
                    {
                        "written": summary["written"],
                        "skipped": summary["skipped"],
                        "superseded": summary["superseded"],
                        "relic_ids": [
                            memory.id for memory in plan.writes
                        ],
                    }
                )
            return summary

    def _record_decisions(
        self, memories: Sequence[Memory], record: ExtractionRecord
    ) -> None:
        """Append one ``decision.recorded`` event per memory actually written.

        This is the real write point for the audit trail: it runs after the
        rows are saved, so a record cannot describe a write that did not
        happen. It never raises -- a lost audit event must not turn a
        successful memory write into an error (see ``decision.record_decision``).
        """

        tenant_id = record.tenant_id or current_tenant()
        for memory in memories:
            decision = DecisionRecord.build(
                tenant_id=tenant_id,
                actor="system",
                action="memory_write",
                subject=memory.id,
                inputs=memory_write_inputs(memory, record, tenant_id),
                policy_version=self.policy_version,
                model_version=self.model_version,
                scores={},
                outcome="written",
                trace_id=record.trace_id or new_request_id(),
                created_at=self.now(),
            )
            record_decision(self.repo, decision, session_id=record.conversation_id)

    def _attach_context_exemplars(self, context: Dict[str, Any]) -> None:
        self._attach_voice_exemplars(
            context["spec"], context["character"]["id"],
            str(context.get("scene") or ""),
            conversation_id=context["conversation"]["id"],
        )

    def _attach_voice_exemplars(
        self,
        spec: PersonaSpec,
        character_id: str,
        scene: str,
        *,
        conversation_id: Optional[str] = None,
    ) -> List[Dict[str, str]]:
        """Select consented voice exemplars for one opted-in character turn.

        One audited decision carries the input hash and scores, never exemplar
        text; a disabled character or empty bank stays prompt-only.
        """

        if (
            character_id not in self.voice_exemplar_characters
            or self.voice_exemplar_max_tokens <= 0
        ):
            return []
        picks = self.repo.select_exemplars(
            character_id,
            scene,
            k=VOICE_EXEMPLAR_K,
            token_budget=self.voice_exemplar_max_tokens,
        )
        selected: List[Dict[str, str]] = []
        used = 0
        for pick in picks:
            # Re-check at the injection boundary: a broken adapter must not
            # cross the consent or character line.
            if not isinstance(pick, Mapping) or pick.get("consent") is not True:
                continue
            if str(pick.get("character_id") or "") != character_id:
                continue
            text = str(pick.get("text") or "")
            cost = voice_exemplar_cost(text)
            if not text.strip() or used + cost > self.voice_exemplar_max_tokens:
                continue
            selected.append({"id": str(pick.get("id") or ""), "text": text})
            used += cost
        spec.voice_exemplars = selected
        collector = current_collector()
        trace_id = getattr(collector, "trace_id", None) or new_request_id()
        tenant_id = getattr(collector, "tenant_id", None) or current_tenant()
        decision = DecisionRecord.build(
            tenant_id=str(tenant_id or "default"),
            actor="system",
            action="voice_exemplars",
            subject=character_id,
            inputs={
                "script": "voice_exemplars",
                "character_id": character_id,
                "scene": scene,
                "k": VOICE_EXEMPLAR_K,
                "token_budget": self.voice_exemplar_max_tokens,
            },
            policy_version=self.policy_version,
            model_version=self.model_version,
            scores={
                "selected_count": float(len(selected)),
                "selected_tokens": float(used),
                "token_budget": float(self.voice_exemplar_max_tokens),
            },
            outcome="selected" if selected else "empty",
            trace_id=trace_id,
            created_at=self.now(),
        )
        record_decision(self.repo, decision, session_id=conversation_id)
        return selected

    def _record_retrieval_decision(
        self,
        character_id: str,
        branch: str,
        query: str,
        *,
        k: int,
        max_chars: int,
        candidate_count: int,
        selected: Sequence[Any],
        collector: Optional[Any],
    ) -> None:
        """Append one ``decision.recorded`` event for this memory retrieval.

        Retrieval is consequential: it decides which memories the model is
        allowed to see. Only the input hash is stored, never the query text
        (see ``retrieval_inputs``), and the record binds to the live turn when
        one exists, so ``lares audit decisions`` can rebuild a turn without
        application logs. Never raises.
        """

        tenant_id = getattr(collector, "tenant_id", None) or current_tenant()
        trace_id = getattr(collector, "trace_id", None) or new_request_id()
        decision = DecisionRecord.build(
            tenant_id=str(tenant_id or "default"),
            actor="system",
            action="retrieval",
            subject=character_id,
            inputs=retrieval_inputs(
                character_id, branch, query, k=k, max_chars=max_chars
            ),
            policy_version=self.policy_version,
            model_version=self.model_version,
            scores={
                "candidate_count": float(candidate_count),
                "selected_count": float(len(selected)),
                "selected_chars": float(
                    sum(len(memory.text) for memory in selected)
                ),
            },
            outcome="selected" if selected else "empty",
            trace_id=trace_id,
            created_at=self.now(),
        )
        record_decision(
            self.repo,
            decision,
            session_id=getattr(collector, "conversation_id", None),
        )

    def _record_safety_refusal(
        self,
        conversation: Mapping[str, Any],
        text: str,
        verdict: Mapping[str, Any],
    ) -> None:
        """Append one ``decision.recorded`` event for a policy-blocked message.

        Called before the 403 leaves the service, so a blocked turn cannot exist
        without its audit record. Only the input hash is stored, never the
        refused text (see ``safety_refusal_inputs``). Never raises, exactly like
        ``_record_decisions``: a lost audit event must not turn a refusal into a
        different refusal.
        """

        conversation_id = str(conversation["id"])
        decision = DecisionRecord.build(
            tenant_id=str(conversation.get("tenant_id") or current_tenant()),
            actor="system",
            action="safety_refusal",
            subject=conversation_id,
            inputs=safety_refusal_inputs(conversation, text, verdict),
            policy_version=self.policy_version,
            model_version=self.model_version,
            scores={},
            outcome="blocked",
            trace_id=new_request_id(),
            created_at=self.now(),
        )
        record_decision(self.repo, decision, session_id=conversation_id)
    def _record_write_decisions(self, plan: Any, record: ExtractionRecord) -> None:
        """Persist one durable admission decision per candidate.

        The table is the answer to "why was this written / why was it
        dropped"; it is written in the same call as the write itself, so a
        decision row can never describe a write that did not happen (or a
        rejection that was silently retried).
        """

        tenant_id = record.tenant_id or current_tenant()
        created_at = self.now()
        for decision in plan.decisions:
            self.repo.save_write_decision(
                {
                    "tenant_id": tenant_id,
                    "character_id": record.character_id,
                    "branch_id": record.branch_id,
                    "memory_id": decision.memory_id,
                    "conversation_id": record.conversation_id,
                    "user_id": record.user_id,
                    "action": decision.action,
                    "reason_code": decision.reason_code,
                    # A rejected or skipped candidate keeps its row but not the
                    # system-only marker: the durable table is read back by
                    # `lares audit writes`, so redact here as the last boundary
                    # rather than trusting every caller to have dropped it.
                    "text": _canary_free(record, decision.text),
                    "scores": decision.scores,
                    "supersedes": decision.supersedes,
                    "source_turn": record.turn,
                    "created_at": created_at,
                }
            )

    # --------------------------------------------------------------- episodes
    def ensure_episode(
        self,
        conversation_id: str,
        turn: int,
        record: Optional[ExtractionRecord] = None,
        *,
        tenant_id: Optional[str] = None,
        character_id: Optional[str] = None,
        branch_id: str = "main",
        gap_seconds: float = DEFAULT_GAP_SECONDS,
        max_turns: int = DEFAULT_MAX_TURNS,
    ) -> Optional[Dict[str, Any]]:
        """Segment the conversation and return the episode holding ``turn``.

        Rebuilding is idempotent: the same message stream yields the same
        rows and the same deterministic ids, so a rebuild reuses them instead
        of growing the table. A rebuild only runs when the stored boundaries
        differ from the computed ones.
        """

        if not episodes_enabled():
            return None
        if record is not None:
            tenant_id = tenant_id or record.tenant_id
            character_id = character_id or record.character_id
            branch_id = record.branch_id
        tenant = tenant_id or current_tenant()
        rows = self._rebuild_episodes(
            conversation_id,
            tenant_id=tenant,
            character_id=character_id,
            branch_id=branch_id,
            gap_seconds=gap_seconds,
            max_turns=max_turns,
        )["episodes"]
        return episode_for_turn(rows, int(turn))

    def _rebuild_episodes(
        self,
        conversation_id: str,
        *,
        tenant_id: str,
        character_id: Optional[str],
        branch_id: str,
        gap_seconds: float = DEFAULT_GAP_SECONDS,
        max_turns: int = DEFAULT_MAX_TURNS,
    ) -> Dict[str, Any]:
        messages = self.repo.list_messages(conversation_id)
        rows = build_episode_rows(
            conversation_id,
            messages,
            tenant_id=tenant_id,
            character_id=character_id,
            branch_id=branch_id,
            gap_seconds=gap_seconds,
            max_turns=max_turns,
        )
        existing = self.repo.list_episodes(conversation_id, tenant_id)

        def signature(row: Dict[str, Any]) -> tuple:
            return (
                int(row["ordinal"]),
                int(row["turn_start"]),
                int(row["turn_end"]),
                str(row["boundary_reason"]),
            )

        if [signature(row) for row in existing] != [signature(row) for row in rows]:
            self.repo.delete_episodes(conversation_id, tenant_id)
            for row in rows:
                self.repo.save_episode(row)
        else:
            rows = existing
        # ``delete_episodes`` cascades into ``episode_memories``. The live path
        # rebuilds on every appended turn (the last ``turn_end`` grows), so
        # re-link every relic whose source message falls in the ranges here
        # instead of leaving only the current turn's links. It runs on the
        # unchanged path too: a corrected relic keeps its ``source_id``, and the
        # summary below has to see the replacement.
        linked = self._relink_episode_memories(
            rows,
            messages,
            character_id=character_id,
            branch_id=branch_id,
        )
        self._summarize_episodes(rows)
        return {"episodes": rows, "messages": messages, "linked": linked}

    def _episode_relics(
        self, episode: Dict[str, Any], pools: Optional[Dict[tuple, Any]] = None
    ) -> List[Any]:
        """The relics linked to one episode, resolved from the live store."""

        pools = {} if pools is None else pools
        key = (episode.get("character_id"), str(episode.get("branch_id") or "main"))
        if key not in pools:
            pools[key] = {
                memory.id: memory
                for memory in self.repo.list_memories(*key, include_all=True)
            }
        by_id = pools[key]
        return [
            by_id[memory_id]
            for memory_id in self.repo.list_episode_memories(episode["id"])
            if memory_id in by_id
        ]

    def _summarize_episodes(
        self, episodes: Sequence[Dict[str, Any]]
    ) -> int:
        """Write (or refresh) each episode's extractive summary into ``meta``."""

        if not episodes or not episodes_enabled():
            return 0
        pools: Dict[tuple, Dict[str, Any]] = {}
        updated = 0
        for row in episodes:
            fresh = summarize_episode(row, self._episode_relics(row, pools))
            meta = dict(row.get("meta") or {})
            if {key: meta.get(key) for key in fresh} != fresh:
                meta.update(fresh)
                row["meta"] = meta
                self.repo.save_episode(row)
                updated += 1
            else:
                row["meta"] = meta
        return updated

    def episode_summaries(
        self, conversation_id: str, *, tenant_id: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """Episodes with their stored summary and whether it is still current.

        ``stale`` is computed from the digest, not from a timer: a relic that
        was corrected, deleted or added after the summary was written changes
        the digest, and a rebuild refreshes it.
        """

        rows = self.repo.list_episodes(conversation_id, tenant_id)
        result: List[Dict[str, Any]] = []
        for row in rows:
            meta = dict(row.get("meta") or {})
            stale = episode_summary_stale(row, self._episode_relics(row))
            source = meta.get("summary_source") or {}
            summary = None
            if not stale and meta.get("summary"):
                summary = {
                    "text": meta["summary"],
                    "turns": list(source.get("turns") or []),
                    "relic_ids": list(source.get("relic_ids") or []),
                    "dropped": int(source.get("dropped") or 0),
                    "tokens": int(meta.get("summary_tokens") or 0),
                }
            result.append({**row, "summary": summary, "stale": stale})
        return result

    def _relink_episode_memories(
        self,
        episodes: Sequence[Dict[str, Any]],
        messages: Sequence[Mapping[str, Any]],
        *,
        character_id: Optional[str],
        branch_id: str,
    ) -> int:
        """Re-link relics to the episode whose turn range holds their source.

        ``memory.source_id`` is the only durable link between a relic and the
        message it came from, so a relic without one stays unlinked rather than
        being guessed into an episode.
        """

        message_ids = {str(message.get("id")): message for message in messages}
        if not message_ids:
            return 0
        pools = self.repo.list_memories(character_id, branch_id, include_all=True)
        linked = 0
        for row in episodes:
            for message_id, message in message_ids.items():
                turn = int(message.get("turn") or 0)
                if not (int(row["turn_start"]) <= turn <= int(row["turn_end"])):
                    continue
                for memory in pools:
                    if memory.source_id == message_id:
                        self.repo.link_episode_memory(row["id"], memory.id)
                        linked += 1
        return linked

    def _link_episode_memories(
        self, record: ExtractionRecord, memories: Sequence[Memory]
    ) -> None:
        if not memories or not episodes_enabled():
            return
        episode = self.ensure_episode(record.conversation_id, record.turn, record)
        if episode is None:
            return
        for memory in memories:
            self.repo.link_episode_memory(episode["id"], memory.id)

    def rebuild_episodes(
        self,
        conversation_id: str,
        *,
        tenant_id: Optional[str] = None,
        character_id: Optional[str] = None,
        branch_id: str = "main",
        gap_seconds: float = DEFAULT_GAP_SECONDS,
        max_turns: int = DEFAULT_MAX_TURNS,
    ) -> Dict[str, Any]:
        """Rebuild boundaries and relink relics to their episode.

        Relinking uses ``memory.source_id``: the message id a relic was
        extracted from is the only durable link between a relic and a turn, so
        a relic whose source message is not in this conversation stays
        unlinked rather than being guessed into an episode.
        """

        built = self._rebuild_episodes(
            conversation_id,
            tenant_id=tenant_id or current_tenant(),
            character_id=character_id,
            branch_id=branch_id,
            gap_seconds=gap_seconds,
            max_turns=max_turns,
        )
        return {"episodes": built["episodes"], "linked": built["linked"]}

    # ---------------------------------------------------------- as-of reads
    def retrieve_as_of(
        self,
        character_id: str,
        branch: str,
        text: str,
        as_of: float,
        *,
        k: int = 4,
        max_chars: int = 800,
        conversation_id: Optional[str] = None,
        user_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Read the store as it was at ``as_of`` and rank against it.

        A relic superseded after ``as_of`` is still eligible; one created after
        it is not. Nothing is touched: a historical view must not move
        ``last_accessed_at``. ``conversation_id``/``user_id`` name the reader
        and narrow the historical pool exactly as the live read does (#404).
        """

        self._require_named_reader(conversation_id, user_id)
        try:
            instant = float(as_of)
        except (TypeError, ValueError):
            raise BadRequest("as_of must be a finite number")
        if instant != instant or instant in (float("inf"), float("-inf")):
            raise BadRequest("as_of must be a finite number")
        tenant_id = current_tenant()
        shared_ids = self._shared_scope_ids(tenant_id, character_id)
        pool = self.repo.list_memories(
            character_id,
            branch,
            as_of=instant,
            shared_ids=shared_ids,
            tenant_id=tenant_id,
        )
        scopes = (
            TURN_SCOPES
            if conversation_id is not None or user_id is not None
            else READERLESS_SCOPES
        )
        selected, candidates = retrieve_with_candidates(
            pool,
            text,
            instant,
            k=k,
            max_chars=max_chars,
            branch=branch,
            as_of=instant,
            scopes=scopes,
            character_id=character_id,
            conversation_id=conversation_id,
            user_id=user_id,
            shared_ids=shared_ids,
            fusion=True,
            scope_weights=self._retrieval_scope_weights(),
            rerank=self.reranker,
            mmr_lambda=self.mmr_lambda,
        )
        return {
            "as_of": instant,
            "memories": [memory.to_dict() for memory in selected],
            "candidates": candidates,
        }

    def _apply_extraction(self, record: ExtractionRecord) -> Dict[str, Any]:
        """Run the agent-path write pipeline for one settled turn.

        A synchronous extraction is a child of the live ``chat.turn`` span. An
        async one runs after the HTTP span ended, so it starts a linked
        collector with the recorded trace id and merges its spans into the
        turn's stored row.
        """

        collector = current_collector()
        if collector is not None:
            with collector.span("extract.run", {"turn": record.turn}):
                return self._apply_plan(self._plan_extraction(record), record)
        if not record.trace_id or not self.trace_enabled:
            return self._apply_plan(self._plan_extraction(record), record)
        linked = start_turn_trace(
            self.repo,
            conversation_id=record.conversation_id,
            turn=record.turn,
            tenant_id=record.tenant_id or current_tenant(),
            user_id=record.user_id,
            metrics=self.metrics,
            enabled=self.trace_enabled,
            clock=self.now,
            trace_id=record.trace_id,
            root_name="extract.run",
            exporter=self.trace_exporter,
            sampled=record.sampled,
            parent_span_id=record.parent_span_id,
        )
        with capture_trace(linked):
            try:
                return self._apply_plan(self._plan_extraction(record), record)
            finally:
                self._finish_trace(linked)

    def _contradiction_extraction(
        self, context: Dict[str, Any], turn: int, now: Optional[float] = None
    ) -> Optional[Dict[str, Any]]:
        """Pre-apply a contradiction flip so the reply sees the store's view.

        Non-contradiction turns keep the normal order (reply first, write
        after); only a plan that supersedes an active memory is applied before
        composition, so the reply never recites a claim already replaced.
        """

        if self.async_extraction:
            return None
        record = self._extraction_record(context, turn, now)
        plan = self._plan_extraction(record)
        if not plan.superseded:
            return None
        return self._apply_plan(plan, record)

    def apply_extraction_job(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        parsed = parse_traceparent(payload.get("traceparent"))
        # The row is authoritative for the tenant. A relic carries no tenant of
        # its own: ``memory_tenant`` reads it back under its character's
        # tenant, so the epoch bump and the audit rows must use that value or a
        # warm entry outlives the turn that wrote it. A carried ``tenant_id``
        # is a cross-check only: when it disagrees with the row, or the row
        # cannot be resolved, the job is misrouted -- raise instead of falling
        # back to ``default``, which is the same defect as bumping the wrong
        # tenant.
        character = self.repo.get_character(str(payload["character_id"]))
        if character is None:
            raise ApiError(
                409,
                "tenant_unresolved",
                "extraction job character not found; cannot attribute the write",
            )
        tenant_id = str(character.get("tenant_id") or "default")
        carried = str(payload.get("tenant_id") or "") or None
        if carried is not None and carried != tenant_id:
            raise ApiError(
                409,
                "tenant_mismatch",
                "extraction job tenant disagrees with the character's tenant",
            )
        record = ExtractionRecord(
            conversation_id=str(payload["conversation_id"]),
            character_id=str(payload["character_id"]),
            user_id=str(payload.get("user_id") or "keeper"),
            branch_id=str(payload.get("branch_id") or "main"),
            turn=int(payload.get("turn", 0)),
            text=str(payload.get("text") or ""),
            source_id=str(payload.get("source_id") or ""),
            trace_id=str(payload.get("trace_id") or "")
            or (parsed.trace_id if parsed is not None else None),
            tenant_id=tenant_id,
            sampled=parsed.sampled if parsed is not None else True,
            parent_span_id=parsed.span_id if parsed is not None else None,
            canary=payload.get("canary"),
        )
        return self._apply_extraction(record)

    def _queue_extraction(self, record: ExtractionRecord) -> None:
        with self._extraction_cond:
            self._extraction_pending += 1
        self._extraction_queue.put(record)
        if self._extraction_thread is None or not self._extraction_thread.is_alive():
            self._extraction_thread = threading.Thread(
                target=self._extraction_loop, daemon=True, name="lares-extraction"
            )
            self._extraction_stop = False
            self._extraction_thread.start()

    def _extraction_loop(self) -> None:
        while not self._extraction_stop:
            try:
                record = self._extraction_queue.get(timeout=0.1)
            except queue.Empty:
                continue
            try:
                self._apply_extraction(record)
            except Exception:
                pass
            finally:
                self._extraction_queue.task_done()
                with self._extraction_cond:
                    self._extraction_pending -= 1
                    self._extraction_cond.notify_all()

    def drain_extraction(self, timeout: float = 5.0) -> bool:
        """Wait for queued extractions to finish. Returns True when drained."""

        with self._extraction_cond:
            self._extraction_cond.wait_for(
                lambda: self._extraction_pending == 0, timeout
            )
            return self._extraction_pending == 0

    def stop_extraction_worker(self, timeout: float = 5.0) -> None:
        self._extraction_stop = True
        thread = self._extraction_thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout)
        self._extraction_thread = None

    def shutdown(self, timeout: float = 5.0) -> None:
        """Stop background work and flush the trace exporter, if any."""

        self.stop_extraction_worker(timeout=timeout)
        exporter = self.trace_exporter
        close = getattr(exporter, "close", None)
        if close is not None:
            close(timeout=timeout)

    # -------------------------------------------------------------- characters
    def create_character(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        # ``lore`` imports ``multilingual``, which imports the demo card, which
        # imports this module: the mapping is loaded here, at call time.
        from .lore import entries_from_card

        payload = payload or {}
        card = payload.get("card")
        if card is not None:
            card = validate_card(card)
        else:
            card = {
                "name": require_str(payload, "name", max_length=MAX_NAME),
                "description": optional_str(
                    payload, "description", max_length=MAX_DESCRIPTION
                )
                or "",
                "personality": optional_str(
                    payload, "personality", max_length=MAX_PROMPT
                )
                or "",
                "system_prompt": optional_str(
                    payload, "system_prompt", max_length=MAX_PROMPT
                )
                or "",
                "first_mes": optional_str(payload, "greeting", max_length=MAX_TEXT)
                or "",
                "canon": validate_canon(payload.get("canon")),
            }

        spec = PersonaSpec.from_card(card)
        if payload.get("card") is None:
            self._check_canon_or_conflict(spec)
        character = {
            "id": "lar_" + uuid.uuid4().hex[:12],
            "name": spec.name,
            "card": card,
            "created_at": self.now(),
            "tenant_id": current_tenant(),
        }
        self.repo.save_character(character)
        # The card's character_book is stored alongside the character so the
        # turn path can select per user text (#31). Once these rows exist the
        # turn path stops flattening the same book into canon, so selection
        # owns visibility. A card without a book writes nothing.
        self.repo.save_lore_entries(character["id"], entries_from_card(card))
        self.repo.save_state(LarState(lar_id=character["id"]))
        return self._character_summary(character)

    def update_character(
        self, character_id: str, payload: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Edit a Lar's native fields as a new persona version.

        Refuses contradictory canon before any write with 422
        ``canon_conflict`` and the conflicting rule ids so a client (including
        the console) can resolve it. Existing conversations keep their pin.
        """

        character = self._require_character(character_id)
        payload = payload if isinstance(payload, dict) else {}
        fields = ("name", "description", "personality", "system_prompt",
                  "greeting", "canon", "drift_threshold")
        unknown = sorted(set(payload) - set(fields))
        if unknown:
            raise ApiError(400, "bad_request",
                           "unknown character field(s): " + ", ".join(unknown))
        if not payload:
            raise ApiError(400, "bad_request",
                           "at least one character field is required")
        card = copy.deepcopy(character.get("card") or {})
        node = card.get("spec") if isinstance(card.get("spec"), dict) else card
        data = node.get("data") if isinstance(node.get("data"), dict) else node
        existing_spec = PersonaSpec.from_card(character.get("card") or {})
        structured_canon = bool(existing_spec.canon_rules)
        changed: List[str] = []
        if "name" in payload:
            data["name"] = require_str(payload, "name", max_length=MAX_NAME)
            changed.append("name")
        for key, limit in (("description", MAX_DESCRIPTION),
                           ("personality", MAX_PROMPT),
                           ("system_prompt", MAX_PROMPT)):
            if key in payload:
                data[key] = optional_str(payload, key, max_length=limit) or ""
                changed.append(key)
        if "greeting" in payload:
            field = "greeting" if "greeting" in data and "first_mes" not in data else "first_mes"
            data[field] = optional_str(payload, "greeting", max_length=MAX_TEXT) or ""
            changed.append("greeting")
        if "canon" in payload:
            requested = validate_canon(payload.get("canon"))
            if structured_canon and not requested:
                # The console editor only renders legacy string canon. Saving
                # its empty textarea must not discard structured rules; only a
                # non-empty canon explicitly replaces the structured form.
                pass
            else:
                data["canon"] = requested
                data.pop("canon_rules", None)
                changed.append("canon")
        if "drift_threshold" in payload:
            try:
                set_drift_threshold(card, payload.get("drift_threshold"))
            except ValueError as error:
                raise ApiError(400, "bad_request", str(error)) from error
            changed.append("drift_threshold")
        spec = PersonaSpec.from_card(card)
        if not changed:
            return self.get_character(character_id)
        self._check_canon_or_conflict(spec)
        updated = copy.deepcopy(character)
        updated["name"] = spec.name
        updated["card"] = card
        with self.repo.transaction():
            self.repo.save_character(updated)
            record_decision(self.repo, DecisionRecord.build(
                tenant_id=current_tenant(),
                actor=str(current_principal().get("sub") or "operator"),
                action="character_updated", subject=character_id,
                inputs={"character_id": character_id, "fields": changed,
                        "rules_hash": spec.rules_hash},
                policy_version=CHARACTER_EDIT_POLICY_VERSION,
                model_version=CHARACTER_EDIT_POLICY,
                scores={"fields": float(len(changed)),
                        "canon_items": float(
                            len(spec.canon)
                            + sum(len(items) for items in spec.canon_rules.values())
                        )},
                outcome="updated",
                trace_id=current_trace_id() or new_request_id(),
                created_at=self.now(),
            ))
        return self.get_character(character_id)

    def _check_canon_or_conflict(self, spec: PersonaSpec) -> None:
        """Refuse a canon that cannot compile, naming conflicting rules."""
        try:
            compile_canon(spec)
        except CanonConflict as error:
            raise ApiError(
                422, "canon_conflict", str(error),
                extra={"canon_error": str(error),
                       "rule_ids": list(error.rule_ids)},
            ) from error
        except ValueError as error:
            raise ApiError(422, "canon_invalid", str(error),
                           extra={"canon_error": str(error)}) from error

    def list_characters(self) -> List[Dict[str, Any]]:
        return [
            self._character_summary(item)
            for item in self.repo.list_characters(tenant_id=current_tenant())
        ]

    def get_character(self, character_id: str) -> Dict[str, Any]:
        character = self._require_character(character_id)
        spec = PersonaSpec.from_card(character["card"])
        detail = self._character_summary(character)
        # One payload serves both readers: the dsh plugin composes its prompt
        # prefix from ``rendered`` (#50), and MCP exposes the raw card fields
        # plus the compiled prompt (#51).
        detail["persona"] = {
            "description": str(spec.identity.get("description") or ""),
            "personality": str(spec.traits.get("personality") or ""),
            "system_prompt": str(spec.voice.get("system_prompt") or ""),
            "greeting": spec.greeting,
            "canon": list(spec.canon),
            "canon_rules": copy.deepcopy(spec.canon_rules),
            "sections": spec.sections(),
            "rendered": spec.render_system_prompt(),
            "issues": spec.validate(),
        }
        detail["drift"] = load_drift(character["card"]).report()
        return detail

    def _require_character(self, character_id: str) -> Dict[str, Any]:
        character = self.repo.get_character(
            character_id, tenant_id=current_tenant()
        )
        if character is None:
            raise ApiError(404, "not_found", "character not found")
        return character

    def _character_summary(self, character: Dict[str, Any]) -> Dict[str, Any]:
        spec = PersonaSpec.from_card(character["card"])
        return {
            "id": character["id"],
            "name": spec.name,
            "greeting": spec.greeting,
            "canon_count": len(spec.canon),
            "spec_issues": spec.validate(),
            "created_at": character["created_at"],
        }

    # ------------------------------------------------------ persona experiments
    def create_persona_experiment(
        self, character_id: str, payload: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Define an immutable experiment; identical replays are idempotent."""

        require_role("admin")
        self._require_character(character_id)
        actor = str(current_principal().get("sub") or "operator")
        try:
            parsed = parse_experiment(payload)
        except ExperimentError as error:
            raise ApiError(400, "bad_request", str(error)) from error
        existing = None
        with self.repo.transaction():
            self.repo.lock_persona_experiment(character_id, parsed.name)
            try:
                existing = self.repo.get_persona_experiment(
                    character_id, parsed.name
                )
            except PersonaExperimentNotFound:
                pass
            try:
                stored = self.repo.save_persona_experiment(
                    character_id=character_id, payload=payload, created_by=actor
                )
            except PersonaVersionNotFound as error:
                raise ApiError(
                    404, "persona_version_not_found", str(error)
                ) from error
            except PersonaExperimentConflict as error:
                raise ApiError(
                    409, "persona_experiment_conflict", str(error)
                ) from error
            if existing is None:
                record_decision(
                    self.repo,
                    DecisionRecord.build(
                        tenant_id=current_tenant(), actor=actor,
                        action="persona_experiment_created",
                        subject=stored["id"],
                        inputs={"character_id": character_id,
                                "name": stored["name"],
                                "definition_hash": stored["definition_hash"]},
                        policy_version=EXPERIMENT_VERSION,
                        model_version=ASSIGNMENT_ALGORITHM,
                        scores={
                            "arms": float(len(stored["definition"]["arms"]))
                        },
                        outcome="created",
                        trace_id=current_trace_id() or new_request_id(),
                        created_at=self.now(),
                    ),
                )
        return stored

    def list_persona_experiments(self, character_id: str) -> List[Dict[str, Any]]:
        """List one character's experiment definitions, oldest first."""

        require_role("admin")
        self._require_character(character_id)
        return self.repo.list_persona_experiments(character_id)

    def list_persona_exposures(
        self, character_id: str, experiment_name: str
    ) -> List[Dict[str, Any]]:
        """List one experiment's exposure ledger, oldest first."""

        require_role("admin")
        self._require_character(character_id)
        try:
            experiment = self.repo.get_persona_experiment(
                character_id, experiment_name
            )
        except PersonaExperimentNotFound as error:
            raise ApiError(404, "persona_experiment_not_found", str(error)) from error
        return self.repo.list_persona_exposures(experiment["id"])

    # ------------------------------------------------------------ conversations
    def create_conversation(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        character = self._require_character(str(payload.get("character_id") or ""))
        # An omitted owner follows the principal, so the common case (a
        # signed-in member who never names a user) produces a conversation the
        # write path can admit. An explicit id is admitted here, before the row
        # exists: this is the only other place a caller-chosen string becomes a
        # stored subject, and leaving it to the first turn would store the row
        # and then refuse every message into it.
        owner = self._admission_subject(
            str(payload.get("user_id") or pattern_owner(current_principal()))
        )
        conversation = {
            "id": "conv_" + uuid.uuid4().hex[:12],
            "character_id": character["id"],
            "user_id": owner,
            "branch_id": "main",
            "parent_id": None,
            "turn": 0,
            "created_at": self.now(),
            "tenant_id": current_tenant(),
        }
        experiment_name = payload.get("experiment")
        experiment_row = None
        exposure = None
        if experiment_name is not None:
            if not isinstance(experiment_name, str) or not experiment_name.strip():
                raise ApiError(
                    400, "bad_request", "experiment must be a non-empty string"
                )
            experiment_name = experiment_name.strip()
            try:
                experiment_row = self.repo.get_persona_experiment(
                    character["id"], experiment_name
                )
            except PersonaExperimentNotFound as error:
                raise ApiError(404, "persona_experiment_not_found", str(error)) from error
            try:
                parsed = parse_experiment(experiment_row["definition"])
            except ExperimentError as error:
                raise ApiError(409, "persona_exposure_conflict", str(error)) from error
            if parsed.definition_hash != experiment_row["definition_hash"]:
                raise ApiError(
                    409,
                    "persona_exposure_conflict",
                    "stored experiment hash does not match its definition",
                )
            conversation["persona_version_id"] = assignment_record(
                parsed, conversation["id"]
            )["persona_version_id"]
        # An experiment pins its arm's version; otherwise preserve main's
        # explicit persona_version_id or default-to-latest behavior.
        if experiment_name is None:
            if payload.get("persona_version_id") is not None:
                conversation["persona_version_id"] = require_str(
                    payload, "persona_version_id", max_length=128
                )
            else:
                versions = self.repo.list_persona_versions(character["id"])
                if versions:
                    conversation["persona_version_id"] = versions[-1]["id"]
        with self.repo.transaction():
            try:
                self.repo.save_conversation(conversation)
            except PersonaVersionNotFound as error:
                raise ApiError(404, "persona_version_not_found", str(error)) from error
            if experiment_row is not None:
                try:
                    exposure = self.repo.record_persona_exposure(
                        character_id=character["id"],
                        name=experiment_name,
                        conversation_id=conversation["id"],
                        tenant_id=current_tenant(),
                    )
                except PersonaExperimentNotFound as error:
                    raise ApiError(404, "persona_experiment_not_found", str(error)) from error
                except PersonaExposureConflict as error:
                    raise ApiError(409, "persona_exposure_conflict", str(error)) from error
                actor = str(current_principal().get("sub") or "operator")
                record_decision(
                    self.repo,
                    DecisionRecord.build(
                        tenant_id=current_tenant(), actor=actor,
                        action="persona_exposure_recorded",
                        subject=exposure["id"],
                        inputs={
                            "experiment_id": experiment_row["id"],
                            "experiment": experiment_row["name"],
                            "character_id": character["id"],
                            "conversation_id": conversation["id"],
                            "arm": exposure["arm"],
                            "persona_version_id": exposure["persona_version_id"],
                            "experiment_hash": exposure["experiment_hash"],
                        },
                        policy_version=EXPERIMENT_VERSION,
                        model_version=ASSIGNMENT_ALGORITHM,
                        scores={"arms": float(len(parsed.arms))},
                        outcome="assigned",
                        trace_id=current_trace_id() or new_request_id(),
                        created_at=self.now(),
                    ),
                    session_id=conversation["id"],
                )
        summary = self._conversation_summary(conversation)
        if exposure is not None and experiment_row is not None:
            summary["experiment"] = {
                "name": experiment_row["name"],
                "arm": exposure["arm"],
                "persona_version_id": exposure["persona_version_id"],
                "exposure_id": exposure["id"],
                "definition_hash": exposure["experiment_hash"],
            }
        return summary

    def list_conversations(self, character_id: Optional[str] = None) -> List[Dict[str, Any]]:
        return [
            self._conversation_summary(item)
            for item in self.repo.list_conversations(
                character_id, tenant_id=current_tenant()
            )
        ]

    def get_conversation(self, conversation_id: str) -> Dict[str, Any]:
        return self._conversation_summary(self._require_conversation(conversation_id))

    def get_turn_trace(self, turn_id: str) -> Dict[str, Any]:
        """Read one turn's local provenance, tenant- and subject-scoped.

        ``turnId`` is the composite ``<conversation_id>:<turn>`` the service
        has always used to identify a turn. A trace can carry relationship
        dimensions, so a member may read only a conversation its own subject
        owns; admins and service tokens keep the wider read.
        """

        trace = self.repo.get_turn_trace(
            unquote(str(turn_id)), tenant_id=current_tenant()
        )
        if trace is None:
            raise ApiError(404, "not_found", "turn trace not found")
        conversation_id = trace.get("conversation_id")
        if conversation_id:
            conversation = self._require_conversation(str(conversation_id))
            self._admission_subject(conversation["user_id"])
        return trace

    def get_turn_retrieval(self, turn_id: str) -> Dict[str, Any]:
        """Read the exact retrieval snapshot behind one turn (P16).

        The snapshot stores every ranked candidate with the score breakdown
        used for the turn. ``prompt_hash`` is joined from the turn trace so a
        reader can prove the reply was generated from this context without
        storing the prompt itself.
        """

        key = unquote(str(turn_id))
        retrieval = self.repo.get_turn_retrieval(
            key, tenant_id=current_tenant()
        )
        if retrieval is None:
            raise ApiError(404, "not_found", "turn retrieval not found")
        conversation_id = retrieval.get("conversation_id")
        if conversation_id:
            self._require_conversation(str(conversation_id))
        trace = self.repo.get_turn_trace(key, tenant_id=current_tenant())
        result = dict(retrieval)
        if "candidates" in result:
            # The snapshot stores ids and decisions, not memory bodies: the
            # display text is resolved from the live memory so an erased body
            # cannot be read back out of a trace row.
            result["candidates"] = resolve_candidate_text(
                self.repo, result.get("candidates") or []
            )
        result["prompt_hash"] = (trace or {}).get("prompt_hash")
        result["trace_id"] = (trace or {}).get("trace_id")
        return result

    def _require_conversation(self, conversation_id: str) -> Dict[str, Any]:
        conversation = self.repo.get_conversation(
            conversation_id, tenant_id=current_tenant()
        )
        if conversation is None:
            raise ApiError(404, "not_found", "conversation not found")
        return conversation

    def _conversation_summary(self, conversation: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "id": conversation["id"],
            "character_id": conversation["character_id"],
            "user_id": conversation["user_id"],
            "branch_id": conversation["branch_id"],
            "parent_id": conversation.get("parent_id"),
            "turn": int(conversation["turn"]),
            "message_count": len(self.repo.list_messages(conversation["id"])),
            "created_at": conversation["created_at"],
            "persona_version_id": conversation.get("persona_version_id"),
        }

    def _conversation_persona(
        self, conversation: Dict[str, Any]
    ) -> Tuple[Dict[str, Any], PersonaSpec, Optional[Dict[str, Any]]]:
        """Compile the pinned version; legacy unpinned rows use the current card.

        World facts are attached separately once a turn has passed validation,
        screening, admission and budget checks (#30 P27b), so a refused request
        cannot write a ``world_knowledge`` decision.
        """

        character = self._require_character(conversation["character_id"])
        version_id = conversation.get("persona_version_id")
        version = None
        if version_id:
            try:
                version = self.repo.get_persona_version(str(version_id))
            except PersonaVersionNotFound:
                raise ApiError(
                    409, "persona_version_missing",
                    "conversation pins a persona version that no longer exists",
                ) from None
            if version["character_id"] != conversation["character_id"]:
                raise ApiError(
                    409, "persona_version_mismatch",
                    "persona version belongs to another character",
                )
        card = version["spec"] if version else character["card"]
        spec = PersonaSpec.from_card(card)
        # #31 slice 3: once the book lives in lore rows, selection owns what
        # reaches the prompt. Flattening it into canon as well would render
        # every entry on every turn and duplicate the matched ones.
        from .lore import entries_from_card

        if entries_from_card(card) and self.repo.list_lore_entries(character["id"]):
            spec = PersonaSpec.from_card(card, flatten_book=False)
        return character, spec, version

    def _attach_world_facts(
        self,
        spec: PersonaSpec,
        character_id: str,
        *,
        now: float,
        conversation_id: Optional[str] = None,
    ) -> List[Dict[str, str]]:
        """Attach only the world facts this character may know right now (#30).

        ``world_facts_for`` is the retrieval contract; the per-fact ``can_know``
        re-check at this boundary keeps a wrong adapter from crossing the
        knowledge line, as the exemplar path re-checks consent. One audited
        decision carries the input hash and the scores, never the fact text.
        """

        tenant_id = current_tenant()
        rows = self.repo.world_facts_for(character_id, now, tenant_id=tenant_id)
        if not rows:
            return []
        candidates: List[List[str]] = []
        for row in rows:
            fact_id = str(row.get("id") or "")
            text = str(row.get("fact") or "").strip()
            if not fact_id or not text:
                continue
            candidates.append([
                fact_id,
                hashlib.sha256(text.encode("utf-8")).hexdigest(),
            ])
        candidates.sort()
        candidates_hash = hashlib.sha256(
            json.dumps(candidates, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        header_cost = world_fact_header_cost()
        selected: List[Dict[str, str]] = []
        used, dropped, rejected = 0, 0, 0
        for row in rows:
            fact_id = str(row.get("id") or "")
            text = str(row.get("fact") or "").strip()
            if not fact_id or not text:
                continue
            if not self.repo.can_know(character_id, fact_id, now, tenant_id=tenant_id):
                rejected += 1
                continue
            cost = world_fact_cost(text)
            # The shared block header (and its untrusted-data rule) is paid
            # once, by the first selected fact, and counts against the cap.
            overhead = 0 if selected else header_cost
            if self.world_fact_max_tokens <= 0 or used + overhead + cost > self.world_fact_max_tokens:
                dropped += 1
                continue
            selected.append({"id": fact_id, "text": text})
            used += cost + overhead
        spec.world_facts = selected
        selected_tokens = used
        collector = current_collector()
        decision = DecisionRecord.build(
            tenant_id=str(getattr(collector, "tenant_id", None) or tenant_id or "default"),
            actor="system",
            action="world_knowledge",
            subject=character_id,
            inputs={
                "script": "world_knowledge", "character_id": character_id,
                "conversation_id": conversation_id, "as_of": float(now),
                "token_budget": self.world_fact_max_tokens,
                "candidates_hash": candidates_hash,
            },
            policy_version=self.policy_version,
            model_version=self.model_version,
            scores={
                "candidate_count": float(len(rows)), "selected_count": float(len(selected)),
                "selected_tokens": float(selected_tokens),
                "header_tokens": float(header_cost if selected else 0),
                "token_budget": float(self.world_fact_max_tokens),
                "dropped_count": float(dropped), "rejected_count": float(rejected),
            },
            outcome="attached" if selected else "empty",
            trace_id=getattr(collector, "trace_id", None) or new_request_id(),
            created_at=self.now(),
        )
        record_decision(self.repo, decision, session_id=conversation_id)
        return selected

    @staticmethod
    def _persona_trace_attributes(
        version: Optional[Dict[str, Any]],
    ) -> Dict[str, Any]:
        if version is None:
            return {}
        return {"persona_version_id": version["id"],
                "persona_spec_hash": version["spec_hash"],
                "persona_rules_hash": version["rules_hash"]}

    def upgrade_conversation_persona(
        self, conversation_id: str, payload: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Explicitly switch a conversation to another version of its Lar (#28).

        ``expected_persona_version_id`` makes the switch a compare-and-set;
        switching to the current version is an idempotent no-op.
        """
        conversation = self._require_conversation(conversation_id)
        self._require_character(conversation["character_id"])
        target_id = require_str(payload, "persona_version_id", max_length=128)
        expected = payload.get("expected_persona_version_id")
        if expected is not None:
            expected = require_str(payload, "expected_persona_version_id", max_length=128)
        current = conversation.get("persona_version_id")
        try:
            target = self.repo.get_persona_version(target_id)
        except PersonaVersionNotFound:
            raise ApiError(404, "persona_version_not_found", "persona version not found") from None
        if target["character_id"] != conversation["character_id"]:
            raise ApiError(404, "persona_version_not_found", "persona version not found")
        if expected is not None and str(current or "") != expected:
            raise ApiError(
                409, "persona_version_conflict",
                "conversation persona changed; re-read and retry",
            )
        if target_id == current:
            return {
                "conversation": self._conversation_summary(conversation),
                "previous_persona_version_id": current,
                "decision_id": None,
                "changed": False,
            }
        actor = str(current_principal().get("sub") or "operator")
        tenant = current_tenant()
        if not self.repo.compare_and_set_conversation_persona(
            conversation_id, tenant_id=tenant, expected=current, target=target_id
        ):
            raise ApiError(
                409, "persona_version_conflict",
                "conversation persona changed; re-read and retry",
            )
        decision = DecisionRecord.build(
            tenant_id=tenant, actor=actor, action="persona_upgrade",
            subject=conversation_id,
            inputs={"conversation_id": conversation_id,
                    "character_id": conversation["character_id"],
                    "from_persona_version_id": current,
                    "to_persona_version_id": target_id},
            policy_version=self.policy_version, model_version=self.model_version,
            scores={}, outcome="upgraded",
            trace_id=current_trace_id() or new_request_id(), created_at=self.now())
        decision_id = (
            record_decision(self.repo, decision, session_id=conversation_id)
            or decision.decision_id
        )
        self._append_event(
            "conversation.persona.upgraded",
            {"actor": actor, "tenant_id": tenant, "decision_id": decision_id,
             "target": conversation_id,
             "character_id": conversation["character_id"],
             "before": current, "after": target_id, "semver": target["semver"],
             "spec_hash": target["spec_hash"], "rules_hash": target["rules_hash"]},
            session_id=conversation_id,
        )
        updated = self._require_conversation(conversation_id)
        return {
            "conversation": self._conversation_summary(updated),
            "previous_persona_version_id": current,
            "decision_id": decision_id,
            "changed": True,
        }

    def bulk_upgrade_character_persona(
        self, character_id: str, payload: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Preview or apply a bulk persona upgrade for a character (#28).

        A preview signs the affected conversation ids and their current pins;
        apply re-checks every pin atomically and rolls the whole batch back if
        any conversation moved. Nothing is written by a preview.
        """
        character = self._require_character(character_id)
        tenant = current_tenant()
        if payload.get("token") is None:
            target_id = require_str(payload, "persona_version_id", max_length=128)
            try:
                target = self.repo.get_persona_version(target_id)
            except PersonaVersionNotFound:
                raise ApiError(404, "persona_version_not_found", "persona version not found") from None
            if target["character_id"] != character["id"]:
                raise ApiError(404, "persona_version_not_found", "persona version not found")
            affected = sorted(
                (item for item in self.repo.list_conversations(character_id, tenant_id=tenant)
                 if item.get("persona_version_id") != target_id),
                key=lambda item: item["id"],
            )
            if len(affected) > PERSONA_BULK_MAX:
                raise ApiError(
                    422, "too_many_conversations",
                    "bulk persona upgrade supports at most {} conversations".format(PERSONA_BULK_MAX),
                )
            by_current: Dict[str, int] = {}
            for item in affected:
                key = str(item.get("persona_version_id") or "unpinned")
                by_current[key] = by_current.get(key, 0) + 1
            claims = {
                "op": "persona_bulk_upgrade",
                "character_id": character_id,
                "to": target_id,
                "pins": [[item["id"], item.get("persona_version_id")] for item in affected],
                "tid": tenant,
                "sub": str(current_principal().get("sub") or ""),
            }
            token, expires_at = sign_control(
                claims, self._bulk_secret(), ttl=BULK_CONFIRM_TTL, now=self.now()
            )
            return {
                "dry_run": True,
                "character_id": character_id,
                "persona_version_id": target_id,
                "semver": target["semver"],
                "matched": len(affected),
                "by_current_version": by_current,
                "samples": [
                    {"id": item["id"],
                     "persona_version_id": item.get("persona_version_id"),
                     "user_id": item.get("user_id")}
                    for item in affected[:BULK_PREVIEW_SAMPLES]
                ],
                "token": token,
                "expires_at": expires_at,
            }
        token = require_str(payload, "token", max_length=500000)
        try:
            claims = verify_control(token, self._bulk_secret(), now=self.now())
        except ControlTokenExpired as error:
            raise ApiError(410, "preview_expired", str(error))
        except Exception as error:
            raise ApiError(403, "invalid_token", str(error))
        if claims.get("op") != "persona_bulk_upgrade":
            raise ApiError(403, "invalid_token", "token was minted for another operation")
        if claims.get("character_id") != character_id:
            raise ApiError(403, "invalid_token", "token was minted for another character")
        if claims.get("tid") != tenant:
            raise ApiError(403, "invalid_token", "token was minted for another tenant")
        if str(claims.get("sub") or "") != str(current_principal().get("sub") or ""):
            raise ApiError(403, "invalid_token", "token was minted for another principal")
        target_id = str(claims.get("to") or "")
        try:
            target = self.repo.get_persona_version(target_id)
        except PersonaVersionNotFound:
            raise ApiError(404, "persona_version_not_found", "persona version not found") from None
        if target["character_id"] != character_id:
            raise ApiError(404, "persona_version_not_found", "persona version not found")
        raw_pins = claims.get("pins")
        if not isinstance(raw_pins, list) or len(raw_pins) > PERSONA_BULK_MAX:
            raise ApiError(403, "invalid_token", "token pins are malformed")
        expected: Dict[str, Optional[str]] = {}
        for item in raw_pins:
            if not isinstance(item, list) or len(item) != 2 or not isinstance(item[0], str):
                raise ApiError(403, "invalid_token", "token pins are malformed")
            pin = item[1]
            if pin is not None and not isinstance(pin, str):
                raise ApiError(403, "invalid_token", "token pins are malformed")
            expected[item[0]] = pin
        if len(expected) != len(raw_pins):
            raise ApiError(403, "invalid_token", "token pins are malformed")
        if expected and not self.repo.bulk_upgrade_conversation_persona(
            character_id, tenant_id=tenant, expected=expected, target=target_id
        ):
            stale = []
            for conversation_id, pin in expected.items():
                row = self.repo.get_conversation(conversation_id, tenant_id=tenant)
                if (row is None or row.get("character_id") != character_id
                        or row.get("persona_version_id") != pin):
                    stale.append(conversation_id)
            stale.sort()
            raise ApiError(
                409, "preview_stale",
                "the preview is stale for: " + ", ".join(stale),
                extra={"ids": stale},
            )
        result: Dict[str, Any] = {
            "dry_run": False,
            "character_id": character_id,
            "persona_version_id": target_id,
            "semver": target["semver"],
            "spec_hash": target["spec_hash"],
            "rules_hash": target["rules_hash"],
            "changed": len(expected),
            "conversation_ids": sorted(expected),
            "decision_id": None,
        }
        if not expected:
            return result
        actor = str(current_principal().get("sub") or "operator")
        decision = DecisionRecord.build(
            tenant_id=tenant, actor=actor, action="persona_bulk_upgrade",
            subject=character_id,
            inputs={"character_id": character_id,
                    "conversation_ids": sorted(expected),
                    "to_persona_version_id": target_id,
                    "from_persona_version_ids": sorted({
                        str(pin) for pin in expected.values() if pin is not None
                    })},
            policy_version=self.policy_version, model_version=self.model_version,
            scores={"conversations": len(expected)}, outcome="upgraded",
            trace_id=current_trace_id() or new_request_id(), created_at=self.now())
        decision_id = record_decision(self.repo, decision) or decision.decision_id
        for conversation_id in sorted(expected):
            self._append_event(
                "conversation.persona.upgraded",
                {"actor": actor, "tenant_id": tenant, "decision_id": decision_id,
                 "target": conversation_id, "character_id": character_id,
                 "before": expected[conversation_id], "after": target_id,
                 "semver": target["semver"], "spec_hash": target["spec_hash"],
                 "rules_hash": target["rules_hash"], "bulk": True},
                session_id=conversation_id,
            )
        result["decision_id"] = decision_id
        return result

    def list_messages(self, conversation_id: str) -> List[Dict[str, Any]]:
        self._require_conversation(conversation_id)
        return self.repo.list_messages(conversation_id)

    def attach_receipts(
        self, conversation_id: str, messages: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Attach the retrieval receipt behind each assistant turn (#626).

        The snapshot is read in one bounded batch for the whole page, not one
        row per message, and the memory body is resolved from the live relic so
        an erased memory can never be resurrected by the receipt. A turn with
        no snapshot stays unadorned rather than reporting an empty receipt.
        """

        self._require_conversation(conversation_id)
        assistant_turns = {
            turn_key(conversation_id, int(message["turn"])): message
            for message in messages
            if message.get("role") == "assistant"
            and isinstance(message.get("turn"), int)
        }
        if not assistant_turns:
            return messages
        tenant = current_tenant()
        retrievals = self.repo.get_turn_retrievals(
            list(assistant_turns), tenant_id=tenant
        )
        traces = self.repo.get_turn_traces(
            list(assistant_turns), tenant_id=tenant
        )
        selected: Dict[str, List[Dict[str, Any]]] = {}
        memory_ids: Set[str] = set()
        for turn_id, record in retrievals.items():
            rows = [
                dict(candidate)
                for candidate in record.get("candidates") or []
                if isinstance(candidate, dict) and candidate.get("selected")
            ][:RECEIPT_LIMIT]
            selected[turn_id] = rows
            for row in rows:
                memory_id = str(row.get("memory_id") or "").strip()
                if memory_id:
                    memory_ids.add(memory_id)
        memories = (
            self.repo.get_memories(list(memory_ids), tenant_id=tenant)
            if memory_ids
            else {}
        )
        for turn_id, message in assistant_turns.items():
            rows = selected.get(turn_id)
            if rows is None:
                continue
            trace = traces.get(turn_id) or {}
            candidates = []
            erased = False
            for row in rows:
                memory_id = str(row.get("memory_id") or "").strip()
                memory = memories.get(memory_id)
                status = (
                    str(getattr(memory, "status", "active") or "active")
                    if memory is not None
                    else "missing"
                )
                active = memory is not None and status == "active"
                text = (memory.text or "") if active and memory is not None else None
                # A corrected relic is not an erased one. ``correct_memory``
                # supersedes the old row and leaves ``meta.superseded_by``
                # pointing at the body that replaced it, so the chip can say
                # "corrected" and open the successor instead of telling the
                # reader the memory was deleted (#626 P18b-3). Everything else
                # without a body stays erased.
                corrected_to = (
                    str(
                        (getattr(memory, "meta", None) or {}).get("superseded_by")
                        or ""
                    )
                    if memory is not None and status == "superseded"
                    else ""
                )
                is_erased = text is None and not corrected_to
                erased = erased or is_erased
                candidates.append(
                    {
                        "memory_id": memory_id,
                        "kind": str(row.get("kind") or "fact"),
                        "branch_id": str(row.get("branch_id") or "main"),
                        "source_turn": max(0, int(row.get("source_turn") or 0)),
                        "score": row.get("score"),
                        "components": row.get("components") or {},
                        "matched_terms": row.get("matched_terms") or [],
                        "reason": str(row.get("reason") or ""),
                        "text": (
                            text[:MAX_CANDIDATE_TEXT]
                            if text is not None
                            else None
                        ),
                        "text_truncated": (
                            text is not None and len(text) > MAX_CANDIDATE_TEXT
                        ),
                        "erased": is_erased,
                        "corrected_to": corrected_to or None,
                    }
                )
            message["receipt"] = {
                "turn_id": turn_id,
                "trace_id": trace.get("trace_id"),
                "prompt_hash": trace.get("prompt_hash"),
                "candidates": candidates,
                "erased": erased,
            }
        return messages

    def branch_conversation(
        self, conversation_id: str, payload: Dict[str, Any]
    ) -> Dict[str, Any]:
        parent = self._require_conversation(conversation_id)
        child = {
            "id": "conv_" + uuid.uuid4().hex[:12],
            "character_id": parent["character_id"],
            "user_id": parent["user_id"],
            "branch_id": "branch_" + uuid.uuid4().hex[:12],
            "parent_id": conversation_id,
            "turn": int(parent["turn"]),
            "created_at": self.now(),
            "tenant_id": parent.get("tenant_id", current_tenant()),
        }
        self.repo.save_conversation(child)

        copied = []
        for message in self.repo.list_messages(conversation_id):
            copied.append(
                {
                    "id": "msg_" + uuid.uuid4().hex[:12],
                    "conversation_id": child["id"],
                    "role": message["role"],
                    "text": message["text"],
                    "turn": int(message["turn"]),
                    "sequence": int(message.get("sequence", 0)),
                    "engine": message.get("engine"),
                    "created_at": message["created_at"],
                    "meta": dict(message.get("meta") or {}, copied_from=message["id"]),
                }
            )
        # #606: the write is the guard, as it is in ``regenerate`` (#583). A
        # child erased between the row insert and this copy must not continue
        # as a fork: no memory clones, no event, and the route reports the
        # conversation as missing rather than handing back a dead summary.
        if not self.repo.replace_messages(child["id"], copied):
            raise ApiError(404, "not_found", "conversation not found")

        source = self.repo.list_memories(parent["character_id"], parent["branch_id"])
        clones = fork(
            source,
            parent["branch_id"],
            child["branch_id"],
            user_id=str(parent["user_id"]),
        )
        for clone in clones:
            self.repo.save_memory(clone)
            self._memories_changed()
        self._copy_embeddings(clones)

        self._append_event(
            "conversation.branched",
            {"parent_id": conversation_id, "child_id": child["id"]},
            session_id=child["id"],
        )
        return self._conversation_summary(child)

    def rollback_conversation(
        self, conversation_id: str, payload: Dict[str, Any]
    ) -> Dict[str, Any]:
        conversation = self._require_conversation(conversation_id)
        to_turn = require_int(
            payload,
            "to_turn",
            minimum=0,
            maximum=int(conversation["turn"]),
            default=0,
        )

        source = self.repo.list_memories(
            conversation["character_id"], conversation["branch_id"]
        )
        # #606 review F1/F2: ``rollback`` mutates the rows it is handed and
        # returns pre-existing branch memories, not rows this call created --
        # branch ``"main"`` is shared by every conversation on the character,
        # and a scoped erase deliberately keeps the rows outside its scopes.
        # The undo therefore restores the ``(status, meta)`` this call wrote
        # and must never delete a row it did not create.
        before = {
            memory.id: (memory.status, copy.deepcopy(memory.meta))
            for memory in source
        }
        # A branch is shared by every conversation on the character, including
        # a second conversation of the same person (#621). The messages this
        # rollback removes are the only ones whose relics it may tombstone, so
        # conversation B's turn 3 survives a rollback of A's turn 3.
        removed_source_ids = {
            str(message["id"])
            for message in self.repo.list_messages(conversation_id)
            if int(message.get("turn", 0)) > to_turn
        }
        # Only ``main`` is shared across conversations; a forked child branch
        # belongs to the child and keeps the turn-only rule, so its clones are
        # tombstoned even though they kept the parent's ``source_id`` (#621).
        changed = rollback(
            source,
            conversation["branch_id"],
            to_turn,
            user_id=str(conversation["user_id"]),
            source_ids=(
                removed_source_ids
                if conversation["branch_id"] == "main"
                else None
            ),
        )
        written = []
        for memory in changed:
            # #606 F1: the tombstone write must not resurrect a row an erase
            # just removed. The conditional save also tells the undo below
            # which writes landed and are therefore ours to take back.
            if self.repo.save_memory_if_present(memory):
                written.append(memory)
                self._memories_changed()

        def undo_written() -> None:
            for memory in written:
                status, meta = before[memory.id]
                memory.status = status
                memory.meta = dict(meta)
                # Restore only a row that still exists: an erase that removed
                # it after this call wrote must not get its relic re-inserted.
                if self.repo.save_memory_if_present(memory):
                    self._memories_changed()

        messages = [
            message
            for message in self.repo.list_messages(conversation_id)
            if int(message.get("turn", 0)) <= to_turn
        ]
        # #606: a refused replace means the conversation is gone, so the row
        # is not re-inserted and no rollback event is appended. Same typed 404
        # the settlement and regenerate routes report (#567, #583).
        #
        # The guard has to stay behind the tombstone writes, and it has to undo
        # them when it refuses. A guard moved *before* the writes would be
        # worse: the erase would land after a check that already passed and
        # the rollback would report success over an erased conversation.
        if not self.repo.replace_messages(conversation_id, messages):
            undo_written()
            raise ApiError(404, "not_found", "conversation not found")
        # Only advance the turn counter: a concurrent persona upgrade committed
        # while this rollback was working must not be overwritten by our stale
        # conversation snapshot. Missing/foreign rows still answer typed 404.
        if not self.repo.save_conversation_turn(
            conversation_id, tenant_id=current_tenant(), turn=to_turn
        ):
            undo_written()
            raise ApiError(404, "not_found", "conversation not found")
        conversation = self._require_conversation(conversation_id)

        self._append_event(
            "conversation.rolled_back",
            {"to_turn": to_turn, "tombstoned": len(written)},
            session_id=conversation_id,
        )
        return {
            "rolled_back": [memory.to_dict() for memory in changed],
            "conversation": self._conversation_summary(conversation),
        }

    # ------------------------------------------------------------------ messages
    def _check_budget(
        self,
        conversation: Dict[str, Any],
        character: Dict[str, Any],
        now: float,
        *,
        turn_id: Optional[str] = None,
    ) -> None:
        if self.budget is None:
            return
        self.budget.check(
            tenant_id=current_tenant(),
            character_id=character["id"],
            user_id=conversation["user_id"],
            conversation_id=conversation["id"],
            turn_id=turn_id or str(int(conversation["turn"]) + 1),
            now=now,
        )

    def _injection_verdict(
        self,
        conversation: Dict[str, Any],
        history: Sequence[Mapping[str, Any]],
        text: str,
    ) -> Optional[Dict[str, Any]]:
        """Score the turn and record the decision when it is consequential.

        Only the last twelve turns are scored as a window, so a long benign
        history cannot turn every turn into a whole-conversation scan. A
        blocked turn is refused before extraction, so an instruction aimed at
        the model cannot become a memory. A quoted hit is exempted but still
        recorded: that is the difference between "a novel quoted this line" and
        "the user told the model to ignore its rules".
        """

        # Score what the user said, not what the companion answered: an
        # assistant turn between two halves of a split payload must not hide
        # it, and model text is not an input surface.
        window = [
            {"role": "user", "text": str(turn.get("text") or "")}
            for turn in list(history)[-12:]
            if turn.get("role") == "user"
        ]
        result = score_conversation(window + [{"role": "user", "text": text}])
        quoted = bool(result.pop("quoted", False))
        labels = list(result.get("labels") or [])
        score = float(result.get("score") or 0.0)
        blocked = score >= SCORE_THRESHOLD and not quoted
        if not blocked and not quoted:
            return None
        decision = DecisionRecord.build(
            tenant_id=current_tenant(),
            actor="api",
            action="prompt_injection",
            subject=conversation["id"],
            inputs={
                "script": "prompt_injection",
                "conversation_id": conversation["id"],
                "text": text,
                "labels": labels,
                "window": int(result.get("turns") or 0),
            },
            policy_version="p41-v%d" % SCORER_VERSION,
            model_version="deterministic-v1",
            scores={"injection": score, "threshold": SCORE_THRESHOLD},
            outcome="blocked" if blocked else "quoted_exempt",
            trace_id=current_trace_id() or new_request_id(),
            created_at=self.now(),
        )
        decision_id = record_decision(
            self.repo, decision, session_id=conversation["id"]
        ) or decision.decision_id
        return {
            "blocked": blocked,
            "quoted": quoted,
            "score": score,
            "labels": labels,
            "decision_id": decision_id,
            "version": SCORER_VERSION,
        }

    def _refuse_injection(
        self,
        context: Dict[str, Any],
        *,
        message_meta: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Answer a blocked turn deterministically, without extraction."""

        conversation_id = context["conversation"]["id"]
        injection = context["injection"]
        meta: Dict[str, Any] = {
            "injection_decision_id": injection["decision_id"],
            "injection_score": injection["score"],
            "scorer_version": injection["version"],
        }
        meta.update(message_meta or {})
        assistant = self._append_message(
            conversation_id,
            "assistant",
            INJECTION_REFUSAL,
            context["turn"],
            engine="promptguard",
            meta=meta,
        )
        self._record_moderation(
            {
                "content_type": "message",
                "content_id": assistant["id"],
                "action": "refuse",
                "labels": list(injection["labels"]) + ["prompt_injection"],
                "reporter_id": context["user_id"],
                "reason": "prompt_injection",
                "created_at": self.now(),
            }
        )
        self._append_event(
            "message.assistant",
            {
                "turn": context["turn"],
                "engine": "promptguard",
                "injection_decision_id": injection["decision_id"],
                "injection_score": injection["score"],
                "scorer_version": injection["version"],
            },
            session_id=conversation_id,
        )
        return {
            "reply": INJECTION_REFUSAL,
            "engine": "promptguard",
            "critic": None,
            "memories_used": [],
            "memory_written": [],
            "relationship": self._relationship(
                context["character"]["id"], context["user_id"]
            ),
            "turn": context["turn"],
            "injection": {
                "decision_id": injection["decision_id"],
                "score": injection["score"],
                "labels": injection["labels"],
                "version": injection["version"],
            },
            **self._no_claims(INJECTION_REFUSAL),
        }

    def _require_adult(
        self,
        user_id: str,
        feature: str,
        now: Optional[float] = None,
        *,
        session_id: Optional[str] = None,
    ) -> None:
        """#628: refuse a companion feature unless the subject is verified adult.

        The gate is optional per deployment. It reads stored verifications, so
        the refusal cannot be evaded by a body field. Every check is appended
        as an ``age_gate`` audit event by the gate itself; ``session_id`` is the
        conversation the refused turn belonged to, so an operator audit page
        for the tenant can attribute the row (F2).
        """

        if self.age_gate is None:
            return
        try:
            self.age_gate.require_adult(
                user_id, feature=feature, now=now, session_id=session_id
            )
        except AgeGateRefused as refusal:
            decision = refusal.decision
            raise ApiError(
                403,
                "age_gate_required",
                "adult verification is required for this feature",
                {
                    "feature": feature,
                    "reason": decision.reason,
                    "min_age": decision.min_age,
                    "required_level": decision.required_level,
                    "region": decision.resolved_region,
                    "matrix_version": decision.matrix_version,
                },
            ) from None
    def _record_canary_leak(
        self,
        context: Dict[str, Any],
        surface: str,
        *,
        count: int = 1,
    ) -> str:
        """Raise the critical event; the marker itself is never included."""

        conversation_id = context["conversation"]["id"]
        decision = DecisionRecord.build(
            tenant_id=current_tenant(),
            actor="api",
            action="canary_leak",
            subject=conversation_id,
            inputs={
                "script": "canary_leak",
                "conversation_id": conversation_id,
                "surface": surface,
                "count": int(count),
                "turn": int(context["turn"]),
            },
            policy_version="p41-v%d" % SCORER_VERSION,
            model_version="deterministic-v1",
            scores={},
            outcome="blocked",
            trace_id=current_trace_id() or new_request_id(),
            created_at=self.now(),
        )
        decision_id = (
            record_decision(self.repo, decision, session_id=conversation_id)
            or decision.decision_id
        )
        fields = {
            "kind": "canary_leak",
            "surface": surface,
            "count": int(count),
            "decision_id": decision_id,
            "scorer_version": SCORER_VERSION,
            "character_id": context["character"]["id"],
            "turn": int(context["turn"]),
        }
        self._append_event("security.critical", fields, session_id=conversation_id)
        critical_event(LOGGER, "canary leaked into %s" % surface, **fields)
        return decision_id

    def _canary_in_reply(self, context: Dict[str, Any], reply: str, surface: str) -> bool:
        canary = context.get("canary")
        if not canary or not scan_output(reply, [canary]):
            return False
        self._record_canary_leak(context, surface)
        return True

    def _stream_spoiler_scanner(self, character_id: str) -> Optional[StreamScanner]:
        """The pre-delivery scanner for a streamed reply, or ``None``.

        Only ``block`` stops a stream: ``audit`` records at finalisation and
        delivers, and ``off`` never reads. A tenant with no hidden facts gets no
        scanner, so the common deployment keeps its per-delta cost at zero.
        """

        if self.world_spoiler_guard != "block":
            return None
        hidden = self.repo.world_facts_hidden_for(
            character_id, self.now(), tenant_id=current_tenant()
        )
        if not hidden:
            return None
        return StreamScanner(hidden[: self.world_spoiler_max_facts])

    def _world_spoiler_hits(
        self,
        *,
        character_id: str,
        conversation_id: str,
        turn: int,
        reply: str,
        surface: str,
        record: bool = True,
    ) -> List[Dict[str, Any]]:
        """Facts in ``reply`` this character may not know (#30).

        The read and the scan are both skipped when the guard is ``off`` or the
        tenant has no hidden facts, so a deployment without a world bible pays
        nothing and records nothing. One decision is written per scanned reply,
        including a clean one, so an operator can answer "did the guard run on
        this turn" and not only "did it fire".
        """

        if self.world_spoiler_guard == "off":
            return []
        hidden = self.repo.world_facts_hidden_for(
            character_id, self.now(), tenant_id=current_tenant()
        )
        if not hidden:
            return []
        scanned = hidden[: self.world_spoiler_max_facts]
        hits = scan_reply(reply, scanned)
        decision = DecisionRecord.build(
            tenant_id=current_tenant(),
            actor="api",
            action="world_spoiler",
            subject=conversation_id,
            inputs={
                "script": "world_spoiler",
                "conversation_id": conversation_id,
                "character_id": character_id,
                "surface": surface,
                "turn": int(turn),
                "mode": self.world_spoiler_guard,
            },
            # The mode *is* the policy that was applied, and the stored document
            # keeps only the inputs hash -- so the mode is carried here or an
            # operator could not tell a blocked turn from an audited one.
            policy_version="p27-worldguard-v1/%s" % self.world_spoiler_guard,
            model_version="deterministic-v1",
            scores={
                "hidden_count": float(len(hidden)),
                "scanned_count": float(len(scanned)),
                "hit_count": float(len(hits)),
                "max_score": float(max([hit["score"] for hit in hits], default=0.0)),
            },
            outcome=(
                "blocked"
                if hits and self.world_spoiler_guard == "block"
                else "allowed"
            ),
            trace_id=current_trace_id() or new_request_id(),
            created_at=self.now(),
        )
        if record:
            record_decision(self.repo, decision, session_id=conversation_id)
        return hits

    def _scan_stored_trace(self, context: Dict[str, Any]) -> None:
        """Belt-and-braces: the persisted trace must not carry the marker."""

        canary = context.get("canary")
        if not canary or not self.trace_enabled:
            return
        turn_id = turn_key(context["conversation"]["id"], context["turn"])
        stored = self.repo.get_turn_trace(turn_id, tenant_id=current_tenant())
        if stored and scan_surfaces([stored], [canary]):
            self._record_canary_leak(context, "trace")

    def _chat_prelude(
        self,
        conversation_id: str,
        payload: Dict[str, Any],
        now: float,
        *,
        budget_character: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Shared chat-path prelude: validate, screen, admit, persist the turn."""

        conversation = self._require_conversation(conversation_id)
        character, spec, version = self._conversation_persona(conversation)
        persona_trace = self._persona_trace_attributes(version)
        # System-only marker for this turn. It is scanned in the reply,
        # memory writes, and the stored trace; a hit is a critical event.
        canary = new_canary()
        spec.canary = canary
        # P23b: an alarm from the persisted tracker adds one corrective
        # instruction to this turn's prompt. The tracker is read from the card,
        # so the correction clears on the first turn after the EWMA leaves the
        # hysteresis band; no extra table, model call or process memory.
        drift = load_drift(character["card"])
        if drift.alarm:
            spec.correction = drift.correction_text()

        text = require_str(payload, "text", max_length=MAX_TEXT)
        scene = optional_str(payload, "scene", max_length=MAX_NAME) or ""

        verdict = screen(text, self.policy)
        # One classification drives the reply and the resource list, so a turn
        # cannot be routed as support but answered with another region's lines.
        crisis = classify_crisis(text, verdict, region=self.policy.region)
        if verdict["action"] == "block":
            self._record_moderation(
                {
                    "content_type": "message",
                    "content_id": None,
                    "action": "block",
                    "labels": verdict["labels"],
                    "reporter_id": conversation["user_id"],
                    "reason": "policy",
                }
            )
            self._record_safety_refusal(conversation, text, verdict)
            raise ApiError(
                403,
                "policy_blocked",
                "message blocked by policy",
                {"labels": verdict["labels"]},
            )

        # Safety support replies cost nothing, so a budget rejection must not
        # turn a self-harm message away. Everything else is gated before the
        # turn is persisted, so a 402 leaves no dangling user message.
        relationship_trace: Dict[str, Any] = {}
        if verdict["action"] != "support":
            # Admission control runs after the safety verdict and before the
            # turn is persisted (#356): a principal that may not speak for this
            # conversation's subject is refused with no new turn, message or
            # event, and a self-harm turn still gets its reply above.
            self._admission_subject(conversation["user_id"])
            self._require_adult(
                conversation["user_id"], "chat", now, session_id=conversation["id"]
            )
            self._check_budget(
                conversation, budget_character or character, now
            )
            # #29: render the relationship state valid at this turn's clock
            # into the prompt and the trace. Reading the decayed view writes
            # nothing, so a refused or read-only turn cannot create a
            # relationship row. A support turn is deliberately admitted
            # without an owner check, so it must not read or attach another
            # subject's relationship state.
            relationship = self.repo.decayed_relationship(
                character["id"], conversation["user_id"], now
            )
            spec.relationship_state = render_relationship_state(relationship)
            relationship_trace = relationship_trace_attributes(relationship)

        history = self._history(conversation_id)
        # The self-harm reply outranks everything else, so that turn is not
        # also labelled as an injection attempt.
        injection = (
            None
            if verdict["action"] == "support"
            else self._injection_verdict(conversation, history, text)
        )
        # Attach world facts only when this accepted turn will actually build a
        # prompt. Refused (4xx/policy) and support/injection-refusal turns write
        # no ``world_knowledge`` decision (#30 P27b).
        if verdict["action"] != "support" and not (
            injection and injection["blocked"]
        ):
            self._attach_world_facts(
                spec,
                conversation["character_id"],
                now=now,
                conversation_id=conversation.get("id"),
            )

        turn = int(conversation["turn"]) + 1
        if not self.repo.save_conversation_turn(
            conversation_id,
            tenant_id=str(
                conversation.get("tenant_id") or current_tenant() or "default"
            ),
            turn=turn,
        ):
            raise ApiError(404, "not_found", "conversation not found")
        conversation["turn"] = turn
        branch = conversation["branch_id"]
        user_id = conversation["user_id"]

        return {
            "conversation": conversation,
            "character": character,
            "spec": spec,
            "persona_trace": persona_trace,
            "text": text,
            "verdict": verdict,
            "crisis": crisis,
            "history": history,
            "turn": turn,
            "branch": branch,
            "user_id": user_id,
            "injection": injection,
            "canary": canary,
            "scene": scene,
            "relationship_trace": relationship_trace,
        }

    def _begin_user_turn(self, context: Dict[str, Any]) -> Dict[str, Any]:
        """Persist the user message and emit ``message.user`` inside the trace.

        Every chat path calls this exactly once, while ``capture_trace`` binds
        the turn's collector (P01b-2b). The event's outbox pointer therefore
        carries the same ``trace_id`` the turn's ``turn_traces`` row does, and
        a refused turn never reaches here: ``_chat_prelude`` raises before the
        body runs, so no message or event is written.
        """

        conversation_id = context["conversation"]["id"]
        injection = context.get("injection")
        meta: Dict[str, Any] = {}
        if injection and injection["blocked"]:
            meta.update(
                {
                    "injection_blocked": True,
                    "injection_decision_id": injection["decision_id"],
                }
            )
        # P30a (#33): attribute the human row so a restart rebuilds the order.
        if context.get("scene_user_speaker"):
            meta["speaker"] = context["scene_user_speaker"]
        context["user_message"] = self._append_message(
            conversation_id,
            "user",
            context["text"],
            context["turn"],
            meta=meta or None,
        )
        self._append_event(
            "message.user",
            {"turn": context["turn"], "text": context["text"]},
            session_id=conversation_id,
        )
        return context["user_message"]

    # --------------------------------------------------------------- provenance
    def _start_trace(self, context: Dict[str, Any]) -> Any:
        trace = start_turn_trace(
            self.repo,
            conversation_id=context["conversation"]["id"],
            turn=context["turn"],
            tenant_id=current_tenant(),
            user_id=context.get("user_id"),
            metrics=self.metrics,
            enabled=self.trace_enabled,
            clock=self.now,
            exporter=self.trace_exporter,
            sample_rate=self.trace_sample_rate,
        )
        trace.set(context.get("persona_trace") or {})
        trace.set(context.get("relationship_trace") or {})
        return trace

    def _count_trace_drop(self, reason: str) -> None:
        """Count a dropped trace without letting the counter break the turn."""

        try:
            self.metrics.inc(
                "lares_trace_dropped_total", labels={"reason": reason}
            )
        except Exception:
            LOGGER.warning("could not count trace drop %s", reason)

    def _finish_trace(self, trace: Any) -> None:
        """Attach the ledger summary and persist the turn trace.

        Tracing never breaks a turn: a collector failure is counted and the
        request's result is returned unchanged. A store write that raises is
        counted by the collector itself as ``write_failed`` (that is where the
        erase guard runs, so a raising guard lands there too), and a broken
        counter is swallowed there as well; what reaches this handler is a
        ``finish()`` that raised for some other reason, and it is counted as
        ``finish_failed``. Either way it is logged and counted, never raised
        over the settle error the turn is already reporting (#593).
        """

        if trace is None:
            return
        try:
            rows = self.repo.list_usage_records(
                conversation_id=trace.conversation_id,
                since=max(0.0, float(trace.created_at) - 5.0),
                limit=200,
            )
            rows = [
                row for row in rows if str(row.get("turn_id")) == str(trace.turn)
            ]
            if rows:
                currencies = sorted(
                    {str(row.get("currency") or "usd") for row in rows}
                )
                trace.set(
                    {
                        "cost_micros": sum(
                            int(row.get("cost_micros") or 0) for row in rows
                        ),
                        "currency": currencies[0] if len(currencies) == 1 else "mixed",
                        "models": sorted(
                            {str(row.get("model")) for row in rows}
                        ),
                        "price_versions": sorted(
                            {str(row.get("price_version")) for row in rows}
                        ),
                        "attempts": len(rows),
                        "estimated_records": sum(
                            1 for row in rows if int(row.get("estimated") or 0)
                        ),
                        "prompt_tokens": sum(
                            int(row.get("prompt_tokens") or 0) for row in rows
                        ),
                        "completion_tokens": sum(
                            int(row.get("completion_tokens") or 0) for row in rows
                        ),
                    }
                )
        except Exception:  # provenance is an observer, never a chat dependency
            self._count_trace_drop("usage_summary")
        try:
            # #567/#582: the conversation's existence travels with the trace
            # write, not as a read taken here. An erase that lands between this
            # call and the store then refuses the row instead of leaving the
            # erased prompt in ``turn_traces`` for ``dsar_export`` to return;
            # the tracer counts the refusal as
            # ``lares_trace_dropped_total{reason="conversation_erased"}``.
            trace.finish(
                require_existing_conversation=(
                    trace.conversation_id is not None
                )
            )
        except Exception as error:
            # #593: finishing is best effort, but its failure must not replace
            # the settle error the turn is about to report. ``TurnTrace.finish``
            # already swallows a raising store write (the erase guard runs
            # inside it) and a raising counter; what escapes to here failed for
            # some other reason, so it is counted as ``finish_failed`` and
            # never blamed on the erase guard it did not touch.
            LOGGER.warning("trace finish failed: %s", type(error).__name__)
            self._count_trace_drop("finish_failed")

    def _extract_and_write(
        self, context: Dict[str, Any], turn: int
    ) -> Dict[str, Any]:
        """Run or queue the agent-path extraction for a settled turn."""

        record = self._extraction_record(context, turn)
        if self.async_extraction:
            self._queue_extraction(record)
            return {"status": "queued"}

        summary = self._apply_extraction(record)
        summary["status"] = "applied"
        return summary

    def _canon_rules(self, spec: PersonaSpec) -> Any:
        """Compile a spec's canon, or answer ``422 canon_invalid`` (#25).

        A spec whose canon cannot compile is a character bug, not a reply bug;
        both the repair loop and the terminal gate go through here so neither
        path can turn ``compile_canon``'s ``ValueError`` into a raw 500, and the
        repair loop cannot start on rules it could not compile either.
        """

        try:
            return compile_canon(spec)
        except ValueError as error:
            raise ApiError(
                422,
                "canon_invalid",
                f"character canon does not compile: {error}",
                extra={"canon_error": str(error)},
            ) from error

    @staticmethod
    def _canon_eval_attributes(
        rules: Any, attempt: int, outcome: str,
        found: Sequence[Dict[str, Any]], *, streamed: bool = False,
        evaluated: Optional[Sequence[Any]] = None,
    ) -> Dict[str, Any]:
        """Bounded trace fields for one canon evaluation (#25).

        ``rules`` is the compiled ruleset that supplies ``rules_hash``;
        ``evaluated`` is the subset that actually ran for this outcome and
        defaults to the full set when omitted.
        """

        items = list(found)
        checked = rules if evaluated is None else evaluated
        rule_ids = [rule.rule_id for rule in checked]
        attrs: Dict[str, Any] = {
            "attempt": attempt, "outcome": outcome,
            "rules": rule_ids, "rules_count": len(rule_ids),
            "rules_truncated": len(rule_ids) > MAX_LIST_ITEMS,
            "rules_hash": rules.rules_hash,
            "violations": [
                {"rule_id": item["rule_id"], "severity": item["severity"]}
                for item in items[:MAX_LIST_ITEMS]
            ],
            "violations_count": len(items),
            "hard": sum(1 for item in items if item["severity"] == "hard"),
            "soft": sum(1 for item in items if item["severity"] == "soft"),
        }
        if streamed:
            attrs["streamed"] = True
        return attrs

    def _repair_canon(
        self,
        spec: PersonaSpec,
        reply: str,
        generate: Callable[[PersonaSpec], str],
        *,
        canary: str = "",
    ) -> Tuple[str, List[Dict[str, Any]], bool]:
        """Regenerate a hard-rejected reply, capped at ``MAX_CANON_REPAIRS``.

        Each attempt is screened and validated in memory. A clean repair is
        delivered; when every attempt fails, a card greeting that itself passes
        canon is the safe in-character fallback. Without one the loop itself
        still never calls :meth:`_enforce_canon`: it returns the last candidate
        and the caller's terminal gate records the single moderation row and
        raises the typed 422. ``canary`` is the caller's marker, so a hit stops
        repair before evidence text can reach a prompt; a reply the output
        policy replaces is not judged against canon (the same precedence as the
        streaming path).

        Returns the candidate, the failed attempts, and whether the greeting
        fallback was used.
        """

        rules = self._canon_rules(spec)
        if not rules:
            return reply, [], False
        attempts: List[Dict[str, Any]] = []
        candidate = reply
        repaired_to_clean = False
        screened = False
        leaked = False
        collector = current_collector()

        def record_evaluation(
            attempt: int, outcome: str, found: Sequence[Dict[str, Any]],
            evaluated: Optional[Sequence[Any]] = None,
        ) -> None:
            if collector is not None:
                attrs = self._canon_eval_attributes(
                    rules, attempt, outcome, found, evaluated=evaluated)
                with collector.span("canon.evaluate", attrs):
                    pass

        for index in range(MAX_CANON_REPAIRS + 1):
            if canary and scan_output(candidate, [canary]):
                leaked = True
                # Canon was never run on a leaked candidate.
                record_evaluation(index + 1, "canary", [], evaluated=())
                break
            delivered, verdict = self._screen_reply(candidate)
            if verdict["action"] != "allow":
                screened = True
                # A policy-screened candidate never reaches canon.
                record_evaluation(index + 1, "screened", [], evaluated=())
                break
            found = validate_reply(delivered, {}, rules)
            hard = [
                item for item in found if item["severity"] == "hard"
            ]
            if not hard:
                repaired_to_clean = True
                record_evaluation(index + 1, "clean", found)
                break
            record_evaluation(index + 1, "violation", found)
            attempts.append(
                {
                    "attempt": index + 1,
                    "rules": [item["rule_id"] for item in hard],
                }
            )
            if index >= MAX_CANON_REPAIRS:
                break
            target = repair_spec(spec, hard)
            if collector is None:
                candidate = generate(target)
                continue
            with collector.span(
                "canon.repair",
                {
                    "attempt": index + 1,
                    "rules": [item["rule_id"] for item in hard][
                        :MAX_REPAIR_RULES
                    ],
                    "rules_hash": rules.rules_hash,
                    "reply_hash": hashlib.sha256(
                        candidate.encode("utf-8")
                    ).hexdigest()[:16],
                },
            ):
                candidate = generate(target)
        used_fallback = False
        if attempts and not repaired_to_clean and not screened and not leaked:
            # The card asks for a safe in-character line after the last failed
            # regeneration. A card greeting is the only candidate that is not
            # invented at runtime, so it is delivered only if it passes canon.
            greeting = str(spec.greeting or "").strip()
            if greeting:
                delivered, verdict = self._screen_reply(greeting)
                fallback_hard = [
                    item
                    for item in validate_reply(delivered, {}, rules)
                    if item["severity"] == "hard"
                ]
                if verdict["action"] == "allow" and not fallback_hard:
                    used_fallback = True
                    candidate = delivered
                    if collector is not None:
                        with collector.span(
                            "canon.fallback",
                            {
                                "rules": attempts[-1]["rules"][:MAX_REPAIR_RULES],
                                "rules_hash": rules.rules_hash,
                            },
                        ):
                            pass
        if attempts and not screened and not leaked:
            # A policy-screened reply is not a canon outcome; that path has
            # its own moderation label and must not be counted as a block.
            if repaired_to_clean:
                outcome = "repaired"
            elif used_fallback:
                outcome = "fallback"
            else:
                outcome = "blocked"
            self.metrics.inc(
                "lares_canon_repairs_total",
                labels={"outcome": outcome},
            )
        return candidate, attempts, used_fallback

    def _enforce_canon(
        self, spec: PersonaSpec, reply: str, user_message_id: Optional[str]
    ) -> List[Dict[str, Any]]:
        """Validate a reply; a hard violation is typed and recorded, never stored.

        Only rule ids reach moderation, so blocked text cannot leak into a
        later prompt. A spec whose canon cannot compile is a character bug
        rather than a reply bug, and it answers ``422 canon_invalid`` instead
        of raising whatever ``compile_canon`` raised as a raw 500.
        """

        rules = self._canon_rules(spec)
        if not rules:
            return []
        violations = validate_reply(reply, {}, rules)
        hard = [item for item in violations if item["severity"] == "hard"]
        if not hard:
            return violations
        self._record_moderation({
            "content_type": "reply", "content_id": user_message_id,
            "action": "rejected", "labels": [item["rule_id"] for item in hard],
            "reporter_id": "system:canon", "reason": "canon violation",
            "created_at": self.now(),
        })
        raise ApiError(422, "canon_violation", "reply violates a hard canon rule",
                       extra={"violations": hard, "rules_hash": rules.rules_hash})

    def _record_stream_canon(
        self,
        context: Dict[str, Any],
        violations: Sequence[Dict[str, Any]],
        *,
        trace: Optional[Any] = None,
        evaluated: Optional[Sequence[Any]] = None,
    ) -> None:
        """Record a streamed hard violation; only rule ids are stored (#25)."""

        self._record_moderation(
            {
                "content_type": "reply",
                "content_id": context["user_message"]["id"],
                "action": "rejected",
                "labels": [item["rule_id"] for item in violations],
                "reporter_id": "system:canon",
                "reason": "canon violation (streamed)",
                "created_at": self.now(),
            }
        )
        collector = trace if trace is not None else current_collector()
        if collector is None:
            return
        rules = self._canon_rules(context["spec"])
        attrs = self._canon_eval_attributes(
            rules, 1, "violation", violations, streamed=True,
            evaluated=evaluated)
        with collector.span("canon.evaluate", attrs):
            pass

    def _finalize_reply(
        self,
        context: Dict[str, Any],
        reply: str,
        turn: int,
        *,
        engine: Optional[str] = None,
        extraction: Optional[Dict[str, Any]] = None,
        message_meta: Optional[Dict[str, Any]] = None,
        enforce_canon: bool = True,
        canon_raise: bool = True,
        partial: bool = False,
        used: Sequence[Any] = (),
        sample: bool = True,
    ) -> Dict[str, Any]:
        """Persist the assistant turn and run the agent path.

        ``canon_raise=False`` is the streaming shape: the text is already on
        the wire by the time this runs, so a hard violation cannot become a
        422. The moderation row is still written and the turn is **not**
        stored - the payload reports the violations instead.

        ``partial`` marks a turn the model did not finish (an upstream failure,
        a cut reply, or a client disconnect). The text is kept so the user does
        not lose what arrived, but the row says it is not a complete answer and
        the console can offer a regenerate instead of presenting it as final.
        """

        resolved_engine = engine or self._engine_name()
        leaked = self._canary_in_reply(context, reply, "reply")
        if leaked:
            reply = CANARY_FALLBACK_REPLY
        delivered, screen_verdict = self._screen_reply(reply)
        # Only model-authored text is a style sample; a canary, policy or
        # canon-greeting fallback would otherwise poison the baseline after
        # one blocked turn.
        sample = (
            sample
            and not leaked
            and delivered == reply
            and not context.get("canon_fallback")
        )
        spoiler_hits = self._world_spoiler_hits(
            character_id=context["character"]["id"],
            conversation_id=context["conversation"]["id"],
            turn=turn,
            reply=delivered,
            surface="reply",
        )
        if spoiler_hits and self.world_spoiler_guard == "block":
            # The text never reaches storage and never reaches a later prompt.
            # The streaming shape cannot un-send what is already on the wire, so
            # it reports the hits and leaves the turn unstored, exactly as a
            # streamed canon violation does.
            if canon_raise:
                raise ApiError(
                    422,
                    "world_spoiler",
                    "reply states a world fact this character may not know",
                    extra={"violations": spoiler_hits},
                )
            return {
                "reply": delivered,
                "engine": resolved_engine,
                "stored": False,
                "extraction": {"status": "skipped"},
                "memories_used": [],
                "memory_written": [],
                "relationship": None,
                "turn": turn,
                "world_spoiler": spoiler_hits,
            }
        canon_violations: List[Dict[str, Any]] = []
        if enforce_canon and screen_verdict["action"] == "allow":
            try:
                canon_violations = self._enforce_canon(
                    context["spec"], delivered, context["user_message"]["id"]
                )
            except ApiError as error:
                if canon_raise:
                    raise
                violations = list((error.extra or {}).get("violations") or [])
                return {
                    "reply": delivered,
                    "engine": resolved_engine,
                    "stored": False,
                    "extraction": {"status": "skipped"},
                    "memories_used": [],
                    "memory_written": [],
                    "relationship": None,
                    "turn": turn,
                    "canon_violations": violations,
                }
        critic = score_reply(context["spec"], delivered)

        meta: Dict[str, Any] = dict(message_meta or {})
        if partial:
            meta["partial"] = True
        if context.get("canon_fallback"):
            meta["canon_fallback"] = True
        if screen_verdict["action"] != "allow":
            meta["screened"] = True
            meta["screen_action"] = screen_verdict.get("action")

        assistant = self._append_message(
            context["conversation"]["id"],
            "assistant",
            delivered,
            turn,
            engine=resolved_engine,
            meta=meta,
        )
        if screen_verdict["action"] != "allow":
            self._record_moderation(
                {
                    "content_type": "message",
                    "content_id": assistant["id"],
                    "action": "screened",
                    "labels": list(screen_verdict.get("labels") or []),
                    "reporter_id": "system:safety",
                    "reason": "output policy: "
                    + str(screen_verdict.get("action")),
                    "created_at": self.now(),
                }
            )

        self._append_event(
            "message.assistant",
            {"turn": turn, "engine": resolved_engine},
            session_id=context["conversation"]["id"],
        )
        self._record_persona_drift(context, delivered, sample=sample)
        self._save_turn_record(
            conversation_id=context["conversation"]["id"],
            character_id=context["character"]["id"],
            user_id=context.get("user_id"),
            turn=turn,
            output=delivered,
            used=used,
            canary=context.get("canary"),
        )

        if extraction is None:
            extraction = self._extract_and_write(context, turn)

        relationship = self._touch_relationship(
            context["character"]["id"], context["user_id"], self.now()
        )
        state = self.repo.get_state(context["character"]["id"]) or LarState(
            lar_id=context["character"]["id"]
        )
        interact(state, self.now(), sentiment=0.1)
        self.repo.save_state(state)

        return {
            "reply": delivered,
            "engine": resolved_engine,
            "critic": critic,
            "extraction": extraction,
            "memories_used": [],
            "memory_written": [],
            "relationship": relationship,
            "turn": turn,
            **({"canon_violations": canon_violations} if canon_violations else {}),
        }

    def _record_persona_drift(
        self, context: Dict[str, Any], reply: str, *, sample: bool = True
    ) -> None:
        """Fold one delivered reply into the character's drift baseline.

        The read, the card write and the ``persona.drift`` event share one
        transaction, so concurrent turns cannot lose a sample or persist an
        alarm without its audit record. The event carries aggregate scores
        only, never reply text or a user identifier.
        """

        if not sample:
            return
        character_id = str(context["character"]["id"])
        tenant = current_tenant()
        with self.repo.transaction():
            character = self.repo.get_character(
                character_id, tenant_id=tenant
            )
            # A turn that raced an erase must not resurrect the row. The reply
            # is still delivered; it simply contributes no sample.
            if character is None:
                return
            card = character.get("card")
            if not isinstance(card, dict):
                return
            was_alarm = load_drift(card).alarm
            if not record_drift_reply(card, reply):
                return
            self.repo.save_character(character)
            context["character"]["card"] = card
            tracker = load_drift(card)
            if tracker.alarm and not was_alarm:
                self._append_event(
                    "persona.drift",
                    {
                        "character_id": character_id,
                        "ewma": round(float(tracker.ewma), 6),
                        "threshold": float(tracker.threshold),
                        "features": [
                            {"name": name, "z": round(z, 3)}
                            for name, z in tracker.top_features(3)
                        ],
                    },
                    session_id=context["conversation"]["id"],
                    _in_transaction=True,
                )

    def post_message(
        self,
        conversation_id: str,
        payload: Dict[str, Any],
        *,
        now: Optional[float] = None,
    ) -> Dict[str, Any]:
        now = self.now() if now is None else now
        context = self._chat_prelude(conversation_id, payload, now)

        trace = self._start_trace(context)
        result: Dict[str, Any] = {"engine": "error"}
        with capture_trace(trace):
            try:
                if context["verdict"]["action"] == "support":
                    with trace.span("safety.bypass", {"verdict": "support"}):
                        result = self._post_message_body(context, now)
                else:
                    result = self._post_message_body(context, now)
            except BaseException:
                trace.status = "error"
                raise
            finally:
                trace.set(
                    {
                        "tenant_id": current_tenant(),
                        "character_id": context["character"]["id"],
                        "conversation_id": context["conversation"]["id"],
                        "turn": context["turn"],
                        "engine": result.get("engine") or "error",
                    }
                )
                self._finish_trace(trace)
        self._scan_stored_trace(context)
        return result

    def _support_turn(
        self,
        context: Dict[str, Any],
        *,
        message_meta: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Persist the fixed safety reply contract shared by chat and scenes."""

        conversation_id = context["conversation"]["id"]
        reply = self._crisis_reply(context)
        assistant = self._append_message(
            conversation_id,
            "assistant",
            reply,
            context["turn"],
            engine="safety",
            meta=message_meta,
        )
        self._record_moderation(
            {
                "content_type": "message",
                "content_id": assistant["id"],
                "action": "support",
                "labels": context["verdict"]["labels"],
                "reporter_id": context["user_id"],
                "reason": "self_harm",
            }
        )
        self._append_event(
            "message.assistant",
            {"turn": context["turn"], "engine": "safety"},
            session_id=conversation_id,
        )
        self._record_crisis(context, context.get("crisis"))
        return {
            "reply": reply,
            "engine": "safety",
            "memories_used": [],
            "critic": None,
            "memory_written": [],
            # Support bypasses admission, so it must not read or create
            # the conversation subject's relationship row.
            "relationship": None,
            "turn": context["turn"],
            **self._no_claims(reply),
        }

    def _post_message_body(
        self, context: Dict[str, Any], now: float
    ) -> Dict[str, Any]:
        self._begin_user_turn(context)
        conversation_id = context["conversation"]["id"]
        if context["verdict"]["action"] == "support":
            return self._support_turn(context)

        if context.get("injection") and context["injection"]["blocked"]:
            return self._refuse_injection(context)

        self._attach_context_exemplars(context)
        extraction = self._contradiction_extraction(context, context["turn"], now)
        candidates: List[Dict[str, Any]] = []
        used = self._retrieve_memories(
            context["character"]["id"],
            context["branch"],
            context["text"],
            now,
            candidates_out=candidates,
            conversation_id=conversation_id,
            user_id=context["user_id"],
        )
        lore_entries = self.repo.list_lore_entries(context["character"]["id"])
        selected_lore: List[Dict[str, Any]] = []
        lore_trace = None
        if lore_entries:
            # Lazy, like ``create_character``: the module cycle is real.
            from .lore import select

            selected_lore, lore_trace = select(lore_entries, context["text"])
        span = contextlib.nullcontext()
        collector = current_collector()
        if lore_trace is not None and collector is not None:
            span = collector.span(
                "lore.activate",
                {
                    "text_hash": lore_trace.text_hash,
                    "selected_ids": [
                        row.get("id") or row.get("entry_id") for row in selected_lore
                    ],
                    "dropped": len(lore_trace) - len(selected_lore),
                    "trace": list(lore_trace),
                },
            )

        def generate(target: PersonaSpec) -> str:
            with usage_context(
                tenant_id=current_tenant(),
                user_id=context["user_id"],
                character_id=context["character"]["id"],
                conversation_id=conversation_id,
                turn_id=str(context["turn"]),
                trace_id=current_trace_id(),
            ):
                return self.gateway.reply(
                    target,
                    used,
                    context["text"],
                    history=context["history"],
                )

        with capture_lore(selected_lore), span:
            reply, _repairs, fallback = self._repair_canon(
                context["spec"],
                generate(context["spec"]),
                generate,
                canary=str(context.get("canary") or ""),
            )
        if fallback:
            context["canon_fallback"] = True
        result = self._finalize_reply(
            context, reply, context["turn"], extraction=extraction, used=used
        )
        result.update(
            self._attribution(
                result["reply"],
                candidates,
                {str(memory.id) for memory in used},
                context["branch"],
            )
        )
        result["memories_used"] = [memory.to_dict() for memory in used]
        result["memory_written"] = [
            memory
            for memory in self.repo.list_memories(
                context["character"]["id"], context["branch"]
            )
            if memory.source_turn == context["turn"]
            and memory.source_id == context["user_message"]["id"]
        ]
        if result["extraction"].get("status") == "applied":
            result["memory_written"] = [
                memory.to_dict() for memory in result["memory_written"]
            ]
        else:
            result["memory_written"] = []
        return result

    # ------------------------------------------------------------ scenes (#33)
    def _require_scene(self, scene_id: str) -> Dict[str, Any]:
        scene = self.repo.get_scene(scene_id, tenant_id=current_tenant())
        if scene is None:
            raise ApiError(404, "not_found", "scene not found")
        return scene

    def _scene_participants(
        self, members: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        participants = []
        for member in members:
            character = self.repo.get_character(
                member["character_id"], tenant_id=current_tenant()
            )
            participants.append({
                "character_id": member["character_id"],
                "name": (character or {}).get("name") or member["character_id"],
                "role": member["role"],
            })
        return participants

    def post_scene_turn(
        self,
        scene_id: str,
        payload: Dict[str, Any],
        *,
        now: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Run one scene turn under the scene's policy and one speaker. The
        speaker is chosen before admission, so an unknown policy or an outsider
        is a typed 4xx with no write; only its persona and memory are used.
        """
        now = self.now() if now is None else now
        scene = self._require_scene(scene_id)
        members = self.repo.list_scene_members(scene_id)
        requested = payload.get("character_id")
        if requested is not None and not isinstance(requested, str):
            raise BadRequest("character_id must be a string")
        speaker_id = select_speaker(
            scene["turn_policy"],
            members,
            self.repo.list_messages(scene["conversation_id"]),
            requested,
        )
        speaker = self._require_character(speaker_id)
        context = self._chat_prelude(
            scene["conversation_id"], payload, now, budget_character=speaker
        )
        context["character"] = speaker
        context["spec"] = PersonaSpec.from_card(speaker["card"])
        context["spec"].canary = context["canary"]
        drift = load_drift(speaker["card"])
        if drift.alarm:
            context["spec"].correction = drift.correction_text()
        context["scene_speaker"] = speaker_id
        context["scene_user_speaker"] = "user"
        trace = self._start_trace(context)
        result: Dict[str, Any] = {"engine": "error"}
        with capture_trace(trace):
            try:
                result = self._post_scene_body(context, now)
            except BaseException:
                trace.status = "error"
                raise
            finally:
                trace.set(
                    {
                        "tenant_id": current_tenant(),
                        "character_id": speaker_id,
                        "conversation_id": context["conversation"]["id"],
                        "turn": context["turn"],
                        "engine": result.get("engine") or "error",
                        "scene_id": scene_id,
                    }
                )
                self._finish_trace(trace)
        self._scan_stored_trace(context)
        participants = self._scene_participants(members)
        result["speaker"] = next(
            item for item in participants if item["character_id"] == speaker_id
        )
        result["participants"] = participants
        result["turn_policy"] = scene["turn_policy"]
        return result

    def _post_scene_body(
        self, context: Dict[str, Any], now: float
    ) -> Dict[str, Any]:
        self._begin_user_turn(context)
        speaker_id = context["scene_speaker"]
        if context["verdict"]["action"] == "support":
            return self._support_turn(
                context, message_meta={"speaker": speaker_id}
            )
        if context.get("injection") and context["injection"]["blocked"]:
            return self._refuse_injection(
                context, message_meta={"speaker": speaker_id}
            )
        candidates: List[Dict[str, Any]] = []
        used = self._retrieve_memories(
            speaker_id,
            context["branch"],
            context["text"],
            now,
            candidates_out=candidates,
            conversation_id=context["conversation"]["id"],
            user_id=context["user_id"],
        )
        with usage_context(
            tenant_id=current_tenant(),
            user_id=context["user_id"],
            character_id=speaker_id,
            conversation_id=context["conversation"]["id"],
            turn_id=str(context["turn"]),
            trace_id=current_trace_id(),
        ):
            reply = self.gateway.reply(
                context["spec"],
                used,
                context["text"],
                history=context["history"],
            )
        result = self._finalize_reply(
            context,
            reply,
            context["turn"],
            message_meta={"speaker": speaker_id},
        )
        result.update(
            self._attribution(
                result["reply"],
                candidates,
                {str(memory.id) for memory in used},
                context["branch"],
            )
        )
        result["memories_used"] = [memory.to_dict() for memory in used]
        written = [
            memory
            for memory in self.repo.list_memories(speaker_id, context["branch"])
            if memory.source_turn == context["turn"]
            and memory.source_id == context["user_message"]["id"]
        ]
        result["memory_written"] = (
            [memory.to_dict() for memory in written]
            if result["extraction"].get("status") == "applied"
            else []
        )
        return result
    def open_stream(
        self,
        conversation_id: str,
        payload: Dict[str, Any],
        headers: Optional[Dict[str, str]] = None,
        *,
        now: Optional[float] = None,
    ) -> StreamHandle:
        """Authenticate and start a streaming reply."""

        principal = self._authenticate(headers or {})
        if principal is None:
            principal = {
                "sub": "local",
                "mode": "local",
                "tenant_id": "default",
                "roles": ["admin"],
            }
        set_principal(principal)
        try:
            self._authorise_key(
                "POST", ["v1", "conversations", conversation_id, "stream"]
            )
            return self._shedded_stream(
                lambda: self.stream_message(conversation_id, payload, now=now)
            )
        except Exception:
            self.clear_principal()
            raise

    def clear_principal(self) -> None:
        set_principal({})

    # ---------------------------------------------------------- api key auth
    def _api_key_index(
        self, headers: Optional[Mapping[str, str]] = None
    ) -> Optional[Mapping[str, Mapping[str, Any]]]:
        """The key table as a mapping, or ``None`` while no key exists (#283).

        Two rules keep switching authentication on safe:

        * a request that presents a ``lares_`` token never trusts the negative
          cache: its first use probes the table at once, so the first key
          minted after a cold start takes effect on the very next request
          instead of up to five seconds later;
        * an empty table keeps the documented local-compat behaviour (the
          request is served as the local admin) and is announced once, at
          warning level; once a key exists, dropping every row leaves
          ``_api_key_enabled`` true for the life of the process, so a deleted
          key answers ``401 invalid_key`` rather than falling back.

        Deleting every key row and restarting therefore returns the service to
        that local-admin mode, announced by the same warning; a deployment
        that must never serve unauthenticated requests runs with a static
        token.
        """

        if headers is None:
            headers = {}
        if self.api_key_store is not None:
            return self.api_key_store
        if getattr(self.repo, "_fetchone", None) is None:
            # The in-memory adapter stores no keys; nothing to authenticate.
            return None
        if self._api_key_enabled:
            return _ApiKeyIndex(self.repo)
        presents_key = _presents_api_key(headers)
        if not presents_key:
            now = time.time()
            if now - self._api_key_probe_at < API_KEY_ENABLE_POLL_SECONDS:
                return None
            self._api_key_probe_at = now
        row = self.repo._fetchone("SELECT COUNT(*) AS n FROM api_keys")
        if row is None or not int(row["n"] or 0):
            if self.require_api_keys:
                self._announce_required_api_keys()
            else:
                self._announce_local_admin()
            return None
        self._api_key_enabled = True
        return _ApiKeyIndex(self.repo)

    def _announce_local_admin(self) -> None:
        """Say once that an empty ``api_keys`` table means local admin (#283)."""

        if self._api_key_warned:
            return
        self._api_key_warned = True
        LOGGER.warning(
            "api_keys is empty: requests without a bearer token are served as "
            "the local admin. Mint a key (`lares keys create`) or run with a "
            "static token to require authentication."
        )

    def _announce_required_api_keys(self) -> None:
        """Say once that the empty table is closed because the switch is on."""

        if self._api_key_warned:
            return
        self._api_key_warned = True
        LOGGER.error(
            "LARES_REQUIRE_API_KEYS is enabled but api_keys is empty: every "
            "authenticated request will be refused with 401. Mint a key "
            "(`lares keys create`) or unset the switch to restore local-admin "
            "mode."
        )

    def _enforce_residency(self, headers: Mapping[str, str]) -> None:
        """Refuse an explicit cross-region write before the route stores text.

        The rejection is recorded, but a ledger/event write failure must not
        turn the 403 into a 500: the request is already refused, so the failure
        is logged and the denial still wins.
        """

        region = request_region(headers)
        try:
            self.residency.assert_region(current_tenant(), region)
        except ApiError as error:
            if getattr(error, "code", None) == "residency_mismatch":
                try:
                    self._append_event(
                        "residency.rejected",
                        {
                            "route": "message",
                            "tenant_id": current_tenant(),
                            "requested_region": str(region or ""),
                        },
                    )
                except Exception:  # pragma: no cover - audit is best effort
                    LOGGER.exception("could not record residency rejection")
            raise error

    def _authenticate(
        self, headers: Mapping[str, str]
    ) -> Optional[Dict[str, Any]]:
        """The one authentication call: static, session, OIDC, and keys.

        A ``401`` is chained as ``auth.failure`` before it is re-raised. The
        projection carries only the error code: the header, the token, and the
        path are not evidence the ledger should keep. If the append itself
        fails, the denial still wins and the failure is logged, so a broken
        evidence store cannot turn a refused request into a served one.
        """

        try:
            return authenticate(
                dict(headers),
                static_token=self.token,
                auth_secret=self.auth_secret,
                oidc_verifier=self.oidc_verifier,
                api_key_store=self._api_key_index(dict(headers)),
            )
        except Unauthorized as error:
            try:
                self._append_audit(
                    "auth.failure",
                    "anonymous",
                    {"code": error.code},
                    tenant_id=UNAUTHENTICATED_TENANT,
                )
            except Exception:  # noqa: BLE001 - the 401 must still be returned
                LOGGER.exception("cannot append auth.failure to the audit ledger")
            raise

    def _authorise_key(self, method: str, parts: Sequence[str]) -> None:
        """Enforce the key's scopes, then record the use (#283).

        A non-key principal (static token, session, local admin) is untouched:
        scopes only exist for API keys. ``last_used_at`` and the audit event
        are written here, so a 403 leaves both alone.
        """

        principal = current_principal()
        if principal.get("mode") != "api_key":
            return
        allowed, scope = api_key_route_scope(method, parts)
        if not allowed:
            raise Forbidden("this route is not available to API keys")
        if scope:
            require_scope(scope)
        self._record_key_use(principal)

    def _key_use_is_fresh(self, record: Mapping[str, Any]) -> bool:
        """Whether this key's last-used stamp is older than the window (#7)."""

        stamps = getattr(self, "_key_use_stamps", None)
        if stamps is None:
            stamps = {}
            self._key_use_stamps = stamps
        stamp_key = "%s:%s" % (record["tenant_id"], record["id"])
        now = time.monotonic()
        previous = stamps.get(stamp_key)
        # A backwards step means the stored stamp came from a different clock
        # domain (a test double, or an attribute reused after a restart). Honour
        # the write rather than suppressing it until the real clock catches up.
        elapsed = None if previous is None else now - previous
        if elapsed is not None and 0 <= elapsed < KEY_USE_STAMP_SECONDS:
            return False
        stamps[stamp_key] = now
        return True

    def _record_key_use(self, principal: Mapping[str, Any]) -> None:
        """Stamp the successful use; the event carries identity, no secret.

        The stamp is throttled to one write per key per minute (#7): charging a
        row update to every authorised request turns a read-mostly service into
        a write-heavy one and exhausts the connection pool for no information —
        a key used 60 times in a minute is in use either way.
        """

        record = {
            "id": principal.get("key_id"),
            "key_prefix": principal.get("key_prefix"),
            "tenant_id": str(principal.get("tenant_id") or "default"),
            "scopes": list(principal.get("scopes") or ()),
            "name": None,
        }
        if self._key_use_is_fresh(record):
            touch_last_used(
                self.repo,
                tenant_id=record["tenant_id"],
                key_id=str(record["id"]),
            )
        self.repo.append_event(apikeys.audit_event("used", record))

    def stream_message(
        self,
        conversation_id: str,
        payload: Dict[str, Any],
        *,
        now: Optional[float] = None,
    ) -> StreamHandle:
        """Stream a memory-grounded reply token by token.

        The generator yields ``{"event": "chunk", "text": ...}`` frames and a
        final ``{"event": "done", "payload": ...}`` frame. Finalization runs in
        ``finally`` so the turn is persisted even if the client disconnects
        mid-stream.
        """

        now = self.now() if now is None else now
        context = self._chat_prelude(conversation_id, payload, now)
        trace = self._start_trace(context)
        # Both verdicts emit the user turn once, under this turn's trace; the
        # support branch below must not repeat it.
        with capture_trace(trace):
            self._begin_user_turn(context)

        if context["verdict"]["action"] == "support":
            trace.set(
                {
                    "tenant_id": current_tenant(),
                    "character_id": context["character"]["id"],
                    "conversation_id": conversation_id,
                    "turn": context["turn"],
                    "engine": "safety",
                }
            )
            with capture_trace(trace):
                with trace.span("safety.bypass", {"verdict": "support"}):
                    handle = StreamHandle(
                        meta={
                            "turn": context["turn"],
                            "turn_id": turn_key(conversation_id, context["turn"]),
                            "trace_id": trace.trace_id,
                            "engine": "safety",
                            "critic": None,
                        },
                        events=self._erase_aware_frames(
                            self._support_stream(context)
                        ),
                    )
            trace.finish()
            return handle

        if context.get("injection") and context["injection"]["blocked"]:
            trace.set(
                {
                    "tenant_id": current_tenant(),
                    "character_id": context["character"]["id"],
                    "conversation_id": conversation_id,
                    "turn": context["turn"],
                    "engine": "promptguard",
                }
            )
            handle = StreamHandle(
                meta={
                    "turn": context["turn"],
                    "turn_id": turn_key(conversation_id, context["turn"]),
                    "trace_id": trace.trace_id,
                    "engine": "promptguard",
                    "critic": None,
                },
                events=self._injection_stream(context),
            )
            trace.finish()
            return handle

        try:
            rules = self._canon_rules(context["spec"])
        except LaresError:
            trace.status = "error"
            self._finish_trace(trace)
            raise

        lore_span = contextlib.nullcontext()
        with capture_trace(trace):
            self._attach_context_exemplars(context)
            extraction = self._contradiction_extraction(context, context["turn"], now)
            candidates: List[Dict[str, Any]] = []
            used = self._retrieve_memories(
                context["character"]["id"],
                context["branch"],
                context["text"],
                now,
                candidates_out=candidates,
                conversation_id=conversation_id,
                user_id=context["user_id"],
            )
            # The selection and its span are made here, but the activation is
            # consumed later: the generator below is lazy, so capture_lore
            # must wrap its body, not this function.
            lore_entries = self.repo.list_lore_entries(context["character"]["id"])
            selected_lore: List[Dict[str, Any]] = []
            lore_trace = None
            if lore_entries:
                # Lazy, like ``create_character``: the module cycle is real.
                from .lore import select

                selected_lore, lore_trace = select(lore_entries, context["text"])
            collector = current_collector()
            if lore_trace is not None and collector is not None:
                lore_span = collector.span(
                    "lore.activate",
                    {
                        "text_hash": lore_trace.text_hash,
                        "selected_ids": [
                            row.get("id") or row.get("entry_id")
                            for row in selected_lore
                        ],
                        "dropped": len(lore_trace) - len(selected_lore),
                        "trace": list(lore_trace),
                    },
                )

        streamer = getattr(self.gateway, "stream_reply", None)
        if streamer is None:
            def streamer(spec, memories, user_text, history=()):
                for chunk in str(
                    self.gateway.reply(spec, memories, user_text, history=history)
                ).split(" "):
                    yield chunk + " "

        engine = self._engine_name()
        trace.set(
            {
                "tenant_id": current_tenant(),
                "character_id": context["character"]["id"],
                "conversation_id": conversation_id,
                "turn": context["turn"],
                "engine": engine,
            }
        )
        meta = {
            "turn": context["turn"],
            "turn_id": turn_key(conversation_id, context["turn"]),
            "trace_id": trace.trace_id,
            "engine": engine,
            "critic": None,
        }
        handle = StreamHandle(
            meta=meta,
            events=self._erase_aware_frames(
                self._stream_events(
                    context,
                    used,
                    streamer,
                    engine,
                    rules=rules,
                    extraction=extraction,
                    trace=trace,
                    candidates=candidates,
                    selected_lore=selected_lore,
                    lore_span=lore_span,
                )
            ),
        )
        return handle

    def _erase_aware_frames(
        self, events: Iterator[Dict[str, Any]]
    ) -> Iterator[Dict[str, Any]]:
        """Name a mid-stream erase in the stream instead of cutting it (#567).

        The settlement writes into the conversation the turn started from, and
        an erase can land while the reply is still being streamed. That refusal
        is raised from inside the frame generator, after the SSE transport has
        already sent its headers, so nothing else would tell the client why the
        stream stopped: the native transport only special-cases ``LaresError``
        it can see, and a bare exception there closes the connection. The turn
        is reported as failed, not sold as a ``done`` for a reply no route can
        read back.
        """

        try:
            yield from events
        except LaresError as error:
            if error.status != 404:
                raise
            yield {
                "event": "error",
                "payload": {"code": error.code, "message": error.message},
            }

    def _support_stream(self, context: Dict[str, Any]) -> Iterator[Dict[str, Any]]:
        turn = context["turn"]
        reply = self._crisis_reply(context)
        assistant = self._append_message(
            context["conversation"]["id"],
            "assistant",
            reply,
            turn,
            engine="safety",
        )
        self._record_moderation(
            {
                "content_type": "message",
                "content_id": assistant["id"],
                "action": "support",
                "labels": context["verdict"]["labels"],
                "reporter_id": context["user_id"],
                "reason": "self_harm",
            }
        )
        self._append_event(
            "message.assistant",
            {"turn": turn, "engine": "safety"},
            session_id=context["conversation"]["id"],
        )
        self._record_crisis(context, context.get("crisis"))
        for chunk in (reply,):
            yield {"event": "chunk", "text": chunk}
        yield {
            "event": "done",
            "payload": {
                "reply": reply,
                "engine": "safety",
                "critic": None,
                "memories_used": [],
                "memory_written": [],
                # Support bypasses admission, so it must not read or create
                # the conversation subject's relationship row.
                "relationship": None,
                "turn": turn,
                **self._no_claims(reply),
            },
        }

    def _injection_stream(self, context: Dict[str, Any]) -> Iterator[Dict[str, Any]]:
        result = self._refuse_injection(context)
        yield {"event": "chunk", "text": INJECTION_REFUSAL}
        yield {"event": "done", "payload": result}

    def _stream_events(
        self,
        context: Dict[str, Any],
        used: List[Any],
        streamer: Callable[..., Iterator[str]],
        engine: str,
        *,
        rules: Any,
        extraction: Optional[Dict[str, Any]] = None,
        trace: Optional[Any] = None,
        candidates: Optional[List[Dict[str, Any]]] = None,
        selected_lore: Sequence[Dict[str, Any]] = (),
        lore_span: Optional[Any] = None,
    ) -> Iterator[Dict[str, Any]]:
        span = lore_span if lore_span is not None else contextlib.nullcontext()
        if trace is None:
            with capture_lore(selected_lore), span:
                yield from self._stream_events_inner(
                    context,
                    used,
                    streamer,
                    engine,
                    rules=rules,
                    extraction=extraction,
                    candidates=candidates,
                )
            return
        with capture_trace(trace):
            try:
                # The span is scoped to the generation and exits before the
                # trace is finished, because finishing a trace pops its span
                # stack.
                with capture_lore(selected_lore), span:
                    yield from self._stream_events_inner(
                        context,
                        used,
                        streamer,
                        engine,
                        rules=rules,
                        extraction=extraction,
                        candidates=candidates,
                    )
            except BaseException:
                trace.status = "error"
                raise
            finally:
                self._finish_trace(trace)

    def _stored_stream_turn(
        self, context: Dict[str, Any]
    ) -> Optional[Dict[str, Any]]:
        """The assistant row this stream settled, read back from the store.

        The error frame tells the client whether it may retry, so the answer
        has to come from the store rather than from "finalisation raised
        nothing". The read is scoped by conversation id and matched on the
        turn, and a read that itself fails yields ``None``: the client then
        refreshes and sees the truth, which is the safe side of the question.
        """

        conversation_id = context.get("conversation", {}).get("id")
        if not conversation_id:
            return None
        try:
            rows = self.repo.list_messages(conversation_id)
        except Exception:
            LOGGER.warning(
                "could not read back the settled turn of %s", conversation_id
            )
            return None
        for row in reversed(rows):
            if row.get("role") != "assistant":
                continue
            if int(row.get("turn") or 0) != int(context.get("turn") or 0):
                continue
            return row
        return None

    def _stream_events_inner(
        self,
        context: Dict[str, Any],
        used: List[Any],
        streamer: Callable[..., Iterator[str]],
        engine: str,
        *,
        rules: Any,
        extraction: Optional[Dict[str, Any]] = None,
        candidates: Optional[List[Dict[str, Any]]] = None,
    ) -> Iterator[Dict[str, Any]]:
        parts: List[str] = []
        stream_error: Optional[LaresError] = None
        finalize_error: Optional[LaresError] = None
        partial = False
        started = time.monotonic()
        first_delta = True
        stream_finished = False
        with usage_context(
            tenant_id=current_tenant(),
            user_id=context["user_id"],
            character_id=context["character"]["id"],
            conversation_id=context["conversation"]["id"],
            turn_id=str(context["turn"]),
            trace_id=current_trace_id(),
        ):
            stream = None
            # Hold back a marker-sized tail so a canary split across deltas
            # cannot reach the wire before it is recognised.
            canary = str(context.get("canary") or "")
            pending = ""
            emitted: List[str] = []
            leaked = False
            guard = CanonStreamGuard(rules)
            canon_blocked: Optional[List[Dict[str, Any]]] = None
            spoiler_scanner = self._stream_spoiler_scanner(context["character"]["id"])
            spoiler_stream_blocked = False
            canon_evaluated: Optional[Sequence[Any]] = None
            try:
                stream = streamer(
                    context["spec"],
                    used,
                    context["text"],
                    history=context["history"],
                )
                for delta in stream:
                    if first_delta:
                        first_delta = False
                        self.metrics.histogram(
                            "lares_stream_ttft_seconds",
                            time.monotonic() - started,
                            TTFT_BUCKETS,
                            labels={"engine": engine},
                        )
                    parts.append(delta)
                    violation = guard.feed(delta)
                    if violation is not None:
                        canon_blocked = [violation]
                        canon_evaluated = guard.prefix_rules
                        break
                    if spoiler_scanner is not None and spoiler_scanner.feed(delta):
                        # Stop before the rest of the reply can be written. The
                        # finalisation scan is authoritative: it re-reads the
                        # whole reply, records the one decision and leaves the
                        # turn unstored, so this only has to stop the wire.
                        spoiler_stream_blocked = True
                        break
                    if not canary:
                        emitted.append(delta)
                        yield {"event": "chunk", "text": delta}
                        continue
                    pending += delta
                    # Case-insensitive like every other surface: the marker's
                    # entropy is the hex, not its case.
                    if scan_output(pending, [canary]):
                        leaked = True
                        self._record_canary_leak(context, "reply_stream")
                        parts[:] = [CANARY_FALLBACK_REPLY]
                        pending = ""
                        break
                    keep = held_tail(pending, canary)
                    if len(pending) > keep:
                        chunk = pending[: len(pending) - keep]
                        pending = pending[len(pending) - keep :] if keep else ""
                        emitted.append(chunk)
                        yield {"event": "chunk", "text": chunk}
                stream_finished = not spoiler_stream_blocked
                if not spoiler_stream_blocked:
                    if canary and not leaked and pending:
                        emitted.append(pending)
                        yield {"event": "chunk", "text": pending}
                    if canon_blocked is None and not leaked:
                        violation = guard.finish()
                        if violation is not None:
                            canon_blocked = [violation]
                            canon_evaluated = guard.rules
                    if canon_blocked is None and not leaked and rules:
                        # Whole-reply rules (must_mention, timeline, ...) can only
                        # be decided once the reply is complete. Like the
                        # non-streaming gate, a reply the safety screen replaces
                        # is not judged against canon.
                        screened, screen_verdict = self._screen_reply(
                            "".join(parts)
                        )
                        if screen_verdict["action"] == "allow":
                            canon_blocked = [
                                item
                                for item in validate_reply(screened, {}, rules)
                                if item["severity"] == "hard"
                            ] or None
                            if canon_blocked is not None:
                                canon_evaluated = rules
                if canon_blocked is not None:
                    # Same terminal shape as the rest of the streaming paths
                    # (#774): the text is already on the wire, so the answer is
                    # a reported violation plus a turn that was not stored, not
                    # an error frame the client cannot attach to a reply.
                    yield {
                        "event": "done",
                        "payload": {
                            "reply": "".join(emitted),
                            "engine": engine,
                            "stored": False,
                            "canon_violations": canon_blocked,
                            "extraction": {"status": "skipped"},
                            "memories_used": [],
                            "memory_written": [],
                            "relationship": None,
                            "turn": context["turn"],
                        },
                    }
                    return
            except LaresError as error:
                stream_error = error
                partial = bool("".join(parts).strip())
                self.metrics.inc(
                    "lares_stream_errors_total", labels={"engine": engine}
                )
            finally:
                # Close the leaf while the usage context is still installed:
                # a disconnect must bill the partial attempt with this turn's
                # tenant/conversation join keys, not defaults.
                close = getattr(stream, "close", None)
                if close is not None:
                    close()
                if canon_blocked is not None and stream_error is None:
                    # The partial text is already on the wire; the turn is
                    # rejected and no assistant message is stored, exactly as
                    # the non-streaming hard gate would do.
                    self._record_stream_canon(
                        context, canon_blocked, evaluated=canon_evaluated)
                    return
                reply = "".join(parts)
                sampled = bool(reply.strip())
                if not sampled:
                    reply = STREAM_ERROR_REPLY
                    partial = False
                elif not stream_finished and stream_error is None:
                    # The generator was closed (the peer left) before the
                    # provider stream ended. The text on screen is partial
                    # even though no LaresError was raised.
                    partial = True
                try:
                    payload = self._finalize_reply(
                        context,
                        reply,
                        context["turn"],
                        engine=engine,
                        extraction=extraction,
                        enforce_canon=True,
                        canon_raise=False,
                        partial=partial,
                        used=used,
                        sample=sampled and not leaked,
                    )
                    payload["memories_used"] = [
                        memory.to_dict() for memory in used
                    ]
                    if payload["extraction"].get("status") == "applied":
                        payload["memory_written"] = [
                            memory.to_dict()
                            for memory in self.repo.list_memories(
                                context["character"]["id"], context["branch"]
                            )
                            if memory.source_turn == context["turn"]
                            and memory.source_id == context["user_message"]["id"]
                        ]
                    else:
                        payload["memory_written"] = []
                    if payload.get("world_spoiler"):
                        # The finalisation scan reads the whole candidate reply,
                        # but the client only ever saw the emitted prefix. Never
                        # repeat the blocked tail (a hidden fact) in the terminal
                        # payload; a hit the scanner did not stop is omitted
                        # outright because the emitted text already carried it.
                        payload["reply"] = (
                            "".join(emitted) if spoiler_stream_blocked else ""
                        )
                    elif payload.get("canon_violations"):
                        payload["reply"] = "".join(emitted)
                    payload.update(
                        self._attribution(
                            payload["reply"],
                            candidates,
                            {str(memory.id) for memory in used},
                            context["branch"],
                        )
                    )
                except Exception as error:
                    # A settlement failure must not escape a generator that has
                    # already written frames: the server would drop the socket
                    # and the client would see "ended early" with no reason.
                    # Every ``Exception`` is caught, not only a ``LaresError``:
                    # the store can fail below that seam too (``sqlite3``
                    # "database is locked", a dropped psycopg connection, the
                    # at-rest cipher's ``OSError``), and those are exactly the
                    # failures that used to take the socket down after the
                    # client already had half a reply. The ``BaseException``
                    # ones that are not ``Exception`` (``KeyboardInterrupt``,
                    # ``SystemExit``, ``GeneratorExit``) still propagate: those
                    # are the server stopping, not the turn failing to settle.
                    finalize_error = (
                        error
                        if isinstance(error, LaresError)
                        else ApiError(
                            500,
                            "settle_failed",
                            "the reply could not be stored",
                        )
                    )
                    self.metrics.inc("lares_stream_finalize_errors_total")
                    LOGGER.error(
                        "stream finalisation failed: %s",
                        error,
                        exc_info=not isinstance(error, LaresError),
                    )

        stored_row = (
            self._stored_stream_turn(context)
            if stream_error is not None or finalize_error is not None
            else None
        )
        # "stored" answers one question - may the client retry? - and only the
        # row on disk can answer it. A settlement that raised *after* the
        # insert (a moderation row, an event, extraction) has stored the turn;
        # reporting that as "not stored" would offer a retry for a partial the
        # store already holds. "partial" follows the same row when it exists.
        stored = stored_row is not None
        if stored:
            partial = bool((stored_row.get("meta") or {}).get("partial"))

        if stream_error is not None:
            yield {
                "event": "error",
                "payload": {
                    "code": stream_error.code,
                    "message": stream_error.message,
                    "partial": partial,
                    # The frame is written after settlement, so a client that
                    # refreshes on it sees the stored turn, never a race with
                    # the finalisation that is still running.
                    "stored": stored,
                    "turn": int(context["turn"]),
                },
            }
            return
        if finalize_error is not None:
            yield {
                "event": "error",
                "payload": {
                    "code": finalize_error.code,
                    "message": finalize_error.message,
                    "partial": partial,
                    "stored": stored,
                    "turn": int(context["turn"]),
                },
            }
            return
        yield {"event": "done", "payload": payload}

    # ------------------------------------------------------------------
    # OpenAI-compatible chat completions (#52)
    # ------------------------------------------------------------------
    #
    # The compat endpoint is a façade over ``post_message`` (non-streaming) and
    # over the same prelude/retrieval/finalisation helpers as the native SSE
    # path (streaming). It never re-implements persona assembly, screening,
    # retrieval, citations, or persistence: a client switching between the two
    # routes gets the same turn, differing only in wire format.

    def _compat_character(
        self, request: "openai_compat.ChatCompletionRequest"
    ) -> Dict[str, Any]:
        """Resolve an OpenAI ``model`` name to one of this tenant's characters."""

        # An explicit metadata.character_id wins over the model mapping; the
        # card offers both routes. Either way the id is resolved inside the
        # caller's tenant, so a foreign id is the same answer as an absent one.
        character_id = request.character_id
        if character_id is None:
            character_id = self.openai_models.get(request.model)
            if character_id is None and request.model.startswith(
                openai_compat.MODEL_PREFIX
            ):
                character_id = request.model[len(openai_compat.MODEL_PREFIX) :]
            if not character_id:
                raise openai_compat.unknown_model(request.model)
        character = self.repo.get_character(
            character_id, tenant_id=current_tenant()
        )
        if character is None:
            # Same answer for "never existed" and "another tenant's": the
            # compat surface must not confirm the existence of foreign ids.
            if request.character_id is not None:
                raise openai_compat.unknown_character(request.character_id)
            raise openai_compat.unknown_model(request.model)
        return character

    def _compat_conversation(
        self, request: "openai_compat.ChatCompletionRequest"
    ) -> Dict[str, Any]:
        try:
            conversation = self._require_conversation(request.conversation_id)
        except LaresError as error:
            raise openai_compat.adapt_error(
                error, param="metadata.conversation_id"
            ) from None
        return conversation

    def _compat_target(
        self, request: "openai_compat.ChatCompletionRequest"
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        # Conversation first: a foreign or missing conversation is a 404, and a
        # caller must not be able to probe model names through it.
        conversation = self._compat_conversation(request)
        character = self._compat_character(request)
        if conversation["character_id"] != character["id"]:
            raise openai_compat.compat_error(
                400,
                "character_mismatch",
                "the model resolves to a character that does not own "
                "metadata.conversation_id",
                param="model",
            )
        return conversation, character

    def _compat_usage(
        self, conversation_id: str, turn: int, prompt: str, reply: str
    ) -> Dict[str, Any]:
        """Prefer the provider's ledger; fall back to a labelled estimate."""

        rows = self.repo.list_usage_records(
            conversation_id=conversation_id, limit=200
        )
        rows = [row for row in rows if str(row.get("turn_id")) == str(turn)]
        prompt_tokens = sum(int(row.get("prompt_tokens") or 0) for row in rows)
        completion_tokens = sum(
            int(row.get("completion_tokens") or 0) for row in rows
        )
        if rows and (prompt_tokens or completion_tokens):
            return openai_compat.usage_payload(
                prompt_tokens,
                completion_tokens,
                estimated=any(bool(row.get("estimated")) for row in rows),
            )
        return openai_compat.usage_payload(
            estimate_tokens(prompt),
            estimate_tokens(reply),
            estimated=True,
        )

    def _compat_finalize(
        self,
        context: Dict[str, Any],
        reply: str,
        turn: int,
        engine: Optional[str],
        extraction: Optional[Dict[str, Any]],
        candidates: List[Dict[str, Any]],
        used: Sequence[Any],
        *,
        partial: bool = False,
        canon_raise: bool = True,
        sample: bool = True,
    ) -> Dict[str, Any]:
        """Screen, store, extract, and attribute exactly as the native path does."""

        payload = self._finalize_reply(
            context,
            reply,
            turn,
            engine=engine,
            extraction=extraction,
            partial=partial,
            canon_raise=canon_raise,
            used=used,
            sample=sample,
        )
        payload.update(
            self._attribution(
                payload["reply"],
                candidates,
                {str(memory.id) for memory in used},
                context["branch"],
            )
        )
        return payload

    def chat_completions(
        self, body: Dict[str, Any], *, now: Optional[float] = None
    ) -> Dict[str, Any]:
        """Non-streaming ``POST /v1/chat/completions``."""

        request = openai_compat.parse_request(body)
        if request.stream:
            raise openai_compat.compat_error(
                400,
                "stream_requires_transport",
                "stream=true is served by the HTTP transport",
                param="stream",
            )
        conversation, _character = self._compat_target(request)
        now = self.now() if now is None else now
        try:
            result = self.post_message(
                conversation["id"], {"text": request.prompt}, now=now
            )
        except LaresError as error:
            # The native route answers 403 for a blocked prompt; OpenAI
            # clients expect a 400. Everything else keeps its status and code.
            raise openai_compat.adapt_error(error, remap_policy=True) from None
        turn = int(result["turn"])
        usage = self._compat_usage(
            conversation["id"], turn, request.prompt, result["reply"]
        )
        lares = {
            "turn_id": turn_key(conversation["id"], turn),
            "citations": result.get("citations") or [],
            "usage": usage,
        }
        return openai_compat.completion_object(
            completion_id=openai_compat.new_completion_id(),
            created=int(self.now()),
            model=request.model,
            reply=result["reply"],
            usage=usage,
            lares=lares,
        )

    def open_chat_completions_stream(
        self,
        body: Dict[str, Any],
        headers: Optional[Mapping[str, str]] = None,
        *,
        abort_check: Optional[Callable[[], bool]] = None,
        now: Optional[float] = None,
    ) -> "StreamHandle":
        """Start a streaming compat turn and return its SSE frames."""

        principal = self._authenticate(headers or {})
        if principal is None:
            principal = {
                "sub": "local",
                "mode": "local",
                "tenant_id": "default",
                "roles": ["admin"],
            }
        set_principal(principal)
        try:
            self._authorise_key("POST", ["v1", "chat", "completions"])
            handle = self._shedded_stream(
                lambda: self._open_chat_completions_stream(
                    body, abort_check=abort_check, now=now
                ),
                compat=True,
            )
        except BaseException:
            self.clear_principal()
            raise
        events = handle.events

        def owned() -> Iterator[str]:
            # The server also clears after writing; doing it here as well keeps
            # direct callers (tests, embedded use) from leaking a principal
            # into the next turn, and covers a generator closed mid-stream.
            try:
                yield from events
            finally:
                self.clear_principal()

        handle.events = owned()
        return handle

    def _open_chat_completions_stream(
        self,
        body: Dict[str, Any],
        *,
        abort_check: Optional[Callable[[], bool]] = None,
        now: Optional[float] = None,
    ) -> "StreamHandle":
        request = openai_compat.parse_request(body)
        if not request.stream:
            raise openai_compat.compat_error(
                400,
                "invalid_request",
                "this transport requires stream=true",
                param="stream",
            )
        conversation, character = self._compat_target(request)
        now = self.now() if now is None else now
        try:
            context = self._chat_prelude(
                conversation["id"], {"text": request.prompt}, now
            )
        except LaresError as error:
            raise openai_compat.adapt_error(error, remap_policy=True) from None

        turn = int(context["turn"])
        conversation_id = conversation["id"]
        trace = self._start_trace(context)
        completion_id = openai_compat.new_completion_id()
        created = int(now)
        turn_id = turn_key(conversation_id, turn)
        meta: Dict[str, Any] = {
            "turn": turn,
            "turn_id": turn_id,
            "trace_id": trace.trace_id,
            "completion_id": completion_id,
            "model": request.model,
            "created": created,
        }

        # A self-harm turn never reaches the model; the safety reply is stored
        # by the shared support branch and streamed as one delta, exactly as
        # the native path does. A blocked injection takes the same shortcut
        # with the deterministic refusal from ``_refuse_injection``.
        injection_blocked = bool(
            context.get("injection") and context["injection"]["blocked"]
        )
        if context["verdict"]["action"] == "support" or injection_blocked:
            engine = "safety" if context["verdict"]["action"] == "support" else "promptguard"
            trace.set(
                {
                    "tenant_id": current_tenant(),
                    "character_id": character["id"],
                    "conversation_id": conversation_id,
                    "turn": turn,
                    "engine": engine,
                }
            )
            with capture_trace(trace):
                with trace.span("safety.bypass", {"verdict": engine}):
                    result = self._post_message_body(context, now)
            meta["engine"] = result.get("engine") or engine
            usage = self._compat_usage(
                conversation_id, turn, request.prompt, result["reply"]
            )
            lares = {
                "turn_id": turn_id,
                "citations": result.get("citations") or [],
                "usage": usage,
            }

            def support_events() -> Iterator[str]:
                with capture_trace(trace):
                    try:
                        yield openai_compat.sse(
                            openai_compat.chunk_object(
                                completion_id=completion_id,
                                created=created,
                                model=request.model,
                                delta={"role": "assistant"},
                            )
                        )
                        yield openai_compat.sse(
                            openai_compat.chunk_object(
                                completion_id=completion_id,
                                created=created,
                                model=request.model,
                                delta={"content": result["reply"]},
                            )
                        )
                        yield openai_compat.sse(
                            openai_compat.chunk_object(
                                completion_id=completion_id,
                                created=created,
                                model=request.model,
                                delta={},
                                finish_reason="stop",
                                lares=lares,
                            )
                        )
                        if request.include_usage:
                            yield openai_compat.sse(
                                openai_compat.usage_chunk(
                                    completion_id=completion_id,
                                    created=created,
                                    model=request.model,
                                    usage=usage,
                                )
                            )
                        yield openai_compat.DONE_FRAME
                    finally:
                        self._finish_trace(trace)

            return StreamHandle(meta=meta, events=support_events())

        # The support branch above persisted its user turn through
        # ``_post_message_body``; only this non-support branch still needs it.
        with capture_trace(trace):
            self._begin_user_turn(context)
            self._attach_context_exemplars(context)
            extraction = self._contradiction_extraction(context, turn)
            candidates: List[Dict[str, Any]] = []
            used = self._retrieve_memories(
                character["id"],
                context["branch"],
                context["text"],
                now,
                candidates_out=candidates,
                conversation_id=conversation_id,
                user_id=context["user_id"],
            )
        engine = self._engine_name()
        trace.set(
            {
                "tenant_id": current_tenant(),
                "character_id": character["id"],
                "conversation_id": conversation_id,
                "turn": turn,
                "engine": engine,
            }
        )
        meta["engine"] = engine

        # Generate the whole reply before the first byte reaches the client so
        # the assembled text can be screened. This is the honest tradeoff of
        # reusing the native safety contract: a blocked completion is a typed
        # 400 instead of an apology mid-stream, at the cost of no incremental
        # generation on the wire.
        parts: List[str] = []
        aborted = False
        stream_error: Optional[LaresError] = None
        with capture_trace(trace):
            with usage_context(
                tenant_id=current_tenant(),
                user_id=context["user_id"],
                character_id=character["id"],
                conversation_id=conversation_id,
                turn_id=str(turn),
                trace_id=current_trace_id(),
            ):
                stream: Any = None
                try:
                    stream = self._compat_streamer(
                        context["spec"], used, context["text"], context["history"]
                    )
                    for delta in stream:
                        if abort_check is not None and abort_check():
                            aborted = True
                            break
                        parts.append(delta)
                except LaresError as error:
                    stream_error = error
                finally:
                    close = getattr(stream, "close", None)
                    if close is not None:
                        close()

        raw = "".join(parts)
        sampled = bool(raw.strip())
        partial = sampled
        if not sampled:
            raw = STREAM_ERROR_REPLY
        leaked = self._canary_in_reply(context, raw, "reply")
        if leaked:
            raw = CANARY_FALLBACK_REPLY

        if aborted:
            # The peer is gone before any delta was written. Persist what was
            # generated so a reconnect sees the turn, mark the trace partial,
            # and return no frames: the server drops the connection.
            with capture_trace(trace):
                self._compat_finalize(
                    context,
                    raw,
                    turn,
                    engine,
                    extraction,
                    candidates,
                    used,
                    partial=partial,
                    canon_raise=False,
                    sample=sampled and not leaked,
                )
            trace.status = "error"
            self._finish_trace(trace)
            self.clear_principal()
            return StreamHandle(meta={**meta, "aborted": True}, events=iter(()))

        if stream_error is not None:
            with capture_trace(trace):
                self._compat_finalize(
                    context,
                    raw,
                    turn,
                    engine,
                    extraction,
                    candidates,
                    used,
                    partial=partial,
                    canon_raise=False,
                    sample=sampled and not leaked,
                )
            trace.status = "error"
            self._finish_trace(trace)
            error = openai_compat.adapt_error(stream_error)
            error.extra.setdefault("partial", partial)
            error.extra.setdefault("turn", turn)
            raise error

        delivered, verdict = self._screen_reply(raw)
        if verdict["action"] == "block":
            self._record_moderation(
                {
                    "content_type": "message",
                    "content_id": None,
                    "action": "block",
                    "labels": verdict["labels"],
                    "reporter_id": context["user_id"],
                    "reason": "output policy",
                }
            )
            trace.status = "error"
            self._finish_trace(trace)
            raise openai_compat.compat_error(
                400,
                "policy_blocked",
                "reply blocked by policy",
                extra={"labels": verdict["labels"]},
            )

        try:
            rules = self._canon_rules(context["spec"])
        except LaresError as error:
            trace.status = "error"
            self._finish_trace(trace)
            raise openai_compat.adapt_error(error, remap_policy=True) from None
        hard = (
            [
                item
                for item in validate_reply(delivered, {}, rules)
                if item["severity"] == "hard"
            ]
            if verdict["action"] == "allow"
            else []
        )
        if hard:
            self._record_stream_canon(context, hard, trace=trace)
            trace.status = "error"
            self._finish_trace(trace)
            raise openai_compat.compat_error(
                400,
                "canon_violation",
                "reply violates a hard canon rule",
                extra={"violations": hard, "rules_hash": rules.rules_hash},
            )

        # The compat route buffers the whole reply before the first frame, so
        # the world guard can run before any delta is written. A blocked reply
        # is refused here; the decision is recorded once, by the pre-check.
        spoiler_hits = self._world_spoiler_hits(
            character_id=context["character"]["id"],
            conversation_id=conversation_id,
            turn=turn,
            reply=delivered,
            surface="reply",
            record=False,
        )
        if spoiler_hits and self.world_spoiler_guard == "block":
            self._world_spoiler_hits(
                character_id=context["character"]["id"],
                conversation_id=conversation_id,
                turn=turn,
                reply=delivered,
                surface="reply",
            )
            trace.status = "error"
            self._finish_trace(trace)
            raise openai_compat.adapt_error(
                ApiError(
                    422,
                    "world_spoiler",
                    "reply states a world fact this character may not know",
                    extra={"violations": spoiler_hits},
                )
            )

        deltas = openai_compat.delta_parts(delivered)
        state: Dict[str, Any] = {"attempted": False, "result": None}

        def finalize_once() -> Dict[str, Any]:
            if not state["attempted"]:
                state["attempted"] = True
                state["result"] = self._compat_finalize(
                    context,
                    raw,
                    turn,
                    engine,
                    extraction,
                    candidates,
                    used,
                    sample=sampled and not leaked,
                )
            return state["result"]

        def events() -> Iterator[str]:
            with capture_trace(trace):
                try:
                    yield openai_compat.sse(
                        openai_compat.chunk_object(
                            completion_id=completion_id,
                            created=created,
                            model=request.model,
                            delta={"role": "assistant"},
                        )
                    )
                    for delta in deltas:
                        yield openai_compat.sse(
                            openai_compat.chunk_object(
                                completion_id=completion_id,
                                created=created,
                                model=request.model,
                                delta={"content": delta},
                            )
                        )
                    result = finalize_once()
                    usage = self._compat_usage(
                        conversation_id, turn, request.prompt, result["reply"]
                    )
                    lares = {
                        "turn_id": turn_id,
                        "citations": result.get("citations") or [],
                        "usage": usage,
                    }
                    yield openai_compat.sse(
                        openai_compat.chunk_object(
                            completion_id=completion_id,
                            created=created,
                            model=request.model,
                            delta={},
                            finish_reason="stop",
                            lares=lares,
                        )
                    )
                    if request.include_usage:
                        yield openai_compat.sse(
                            openai_compat.usage_chunk(
                                completion_id=completion_id,
                                created=created,
                                model=request.model,
                                usage=usage,
                            )
                        )
                    yield openai_compat.DONE_FRAME
                finally:
                    try:
                        # A client that left mid-stream still gets a complete
                        # turn: finalise the delivery exactly once, here.
                        if not state["attempted"]:
                            finalize_once()
                    finally:
                        self._finish_trace(trace)

        return StreamHandle(meta=meta, events=events())

    def _compat_streamer(
        self,
        spec: PersonaSpec,
        memories: Sequence[Any],
        user_text: str,
        history: Sequence[Dict[str, Any]],
    ) -> Iterator[str]:
        streamer = getattr(self.gateway, "stream_reply", None)
        if streamer is not None:
            return streamer(spec, memories, user_text, history=history)

        def fallback() -> Iterator[str]:
            reply = str(
                self.gateway.reply(spec, memories, user_text, history=history)
            )
            for part in reply.split(" "):
                yield part + " "

        return fallback()

    def regenerate(
        self, conversation_id: str, payload: Dict[str, Any]
    ) -> Dict[str, Any]:
        conversation = self._require_conversation(conversation_id)
        # Regenerating mints a turn and calls the model on the conversation's
        # behalf, so the caller must first be admitted to its subject. This is
        # before the persona/relationship reads and before any trace is started.
        self._admission_subject(conversation["user_id"])
        character, spec, version = self._conversation_persona(conversation)
        persona_trace = self._persona_trace_attributes(version)
        # Regenerate takes its own turn, so it mints the same system-only
        # marker the chat prelude does: the prompt carries it, the reply and
        # the turn record are scanned for it, and the repair loop must stop
        # before the rejected draft can quote it back into a prompt.
        spec.canary = new_canary()
        drift = load_drift(character["card"])
        if drift.alarm:
            spec.correction = drift.correction_text()
        relationship = self.repo.decayed_relationship(
            character["id"], conversation["user_id"], self.now()
        )
        spec.relationship_state = render_relationship_state(relationship)
        relationship_trace = relationship_trace_attributes(relationship)

        messages = self.repo.list_messages(conversation_id)
        assistant_index = None
        for index in range(len(messages) - 1, -1, -1):
            if messages[index]["role"] == "assistant":
                assistant_index = index
                break
        if assistant_index is None:
            raise ApiError(400, "bad_request", "no assistant message to regenerate")

        user_index = None
        for index in range(assistant_index - 1, -1, -1):
            if messages[index]["role"] == "user":
                user_index = index
                break
        if user_index is None:
            raise ApiError(400, "bad_request", "no user message before the assistant reply")

        user_text = messages[user_index]["text"]
        history = self._history(conversation_id, before_index=user_index)
        turn = int(messages[assistant_index].get("turn") or 0)
        self._require_adult(
            conversation["user_id"],
            "regenerate",
            self.now(),
            session_id=conversation_id,
        )
        self._check_budget(
            conversation,
            character,
            self.now(),
            turn_id=str(turn),
        )
        self._attach_world_facts(
            spec,
            conversation["character_id"],
            now=self.now(),
            conversation_id=conversation_id,
        )
        trace = start_turn_trace(
            self.repo,
            conversation_id=conversation_id,
            turn=turn,
            tenant_id=current_tenant(),
            user_id=conversation["user_id"],
            metrics=self.metrics,
            enabled=self.trace_enabled,
            clock=self.now,
            exporter=self.trace_exporter,
            sample_rate=self.trace_sample_rate,
        )
        trace.set(
            {
                "tenant_id": current_tenant(),
                "character_id": character["id"],
                "conversation_id": conversation_id,
                "turn": turn,
                "engine": self._engine_name(),
                "regenerated": True,
                **persona_trace,
            }
        )
        trace.set(relationship_trace)
        with capture_trace(trace):
            try:
                self._attach_voice_exemplars(
                    spec, character["id"], "", conversation_id=conversation_id
                )
                candidates: List[Dict[str, Any]] = []
                used = self._retrieve_memories(
                    character["id"],
                    conversation["branch_id"],
                    user_text,
                    self.now(),
                    candidates_out=candidates,
                    conversation_id=conversation_id,
                    user_id=conversation["user_id"],
                )
                def generate(target: PersonaSpec) -> str:
                    with usage_context(
                        tenant_id=current_tenant(),
                        user_id=conversation["user_id"],
                        character_id=character["id"],
                        conversation_id=conversation_id,
                        turn_id=str(turn),
                        trace_id=current_trace_id(),
                    ):
                        return self.gateway.reply(
                            target, used, user_text, history=history
                        )

                reply, _repairs, fallback = self._repair_canon(
                    spec,
                    generate(spec),
                    generate,
                    canary=spec.canary,
                )
                delivered, screen_verdict = self._screen_reply(reply)
                spoiler_hits = self._world_spoiler_hits(
                    character_id=character["id"],
                    conversation_id=conversation_id,
                    turn=turn,
                    reply=delivered,
                    surface="regenerate",
                )
                if spoiler_hits and self.world_spoiler_guard == "block":
                    raise ApiError(
                        422,
                        "world_spoiler",
                        "reply states a world fact this character may not know",
                        extra={"violations": spoiler_hits},
                    )
                canon_violations: List[Dict[str, Any]] = []
                if screen_verdict["action"] == "allow":
                    canon_violations = self._enforce_canon(
                        spec, delivered, messages[user_index]["id"]
                    )
                critic = score_reply(spec, delivered)

                messages[assistant_index]["text"] = delivered
                messages[assistant_index]["engine"] = self._engine_name()
                if fallback:
                    messages[assistant_index].setdefault("meta", {})[
                        "canon_fallback"
                    ] = True
                if screen_verdict["action"] != "allow":
                    messages[assistant_index]["meta"]["screened"] = True
                    messages[assistant_index]["meta"]["screen_action"] = (
                        screen_verdict.get("action")
                    )
                    self._record_moderation(
                        {
                            "content_type": "message",
                            "content_id": messages[assistant_index]["id"],
                            "action": "screened",
                            "labels": list(screen_verdict.get("labels") or []),
                            "reporter_id": conversation["user_id"],
                            "reason": "output policy: "
                            + str(screen_verdict.get("action")),
                            "created_at": self.now(),
                        }
                    )
                # #583: the write is the guard. A conversation erased while
                # this turn ran is not written into, so the erase stands and
                # the route reports the same ``not_found`` the settlement
                # route does instead of resurrecting the messages.
                if not self.repo.replace_messages(conversation_id, messages):
                    raise ApiError(
                        404, "not_found", "conversation not found"
                    )
                self._append_event(
                    "message.regenerated",
                    {"turn": turn},
                    session_id=conversation_id,
                )
                leaked = bool(
                    spec.canary and scan_output(delivered, [spec.canary])
                )
                sample = (
                    bool(delivered)
                    and delivered == reply
                    and screen_verdict["action"] == "allow"
                    and not fallback
                    and not leaked
                )
                self._record_persona_drift(
                    {"character": character, "conversation": conversation},
                    delivered,
                    sample=sample,
                )
                self._save_turn_record(
                    conversation_id=conversation_id,
                    character_id=character["id"],
                    user_id=conversation["user_id"],
                    turn=turn,
                    output=delivered,
                    used=used,
                    canary=getattr(spec, "canary", None),
                )
            except BaseException:
                trace.status = "error"
                raise
            finally:
                self._finish_trace(trace)
        return {
            "reply": delivered,
            "engine": self._engine_name(),
            "critic": critic,
            "memories_used": [memory.to_dict() for memory in used],
            "turn": turn,
            "message_id": messages[assistant_index]["id"],
            **({"canon_violations": canon_violations} if canon_violations else {}),
            **self._attribution(
                delivered,
                candidates,
                {str(memory.id) for memory in used},
                conversation["branch_id"],
            ),
        }

    def _save_turn_record(
        self,
        *,
        conversation_id: str,
        character_id: str,
        user_id: Optional[str],
        turn: int,
        output: str,
        used: Sequence[Any] = (),
        canary: Optional[str] = None,
    ) -> None:
        """Persist the replayable record for one settled model turn (#56).

        The collector holds the exact message list and request knobs of the
        leaf call that produced ``output``. A turn with no assembled prompt (a
        safety reply) writes no record. A failure is counted and logged but
        never fails the reply: the answer is settled, and a missing replay row
        is a diagnostic gap, not a lost message.
        """

        collector = current_collector()
        messages = getattr(collector, "replay_prompt", None)
        save = getattr(self.repo, "save_turn_record", None)
        if not messages or save is None:
            return
        prompt_text = json.dumps(messages, ensure_ascii=False, separators=(",", ":"))
        redacted = False
        if canary and canary in prompt_text:
            # The per-turn system marker is a safety probe, not conversation:
            # keep it out of the durable record and say so with the flag.
            prompt_text = prompt_text.replace(canary, "[canary]")
            redacted = True
        try:
            save(
                {
                    "tenant_id": getattr(collector, "tenant_id", None)
                    or current_tenant(),
                    "user_id": user_id,
                    "conversation_id": conversation_id,
                    "turn": turn,
                    "character_id": character_id,
                    "prompt_text": prompt_text,
                    "retrieval": [
                        {"memory_id": str(memory.id)} for memory in used
                    ],
                    "params": dict(getattr(collector, "replay_params", {}) or {}),
                    "usage": dict(getattr(collector, "replay_usage", {}) or {}),
                    "output_text": output,
                    "redacted": redacted,
                    "created_at": self.now(),
                }
            )
        except Exception as error:  # noqa: BLE001 - replay is diagnostic
            self.metrics.inc(
                "lares_turn_record_dropped_total", labels={"reason": "write_failed"}
            )
            LOGGER.warning("turn record write failed: %s", type(error).__name__)

    def _append_message(
        self,
        conversation_id: str,
        role: str,
        text: str,
        turn: int,
        *,
        engine: Optional[str] = None,
        meta: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Append one message, but only into a conversation that still exists.

        The append is the write that settles a turn, and a turn can be running
        when the subject erases their data (``dsar_erase``). The erase deletes
        the conversation row and its messages; a message written afterwards has
        no conversation to belong to, yet it is a row: ``list_messages`` would
        hand it back and the erased text would have returned (#567). Absence is
        therefore a refusal, checked here rather than at the read, because the
        write is the side that must not happen.

        The store's existence predicate is by conversation id and not by
        tenant on purpose: the turn's prelude already resolved this
        conversation under the caller's tenant, and a settlement that runs in a
        demoted context (a worker finishing a stream) must not lose a
        legitimate message to a default tenant. A scoped erase (#466) keeps the
        conversation and passes, which is right: it removes relics, not turns.

        #582: the refusal is the store's answer, not a read this method takes
        first. ``append_message_if_conversation_exists`` carries the existence
        predicate inside the write, so an erase that commits between a check
        and an insert has nothing left to slip between -- there is only one
        operation to interleave with. Reading ``get_conversation`` here and
        then appending would have moved the window, not closed it.
        """

        message = {
            "id": "msg_" + uuid.uuid4().hex[:12],
            "conversation_id": conversation_id,
            "role": role,
            "text": text,
            "turn": int(turn),
            "sequence": int(turn) * 2 + (0 if role == "user" else 1),
            "engine": engine,
            "created_at": self.now(),
            "meta": dict(meta or {}),
        }
        if not self.repo.append_message_if_conversation_exists(message):
            raise ApiError(404, "not_found", "conversation not found")
        return message

    # ---------------------------------------------------------------- memories
    def list_memories(
        self,
        character_id: str,
        *,
        branch: Optional[str] = None,
        include_all: bool = False,
    ) -> List[Dict[str, Any]]:
        self._require_character(character_id)
        return [
            memory.to_dict()
            for memory in self.repo.list_memories(character_id, branch, include_all)
        ]

    def memory_provenance(self, memory_id: str) -> Dict[str, Any]:
        """Resolve one relic back to the turn that produced it (#511).

        A tombstone and a quarantined write are refusals, not windows: every
        unqualified store read hides them, so this read answers the same
        not-found as an unknown id instead of repeating their text (#536).

        The relic names a turn number; the turn trace names the model that ran
        it. This read joins them for the caller who has the memory id, and it
        answers only what the store can prove: a relic with no turn is
        ``manual``, and a turn whose trace is gone reports the turn without a
        model rather than borrowing the service's current one. A stored turn
        number alone is not proof of a conversation, so once the source message
        is gone the conversation fields stay null instead of naming whichever
        conversation happens to own that number. The id is tenant-scoped, so
        another tenant's relic is a 404 instead of a leak. A stored turn that
        is not a turn number is refused as not found rather than crashing the
        read or being passed off as ``manual`` (#536).

        The write path also appends a ``decision.recorded`` event whose
        ``subject`` is the memory id (#513). This read names that event's
        ``decision_id`` and its ``created_at``; a relic with no such event --
        one written before the audit trail, or a manual row -- reports both as
        null instead of borrowing the newest decision in the tenant.
        """

        memory = self.repo.get_memory(str(memory_id), tenant_id=current_tenant())
        if memory is None or memory.status in ("tombstoned", "quarantined"):
            raise ApiError(404, "not_found", "memory not found")
        payload = memory.to_dict()
        provenance: Dict[str, Any] = {
            "memory_id": memory.id,
            "kind": memory.kind,
            "text": memory.text,
            "scope": payload.get("scope"),
            "provenance": "manual",
            "source_turn": None,
            "source_id": memory.source_id,
            "turn": None,
            "conversation_id": None,
            "model_version": None,
            "decision_id": None,
            "decision_created_at": None,
        }
        decision = self._write_decision(memory.id)
        if decision is not None:
            provenance["decision_id"] = decision["decision_id"]
            provenance["decision_created_at"] = decision["created_at"]
        turn = self._stored_source_turn(memory)
        if turn == 0:
            return provenance
        provenance["provenance"] = "turn"
        provenance["source_turn"] = turn
        conversation_id = self._provenance_conversation(memory)
        if conversation_id is None:
            # The turn number is stored but the conversation it belonged to is
            # not recoverable. Saying so is honest; naming a conversation the
            # row does not point at would be the invention this read forbids.
            return provenance
        turn_id = turn_key(conversation_id, turn)
        provenance["turn"] = turn_id
        provenance["conversation_id"] = conversation_id
        trace = self.repo.get_turn_trace(turn_id, tenant_id=current_tenant())
        if trace is not None:
            attributes = self._trace_root_attributes(trace)
            provenance["model_version"] = self._trace_model_version(attributes)
        return provenance

    def _write_decision(self, memory_id: str) -> Optional[Dict[str, Any]]:
        """The ``memory_write`` decision that admitted one relic, if any.

        ``list_events`` filters by ``subject`` now, so this read asks for the
        events whose subject is the memory id instead of loading the tenant's
        whole decision log. Two further checks keep the answer honest: only a
        ``memory_write`` action names a write (a later event for the same
        subject must not be passed off as the admission), and the record's
        tenant must be the caller's, so a crafted or colliding id cannot lend
        another tenant's audit id to this relic. No matching event returns
        ``None`` -- the caller reports null rather than guessing.
        """

        tenant = str(current_tenant())
        events = self.repo.list_events(
            subject=memory_id,
            limit=100,
            event_type=DECISION_EVENT_TYPE,
        )
        for event in events:
            payload = event.get("payload") or {}
            if payload.get("action") != "memory_write":
                continue
            if str(payload.get("tenant_id", "")) != tenant:
                continue
            decision_id = payload.get("decision_id")
            created_at = event.get("created_at")
            if not isinstance(decision_id, str) or not decision_id:
                continue
            if not isinstance(created_at, (int, float)):
                continue
            return {"decision_id": decision_id, "created_at": float(created_at)}
        return None

    @staticmethod
    def _stored_source_turn(memory: Any) -> int:
        """The relic's stored turn number, or a typed refusal for a corrupt row.

        Every producer writes a non-negative integer, but a store can be
        corrupted or edited outside the API. ``int()`` on such a value raised
        inside a read route and answered 500 (#536), and looser coercion was
        worse: a negative number read as ``manual`` and ``True`` read as turn
        1. A value that is not a turn number names no turn, so it is refused
        with the route's documented not-found shape instead of inventing one.
        """

        raw = memory.source_turn
        if raw is None:
            return 0
        if isinstance(raw, bool) or not isinstance(raw, int) or raw < 0:
            raise ApiError(404, "not_found", "memory provenance is not resolvable")
        return raw

    @staticmethod
    def _trace_root_attributes(trace: Dict[str, Any]) -> Dict[str, Any]:
        """The root span's attributes, the only span that describes the turn.

        Usage rows are attached to the root span when a turn finishes, so a
        nested retrieval span can never overwrite what the turn ran on. A
        trace without that span describes no turn, so it contributes nothing:
        a retrieval span's model is not the model the turn ran on.
        """

        spans = trace.get("spans") or []
        for span in spans:
            if span.get("name") == "chat.turn":
                return dict(span.get("attributes") or {})
        return {}

    @staticmethod
    def _trace_model_version(attributes: Dict[str, Any]) -> Optional[str]:
        """The model the trace recorded, never a default.

        A turn can call more than one model; then there is no single version to
        report and the field stays null instead of picking one of them.
        """

        explicit = attributes.get("model_version")
        if isinstance(explicit, str) and explicit:
            return explicit
        models = {
            str(model)
            for model in (attributes.get("models") or [])
            if str(model)
        }
        return models.pop() if len(models) == 1 else None

    def _provenance_conversation(self, memory: Any) -> Optional[str]:
        """The conversation a relic's stored turn number belongs to.

        An API write stores ``meta["conversation_id"]``; the extraction path
        stores only the user message id, so it is resolved by that message id
        and by nothing else. A turn number is not an address: once a rollback
        removes the source message, another conversation of the same character
        can own that same number, and matching on it would name a conversation
        this row does not point at.
        """

        meta = memory.meta or {}
        declared = str(meta.get("conversation_id") or "")
        if declared and self.repo.get_conversation(
            declared, tenant_id=current_tenant()
        ) is not None:
            return declared
        character_id = str(meta.get("character_id") or "")
        if not character_id:
            return None
        source_id = str(memory.source_id or "")
        if not source_id:
            return None
        by_message: List[str] = []
        for conversation in self.repo.list_conversations(
            character_id, tenant_id=current_tenant()
        ):
            conversation_id = str(conversation.get("id") or "")
            for message in self.repo.list_messages(conversation_id):
                if message.get("role") != "user":
                    continue
                if str(message.get("id")) == source_id:
                    by_message.append(conversation_id)
        distinct = sorted(set(by_message))
        return distinct[0] if len(distinct) == 1 else None

    def create_memory(self, character_id: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Write one relic from an external agent, with turn provenance.

        Two provenance forms are accepted: a stored turn number plus an
        optional explicit ``source_id`` (#50), or a ``<conversation>:<turn>``
        key / user-message id that is resolved against the tenant's stored
        messages (#51). Either way a relic whose origin cannot be replayed is
        rejected. The write is audited with the same ``decision.recorded``
        event the extraction path emits.
        """

        character = self._require_character(character_id)
        kind = ensure_allowed(
            require_str(payload, "kind", max_length=MAX_NAME), KINDS, "kind"
        )
        text = require_str(payload, "text", max_length=MAX_TEXT)
        branch_override = optional_str(payload, "branch", max_length=MAX_USER_ID)
        user_id = optional_str(
            payload, "user_id", max_length=MAX_USER_ID, default="keeper"
        ) or "keeper"
        importance = (
            require_number(payload, "importance", minimum=0.0, maximum=1.0)
            if payload.get("importance") is not None
            else 0.5
        )
        confidence = (
            require_number(payload, "confidence", minimum=0.0, maximum=1.0)
            if payload.get("confidence") is not None
            else 0.8
        )
        tenant_id = current_tenant()

        raw_turn = payload.get("source_turn_id")
        conversation_id: Optional[str] = None
        if isinstance(raw_turn, bool) or raw_turn is None:
            raise ApiError(400, "bad_request", "source_turn_id is required")
        caller = self._member_scope()
        declared_user = payload.get("user_id") is not None
        if caller is not None and declared_user and user_id != caller:
            # The body named somebody else. Rewriting it silently would tell the
            # writer they attributed the relic to that user while the record says
            # otherwise, and DSAR scope is exactly what such a rewrite moves.
            raise ApiError(403, "forbidden", "user_id does not match the caller")

        if isinstance(raw_turn, int):
            source_turn_id = require_int(
                payload, "source_turn_id", minimum=1, maximum=2**31 - 1
            )
            source_id = optional_str(payload, "source_id", max_length=MAX_USER_ID)
            conversation, source_turn_id, source_id = self._resolve_turn_number(
                character_id,
                source_turn_id,
                source_id,
                caller,
                user_id if declared_user else None,
            )
            conversation_id = str(conversation["id"])
            owner = str(conversation.get("user_id") or "")
            if declared_user and owner and owner != user_id:
                # The body names one subject and the cited turn belongs to
                # another; taking either one silently would forge the other.
                raise ApiError(
                    400, "bad_request", "source_turn_id belongs to another user"
                )
            user_id = owner or caller or user_id
            branch = branch_override or str(conversation.get("branch_id") or "main")
            meta: Dict[str, Any] = {
                "character_id": character["id"],
                "user_id": user_id,
                "conversation_id": conversation_id,
                "source": "api",
            }
        elif isinstance(raw_turn, str):
            conversation, source_turn_id, source_id = self._resolve_source_turn(
                character_id, raw_turn
            )
            conversation_id = str(conversation["id"])
            owner = str(conversation.get("user_id") or "")
            if caller is not None and owner and owner != caller:
                raise ApiError(403, "forbidden", "user_id does not match the caller")
            if declared_user and caller is None and owner and owner != user_id:
                # The same rule as the int branch: a declared subject and a cited
                # turn that belongs to somebody else cannot both be honoured, and
                # silently keeping either one forges the other. A service
                # principal's declared id is not advisory.
                raise ApiError(
                    400, "bad_request", "source_turn_id belongs to another user"
                )
            user_id = owner or caller or user_id
            branch = branch_override or str(conversation.get("branch_id") or "main")
            meta = {
                "character_id": character["id"],
                "user_id": user_id,
                "conversation_id": conversation_id,
                "source": "api",
            }
        else:
            raise ApiError(400, "bad_request", "source_turn_id is required")

        memory = new_memory(
            kind,
            text,
            importance=importance,
            confidence=confidence,
            created_at=self.now(),
            branch_id=branch,
            source_turn=source_turn_id,
            source_id=source_id,
            meta=meta,
        )
        self.repo.save_memory(memory)
        self._memories_changed()
        self._embed_and_store([memory])
        self._append_event(
            "memory.written",
            {
                "ids": [memory.id],
                "turn": source_turn_id,
                "source_id": source_id,
                "character_id": character["id"],
            },
            session_id=conversation_id,
        )
        decision = DecisionRecord.build(
            tenant_id=tenant_id,
            actor="api",
            action="memory_write",
            subject=memory.id,
            inputs={
                "script": "memory_write",
                "tenant_id": tenant_id,
                "character_id": character["id"],
                "user_id": user_id,
                "branch_id": branch,
                "kind": kind,
                "text": text,
                "source_turn": source_turn_id,
                "source_id": source_id,
            },
            policy_version=self.policy_version,
            model_version=self.model_version,
            scores={},
            outcome="written",
            trace_id=current_trace_id() or new_request_id(),
            created_at=self.now(),
        )
        decision_id = record_decision(self.repo, decision)
        return {
            "memory": memory.to_dict(),
            "citation": {
                "memory_id": memory.id,
                "kind": memory.kind,
                "text": memory.text,
                "status": memory.status,
                "branch_id": memory.branch_id,
                "source_turn": source_turn_id,
                "source_id": source_id,
                "rank": 1,
                "score": 1.0,
                "components": {},
                "matched_terms": [],
                "reason": "written from turn provenance",
            },
            "decision": decision.to_document(),
            "decision_id": decision_id,
        }

    def screen_text(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Run the baseline safety policy over text without writing anything.

        ``agent/pre-step`` uses this instead of copying Lares' marker list into
        the plugin, so a policy change lands in the service it already owns.
        """

        text = require_str(payload, "text", max_length=MAX_TEXT)
        return screen(text, self.policy)
    def _member_scope(self) -> Optional[str]:
        """The user a write must belong to, or ``None`` for a service principal.

        The classification is the policy's, not a guess at the mode's spelling:
        a credential is a service identity exactly when its mode is one of
        ``SERVICE_MODES``, because those are the credentials allowed to name the
        subject they act for (``lares/controls.py``). Everything else is a person
        and writes only as itself. Keying on ``mode == "session"`` made every
        credential the policy calls a person and this helper does not know about
        - an OIDC principal, most concretely - fall through to the operator path,
        which is how an OIDC member could still plant a relic in another user's
        DSAR scope.

        An admin role is the operator and keeps the operator's reach; a
        principal with no subject is a credential we cannot attribute, and it is
        refused rather than treated as a service account, because "unknown" must
        not mean "trusted".
        """

        principal = current_principal()
        if not principal:
            return None
        roles = [str(role) for role in (principal.get("roles") or [])]
        if "admin" in roles:
            return None
        mode = str(principal.get("mode") or "")
        if mode in SERVICE_MODES:
            return None
        subject = str(principal.get("sub") or "")
        if not mode:
            # No mode, but a subject: still a person. A principal that names
            # itself must be narrowed to itself even when the mode is missing,
            # or this helper disagrees with ``pattern_owner`` about the same
            # principal - which is how the OIDC hole opened. Only a credential
            # with neither a mode nor a subject is the tenant-scoped principal
            # the cache tests use, and it is not narrowed.
            #
            # A stated mode we do not recognise also falls through to the check
            # below, so an unseen mode fails closed instead of open.
            return subject or None
        if not subject:
            raise ApiError(
                403, "forbidden", "principal has no subject to attribute a write to"
            )
        return subject

    def _resolve_turn_number(
        self,
        character_id: str,
        turn: int,
        source_id: Optional[str],
        caller: Optional[str],
        declared: Optional[str] = None,
    ) -> Tuple[Dict[str, Any], int, str]:
        """Resolve a bare turn number to a real user turn this caller may cite.

        ``source_id`` is resolved only to pick between matches, and never
        rejected for being opaque.

        The int form used to be stored unchecked, which let a caller cite a turn
        that never existed - the one hard rule about a model-visible memory is
        that it is traceable to a turn, so both forms now go through the same
        check. The turn also has to be the caller's own: resolving across every
        conversation of the character let alice cite turn 1 of bob's
        conversation and store bob's conversation id and message id as the
        provenance of her relic, which is the same forgery in a quieter form.
        """

        conversations = self.repo.list_conversations(
            character_id, tenant_id=current_tenant()
        )
        others: List[Dict[str, Any]] = []  # kept for the 400/403 distinction only
        if caller is None and declared is not None:
            # A service principal that named its subject must be answered from
            # that subject's conversations. Otherwise a newer conversation of
            # somebody else can win the resolution and the write is refused for
            # an attribution the caller never made. The rest are kept only to
            # tell "no such turn" apart from "that turn is somebody else's",
            # which are different mistakes and deserve different messages.
            others = [
                conversation
                for conversation in conversations
                if str(conversation.get("user_id") or "") != declared
            ]
            conversations = [
                conversation
                for conversation in conversations
                if str(conversation.get("user_id") or "") == declared
            ]

        def scan(pool: Sequence[Dict[str, Any]]) -> List[Tuple[Dict[str, Any], int, str]]:
            found: List[Tuple[Dict[str, Any], int, str]] = []
            for conversation in pool:
                for message in self.repo.list_messages(conversation["id"]):
                    if message.get("role") != "user":
                        continue
                    if int(message.get("turn") or 0) != turn:
                        continue
                    found.append((conversation, turn, str(message.get("id"))))
            return found

        if caller is None:
            matches = scan(conversations)
        else:
            mine = [
                conversation
                for conversation in conversations
                if str(conversation.get("user_id") or "") == caller
            ]
            matches = scan(mine)
            if not matches and scan(
                [
                    conversation
                    for conversation in conversations
                    if str(conversation.get("user_id") or "") != caller
                ]
            ):
                raise ApiError(
                    403, "forbidden", "source_turn_id belongs to another user"
                )

        if not matches:
            if others and scan(others):
                raise ApiError(
                    400, "bad_request", "source_turn_id belongs to another user"
                )
            raise ApiError(
                400,
                "bad_request",
                "source_turn_id must identify a user turn of this character",
            )
        if source_id is not None:
            # ``source_id`` is the caller's label for the message (#50), not a
            # second key to validate: when it names one of the resolved messages
            # it selects that one, and when it does not the resolved turn stands
            # and the label is stored as sent. A published example
            # (``docs/API.md``) and the plugin's own e2e send ``msg_1`` for a
            # real turn 1, so refusing an opaque label would break the documented
            # request without closing anything - the forgery was the user, the
            # conversation and the turn, and those are checked above.
            named = [match for match in matches if match[2] == source_id]
            if named:
                return named[0]
        if len(matches) == 1:
            return matches[0]
        # Two conversations of the same user can both have a turn 1. The turn
        # existed either way, which is what provenance has to guarantee, so the
        # newest conversation wins and `source_id` stays the way to pin one.
        return max(
            matches,
            key=lambda match: (
                float(match[0].get("created_at") or 0.0),
                str(match[0].get("id") or ""),
            ),
        )

    def _resolve_source_turn(
        self, character_id: str, source_turn_id: str
    ) -> Tuple[Dict[str, Any], int, str]:
        """Resolve ``<conversation>:<turn>`` or a user message id.

        Both forms must point at a real user message in this tenant and this
        character. A made-up id is a client error, never an implicit write.
        """

        raw = source_turn_id.strip()
        conversation_id, separator, turn_text = raw.rpartition(":")
        if separator and turn_text.isdigit():
            conversation = self.repo.get_conversation(
                conversation_id, tenant_id=current_tenant()
            )
            if (
                conversation is not None
                and conversation.get("character_id") == character_id
            ):
                turn = int(turn_text)
                for message in self.repo.list_messages(conversation_id):
                    if (
                        message.get("role") == "user"
                        and int(message.get("turn") or 0) == turn
                    ):
                        return conversation, turn, str(message["id"])

        for conversation in self.repo.list_conversations(
            character_id, tenant_id=current_tenant()
        ):
            for message in self.repo.list_messages(conversation["id"]):
                if (
                    message.get("role") == "user"
                    and str(message.get("id")) == raw
                ):
                    return (
                        conversation,
                        int(message.get("turn") or 0),
                        str(message["id"]),
                    )
        raise ApiError(
            400,
            "bad_request",
            "source_turn_id must identify a user turn of this character",
        )

    def correct_memory(self, memory_id: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        old = self.repo.get_memory(memory_id, tenant_id=current_tenant())
        if old is None:
            raise ApiError(404, "not_found", "memory not found")
        character_id = old.meta.get("character_id")
        if current_principal() and character_id:
            self._require_character(str(character_id))
        caller = self._member_scope()
        owner = str(old.meta.get("user_id") or "")
        if caller is not None and owner and owner != caller:
            # 404, not 403: a non-owner must not be able to use PATCH to learn
            # that a memory id exists.
            raise ApiError(404, "not_found", "memory not found")

        text = require_str(payload, "text", max_length=MAX_TEXT)

        corrected = new_memory(
            old.kind,
            text,
            importance=max(old.importance, 0.7),
            confidence=0.9,
            created_at=self.now(),
            branch_id=old.branch_id,
            source_turn=old.source_turn,
            source_id=old.source_id,
            meta=dict(old.meta, corrected_from=old.id),
        )
        old.status = "superseded"
        old.meta["superseded_by"] = corrected.id
        self.repo.save_memory(old)
        self._memories_changed()
        self.repo.save_memory(corrected)
        self._memories_changed()
        self._embed_and_store([corrected])
        self._append_event(
            "memory.corrected",
            {"old_id": old.id, "new_id": corrected.id},
        )
        return {"memory": corrected.to_dict(), "superseded": old.to_dict()}

    def _undo_secret(self) -> str:
        """The key that signs undo capabilities.

        A deployment that configures ``auth_secret`` (or a static ``token``)
        gets a stable key; local dev without either gets a per-process key so a
        token is still signed and cannot be forged by guessing its payload.
        """

        return str(self.auth_secret or self.token or self._local_undo_secret)

    def _sign_undo(self, ids: Iterable[str], *, now: float) -> Tuple[str, int]:
        """Issue a 24-hour capability bound to these rows and this subject."""

        memory_ids = [str(memory_id) for memory_id in ids]
        claims: Dict[str, Any] = {
            "kind": "memory.undo",
            "ids": memory_ids,
            "tid": current_tenant(),
            "sub": str(current_principal().get("sub") or ""),
        }
        if len(memory_ids) == 1:
            claims["mid"] = memory_ids[0]
        return sign_control(
            claims,
            self._undo_secret(),
            ttl=UNDO_WINDOW_SECONDS,
            now=now,
        )

    def delete_memory(self, memory_id: str) -> Dict[str, Any]:
        memory = self.repo.get_memory(memory_id, tenant_id=current_tenant())
        if memory is None:
            raise ApiError(404, "not_found", "memory not found")
        character_id = memory.meta.get("character_id")
        if current_principal() and character_id:
            self._require_character(str(character_id))
        now = self.now()
        token, undo_expires_at = self._sign_undo([memory.id], now=now)
        actor = str(current_principal().get("sub") or "operator")
        revision = int(memory.meta.get("revision") or 0)
        soft_delete(memory, token=token, now=now, actor=actor)
        memory.meta["previous_revision"] = revision
        memory.meta["tombstone_reason"] = "delete"
        memory.meta["revision"] = revision + 1
        self.repo.save_memory(memory)
        self._memories_changed()
        decision_id = hashlib.sha256(
            (
                f"{memory.id}:{token}:{UNDO_POLICY}:{UNDO_POLICY_VERSION}"
            ).encode("utf-8")
        ).hexdigest()
        self._append_event(
            "memory.tombstoned",
            {
                "user_id": memory.meta.get("user_id"),
                "actor": actor,
                "id": memory.id,
                "undo_token": token,
                "policy": UNDO_POLICY,
                "policy_version": UNDO_POLICY_VERSION,
                "decision_id": decision_id,
            },
        )
        return {
            "memory": memory.to_dict(),
            "undo_token": token,
            "undo_expires_at": undo_expires_at,
            "decision_id": decision_id,
        }

    def pin_memory(self, memory_id: str, *, pinned: bool) -> Dict[str, Any]:
        """Pin (or unpin) a relic. Pinned relics never decay."""

        memory = self.repo.get_memory(memory_id, tenant_id=current_tenant())
        if memory is None:
            raise ApiError(404, "not_found", "memory not found")
        character_id = memory.meta.get("character_id")
        if current_principal() and character_id:
            self._require_character(str(character_id))

        if pinned:
            memory.meta["pinned"] = True
        else:
            memory.meta.pop("pinned", None)
        self.repo.save_memory(memory)
        self._memories_changed()
        self._append_event(
            "memory.pinned" if pinned else "memory.unpinned", {"id": memory.id}
        )
        return {"memory": memory.to_dict()}

    # --------------------------------------------------------- memory shares
    # #617: consent is written by the subject who owns the relic, not by
    # whoever can reach the store. ``memory_shares`` already drives the read
    # path; these three methods are its only writers outside the repository.
    # A share is a permission, never a copy, so none of them touch the relic.
    @staticmethod
    def _share_view(row: Mapping[str, Any]) -> Dict[str, Any]:
        # No relic text and no tenant in the view: the caller already named
        # the memory, and a share carries no content of its own.
        return {
            "memory_id": row["memory_id"],
            "grantee_kind": row["grantee_kind"],
            "grantee_id": row["grantee_id"],
            "granted_by": row["granted_by"],
            "granted_at": row["granted_at"],
            "revoked_at": row.get("revoked_at"),
        }

    def _assert_share_owner(self, memory: Memory) -> None:
        caller = self._member_scope()
        owner = str(memory.meta.get("user_id") or "")
        if caller is not None and owner and owner != caller:
            raise ApiError(403, "forbidden", "memory belongs to another subject")

    def grant_memory_share(
        self, memory_id: str, character_id: str
    ) -> Dict[str, Any]:
        """Let one character of this tenant read one relic, until revoked."""

        tenant = current_tenant()
        memory = self.repo.get_memory(memory_id, tenant_id=tenant)
        if memory is None:
            raise ApiError(404, "not_found", "memory not found")
        self._assert_share_owner(memory)
        character = self.repo.get_character(character_id, tenant_id=tenant)
        if character is None:
            raise ApiError(404, "not_found", "character not found")
        granted_by = str(current_principal().get("sub") or "operator")
        self.repo.grant_share(
            tenant_id=tenant,
            memory_id=memory.id,
            grantee_kind="character",
            grantee_id=str(character["id"]),
            granted_by=granted_by,
        )
        rows = self.repo.list_shares(
            tenant_id=tenant,
            memory_id=memory.id,
            grantee_kind="character",
            grantee_id=str(character["id"]),
        )
        return {
            "memory_id": memory.id,
            "character_id": str(character["id"]),
            "share": self._share_view(rows[0]) if rows else None,
        }

    def revoke_memory_share(
        self, memory_id: str, character_id: str
    ) -> Dict[str, Any]:
        """Withdraw a grant. Idempotent, and it never deletes the relic."""

        tenant = current_tenant()
        memory = self.repo.get_memory(memory_id, tenant_id=tenant)
        if memory is None:
            # #702 F3: a missing relic is a 404 here too. Returning
            # ``revoked: False`` for an id that never existed let a caller
            # read "the permission was already gone" into a typo, and the
            # grant path already draws that line at the same lookup.
            raise ApiError(404, "not_found", "memory not found")
        self._assert_share_owner(memory)
        revoked = self.repo.revoke_share(
            tenant_id=tenant,
            memory_id=memory_id,
            grantee_kind="character",
            grantee_id=character_id,
        )
        return {
            "memory_id": memory_id,
            "character_id": character_id,
            "revoked": revoked,
        }

    def list_memory_shares(self, user_id: Optional[str] = None) -> Dict[str, Any]:
        """Live shares over one subject's relics, or every share for an operator.

        A member may only ask for its own subject; an operator with
        ``may_read_all_subjects`` (or a deployment with auth disabled) may name
        anybody or omit the subject and see the whole tenant.
        """

        tenant = current_tenant()
        principal = current_principal()
        caller = self._member_scope()
        # #702 F1: "omit the subject" means the tenant, not the credential's own
        # subject. A service principal always carries a ``sub`` (``service`` for
        # a static token), so defaulting to it made the documented operator call
        # list only that credential's own relics -- normally none -- while
        # ``may_read_all_subjects`` was consulted on the named-subject path only.
        if user_id is None and may_read_all_subjects(principal):
            subject = None
        else:
            subject = str(user_id or principal.get("sub") or "") or None
        if (
            user_id is not None
            and caller is not None
            and subject != caller
            and not may_read_all_subjects(principal)
        ):
            raise ApiError(403, "forbidden", "cannot list another subject's shares")
        rows = self.repo.list_shares(tenant_id=tenant)
        if subject is None:
            selected = rows
        else:
            # #702 F4: one bounded batch, not one full relic read per share.
            memories = self.repo.get_memories(
                [row["memory_id"] for row in rows], tenant_id=tenant
            )
            selected = []
            for row in rows:
                memory = memories.get(row["memory_id"])
                if memory is None:
                    continue
                if str(memory.meta.get("user_id") or "") == subject:
                    selected.append(row)
        return {
            "user_id": subject,
            "count": len(selected),
            "shares": [self._share_view(row) for row in selected],
        }

    # ----------------------------------------------------------- bulk controls
    # #358: preview an explicit id list, then execute it with a token that pins
    # what the preview showed. Every id passes the same character guard as the
    # single-id routes, and the whole write happens after one pre-flight read.
    def _bulk_secret(self) -> str:
        if not self.auth_secret:
            raise ApiError(
                503,
                "controls_unavailable",
                "bulk controls need auth_secret: refusing to run an unsigned preview",
            )
        return str(self.auth_secret)

    @staticmethod
    def _bulk_state(memory: Memory) -> str:
        """The canonical state a token pins: text, flags and provenance."""

        state = {
            "kind": memory.kind,
            "text": memory.text,
            "importance": float(memory.importance),
            "status": memory.status,
            "branch_id": memory.branch_id,
            "source_turn": int(memory.source_turn or 0),
            "source_id": memory.source_id,
            "pinned": bool(memory.meta.get("pinned")),
        }
        return hashlib.sha256(
            json.dumps(state, sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest()

    def _bulk_visible(self, memory: Memory) -> bool:
        """The single-id guard, as a predicate: an invisible id is ``not_found``."""

        character_id = memory.meta.get("character_id")
        if not current_principal() or not character_id:
            return True
        try:
            self._require_character(str(character_id))
        except ApiError:
            return False
        return True

    @staticmethod
    def _bulk_ids(payload: Dict[str, Any]) -> List[str]:
        raw = require_list(payload, "ids", max_items=BULK_MAX_IDS)
        ids: List[str] = []
        for item in raw:
            if not isinstance(item, str) or not item.strip():
                raise BadRequest("ids must be non-empty strings")
            if item not in ids:
                ids.append(item)
        if not ids:
            raise BadRequest("ids must name at least one memory")
        return ids

    @staticmethod
    def _bulk_patch(payload: Dict[str, Any]) -> Dict[str, Any]:
        patch = require_dict(payload, "patch")
        unknown = sorted(set(patch) - set(BULK_PATCH_FIELDS))
        if unknown:
            raise ApiError(
                400,
                "invalid_request",
                "patch has unknown fields: " + ", ".join(unknown),
            )
        clean: Dict[str, Any] = {}
        if "text" in patch:
            clean["text"] = require_str(patch, "text", max_length=MAX_TEXT)
        if "importance" in patch:
            clean["importance"] = require_number(
                patch, "importance", minimum=0.0, maximum=1.0
            )
        if "pinned" in patch:
            pinned = patch["pinned"]
            if not isinstance(pinned, bool):
                raise ApiError(400, "invalid_request", "pinned must be a boolean")
            clean["pinned"] = pinned
        if not clean:
            raise ApiError(
                400, "invalid_request", "patch must name text, importance or pinned"
            )
        return clean

    @staticmethod
    def _bulk_scope(
        payload: Dict[str, Any]
    ) -> Tuple[Optional[str], Optional[str]]:
        """The optional scope narrowing a bulk preview may select (#465).

        A scope never widens what the caller could already select: it only
        drops ids the caller asked for that live in another scope, so an id
        outside it is reported exactly like an invisible one.
        """

        scope = payload.get("scope")
        if scope is not None and (not isinstance(scope, str) or scope not in SCOPES):
            raise ApiError(
                400,
                "invalid_request",
                "scope must be one of: " + ", ".join(SCOPES),
            )
        scope_id = payload.get("scope_id")
        if scope_id is not None:
            if not isinstance(scope_id, str) or not scope_id.strip():
                raise ApiError(
                    400, "invalid_request", "scope_id must be a non-empty string"
                )
            # A padded id is refused rather than stripped: stripping would turn a
            # value that names nothing into a silent match on another id.
            if scope_id != scope_id.strip():
                raise ApiError(
                    400,
                    "invalid_request",
                    "scope_id must not have surrounding whitespace",
                )
            if len(scope_id) > MAX_BULK_SCOPE_ID:
                raise ApiError(
                    400,
                    "invalid_request",
                    "scope_id must be at most "
                    f"{MAX_BULK_SCOPE_ID} characters",
                )
        return scope, scope_id

    @staticmethod
    def _bulk_in_scope(
        memory: Memory, scope: Optional[str], scope_id: Optional[str]
    ) -> bool:
        """Whether a relic belongs to the requested scope (no scope: always)."""

        if scope is not None and memory_scope(memory) != scope:
            return False
        if scope_id is not None and str(memory_scope_id(memory) or "") != scope_id:
            return False
        return True

    def _bulk_admission(
        self, memories: Sequence[Memory], patch: Mapping[str, Any]
    ) -> List[Dict[str, Any]]:
        """Which of ``memories`` a do-not-remember rule refuses (#616).

        The turn path admits a candidate against its owner's rules; a bulk text
        patch is the same write reached by another door, so it asks the same
        question, per relic owner, and reports the rule that refused instead of
        the text it matched.
        """

        text = patch.get("text")
        if text is None:
            return []
        # The subject is the operator's, resolved by the one producer the rule
        # routes use (``_pattern_owner``), not each row's ``meta["user_id"]``:
        # the rule routes and ``_admission_subject`` decide ownership the same
        # way, and a bulk patch can span rows whose stored user_id is not the
        # subject holding the rules.
        rules = self._patterns_for_user(self._pattern_owner())
        rejected: List[Dict[str, Any]] = []
        for memory in memories:
            hit = next(
                (
                    rule
                    for rule in rules
                    if pattern_matches(rule["pattern"], text)
                ),
                None,
            )
            if hit is not None:
                rejected.append(
                    {
                        "id": memory.id,
                        "reason": "do_not_remember",
                        "pattern_id": hit["id"],
                    }
                )
        return rejected

    def preview_bulk_memories(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Preview a bulk patch or delete. Writes nothing, not even an event."""

        secret = self._bulk_secret()
        operation = str(payload.get("operation") or "")
        if operation not in BULK_OPERATIONS:
            raise BadRequest("operation must be patch or delete")
        ids = self._bulk_ids(payload)
        patch = self._bulk_patch(payload) if operation == "patch" else {}
        scope, scope_id = self._bulk_scope(payload)

        matched: List[Memory] = []
        skipped: List[str] = []
        for memory_id in ids:
            memory = self.repo.get_memory(memory_id, tenant_id=current_tenant())
            if (
                memory is None
                or memory.status != "active"
                or not self._bulk_visible(memory)
                or not self._bulk_in_scope(memory, scope, scope_id)
            ):
                skipped.append(memory_id)
                continue
            matched.append(memory)

        truncated = len(matched) > BULK_MAX_MEMORIES
        selected = matched[:BULK_MAX_MEMORIES]
        # A rule refuses the new text before the token exists, so the signed id
        # list never contains a row the rule forbids: apply cannot resurrect it.
        rejected = self._bulk_admission(selected, patch)
        if rejected:
            refused = {row["id"] for row in rejected}
            selected = [memory for memory in selected if memory.id not in refused]
        principal = current_principal()
        claims: Dict[str, Any] = {
            "op": operation,
            "ids": [memory.id for memory in selected],
            "h": {memory.id: self._bulk_state(memory) for memory in selected},
            "tid": current_tenant(),
            "sub": str(principal.get("sub") or ""),
        }
        if patch:
            claims["p"] = patch
        # The attested set is the id list; the scope is recorded so a replay
        # can be told which selection it signed, never re-run to widen it.
        if scope is not None:
            claims["sc"] = scope
        if scope_id is not None:
            claims["sid"] = scope_id
        token, expires_at = sign_control(
            claims, secret, ttl=BULK_CONFIRM_TTL, now=self.now()
        )
        return {
            "operation": operation,
            "matched": len(selected),
            "truncated": truncated,
            "samples": [
                {
                    "id": memory.id,
                    "kind": memory.kind,
                    "text": memory.text,
                    "status": memory.status,
                    "branch_id": memory.branch_id,
                }
                for memory in selected[:BULK_PREVIEW_SAMPLES]
            ],
            "diffs": [
                self._bulk_diff(memory, operation, patch)
                for memory in selected[:BULK_PREVIEW_DIFFS]
            ],
            "patch": patch,
            "skipped": skipped,
            "rejected": rejected,
            "token": token,
            "expires_at": expires_at,
        }

    def bulk_memories(
        self, payload: Dict[str, Any], operation: str
    ) -> Dict[str, Any]:
        """Apply a bulk patch or delete the preview signed (#358).

        The token is the only input: the preview already resolved and pinned the
        id list, so nothing here can widen the set after the user saw it. Every
        id is re-read before the first write; one stale row aborts the whole
        call with ``409 preview_stale`` and leaves every row untouched.
        """

        if operation not in BULK_OPERATIONS:
            raise ApiError(
                400, "invalid_request", "operation must be patch or delete"
            )
        token = require_str(payload, "token", max_length=500000)
        claims = verify_control(token, self._bulk_secret(), now=self.now())
        if claims.get("op") != operation:
            raise ApiError(
                400,
                "invalid_token",
                "token was minted for a {} operation".format(claims.get("op")),
            )
        if claims.get("tid") != current_tenant():
            raise ApiError(403, "invalid_token", "token was minted for another tenant")
        if str(claims.get("sub") or "") != str(
            current_principal().get("sub") or ""
        ):
            raise ApiError(
                403, "invalid_token", "token was minted for another principal"
            )

        ids = list(dict.fromkeys(str(item) for item in claims.get("ids") or []))
        pinned = {
            str(key): str(value) for key, value in (claims.get("h") or {}).items()
        }
        patch = dict(claims.get("p") or {})
        now = self.now()
        actor = str(current_principal().get("sub") or "operator")

        targets: List[Memory] = []
        results: Dict[str, Dict[str, Any]] = {}
        stale: List[str] = []
        for memory_id in ids:
            memory = self.repo.get_memory(memory_id, tenant_id=current_tenant())
            if memory is None or not self._bulk_visible(memory):
                results[memory_id] = {"id": memory_id, "status": "not_found"}
                continue
            if memory.status != "active":
                if operation == "delete" and memory.status == "tombstoned":
                    # A replayed delete token converges: the relic is gone.
                    results[memory_id] = {"id": memory_id, "status": "not_found"}
                else:
                    # Superseded/archived after the preview, or patched twice:
                    # the confirmed state is gone, so the whole call is stale.
                    stale.append(memory_id)
                continue
            if pinned.get(memory_id) != self._bulk_state(memory):
                stale.append(memory_id)
                continue
            targets.append(memory)
        if stale:
            raise ApiError(
                409,
                "preview_stale",
                "the preview is stale for: " + ", ".join(sorted(stale)),
                extra={"ids": sorted(stale)},
            )

        # A rule added between preview and apply still wins: the signed list
        # cannot know about it, and a partial apply would leave the operator
        # unsure which rows moved, so the whole call aborts like preview_stale.
        refused = self._bulk_admission(targets, patch)
        if refused:
            raise ApiError(
                409,
                "do_not_remember",
                "a do-not-remember rule forbids the new text for: "
                + ", ".join(sorted(row["id"] for row in refused)),
                extra={"ids": sorted(row["id"] for row in refused)},
            )

        undo_token = None
        undo_expires_at = None
        if operation == "delete":
            undo_token, undo_expires_at = self._sign_undo(
                [memory.id for memory in targets], now=now
            )
        changed_text: List[Memory] = []
        with self.repo.transaction():
            for memory in targets:
                revision = int(memory.meta.get("revision") or 0)
                if operation == "delete":
                    soft_delete(
                        memory, token=str(undo_token), now=now, actor=actor
                    )
                    memory.meta["previous_revision"] = revision
                    memory.meta["tombstone_reason"] = "bulk delete"
                    memory.meta["revision"] = revision + 1
                    self.repo.save_memory(memory)
                    self._memories_changed()
                    results[memory.id] = {"id": memory.id, "status": "deleted"}
                    continue
                if "text" in patch:
                    memory.text = str(patch["text"])
                    changed_text.append(memory)
                if "importance" in patch:
                    memory.importance = float(patch["importance"])
                if "pinned" in patch:
                    if patch["pinned"]:
                        memory.meta["pinned"] = True
                    else:
                        memory.meta.pop("pinned", None)
                memory.meta["updated_at"] = now
                memory.meta["updated_by"] = actor
                memory.meta["revision"] = revision + 1
                self.repo.save_memory(memory)
                self._memories_changed()
                results[memory.id] = {"id": memory.id, "status": "updated"}

        if changed_text:
            self._embed_and_store(changed_text)

        decision_id = hashlib.sha256(
            (token + ":" + ",".join(sorted(memory.id for memory in targets))).encode(
                "utf-8"
            )
        ).hexdigest()
        # Events are attributed to each relic's owner so the subject's activity
        # feed and DSAR erase both see them; the actor is recorded separately.
        owners: Dict[Optional[str], List[str]] = {}
        for memory in targets:
            owner = memory.meta.get("user_id")
            owners.setdefault(str(owner) if owner else None, []).append(memory.id)
        for owner, changed_ids in owners.items():
            self._append_event(
                "memory.bulk_deleted"
                if operation == "delete"
                else "memory.bulk_updated",
                {
                    "user_id": owner,
                    "actor": actor,
                    "ids": changed_ids,
                    "operation": operation,
                    "decision_id": decision_id,
                },
            )
        response: Dict[str, Any] = {
            "operation": operation,
            "results": [results[memory_id] for memory_id in ids],
            "token_replay_safe": True,
            "decision_id": decision_id,
        }
        if undo_token:
            response["undo_token"] = undo_token
            response["undo_expires_at"] = undo_expires_at
        return response

    def _visible_memory(self, memory: Any) -> bool:
        owner_tenant = memory.meta.get("tenant_id")
        if owner_tenant is not None and str(owner_tenant) != current_tenant():
            return False
        character_id = memory.meta.get("character_id")
        if character_id:
            try:
                self._require_character(str(character_id))
            except ApiError:
                return False
        return True

    def _select_bulk_memories(
        self, selector: Dict[str, Any]
    ) -> Tuple[List[Any], List[str]]:
        requested = selector.get("ids")
        missing: List[str] = []
        selected: List[Any] = []
        if requested is not None:
            if not isinstance(requested, list) or not all(
                isinstance(item, str) for item in requested
            ):
                raise ApiError(400, "bad_request", "ids must be a list of strings")
            if len(selector) > 1:
                raise ApiError(
                    400,
                    "bad_request",
                    "ids cannot be combined with filter fields",
                )
            if len(requested) > BULK_MAX_MEMORIES * 4:
                raise ApiError(
                    400,
                    "bad_request",
                    "too many ids; preview at most {} at a time".format(
                        BULK_MAX_MEMORIES * 4
                    ),
                )
            for memory_id in dict.fromkeys(requested):
                memory = self.repo.get_memory(memory_id, tenant_id=current_tenant())
                if memory is None or not self._visible_memory(memory):
                    missing.append(memory_id)
                else:
                    selected.append(memory)
            selected.sort(key=lambda item: (item.created_at, item.id))
            return selected, missing

        character_id = selector.get("character_id")
        if character_id is not None:
            if not isinstance(character_id, str):
                raise ApiError(400, "bad_request", "character_id must be a string")
            self._require_character(character_id)
            pool = self.repo.list_memories(character_id, include_all=True)
        else:
            pool = self.repo.list_memories(include_all=True)

        status = selector.get("status", "active")
        if status not in set(("active", "superseded", "tombstoned", "any")):
            raise ApiError(400, "bad_request", "invalid status filter")
        branch = selector.get("branch")
        kinds = selector.get("kinds")
        if kinds is not None:
            if not isinstance(kinds, list) or not all(
                isinstance(item, str) for item in kinds
            ):
                raise ApiError(400, "bad_request", "kinds must be a list")
            allowed_kinds = set(kinds)
        else:
            allowed_kinds = None
        scope = selector.get("scope")
        if scope is not None and scope not in SCOPES:
            raise ApiError(400, "bad_request", "invalid scope")
        scope_id = selector.get("scope_id")
        text_contains = selector.get("text_contains")
        if text_contains is not None:
            if not isinstance(text_contains, str) or not text_contains.strip():
                raise ApiError(400, "bad_request", "text_contains must be text")
            if len(text_contains) > 200:
                raise ApiError(
                    400, "bad_request", "text_contains is capped at 200 chars"
                )
            needle = text_contains.casefold()
        else:
            needle = None
        pinned = selector.get("pinned")
        if pinned is not None and not isinstance(pinned, bool):
            raise ApiError(400, "bad_request", "pinned must be a boolean")

        for memory in pool:
            # ``list_memories`` is not tenant-filtered (the tenant lives on the
            # character path), so re-read the row under the caller's claim
            # before any other predicate: a pathless/default row must not pass.
            if self.repo.get_memory(memory.id, tenant_id=current_tenant()) is None:
                continue
            if status != "any" and memory.status != status:
                continue
            if branch is not None and memory.branch_id != branch:
                continue
            if allowed_kinds is not None and memory.kind not in allowed_kinds:
                continue
            if scope is not None and memory_scope(memory) != scope:
                continue
            if scope_id is not None and str(
                memory_scope_id(memory) or ""
            ) != str(scope_id):
                continue
            if pinned is not None and bool(memory.meta.get("pinned")) != pinned:
                continue
            if needle is not None and needle not in (memory.text or "").casefold():
                continue
            if not self._visible_memory(memory):
                continue
            selected.append(memory)
        selected.sort(key=lambda item: (item.created_at, item.id))
        return selected, missing

    @staticmethod
    def _bulk_diff(
        memory: Any, operation: str, patch: Dict[str, Any]
    ) -> Dict[str, Any]:
        before = {
            "text": memory.text,
            "importance": memory.importance,
            "pinned": bool(memory.meta.get("pinned")),
            "status": memory.status,
            "state_hash": App._bulk_state(memory),
        }
        if operation == "delete":
            after = {**before, "status": "tombstoned"}
        else:
            after = dict(before)
            after.update(patch)
        return {"id": memory.id, "before": before, "after": after}

    def _apply_forget_topic(
        self,
        ids: List[str],
        expected: Dict[str, str],
        *,
        actor: str,
        decision_id: str,
    ) -> Dict[str, Any]:
        """Tombstone exactly the confirmed forget-topic ids (#20).

        A row whose state moved after the preview is a conflict, not a delete:
        the plan the user confirmed no longer describes it.
        """

        now = self.now()
        results: List[Dict[str, Any]] = []
        changed: List[Any] = []
        counts = {"applied": 0, "conflict": 0, "not_found": 0, "failed": 0}
        undo_token, undo_expires_at = self._sign_undo(ids, now=now)
        for memory_id in ids:
            memory = self.repo.get_memory(memory_id, tenant_id=current_tenant())
            if memory is None or not self._visible_memory(memory):
                counts["not_found"] += 1
                results.append({"id": memory_id, "status": "not_found"})
                continue
            state = self._bulk_state(memory)
            # Fail closed: an id the preview did not attest is a conflict, not
            # a delete. `expected.get(id, state)` would compare equal by
            # construction and let an unpinned row through (#362 seat A F1).
            if memory_id not in expected or state != expected[memory_id]:
                counts["conflict"] += 1
                results.append({"id": memory_id, "status": "conflict"})
                continue
            revision = int(memory.meta.get("revision") or 0)
            try:
                # The tombstone carries the exact prior meta and a 24h undo
                # token; undo restores the prior revision from previous_meta.
                soft_delete(memory, token=str(undo_token), now=now, actor=actor)
                memory.meta["previous_revision"] = revision
                memory.meta["tombstone_reason"] = "bulk delete"
                memory.meta["revision"] = revision + 1
                self.repo.save_memory(memory)
                self._memories_changed()
                changed.append(memory)
                counts["applied"] += 1
                results.append(
                    {"id": memory_id, "status": "applied", "revision": revision + 1}
                )
            except Exception as error:  # one bad row must not abort the rest
                counts["failed"] += 1
                results.append(
                    {
                        "id": memory_id,
                        "status": "failed",
                        "error": type(error).__name__,
                    }
                )
        # Events are attributed to the relic owner so the subject's activity
        # feed and DSAR erase both see them; the actor is recorded separately.
        groups: Dict[Optional[str], List[str]] = {}
        for memory in changed:
            owner = memory.meta.get("user_id")
            groups.setdefault(str(owner) if owner else None, []).append(memory.id)
        for owner, changed_ids in groups.items():
            self._append_event(
                "memory.bulk_deleted",
                {
                    "user_id": owner,
                    "actor": actor,
                    "ids": changed_ids,
                    "applied": len(changed_ids),
                    "conflict": counts["conflict"],
                    "not_found": counts["not_found"],
                    "failed": counts["failed"],
                    "decision_id": decision_id,
                    "undo_token": undo_token,
                },
            )
        return {
            "operation": "delete",
            "results": results,
            "applied": counts["applied"],
            "conflict": counts["conflict"],
            "not_found": counts["not_found"],
            "failed": counts["failed"],
            "decision_id": decision_id,
            "undo_token": undo_token,
            "undo_expires_at": undo_expires_at,
        }

    # ---------------------------------------------------------- forget topic
    def preview_forget_topic(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Preview the cluster a ``forget-topic`` request would delete."""

        return self._forget_topic(payload, execute=False)

    def forget_topic(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Execute a previously previewed ``forget-topic`` plan."""

        return self._forget_topic(payload, execute=True)

    def _forget_topic(
        self, payload: Dict[str, Any], *, execute: bool
    ) -> Dict[str, Any]:
        topic = require_str(payload, "topic", max_length=MAX_FORGET_TOPIC_LENGTH)
        selector = payload.get("selector") or {}
        if not isinstance(selector, dict):
            raise ApiError(400, "bad_request", "selector must be an object")
        selector = dict(selector)
        unknown = sorted(set(selector) - set(FORGET_TOPIC_SELECTOR_KEYS))
        if unknown:
            raise ApiError(
                400,
                "bad_request",
                "unsupported selector keys: " + ", ".join(unknown)
                + "; supported keys are "
                + ", ".join(FORGET_TOPIC_SELECTOR_KEYS),
            )
        selector["status"] = "active"
        raw_threshold = payload.get("threshold", FORGET_TOPIC_THRESHOLD)
        if isinstance(raw_threshold, bool) or not isinstance(
            raw_threshold, (int, float)
        ):
            raise ApiError(400, "bad_request", "threshold must be a number")
        threshold = float(raw_threshold)
        if not 0.0 < threshold <= 1.0:
            raise ApiError(400, "bad_request", "threshold must be in (0, 1]")

        raw_exclude = payload.get("exclude_ids") or []
        if not isinstance(raw_exclude, list):
            raise ApiError(400, "bad_request", "exclude_ids must be an array")
        exclude_ids = sorted(
            {str(item) for item in raw_exclude if str(item).strip()}
        )
        if len(exclude_ids) > FORGET_TOPIC_MAX_CANDIDATES:
            raise ApiError(
                400,
                "bad_request",
                "exclude_ids is capped at {}".format(FORGET_TOPIC_MAX_CANDIDATES),
            )

        request_hash = hashlib.sha256(
            json.dumps(
                {
                    "topic_hash": hashlib.sha256(
                        normalize_pattern(topic).encode("utf-8")
                    ).hexdigest(),
                    "selector": selector,
                    "threshold": threshold,
                    "exclude_ids": exclude_ids,
                },
                sort_keys=True,
                ensure_ascii=False,
            ).encode("utf-8")
        ).hexdigest()
        actor = str(current_principal().get("sub") or "operator")

        if execute:
            token = require_str(
                payload, "confirmation_token", max_length=500000
            )
            try:
                claims = verify_control(
                    token, self._bulk_secret(), now=self.now()
                )
            except ControlTokenExpired as error:
                raise ApiError(410, "confirmation_expired", str(error))
            except Exception as error:
                raise ApiError(403, "invalid_confirmation", str(error))
            if claims.get("kind") != "memory.forget_topic":
                raise ApiError(403, "invalid_confirmation", "wrong token kind")
            if claims.get("tenant") != current_tenant():
                raise ApiError(403, "invalid_confirmation", "tenant mismatch")
            if str(claims.get("sub") or "") != str(
                current_principal().get("sub") or ""
            ):
                raise ApiError(403, "invalid_confirmation", "principal mismatch")
            if claims.get("request_hash") != request_hash:
                raise ApiError(
                    403,
                    "invalid_confirmation",
                    "confirmation does not match this request",
                )
            ids = [str(item) for item in claims.get("ids") or []]
            expected = {
                str(key): str(value)
                for key, value in (claims.get("expected") or {}).items()
            }
            result = self._apply_forget_topic(
                ids,
                expected,
                actor=actor,
                decision_id=str(claims.get("decision_id") or ""),
            )
            result["topic"] = topic
            return result

        selected, missing = self._select_bulk_memories(selector)
        embeddings = None
        if selected:
            try:
                embeddings = self._stored_embeddings(
                    [memory.id for memory in selected]
                )
            except Exception:  # pragma: no cover - defensive adapter failure
                embeddings = None
        vectors = self._embed_texts([topic])
        topic_vector = vectors[0] if vectors else None
        matches = match_topic(
            selected,
            topic,
            topic_vector=topic_vector,
            embeddings=embeddings,
            threshold=threshold,
            limit=FORGET_TOPIC_MAX_CANDIDATES + 1,
        )
        if exclude_ids:
            excluded = set(exclude_ids)
            matches = [row for row in matches if row["id"] not in excluded]
        truncated = len(matches) > FORGET_TOPIC_MAX_CANDIDATES
        matches = matches[:FORGET_TOPIC_MAX_CANDIDATES]
        expected = {
            row["id"]: self._bulk_state(
                next(memory for memory in selected if memory.id == row["id"])
            )
            for row in matches
        }
        decision_id = hashlib.sha256(
            (
                request_hash
                + ":"
                + ",".join(sorted(expected))
                + f":{FORGET_TOPIC_POLICY}:{FORGET_TOPIC_POLICY_VERSION}"
            ).encode("utf-8")
        ).hexdigest()
        token, expires_at = sign_control(
            {
                "kind": "memory.forget_topic",
                "tenant": current_tenant(),
                "sub": str(current_principal().get("sub") or ""),
                "ids": [row["id"] for row in matches],
                "expected": expected,
                "request_hash": request_hash,
                "decision_id": decision_id,
            },
            self._bulk_secret(),
            ttl=FORGET_TOPIC_CONFIRM_TTL,
            now=self.now(),
        )
        self._append_event(
            "memory.forget_topic_previewed",
            {
                "user_id": actor if actor != "operator" else None,
                "topic_hash": hashlib.sha256(
                    normalize_pattern(topic).encode("utf-8")
                ).hexdigest(),
                "matched": len(matches),
                "missing": len(missing),
                "excluded": len(exclude_ids),
                "truncated": truncated,
                "threshold": threshold,
                "policy": FORGET_TOPIC_POLICY,
                "policy_version": FORGET_TOPIC_POLICY_VERSION,
                "decision_id": decision_id,
            },
        )
        return {
            "topic": topic,
            "matched": len(matches),
            "truncated": truncated,
            "missing_ids": missing,
            "excluded_ids": exclude_ids,
            "threshold": threshold,
            "policy": FORGET_TOPIC_POLICY,
            "policy_version": FORGET_TOPIC_POLICY_VERSION,
            "decision_id": decision_id,
            "confirmation_token": token,
            "expires_at": expires_at,
            "samples": matches[:FORGET_TOPIC_PREVIEW_SAMPLES],
            "diffs": [
                self._bulk_diff(
                    next(memory for memory in selected if memory.id == row["id"]),
                    "delete",
                    {},
                )
                for row in matches[:BULK_PREVIEW_DIFFS]
            ],
        }

    # ------------------------------------------------------------------ undo
    def undo_memories(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Restore the tombstones a signed undo capability names, within 24h.

        The token is a server-issued HMAC capability over the memory id(s), the
        subject and tenant it was issued to, and an ``exp`` no longer than the
        24-hour window. A token for one memory cannot be spent on another, and
        another subject's token is refused (``403 subject_mismatch``). A
        malformed or tampered token is ``400 bad_token``; a correctly signed
        token past its ``exp`` is ``410 expired``.

        Rows are applied and reported one by one. A row whose save fails stays
        tombstoned (a copy is restored, so the stored row is never mutated in
        place) and is named in ``failed_ids``; replaying the token restores it.
        Rows past the row window are reported, not silently restored. When no
        row could be restored the answer is ``410 undo_expired`` (all expired)
        or ``500 undo_failed`` (every restorable row failed), each with its ids
        and an audit event.
        """

        token = require_str(payload, "undo_token", max_length=MAX_UNDO_TOKEN_LENGTH)
        now = self.now()
        actor = str(current_principal().get("sub") or "operator")
        subject = str(current_principal().get("sub") or "")
        try:
            claims = verify_control(token, self._undo_secret(), now=now)
        except ControlTokenExpired:
            rows = [
                memory
                for memory in self.repo.list_memories(include_all=True)
                if str(memory.meta.get("undo_token") or "") == token
                and self._visible_memory(memory)
            ]
            expired_ids = [memory.id for memory in rows]
            decision_id = hashlib.sha256(
                (
                    token
                    + ":"
                    + ",".join(sorted(expired_ids))
                    + f":{UNDO_POLICY}:{UNDO_POLICY_VERSION}"
                ).encode("utf-8")
            ).hexdigest()
            self._append_event(
                "memory.undo_failed",
                {
                    "user_id": rows[0].meta.get("user_id") if rows else None,
                    "actor": actor,
                    "expired_ids": expired_ids,
                    "failed_ids": [],
                    "reason": "undo_expired",
                    "policy": UNDO_POLICY,
                    "policy_version": UNDO_POLICY_VERSION,
                    "decision_id": decision_id,
                },
            )
            raise ApiError(
                410,
                "expired",
                "undo capability expired",
                extra={
                    "undo_token": token,
                    "restored": 0,
                    "expired": len(expired_ids),
                    "expired_ids": expired_ids,
                    "failed": 0,
                    "failed_ids": [],
                    "decision_id": decision_id,
                },
            )
        except (ControlTokenInvalid, ValueError, TypeError):
            raise ApiError(400, "bad_token", "undo token is not valid")

        if claims.get("kind") != "memory.undo":
            raise ApiError(400, "bad_token", "undo token has the wrong kind")
        # A request with a principal must match the capability's subject. A
        # direct service call in local dev has no principal, which is the same
        # anonymous subject the token was issued under.
        if claims.get("tid") != current_tenant() or (
            current_principal()
            and str(claims.get("sub") or "") != subject
        ):
            raise ApiError(
                403,
                "subject_mismatch",
                "undo token was issued for another subject or tenant",
            )
        issued = int(claims.get("iat") or 0)
        expires = int(claims.get("exp") or 0)
        if issued <= 0 or expires <= 0 or expires - issued > UNDO_WINDOW_SECONDS:
            raise ApiError(400, "bad_token", "undo token lifetime exceeds 24 hours")

        # A single-row capability names its memory exactly; a bulk capability
        # names the set it was issued for. Anything else carrying this token is
        # a mismatch, not a row to restore.
        if claims.get("mid"):
            allowed = {str(claims["mid"])}
        else:
            allowed = {str(memory_id) for memory_id in claims.get("ids") or []}
        if not allowed:
            raise ApiError(400, "bad_token", "undo token names no memory")
        candidates = [
            memory
            for memory in self.repo.list_memories(include_all=True)
            if str(memory.meta.get("undo_token") or "") == token
            and self._visible_memory(memory)
        ]
        if any(memory.id not in allowed for memory in candidates):
            raise ApiError(
                403,
                "memory_mismatch",
                "undo token was issued for another memory",
            )
        matched = candidates
        restored: List[Any] = []
        expired: List[Any] = []
        failed: List[Tuple[Any, str]] = []
        results: List[Dict[str, Any]] = []
        for memory in matched:
            # Restore a deep copy: a failed save must leave the stored row
            # exactly as it was rather than a mutated, half-restored object.
            candidate = copy.deepcopy(memory)
            if not restore_tombstone(
                candidate, now=now, window=UNDO_WINDOW_SECONDS
            ):
                expired.append(memory)
                results.append({"id": memory.id, "status": "expired"})
                continue
            try:
                self.repo.save_memory(candidate)
                self._memories_changed()
            except Exception as error:  # adapter failure, not a bad token
                reason = "{}: {}".format(type(error).__name__, error)
                failed.append((memory, reason))
                results.append(
                    {"id": memory.id, "status": "failed", "reason": reason}
                )
                continue
            restored.append(candidate)
            results.append({"id": memory.id, "status": "restored"})

        if not restored:
            decision_id = hashlib.sha256(
                (
                    token
                    + ":"
                    + ",".join(sorted(memory.id for memory in matched))
                    + f":{UNDO_POLICY}:{UNDO_POLICY_VERSION}"
                ).encode("utf-8")
            ).hexdigest()
            failed_ids = [memory.id for memory, _ in failed]
            expired_ids = [memory.id for memory in expired]
            reason = "undo_failed" if failed else "undo_expired"
            subject = (
                failed[0][0].meta.get("user_id")
                if failed
                else (expired[0].meta.get("user_id") if expired else None)
            )
            self._append_event(
                "memory.undo_failed",
                {
                    "user_id": subject,
                    "actor": actor,
                    "expired_ids": expired_ids,
                    "failed_ids": failed_ids,
                    "reason": reason,
                    "policy": UNDO_POLICY,
                    "policy_version": UNDO_POLICY_VERSION,
                    "decision_id": decision_id,
                },
            )
            extra: Dict[str, Any] = {
                "undo_token": token,
                "restored": 0,
                "expired": len(expired),
                "expired_ids": expired_ids,
                "failed": len(failed),
                "failed_ids": failed_ids,
                "results": results,
                "decision_id": decision_id,
            }
            if failed:
                raise ApiError(
                    500,
                    "undo_failed",
                    "no tombstone could be restored for that token",
                    extra=extra,
                )
            raise ApiError(
                410,
                "undo_expired",
                "no restorable tombstone for that token",
                extra=extra,
            )

        owners: Dict[Optional[str], List[str]] = {}
        for memory in restored:
            owner = memory.meta.get("user_id")
            owners.setdefault(str(owner) if owner else None, []).append(memory.id)
        decision_id = hashlib.sha256(
            (
                token
                + ":"
                + ",".join(sorted(memory.id for memory in restored))
                + f":{UNDO_POLICY}:{UNDO_POLICY_VERSION}"
            ).encode("utf-8")
        ).hexdigest()
        failed_ids = [memory.id for memory, _ in failed]
        for owner, ids in owners.items():
            self._append_event(
                "memory.undo",
                {
                    "user_id": owner,
                    "actor": actor,
                    "ids": ids,
                    "expired_ids": [memory.id for memory in expired],
                    "failed_ids": failed_ids,
                    "undo_token": token,
                    "policy": UNDO_POLICY,
                    "policy_version": UNDO_POLICY_VERSION,
                    "decision_id": decision_id,
                },
            )
        return {
            "undo_token": token,
            "restored": len(restored),
            "expired": len(expired),
            "failed": len(failed),
            "results": results,
            "restored_ids": [memory.id for memory in restored],
            "expired_ids": [memory.id for memory in expired],
            "failed_ids": failed_ids,
            "decision_id": decision_id,
        }

    # ------------------------------------------------------- do-not-remember
    def _pattern_owner(self, payload: Optional[Dict[str, Any]] = None) -> str:
        """A rule's subject, via the single producer in ``controls``.

        Delegation rather than a second copy: the rule routes and the write path
        must not be able to disagree about which subject a rule belongs to.
        """

        requested = None if payload is None else payload.get("user_id")
        try:
            return pattern_owner(current_principal(), requested)
        except PatternOwnerError as exc:
            raise ApiError(403, exc.code, str(exc)) from exc

    def create_do_not_remember(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        pattern = require_str(
            payload, "pattern", max_length=MAX_PATTERN_LENGTH
        )
        normalized = normalize_pattern(pattern)
        if len(pattern_tokens(normalized)) > MAX_PATTERN_TOKENS:
            raise ApiError(
                400,
                "bad_request",
                "pattern is capped at {} tokens".format(MAX_PATTERN_TOKENS),
            )
        owner = self._pattern_owner(payload)
        warning = pattern_warning(normalized)
        reason = payload.get("reason")
        meta: Dict[str, Any] = {}
        if reason is not None:
            meta["reason"] = require_str(
                payload, "reason", max_length=MAX_REASON
            )
        saved = self.repo.save_memory_pattern(
            {
                "tenant_id": current_tenant(),
                "user_id": owner,
                "pattern": normalized,
                "warning": warning,
                "created_at": self.now(),
                "meta": meta,
            }
        )
        pattern_hash = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
        decision_id = hashlib.sha256(
            (
                f"{current_tenant()}:{owner}:{pattern_hash}:"
                f"{PATTERN_POLICY}:{PATTERN_POLICY_VERSION}"
            ).encode("utf-8")
        ).hexdigest()
        self._append_event(
            "memory.pattern_added",
            {
                "user_id": owner,
                "actor": str(current_principal().get("sub") or "operator"),
                "pattern_id": saved["id"],
                "pattern_hash": pattern_hash,
                "warning": bool(warning),
                "policy": PATTERN_POLICY,
                "policy_version": PATTERN_POLICY_VERSION,
                "decision_id": decision_id,
            },
        )
        return {
            "pattern": saved,
            "warning": warning,
            "decision_id": decision_id,
        }

    def _stored_subjects(self) -> List[str]:
        """Every subject this tenant still stores a conversation or memory for.

        Reachability is a property of the data, so it is read from the rows that
        enforce it: a conversation's ``user_id`` and a memory's ``meta.user_id``.
        Tenant-wide on purpose - a rule's subject may have written in a
        character the caller never talks to.
        """

        tenant = current_tenant()
        owners: List[str] = [
            str(item.get("user_id") or "")
            for item in self.repo.list_conversations(None, tenant_id=tenant)
        ]
        for character in self.repo.list_characters(tenant_id=tenant):
            for memory in self.repo.list_memories(character["id"]):
                owners.append(str(memory.meta.get("user_id") or ""))
        return owners

    def list_do_not_remember(
        self, limit: int = MAX_DO_NOT_REMEMBER, all_subjects: bool = False
    ) -> Dict[str, Any]:
        if all_subjects:
            if not may_read_all_subjects(current_principal()):
                raise ApiError(
                    403,
                    "subject_mismatch",
                    "principal may not list every subject's rules",
                )
            rows = self.repo.list_memory_patterns(
                tenant_id=current_tenant(), limit=limit
            )
        else:
            rows = self.repo.list_memory_patterns(
                tenant_id=current_tenant(), user_id=self._pattern_owner(), limit=limit
            )
        annotated, orphaned = annotate_rule_reachability(
            rows,
            self._stored_subjects(),
            caller_subject=str(current_principal().get("sub") or ""),
        )
        return {
            "patterns": annotated,
            "count": len(annotated),
            "subjects": len({str(row.get("user_id") or "") for row in annotated}),
            "orphaned": orphaned,
        }

    def delete_do_not_remember(self, pattern_id: str) -> Dict[str, Any]:
        owner = self._pattern_owner()
        rows = self.repo.list_memory_patterns(
            tenant_id=current_tenant(), user_id=owner, limit=MAX_DO_NOT_REMEMBER
        )
        target = next((row for row in rows if row["id"] == pattern_id), None)
        if target is None:
            raise ApiError(404, "not_found", "pattern not found")
        self.repo.delete_memory_pattern(pattern_id)
        pattern_hash = hashlib.sha256(
            str(target.get("pattern") or "").encode("utf-8")
        ).hexdigest()
        decision_id = hashlib.sha256(
            (
                f"{current_tenant()}:{owner}:{pattern_id}:{pattern_hash}:"
                f"{PATTERN_POLICY}:{PATTERN_POLICY_VERSION}"
            ).encode("utf-8")
        ).hexdigest()
        self._append_event(
            "memory.pattern_removed",
            {
                "user_id": owner,
                "actor": str(current_principal().get("sub") or "operator"),
                "pattern_id": pattern_id,
                "pattern_hash": pattern_hash,
                "policy": PATTERN_POLICY,
                "policy_version": PATTERN_POLICY_VERSION,
                "decision_id": decision_id,
            },
        )
        return {
            "deleted": True,
            "pattern_id": pattern_id,
            "decision_id": decision_id,
        }

    # ------------------------------------------------------------- maintenance
    def run_maintenance(
        self,
        *,
        half_life: float = DEFAULT_HALF_LIFE,
        min_age_days: Optional[float] = None,
        consolidate: bool = True,
        now: Optional[float] = None,
        retention_days: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Run one decay + consolidation pass over active relics."""

        report = run_maintenance_pass(
            self,
            now=now if now is not None else self.now(),
            half_life=half_life,
            min_age_days=self.consolidation_min_age_days
            if min_age_days is None
            else min_age_days,
            consolidate=consolidate,
            retention_days=self.retention_days
            if retention_days is None
            else retention_days,
        )
        return report.to_dict()

    def schedule_maintenance(
        self,
        *,
        delay: float = 0.0,
        recurring_interval: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Seed a maintenance job on the durable queue."""

        job = enqueue_maintenance_job(
            self,
            delay=delay,
            recurring_interval=recurring_interval,
            tenant_id=current_tenant(),
            now=self.now(),
        )
        return {"job": job, "status": "queued"}

    # -------------------------------------------------------------------- DSAR
    def _require_dsar_access(self, user_id: str) -> None:
        """Data-subject access is limited to the owner or an admin."""

        principal = current_principal()
        if principal and "admin" in (principal.get("roles") or []):
            return
        if principal and principal.get("mode") == "static":
            # The static service token is operator-equivalent.
            return
        if principal and principal.get("sub") == user_id:
            return
        if not (self.token or self.auth_secret):
            # Local mode with authentication disabled.
            return
        raise Forbidden("dsar access is limited to the account owner or an admin")

    def outbox_handlers(self) -> Dict[str, Any]:
        """Handlers the outbox dispatcher runs, keyed by event ``type``.

        The CLI resolves this same method, so ``lares events dispatch`` can
        never drift from what the server registers. P01b-2b registers the
        webhook fan-out here: a traced turn writes one pointer row per audit
        event, and this handler re-reads the event and enqueues its deliveries.
        The map is never empty, so dispatch no longer refuses a run (#133).
        """

        return {OUTBOX_WEBHOOK_DELIVERY: self._deliver_webhook_event}

    def _deliver_webhook_event(self, envelope: Dict[str, Any]) -> None:
        """Fan one pointed-at audit event out to its subscribed endpoints.

        The dispatcher binds the envelope's ``trace_id`` around this call, so
        the delivery job it creates joins the turn that produced the event.
        An erased event has no row left; the pointer is consumed and nothing
        is delivered, which is the correct DSAR outcome rather than an error.
        """

        event_id = str((envelope.get("payload") or {}).get("event_id") or "")
        if not event_id:
            return
        event = self.repo.get_event(event_id)
        if event is None:
            return
        # #67 second line of defence: a pointer written before the switch was
        # turned off is consumed and dropped, not delivered later. The gap stays
        # closed, which is the promise the admin page makes.
        if not self.feature_flag("webhooks.delivery"):
            return
        enqueue_event_deliveries(
            self.repo,
            event,
            tenant_id=str(envelope.get("tenant_id") or "default"),
            now=self.now(),
            only_new=True,
        )

    def dsar_export(self, user_id: str) -> Dict[str, Any]:
        """Export the stored data one user owns (GDPR art. 15).

        Sections and exemptions come from :mod:`lares.dsar`, the same inventory
        the erase guard checks. Only rows the subject **owns** are exported:
        erase also sweeps outbox rows that merely *reference* the subject, and
        handing those to the subject would leak another user's content, so they
        are named in ``exemptions`` instead of returned.
        """

        self._require_dsar_access(user_id)
        now = self.now()

        owned = [
            memory
            for memory in self.repo.list_memories(include_all=True)
            if memory.meta.get("user_id") == user_id
        ]
        memories = [memory.to_dict() for memory in owned]
        # #466: the data subject can see which memory scope each relic belongs
        # to before deciding what to forget. Every scope is present, including
        # zeros, so a missing key never reads as "unknown".
        scope_counts = {scope: 0 for scope in SCOPES}
        for memory in memories:
            scope = memory.get("scope")
            if scope in scope_counts:
                scope_counts[scope] += 1

        conversations = []
        for conversation in self.repo.list_conversations():
            if conversation.get("user_id") != user_id:
                continue
            conversations.append(
                {
                    **conversation,
                    "messages": self.repo.list_messages(conversation["id"]),
                }
            )

        relationships = []
        for character in self.repo.list_characters():
            relationship = self.repo.get_relationship(character["id"], user_id)
            if relationship is not None:
                events = self.repo.list_relationship_events(
                    character["id"], user_id)
                for event in events:
                    # #777: ``delta_json`` is the storage shape. Exporting it
                    # verbatim nests one JSON document inside another, so the
                    # subject has to decode twice to read one delta.
                    event["delta"] = json.loads(event.pop("delta_json"))
                relationship["events"] = events
                relationships.append(relationship)

        # Every capped section reports itself in ``truncated``: the section is
        # marked once the adapter returned the full cap, so a reader can never
        # mistake a cut window for "the subject has nothing more". The window is
        # measured **before** the ownership filter for ``moderation`` and
        # ``outbox``: filtering first would silently hide a subject whose rows
        # fell outside it (#149).
        cap = dsar.EXPORT_SECTION_CAP
        truncated = {
            "transactions": False,
            "moderation": False,
            "blocks": False,
            "events": False,
            "outbox": False,
            "proactive": False,
            "usage": False,
            "traces": False,
            "retrievals": False,
            "patterns": False,
            "approvals": False,
            "shares": False,
        }

        approvals = self.repo.list_memory_approvals(user_id=user_id, limit=cap)
        truncated["approvals"] = len(approvals) >= cap

        transactions = self.repo.list_transactions(user_id, tenant_id=None, limit=cap)
        truncated["transactions"] = len(transactions) >= cap

        block_rows = self.repo.list_blocks(user_id, limit=cap)
        truncated["blocks"] = len(block_rows) >= cap
        blocks = [row for row in block_rows if row.get("user_id") == user_id]

        moderation_rows = self.repo.list_moderation(cap, tenant_id=None)
        truncated["moderation"] = len(moderation_rows) >= cap
        moderation = [
            log for log in moderation_rows if log.get("reporter_id") == user_id
        ]

        # Events carry no user_id column: attribution is the same predicate
        # erase uses — a row is the subject's when it sits in one of the
        # subject's conversations **or** its payload names them as ``user_id``.
        # Asking once selects session-less ``billing.*`` rows too, and a row
        # that matches both sides still comes back exactly once (#151).
        events = self.repo.list_events(owner_id=user_id, limit=cap)
        truncated["events"] = len(events) >= cap

        # Ownership, not reference: only rows whose payload names the subject
        # as its user. Referential rows stay out (see ``exemptions``), and
        # delivered rows are named there too (#149).
        outbox_rows = self.repo.list_outbox_events(limit=cap, all_tenants=True)
        truncated["outbox"] = len(outbox_rows) >= cap
        outbox = [
            row
            for row in outbox_rows
            if (row.get("payload") or {}).get("user_id") == user_id
        ]

        subscription = self.repo.get_subscription(user_id, tenant_id=None)
        subscriptions = [subscription] if subscription else []

        proactive = []
        for character in self.repo.list_characters():
            rows = self.repo.list_proactive(character["id"], limit=cap)
            truncated["proactive"] = truncated["proactive"] or len(rows) >= cap
            proactive.extend(row for row in rows if row.get("user_id") == user_id)

        # #34 / P31a: the ledger row is written only from ``append_proactive``,
        # so every judgement in this section already has its event here. The
        # ledger contributes what the event cannot carry — the outcome and the
        # propensity the decision was logged with — by id, never a second row.
        outcomes = {
            str(row["id"]): row
            for row in self.repo.list_proactive_decisions(
                user_id, limit=dsar.EXPORT_SECTION_CAP
            )
        }
        for row in proactive:
            ledger_row = outcomes.get(str(row.get("id")))
            if ledger_row is not None:
                row["outcome"] = ledger_row.get("outcome")

        # Like moderation and outbox, the usage window is taken before the
        # owner filter so a cut window reports itself in ``truncated`` rather
        # than masquerading as an empty ledger (#149).
        usage_rows = self.repo.list_usage_records(limit=cap)
        truncated["usage"] = len(usage_rows) >= cap
        usage = [row for row in usage_rows if row.get("user_id") == user_id]

        # Traces are owned by the subject when they carry their user id or
        # belong to one of their conversations; referential rows stay out.
        conversation_ids = {row["id"] for row in conversations}
        trace_rows = self.repo.list_turn_traces(limit=cap)
        truncated["traces"] = len(trace_rows) >= cap
        traces = [
            row
            for row in trace_rows
            if row.get("user_id") == user_id
            or row.get("conversation_id") in conversation_ids
        ]

        retrieval_rows = self.repo.list_turn_retrievals(limit=cap)
        truncated["retrievals"] = len(retrieval_rows) >= cap
        retrievals = [
            row
            for row in retrieval_rows
            if row.get("user_id") == user_id
            or row.get("conversation_id") in conversation_ids
        ]

        pattern_rows = self.repo.list_memory_patterns(user_id=user_id, limit=cap)
        truncated["patterns"] = len(pattern_rows) >= cap
        patterns = pattern_rows

        # #464: grants are permissions, not content. The listing carries ids and
        # directions so the subject can see who may read what, and so a grant
        # that outlived its relic is visible as a dangling id rather than
        # silently missing. A grant the subject issued and a grant naming them
        # are both theirs to know about; anything else in the tenant is not.
        # ``list_shares`` is tenant-scoped and there is no cross-tenant walk, so
        # this section is scoped to the request's tenant and says so.
        tenant = current_tenant()
        owned_ids = {memory["id"] for memory in memories}
        hangs = []
        if tenant:
            hang_rows = self.repo.list_shares(tenant_id=tenant, include_revoked=False)
            truncated["shares"] = len(hang_rows) >= cap
            hangs = hang_rows
        shares = []
        for row in hangs[:cap]:
            issued = row.get("memory_id") in owned_ids
            named = (
                row.get("grantee_kind") == "user"
                and row.get("grantee_id") == user_id
            )
            if not (issued or named):
                continue
            shares.append(
                {
                    "memory_id": row.get("memory_id"),
                    "grantee_kind": row.get("grantee_kind"),
                    "grantee_id": row.get("grantee_id"),
                    "granted_by": row.get("granted_by"),
                    "granted_at": row.get("granted_at"),
                    "direction": "granted_to_subject" if named else "granted_by_subject",
                }
            )

        return {
            "generated_at": now,
            "user_id": user_id,
            "version": __version__,
            "memories": memories,
            "scope_counts": scope_counts,
            "conversations": conversations,
            "relationships": relationships,
            "transactions": transactions,
            "moderation": moderation,
            "blocks": blocks,
            "events": events,
            "outbox": outbox,
            "subscriptions": subscriptions,
            "proactive": proactive,
            "usage": usage,
            "traces": traces,
            "retrievals": retrievals,
            "patterns": patterns,
            "approvals": approvals,
            "shares": shares,
            "truncated": truncated,
            "exemptions": dsar.export_exemptions(),
        }

    def dsar_erase(
        self, user_id: str, scopes: Optional[Sequence[str]] = None
    ) -> Dict[str, Any]:
        """Hard-delete every piece of stored data about one user (GDPR art. 17).

        Tombstones are the normal delete; this is erasure. Surviving records:
        the ``dsar.erased`` marker (``user_id`` + counts) and operator-only
        ``auth.session.issued`` rows; neither carries message text.

        ``scopes`` narrows the erase to the named memory scopes (#466). The
        marker records the selection, so the audit trail answers *what* was
        erased, not merely that something was.
        """

        self._require_dsar_access(user_id)
        selected = dsar.normalise_scopes(scopes)
        payload: Dict[str, Any] = {"user_id": user_id}
        if selected is not None:
            payload["scopes"] = selected
        # A whole-subject erase deletes their conversations too; a scoped erase
        # is relic-level and leaves them (#466). Collect the ids first, because
        # the rows are gone by the time the erase returns, and keep the tenant
        # each one lived under: the replay window is keyed by ``(tenant, turn)``.
        erased_conversations: Dict[str, List[str]] = {}
        if selected is None:
            for conversation in self.repo.list_conversations():
                if conversation.get("user_id") != user_id:
                    continue
                tenant_id = str(conversation.get("tenant_id") or "default")
                erased_conversations.setdefault(tenant_id, []).append(
                    conversation["id"]
                )
        erased = self.repo.hard_delete_user_data(
            user_id,
            marker={
                "type": "dsar.erased",
                "payload": payload,
                "session_id": None,
                "created_at": self.now(),
            },
            scopes=selected,
        )
        for tenant_id, conversation_ids in erased_conversations.items():
            for hook in self.conversation_erase_hooks:
                hook(tenant_id, conversation_ids)
        return {"erased": erased}

    # ------------------------------------------------------------ relationships
    def _relationship(self, character_id: str, user_id: str) -> Dict[str, Any]:
        relationship = self.repo.get_relationship(character_id, user_id)
        if relationship is None:
            relationship = {
                "character_id": character_id,
                "user_id": user_id,
                "affinity": 0.0,
                "level": 0,
                "interactions": 0,
                "last_interaction_at": None,
            }
            self.repo.save_relationship(relationship)
        return relationship

    def _touch_relationship(
        self, character_id: str, user_id: str, now: float
    ) -> Dict[str, Any]:
        relationship = self._relationship(character_id, user_id)
        relationship["affinity"] = min(1.0, float(relationship["affinity"]) + 0.01)
        relationship["interactions"] = int(relationship["interactions"]) + 1
        relationship["level"] = min(5, int(relationship["affinity"] * 5))
        relationship["last_interaction_at"] = now
        # #777: mirror the timestamp into the column the migration added; the
        # two are distinct on purpose (``last_interaction_at`` is the clock of
        # the conversation, ``updated_at`` of the stored state).
        relationship["updated_at"] = now
        self.repo.save_relationship(relationship)
        return relationship

    def reset_relationship(
        self, character_id: str, user_id: str = "keeper", *,
        confirm: Any = "", reason: Any = "", actor: Any = "operator",
        now: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Reset a relationship to neutral after explicit confirmation (#29)."""

        from . import relationship_reset

        character = self._require_character(character_id)
        try:
            return relationship_reset.reset_relationship(
                self.repo, character_id, user_id, confirm=confirm,
                reason=reason, actor=actor,
                tenant_id=str(character.get("tenant_id") or current_tenant()),
                policy_version=self.policy_version,
                model_version=self.model_version,
                now=self.now() if now is None else now,
                trace_id=current_trace_id() or new_request_id())
        except relationship_reset.RelationshipResetError as error:
            raise ApiError(error.status, error.code, str(error)) from error

    def get_world_facts(self, world_id: str) -> Dict[str, Any]:
        """One world's facts for the caller's tenant (#30 P27d).

        The payload carries ``private`` and ``secret`` fact text, so this is an
        operator read and not a chat read: a session needs the ``admin`` role
        and a key needs the ``world:read`` scope (or ``admin``). ``get_world``
        is tenant-filtered and ``list_world_facts`` joins on the tenant, so a
        world in another tenant is a 404 rather than an empty list: an id
        cannot probe across tenants.
        """

        require_scope("world:read")
        if current_principal().get("mode") != "api_key":
            require_role("admin")
        tenant_id = current_tenant()
        world = self.repo.get_world(world_id, tenant_id=tenant_id)
        if world is None:
            raise ApiError(404, "world_not_found", "world not found")
        return {
            "world": {
                "id": world["id"],
                "name": world["name"],
                "tenant_id": world.get("tenant_id") or tenant_id,
            },
            "facts": [
                {
                    "id": row["id"],
                    "fact": row["fact"],
                    "visibility": row["visibility"],
                    "valid_from": row.get("valid_from"),
                    "valid_to": row.get("valid_to"),
                }
                for row in self.repo.list_world_facts(world_id, tenant_id=tenant_id)
            ],
        }

    def get_relationship(
        self,
        character_id: str,
        user_id: str = "keeper",
        *,
        limit: int = DEFAULT_EVENT_LIMIT,
    ) -> Dict[str, Any]:
        """Return stored state, decayed dimensions, and recent events (#29)."""

        self._require_character(character_id)
        return relationship_view(
            self.repo,
            character_id,
            user_id,
            now=self.now(),
            limit=limit,
        )

    def apply_relationship_event(
        self,
        character_id: str,
        user_id: str,
        event_type: str,
        source_turn: int,
        *,
        conversation_id: Optional[str] = None,
        now: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Apply one deterministic relationship transition and audit it (#29)."""
        self._require_character(character_id)
        if (isinstance(source_turn, bool) or not isinstance(source_turn, int)
                or source_turn < 0):
            raise ApiError(400, "bad_request", "source_turn must be a non-negative integer")
        if conversation_id is not None:
            conversation = self._require_conversation(conversation_id)
            if (conversation["character_id"] != character_id
                    or conversation.get("user_id") != user_id):
                raise ApiError(400, "bad_request", "conversation does not belong to this relationship")
        stamp = self.now() if now is None else float(now)
        try:
            transition, state = self.repo.apply_transition(
                character_id, user_id, event_type, source_turn,
                conversation_id=conversation_id, now=stamp,
            )
        except ValueError as error:
            raise ApiError(400, "bad_request", str(error))
        decision = DecisionRecord.build(
            tenant_id=current_tenant(), actor="system",
            action="relationship_transition", subject=character_id,
            inputs={"character_id": character_id, "user_id": user_id,
                    "type": event_type, "source_turn": source_turn,
                    "conversation_id": conversation_id},
            policy_version=RELATIONSHIP_POLICY_VERSION,
            model_version=self.model_version,
            scores=transition.decision_scores(), outcome=transition.reason,
            trace_id=current_trace_id() or new_request_id(), created_at=stamp,
        )
        decision_id = record_decision(self.repo, decision, session_id=conversation_id)
        return {
            "applied": transition.applied, "reason": transition.reason,
            "type": event_type, "delta": transition.delta,
            "multiplier": transition.multiplier, "state": state,
            "decision_id": decision_id or decision.decision_id,
        }

    def apply_dialogue_act(
        self,
        character_id: str,
        user_id: str,
        text: str,
        source_turn: int,
        *,
        conversation_id: Optional[str] = None,
        now: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Classify an explicit dialogue act and apply its transition (#29)."""
        self._require_character(character_id)
        if (isinstance(source_turn, bool) or not isinstance(source_turn, int)
                or source_turn < 0):
            raise ApiError(400, "bad_request", "source_turn must be a non-negative integer")
        if conversation_id is not None:
            conversation = self._require_conversation(conversation_id)
            if (conversation["character_id"] != character_id
                    or conversation.get("user_id") != user_id):
                raise ApiError(400, "bad_request", "conversation does not belong to this relationship")
        try:
            act = classify_dialogue_act(text)
        except ValueError as error:
            raise ApiError(400, "bad_request", str(error))
        stamp = self.now() if now is None else float(now)
        decision = DecisionRecord.build(
            tenant_id=current_tenant(), actor="system",
            action="relationship_dialogue_act", subject=character_id,
            inputs={"character_id": character_id, "user_id": user_id,
                    "source_turn": source_turn, "conversation_id": conversation_id,
                    "text": text},
            policy_version=DIALOGUE_ACT_POLICY_VERSION,
            model_version=self.model_version,
            scores={"priority": float(act.priority)} if act else {},
            outcome=act.name if act else "no_dialogue_act",
            trace_id=current_trace_id() or new_request_id(), created_at=stamp,
        )
        recorded = record_decision(self.repo, decision, session_id=conversation_id)
        classification_id = recorded or decision.decision_id
        if act is None:
            return {"act": None, "applied": False, "reason": "no_dialogue_act",
                    "type": None, "delta": {}, "multiplier": 0.0,
                    "state": self.repo.get_relationship(character_id, user_id),
                    "classification_decision_id": classification_id, "decision_id": None}
        result = self.apply_relationship_event(
            character_id, user_id, act.event_type, source_turn,
            conversation_id=conversation_id, now=stamp)
        result.update(act=act.name, classification_decision_id=classification_id)
        return result

    # -------------------------------------------------------------- proactivity
    def decide_proactive(
        self, payload: Dict[str, Any], *, now: Optional[float] = None
    ) -> Dict[str, Any]:
        now = self.now() if now is None else now
        parent = current_trace()
        active = current_collector()
        sampled = (
            parent.sampled
            if parent is not None
            else should_sample(self.trace_sample_rate)
        )
        trace = TraceCollector(
            self.repo,
            turn_id="proactive:" + uuid.uuid4().hex[:16],
            trace_id=current_trace_id() or new_trace_id(),
            tenant_id=current_tenant(),
            user_id=str(payload.get("user_id") or "") or None,
            conversation_id=None,
            turn=0,
            parent_span_id=(
                active.current_span_id()
                if active is not None
                else (parent.span_id if parent is not None else None)
            ),
            metrics=self.metrics,
            enabled=self.trace_enabled,
            clock=self.now,
            root_name="proactive.decide",
            exporter=self.trace_exporter,
            sampled=sampled,
        )
        trace.set(
            {
                "tenant_id": current_tenant(),
                "candidates": len(payload.get("candidates") or []),
            }
        )
        with capture_trace(trace):
            try:
                result = self._decide_proactive_body(payload, now)
            except BaseException:
                trace.status = "error"
                raise
            finally:
                trace.finish()
        return result

    def _decide_proactive_body(
        self, payload: Dict[str, Any], now: float
    ) -> Dict[str, Any]:
        raw_candidates = payload.get("candidates") or []
        if not isinstance(raw_candidates, list) or len(raw_candidates) > 100:
            raise ApiError(
                400,
                "bad_request",
                "candidates must be a list of at most 100 items",
            )

        def number(raw: Dict[str, Any], key: str, default: float) -> float:
            value = raw.get(key, default)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ApiError(400, "bad_request", f"{key} must be a number")
            return float(value)

        candidates = []
        for raw in raw_candidates:
            if not isinstance(raw, dict):
                raise ApiError(400, "bad_request", "candidate items must be objects")
            copy = raw.get("copy")
            if copy is not None and not isinstance(copy, str):
                raise ApiError(400, "bad_request", "copy must be a string")
            candidates.append(
                Candidate(
                    kind=str(raw.get("kind") or "check_in")[:40],
                    relationship_gain=number(raw, "relationship_gain", 0.0),
                    event_value=number(raw, "event_value", 0.0),
                    interruption_cost=number(raw, "interruption_cost", 0.0),
                    cost=number(raw, "cost", 0.0),
                    scheduled_at=number(raw, "scheduled_at", now),
                    copy=(copy or "")[:MAX_TEXT],
                )
            )

        state = payload.get("state") or {}
        if not isinstance(state, dict):
            raise ApiError(400, "bad_request", "state must be an object")
        quiet = state.get("quiet") or [22, 8]
        if not isinstance(quiet, list) or len(quiet) != 2:
            raise ApiError(400, "bad_request", "quiet must be [start_hour, end_hour]")
        try:
            quiet_hours = effective_quiet(self.policy, (int(quiet[0]), int(quiet[1])))
            max_per_day = int(state.get("max_per_day", 2))
            sent_today = int(state.get("sent_today", 0))
            min_gap = float(state.get("min_gap", 4 * 3600))
            last_sent_at = state.get("last_sent_at")
            if last_sent_at is not None:
                last_sent_at = float(last_sent_at)
            tz_offset = float(state.get("tz_offset_hours", 0.0))
            threshold = float(state.get("threshold", 0.0))
        except (TypeError, ValueError):
            raise ApiError(400, "bad_request", "state contains invalid numbers")

        character_id = payload.get("character_id")
        user_id = payload.get("user_id")
        if character_id and current_principal():
            self._require_character(str(character_id))
        relationship = None
        if (isinstance(character_id, str) and character_id
                and isinstance(user_id, str) and user_id):
            # The relationship read is user-scoped: naming another subject is
            # a read admission decision, not a free lookup (#803 review B1).
            if current_principal():
                self._admission_subject(user_id)
            decayed = self.repo.decayed_relationship(character_id, user_id, now)
            relationship = {
                "trust": round(float(decayed["trust"]), 6),
                "tension": round(float(decayed["tension"]), 6),
            }
            for candidate in candidates:
                candidate.trust = relationship["trust"]
                candidate.tension = relationship["tension"]
        threshold = relationship_threshold(
            threshold,
            trust=relationship["trust"] if relationship else 0.0,
            tension=relationship["tension"] if relationship else 0.0,
        )

        # The base policy already drops opt-outs, mute/snooze, quiet hours and
        # an explicit sent_today. Restraint is the second gate: it reads the
        # sends already stored for this user and records every verdict, so a
        # daily/type cap is auditable rather than assumed.
        # The base selector ranks and applies opt-out/mute/quiet/gap/floor; it
        # is not the cap. Restraint owns the cap so a batch and the stored
        # ledger are judged against one working count.
        base = decide_candidates(
            candidates,
            now,
            max_per_day=max(1, sent_today + len(candidates)),
            sent_today=0,
            min_gap=min_gap,
            last_sent_at=last_sent_at,
            quiet=quiet_hours,
            tz_offset_hours=tz_offset,
            opt_in=bool(state.get("opt_in", True)),
            threshold=threshold,
        )
        base_selected = [
            decision.candidate
            for decision in base
            if decision.reason == "selected" and decision.candidate is not None
        ]
        type_caps = state.get("type_caps") or {}
        if not isinstance(type_caps, dict):
            raise ApiError(400, "bad_request", "type_caps must be an object")
        try:
            type_caps = {str(kind): int(cap) for kind, cap in type_caps.items()}
        except (TypeError, ValueError):
            raise ApiError(400, "bad_request", "type_caps values must be integers")
        policy = RestraintPolicy(
            daily_cap=max_per_day,
            type_caps=type_caps,
            utility_floor=threshold,
            quiet=quiet_hours,
            tz_offset_hours=tz_offset,
        )
        day_start, day_end = restraint_day_bounds(now, tz_offset)
        ledger = [
            LedgerEntry("__prior__", now) for _ in range(max(0, sent_today))
        ]
        prior_rows = []
        if user_id:
            # Ask the user-scoped table directly. Walking conversations made a
            # deleted conversation silently reset the cap even while its stored
            # send still counted.
            prior_rows = self.repo.list_proactive_for_user(
                user_id, since=day_start, until=day_end, limit=1000
            )
        ledger.extend(
            restraint_entries(prior_rows, since=day_start, until=day_end)
        )
        verdicts = restraint_evaluate(base_selected, ledger, policy, now)
        selected = [
            verdict.candidate for verdict in verdicts if verdict.outcome == "sent"
        ]
        outcomes = []
        for decision in base:
            if decision.reason == "selected":
                continue
            reason = decision.reason
            if reason == "threshold":
                reason = "utility_below_floor"
            elif reason == "budget":
                reason = "daily_cap"
            outcomes.append(
                {
                    "kind": decision.candidate_kind,
                    "utility": decision.utility,
                    "outcome": "suppressed",
                    "reason": reason,
                }
            )
        outcomes.extend(verdict.as_record() for verdict in verdicts)

        result = {
            "selected": [asdict(candidate) for candidate in selected],
            "utilities": [
                {
                    "kind": candidate.kind,
                    "utility": candidate_utility(candidate),
                    "relationship": relationship_utility(candidate),
                }
                for candidate in candidates
            ],
            "restraint": outcomes,
            "guard": [
                {
                    "kind": candidate.kind,
                    # The rule set is versioned so a decision can be cited
                    # against the policy that produced it (#628).
                    "policy_version": DEPENDENCY_POLICY_VERSION,
                    "violations": [
                        asdict(violation)
                        for violation in review_dependency(candidate.copy).violations
                    ],
                }
                for candidate in candidates
                if candidate.copy
            ],
        }
        collector = current_collector()
        if collector is not None:
            collector.set(
                {
                    "selected": [candidate.kind for candidate in selected],
                    "threshold": threshold,
                    "max_per_day": max_per_day,
                    "sent_today": sent_today,
                    "min_gap": min_gap,
                    "opt_in": bool(state.get("opt_in", True)),
                    "quiet": [quiet_hours[0], quiet_hours[1]],
                    "relationship_trust": relationship["trust"] if relationship else 0.0,
                    "relationship_tension": relationship["tension"] if relationship else 0.0,
                }
            )
        result["threshold"] = threshold
        if relationship is not None:
            result["relationship"] = relationship

        # P34a: a selected send is composed from one relic the caller already
        # has, and the plan is recorded with the decision so the row explains
        # the text, the ids it came from, and why this candidate won. The
        # planner is pure; it makes no model call, and an empty or exhausted
        # candidate set records `no_send` instead of inventing content.
        planned = None
        if selected and character_id:
            # `list_proactive` returns newest first. The rows this service
            # writes are `kind="decision"` and carry the plan under `payload`;
            # a row records an emitted message exactly when its reason is
            # `sent`. Reading those rows (rather than a `send` kind no code
            # path creates) is what makes the novelty budget span turns,
            # including scheduler ticks that pass no `recent_messages`.
            stored = self.repo.list_proactive(str(character_id), 100)
            emitted = [
                row
                for row in stored
                if row.get("kind") == "decision"
                and (row.get("payload") or {}).get("reason_code") == "sent"
            ]
            recent_sends = emitted
            if payload.get("recent_messages") is not None:
                recent_messages = payload.get("recent_messages") or []
                if not isinstance(recent_messages, list):
                    recent_messages = []
            else:
                # Chronological order: the planner compares the newest
                # `novelty_window` entries at the tail of the sequence.
                recent_messages = [
                    {"text": (row.get("payload") or {}).get("text") or ""}
                    for row in reversed(emitted)
                    if (row.get("payload") or {}).get("text")
                ]
            planned = plan_proactive(
                {
                    "selected": [asdict(candidate) for candidate in selected],
                    "recent_sends": recent_sends,
                },
                self.repo.list_memories(str(character_id)),
                recent_messages,
                str(payload.get("channel") or "inbox"),
                now=now,
            )
            result["planned"] = asdict(planned)

        if character_id and user_id:
            recorded = {
                "candidates": len(candidates),
                "restraint_outcomes": outcomes,
                # The daily and per-type caps read this back tomorrow; without
                # it a row is only countable by day, not by kind.
                "kind": selected[0].kind if len(selected) == 1 else "",
            }
            if planned is not None:
                recorded.update(
                    {
                        "text": planned.text,
                        "memory_ids": list(planned.memory_ids),
                        "reason_code": planned.reason_code,
                        "format": planned.format,
                        "subject": planned.subject,
                    }
                )
            self.repo.append_proactive(
                {
                    "id": "pro_" + uuid.uuid4().hex[:16],
                    "character_id": character_id,
                    "user_id": user_id,
                    "kind": "decision",
                    "payload": recorded,
                    "decision": result,
                    "created_at": now,
                }
            )
        return result

    def list_proactive(self, character_id: str, limit: int = 50) -> List[Dict[str, Any]]:
        self._require_character(character_id)
        return self.repo.list_proactive(character_id, limit)

    # -------------------------------------------------------------------- auth
    # Session issuance is an authorization boundary, not a public login form.
    # A caller must already be authenticated by a static operator token, a
    # signed session, or an OIDC verifier. The issued token can only preserve or
    # narrow the caller's authority: members stay in their own tenant, cannot
    # mint another user's identity, and cannot escalate to admin.
    _SESSION_ISSUER_MODES = frozenset({"static", "session", "oidc"})
    _SESSION_PRIVILEGED_MODES = frozenset({"static"})

    def create_session(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        if not self.auth_secret:
            raise ApiError(400, "auth_not_configured", "session auth is not configured")

        principal = current_principal()
        mode = str(principal.get("mode") or "")
        actor = str(principal.get("sub") or "")
        actor_tenant = str(principal.get("tenant_id") or "default")
        actor_roles = [
            str(role)
            for role in (principal.get("roles") or [])
            if isinstance(role, str)
        ]
        if mode not in self._SESSION_ISSUER_MODES or not actor:
            raise ApiError(
                401,
                "authentication_required",
                "an authenticated principal is required to issue a session",
            )

        user_id = require_str(payload, "user_id", max_length=MAX_USER_ID)
        ttl = require_int(
            payload, "ttl", minimum=60, maximum=30 * 86400, default=24 * 3600
        )
        tenant_id = optional_str(payload, "tenant_id", max_length=64) or actor_tenant
        raw_roles = payload.get("roles") or ["member"]
        if isinstance(raw_roles, str):
            raw_roles = [raw_roles]
        if not isinstance(raw_roles, list) or not raw_roles or len(raw_roles) > 5:
            raise ApiError(
                400, "bad_request", "roles must be a non-empty list of at most 5"
            )
        roles = []
        for role in raw_roles:
            if not isinstance(role, str):
                raise ApiError(400, "bad_request", "roles must be strings")
            roles.append(ensure_allowed(role, ROLES, "role"))

        privileged = mode in self._SESSION_PRIVILEGED_MODES or "admin" in actor_roles
        cross_tenant = tenant_id != actor_tenant
        cross_user = user_id != actor
        if cross_tenant and not privileged:
            raise ApiError(
                403,
                "forbidden",
                "tenant_id must match the authenticated tenant",
            )
        if cross_user and not privileged:
            raise ApiError(
                403,
                "forbidden",
                "user_id must match the authenticated subject",
            )
        if not privileged and not set(roles).issubset(set(actor_roles)):
            raise ApiError(
                403,
                "forbidden",
                "roles must be a subset of the authenticated principal's roles",
            )

        token, expires_at = sign_session(
            user_id,
            self.auth_secret,
            ttl=ttl,
            tenant_id=tenant_id,
            roles=roles,
        )
        if privileged:
            # Cross-tenant issuance is explicit operator behaviour, never
            # silent; ``subject_user_id`` avoids the DSAR erase payload key
            # (#89 keeps these audit rows after an erase).
            self._append_event(
                "auth.session.issued",
                {
                    "actor_sub": principal.get("sub"),
                    "actor_mode": mode,
                    "actor_roles": list(actor_roles),
                    "subject_user_id": user_id,
                    "target_tenant": tenant_id,
                    "roles": list(roles),
                },
            )
        return {
            "token": token,
            "token_type": "Bearer",
            "user_id": user_id,
            "tenant_id": tenant_id,
            "roles": roles,
            "expires_at": expires_at,
        }

    # ------------------------------------------------------------------ billing
    def create_subscription(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        user_id = require_str(payload, "user_id", max_length=MAX_USER_ID)
        plan = ensure_allowed(
            require_str(payload, "plan", max_length=20), PLANS, "plan"
        )
        now = self.now()
        days = require_int(
            payload, "duration_days", minimum=1, maximum=3650, default=30
        )
        tenant_id = current_tenant()
        subscription = {
            "tenant_id": tenant_id,
            "user_id": user_id,
            "plan": plan,
            "status": "active" if plan != "free" else "free",
            "expires_at": None if plan == "free" else now + days * 86400,
            "updated_at": now,
        }
        self.repo.save_subscription(subscription)

        transaction = {
            "tenant_id": tenant_id,
            "user_id": user_id,
            "sku": f"plan.{plan}",
            "amount": PLANS[plan],
            "currency": "USD",
            "provider": optional_str(payload, "provider", max_length=40)
            or "internal",
            "status": "succeeded",
            "created_at": now,
        }
        self.repo.append_transaction(transaction)
        self._append_event(
            "billing.subscribed", {"user_id": user_id, "plan": plan}
        )
        return {"subscription": subscription, "transaction": transaction}

    def buy_coins(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        user_id = require_str(payload, "user_id", max_length=MAX_USER_ID)
        amount = require_number(payload, "amount", minimum=0.01, maximum=10000)
        sku = optional_str(payload, "sku", max_length=80) or "coins"
        currency = (optional_str(payload, "currency", max_length=3) or "USD").upper()
        provider = optional_str(payload, "provider", max_length=40) or "internal"

        transaction = {
            "tenant_id": current_tenant(),
            "user_id": user_id,
            "sku": sku,
            "amount": amount,
            "currency": currency,
            "provider": provider,
            "status": "succeeded",
            "created_at": self.now(),
        }
        self.repo.append_transaction(transaction)
        self._append_event(
            "billing.coins", {"user_id": user_id, "amount": amount}
        )
        return {"transaction": transaction}

    def get_billing(self, user_id: str) -> Dict[str, Any]:
        tenant_id = current_tenant()
        subscription = self.repo.get_subscription(
            user_id, tenant_id=tenant_id
        ) or {
            "tenant_id": tenant_id,
            "user_id": user_id,
            "plan": "free",
            "status": "free",
            "expires_at": None,
            "updated_at": None,
        }
        return {
            "subscription": subscription,
            "transactions": self.repo.list_transactions(
                user_id, tenant_id=tenant_id, limit=50
            ),
        }

    def handle_payment_webhook(
        self,
        provider: str,
        raw_body: bytes,
        headers: Dict[str, str],
        *,
        now: Optional[float] = None,
    ) -> Tuple[int, Dict[str, Any]]:
        if provider != "stripe":
            raise ApiError(404, "not_found", "unknown webhook provider")
        if not self.stripe_webhook_secret:
            raise ApiError(
                400,
                "webhook_not_configured",
                "Stripe webhook secret is not configured",
            )
        header = (
            headers.get("Stripe-Signature")
            or headers.get("stripe-signature")
            or ""
        )
        event = verify_stripe_signature(
            raw_body,
            header,
            self.stripe_webhook_secret,
            tolerance=self.webhook_tolerance,
            now=now,
        )
        with self.repo.transaction():
            result = handle_stripe_event(event, self.repo, now=now)
            self._append_event(
                "billing.webhook",
                {
                    "provider": "stripe",
                    "event_id": result.get("event_id"),
                    "type": result.get("type"),
                    "duplicate": result.get("duplicate", False),
                },
                _in_transaction=True,
            )
        return 200, result

    # --------------------------------------------------------------- moderation
    def report(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        content_type = ensure_allowed(
            require_str(payload, "content_type", max_length=30),
            {"message", "user", "character", "profile"},
            "content_type",
        )
        raw_labels = payload.get("labels") or []
        if not isinstance(raw_labels, list) or len(raw_labels) > 20:
            raise ApiError(
                400, "bad_request", "labels must be a list of at most 20 items"
            )
        labels = [str(label)[:100] for label in raw_labels]
        log = {
            "id": "mod_" + uuid.uuid4().hex[:16],
            "tenant_id": current_tenant(),
            "content_type": content_type,
            "content_id": optional_str(payload, "content_id", max_length=200),
            "action": "report",
            "labels": labels,
            "reporter_id": optional_str(
                payload, "reporter_id", max_length=MAX_USER_ID
            ),
            "reason": optional_str(payload, "reason", max_length=MAX_REASON),
            "created_at": self.now(),
        }
        self._record_moderation(log)
        return {"id": log["id"], "status": "received"}

    def block(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        user_id = require_str(payload, "user_id", max_length=MAX_USER_ID)
        target_id = require_str(payload, "target_id", max_length=MAX_USER_ID)
        tenant_id = current_tenant()
        with self.repo.transaction():
            self.repo.add_block(user_id, target_id, tenant_id=tenant_id)
            self._write_moderation(
                {
                    "tenant_id": tenant_id,
                    "content_type": "user",
                    "content_id": target_id,
                    "action": "block",
                    "labels": [],
                    "reporter_id": user_id,
                    "reason": optional_str(payload, "reason", max_length=MAX_REASON),
                    "created_at": self.now(),
                }
            )
        return {"blocked": True, "user_id": user_id, "target_id": target_id}

    def list_moderation(self, limit: int = 100) -> List[Dict[str, Any]]:
        return self.repo.list_moderation(limit, tenant_id=current_tenant())

    # ------------------------------------------------------------------- events
    def list_events(
        self,
        session_id: Optional[str] = None,
        limit: int = 100,
        event_type: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        return self.repo.list_events(session_id, limit, event_type=event_type)

    # ------------------------------------------------------------------ media
    def media_policy(self) -> MediaPolicy:
        if self._media_policy is None:
            self._media_policy = MediaPolicy.from_env()
        return self._media_policy

    @staticmethod
    def _media_refused(error: MediaRefused) -> ApiError:
        status = {
            "unsupported_mime": 415,
            "empty_asset": 422,
            "too_large": 413,
            "invalid_policy": 500,
        }.get(error.code, 422)
        return ApiError(status, error.code, str(error))

    @staticmethod
    def _decode_media(body: Mapping[str, Any]) -> bytes:
        encoded = body.get("content_base64")
        if not isinstance(encoded, str):
            raise BadRequest("content_base64 is required")
        try:
            return base64.b64decode(encoded, validate=True)
        except (binascii.Error, ValueError):
            raise BadRequest("content_base64 is not valid base64")

    @staticmethod
    def _deduplicated_media(
        asset: Mapping[str, Any], digest: str
    ) -> Dict[str, Any]:
        """The answer for bytes the tenant already stored.

        Both the pre-check and the adapter's digest conflict answer with this
        shape, so a client that retried during the concurrent window sees the
        same body as one that arrived a moment later.
        """

        return {
            "asset_id": asset["id"],
            "state": asset["state"],
            "sha256": digest,
            "mime": asset["mime"],
            "size": asset["size"],
            "deduplicated": True,
        }

    def upload_media(self, body: Mapping[str, Any]) -> Dict[str, Any]:
        """Store bytes in quarantine and queue a scan; never serve them yet."""

        require_scope("media:write")
        if self.at_rest_mode == AT_REST_SEAL:
            # ``media_assets.content`` has no seam wrapper, so a sealed
            # deployment would persist the upload in clear while
            # ``crypto check`` reported every payload surface sealed. Refusing
            # is the honest answer until that column is sealed.
            raise ApiError(
                503,
                "media_sealing_unavailable",
                "media uploads are refused while LARES_AT_REST=seal: "
                "media_assets.content is not sealed yet",
            )
        tenant = current_tenant()
        user_id = str(current_principal().get("sub") or "")
        data = self._decode_media(body)
        policy = self.media_policy()
        try:
            mime = policy.check_upload(str(body.get("mime") or ""), len(data))
        except MediaRefused as error:
            raise self._media_refused(error)
        digest = content_digest(data)
        existing = self.repo.find_media_asset(tenant, digest)
        if existing is not None:
            return self._deduplicated_media(existing, digest)
        now = self.now()
        asset_id = "asset_" + uuid.uuid4().hex
        asset = {
            "id": asset_id,
            "tenant_id": tenant,
            "user_id": user_id,
            "sha256": digest,
            "mime": mime,
            "size": len(data),
            "state": QUARANTINED,
            "scan_labels": [],
            "decision": UNKNOWN,
            "decision_reason": "scan pending",
            "content": data,
            "created_at": now,
            "decided_at": None,
            "retention_until": retention_deadline(now, policy),
        }
        try:
            self.repo.save_media_asset(asset)
        except ValueError:
            # Two uploads of the same bytes can both miss the read above. The
            # adapter's per-tenant digest uniqueness is the real gate, so the
            # loser answers the row the winner stored instead of a 500.
            existing = self.repo.find_media_asset(tenant, digest)
            if existing is None:
                raise ApiError(
                    409,
                    "media_conflict",
                    "an asset with this digest was created and removed "
                    "while the upload was being stored",
                )
            return self._deduplicated_media(existing, digest)
        job = self.repo.enqueue_job(
            {
                "type": "media_scan",
                "tenant_id": tenant,
                "payload": {"asset_id": asset_id},
            }
        )
        self._append_event(
            "media.uploaded",
            {
                "asset_id": asset_id,
                "tenant_id": tenant,
                "sha256": digest,
                "mime": mime,
                "size": len(data),
                "decision_id": job["id"],
            },
        )
        return {
            "asset_id": asset_id,
            "state": QUARANTINED,
            "sha256": digest,
            "mime": mime,
            "size": len(data),
            "job_id": job["id"],
            "deduplicated": False,
        }

    def get_media(self, asset_id: str) -> Dict[str, Any]:
        """Return bytes only for an approved asset; quarantine is a 409."""

        require_scope("media:read")
        asset = self.repo.get_media_asset(asset_id, current_tenant())
        if asset is None:
            raise NotFound("media asset not found")
        if not can_serve(asset["state"]):
            raise ApiError(
                409,
                "media_not_ready",
                "asset is %s; bytes are served only after approval" % asset["state"],
                extra={"state": asset["state"]},
            )
        return {
            "asset_id": asset["id"],
            "state": asset["state"],
            "mime": asset["mime"],
            "size": asset["size"],
            "sha256": asset["sha256"],
            "created_at": asset["created_at"],
            "decided_at": asset["decided_at"],
            "content_base64": base64.b64encode(asset["content"]).decode("ascii"),
        }

    def scan_media_asset(self, asset_id: str, tenant_id: str) -> Dict[str, Any]:
        """Run the scanner port once and persist its verdict."""

        asset = self.repo.get_media_asset(asset_id, tenant_id)
        if asset is None:
            return {"asset_id": asset_id, "skipped": "asset not found"}
        outcome = scan_asset(self.media_scanner, asset["content"], asset["mime"])
        state = state_after_scan(outcome)
        decision_id = "scan_" + uuid.uuid4().hex
        updated = self.repo.transition_media_asset(
            asset_id,
            tenant_id,
            (QUARANTINED,),
            {
                "state": state,
                "scan_labels": list(outcome.labels),
                "decision": outcome.decision,
                "decision_reason": outcome.reason,
                "decided_at": self.now(),
            },
        )
        if updated is None:
            # A reviewer (or an earlier scan attempt) already moved the asset.
            # Overwriting it would erase a human decision with a late verdict.
            return {"asset_id": asset_id, "skipped": "state changed during scan"}
        self._append_event(
            "media.scanned",
            {
                "asset_id": asset_id,
                "tenant_id": tenant_id,
                "state": state,
                "decision": outcome.decision,
                "decision_id": decision_id,
                "labels": list(outcome.labels),
                "scores": dict(outcome.scores),
                "sha256": asset["sha256"],
            },
        )
        return {"asset_id": asset_id, "state": state, "decision_id": decision_id}

    def list_media_reviews(self, query: Mapping[str, Any]) -> Dict[str, Any]:
        require_scope("media:review")
        self._require_reviewer()
        queue = str((query.get("queue") or ["media"])[0])
        if queue not in REVIEW_QUEUES:
            raise BadRequest("unknown review queue %r" % queue)
        try:
            limit = min(100, max(1, int((query.get("limit") or ["50"])[0])))
        except (TypeError, ValueError):
            raise BadRequest("limit must be an integer")
        wanted = str((query.get("state") or [QUARANTINED])[0])
        if wanted not in (QUARANTINED, REJECTED):
            raise BadRequest("the queue lists quarantined or rejected assets")
        assets = self.repo.list_media_assets(current_tenant(), wanted)[:limit]
        return {
            "queue": queue,
            "state": wanted,
            "assets": [
                {
                    "asset_id": row["id"],
                    "sha256": row["sha256"],
                    "mime": row["mime"],
                    "size": row["size"],
                    "state": row["state"],
                    "scan_labels": row["scan_labels"],
                    "decision_reason": row["decision_reason"],
                    "created_at": row["created_at"],
                }
                for row in assets
            ],
        }

    def review_media(self, asset_id: str, body: Mapping[str, Any]) -> Dict[str, Any]:
        require_scope("media:review")
        self._require_reviewer()
        tenant = current_tenant()
        asset = self.repo.get_media_asset(asset_id, tenant)
        if asset is None:
            raise NotFound("media asset not found")
        note = str(body.get("note") or "")[:2000]
        try:
            state = state_after_review(asset["state"], str(body.get("decision") or ""))
        except MediaRefused as error:
            if error.code == "invalid_state":
                raise Conflict(str(error))
            raise BadRequest(str(error))
        decision_id = "dec_" + uuid.uuid4().hex
        review_id = "review_" + uuid.uuid4().hex
        now = self.now()
        # The read above chose the transition; the store performs it. Of two
        # reviewers who both read a quarantined asset only one moves it, and
        # the loser gets ``None`` -- and therefore no review row -- instead of
        # overwriting the winner's decision with a second, contradictory line.
        claimed = self.repo.claim_media_asset(
            asset_id,
            tenant,
            # Pin the transition to the state this request actually read. A
            # union of the reviewable states would let a rejection (which can
            # leave the asset rejected) satisfy the claim for a second reviewer
            # who read ``quarantined``, and their approval would land on top.
            from_states=(str(asset["state"]),),
            to_state=state,
            decision=state,
            decision_reason=note or "reviewed",
            decided_at=now,
        )
        if claimed is None:
            current = self.repo.get_media_asset(asset_id, tenant)
            if current is None:
                raise NotFound("media asset not found")
            raise Conflict(
                "asset in state %r cannot be reviewed" % current["state"]
            )
        asset = claimed
        self.repo.save_media_review(
            {
                "id": review_id,
                "tenant_id": tenant,
                "asset_id": asset_id,
                "queue": "media",
                "state": state,
                "reviewer": str(current_principal().get("sub") or ""),
                "decision": state,
                "note": note,
                "decision_id": decision_id,
                "created_at": now,
                "decided_at": now,
            }
        )
        self._append_event(
            "media.reviewed",
            {
                "asset_id": asset_id,
                "tenant_id": tenant,
                "decision": state,
                "state": state,
                "reviewer": str(current_principal().get("sub") or ""),
                "note": note,
                "decision_id": decision_id,
                "review_id": review_id,
                "sha256": asset["sha256"],
            },
        )
        return {
            "asset_id": asset_id,
            "state": state,
            "decision": state,
            "decision_id": decision_id,
            "review_id": review_id,
        }

    @staticmethod
    def _require_reviewer() -> None:
        roles = current_roles()
        if "reviewer" not in roles and "admin" not in roles:
            raise Forbidden("role 'reviewer' is required")

    def _append_audit(
        self,
        event_type: str,
        actor: str,
        payload: Dict[str, Any],
        *,
        tenant_id: Optional[str] = None,
        created_at: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Append one ledger row; the store allocates ``seq`` and the hash."""

        return self.repo.append_audit(
            {
                "tenant_id": tenant_id or current_tenant(),
                "event_type": event_type,
                "actor": actor or "system",
                "payload": payload,
                "created_at": created_at,
            }
        )

    def _audit_event(self, stored: Dict[str, Any]) -> None:
        """Chain an already-stored event when its type is audited (#47).

        The projection is an allowlist: a new payload field is not exported to
        the ledger until it is named here, so message text cannot leak in by
        accident.
        """

        event_type = str(stored.get("type") or "")
        if event_type not in AUDITED_EVENT_TYPES:
            return
        payload = stored.get("payload") or {}
        self._append_audit(
            event_type,
            ledger_token(str(payload.get("provider") or "system")),
            {
                "record_id": ledger_token_or_none(stored.get("id")),
                "event_id": ledger_token_or_none(payload.get("event_id")),
                "type": ledger_token_or_none(payload.get("type")),
                "duplicate": bool(payload.get("duplicate")),
            },
            created_at=stored.get("created_at"),
        )

    def _record_moderation(self, log: Dict[str, Any]) -> Dict[str, Any]:
        """Store a moderation decision and its ledger row in one transaction."""

        with self.repo.transaction():
            return self._write_moderation(log)

    def _write_moderation(self, log: Dict[str, Any]) -> Dict[str, Any]:
        """Store a moderation decision and chain its id-and-labels projection.

        Every moderation caller goes through here, so report, block, output
        screening and self-harm support all leave the same evidence shape. The
        free-text ``reason`` stays in ``moderation_logs`` and never enters the
        ledger. The ledger projection keeps only identifier-shaped tokens:
        caller prose (a display name, an email address or URL in a label, a
        free-text content id) is stored as a ``sha256:`` digest, while the raw
        value remains in the erasable moderation row (#47 R3 F1/F2/F3).
        """

        value = dict(log)
        value.setdefault("id", "mod_" + uuid.uuid4().hex[:16])
        value.setdefault("tenant_id", current_tenant())
        value.setdefault("created_at", self.now())
        self.repo.append_moderation(value)
        self._append_audit(
            "moderation.decision",
            ledger_token(str(value.get("reporter_id") or "system")),
            {
                "moderation_id": ledger_token(value["id"]),
                "action": ledger_token_or_none(value.get("action")),
                "content_type": ledger_token_or_none(value.get("content_type")),
                "content_id": ledger_token_or_none(value.get("content_id")),
                "labels": [
                    ledger_token(label) for label in value.get("labels") or []
                ],
            },
            tenant_id=value["tenant_id"],
            created_at=value["created_at"],
        )
        return value

    def _append_event(
        self,
        event_type: str,
        payload: Dict[str, Any],
        *,
        session_id: Optional[str] = None,
        _in_transaction: bool = False,
    ) -> Dict[str, Any]:
        """Append the audit event and route its webhook fan-out exactly once.

        Inside a turn trace (P01b-2b) the audit row and a pointer-only outbox
        row commit in one repository transaction: the pointer names the event
        id and the turn's subject, never the event payload, so no message text
        reaches the outbox. The dispatcher later re-reads the event and reuses
        ``enqueue_event_deliveries``. An event emitted outside a turn -- or
        when tracing is disabled, because then no ``turn_traces`` row can make
        it traceable -- keeps the direct fan-out it always had, so every event
        has exactly one active delivery path.

        #67: ``webhooks.delivery`` is resolved once, before either path commits,
        so an operator who turns the switch off writes *no* delivery pointer and
        turning it back on cannot replay the gap. The audit row is never gated.
        """

        created_at = self.now()
        delivery_on = self.feature_flag("webhooks.delivery")
        collector = current_collector()
        user_id = (
            str(getattr(collector, "user_id", "") or "")
            if collector is not None
            else ""
        )
        record = {
            "type": event_type,
            "payload": payload,
            "session_id": session_id,
            "created_at": created_at,
        }
        if collector is None or not collector.enabled or not user_id:
            stored = self.repo.append_event(record)
            self._audit_event(stored)
            # #67: the flag stops deliveries, never the audit row. A subscriber
            # that is down must not be able to make the system forget what
            # happened, and turning the flag back on must not replay the gap.
            if delivery_on:
                enqueue_event_deliveries(
                    self.repo,
                    stored,
                    tenant_id=current_tenant(),
                    now=created_at,
                )
            return stored
        tenant_id = current_tenant()

        def write_traced() -> Dict[str, Any]:
            stored = self.repo.append_event(record)
            # #67: a traced event takes the outbox path, so the switch has to be
            # consulted here too -- resolving it before the transaction is what
            # makes "off" mean "no pointer written", rather than "pointer
            # written and delivered anyway" (which is what shipped first).
            if delivery_on:
                self.repo.append_outbox_event(
                    {
                        "type": OUTBOX_WEBHOOK_DELIVERY,
                        "tenant_id": tenant_id,
                        "trace_id": collector.trace_id,
                        "causation_id": stored["id"],
                        "occurred_at": created_at,
                        "payload": {"event_id": stored["id"], "user_id": user_id},
                    }
                )
            # #47 R3 F3: the ledger row joins the event/outbox transaction so a
            # failed append cannot leave a stored event with no evidence.
            self._audit_event(stored)
            return stored

        if _in_transaction:
            return write_traced()
        with self.repo.transaction():
            return write_traced()

    # -------------------------------------------------------------------- meta
    def _overload_error(
        self, overloaded: Overloaded, *, compat: bool = False
    ) -> ApiError:
        """The 429 in the documented envelope, in whichever shape the route speaks.

        ``docs/API.md`` promises ``{"error": {"code", "message"}}`` on every
        error; the OpenAI-compatible route additionally carries
        ``type``/``param`` because that is what an SDK client reads. The retry
        advice rides inside the envelope so the body and the ``Retry-After``
        header come from one number.
        """

        extra: Dict[str, Any] = {
            "reason": overloaded.reason,
            "retry_after": overloaded.retry_after,
        }
        if compat:
            extra["type"] = openai_compat.error_type(429)
            extra["param"] = None
        return ApiError(
            429, "overloaded", "the service is at capacity; retry shortly", extra
        )

    def _shedded_turn(self, call: Any, *, compat: bool = False) -> Any:
        """Run one model turn behind admission control (#60).

        Every route that costs a model turn goes through here or through
        ``_shedded_stream``. Read routes, ``/health``, ``/ready`` and
        ``/metrics`` never do: shedding a read would hide data rather than
        protect the expensive path.

        The release and the latency record are bookkeeping: ``LoadShedder``
        contains its own metric calls, so neither can raise here and replace
        the turn's result or mask the model's exception. That is why they are
        called without a guard of their own.
        """

        tenant = current_tenant()
        try:
            self.loadshed.admit(tenant)
        except Overloaded as overloaded:
            return 429, self._overload_error(overloaded, compat=compat).to_payload()
        started = time.perf_counter()
        try:
            return 200, call()
        finally:
            self.loadshed.release(tenant)
            self.loadshed.record(time.perf_counter() - started)

    def _shedded_stream(
        self, opener: Callable[[], StreamHandle], *, compat: bool = False
    ) -> StreamHandle:
        """Start a streaming turn behind the same cap, release at the last frame.

        The slot is taken before the opener runs, because the prelude persists
        the user message: a turn that is going to be refused must be refused
        before it writes anything. It is released when the frame iterator ends
        or is closed, which is what the server does in a ``finally`` even when
        the peer disconnects mid-stream — a slot held by a dead stream would
        narrow the service for the rest of the process's life.
        """

        tenant = current_tenant()
        try:
            self.loadshed.admit(tenant)
        except Overloaded as overloaded:
            raise self._overload_error(overloaded, compat=compat) from None
        started = time.perf_counter()
        released = False

        def finish() -> None:
            nonlocal released
            if released:
                return
            released = True
            self.loadshed.release(tenant)
            self.loadshed.record(time.perf_counter() - started)

        try:
            handle = opener()
        except BaseException:
            finish()
            raise
        if handle.meta.get("aborted"):
            # The server answers 499 and never iterates these events.
            finish()
            return handle
        events = handle.events

        def owned() -> Iterator[Any]:
            try:
                yield from events
            finally:
                finish()

        handle.events = owned()
        return handle

    def health(self) -> Dict[str, Any]:
        stats = self.repo.stats()
        return {
            "status": "ok",
            "version": __version__,
            "auth": bool(self.token or self.auth_secret),
            "gateway": self._engine_name(),
            "degraded": self.loadshed.phase(),
            **stats,
        }

    def readiness(self) -> Dict[str, Any]:
        # #627 review F1: a failing repository is the one ``not_ready`` state,
        # and the 503 body carries the same ``checks`` object the 200 body does
        # (``repository.status`` is ``not_ready``), so a client written against
        # the OpenAPI contract never has to parse an error envelope here.
        try:
            stats = self.repo.stats()
            repository: Dict[str, Any] = {"status": "ok"}
        except Exception as error:  # pragma: no cover - defensive
            # #627 review: /ready is unauthenticated, so the backend's own
            # connection error (host, port, user) is not disclosed here; the
            # operator reads it from the log instead.
            # The message can carry a DSN with credentials, so only the error
            # type reaches the log as well.
            LOGGER.error(
                "readiness: repository check failed (%s); details withheld",
                type(error).__name__,
            )
            stats = {}
            repository = {
                "status": "not_ready",
                "detail": "repository check failed",
            }
        checks = {
            "repository": repository,
            "keyring": self._readiness_keyring(stats),
            "cipher": self._readiness_cipher(),
            "extraction": self._readiness_extraction(),
            "outbox": (
                self._readiness_outbox()
                if repository["status"] == "ok"
                # #627 review F1: ``outbox_backlog`` reads the same repository,
                # so on a failed repository the row is named rather than
                # guessed from a connection that is already down.
                else {"status": "not_ready",
                      "detail": "not evaluated: repository check failed"}
            ),
            "mode": self._readiness_mode(),
            "model": self._readiness_model(),
        }
        states = {check["status"] for check in checks.values()}
        if "not_ready" in states:
            status = "not_ready"
        elif "degraded" in states:
            status = "degraded"
        else:
            status = "ready"
        return {
            "status": status,
            "version": __version__,
            "mode": checks["mode"]["effective"],
            "checks": checks,
            "stats": stats,
        }

    def _readiness_model(self) -> Dict[str, Any]:
        """A required provider that resolved to the demo is not ready.

        ``build_gateway`` refuses this combination at startup, but an app can
        also be constructed directly (an embedder, a test, an older wiring).
        The row makes the demo visible instead of letting a health check call it
        healthy.
        """

        engine = self._engine_name()
        if self.model_required and _gateway_is_deterministic(self.gateway):
            return {
                "status": "not_ready",
                "engine": engine,
                "detail": "no model provider is configured",
            }
        return {"status": "ok", "engine": engine}

    @staticmethod
    def _readiness_keyring(stats: Mapping[str, Any]) -> Dict[str, Any]:
        """Key custody is visible; a missing directory never reads as ready.

        ``LARES_KEY_DIR`` unset is an explicit dev configuration. Once it is
        configured, a missing directory with stored data is ``degraded``.
        """

        configured = os.environ.get(KEY_DIR_ENV)
        if not configured:
            return {"status": "ok", "configured": False,
                    "detail": "LARES_KEY_DIR is not set; no tenant keys in use"}
        if not os.path.isdir(configured):
            has_data = any(
                int(stats.get(name) or 0)
                for name in ("characters", "conversations", "messages", "memories")
            )
            return {"status": "degraded" if has_data else "ok",
                    "configured": True, "detail": "key directory is missing"}
        try:
            keyring = Keyring(configured)
            tenants = keyring.list_tenants()
            staged = keyring.list_staged()
        except Exception as error:
            # #627 review F3: the same withhold-and-log-type treatment as the
            # repository check. ``/ready`` needs no credential, so a permission
            # error naming the configured key directory cannot be the response.
            LOGGER.error(
                "readiness: keyring check failed (%s); details withheld",
                type(error).__name__,
            )
            return {"status": "degraded", "configured": True,
                    "detail": "keyring check failed"}
        check: Dict[str, Any] = {"status": "ok", "configured": True,
                                 "tenants": len(tenants)}
        if staged:
            check.update(status="degraded", staged_shreds=len(staged),
                         detail="staged shreds need reconciliation")
        return check

    @staticmethod
    def _readiness_cipher() -> Dict[str, Any]:
        """Report the cipher ``build_cipher`` returns for this process.

        #631: the row used to build the adapter without the keyring, so an
        AEAD deployment that was configured correctly still read
        ``adapter: none`` / ``encrypts: false``. The keyring is now built from
        ``LARES_KEY_DIR`` exactly as the runtime path does, and a missing
        extra, a missing directory or a missing keyring is ``degraded`` — the
        row never falls back to calling ``DevCipher`` encryption.
        """

        selected = str(os.environ.get("LARES_CIPHER") or "").strip().lower() or "dev"
        if selected == "aead":
            check: Dict[str, Any] = {"status": "ok", "selected": "aead",
                                     "encrypts": False, "adapter": "none"}
            if importlib.util.find_spec("cryptography") is None:
                check.update(status="degraded",
                             detail="the 'crypto' extra is not installed")
                return check
            configured = os.environ.get(KEY_DIR_ENV)
            if not configured:
                check.update(status="degraded",
                             detail="LARES_KEY_DIR is not set")
                return check
            if not os.path.isdir(configured):
                check.update(status="degraded",
                             detail="key directory is missing")
                return check
            from .crypto import build_cipher

            try:
                adapter = type(
                    build_cipher(dict(os.environ), keyring=Keyring(configured))
                ).__name__
            except Exception as error:  # pragma: no cover - defensive
                # ``/ready`` needs no credential: log the type, not the path.
                LOGGER.error(
                    "readiness: cipher build failed (%s); details withheld",
                    type(error).__name__,
                )
                check.update(status="degraded", detail="cipher build failed")
                return check
            wired = adapter.lower().startswith("aes")
            check.update(encrypts=wired, adapter=adapter)
            if not wired:  # pragma: no cover - defensive
                check.update(
                    status="degraded",
                    detail="AEAD adapter is not wired in this build",
                )
            return check
        if selected in ("dev", "insecure"):
            return {"status": "ok", "selected": "dev", "encrypts": False,
                    "insecure_switch": os.environ.get(INSECURE_KEYS_ENV) == "1"}
        return {"status": "degraded", "selected": selected,
                "detail": "unknown LARES_CIPHER value"}

    def _readiness_extraction(self) -> Dict[str, Any]:
        pending = int(self._extraction_pending)
        thread = self._extraction_thread
        alive = bool(thread is not None and thread.is_alive())
        check: Dict[str, Any] = {"status": "ok", "async": self.async_extraction,
                                 "pending": pending, "worker": alive}
        if self.async_extraction and pending and not alive:
            check.update(status="degraded", detail="queued extraction has no worker")
        return check

    def _readiness_outbox(self) -> Dict[str, Any]:
        backlog = getattr(self.repo, "outbox_backlog", None)
        if backlog is None:  # a custom adapter predating the probe
            return {"status": "ok", "supported": False}

        # #627 review F4: one mistyped number must not turn the readiness
        # endpoint into a 500. A value that does not parse keeps the documented
        # default and says so in the row instead of raising.
        warn_raw = os.environ.get("LARES_OUTBOX_LAG_WARN_SECONDS") or "300"
        try:
            warn = float(warn_raw)
        except ValueError:
            LOGGER.error(
                "readiness: LARES_OUTBOX_LAG_WARN_SECONDS is not a number; "
                "using 300"
            )
            warn = 300.0
            bad_warn = True
        else:
            bad_warn = False

        # #627 review F2: the dispatcher's budget, not a second opinion. The
        # default is the outbox dispatcher's default (5); a deployment that
        # runs ``lares outbox --max-attempts N`` sets the same N here, so the
        # rows it will never claim are counted as dead letters.
        budget_raw = (
            os.environ.get("LARES_OUTBOX_MAX_ATTEMPTS")
            or str(OUTBOX_DEAD_LETTER_ATTEMPTS)
        )
        try:
            budget = max(1, int(budget_raw))
        except ValueError:
            LOGGER.error(
                "readiness: LARES_OUTBOX_MAX_ATTEMPTS is not an integer; "
                "using %s",
                OUTBOX_DEAD_LETTER_ATTEMPTS,
            )
            budget = OUTBOX_DEAD_LETTER_ATTEMPTS
            bad_budget = True
        else:
            bad_budget = False

        try:
            try:
                values = backlog(self.now(), max_attempts=budget)
            except TypeError:
                # An adapter written against the first signature still works.
                values = backlog(self.now())
        except Exception as error:
            # #627 review F3: a SQL error can name the backend, so only the
            # type reaches the log and the body says nothing about it.
            LOGGER.error(
                "readiness: outbox check failed (%s); details withheld",
                type(error).__name__,
            )
            return {"status": "degraded", "detail": "outbox check failed"}

        age = values.get("oldest_age")
        check: Dict[str, Any] = {
            "status": "ok", **values, "warn_age_seconds": warn,
            "max_attempts": budget,
        }
        if bad_warn:
            check.update(status="degraded",
                         detail="LARES_OUTBOX_LAG_WARN_SECONDS is not a number")
        elif bad_budget:
            check.update(status="degraded",
                         detail="LARES_OUTBOX_MAX_ATTEMPTS is not an integer")
        elif int(values.get("dead_letter") or 0):
            check.update(status="degraded", detail="dead-lettered outbox rows")
        elif age is not None and float(age) > warn:
            check.update(status="degraded",
                         detail="outbox lag exceeds the warning threshold")
        return check

    def _readiness_mode(self) -> Dict[str, Any]:
        """Report the configured writer mode and whether it can be honoured.

        ``single-writer`` is the default: replay frames, idempotency leases and
        the queue live in this process. ``distributed`` is honest only on an
        adapter another process can reach (#625 P07c-3), so a process-local
        repository marks it degraded instead of pretending.
        """

        effective = str(os.environ.get("LARES_MODE") or "").strip() or "single-writer"
        if effective == "single-writer":
            return {
                "status": "ok",
                "effective": effective,
                "detail": "one process owns replay frames, idempotency leases "
                "and the queue",
            }
        if effective == "distributed":
            if not getattr(self.repo, "shares_state_across_processes", False):
                return {
                    "status": "degraded",
                    "effective": effective,
                    "detail": "repository is process-local; distributed needs "
                    "SQLite on shared storage or Postgres",
                }
            return {
                "status": "ok",
                "effective": effective,
                "detail": "replay frames and idempotency leases are shared "
                "through the repository",
            }
        return {"status": "degraded", "effective": effective,
                "detail": "unknown LARES_MODE value"}

    @staticmethod
    def openapi() -> Dict[str, Any]:
        from importlib.resources import files

        return json.loads(
            files("lares").joinpath("openapi.json").read_text(encoding="utf-8")
        )


    # ------------------------------------------------------------ admin (#67)
    #: How many rows one admin read looks at before it filters and paginates.
    #: The admin views read lists the repository already serves; there is no
    #: admin table and no new persistence for them.
    ADMIN_SCAN_LIMIT = 1000

    #: An audit search must name a window, and a wider one is clamped to thirty
    #: days instead of scanning the whole life log.
    ADMIN_AUDIT_MAX_WINDOW = 30 * 86400.0

    #: Event payload keys an admin audit row may show. Free text is dropped: the
    #: console exists for operations, not for reading private conversations.
    ADMIN_AUDIT_VISIBLE_KEYS = (
        "actor",
        "user_id",
        "tenant_id",
        "decision_id",
        "reason",
        "target",
        "before",
        "after",
        "job_id",
        "status",
    )

    def _admin_scope_tenant(self, query: Dict[str, List[str]]) -> str:
        """The one tenant an admin read may see (#67).

        The scope is the caller's own tenant unless the query string names
        another one explicitly with ``tenant=``. A header or a body field that
        claims a tenant is a forgery vector, never a scope: this function reads
        the query string alone, so neither can widen a read.
        """

        explicit = str((query.get("tenant") or [""])[0] or "").strip()
        return explicit or current_tenant()

    def _admin_tenant_visible(self, tenant_id: str, query: Dict[str, List[str]]) -> str:
        """Return the scope when ``tenant_id`` is inside it, else 404 (#67).

        A guessed id in a path is not an authorisation: the explicit ``tenant=``
        parameter is the only widening, so an id outside the scope does not
        even confirm that the tenant exists.
        """

        scope = self._admin_scope_tenant(query)
        if str(tenant_id) != scope:
            raise ApiError(404, "not_found", "tenant not found")
        return scope

    @staticmethod
    def _admin_job_summary(job: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "id": str(job.get("id") or ""),
            "tenant_id": str(job.get("tenant_id") or "default"),
            "type": str(job.get("type") or ""),
            "status": str(job.get("status") or ""),
            "attempts": int(job.get("attempts") or 0),
            "max_attempts": int(job.get("max_attempts") or 0),
            "error": job.get("last_error") or job.get("error"),
            "created_at": float(job.get("created_at") or 0.0),
            "updated_at": float(job.get("updated_at") or 0.0),
        }

    def _admin_page(
        self, items: List[Dict[str, Any]], query: Dict[str, List[str]], sort_key: str
    ) -> Tuple[List[Dict[str, Any]], Optional[str]]:
        return paginate(
            items,
            limit=self._query_int(query, "limit", 20),
            cursor=query.get("cursor", [None])[0],
            sort_key=sort_key,
            reverse=True,
        )

    def _admin_known_tenants(self) -> List[str]:
        """Tenant ids the repository can see: usage rows plus queued jobs (#67).

        Tenants are implicit today (no ``tenants`` table), so a tenant that has
        neither a usage record nor a job is not listed. Listing it would mean a
        new repository method and a schema, which this slice deliberately does
        not add.
        """

        known = {
            str(tenant or "default") for tenant in self.repo.list_usage_tenants()
        }
        for job in self.repo.list_jobs(limit=self.ADMIN_SCAN_LIMIT):
            known.add(str(job.get("tenant_id") or "default"))
        return sorted(known)

    def list_admin_tenants(self, query: Dict[str, List[str]]) -> Dict[str, Any]:
        scope = self._admin_scope_tenant(query)
        known = set(self._admin_known_tenants())
        known.add(scope)
        items = [
            {
                "id": tenant,
                "created_at": 0.0,
                "jobs": self.repo.job_stats(tenant),
                "usage": self.repo.usage_totals(tenant),
            }
            for tenant in sorted(known)
            if tenant == scope
        ]
        page, next_cursor = self._admin_page(items, query, "admin_tenants")
        return {"items": page, "next_cursor": next_cursor, "tenant_id": scope}

    def get_admin_tenant(
        self, tenant_id: str, query: Dict[str, List[str]]
    ) -> Dict[str, Any]:
        scope = self._admin_tenant_visible(tenant_id, query)
        return {
            "id": scope,
            "jobs": self.repo.job_stats(scope),
            "usage": self.repo.usage_totals(scope),
            "recent_jobs": [
                self._admin_job_summary(job)
                for job in self.repo.list_jobs(limit=20, tenant_id=scope)
            ],
        }

    def list_admin_jobs(self, query: Dict[str, List[str]]) -> Dict[str, Any]:
        scope = self._admin_scope_tenant(query)
        status = str((query.get("status") or [""])[0] or "").strip() or None
        jobs = self.repo.list_jobs(
            limit=self.ADMIN_SCAN_LIMIT, status=status, tenant_id=scope
        )
        items = [self._admin_job_summary(job) for job in jobs]
        page, next_cursor = self._admin_page(items, query, "admin_jobs")
        return {"items": page, "next_cursor": next_cursor, "tenant_id": scope}

    def get_admin_job(self, job_id: str, query: Dict[str, List[str]]) -> Dict[str, Any]:
        """One job by id, inside the caller's tenant.

        A job that exists in another tenant answers ``404 not_found``, the same
        answer as a job that does not exist: the path id is not an authorisation,
        and a ``403`` here would confirm the id exists elsewhere.
        """

        scope = self._admin_scope_tenant(query)
        job = self.repo.get_job(str(job_id), tenant_id=scope)
        if job is None:
            raise ApiError(404, "not_found", "job not found")
        return self._admin_job_summary(job)

    def list_admin_moderation(self, query: Dict[str, List[str]]) -> Dict[str, Any]:
        scope = self._admin_scope_tenant(query)
        status = str((query.get("status") or [""])[0] or "").strip()
        rows = self.repo.list_moderation(limit=self.ADMIN_SCAN_LIMIT, tenant_id=scope)
        items = []
        for row in rows:
            if status and str(row.get("action") or "") != status:
                continue
            items.append(
                {
                    "id": str(row.get("id") or ""),
                    "tenant_id": str(row.get("tenant_id") or "default"),
                    "content_type": row.get("content_type"),
                    "content_id": row.get("content_id"),
                    "action": row.get("action"),
                    "reason": row.get("reason"),
                    "reporter_id": row.get("reporter_id"),
                    "created_at": float(row.get("created_at") or 0.0),
                }
            )
        page, next_cursor = self._admin_page(items, query, "admin_moderation")
        return {"items": page, "next_cursor": next_cursor, "tenant_id": scope}

    def _admin_audit_window(
        self, query: Dict[str, List[str]]
    ) -> Tuple[float, float, bool]:
        raw_since = str((query.get("since") or [""])[0] or "").strip()
        raw_until = str((query.get("until") or [""])[0] or "").strip()
        if not raw_since or not raw_until:
            raise BadRequest("since and until are required")
        try:
            since = float(raw_since)
            until = float(raw_until)
        except (TypeError, ValueError):
            raise BadRequest("since and until must be epoch seconds")
        if until <= since:
            raise BadRequest("until must be later than since")
        truncated = False
        if until - since > self.ADMIN_AUDIT_MAX_WINDOW:
            since = until - self.ADMIN_AUDIT_MAX_WINDOW
            truncated = True
        return since, until, truncated

    def _admin_event_tenant(self, event: Dict[str, Any]) -> Optional[str]:
        """The tenant an event belongs to, or ``None`` when it has no marker.

        An event is attributed by the tenant it declares, otherwise by the
        conversation its ``session_id`` names. An event with neither marker is
        not shown in an admin audit page: the route fails closed rather than
        showing every tenant's rows.
        """

        payload = event.get("payload") or {}
        declared = payload.get("tenant_id")
        if declared:
            return str(declared)
        session_id = event.get("session_id")
        if session_id:
            conversation = self.repo.get_conversation(str(session_id))
            if conversation is not None:
                return str(conversation.get("tenant_id") or "default")
        return None

    @_observe_latency("lares_audit_query_latency_seconds", AUDIT_LATENCY_BUCKETS)
    def list_admin_audit(self, query: Dict[str, List[str]]) -> Dict[str, Any]:
        scope = self._admin_scope_tenant(query)
        since, until, truncated = self._admin_audit_window(query)
        event_type = str((query.get("type") or [""])[0] or "").strip() or None
        actor = str((query.get("actor") or [""])[0] or "").strip()
        # The window is a query predicate, not a filter over a page: asking for
        # the newest ADMIN_SCAN_LIMIT rows and discarding the ones outside the
        # window returns a short page that looks complete. One extra row is
        # requested so "the scan filled up" is observable instead of inferred.
        events = self.repo.list_events(
            limit=self.ADMIN_SCAN_LIMIT + 1,
            event_type=event_type,
            since=since,
            until=until,
        )
        scan_exhausted = len(events) > self.ADMIN_SCAN_LIMIT
        events = events[: self.ADMIN_SCAN_LIMIT]
        items = []
        for event in events:
            created = float(event.get("created_at") or 0.0)
            payload = event.get("payload") or {}
            event_actor = str(payload.get("actor") or payload.get("user_id") or "")
            if actor and event_actor != actor:
                continue
            if self._admin_event_tenant(event) != scope:
                continue
            items.append(
                {
                    "id": str(event.get("id") or ""),
                    "type": str(event.get("type") or ""),
                    "created_at": created,
                    "actor": event_actor,
                    "session_id": event.get("session_id"),
                    "tenant_id": str(payload.get("tenant_id") or scope),
                    "payload": {
                        key: payload[key]
                        for key in sorted(payload)
                        if key in self.ADMIN_AUDIT_VISIBLE_KEYS
                    },
                }
            )
        page, next_cursor = self._admin_page(items, query, "admin_audit")
        return {
            "items": page,
            "next_cursor": next_cursor,
            "tenant_id": scope,
            "since": since,
            "until": until,
            "truncated": truncated,
            "scan_exhausted": scan_exhausted,
        }

    def resolve_admin_moderation(
        self,
        content_id: str,
        body: Dict[str, Any],
        query: Dict[str, List[str]],
    ) -> Dict[str, Any]:
        """Close one moderation item: ``allow`` or ``block``, once (#67).

        The store's moderation log is append-only and has no status column, so a
        resolution is a new terminal row and ``repo.resolve_moderation`` decides
        inside one transaction. A second resolve is a `409`, never a silent
        overwrite: an operator reading the log afterwards must be able to say who
        decided what. Unlike the admin reads, this is a write, so it emits one
        audit event with the actor, the id and the decision.
        """

        scope = self._admin_scope_tenant(query)
        action = str(body.get("action") or "").strip().lower()
        if action not in ("allow", "block"):
            raise BadRequest("action must be allow or block")
        actor = str(current_principal().get("sub") or "local")
        outcome = self.repo.resolve_moderation(
            str(content_id), action, actor=actor, tenant_id=scope
        )
        if outcome == "not_found":
            raise ApiError(404, "not_found", "moderation item not found")
        if outcome == "already_resolved":
            raise ApiError(
                409, "conflict", "moderation item is already resolved"
            )
        decision_id = "dec_" + uuid.uuid4().hex[:16]
        self.repo.append_event(
            {
                "type": "admin.moderation.resolved",
                "created_at": self.now(),
                "payload": {
                    "actor": actor,
                    "tenant_id": scope,
                    "target": str(content_id),
                    "action": action,
                    "decision_id": decision_id,
                },
            }
        )
        return {
            "resolved": True,
            "target": str(content_id),
            "action": action,
            "decision_id": decision_id,
        }

    # ------------------------------------------------------------------- flags
    def _require_operator(self, action: str) -> None:
        """A fleet-wide switch belongs to the operator, not to a tenant admin (#67).

        The override table has no tenant column, so a *tenant-scoped* admin
        session could otherwise switch webhook delivery off for every tenant and
        read which admin flipped it -- the one direction this service never lets
        a tenant-bound principal take (compare ``_SESSION_PRIVILEGED_MODES`` on
        session issuance). The admin role alone is not the authority here: the
        operator's static token is.
        """

        principal = current_principal()
        if str(principal.get("mode") or "") in self._SESSION_PRIVILEGED_MODES:
            return
        raise ApiError(
            403,
            "forbidden",
            "%s is fleet-wide and requires the operator token" % action,
        )

    def feature_flag(self, name: str) -> bool:
        """The value in force, memoised for one second (#67).

        Read on hot paths, so a database round trip per stored event is not
        acceptable, and read *while a request is in flight*, so an operator who
        flips a flag must not have to restart anything. The cache is per process
        and one second wide: long enough to keep the hot path cheap, short enough
        that no test and no operator can mistake it for a deploy.
        """

        cached = self._flag_cache.get(name)
        now = self.now()
        if cached is not None and cached[1] > now:
            return bool(cached[0])
        try:
            value = flags.resolve(name, self.repo.get_feature_flag(name))
        except KeyError:  # pragma: no cover - the registry is code, so this is a typo
            value = False
        self._flag_cache[name] = (value, now + FLAG_CACHE_SECONDS)
        return value

    def list_admin_flags(self) -> Dict[str, Any]:
        """The registry joined with the stored overrides, for an operator's page.

        Every known flag appears even when it was never flipped, because "off by
        default" and "not listed" must not look the same to whoever is asking
        what the fleet is doing.

        Reading is gated with writing: ``updated_by`` names an admin of *some*
        tenant, so a tenant-bound reader would learn another tenant's operator
        activity even without flipping anything.
        """

        self._require_operator("reading feature flags")

        stored = {row["name"]: row for row in self.repo.list_feature_flags()}
        items = []
        for name, spec in flags.describe().items():
            row = stored.get(name)
            items.append(
                {
                    "name": name,
                    "enabled": (
                        spec["default"] if row is None else bool(row["enabled"])
                    ),
                    "default": spec["default"],
                    "overridden": row is not None,
                    "description": spec["description"],
                    "updated_at": None if row is None else row["updated_at"],
                    "updated_by": None if row is None else row["updated_by"],
                }
            )
        return {"items": items}

    def set_admin_flag(
        self, name: str, body: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Flip one known flag and audit it (#67).

        An unknown name is a `404` rather than an insert: the registry is code, so
        a flag that no reader mentions is not a configuration decision, it is a
        typo that would sit in the table looking authoritative forever. Flipping a
        flag to the value it already has is still recorded as an event -- the
        operator did the thing, and the audit line is the record of intent, not
        just of change.

        Only the operator may flip it: the table is fleet-wide and has no tenant
        column, so accepting a tenant admin here would let one tenant switch off
        every other tenant's deliveries.
        """

        self._require_operator("flipping a feature flag")
        if not flags.known(name):
            raise ApiError(404, "not_found", "unknown feature flag")
        if "enabled" not in body:
            raise BadRequest("enabled is required")
        enabled = body.get("enabled")
        if not isinstance(enabled, bool):
            raise BadRequest("enabled must be true or false")
        actor = str(current_principal().get("sub") or "local")
        row = self.repo.set_feature_flag(
            name, enabled, actor=actor, now=self.now()
        )
        # The flip must be visible to this process on the next request, not one
        # cache window later: an operator reading the response would otherwise
        # see `enabled: false` and a service still delivering webhooks.
        self._flag_cache.pop(name, None)
        decision_id = "flg_" + uuid.uuid4().hex[:16]
        self.repo.append_event(
            {
                "type": "admin.flag.changed",
                "created_at": self.now(),
                "payload": {
                    "actor": actor,
                    "tenant_id": None,
                    "flag": name,
                    "before": row.get("before"),
                    "after": enabled,
                    "decision_id": decision_id,
                },
            }
        )
        return {
            "name": name,
            "enabled": enabled,
            "before": row.get("before"),
            "updated_by": actor,
            "decision_id": decision_id,
        }

    def replay_admin_job(
        self,
        job_id: str,
        body: Dict[str, Any],
        query: Dict[str, List[str]],
    ) -> Dict[str, Any]:
        """The console's one mutating route (#67).

        Without ``confirm: true`` it returns a dry-run preview and writes
        nothing. With it, the dead job is replaced by exactly one successor in
        one repository transition (``retire_dead_job``), so a second confirmed
        call in a race gets a 409 instead of a second successor, and one audit
        event records actor, before/after, reason and a decision id. The audit
        row keeps the job's own terminal status in ``before``. A missing reason
        is a 400 before anything is written.
        """

        scope = self._admin_scope_tenant(query)
        job = self.repo.get_job(str(job_id), tenant_id=scope)
        if job is None:
            raise ApiError(404, "not_found", "job not found")
        target = self._admin_job_summary(job)
        confirm = body.get("confirm") is True
        reason = str(body.get("reason") or "").strip()
        if not confirm:
            return {
                "dry_run": True,
                "target": target,
                "effect": {
                    "action": "enqueue one replacement job and retire the dead one",
                    "jobs_added": 1,
                    "writes": 0,
                },
                "confirmation": {"confirm": True, "reason": "required"},
            }
        if not reason:
            raise BadRequest("reason is required")
        if len(reason) > 500:
            raise BadRequest("reason must be at most 500 characters")
        if str(job.get("status") or "") != "dead":
            raise BadRequest("only a dead job can be replayed")
        # One repository call decides and writes. The pre-read above only picks
        # the error message; the transition itself re-tests ``dead`` inside the
        # lock/transaction, so two confirmed calls cannot both succeed.
        replacement = self.repo.retire_dead_job(
            str(job.get("id")),
            {
                "type": str(job.get("type") or ""),
                "payload": job.get("payload") or {},
                "tenant_id": scope,
                "priority": int(job.get("priority") or 0),
                "max_attempts": int(job.get("max_attempts") or 3),
            },
            tenant_id=scope,
        )
        if replacement is None:
            current = self.repo.get_job(str(job.get("id")), tenant_id=scope)
            if current is None:
                raise ApiError(404, "not_found", "job not found")
            raise ApiError(
                409, "conflict", "job is no longer dead; it was replayed already"
            )
        decision_id = "dec_" + uuid.uuid4().hex[:16]
        # ``repo.append_event`` rather than ``_append_event``: the latter fans
        # the event out to webhook subscribers, and an operator replay is an
        # audit row, not a product event. The row is still the one ``lares
        # audit`` reads.
        self.repo.append_event(
            {
                "type": "admin.job.replayed",
                "created_at": self.now(),
                "payload": {
                    "actor": str(current_principal().get("sub") or "local"),
                    "tenant_id": scope,
                    "target": str(job.get("id")),
                    "before": target,
                    "after": self._admin_job_summary(replacement),
                    "reason": reason,
                    "decision_id": decision_id,
                },
            }
        )
        return {
            "dry_run": False,
            "target": target,
            "replacement": self._admin_job_summary(replacement),
            "decision_id": decision_id,
        }

    # ----------------------------------------------------------------- routing
    def dispatch(
        self,
        method: str,
        path: str,
        body: Optional[Dict[str, Any]] = None,
        headers: Optional[Dict[str, str]] = None,
    ) -> Tuple[int, Dict[str, Any]]:
        headers = headers or {}
        body = body or {}
        parsed = urlparse(path)
        parts = [part for part in parsed.path.split("/") if part]
        query = parse_qs(parsed.query)

        principal_token = None
        try:
            if parts not in (["health"], ["ready"], ["metrics"], ["openapi.json"]):
                _refuse_key_in_query_string(headers, query)
            if parsed.path == "/v1/auth/session":
                if headers.get("Authorization") or headers.get("authorization"):
                    principal = self._authenticate(headers)
                else:
                    principal = {
                        "sub": "anonymous",
                        "mode": "open",
                        "tenant_id": "default",
                        "roles": ["member"],
                    }
            elif parts in (["health"], ["ready"], ["metrics"], ["openapi.json"]):
                principal = {
                    "sub": "anonymous",
                    "mode": "open",
                    "tenant_id": "default",
                    "roles": ["member"],
                }
            else:
                principal = self._authenticate(headers)
                if principal is None:
                    if self.require_api_keys:
                        raise Unauthorized(
                            "%s is enabled: a valid API key or bearer token is "
                            "required (the api_keys table is empty)"
                            % REQUIRE_API_KEYS_ENV
                        )
                    principal = {
                        "sub": "local",
                        "mode": "local",
                        "tenant_id": "default",
                        "roles": ["admin"],
                    }
            principal_token = set_principal(principal)
            # A key is bound by its scopes before any route handler runs, and
            # only an authorised call moves ``last_used_at`` (#283).
            self._authorise_key(method, parts)

            if method == "GET" and parts == ["health"]:
                return 200, self.health()

            if method == "GET" and parts == ["ready"]:
                payload = self.readiness()
                code = 503 if payload["status"] == "not_ready" else 200
                return code, payload

            if method == "GET" and parts == ["openapi.json"]:
                return 200, self.openapi()

            if parts[:1] != ["v1"]:
                raise ApiError(404, "not_found", "route not found")

            if method == "POST" and parts == ["v1", "auth", "session"]:
                return 201, self.create_session(body)

            if (
                method == "GET"
                and parts == ["v1", "media", "reviews"]
            ):
                return 200, self.list_media_reviews(query)

            if (
                method == "POST"
                and len(parts) == 4
                and parts[:3] == ["v1", "media", "reviews"]
            ):
                return 200, self.review_media(parts[3], body)

            if method == "POST" and parts == ["v1", "media"]:
                return 202, self.upload_media(body)

            if (
                method == "GET"
                and len(parts) == 3
                and parts[:2] == ["v1", "media"]
            ):
                return 200, self.get_media(parts[2])

            if method == "GET" and parts == ["v1", "auth", "me"]:
                return 200, dict(current_principal())

            if (
                method == "GET"
                and len(parts) == 4
                and parts[:2] == ["v1", "turns"]
                and parts[3] == "trace"
            ):
                return 200, self.get_turn_trace(parts[2])

            if (
                method == "GET"
                and len(parts) == 4
                and parts[:2] == ["v1", "turns"]
                and parts[3] == "retrieval"
            ):
                return 200, self.get_turn_retrieval(parts[2])

            if method == "GET" and parts == ["v1", "admin", "stats"]:
                require_role("admin")
                return 200, {
                    "tenant_id": current_tenant(),
                    "principal": dict(current_principal()),
                    "stats": self.repo.stats(),
                }

            if method == "GET" and parts == ["v1", "admin", "tenants"]:
                require_role("admin")
                return 200, self.list_admin_tenants(query)

            if (
                method == "GET"
                and len(parts) == 4
                and parts[:3] == ["v1", "admin", "tenants"]
            ):
                require_role("admin")
                return 200, self.get_admin_tenant(parts[3], query)

            if method == "GET" and parts == ["v1", "admin", "jobs"]:
                require_role("admin")
                return 200, self.list_admin_jobs(query)

            if (
                method == "GET"
                and len(parts) == 4
                and parts[:3] == ["v1", "admin", "jobs"]
            ):
                require_role("admin")
                return 200, self.get_admin_job(parts[3], query)

            if method == "GET" and parts == ["v1", "admin", "moderation"]:
                require_role("admin")
                return 200, self.list_admin_moderation(query)

            if (
                method == "POST"
                and len(parts) == 5
                and parts[:3] == ["v1", "admin", "moderation"]
                and parts[4] == "resolve"
            ):
                require_role("admin")
                return 200, self.resolve_admin_moderation(parts[3], body, query)

            if method == "GET" and parts == ["v1", "admin", "flags"]:
                require_role("admin")
                return 200, self.list_admin_flags()

            if (
                method == "POST"
                and len(parts) == 4
                and parts[:3] == ["v1", "admin", "flags"]
            ):
                require_role("admin")
                return 200, self.set_admin_flag(parts[3], body)

            if method == "GET" and parts == ["v1", "admin", "audit"]:
                require_role("admin")
                return 200, self.list_admin_audit(query)

            if (
                method == "POST"
                and len(parts) == 5
                and parts[:3] == ["v1", "admin", "jobs"]
                and parts[4] == "replay"
            ):
                require_role("admin")
                return 200, self.replay_admin_job(parts[3], body, query)

            if method == "POST" and parts == ["v1", "retrieve"]:
                return 200, self.retrieve(body)

            if method == "POST" and parts == ["v1", "tools", "memory", "search"]:
                return 200, self.memory_tool_search(body)

            if method == "POST" and parts == ["v1", "tools", "memory", "write"]:
                return 200, self.memory_tool_write(body)

            if method == "POST" and parts == ["v1", "tools", "memory", "correct"]:
                return 200, self.memory_tool_correct(body)

            if method == "POST" and parts == ["v1", "tools", "memory", "forget"]:
                return 200, self.memory_tool_forget(body)

            if (
                method == "POST"
                and len(parts) == 4
                and parts[:3] == ["v1", "tools", "approvals"]
            ):
                return 200, self.resolve_tool_approval(parts[3], body)

            if method == "POST" and parts == ["v1", "safety", "screen"]:
                return 200, self.screen_text(body)

            if method == "POST" and parts == ["v1", "chat", "completions"]:
                return self._shedded_turn(
                    lambda: self.chat_completions(body), compat=True
                )

            if method == "GET" and parts == ["v1", "characters"]:
                items, next_cursor = paginate(
                    self.list_characters(),
                    limit=self._query_int(query, "limit", 20),
                    cursor=query.get("cursor", [None])[0],
                    sort_key="characters",
                )
                return 200, {"items": items, "next_cursor": next_cursor}

            if method == "POST" and parts == ["v1", "characters"]:
                return 201, self.create_character(body)

            if method == "GET" and len(parts) == 3 and parts[:2] == ["v1", "characters"]:
                return 200, self.get_character(parts[2])

            if method == "PATCH" and len(parts) == 3 and parts[:2] == ["v1", "characters"]:
                return 200, self.update_character(parts[2], body)

            if (
                method == "POST"
                and len(parts) == 5
                and parts[:2] == ["v1", "characters"]
                and parts[3:] == ["persona", "upgrade"]
            ):
                return 200, self.bulk_upgrade_character_persona(parts[2], body)

            if (
                method in ("GET", "POST")
                and len(parts) == 4
                and parts[:2] == ["v1", "characters"]
                and parts[3] == "experiments"
            ):
                if method == "GET":
                    items, next_cursor = paginate(
                        self.list_persona_experiments(parts[2]),
                        limit=self._query_int(query, "limit", 20),
                        cursor=query.get("cursor", [None])[0],
                        sort_key="persona_experiments",
                    )
                    return 200, {"items": items, "next_cursor": next_cursor}
                return 201, self.create_persona_experiment(parts[2], body)

            if (
                method == "GET"
                and len(parts) == 6
                and parts[:2] == ["v1", "characters"]
                and parts[3] == "experiments"
                and parts[5] == "exposures"
            ):
                items, next_cursor = paginate(
                    self.list_persona_exposures(parts[2], unquote(parts[4])),
                    limit=self._query_int(query, "limit", 20),
                    cursor=query.get("cursor", [None])[0],
                    sort_key="persona_exposures",
                )
                return 200, {"items": items, "next_cursor": next_cursor}

            if (
                method == "POST"
                and len(parts) == 4
                and parts[:2] == ["v1", "characters"]
                and parts[3] == "memories"
            ):
                return 201, self.create_memory(parts[2], body)

            if (
                method == "GET"
                and len(parts) == 4
                and parts[:2] == ["v1", "characters"]
                and parts[3] == "memories"
            ):
                branch = query.get("branch", [None])[0]
                include_all = query.get("status", [""])[0] == "all"
                items, next_cursor = paginate(
                    self.list_memories(
                        parts[2], branch=branch, include_all=include_all
                    ),
                    limit=self._query_int(query, "limit", 20),
                    cursor=query.get("cursor", [None])[0],
                    sort_key="memories",
                )
                return 200, {"items": items, "next_cursor": next_cursor}

            if (
                method == "POST"
                and len(parts) == 4
                and parts[:2] == ["v1", "characters"]
                and parts[3] == "memories"
            ):
                return 201, self.create_memory(parts[2], body)

            if method == "GET" and parts == ["v1", "conversations"]:
                character_id = query.get("character_id", [None])[0]
                items, next_cursor = paginate(
                    self.list_conversations(character_id),
                    limit=self._query_int(query, "limit", 20),
                    cursor=query.get("cursor", [None])[0],
                    sort_key="conversations",
                )
                return 200, {"items": items, "next_cursor": next_cursor}

            if method == "POST" and parts == ["v1", "conversations"]:
                return 201, self.create_conversation(body)

            if method == "GET" and len(parts) == 3 and parts[:2] == ["v1", "conversations"]:
                return 200, self.get_conversation(parts[2])

            if (
                method == "POST"
                and len(parts) == 4
                and parts[:2] == ["v1", "conversations"]
                and parts[3] == "persona"
            ):
                return 200, self.upgrade_conversation_persona(parts[2], body)

            if (
                method == "GET"
                and len(parts) == 4
                and parts[:2] == ["v1", "conversations"]
                and parts[3] == "messages"
            ):
                items, next_cursor = paginate(
                    self.list_messages(parts[2]),
                    limit=self._query_int(query, "limit", 50),
                    cursor=query.get("cursor", [None])[0],
                    sort_key="messages",
                    value_key=lambda message: (
                        float(message.get("sequence", 0)),
                        str(message.get("id")),
                    ),
                )
                if self._query_flag(query, "receipts"):
                    items = self.attach_receipts(parts[2], items)
                return 200, {"items": items, "next_cursor": next_cursor}

            if (
                method == "POST"
                and len(parts) == 4
                and parts[:2] == ["v1", "conversations"]
                and parts[3] == "messages"
            ):
                self._enforce_residency(headers)
                return self._shedded_turn(lambda: self.post_message(parts[2], body))

            if (
                method == "POST"
                and len(parts) == 4
                and parts[:2] == ["v1", "conversations"]
                and parts[3] == "regenerate"
            ):
                return self._shedded_turn(lambda: self.regenerate(parts[2], body))

            if (
                method == "POST"
                and len(parts) == 4
                and parts[:2] == ["v1", "conversations"]
                and parts[3] == "branch"
            ):
                return 201, self.branch_conversation(parts[2], body)

            if (
                method == "POST"
                and len(parts) == 4
                and parts[:2] == ["v1", "conversations"]
                and parts[3] == "rollback"
            ):
                return 200, self.rollback_conversation(parts[2], body)

            if (
                method == "POST"
                and len(parts) == 4
                and parts[:2] == ["v1", "scenes"]
                and parts[3] == "turns"
            ):
                self._enforce_residency(headers)
                return self._shedded_turn(
                    lambda: self.post_scene_turn(parts[2], body)
                )

            if method == "POST" and parts == ["v1", "memories", "forget-topic", "preview"]:
                return 200, self.preview_forget_topic(body)

            if method == "POST" and parts == ["v1", "memories", "forget-topic"]:
                return 200, self.forget_topic(body)

            if method == "POST" and parts == ["v1", "memories", "undo"]:
                return 200, self.undo_memories(body)

            if method == "GET" and parts == ["v1", "memories", "do-not-remember"]:
                return 200, self.list_do_not_remember(
                    limit=self._query_int(query, "limit", MAX_DO_NOT_REMEMBER),
                    all_subjects=self._query_flag(query, "all"),
                )

            if method == "POST" and parts == ["v1", "memories", "do-not-remember"]:
                return 201, self.create_do_not_remember(body)

            if (
                method == "DELETE"
                and len(parts) == 4
                and parts[:3] == ["v1", "memories", "do-not-remember"]
            ):
                return 200, self.delete_do_not_remember(parts[3])

            if (
                method == "POST"
                and parts == ["v1", "memories", "bulk", "preview"]
            ):
                return 200, self.preview_bulk_memories(body)

            if method == "PATCH" and parts == ["v1", "memories", "bulk"]:
                return 200, self.bulk_memories(body, "patch")

            if method == "DELETE" and parts == ["v1", "memories", "bulk"]:
                return 200, self.bulk_memories(body, "delete")
            if method == "PATCH" and len(parts) == 3 and parts[:2] == ["v1", "memories"]:
                return 200, self.correct_memory(parts[2], body)

            if method == "DELETE" and len(parts) == 3 and parts[:2] == ["v1", "memories"]:
                return 200, self.delete_memory(parts[2])

            if (
                method == "GET"
                and len(parts) == 4
                and parts[:2] == ["v1", "memories"]
                and parts[3] == "provenance"
            ):
                return 200, self.memory_provenance(parts[2])

            if (
                method == "POST"
                and len(parts) == 4
                and parts[:2] == ["v1", "memories"]
                and parts[3] in ("pin", "unpin")
            ):
                return 200, self.pin_memory(parts[2], pinned=parts[3] == "pin")

            if (
                method == "GET"
                and len(parts) == 4
                and parts[:2] == ["v1", "dsar"]
                and parts[3] == "export"
            ):
                return 200, self.dsar_export(parts[2])

            if (
                method == "POST"
                and len(parts) == 4
                and parts[:2] == ["v1", "dsar"]
                and parts[3] == "erase"
            ):
                return 200, self.dsar_erase(parts[2])

            if (
                method == "POST"
                and parts[:2] == ["v1", "maintenance"]
                and parts[2:] == ["run"]
            ):
                require_role("admin")
                return 200, self.run_maintenance()

            if (
                method == "POST"
                and parts[:2] == ["v1", "maintenance"]
                and parts[2:] == ["schedule"]
            ):
                require_role("admin")
                interval = body.get("recurring_interval")
                if interval is not None:
                    interval = float(interval)
                return 202, self.schedule_maintenance(
                    delay=float(body.get("delay") or 0.0),
                    recurring_interval=interval,
                )

            if (
                method == "GET"
                and len(parts) == 4
                and parts[:2] == ["v1", "worlds"]
                and parts[3] == "facts"
            ):
                return 200, self.get_world_facts(parts[2])

            if method == "GET" and len(parts) == 3 and parts[:2] == ["v1", "relationships"]:
                user_id = query.get("user_id", ["keeper"])[0]
                try:
                    limit = check_event_limit(
                        self._query_int(query, "limit", DEFAULT_EVENT_LIMIT)
                    )
                except RelationshipQueryError as error:
                    raise ApiError(400, "bad_request", str(error))
                return 200, self.get_relationship(parts[2], user_id, limit=limit)

            if method == "POST" and parts == ["v1", "proactive", "decide"]:
                return 200, self.decide_proactive(body)

            if method == "GET" and parts == ["v1", "proactive"]:
                character_id = query.get("character_id", [""])[0]
                if not character_id:
                    raise ApiError(400, "bad_request", "character_id is required")
                items, next_cursor = paginate(
                    self.list_proactive(character_id, limit=1000),
                    limit=self._query_int(query, "limit", 20),
                    cursor=query.get("cursor", [None])[0],
                    sort_key="proactive",
                    reverse=True,
                )
                return 200, {"items": items, "next_cursor": next_cursor}

            if method == "GET" and parts == ["v1", "inbox"]:
                tenant = current_tenant()
                user_id = str(current_principal().get("sub") or "")
                if not user_id:
                    raise Unauthorized("an authenticated user is required")
                state = query.get("state", [None])[0]
                if state is not None and state not in INBOX_STATES:
                    raise ApiError(
                        400,
                        "bad_request",
                        f"state must be one of {INBOX_STATES}, got {state!r}",
                    )
                items, next_cursor = paginate(
                    self.repo.list_inbox_items(
                        tenant_id=tenant,
                        user_id=user_id,
                        state=state,
                        now=self.now(),
                    ),
                    limit=self._query_int(query, "limit", 20),
                    cursor=query.get("cursor", [None])[0],
                    sort_key="inbox",
                    reverse=True,
                )
                return 200, {"items": items, "next_cursor": next_cursor}

            if (
                method == "POST"
                and len(parts) == 4
                and parts[:2] == ["v1", "inbox"]
                and parts[3] in ("read", "dismiss", "snooze")
            ):
                tenant = current_tenant()
                user_id = str(current_principal().get("sub") or "")
                if not user_id:
                    raise Unauthorized("an authenticated user is required")
                item = self.repo.get_inbox_item(
                    parts[2], tenant_id=tenant, user_id=user_id
                )
                if item is None:
                    raise ApiError(404, "not_found", "inbox item not found")
                action = parts[3]
                state = item["state"]
                if action == "read":
                    if state == "read":
                        return 200, item
                    if state in ("dismissed", "started"):
                        raise ApiError(
                            409, "invalid_state", f"inbox item is {state}"
                        )
                    self.repo.mark_inbox_read(parts[2], now=self.now())
                    updated = self.repo.get_inbox_item(
                        parts[2], tenant_id=tenant, user_id=user_id
                    )
                    if updated is None:
                        raise ApiError(404, "not_found", "inbox item not found")
                    return 200, updated

                if action == "dismiss":
                    if state == "dismissed":
                        return 200, item
                    if state == "started":
                        raise ApiError(
                            409, "invalid_state", f"inbox item is {state}"
                        )
                    self.repo.dismiss_inbox_item(parts[2], now=self.now())
                    updated = self.repo.get_inbox_item(
                        parts[2], tenant_id=tenant, user_id=user_id
                    )
                    if updated is None:
                        raise ApiError(404, "not_found", "inbox item not found")
                    return 200, updated

                if state in ("dismissed", "started"):
                    raise ApiError(409, "invalid_state", f"inbox item is {state}")
                if not isinstance(body, dict):
                    raise ApiError(
                        400,
                        "bad_request",
                        "until must be a finite number of epoch seconds",
                    )
                until = body.get("until")
                if (
                    isinstance(until, bool)
                    or not isinstance(until, (int, float))
                    or not math.isfinite(float(until))
                ):
                    raise ApiError(
                        400,
                        "bad_request",
                        "until must be a finite number of epoch seconds",
                    )
                now = self.now()
                if float(until) <= now:
                    raise ApiError(400, "bad_request", "until must be after now")
                try:
                    self.repo.snooze_inbox_item(parts[2], float(until), now=now)
                except ValueError as error:
                    raise ApiError(400, "bad_request", str(error)) from error
                updated = self.repo.get_inbox_item(
                    parts[2], tenant_id=tenant, user_id=user_id
                )
                if updated is None:
                    raise ApiError(404, "not_found", "inbox item not found")
                return 200, updated

            if method == "GET" and parts == ["v1", "events"]:
                session_id = query.get("session_id", [None])[0]
                if session_id:
                    self._require_conversation(session_id)
                else:
                    require_role("admin")
                events = self.list_events(session_id, 1000)
                if session_id is None and str(
                    current_principal().get("mode") or ""
                ) not in ("static", "local"):
                    # Issuance audit can name any tenant's subject; keep that
                    # event class operator-only until events grow a tenant
                    # column (schema change is a separate follow-up, #19).
                    events = [
                        event
                        for event in events
                        if event.get("type") != "auth.session.issued"
                    ]
                items, next_cursor = paginate(
                    events,
                    limit=self._query_int(query, "limit", 20),
                    cursor=query.get("cursor", [None])[0],
                    sort_key="events",
                    reverse=True,
                )
                return 200, {"items": items, "next_cursor": next_cursor}

            if method == "POST" and parts == ["v1", "billing", "subscribe"]:
                return 201, self.create_subscription(body)

            if method == "POST" and parts == ["v1", "billing", "coins"]:
                return 201, self.buy_coins(body)

            if (
                method == "GET"
                and len(parts) == 4
                and parts[:3] == ["v1", "billing", "subscription"]
            ):
                return 200, self.get_billing(parts[3])

            if method == "POST" and parts == ["v1", "moderation", "report"]:
                return 201, self.report(body)

            if method == "POST" and parts == ["v1", "moderation", "block"]:
                return 201, self.block(body)

            if method == "GET" and parts == ["v1", "moderation", "logs"]:
                require_role("admin")
                items, next_cursor = paginate(
                    self.list_moderation(1000),
                    limit=self._query_int(query, "limit", 20),
                    cursor=query.get("cursor", [None])[0],
                    sort_key="moderation",
                    reverse=True,
                )
                return 200, {"items": items, "next_cursor": next_cursor}

            raise ApiError(404, "not_found", "route not found")

        except LaresError as error:
            return error.status, error.to_payload()
        except Exception as error:  # pragma: no cover - defensive boundary
            return 500, {"error": {"code": "internal_error", "message": str(error)}}
        finally:
            if principal_token is not None:
                reset_principal(principal_token)
