"""Environment-driven configuration.

Everything is optional and has a safe default. The service is loopback-first and
only reaches a model provider when ``LARES_MODEL_BASE_URL`` is configured.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

from .usage import CURRENCY_PATTERN


class ConfigError(ValueError):
    """An environment-derived configuration value is invalid."""


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_positive_int(name: str, default: int) -> int:
    """A strict positive integer: a typo must fail startup, not fall back.

    HNSW knobs change the recall/latency trade-off silently if a bad value is
    treated as the default, so an unset variable takes ``default`` but a set
    one must parse and be at least 1.
    """

    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        value = int(raw)
    except ValueError as error:
        raise ConfigError(f"{name} must be an integer >= 1") from error
    if value < 1:
        raise ConfigError(f"{name} must be an integer >= 1")
    return value


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _env_strict_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError as error:
        raise ValueError(f"{name} must be an integer") from error


def _env_strict_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        value = float(raw)
    except ValueError as error:
        raise ValueError(f"{name} must be a number") from error
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return value


def _env_list(name: str, default: Tuple[str, ...] = ()) -> Tuple[str, ...]:
    raw = os.getenv(name)
    if raw is None:
        return default
    return tuple(item.strip() for item in raw.split(",") if item.strip())


def _env_json_list(name: str) -> Tuple[str, ...]:
    """Parse a JSON array of strings, e.g. redaction regexes.

    A JSON array (not a comma-separated string) keeps regexes that contain a
    comma intact, so ``\\d{2,3}`` is one pattern instead of ``\\d{2`` plus
    ``3}``. Invalid JSON fails startup instead of silently compiling a
    different expression than the operator wrote.
    """

    raw = os.getenv(name)
    if not raw or not raw.strip():
        return ()
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as error:
        raise ValueError(f"{name} must be valid JSON: {error}")
    if not isinstance(parsed, list) or not all(
        isinstance(item, str) for item in parsed
    ):
        raise ValueError(f"{name} must be a JSON array of strings")
    return tuple(item for item in parsed if item.strip())


def _env_str_map(name: str) -> Tuple[Tuple[str, str], ...]:
    """Parse a JSON object of string -> string, e.g. OpenAI model names."""

    raw = os.getenv(name)
    if not raw or not raw.strip():
        return ()
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as error:
        raise ValueError(f"{name} must be valid JSON: {error}")
    if not isinstance(parsed, dict):
        raise ValueError(f"{name} must be a JSON object")
    result = []
    for key, value in parsed.items():
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name}[{key!r}] must be a character id string")
        result.append((str(key), value.strip()))
    return tuple(result)


def _env_json_object(name: str) -> Dict[str, Tuple[str, ...]]:
    """Parse a JSON object of string -> list, e.g. tenant allowlists."""

    raw = os.getenv(name)
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as error:
        raise ValueError(f"{name} must be valid JSON: {error}")
    if not isinstance(parsed, dict):
        raise ValueError(f"{name} must be a JSON object")
    result: Dict[str, Tuple[str, ...]] = {}
    for key, value in parsed.items():
        if not isinstance(value, list) or not all(
            isinstance(item, str) for item in value
        ):
            raise ValueError(f"{name}[{key!r}] must be a list of strings")
        result[str(key)] = tuple(item for item in value if item)
    return result


def _env_headers(name: str) -> Tuple[Tuple[str, str], ...]:
    raw = os.getenv(name)
    if not raw:
        return ()
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as error:
        raise ValueError(f"{name} must be a JSON object: {error}")
    if not isinstance(parsed, dict):
        raise ValueError(f"{name} must be a JSON object")
    return tuple((str(key), str(value)) for key, value in parsed.items())


@dataclass(frozen=True)
class Config:
    host: str = "127.0.0.1"
    port: int = 8787
    database_url: str = "sqlite:///lares.db"
    #: ``off`` stores message text as written; ``seal`` requires LARES_CIPHER=aead.
    at_rest_mode: str = "off"
    token: Optional[str] = None
    auth_secret: Optional[str] = None
    github_client_id: str = ""
    github_client_secret: str = field(default="", repr=False)
    github_origin: str = ""
    log_level: str = "INFO"
    log_json: bool = True
    rate_limit_per_minute: int = 120
    rate_limit_burst: int = 40
    max_body_bytes: int = 1_000_000
    idempotency_ttl: int = 24 * 3600
    idempotency_lease: float = 60.0
    stripe_webhook_secret: Optional[str] = None
    webhook_tolerance: int = 300
    oidc_issuer: Optional[str] = None
    oidc_audience: Optional[str] = None
    oidc_jwks_url: Optional[str] = None
    oidc_discovery_url: Optional[str] = None
    oidc_tenant_claim: str = "tenant_id"
    oidc_roles_claim: str = "roles"
    oidc_default_tenant: str = "default"
    oidc_default_roles: Tuple[str, ...] = ("member",)
    oidc_algorithms: Tuple[str, ...] = ("RS256",)
    oidc_timeout: float = 5.0
    allowed_origins: Tuple[str, ...] = ()
    model_base_url: Optional[str] = None
    model_api_key: Optional[str] = None
    model_name: str = "deepseek-chat"
    model_timeout: float = 30.0
    #: Upper bound on one reply. A companion answer is routinely longer than
    #: the old hard-coded 512 tokens, and a cut reply is indistinguishable from
    #: a finished one unless the provider's ``finish_reason`` is checked.
    model_max_tokens: int = 2048
    #: Optional bounded continuation when a provider stops at the output
    #: budget. ``0`` keeps the honest failure (the default); each unit is one
    #: extra provider call, and the whole assembled reply is screened once.
    model_continuations: int = 0
    model_retries: int = 2
    model_retry_backoff: float = 0.2
    model_fallback_base_url: Optional[str] = None
    model_fallback_api_key: Optional[str] = None
    model_fallback_name: Optional[str] = None
    #: Production contract: refuse to serve the deterministic demo when no
    #: provider is configured. Off by default so local play and tests keep
    #: working; a partial provider config (one of base/key) always fails closed.
    model_required: bool = False
    stream_include_usage: bool = True
    #: Bounds for the SSE replay window (#858). The local window and the
    #: shared ``stream_frames`` retention use the TTL and per-turn frame cap.
    stream_replay_ttl: float = 300.0
    stream_replay_max_frames: int = 1024
    stream_replay_max_turns: int = 64
    fixture_dir: str = "tests/fixtures/chat"
    fixture_mode: str = "off"
    usage_ledger: bool = False
    budget_mode: str = "off"
    budget_period: str = "month"
    budget_tenant_micros: int = 0
    budget_character_micros: int = 0
    budget_cache_seconds: float = 2.0
    budget_currency: str = "usd"
    embedding_base_url: Optional[str] = None
    embedding_api_key: Optional[str] = None
    embedding_model: Optional[str] = None
    embedding_dim: int = 256
    embedding_timeout: float = 5.0
    #: pgvector HNSW build/query knobs (#16 P14e, #869). ``m`` and
    #: ``ef_construction`` shape the index built by ``lares db reindex
    #: --index``; ``ef_search`` is applied per query and ``ef_search_max`` caps
    #: adaptive escalation in ``embeddings verify``.
    embedding_hnsw_m: int = 16
    embedding_hnsw_ef_construction: int = 64
    embedding_hnsw_ef_search: int = 40
    embedding_hnsw_ef_search_max: int = 200
    voice_scene_embeddings: bool = False
    async_extraction: bool = False
    trace_enabled: bool = True
    trace_sample_rate: float = 1.0
    trace_attribute_allowlist: Tuple[str, ...] = ()
    trace_tenant_attribute_allowlists: Tuple[
        Tuple[str, Tuple[str, ...]], ...
    ] = ()
    trace_redact_patterns: Tuple[str, ...] = ()
    otlp_endpoint: Optional[str] = None
    otlp_service_name: str = "lares"
    otlp_timeout: float = 5.0
    otlp_headers: Tuple[Tuple[str, str], ...] = ()
    history_max_chars: int = 2400
    #: One token budget for the whole turn (persona/canon, relics, history and
    #: the user turn). ``None`` keeps the legacy ``history_max_chars`` cap.
    context_budget_tokens: Optional[int] = None
    #: #27 P24c: characters opted into prompt exemplar injection; empty keeps
    #: every prompt prompt-only. Rollout is an explicit per-character review.
    voice_exemplar_characters: Tuple[str, ...] = ()
    voice_exemplar_max_tokens: int = 256
    #: Token budget one turn's world-knowledge section may spend (#30 P27b).
    #: ``0`` keeps the section off; the default fits a few dozen short facts.
    world_fact_max_tokens: int = 512
    openai_models: Tuple[Tuple[str, str], ...] = ()
    maintenance_interval: float = 6 * 3600
    consolidation_min_age_days: float = 14.0
    retention_days: float = 90.0
    #: #55: accepted write-tool calls per turn before the tool answers
    #: ``capped``. The cap stops an agent loop; ``0`` disables tool writes.
    tool_writes_per_turn: int = 3
    #: #628: adult gate for companion features. ``off`` keeps the historical
    #: behaviour; ``require`` fails closed unless a stored vendor verification
    #: says the subject is an unexpired adult for the active regional matrix.
    age_gate_mode: str = "off"
    age_region: str = "US"
    age_matrix_path: Optional[str] = None
    #: #30: the output-side knowledge guard. ``off`` never reads the hidden
    #: set, ``audit`` records the decision and delivers, ``block`` withholds a
    #: reply that states a fact the character may not know.
    world_spoiler_guard: str = "block"
    #: Upper bound on the hidden facts one reply is scanned against.
    world_spoiler_max_facts: int = 500

    @classmethod
    def from_env(cls) -> "Config":
        origins = tuple(
            origin.strip()
            for origin in os.getenv("LARES_ALLOWED_ORIGINS", "").split(",")
            if origin.strip()
        )
        budget_mode = os.getenv("LARES_BUDGET_MODE", "off").strip().lower()
        if budget_mode not in ("off", "observe", "reject"):
            raise ValueError(
                "LARES_BUDGET_MODE must be off, observe, or reject"
            )
        # At-rest sealing is a data-shape change: an unknown value must stop
        # startup instead of silently leaving rows in plaintext.
        at_rest_mode = os.getenv("LARES_AT_REST", "off").strip().lower()
        if at_rest_mode not in ("off", "seal"):
            raise ValueError("LARES_AT_REST must be off or seal")
        budget_period = os.getenv("LARES_BUDGET_PERIOD", "month").strip().lower()
        if budget_period not in ("day", "month", "total"):
            raise ValueError(
                "LARES_BUDGET_PERIOD must be day, month, or total"
            )
        # A budget limit is a number in one currency; a typo here would make
        # the guard count the wrong rows, so it fails at startup.
        budget_currency = (
            os.getenv("LARES_BUDGET_CURRENCY", "usd").strip().lower()
        )
        # One definition of "a currency code" lives in usage.py; a second
        # regex here would drift from it.
        if not CURRENCY_PATTERN.match(budget_currency):
            raise ValueError(
                "LARES_BUDGET_CURRENCY must be a three-letter ISO code"
            )
        # #69: an unknown fixture mode must fail here, at startup, not on the
        # first chat call -- a typo that silently reverted to `off` would let a
        # recorded scenario quietly go back to the live gateway.
        fixture_mode = os.getenv("LARES_FIXTURE_MODE", "off").strip().lower()
        if fixture_mode not in ("off", "record", "replay"):
            raise ValueError("LARES_FIXTURE_MODE must be off, record, or replay")
        age_gate_mode = os.getenv("LARES_AGE_GATE", "off").strip().lower()
        if age_gate_mode not in ("off", "require"):
            raise ValueError("LARES_AGE_GATE must be off or require")
        age_region = os.getenv("LARES_AGE_REGION", "US").strip().upper()
        # #30: an unknown mode must fail here, at startup, not on the first
        # chat call -- a typo that silently reverted to ``off`` would turn the
        # output-side knowledge guard into a comment.
        world_spoiler_guard = os.getenv(
            "LARES_WORLD_SPOILER_GUARD", "block"
        ).strip().lower()
        if world_spoiler_guard not in ("off", "audit", "block"):
            raise ValueError(
                "LARES_WORLD_SPOILER_GUARD must be off, audit, or block"
            )
        world_spoiler_max_facts = _env_int("LARES_WORLD_SPOILER_MAX_FACTS", 500)
        if world_spoiler_max_facts < 1:
            raise ValueError("LARES_WORLD_SPOILER_MAX_FACTS must be at least 1")
        stream_replay_ttl = _env_strict_float(
            "LARES_STREAM_REPLAY_TTL", 300.0
        )
        if stream_replay_ttl <= 0:
            raise ValueError("LARES_STREAM_REPLAY_TTL must be greater than 0")
        stream_replay_max_frames = _env_strict_int(
            "LARES_STREAM_REPLAY_MAX_FRAMES", 1024
        )
        if stream_replay_max_frames < 1:
            raise ValueError(
                "LARES_STREAM_REPLAY_MAX_FRAMES must be at least 1"
            )
        stream_replay_max_turns = _env_strict_int(
            "LARES_STREAM_REPLAY_MAX_TURNS", 64
        )
        if stream_replay_max_turns < 1:
            raise ValueError(
                "LARES_STREAM_REPLAY_MAX_TURNS must be at least 1"
            )
        hnsw_ef_search = _env_positive_int("LARES_EMBEDDING_HNSW_EF_SEARCH", 40)
        hnsw_ef_search_max = _env_positive_int(
            "LARES_EMBEDDING_HNSW_EF_SEARCH_MAX", 200
        )
        if hnsw_ef_search_max < hnsw_ef_search:
            raise ConfigError(
                "LARES_EMBEDDING_HNSW_EF_SEARCH_MAX must be >= "
                "LARES_EMBEDDING_HNSW_EF_SEARCH"
            )
        return cls(
            host=os.getenv("LARES_HOST", "127.0.0.1"),
            port=_env_int("LARES_PORT", 8787),
            database_url=os.getenv("LARES_DATABASE_URL", "sqlite:///lares.db"),
            token=os.getenv("LARES_TOKEN") or None,
            auth_secret=os.getenv("LARES_AUTH_SECRET") or None,
            github_client_id=os.getenv("LARES_GITHUB_CLIENT_ID", ""),
            github_client_secret=os.getenv("LARES_GITHUB_CLIENT_SECRET", ""),
            github_origin=os.getenv("LARES_GITHUB_ORIGIN", ""),
            log_level=os.getenv("LARES_LOG_LEVEL", "INFO"),
            log_json=_env_bool("LARES_LOG_JSON", True),
            rate_limit_per_minute=_env_int("LARES_RATE_LIMIT_PER_MINUTE", 120),
            rate_limit_burst=_env_int("LARES_RATE_LIMIT_BURST", 40),
            max_body_bytes=_env_int("LARES_MAX_BODY_BYTES", 1_000_000),
            idempotency_ttl=_env_int("LARES_IDEMPOTENCY_TTL", 24 * 3600),
            idempotency_lease=_env_float("LARES_IDEMPOTENCY_LEASE", 60.0),
            stripe_webhook_secret=os.getenv("LARES_STRIPE_WEBHOOK_SECRET") or None,
            webhook_tolerance=_env_int("LARES_WEBHOOK_TOLERANCE", 300),
            oidc_issuer=os.getenv("LARES_OIDC_ISSUER") or None,
            oidc_audience=os.getenv("LARES_OIDC_AUDIENCE") or None,
            oidc_jwks_url=os.getenv("LARES_OIDC_JWKS_URL") or None,
            oidc_discovery_url=os.getenv("LARES_OIDC_DISCOVERY_URL") or None,
            oidc_tenant_claim=os.getenv("LARES_OIDC_TENANT_CLAIM", "tenant_id"),
            oidc_roles_claim=os.getenv("LARES_OIDC_ROLES_CLAIM", "roles"),
            oidc_default_tenant=os.getenv("LARES_OIDC_DEFAULT_TENANT", "default"),
            oidc_default_roles=tuple(
                role.strip()
                for role in os.getenv("LARES_OIDC_DEFAULT_ROLES", "member").split(",")
                if role.strip()
            ),
            oidc_algorithms=tuple(
                algorithm.strip()
                for algorithm in os.getenv("LARES_OIDC_ALGORITHMS", "RS256").split(",")
                if algorithm.strip()
            ),
            oidc_timeout=_env_float("LARES_OIDC_TIMEOUT", 5.0),
            allowed_origins=origins,
            model_base_url=os.getenv("LARES_MODEL_BASE_URL") or None,
            model_api_key=os.getenv("LARES_MODEL_API_KEY") or None,
            model_name=os.getenv("LARES_MODEL_NAME", "deepseek-chat"),
            model_timeout=_env_float("LARES_MODEL_TIMEOUT", 30.0),
            model_max_tokens=max(1, _env_int("LARES_MODEL_MAX_TOKENS", 2048)),
            model_continuations=max(
                0, min(8, _env_int("LARES_MODEL_CONTINUATIONS", 0))
            ),
            model_retries=max(0, _env_int("LARES_MODEL_RETRIES", 2)),
            model_retry_backoff=max(0.0, _env_float("LARES_MODEL_RETRY_BACKOFF", 0.2)),
            model_fallback_base_url=os.getenv("LARES_MODEL_FALLBACK_BASE_URL") or None,
            model_fallback_api_key=os.getenv("LARES_MODEL_FALLBACK_API_KEY") or None,
            model_fallback_name=os.getenv("LARES_MODEL_FALLBACK_NAME") or None,
            model_required=_env_bool("LARES_MODEL_REQUIRED", False),
            stream_include_usage=_env_bool("LARES_STREAM_INCLUDE_USAGE", True),
            stream_replay_ttl=stream_replay_ttl,
            stream_replay_max_frames=stream_replay_max_frames,
            stream_replay_max_turns=stream_replay_max_turns,
            fixture_dir=os.getenv("LARES_FIXTURE_DIR") or "tests/fixtures/chat",
            fixture_mode=fixture_mode,
            usage_ledger=_env_bool("LARES_USAGE_LEDGER", False),
            at_rest_mode=at_rest_mode,
            budget_mode=budget_mode,
            budget_period=budget_period,
            budget_tenant_micros=max(
                0, _env_int("LARES_BUDGET_TENANT_MICROS", 0)
            ),
            budget_character_micros=max(
                0, _env_int("LARES_BUDGET_CHARACTER_MICROS", 0)
            ),
            budget_cache_seconds=max(
                0.0, _env_float("LARES_BUDGET_CACHE_SECONDS", 2.0)
            ),
            budget_currency=budget_currency,
            async_extraction=_env_bool("LARES_ASYNC_EXTRACTION", False),
            trace_enabled=_env_bool("LARES_TRACE_ENABLED", True),
            trace_sample_rate=min(
                1.0, max(0.0, _env_float("LARES_TRACE_SAMPLE_RATE", 1.0))
            ),
            trace_attribute_allowlist=_env_list("LARES_TRACE_ATTRIBUTE_ALLOWLIST"),
            trace_tenant_attribute_allowlists=tuple(
                sorted(
                    _env_json_object("LARES_TRACE_TENANT_ATTRIBUTE_ALLOWLIST").items()
                )
            ),
            trace_redact_patterns=_env_json_list("LARES_TRACE_REDACT_PATTERNS"),
            otlp_endpoint=os.getenv("LARES_OTLP_ENDPOINT") or None,
            otlp_service_name=os.getenv("LARES_OTLP_SERVICE_NAME", "lares"),
            otlp_timeout=max(0.1, _env_float("LARES_OTLP_TIMEOUT", 5.0)),
            otlp_headers=_env_headers("LARES_OTLP_HEADERS"),
            history_max_chars=_env_int("LARES_HISTORY_MAX_CHARS", 2400),
            context_budget_tokens=_env_int("LARES_CONTEXT_BUDGET_TOKENS", 0) or None,
            voice_exemplar_characters=_env_list("LARES_VOICE_EXEMPLAR_CHARACTERS"),
            voice_exemplar_max_tokens=max(
                0, _env_int("LARES_VOICE_EXEMPLAR_MAX_TOKENS", 256)
            ),
            world_fact_max_tokens=_env_int("LARES_WORLD_FACT_MAX_TOKENS", 512),
            openai_models=_env_str_map("LARES_OPENAI_MODELS"),
            maintenance_interval=_env_float("LARES_MAINTENANCE_INTERVAL", 6 * 3600),
            consolidation_min_age_days=_env_float(
                "LARES_CONSOLIDATION_MIN_AGE_DAYS", 14.0
            ),
            embedding_base_url=os.getenv("LARES_EMBEDDING_BASE_URL") or None,
            embedding_api_key=os.getenv("LARES_EMBEDDING_API_KEY") or None,
            embedding_model=os.getenv("LARES_EMBEDDING_MODEL") or None,
            embedding_dim=max(16, _env_int("LARES_EMBEDDING_DIM", 256)),
            embedding_timeout=max(0.1, _env_float("LARES_EMBEDDING_TIMEOUT", 5.0)),
            embedding_hnsw_m=_env_positive_int("LARES_EMBEDDING_HNSW_M", 16),
            embedding_hnsw_ef_construction=_env_positive_int(
                "LARES_EMBEDDING_HNSW_EF_CONSTRUCTION", 64
            ),
            embedding_hnsw_ef_search=hnsw_ef_search,
            embedding_hnsw_ef_search_max=hnsw_ef_search_max,
            voice_scene_embeddings=_env_bool("LARES_VOICE_SCENE_EMBEDDINGS", False),
            retention_days=max(0.0, _env_float("LARES_RETENTION_DAYS", 90.0)),
            tool_writes_per_turn=max(
                0, _env_int("LARES_TOOL_WRITES_PER_TURN", 3)
            ),
            age_gate_mode=age_gate_mode,
            age_region=age_region,
            age_matrix_path=os.getenv("LARES_AGE_MATRIX") or None,
            world_spoiler_guard=world_spoiler_guard,
            world_spoiler_max_facts=world_spoiler_max_facts,
        )

    @property
    def oidc_configured(self) -> bool:
        return bool(self.oidc_issuer and self.oidc_audience)

    @property
    def policy_version(self) -> str:
        """The grounding policy version this build evaluates against.

        Single source: the module constant the grounding evaluator stamps on
        its own records. Decision records read the version through here, so
        there is no second copy of the literal to drift, and bumping the
        policy is a change in :mod:`lares.grounding` only.
        """

        from .grounding import GROUNDING_POLICY_VERSION

        return str(GROUNDING_POLICY_VERSION)

    @property
    def is_postgres(self) -> bool:
        return self.database_url.startswith(("postgresql://", "postgres://"))

    @property
    def sqlite_path(self) -> str:
        """Resolve a SQLite URL to a path; ``memory`` means in-memory."""

        url = self.database_url.strip()
        if url in ("memory", ":memory:", "sqlite:///:memory:"):
            return ":memory:"
        if url.startswith("sqlite:///"):
            return url[len("sqlite:///") :]
        return url
