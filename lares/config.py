"""Environment-driven configuration.

Everything is optional and has a safe default. The service is loopback-first and
only reaches a model provider when ``LARES_MODEL_BASE_URL`` is configured.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional, Tuple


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


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


@dataclass(frozen=True)
class Config:
    host: str = "127.0.0.1"
    port: int = 8787
    database_url: str = "sqlite:///lares.db"
    token: Optional[str] = None
    auth_secret: Optional[str] = None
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
    model_retries: int = 2
    model_retry_backoff: float = 0.2
    model_fallback_base_url: Optional[str] = None
    model_fallback_api_key: Optional[str] = None
    model_fallback_name: Optional[str] = None
    stream_include_usage: bool = True
    usage_ledger: bool = False
    budget_mode: str = "off"
    budget_period: str = "month"
    budget_tenant_micros: int = 0
    budget_character_micros: int = 0
    budget_cache_seconds: float = 2.0
    embedding_base_url: Optional[str] = None
    embedding_api_key: Optional[str] = None
    embedding_model: Optional[str] = None
    embedding_dim: int = 256
    embedding_timeout: float = 5.0
    async_extraction: bool = False
    trace_enabled: bool = True
    history_max_chars: int = 2400
    maintenance_interval: float = 6 * 3600
    consolidation_min_age_days: float = 14.0
    retention_days: float = 90.0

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
        budget_period = os.getenv("LARES_BUDGET_PERIOD", "month").strip().lower()
        if budget_period not in ("day", "month", "total"):
            raise ValueError(
                "LARES_BUDGET_PERIOD must be day, month, or total"
            )
        return cls(
            host=os.getenv("LARES_HOST", "127.0.0.1"),
            port=_env_int("LARES_PORT", 8787),
            database_url=os.getenv("LARES_DATABASE_URL", "sqlite:///lares.db"),
            token=os.getenv("LARES_TOKEN") or None,
            auth_secret=os.getenv("LARES_AUTH_SECRET") or None,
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
            model_retries=max(0, _env_int("LARES_MODEL_RETRIES", 2)),
            model_retry_backoff=max(0.0, _env_float("LARES_MODEL_RETRY_BACKOFF", 0.2)),
            model_fallback_base_url=os.getenv("LARES_MODEL_FALLBACK_BASE_URL") or None,
            model_fallback_api_key=os.getenv("LARES_MODEL_FALLBACK_API_KEY") or None,
            model_fallback_name=os.getenv("LARES_MODEL_FALLBACK_NAME") or None,
            stream_include_usage=_env_bool("LARES_STREAM_INCLUDE_USAGE", True),
            usage_ledger=_env_bool("LARES_USAGE_LEDGER", False),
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
            async_extraction=_env_bool("LARES_ASYNC_EXTRACTION", False),
            trace_enabled=_env_bool("LARES_TRACE_ENABLED", True),
            history_max_chars=_env_int("LARES_HISTORY_MAX_CHARS", 2400),
            maintenance_interval=_env_float("LARES_MAINTENANCE_INTERVAL", 6 * 3600),
            consolidation_min_age_days=_env_float(
                "LARES_CONSOLIDATION_MIN_AGE_DAYS", 14.0
            ),
            embedding_base_url=os.getenv("LARES_EMBEDDING_BASE_URL") or None,
            embedding_api_key=os.getenv("LARES_EMBEDDING_API_KEY") or None,
            embedding_model=os.getenv("LARES_EMBEDDING_MODEL") or None,
            embedding_dim=max(16, _env_int("LARES_EMBEDDING_DIM", 256)),
            embedding_timeout=max(0.1, _env_float("LARES_EMBEDDING_TIMEOUT", 5.0)),
            retention_days=max(0.0, _env_float("LARES_RETENTION_DAYS", 90.0)),
        )

    @property
    def oidc_configured(self) -> bool:
        return bool(self.oidc_issuer and self.oidc_audience)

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
