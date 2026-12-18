"""Composition root for the service and workers.

Keep construction in one place so the API process and the scheduler process use
the same repository, gateway, and policy configuration.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

from .age import AgeGate, load_matrix
from .atrest import (
    SealedApprovals,
    SealedMemories,
    SealedMessages,
    SealedTraces,
    build_at_rest,
)
from .budget import BudgetGuard
from .config import Config
from .embeddings import build_provider
from .llm import build_gateway
from .observability import Metrics
from .otlp import OtlpExporter
from .repository import Repository, SqliteRepository
from .service import App
from .tracing import configure_redaction
from .usage import PriceBook, UsageRecorder

_log = logging.getLogger(__name__)


def build_oidc_verifier(config: Config):
    if not config.oidc_configured:
        return None
    from .oidc import OIDCConfig, OIDCVerifier

    return OIDCVerifier(
        OIDCConfig(
            issuer=config.oidc_issuer or "",
            audience=config.oidc_audience or "",
            jwks_url=config.oidc_jwks_url,
            discovery_url=config.oidc_discovery_url,
            algorithms=config.oidc_algorithms,
            tenant_claim=config.oidc_tenant_claim,
            roles_claim=config.oidc_roles_claim,
            default_tenant=config.oidc_default_tenant,
            default_roles=config.oidc_default_roles,
            timeout=config.oidc_timeout,
        )
    )


def build_raw_repository(
    config: Optional[Config] = None, *, at_rest: Optional[Any] = None
) -> Repository:
    """The adapter without the sealing wrappers.

    ``crypto check`` reads raw columns on purpose: it must count sealed bytes
    without opening them, which keeps it usable after a key shred.
    """

    config = config or Config.from_env()
    if config.is_postgres:
        from .postgres import PostgresRepository

        return PostgresRepository(
            config.database_url,
            at_rest=at_rest,
            embedding_hnsw_ef_search=config.embedding_hnsw_ef_search,
        )
    return SqliteRepository(config.sqlite_path, at_rest=at_rest)


def build_repository(
    config: Optional[Config] = None, *, metrics: Optional[Metrics] = None
) -> Repository:
    config = config or Config.from_env()
    # The seam is built before the adapter because trace spans are sealed
    # inside the adapter (their merge has to stay atomic), while message,
    # memory, and trace-preview text are sealed by wrappers above it.
    at_rest = build_at_rest(config, metrics=metrics)
    seam = at_rest if at_rest.enabled else None
    repository = build_raw_repository(config, at_rest=seam)
    if not at_rest.enabled:
        return repository
    # Message text is sealed here, at the storage boundary, so every route --
    # including a branch copy or a DSAR export added later -- sees plaintext
    # and stores ciphertext (P46b-2a).
    return SealedApprovals(
        SealedTraces(
            SealedMemories(SealedMessages(repository, at_rest), at_rest), at_rest
        ),
        at_rest,
    )


def build_app(config: Optional[Config] = None, *, token: Optional[str] = None) -> App:
    config = config or Config.from_env()
    configure_redaction(config.trace_redact_patterns)
    metrics = Metrics()
    repository = build_repository(config, metrics=metrics)
    exporter = None
    if config.otlp_endpoint:
        try:
            exporter = OtlpExporter(
                config.otlp_endpoint,
                service_name=config.otlp_service_name,
                timeout=config.otlp_timeout,
                headers=dict(config.otlp_headers),
                attribute_allowlist=config.trace_attribute_allowlist
                or (),
                tenant_allowlists=dict(config.trace_tenant_attribute_allowlists),
                metrics=metrics,
            )
        except Exception as error:
            # Export is an optional mirror. A collector adapter that cannot
            # start must fail closed to the local store, not take the API down.
            _log.warning(
                "OTLP exporter disabled: %s", type(error).__name__
            )
            exporter = None
    # Load the effective-dated book once at startup. Future-dated cards
    # activate by billing instant without a deploy; editing a card that is
    # already in force takes effect on the next process start.
    price_book = PriceBook(entries=repository.list_model_prices())
    budget = BudgetGuard(
        repository,
        mode=config.budget_mode,
        period=config.budget_period,
        tenant_limit_micros=config.budget_tenant_micros,
        character_limit_micros=config.budget_character_micros,
        cache_seconds=config.budget_cache_seconds,
        currency=config.budget_currency,
        price_book=price_book,
    )
    # Enforcement reads the ledger, so a budget implies metering even when the
    # operator left the ledger flag off.
    meter_usage = config.usage_ledger or budget.enabled
    usage_recorder = (
        UsageRecorder(repository, price_book=price_book, on_record=budget.record)
        if meter_usage
        else None
    )
    # #628: an opt-in adult gate. Building it here means an invalid matrix
    # fails startup instead of letting the first companion turn decide against
    # a half-read policy.
    age_gate = None
    if config.age_gate_mode == "require":
        age_gate = AgeGate(
            repository,
            matrix=load_matrix(config.age_matrix_path),
            region=config.age_region,
        )
    return App(
        token=config.token if token is None else token,
        auth_secret=config.auth_secret,
        stripe_webhook_secret=config.stripe_webhook_secret,
        webhook_tolerance=config.webhook_tolerance,
        oidc_verifier=build_oidc_verifier(config),
        repository=repository,
        gateway=build_gateway(config, usage_recorder=usage_recorder),
        budget=budget if budget.enabled else None,
        async_extraction=config.async_extraction,
        trace_enabled=config.trace_enabled,
        trace_sample_rate=config.trace_sample_rate,
        trace_exporter=exporter,
        metrics=metrics,
        history_max_chars=config.history_max_chars,
        voice_exemplar_characters=config.voice_exemplar_characters,
        voice_exemplar_max_tokens=config.voice_exemplar_max_tokens,
        openai_models=dict(config.openai_models),
        consolidation_min_age_days=config.consolidation_min_age_days,
        retention_days=config.retention_days,
        tool_writes_per_turn=config.tool_writes_per_turn,
        embedding_provider=build_provider(config),
        policy_version=config.policy_version,
        model_version=config.model_name,
        age_gate=age_gate,
        model_required=config.model_required,
        # The upload route refuses while this mode is ``seal``; pass the same
        # config the repository seam was built from, so an embedder that
        # constructs ``Config(at_rest_mode="seal")`` cannot slip past an env
        # read that still says ``off``.
        at_rest_mode=config.at_rest_mode,
        world_spoiler_guard=config.world_spoiler_guard,
        world_spoiler_max_facts=config.world_spoiler_max_facts,
        world_fact_max_tokens=config.world_fact_max_tokens,
    )
