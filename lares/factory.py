"""Composition root for the service and workers.

Keep construction in one place so the API process and the scheduler process use
the same repository, gateway, and policy configuration.
"""

from __future__ import annotations

from typing import Optional

from .config import Config
from .embeddings import build_provider
from .llm import build_gateway
from .repository import Repository, SqliteRepository
from .service import App
from .usage import PriceBook, UsageRecorder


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


def build_repository(config: Optional[Config] = None) -> Repository:
    config = config or Config.from_env()
    if config.is_postgres:
        from .postgres import PostgresRepository

        return PostgresRepository(config.database_url)
    return SqliteRepository(config.sqlite_path)


def build_app(config: Optional[Config] = None, *, token: Optional[str] = None) -> App:
    config = config or Config.from_env()
    repository = build_repository(config)
    usage_recorder = None
    if config.usage_ledger:
        # Load the effective-dated book once at startup. Future-dated cards
        # activate by billing instant without a deploy; editing a card that is
        # already in force takes effect on the next process start.
        price_book = PriceBook(entries=repository.list_model_prices())
        usage_recorder = UsageRecorder(repository, price_book=price_book)
    return App(
        token=config.token if token is None else token,
        auth_secret=config.auth_secret,
        stripe_webhook_secret=config.stripe_webhook_secret,
        webhook_tolerance=config.webhook_tolerance,
        oidc_verifier=build_oidc_verifier(config),
        repository=repository,
        gateway=build_gateway(config, usage_recorder=usage_recorder),
        async_extraction=config.async_extraction,
        trace_enabled=config.trace_enabled,
        history_max_chars=config.history_max_chars,
        consolidation_min_age_days=config.consolidation_min_age_days,
        retention_days=config.retention_days,
        embedding_provider=build_provider(config),
    )
