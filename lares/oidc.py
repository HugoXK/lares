"""OIDC/JWKS bearer verification.

Production identity: verify an RS256 (or configured) JWT against the provider's
JWKS and map claims to a Lares principal. The optional dependency is
``PyJWT[crypto]``; the HMAC session path stays available for development.
"""

from __future__ import annotations

import json
import urllib.request
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

from .errors import LaresError, Unauthorized


@dataclass
class OIDCConfig:
    issuer: str
    audience: str
    jwks_url: Optional[str] = None
    discovery_url: Optional[str] = None
    algorithms: Tuple[str, ...] = ("RS256",)
    tenant_claim: str = "tenant_id"
    roles_claim: str = "roles"
    default_tenant: str = "default"
    default_roles: Tuple[str, ...] = ("member",)
    cache_ttl: int = 300
    timeout: float = 5.0


class OIDCVerifier:
    def __init__(self, config: OIDCConfig) -> None:
        self.config = config
        self._jwks_url = config.jwks_url
        self._client: Optional[Any] = None

    def _resolve_jwks_url(self) -> str:
        if self._jwks_url:
            return self._jwks_url
        discovery = (
            self.config.discovery_url
            or self.config.issuer.rstrip("/") + "/.well-known/openid-configuration"
        )
        try:
            with urllib.request.urlopen(
                discovery, timeout=self.config.timeout
            ) as response:
                document = json.loads(response.read().decode("utf-8"))
            self._jwks_url = str(document["jwks_uri"])
        except Exception as error:
            # urlopen *raises* HTTPError instead of returning a response, so the
            # `with` above never closes it: one leaked socket per unauthenticated
            # request while the provider answers 5xx (fd-exhaustion path).
            close = getattr(error, "close", None)
            if callable(close):
                close()
            raise Unauthorized(
                "OIDC discovery failed", code="oidc_discovery_failed"
            ) from error
        return self._jwks_url

    def _jwks_client(self) -> Any:
        if self._client is None:
            try:
                from jwt import PyJWKClient
            except ImportError as error:  # pragma: no cover - optional dependency
                raise RuntimeError(
                    "OIDC verification requires 'PyJWT[crypto]'; "
                    "install with: pip install 'lares[oidc]'"
                ) from error
            self._client = PyJWKClient(self._resolve_jwks_url())
        return self._client

    def verify(self, token: str) -> Dict[str, Any]:
        try:
            import jwt
        except ImportError as error:  # pragma: no cover - optional dependency
            raise RuntimeError(
                "OIDC verification requires 'PyJWT[crypto]'; "
                "install with: pip install 'lares[oidc]'"
            ) from error

        try:
            signing_key = self._jwks_client().get_signing_key_from_jwt(token)
            payload = jwt.decode(
                token,
                signing_key.key,
                algorithms=list(self.config.algorithms),
                audience=self.config.audience,
                issuer=self.config.issuer,
                options={"require": ["exp", "iss", "aud", "sub"]},
            )
        except LaresError:
            raise
        except Exception as error:
            raise Unauthorized(
                "invalid OIDC token", code="oidc_token_invalid"
            ) from error

        tenant_id = str(
            payload.get(self.config.tenant_claim) or self.config.default_tenant
        )
        raw_roles = payload.get(self.config.roles_claim)
        if isinstance(raw_roles, str):
            roles = [raw_roles]
        elif isinstance(raw_roles, (list, tuple)):
            roles = [str(role) for role in raw_roles]
        else:
            roles = list(self.config.default_roles)

        return {
            "sub": str(payload.get("sub")),
            "tenant_id": tenant_id,
            "roles": roles or list(self.config.default_roles),
            "mode": "oidc",
            "issuer": payload.get("iss"),
            "claims": payload,
        }
