"""Bearer authentication.

Two modes are supported:

- a static ``LARES_TOKEN`` for local development and machine-to-machine calls;
- HMAC-signed session tokens issued by ``POST /v1/auth/session``.

Signed tokens are stateless: ``v1.<base64url(payload)>.<base64url(hmac)>``.
"""

from __future__ import annotations

import base64
import contextvars
import hashlib
import hmac
import json
import time
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

from . import apikeys
from .errors import Forbidden, Unauthorized

ROLES = ("member", "admin")

principal_var: contextvars.ContextVar[Dict[str, Any]] = contextvars.ContextVar(
    "lares_principal", default={}
)


def set_principal(principal: Dict[str, Any]) -> contextvars.Token:
    return principal_var.set(principal)


def reset_principal(token: contextvars.Token) -> None:
    principal_var.reset(token)


def current_principal() -> Dict[str, Any]:
    return principal_var.get() or {}


def current_tenant() -> str:
    return str(current_principal().get("tenant_id") or "default")


def current_roles() -> Sequence[str]:
    roles = current_principal().get("roles") or []
    return roles if isinstance(roles, (list, tuple)) else []


def require_role(role: str) -> None:
    if role not in current_roles():
        raise Forbidden(f"role '{role}' is required")


def require_scope(scope: str) -> None:
    """Require ``scope`` on a key principal; no-op without a ``scopes`` list."""

    principal = current_principal()
    scopes = principal.get("scopes")
    if scopes is None:
        return
    held = scopes if isinstance(scopes, (list, tuple)) else []
    if "admin" in current_roles() or "admin" in held or scope in held:
        return
    raise Forbidden(f"scope '{scope}' is required", extra={"required_scope": scope})


def _b64encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64decode(data: str) -> bytes:
    padding = "=" * (-len(data) % 4)
    return base64.urlsafe_b64decode(data + padding)


def sign_session(
    user_id: str,
    secret: str,
    *,
    ttl: int = 24 * 3600,
    tenant_id: str = "default",
    roles: Sequence[str] = ("member",),
    now: Optional[float] = None,
) -> Tuple[str, int]:
    """Return ``(token, expires_at)`` for ``user_id``."""

    issued = int(time.time() if now is None else now)
    payload = {
        "sub": user_id,
        "iat": issued,
        "exp": issued + int(ttl),
        "tenant_id": str(tenant_id or "default"),
        "roles": list(roles),
    }
    body = _b64encode(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
    signature = hmac.new(secret.encode("utf-8"), body.encode("ascii"), hashlib.sha256)
    token = f"v1.{body}.{_b64encode(signature.digest())}"
    return token, payload["exp"]


def verify_session(
    token: str,
    secret: str,
    *,
    now: Optional[float] = None,
) -> Dict[str, Any]:
    """Verify a signed session token and return its payload."""

    try:
        version, body, signature = token.split(".")
    except ValueError:
        raise Unauthorized("malformed session token")

    if version != "v1":
        raise Unauthorized("unsupported session token version")

    expected = hmac.new(
        secret.encode("utf-8"), body.encode("ascii"), hashlib.sha256
    ).digest()
    try:
        provided = _b64decode(signature)
    except Exception:
        raise Unauthorized("malformed session signature")

    if not hmac.compare_digest(provided, expected):
        raise Unauthorized("invalid session signature")

    try:
        payload = json.loads(_b64decode(body).decode("utf-8"))
    except Exception:
        raise Unauthorized("malformed session payload")

    expires = int(payload.get("exp", 0))
    if expires <= int(time.time() if now is None else now):
        raise Unauthorized("session token expired")

    return payload


def bearer_token(headers: Mapping[str, str]) -> Optional[str]:
    value = headers.get("Authorization") or headers.get("authorization") or ""
    if not value.lower().startswith("bearer "):
        return None
    token = value[7:].strip()
    return token or None


def authenticate(
    headers: Mapping[str, str],
    *,
    static_token: Optional[str] = None,
    auth_secret: Optional[str] = None,
    oidc_verifier: Optional[Any] = None,
    api_key_store: Optional[Mapping[str, Mapping[str, Any]]] = None,
    api_key_resolver: Optional[Any] = None,
) -> Optional[Dict[str, Any]]:
    """Authenticate a request.

    Returns a principal dict when a token is configured and valid, ``None`` when
    authentication is disabled (no static token, signing secret, OIDC verifier
    or API-key store). HMAC session tokens start with ``v1.``; a ``lares_``
    token is resolved through ``api_key_store``; other tokens go to the OIDC
    verifier when one is configured.
    """

    if (
        not static_token
        and not auth_secret
        and oidc_verifier is None
        and api_key_store is None
        and api_key_resolver is None
    ):
        return None

    token = bearer_token(headers)
    if not token:
        raise Unauthorized("missing bearer token")

    if static_token and hmac.compare_digest(token, static_token):
        return {
            "sub": "service",
            "mode": "static",
            "tenant_id": "default",
            "roles": ["admin"],
        }

    if token.startswith(apikeys.KEY_PREFIX) and (
        api_key_store is not None or api_key_resolver is not None
    ):
        # A resolver reads the row by prefix from the database on every request,
        # so a revoke in another process is visible on the next call (#7).
        record: Optional[Mapping[str, Any]] = None
        if api_key_resolver is not None:
            record = api_key_resolver(token)
        else:
            try:
                prefix, _ = apikeys.parse_key(token)
            except ValueError:
                raise Unauthorized("malformed API key", code="invalid_key")
            record = api_key_store.get(prefix)  # type: ignore[union-attr]
        if record is None:
            raise Unauthorized("unknown API key", code="invalid_key")
        return apikeys.authenticate_api_key(
            token, {str(record.get("key_prefix")): record}
        )

    if token.startswith("v1.") and auth_secret:
        payload = verify_session(token, auth_secret)
        payload["mode"] = "session"
        payload.setdefault("tenant_id", "default")
        payload.setdefault("roles", ["member"])
        return payload

    if oidc_verifier is not None:
        return oidc_verifier.verify(token)

    if auth_secret:
        payload = verify_session(token, auth_secret)
        payload["mode"] = "session"
        payload.setdefault("tenant_id", "default")
        payload.setdefault("roles", ["member"])
        return payload

    raise Unauthorized("missing or invalid bearer token")
