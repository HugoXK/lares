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


class ControlTokenExpired(Unauthorized):
    """A signed control token was valid but past its expiry."""


def sign_control(
    payload: Mapping[str, Any],
    secret: str,
    *,
    ttl: int = 300,
    now: Optional[float] = None,
) -> Tuple[str, int]:
    """Sign a short-lived control payload (bulk/undo confirmation).

    The format is deliberately separate from session tokens so a control token
    can never be replayed as an authenticated session.
    """

    issued = int(time.time() if now is None else now)
    body_payload = dict(payload)
    body_payload["iat"] = issued
    body_payload["exp"] = issued + int(ttl)
    body = _b64encode(
        json.dumps(body_payload, separators=(",", ":"), sort_keys=True).encode(
            "utf-8"
        )
    )
    signature = hmac.new(secret.encode("utf-8"), body.encode("ascii"), hashlib.sha256)
    token = f"c1.{body}.{_b64encode(signature.digest())}"
    return token, body_payload["exp"]


def verify_control(
    token: str,
    secret: str,
    *,
    now: Optional[float] = None,
) -> Dict[str, Any]:
    """Verify a control token and return its payload."""

    try:
        version, body, signature = token.split(".")
    except (AttributeError, ValueError):
        raise Unauthorized("malformed control token")
    if version != "c1":
        raise Unauthorized("unsupported control token version")
    expected = hmac.new(secret.encode("utf-8"), body.encode("ascii"), hashlib.sha256).digest()
    try:
        provided = _b64decode(signature)
    except Exception:
        raise Unauthorized("malformed control signature")
    if not hmac.compare_digest(provided, expected):
        raise Unauthorized("invalid control signature")
    try:
        payload = json.loads(_b64decode(body).decode("utf-8"))
    except Exception:
        raise Unauthorized("malformed control payload")
    if int(payload.get("exp", 0)) <= int(time.time() if now is None else now):
        raise ControlTokenExpired("control token expired")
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
) -> Optional[Dict[str, Any]]:
    """Authenticate a request.

    Returns a principal dict when a token is configured and valid, ``None`` when
    authentication is disabled (no static token, signing secret, or OIDC).
    HMAC session tokens start with ``v1.``; other tokens go to the OIDC
    verifier when one is configured.
    """

    if not static_token and not auth_secret and oidc_verifier is None:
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
