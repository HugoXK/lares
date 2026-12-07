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
from .errors import Forbidden, LaresError, Unauthorized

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


CONTROL_PREFIX = "c1."


class ControlTokenInvalid(LaresError):
    """A control token that is malformed, tampered with, or of unknown version.

    Deliberately not :class:`Unauthorized`: a control token is never an
    authentication credential (``authenticate`` accepts only ``v1.``,
    ``lares_`` and OIDC tokens), so sending one as a bearer token gets a
    ``401`` from the auth layer rather than this error.
    """

    default_status = 400
    default_code = "invalid_token"


class ControlTokenExpired(LaresError):
    """A well-formed control token whose ``exp`` has passed."""

    default_status = 410
    default_code = "preview_expired"


def sign_control(
    payload: Dict[str, Any],
    secret: str,
    *,
    ttl: int = 300,
    now: Optional[float] = None,
) -> Tuple[str, int]:
    """Sign a short-lived control token: ``(token, expires_at)``.

    The format is ``c1.<b64url(payload)>.<b64url(hmac-sha256)>``. ``iat`` and
    ``exp`` are set here rather than by the caller, so a token cannot be minted
    with a longer life than the route allows.
    """

    issued = int(time.time() if now is None else now)
    body_payload = dict(payload)
    body_payload["iat"] = issued
    body_payload["exp"] = issued + max(1, int(ttl))
    body = _b64encode(
        json.dumps(body_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    )
    signature = hmac.new(
        secret.encode("utf-8"),
        (CONTROL_PREFIX + body).encode("ascii"),
        hashlib.sha256,
    )
    token = CONTROL_PREFIX + body + "." + _b64encode(signature.digest())
    return token, body_payload["exp"]


def verify_control(
    token: str,
    secret: str,
    *,
    now: Optional[float] = None,
) -> Dict[str, Any]:
    """Verify a control token and return its payload.

    Raises :class:`ControlTokenInvalid` for anything that is not a valid,
    correctly signed ``c1.`` token, and :class:`ControlTokenExpired` when the
    signature is good but the window has closed.
    """

    if not isinstance(token, str) or not token.startswith(CONTROL_PREFIX):
        raise ControlTokenInvalid("malformed control token")
    try:
        body, signature = token[len(CONTROL_PREFIX) :].split(".")
    except ValueError:
        raise ControlTokenInvalid("malformed control token")

    expected = hmac.new(
        secret.encode("utf-8"),
        (CONTROL_PREFIX + body).encode("ascii"),
        hashlib.sha256,
    ).digest()
    try:
        provided = _b64decode(signature)
    except Exception:
        raise ControlTokenInvalid("malformed control token")

    if not hmac.compare_digest(provided, expected):
        raise ControlTokenInvalid("invalid control token signature")

    try:
        payload = json.loads(_b64decode(body).decode("utf-8"))
    except Exception:
        raise ControlTokenInvalid("malformed control payload")
    if not isinstance(payload, dict):
        raise ControlTokenInvalid("malformed control payload")

    expires = int(payload.get("exp") or 0)
    if expires <= int(time.time() if now is None else now):
        raise ControlTokenExpired("preview token expired")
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
) -> Optional[Dict[str, Any]]:
    """Authenticate a request.

    Returns a principal dict when a token is configured and valid, ``None`` when
    authentication is disabled (no static token, signing secret, OIDC verifier
    or API-key store). A ``lares_`` key presented to a deployment that cannot
    authenticate it is refused by name rather than served as the local admin:
    showing a credential must never buy *less* identity than showing nothing. HMAC session tokens start with ``v1.``; a ``lares_``
    token is resolved through ``api_key_store``; other tokens go to the OIDC
    verifier when one is configured.
    """

    token = bearer_token(headers)
    if (
        not static_token
        and not auth_secret
        and oidc_verifier is None
        and api_key_store is None
    ):
        if token is not None and token.startswith(apikeys.KEY_PREFIX):
            raise Unauthorized(
                "this deployment cannot authenticate %s keys: it has no "
                "api_keys store (in-memory repositories do not keep keys)"
                % apikeys.KEY_PREFIX
            )
        return None

    if not token:
        raise Unauthorized("missing bearer token")

    if static_token and hmac.compare_digest(token, static_token):
        return {
            "sub": "service",
            "mode": "static",
            "tenant_id": "default",
            "roles": ["admin"],
        }

    if api_key_store is not None and token.startswith(apikeys.KEY_PREFIX):
        principal = apikeys.authenticate_api_key(token, api_key_store)
        if principal is not None:
            return principal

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
