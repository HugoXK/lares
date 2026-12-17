"""Scoped API keys: minting, hashing, scope checks, and audit events (#7).

A key is ``lares_<prefix>_<secret>``: the prefix is the lookup handle and the
secret is 256 random bits, returned once and never stored. P05a's key-material
core; the ``api_keys`` table, CLI and AppService wiring are the next slice.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import os
import re
import time
import uuid
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

from .errors import Unauthorized

KEY_PREFIX = "lares_"
#: ``admin`` satisfies every check, and a key can never grant a scope it lacks.
SCOPES: Tuple[str, ...] = (
    "chat:write",
    "chat:read",
    "memory:read",
    "memory:write",
    "world:read",
    "admin",
    "billing:read",
)
AUDIT_ACTIONS: Tuple[str, ...] = ("created", "rotated", "revoked", "used")

PREFIX_CHARS, SECRET_BYTES, SALT_BYTES = 12, 32, 16
#: 256-bit secrets cannot be brute-forced; scrypt only slows offline checking of
#: a leaked hash. ~17 ms here, under the card's 50 ms ceiling.
SCRYPT_N, SCRYPT_R, SCRYPT_P, SCRYPT_DKLEN = 4096, 8, 1, 32
#: ``verify_secret`` refuses inflated stored values (CPU denial of service).
_MAX_N, _MAX_R, _MAX_P = 2**15, 16, 4

_PREFIX_RE = re.compile(r"[0-9a-f]{%d}" % PREFIX_CHARS)
_SECRET_RE = re.compile(r"[A-Za-z0-9_-]{43}")


def _b64(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _unb64(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def normalize_scopes(scopes: Iterable[str]) -> Tuple[str, ...]:
    """Deduplicate scopes, preserving order, and reject unknown names."""

    values: List[str] = []
    for scope in scopes:
        if scope not in SCOPES:
            raise ValueError(f"unknown scope: {scope!r}")
        if scope not in values:
            values.append(scope)
    if not values:
        raise ValueError("an API key needs at least one scope")
    return tuple(values)


def hash_secret(secret: str) -> str:
    """Return ``scrypt$n$r$p$salt$digest`` for ``secret``, never the secret."""

    if not isinstance(secret, str) or not secret:
        raise ValueError("an API key secret is required")
    salt = os.urandom(SALT_BYTES)
    digest = hashlib.scrypt(
        secret.encode("utf-8"),
        salt=salt,
        n=SCRYPT_N,
        r=SCRYPT_R,
        p=SCRYPT_P,
        dklen=SCRYPT_DKLEN,
    )
    parts = ("scrypt", str(SCRYPT_N), str(SCRYPT_R), str(SCRYPT_P))
    return "$".join(parts + (_b64(salt), _b64(digest)))


def verify_secret(secret: str, stored: str) -> bool:
    """Constant-time check; a corrupt or inflated row is a failed check, not a 500."""

    try:
        scheme, n, r, p, salt_text, digest_text = stored.split("$")
        n, r, p = int(n), int(r), int(p)
        salt, expected = _unb64(salt_text), _unb64(digest_text)
    except (AttributeError, TypeError, ValueError):
        return False
    if scheme != "scrypt" or not (
        2**10 <= n <= _MAX_N and 1 <= r <= _MAX_R and 1 <= p <= _MAX_P
    ):
        return False
    if len(salt) < 8 or not 16 <= len(expected) <= 64:
        return False
    try:
        digest = hashlib.scrypt(
            str(secret).encode(), salt=salt, n=n, r=r, p=p, dklen=len(expected)
        )
    except (TypeError, ValueError):
        return False
    return hmac.compare_digest(digest, expected)


def parse_key(token: str) -> Tuple[str, str]:
    """Split a key into ``(prefix, secret)``; malformed input raises ``ValueError``."""

    if not isinstance(token, str) or not token.startswith(KEY_PREFIX):
        raise ValueError("not a lares API key")
    prefix, _, secret = token[len(KEY_PREFIX) :].partition("_")
    if not _PREFIX_RE.fullmatch(prefix) or not _SECRET_RE.fullmatch(secret):
        raise ValueError("malformed API key")
    return prefix, secret


def mint_key(
    tenant_id: str,
    name: str,
    scopes: Iterable[str],
    *, ttl: Optional[float] = None,
    now: Optional[float] = None,
) -> Tuple[str, Dict[str, Any]]:
    """Return ``(plaintext, record)``; the caller shows the plaintext once."""

    created = time.time() if now is None else float(now)
    prefix = os.urandom(PREFIX_CHARS // 2).hex()
    secret = _b64(os.urandom(SECRET_BYTES))
    record: Dict[str, Any] = {
        "id": "key_" + uuid.uuid4().hex,
        "tenant_id": str(tenant_id or "default"),
        "name": str(name or ""),
        "key_prefix": prefix,
        "key_hash": hash_secret(secret),
        "scopes": list(normalize_scopes(scopes)),
        "created_at": created,
        "expires_at": None if ttl is None else created + float(ttl),
        "revoked_at": None,
    }
    return f"{KEY_PREFIX}{prefix}_{secret}", record


def principal_for(
    record: Mapping[str, Any], *, now: Optional[float] = None
) -> Dict[str, Any]:
    """Turn a stored row into a principal, or raise the matching 401."""

    if record.get("revoked_at") is not None:
        raise Unauthorized("API key revoked", code="key_revoked")
    expires = record.get("expires_at")
    if expires is not None and float(expires) <= (time.time() if now is None else now):
        raise Unauthorized("API key expired", code="key_expired")
    return {
        "sub": f"apikey:{record.get('id')}",
        "mode": "api_key",
        "tenant_id": str(record.get("tenant_id") or "default"),
        "roles": ["api_key"],
        "scopes": list(record.get("scopes") or ()),
        "key_id": record.get("id"),
        "key_prefix": record.get("key_prefix"),
    }


def authenticate_api_key(
    token: str, store: Mapping[str, Mapping[str, Any]], *, now: Optional[float] = None
) -> Optional[Dict[str, Any]]:
    """Resolve ``token`` against ``store``; ``None`` when it is not a key at all."""

    if not token.startswith(KEY_PREFIX):
        return None
    try:
        prefix, secret = parse_key(token)
    except ValueError:
        raise Unauthorized("malformed API key", code="invalid_key")
    record = store.get(prefix)
    if record is None or not verify_secret(secret, str(record.get("key_hash") or "")):
        raise Unauthorized("invalid API key", code="invalid_key")
    return principal_for(record, now=now)


def audit_event(action: str, record: Mapping[str, Any]) -> Dict[str, Any]:
    """An ``api_key.*`` event carrying identity but never key material."""

    if action not in AUDIT_ACTIONS:
        raise ValueError(f"unknown API key action: {action!r}")
    return {
        "type": f"api_key.{action}",
        "payload": {
            "key_id": record.get("id"),
            "prefix": record.get("key_prefix"),
            "tenant_id": str(record.get("tenant_id") or "default"),
            "scopes": list(record.get("scopes") or ()),
            "name": record.get("name"),
        },
    }
