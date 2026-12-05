"""OIDC/JWKS bearer verification.

Production identity: verify an RS256 (or configured) JWT against the provider's
JWKS and map claims to a Lares principal. The optional dependency is
``PyJWT[crypto]``; the HMAC session path stays available for development.

The JWKS location is chosen by the provider's discovery document, i.e. by an
external party, so it is treated as untrusted input: it must be ``https`` and
every address its host resolves to must be globally routable. Loopback and
private targets are refused by default, because fetching them turns a bearer
token check into a server-side request forgery primitive against the
deployment's own network.

``LARES_OIDC_INSECURE_HTTP=1`` is the explicit opt-out for local development: it
allows plaintext ``http`` only when every resolved address is loopback or
private. Link-local (``169.254.0.0/16``, ``fe80::/10``), non-routable and public
destinations stay rejected, and ``file:``/``data:`` are always rejected. The
first plaintext endpoint that is actually allowed logs one warning carrying the
scheme and ``host:port`` only.

Residual risk: the host is resolved once, when the URL is accepted, and
``urllib`` resolves it again when it connects. A DNS server that answers
differently on the second lookup (rebinding) can still redirect the fetch;
pinning the address needs a custom transport. That is why the strict rules stay
the default and the plaintext allowance is opt-in. Discovery documents are
fetched without following redirects: a ``30x`` answer is a discovery failure, so
the provider cannot bounce the fetch onto an address the rules above refuse.
"""

from __future__ import annotations

import ipaddress
import json
import logging
import os
import socket
import threading
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple, Union

from .errors import LaresError, Unauthorized

LOGGER = logging.getLogger(__name__)

INSECURE_HTTP_ENV = "LARES_OIDC_INSECURE_HTTP"
ENDPOINT_REJECTED = "oidc_endpoint_rejected"
DISCOVERY_FAILED = "oidc_discovery_failed"
TOKEN_INVALID = "oidc_token_invalid"

_TRUTHY = frozenset({"1", "true", "yes", "on"})
_HTTP_SCHEMES = frozenset({"http", "https"})
_PRIVATE_CLASSES = frozenset({"loopback", "private"})

Address = Union[ipaddress.IPv4Address, ipaddress.IPv6Address]


def _flag_enabled(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in _TRUTHY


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
    allow_insecure_http: Optional[bool] = None
    discovery_failure_ttl: float = 30.0


def _reject() -> Unauthorized:
    # Static message on purpose: the rejected URL is attacker-influenced and
    # never belongs in a 401 body.
    return Unauthorized("OIDC endpoint rejected", code=ENDPOINT_REJECTED)


def _classify(address: Address) -> str:
    mapped = getattr(address, "ipv4_mapped", None)
    if mapped is not None:
        # IPv4-mapped IPv6 is judged by its IPv4 meaning: the IPv6 flags never
        # report link-local for ``::ffff:169.254.169.254``, so the metadata
        # spelling would otherwise land in "private" and pass the opt-in rule.
        address = mapped
    if address.is_link_local:
        return "link-local"
    if address.is_multicast:
        # ``is_global`` is True for multicast in CPython; the rules refuse it.
        return "not-routable"
    if address.is_loopback:
        return "loopback"
    if address.is_private:
        return "private"
    if not address.is_global:
        return "not-routable"
    return "public"


def _resolve_addresses(host: str, port: int) -> Tuple[Address, ...]:
    try:
        literal = ipaddress.ip_address(host)
    except ValueError:
        literal = None
    if literal is not None:
        return (literal,)

    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except (OSError, UnicodeError) as error:
        raise _reject() from error

    addresses = []
    for info in infos:
        try:
            address = ipaddress.ip_address(info[4][0])
        except (ValueError, IndexError):  # pragma: no cover - defense in depth
            continue
        if address not in addresses:
            addresses.append(address)
    if not addresses:  # pragma: no cover - getaddrinfo always returns addresses
        raise _reject()
    return tuple(addresses)


def _host_port(parsed: urllib.parse.SplitResult) -> str:
    host = parsed.hostname or ""
    if ":" in host:
        host = f"[{host}]"
    port = parsed.port
    if port is None:
        port = 443 if parsed.scheme.lower() == "https" else 80
    return f"{host}:{port}"


def _validate_endpoint(
    url: Any, *, allow_insecure_http: bool
) -> urllib.parse.SplitResult:
    """Return the parsed URL or raise ``oidc_endpoint_rejected``."""

    if not isinstance(url, str) or not url:
        raise _reject()
    try:
        parsed = urllib.parse.urlsplit(url)
    except ValueError as error:
        raise _reject() from error

    scheme = parsed.scheme.lower()
    if scheme not in _HTTP_SCHEMES:
        raise _reject()
    if parsed.username is not None or parsed.password is not None:
        raise _reject()
    host = parsed.hostname
    if not host:
        raise _reject()
    try:
        port = parsed.port
    except ValueError as error:
        raise _reject() from error
    if port is None:
        port = 443 if scheme == "https" else 80

    classes = {_classify(address) for address in _resolve_addresses(host, port)}
    if classes & {"link-local", "not-routable"}:
        raise _reject()
    if scheme == "http":
        if not allow_insecure_http:
            raise _reject()
        if classes - _PRIVATE_CLASSES:
            raise _reject()
    elif classes - {"public"}:
        # The escape hatch relaxes plaintext ``http`` only; ``https`` to a
        # loopback/private/ULA address stays refused whatever the flag says.
        raise _reject()
    return parsed


def _check_discovery_url(url: str) -> None:
    """Refuse a discovery URL that ``urlopen`` would turn into a local read.

    The discovery URL is the operator's own entry point (an environment
    variable), not the untrusted selector the JWKS URL is, so only its transport
    scheme and authority shape are checked here.
    """

    if not isinstance(url, str) or not url:
        raise _reject()
    try:
        parsed = urllib.parse.urlsplit(url)
    except ValueError as error:
        raise _reject() from error
    if parsed.scheme.lower() not in _HTTP_SCHEMES:
        raise _reject()
    if parsed.username is not None or parsed.password is not None:
        raise _reject()
    if not parsed.hostname:
        raise _reject()


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Turn every ``30x`` into an ``HTTPError`` instead of following it.

    Same shape as PyJWT's private handler: a redirect target is a second,
    unvalidated URL, so the fetch must fail rather than chase it.
    """

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class OIDCVerifier:
    def __init__(self, config: OIDCConfig) -> None:
        self.config = config
        # Left empty on purpose: a configured ``jwks_url`` goes through the same
        # endpoint rules as a discovered one, on first use.
        self._jwks_url: Optional[str] = None
        self._client: Optional[Any] = None
        self._condition = threading.Condition()
        self._discovering = False
        self._failure: Optional[Tuple[float, LaresError]] = None
        self._warned_insecure_http = False

    @property
    def insecure_http_allowed(self) -> bool:
        if self.config.allow_insecure_http is not None:
            return bool(self.config.allow_insecure_http)
        return _flag_enabled(INSECURE_HTTP_ENV)

    def _checked_jwks_url(self, url: str) -> str:
        parsed = _validate_endpoint(
            url, allow_insecure_http=self.insecure_http_allowed
        )
        if parsed.scheme.lower() == "http" and not self._warned_insecure_http:
            self._warned_insecure_http = True
            # Scheme + host:port only: no path, no query, no userinfo.
            LOGGER.warning(
                "LARES_OIDC_INSECURE_HTTP=1 allows a plaintext JWKS endpoint "
                "%s://%s",
                parsed.scheme.lower(),
                _host_port(parsed),
            )
        return url

    def _fetch_jwks_url(self) -> str:
        discovery = (
            self.config.discovery_url
            or self.config.issuer.rstrip("/") + "/.well-known/openid-configuration"
        )
        _check_discovery_url(discovery)
        # No redirects: ``urlopen`` follows a 30x to an address the endpoint
        # rules never saw. The handler makes the opener raise on it instead.
        opener = urllib.request.build_opener(_NoRedirectHandler)
        try:
            with opener.open(discovery, timeout=self.config.timeout) as response:
                document = json.loads(response.read().decode("utf-8"))
        except LaresError:
            raise
        except Exception as error:
            # urlopen *raises* HTTPError instead of returning a response, so the
            # `with` above never closes it: one leaked socket per unauthenticated
            # request while the provider answers 5xx (fd-exhaustion path).
            close = getattr(error, "close", None)
            if callable(close):
                close()
            raise Unauthorized(
                "OIDC discovery failed", code=DISCOVERY_FAILED
            ) from error

        raw = document.get("jwks_uri") if isinstance(document, dict) else None
        if not isinstance(raw, str) or not raw:
            raise Unauthorized("OIDC discovery failed", code=DISCOVERY_FAILED)
        return self._checked_jwks_url(raw)

    def _resolve_jwks_url(self) -> str:
        if self._jwks_url:
            return self._jwks_url
        configured = self.config.jwks_url
        if configured:
            self._jwks_url = self._checked_jwks_url(configured)
            return self._jwks_url

        deadline = time.monotonic() + max(float(self.config.timeout), 1.0) * 2 + 5.0
        with self._condition:
            while True:
                if self._jwks_url:
                    return self._jwks_url
                if self._failure is not None:
                    failed_at, cached = self._failure
                    ttl = float(self.config.discovery_failure_ttl)
                    if ttl > 0 and time.monotonic() - failed_at < ttl:
                        raise Unauthorized(
                            cached.message, code=cached.code, status=cached.status
                        ) from cached
                    self._failure = None
                if not self._discovering:
                    self._discovering = True
                    break
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise Unauthorized(
                        "OIDC discovery failed", code=DISCOVERY_FAILED
                    )
                self._condition.wait(remaining)

        try:
            url = self._fetch_jwks_url()
        except BaseException as error:
            with self._condition:
                if isinstance(error, LaresError):
                    self._failure = (time.monotonic(), error)
                self._discovering = False
                self._condition.notify_all()
            raise
        with self._condition:
            self._jwks_url = url
            self._failure = None
            self._discovering = False
            self._condition.notify_all()
        return url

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
            raise Unauthorized("invalid OIDC token", code=TOKEN_INVALID) from error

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
