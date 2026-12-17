"""Signed, retried outbound webhooks (#53, P50 slice).

The signature is HMAC-SHA256 over ``f"{timestamp}.{body}"`` so a consumer can
verify the exact bytes it received: the delivery is signed after serialisation,
never before, and a mutated body fails verification.

The SSRF guard runs on every send attempt, because an endpoint registered
before the guard existed still points at whatever it points at. Only ``https``
is accepted, the host is resolved, and loopback, private, link-local, multicast,
reserved and cloud-metadata addresses are refused, including their IPv6
spellings (IPv4-mapped, NAT64, 6to4); only port 443 and 8443 are allowed, for
literal and resolved hosts alike. Redirects are not followed: a ``30x`` is
answered as an error, because a redirect target is a second, unvalidated URL.
The name is resolved once per attempted delivery. Every answer in the set is
checked, and the transport connects to that numeric address with ``Host`` and
TLS SNI still set to the name, so a resolver that answers public for the guard
and private for the socket cannot redirect the connection (#345).

Everything here uses the standard library only.
"""

from __future__ import annotations

import hashlib
import hmac
import http.client
import ipaddress
import json
import random
import re
import socket
import ssl
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple
from urllib.parse import urlsplit, urlunsplit

SIGNATURE_HEADER = "X-Lares-Signature"

# RFC 1918 + loopback + link-local + CGNAT + "this host" + multicast + reserved.
_BLOCKED_V4 = (
    ipaddress.ip_network("0.0.0.0/8"),
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("100.64.0.0/10"),
    ipaddress.ip_network("127.0.0.0/8"),
    ipaddress.ip_network("169.254.0.0/16"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.0.0.0/24"),
    ipaddress.ip_network("192.168.0.0/16"),
    ipaddress.ip_network("198.18.0.0/15"),
    ipaddress.ip_network("224.0.0.0/4"),
    ipaddress.ip_network("240.0.0.0/4"),
)
_BLOCKED_V6 = (
    ipaddress.ip_network("::/96"),  # deprecated IPv4-compatible, unmapped
    ipaddress.ip_network("::/128"),
    ipaddress.ip_network("::1/128"),
    ipaddress.ip_network("64:ff9b::/96"),  # NAT64: 64:ff9b::/96 == 0.0.0.0/0
    ipaddress.ip_network("2002::/16"),  # 6to4: 2002:xxxx:xxxx::/48 wraps IPv4
    ipaddress.ip_network("fc00::/7"),
    ipaddress.ip_network("fe80::/10"),
    ipaddress.ip_network("ff00::/8"),
)

# Outbound delivery is a webhook, not a port scanner: two ports, documented.
_ALLOWED_PORTS = frozenset({443, 8443})

MAX_SNIPPET = 256


class WebhookUrlError(ValueError):
    """A webhook target the send path refuses (SSRF guard, scheme, shape)."""


def signature_header(secret: str, body: bytes, *, timestamp: int) -> str:
    """``X-Lares-Signature`` value for exactly these bytes."""

    if not secret:
        raise WebhookUrlError("webhook secret must not be empty")
    digest = hmac.new(
        secret.encode("utf-8"), f"{int(timestamp)}.".encode("utf-8") + body,
        hashlib.sha256,
    ).hexdigest()
    return f"t={int(timestamp)},v1={digest}"


def _parse_header(header: str) -> Tuple[Optional[int], list[str]]:
    timestamp: Optional[int] = None
    versions: list[str] = []
    for part in (header or "").split(","):
        key, _, value = part.strip().partition("=")
        if key == "t":
            try:
                timestamp = int(value)
            except ValueError:
                return None, []
        elif key == "v1" and value:
            versions.append(value)
    return timestamp, versions


def verify_signature(
    secret: str,
    body: bytes,
    header: str,
    *,
    now: float,
    tolerance: int = 300,
) -> bool:
    """Constant-time verification with a replay window; never raises."""

    timestamp, versions = _parse_header(header)
    if not secret or timestamp is None or not versions:
        return False
    if tolerance >= 0 and abs(now - timestamp) > tolerance:
        return False
    expected = signature_header(secret, body, timestamp=timestamp).split("v1=")[1]
    try:
        return any(hmac.compare_digest(expected, version) for version in versions)
    except TypeError:
        # ``compare_digest`` refuses non-ASCII ``str``; a crafted header is a
        # failed verification, never an exception in the consumer's request.
        return False


def _blocked(address: ipaddress._BaseAddress) -> bool:
    if address.version == 6:
        # ``::ffff:169.254.169.254`` is the metadata address with an IPv6
        # spelling, and the v6 flags never report it as link-local.
        mapped = getattr(address, "ipv4_mapped", None)
        if mapped is not None:
            return _blocked(mapped)
        return any(address in network for network in _BLOCKED_V6)
    return any(address in network for network in _BLOCKED_V4)


@dataclass(frozen=True)
class ResolvedEndpoint:
    """A URL whose host has been resolved and checked once (#345)."""

    url: str
    host: str
    port: int
    address: str
    addresses: Tuple[str, ...]


def _endpoint_parts(url: str) -> Tuple[str, int]:
    """The scheme/host/port/destination checks every branch shares."""

    parsed = urlsplit(url or "")
    if parsed.scheme != "https":
        raise WebhookUrlError("webhook URLs must be https")
    if not parsed.hostname:
        raise WebhookUrlError("webhook URL must have a host")
    if parsed.username or parsed.password:
        raise WebhookUrlError("webhook URLs must not embed credentials")
    host = parsed.hostname
    try:
        port = 443 if parsed.port is None else parsed.port
    except ValueError as error:
        # ``urlsplit.port`` raises on ``:99999`` / ``:abc``; an unparseable
        # port is a refused target, not a crash the caller must catch.
        raise WebhookUrlError(f"webhook host {host} has an invalid port: {error}")
    if port not in _ALLOWED_PORTS:
        raise WebhookUrlError(
            f"webhook host {host} uses port {port}; only 443 and 8443 are allowed"
        )
    return host, port


def resolve_endpoint(
    url: str,
    *,
    resolver: Optional[Callable] = None,
    pinned: Optional[str] = None,
) -> ResolvedEndpoint:
    """Resolve ``url`` once, validate every answer, and pin one address.

    ``pinned`` is re-checked so a retry cannot connect where policy now
    refuses; a changed endpoint host drops the pin and resolves again.
    """

    host, port = _endpoint_parts(url)
    try:
        literal = ipaddress.ip_address(host)
    except ValueError:
        literal = None

    if literal is not None:
        if _blocked(literal):
            raise WebhookUrlError(f"webhook host {host} is not public")
        address = str(literal)
        return ResolvedEndpoint(url, host, port, address, (address,))

    if pinned is not None:
        try:
            address = ipaddress.ip_address(pinned)
        except ValueError:
            raise WebhookUrlError(f"pinned webhook address {pinned!r} is not an IP")
        if _blocked(address):
            raise WebhookUrlError(f"webhook host {host} pins to {pinned}")
        return ResolvedEndpoint(url, host, port, str(address), (str(address),))

    lookup = resolver or socket.getaddrinfo
    try:
        infos = lookup(host, port, type=socket.SOCK_STREAM)
    except OSError as error:
        raise WebhookUrlError(f"webhook host {host} does not resolve: {error}")
    addresses = tuple(sorted({str(info[4][0]) for info in infos}))
    if not addresses:
        raise WebhookUrlError(f"webhook host {host} does not resolve")
    checked: List[str] = []
    for value in addresses:
        try:
            parsed_address = ipaddress.ip_address(value)
        except ValueError:
            raise WebhookUrlError(f"webhook host {host} resolved to {value}")
        if _blocked(parsed_address):
            raise WebhookUrlError(f"webhook host {host} resolves to {value}")
        checked.append(str(parsed_address))
    return ResolvedEndpoint(url, host, port, checked[0], tuple(checked))


def validate_endpoint(url: str, *, resolver: Optional[Callable] = None) -> str:
    """Backward-compatible guard: return ``url`` when every answer is public."""

    return resolve_endpoint(url, resolver=resolver).url


def retry_delay(
    attempt: int,
    *,
    base: float = 2.0,
    cap: float = 3600.0,
    jitter: Callable[[], float] = None,
) -> float:
    """Jittered exponential backoff; ``attempt`` is 1-based.

    With ``jitter`` fixed at 1.0 the delay is the full ``base ** attempt`` capped
    at ``cap``; the multiplier stays in ``[0.5, 1.0]`` so retries cluster below
    the ceiling instead of above it.
    """

    if attempt < 1:
        raise ValueError("attempt must be >= 1")
    ceiling = min(cap, base ** attempt)
    factor = 0.5 + 0.5 * (1.0 if jitter is None else jitter())
    return round(ceiling * factor, 3)


def retryable(status: Optional[int]) -> bool:
    """5xx, 429 and timeouts (``None``) retry; any other 4xx dead-letters."""

    if status is None:
        return True
    if status == 429:
        return True
    return status >= 500


def redact_snippet(text: str, *, limit: int = MAX_SNIPPET) -> str:
    """Truncate a response body and drop credentials before it is stored."""

    collapsed = re.sub(r"\s+", " ", (text or "")).strip()
    collapsed = re.sub(r"Bearer\s+[A-Za-z0-9._~+/=-]+", "Bearer [redacted]", collapsed)
    collapsed = re.sub(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b", "[email]", collapsed)
    collapsed = re.sub(r"\bsk-[A-Za-z0-9]{8,}\b", "[redacted]", collapsed)
    if len(collapsed) > limit:
        collapsed = collapsed[: limit - 1] + "…"
    return collapsed


def delivery_key(endpoint_id: str, event_id: str) -> str:
    """Stable idempotency key: the same event to the same endpoint is one delivery."""

    return hashlib.sha256(
        f"{endpoint_id}:{event_id}".encode("utf-8")
    ).hexdigest()


# #53: the public event catalog. Every event the service appends is delivered
# when an endpoint subscribes, so this table is the contract test's oracle.
EVENT_CATALOG: Dict[str, str] = {
    "admin.job.replayed": (
        "An operator replayed a dead job. An audit row, never delivered."
    ),
    "admin.flag.changed": (
        "An operator changed a feature flag. An audit row, never delivered."
    ),
    "admin.moderation.resolved": (
        "An operator resolved a moderation item. An audit row, never delivered."
    ),
    "age_gate": (
        "An age gate decision. An audit row, never delivered."
    ),
    "age_verification": "Age verification completed or failed.",
    "auth.session.issued": "A signed-in session was issued.",
    "billing.coins": "Coin balance changed.",
    "billing.subscribed": "A subscription was created or changed.",
    "billing.webhook": "A billing provider webhook was processed.",
    "budget.rejected": "A turn was rejected by a budget policy.",
    "conversation.branched": "A conversation was branched.",
    "conversation.persona.upgraded": "A conversation switched persona version.",
    "conversation.rolled_back": "A conversation was rolled back.",
    "crisis.acknowledged": "An operator marked a crisis escalation handled.",
    "crisis.escalated": "A self-harm turn was routed to crisis resources.",
    "decision.recorded": "An explicit decision was recorded.",
    "dsar.erased": "A data-subject erasure request completed.",
    "extraction.applied": "Extracted memories were applied.",
    "maintenance.applied": "A scheduled maintenance run completed.",
    "mcp.tool.called": "An MCP tool call was served.",
    "media.uploaded": "Media bytes were stored in quarantine.",
    "media.scanned": "A scanner verdict was stored for a media asset.",
    "media.reviewed": "A reviewer approved or rejected a media asset.",
    "memory.bulk_deleted": "A confirmed bulk delete tombstoned (or purged) memories.",
    "memory.bulk_updated": "A signed bulk token updated memories.",
    "memory.forget_topic_previewed": "A forget-topic preview issued a confirmation token.",
    "memory.pattern_added": "A do-not-remember rule was added.",
    "memory.pattern_removed": "A do-not-remember rule was removed.",
    "memory.rejected": "A write candidate was rejected by an admission rule.",
    "memory.undo": "A tombstoned memory was restored inside the undo window.",
    "memory.undo_failed": "An undo was refused, for example after the window expired.",
    "memory.consolidated": "Memories were consolidated.",
    "memory.corrected": "A memory was corrected.",
    "memory.pinned": "A memory was pinned.",
    "memory.superseded": "A memory was superseded.",
    "memory.tombstoned": "A memory was tombstoned.",
    "memory.undone": "A memory mutation was undone.",
    "memory.unpinned": "A memory was unpinned.",
    "memory.written": "A memory was written.",
    "message.assistant": "An assistant message was produced.",
    "message.regenerated": "An assistant message was regenerated.",
    "message.user": "A user message was accepted.",
    "persona.drift": "A character's reply style crossed the drift alarm threshold.",
    "replay.committed": "An operator committed a stored-turn replay.",
    "residency.rejected": "An explicit cross-region write was refused.",
    "security.critical": "A security invariant, such as canary secrecy, was violated.",
    "tool_call": "An agent memory tool call was answered.",
}

DELIVERY_JOB_TYPE = "webhook_delivery"
DEFAULT_MAX_ATTEMPTS = 3
DEFAULT_TIMEOUT = 5.0
USER_AGENT = "Lares-Webhooks/2"


def endpoint_accepts(events: Iterable[str], event_type: str) -> bool:
    """``*``, exact and ``prefix.*`` subscriptions, in one place."""

    for subscription in events or ():
        if subscription == "*" or subscription == event_type:
            return True
        if subscription.endswith(".*") and event_type.startswith(
            subscription[:-1]
        ):
            return True
    return False


def _delivery_body(event: Dict[str, Any]) -> bytes:
    value = {
        "id": event.get("id"),
        "type": event.get("type"),
        "created_at": event.get("created_at"),
        "payload": event.get("payload") or {},
    }
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")


class _PinnedHTTPConnection(http.client.HTTPConnection):
    """HTTP to a fixed numeric address while ``Host`` stays the URL's name."""

    def __init__(self, host: str, port: int, *, pinned: str, timeout: float):
        super().__init__(host, port, timeout=timeout)
        self._pinned = pinned

    def connect(self) -> None:
        self.sock = socket.create_connection(
            (self._pinned, self.port), self.timeout, self.source_address
        )


class _PinnedHTTPSConnection(http.client.HTTPSConnection):
    """HTTPS to a fixed numeric address; TLS SNI/certificate use the name."""

    def __init__(self, host: str, port: int, *, pinned: str, timeout: float):
        super().__init__(host, port, timeout=timeout)
        self._pinned = pinned

    def connect(self) -> None:
        sock = socket.create_connection(
            (self._pinned, self.port), self.timeout, self.source_address
        )
        self.sock = self._context.wrap_socket(sock, server_hostname=self.host)


def _default_transport(
    url: str,
    body: bytes,
    headers: Dict[str, str],
    timeout: float,
    pinned: Optional[str] = None,
) -> Tuple[Optional[int], str]:
    """POST via ``http.client`` without redirects or a second DNS lookup.

    The connection goes to ``pinned``; ``Host`` and TLS SNI stay the URL name,
    so virtual hosting and certificate verification still work (#345).
    """

    parsed = urlsplit(url)
    host = parsed.hostname or ""
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    path = urlunsplit(("", "", parsed.path or "/", parsed.query, ""))
    if parsed.scheme == "https":
        connection: http.client.HTTPConnection = (
            _PinnedHTTPSConnection(host, port, pinned=pinned, timeout=timeout)
            if pinned
            else http.client.HTTPSConnection(host, port, timeout=timeout)
        )
    else:
        connection = (
            _PinnedHTTPConnection(host, port, pinned=pinned, timeout=timeout)
            if pinned
            else http.client.HTTPConnection(host, port, timeout=timeout)
        )
    try:
        connection.request("POST", path, body=body, headers=headers)
        response = connection.getresponse()
        return response.status, response.read(MAX_SNIPPET).decode("utf-8", "replace")
    except (OSError, http.client.HTTPException, ssl.SSLError, TimeoutError) as error:
        return None, str(error)
    finally:
        connection.close()


def enqueue_event_deliveries(
    repo: Any,
    event: Dict[str, Any],
    *,
    tenant_id: str = "default",
    now: Optional[float] = None,
    only_new: bool = False,
) -> List[Dict[str, Any]]:
    """Create one delivery and one job per active, subscribed endpoint.

    ``only_new`` suppresses the job for a delivery row that already exists.
    The outbox consumer is at-least-once, so it can run twice for one pointer;
    without this the retry would enqueue a second ``webhook_delivery`` job for
    the same delivery id and the endpoint would receive the event twice.
    """

    event_type = event.get("type")
    if event_type not in EVENT_CATALOG:
        raise ValueError(f"event type {event_type!r} is not in the webhook catalog")
    if not event.get("id"):
        raise ValueError("an event must be stored before it can be delivered")
    timestamp = time.time() if now is None else float(now)
    created: List[Dict[str, Any]] = []
    for endpoint in repo.list_webhook_endpoints(
        tenant_id=tenant_id, active=True, limit=1000
    ):
        if not endpoint_accepts(endpoint.get("events") or (), event_type):
            continue
        delivery_id = (
            "whd_" + delivery_key(endpoint["id"], event["id"])[:24]
        )
        existing = (
            repo.get_webhook_delivery(delivery_id) if only_new else None
        )
        if existing is not None:
            created.append(existing)
            continue
        delivery = repo.create_webhook_delivery(
            {
                "endpoint_id": endpoint["id"],
                "event_id": event["id"],
                "created_at": timestamp,
                "next_attempt_at": timestamp,
            }
        )
        repo.enqueue_job(
            {
                "type": DELIVERY_JOB_TYPE,
                "payload": {
                    "delivery_id": delivery["id"],
                    "max_attempts": DEFAULT_MAX_ATTEMPTS,
                },
                "tenant_id": tenant_id,
                "max_attempts": DEFAULT_MAX_ATTEMPTS,
                "available_at": timestamp,
            }
        )
        created.append(delivery)
    return created


def deliver_webhook(
    repo: Any,
    delivery_id: str,
    *,
    transport: Optional[Callable] = None,
    resolver: Optional[Callable] = None,
    now: Optional[float] = None,
    timeout: float = DEFAULT_TIMEOUT,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    jitter: Optional[Callable[[], float]] = None,
    pinned_address: Optional[str] = None,
    pinned_host: Optional[str] = None,
) -> Dict[str, Any]:
    """Attempt one delivery, updating its durable row for every outcome.

    The host is resolved once here (unless a retry hands back the address it
    already pinned), every answer is checked, and the transport receives the
    numeric address. A second DNS answer can therefore never move the socket.
    """

    timestamp = time.time() if now is None else float(now)
    delivery = repo.get_webhook_delivery(delivery_id)
    if delivery is None:
        return {
            "outcome": "missing",
            "delivery": None,
            "attempt": 0,
            "delay": None,
            "error": "delivery not found",
        }

    attempt = int(delivery.get("attempt") or 0) + 1
    endpoint = repo.get_webhook_endpoint(delivery["endpoint_id"])
    if endpoint is None:
        stored = repo.update_webhook_delivery(
            delivery_id,
            status="dead_letter",
            attempt=attempt,
            response_snippet=redact_snippet("endpoint no longer exists"),
            next_attempt_at=None,
        )
        return {
            "outcome": "dead_letter",
            "delivery": stored,
            "attempt": attempt,
            "delay": None,
            "error": "endpoint no longer exists",
        }

    event = repo.get_event(delivery["event_id"])
    if event is None:
        stored = repo.update_webhook_delivery(
            delivery_id,
            status="dead_letter",
            attempt=attempt,
            response_snippet=redact_snippet("event no longer exists"),
            next_attempt_at=None,
        )
        return {
            "outcome": "dead_letter",
            "delivery": stored,
            "attempt": attempt,
            "delay": None,
            "error": "event no longer exists",
        }

    body = _delivery_body(event)
    # The guard runs on every attempt: a DNS answer that changed after
    # registration must not turn a stored endpoint into an SSRF primitive.
    # A retry of this delivery reuses the address the first attempt pinned;
    # only a changed endpoint host forces a fresh resolution.
    try:
        endpoint_host = urlsplit(endpoint["url"]).hostname
        pin = pinned_address if endpoint_host == pinned_host else None
        resolved = resolve_endpoint(endpoint["url"], resolver=resolver, pinned=pin)
    except WebhookUrlError as error:
        stored = repo.update_webhook_delivery(
            delivery_id,
            status="dead_letter",
            attempt=attempt,
            response_code=None,
            response_snippet=redact_snippet(str(error)),
            next_attempt_at=None,
        )
        return {
            "outcome": "dead_letter",
            "delivery": stored,
            "attempt": attempt,
            "delay": None,
            "error": str(error),
        }

    headers = {
        "Content-Type": "application/json",
        "User-Agent": USER_AGENT,
        "X-Lares-Delivery": delivery_id,
        "X-Idempotency-Key": delivery["idempotency_key"],
        SIGNATURE_HEADER: signature_header(
            endpoint["secret"], body, timestamp=int(timestamp)
        ),
    }
    send = transport or _default_transport
    try:
        status, text = send(
            endpoint["url"], body, headers, timeout, resolved.address
        )
    except Exception as error:  # a transport is arbitrary user-supplied code
        status, text = None, str(error)

    snippet = redact_snippet(text or "")
    if status is not None and 200 <= int(status) < 300:
        stored = repo.update_webhook_delivery(
            delivery_id,
            status="delivered",
            attempt=attempt,
            response_code=int(status),
            response_snippet=snippet,
            next_attempt_at=None,
            delivered_at=timestamp,
        )
        return {
            "outcome": "delivered",
            "delivery": stored,
            "attempt": attempt,
            "delay": None,
            "error": "",
        }

    error = "" if status is not None else (text or "transport error")
    if not retryable(status) or attempt >= max_attempts:
        stored = repo.update_webhook_delivery(
            delivery_id,
            status="dead_letter",
            attempt=attempt,
            response_code=None if status is None else int(status),
            response_snippet=snippet or redact_snippet(error),
            next_attempt_at=None,
        )
        return {
            "outcome": "dead_letter",
            "delivery": stored,
            "attempt": attempt,
            "delay": None,
            "error": error,
        }

    delay = retry_delay(
        attempt, jitter=random.random if jitter is None else jitter
    )
    stored = repo.update_webhook_delivery(
        delivery_id,
        status="pending",
        attempt=attempt,
        response_code=None if status is None else int(status),
        response_snippet=snippet or redact_snippet(error),
        next_attempt_at=timestamp + delay,
    )
    return {
        "outcome": "retry",
        "delivery": stored,
        "attempt": attempt,
        "delay": delay,
        "error": error,
        # Pinned for the next attempt of this same delivery (#345).
        "pinned_address": resolved.address,
        "pinned_host": resolved.host,
    }


def process_delivery_job(
    repo: Any,
    job: Dict[str, Any],
    *,
    transport: Optional[Callable] = None,
    resolver: Optional[Callable] = None,
    now: Optional[float] = None,
    jitter: Optional[Callable[[], float]] = None,
) -> Dict[str, Any]:
    """Worker handler: attempt one job, re-enqueue only when it retries."""

    payload = job.get("payload") or {}
    delivery_id = payload.get("delivery_id")
    if not delivery_id:
        return {
            "outcome": "missing",
            "delivery": None,
            "attempt": 0,
            "delay": None,
            "error": "job payload has no delivery_id",
        }
    max_attempts = int(
        payload.get("max_attempts") or job.get("max_attempts") or DEFAULT_MAX_ATTEMPTS
    )
    result = deliver_webhook(
        repo,
        delivery_id,
        transport=transport,
        resolver=resolver,
        now=now,
        max_attempts=max_attempts,
        jitter=jitter,
        pinned_address=payload.get("pinned_address"),
        pinned_host=payload.get("pinned_host"),
    )
    if result["outcome"] == "retry":
        repo.enqueue_job(
            {
                "type": DELIVERY_JOB_TYPE,
                "payload": {
                    "delivery_id": delivery_id,
                    "max_attempts": max_attempts,
                    "pinned_address": result.get("pinned_address"),
                    "pinned_host": result.get("pinned_host"),
                },
                "tenant_id": job.get("tenant_id", "default"),
                "max_attempts": max_attempts,
                "available_at": result["delivery"]["next_attempt_at"],
            }
        )
    return result


def replay_delivery(
    repo: Any,
    delivery_id: str,
    *,
    now: Optional[float] = None,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
) -> Dict[str, Any]:
    """Reset a delivery in place and enqueue it again; the id never changes."""

    timestamp = time.time() if now is None else float(now)
    delivery = repo.get_webhook_delivery(delivery_id)
    if delivery is None:
        raise ValueError(f"delivery {delivery_id} not found")
    updated = repo.update_webhook_delivery(
        delivery_id,
        status="pending",
        attempt=0,
        response_code=None,
        response_snippet="",
        next_attempt_at=timestamp,
        delivered_at=None,
        replay_count=int(delivery.get("replay_count") or 0) + 1,
    )
    job = repo.enqueue_job(
        {
            "type": DELIVERY_JOB_TYPE,
            "payload": {
                "delivery_id": delivery_id,
                "max_attempts": max_attempts,
            },
            "tenant_id": delivery.get("tenant_id", "default"),
            "max_attempts": max_attempts,
            "available_at": timestamp,
        }
    )
    return {"delivery": updated, "job": job}


def replay_since(
    repo: Any,
    since: float,
    *,
    tenant_id: Optional[str] = None,
    now: Optional[float] = None,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
) -> List[Dict[str, Any]]:
    """Replay every dead-lettered delivery created at or after ``since``."""

    timestamp = time.time() if now is None else float(now)
    replayed = []
    for delivery in repo.list_webhook_deliveries(
        tenant_id=tenant_id, status="dead_letter", since=float(since), limit=1000
    ):
        replayed.append(
            replay_delivery(
                repo,
                delivery["id"],
                now=timestamp,
                max_attempts=max_attempts,
            )
        )
    return replayed


ENDPOINT_PUBLIC_FIELDS = (
    "id",
    "tenant_id",
    "url",
    "events",
    "active",
    "created_at",
)


def public_endpoint(row: Dict[str, Any]) -> Dict[str, Any]:
    """The endpoint view operators may see: no signing secret, no secret hash."""

    return {field: row.get(field) for field in ENDPOINT_PUBLIC_FIELDS}


def webhook_audit(
    repo: Any, *, tenant_id: Optional[str] = None, limit: int = 100
) -> Dict[str, Any]:
    """Endpoints, failure counts, DLQ depth and replay count for ``audit``."""

    endpoints = repo.list_webhook_endpoints(
        tenant_id=tenant_id, limit=max(limit, 1000)
    )
    deliveries = repo.list_webhook_deliveries(
        tenant_id=tenant_id, limit=max(limit, 100000)
    )
    dead = [row for row in deliveries if row["status"] == "dead_letter"]
    statuses: Dict[str, int] = {}
    for row in deliveries:
        statuses[row["status"]] = statuses.get(row["status"], 0) + 1
    return {
        # Operator output is a public view: never a stored secret or its hash.
        "endpoints": [public_endpoint(row) for row in endpoints],
        "active_endpoints": sum(1 for row in endpoints if row.get("active")),
        "deliveries": len(deliveries),
        "statuses": statuses,
        "dlq_depth": len(dead),
        "failures": len(dead),
        "replay_count": sum(int(row.get("replay_count") or 0) for row in deliveries),
        "recent_failures": dead[:20],
    }
