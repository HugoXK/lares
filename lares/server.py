"""Dependency-free HTTP server for the Lares service.

The server is a local reference gateway, not a production edge: it has no TLS
and an in-process rate limiter. Tenant isolation, RBAC, and authenticated
session issuance are enforced by the service, not by this transport. It does
include the production-shaped concerns that matter for the API contract:
request IDs, structured errors, CORS, body limits, idempotency keys, metrics,
and SSE.
"""

from __future__ import annotations

import hashlib
import ipaddress
import json
import logging
import math
import os
import re
import select
import signal
import socket
import sys
import threading
import time
import uuid
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple
from urllib.parse import parse_qs, urlparse

from .app import App
from .auth import bearer_token, current_tenant, set_principal
from .config import Config
from .errors import LaresError
from .factory import build_app
from .github_login import Login
from .jobs import emit_queue_metrics
from .observability import (
    REQUEST_LATENCY_BUCKETS,
    Metrics,
    Timer,
    configure_logging,
    new_request_id,
    request_id_var,
)
from .openai_compat import DONE_FRAME
from .otlp import should_sample
from .ratelimit import bucket_key, build_rate_limiter, route_cost
from .service import route_template
from .tracing import (
    TraceCollector,
    TraceContext,
    bind_trace,
    capture_trace,
    current_trace_id,
    format_traceparent,
    new_span_id,
    new_trace_id,
    parse_traceparent,
    turn_key,
)

JSON_HEADERS = {"Content-Type": "application/json; charset=utf-8"}
# An inbound correlation id from the dsh plugin (#50). It is a W3C-shaped trace
# id, not a replacement for ``Traceparent``: when present and valid it *is* the
# request trace id, and an unrelated ``Traceparent`` is not continued under it.
INBOUND_TRACE_ID_RE = re.compile(r"^[0-9a-f]{32}$")
# #235 review F4: an Idempotency-Key is stored once per request; bound it so an
# unauthenticated caller cannot fill the table with multi-kilobyte keys.
MAX_IDEMPOTENCY_KEY_LENGTH = 255
# #380: `/metrics` answers before `_dispatch`, so it takes no credential. One
# second of snapshot equals Prometheus' default scrape interval, so a normal
# collector still sees fresh numbers while a tight `curl` loop cannot turn a
# scrape into unbounded aggregate queries.
QUEUE_METRICS_TTL = 1.0
# #519: bounds on one SSE response's replayable frames and on the turns the
# window holds. A long turn is trimmed head-first and the oldest turn is
# dropped, so a chatty process cannot grow this without limit.
SSE_REPLAY_MAX_FRAMES = 1024
SSE_REPLAY_MAX_TURNS = 64
SSE_REPLAY_TTL = 300.0
# #681 P07d-4: a provider can think for longer than a proxy's idle timeout, and
# a silent socket looks dead. An SSE comment is invisible to EventSource and to
# the console's frame parser, but it is traffic: send one while a stream waits.
SSE_KEEPALIVE_SECONDS = 15.0
SSE_KEEPALIVE_FRAME = b": keepalive\n\n"
access_logger = logging.getLogger("lares.access")

WEB_DIR = Path(__file__).resolve().with_name("web")
STATIC_FILES = {
    "index.html": "text/html; charset=utf-8",
    "app.js": "text/javascript; charset=utf-8",
    "i18n.js": "text/javascript; charset=utf-8",
    "theme.js": "text/javascript; charset=utf-8",
    "locale.js": "text/javascript; charset=utf-8",
    "style.css": "text/css; charset=utf-8",
    "hearth.webp": "image/webp",
    "favicon.svg": "image/svg+xml",
}
# The only request paths that reach a file. Keeping the mapping explicit means a
# request path never becomes a path component: an unknown path is simply absent.
STATIC_ROUTES = {
    "/": "index.html",
    "/index.html": "index.html",
    "/ui": "index.html",
    "/ui/": "index.html",
    "/favicon.svg": "favicon.svg",
    "/assets/app.js": "app.js",
    "/assets/i18n.js": "i18n.js",
    "/assets/theme.js": "theme.js",
    "/assets/locale.js": "locale.js",
    "/assets/style.css": "style.css",
    "/assets/hearth.webp": "hearth.webp",
    "/assets/favicon.svg": "favicon.svg",
}
WEB_CSP = (
    "default-src 'self'; connect-src 'self'; img-src 'self' data:; "
    "style-src 'self'; script-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
)

DSAR_ENDPOINTS = "/v1/dsar/{user_id}/export and /v1/dsar/{user_id}/erase"
PUBLIC_BIND_FLAG = "--allow-unauthenticated-public"

# Grounding scores and citations are model-produced data. The service guard
# degrades a record it cannot encode, but the encoder is the last line: one
# value JSON rejects would otherwise kill the socket after the reply row was
# already stored (client sees ``RemoteDisconnected``, #294 F3). Project it into
# a type-and-length marker instead and keep the rest of the document.
#
# The marker carries no value content on purpose: a set or a custom object's
# ``repr`` can hold a user's own words, and a response or a log line must never
# echo a private relic back out.
def _projection_size(value: Any) -> Optional[int]:
    """``len(value)``, or ``None`` when the value cannot report one.

    Only the *number* leaves this function. ``len`` itself can raise: a
    ``__len__`` may throw, or return something Python rejects. That failure
    must not become the next crash — the marker then just carries the type —
    and it must not fall back to ``str``, which is the same trap twice (a
    custom ``__str__`` can raise, and its text can hold a user's own words).
    """

    try:
        return len(value)
    except Exception:
        return None


def _project_unserializable(value: Any) -> str:
    """A JSON ``default`` for values ``json.dumps`` cannot encode."""

    size = _projection_size(value)
    if size is None:
        return "<unserializable:{}>".format(type(value).__name__)
    return "<unserializable:{}:len={}>".format(type(value).__name__, size)


def _is_loopback_address(address: str) -> bool:
    try:
        parsed = ipaddress.ip_address(address.split("%", 1)[0])
    except ValueError:
        return False
    mapped = getattr(parsed, "ipv4_mapped", None)
    if mapped is not None:
        parsed = mapped
    return parsed.is_loopback


def _bindable_ipv4_address(address: str) -> Optional[str]:
    """Return the IPv4 address ``address`` binds as, or ``None`` for IPv6."""

    try:
        parsed = ipaddress.ip_address(address.split("%", 1)[0])
    except ValueError:
        return None
    mapped = getattr(parsed, "ipv4_mapped", None)
    if mapped is not None:
        return str(mapped)
    return str(parsed) if parsed.version == 4 else None


def loopback_bind_sockaddr(host: Optional[str], port: int = 0) -> Optional[tuple]:
    """Return the numeric sockaddr to bind, or ``None`` when ``host`` is unsafe.

    Judged as the socket would bind it (``getaddrinfo`` with ``AI_PASSIVE``),
    so empty/``None`` never count.  Both are refused before resolution because
    ``getaddrinfo("")`` raises and would lose the message naming the host, the
    flag and the exposed endpoints.  ``::ffff:127.0.0.1`` is normalised through
    ``ipv4_mapped``, ``localhost`` is judged by its resolved set, and a
    resolution failure fails closed.

    When every address in the resolved set is loopback, the returned sockaddr is
    the one to hand to ``bind()``.  Returning it, instead of the host string, is
    what closes the hole: ``bind()`` resolves a name again on its own, so a name
    that answered loopback for the guard could still answer ``0.0.0.0`` a
    moment later.  An IPv4 entry is preferred because the server socket is
    ``AF_INET``, and IPv4-mapped entries are returned as their IPv4 form.

    Raises ``UnsupportedBindFamily`` when nothing in the resolved set is
    bindable on that ``AF_INET`` socket even after ``ipv4_mapped`` normalisation
    (``::1``, ``::``, an IPv6-only name), and when a resolved entry is an IPv6
    address that is not loopback: skipping it would accept a set that mixes a
    public address with a loopback one. That is a family this server cannot
    bind, not an unsafe bind, and it is decided before any authentication gate.
    The class is chosen only after the whole set is judged: a public IPv4 entry
    refuses as exposure (``None``) even when a public IPv6 entry comes first, so
    the refusal does not depend on resolver order (#214).
    """

    if host is None or host == "":
        return None
    try:
        infos = socket.getaddrinfo(
            host, port, type=socket.SOCK_STREAM, flags=socket.AI_PASSIVE
        )
    except OSError:
        return None
    if not infos:
        return None
    bindable = []
    exposure = False
    unbindable = False
    for info in infos:
        sockaddr = info[4]
        if not sockaddr:
            return None
        address = _bindable_ipv4_address(str(sockaddr[0]))
        if address is None:
            if not _is_loopback_address(str(sockaddr[0])):
                unbindable = True
            continue
        if not _is_loopback_address(address):
            exposure = True
            continue
        bindable.append((address, int(sockaddr[1]), info[0]))
    # Judge the whole set before naming a class: the resolver's order is not
    # operator-controlled, so a set holding a public IPv4 must refuse as
    # exposure even when a public IPv6 entry comes first (#214). Exposure wins
    # because it is the stronger refusal; family refusal is the fallback.
    if exposure:
        return None
    if unbindable or not bindable:
        raise UnsupportedBindFamily(_unsupported_bind_family_message(host))
    chosen = bindable[0]
    for entry in bindable:
        if entry[2] == socket.AF_INET:
            chosen = entry
            break
    return (chosen[0], chosen[1])


def is_loopback_bind_host(host: Optional[str], port: int = 0) -> bool:
    """Return True when ``host`` may be bound to the loopback interface.

    That means every address it resolves to is loopback *and* at least one of
    them is bindable on this server's ``AF_INET`` socket (IPv4-mapped addresses
    are normalised to their IPv4 form).  An IPv6-only host is ``False``: this
    listener cannot bind it at all, even though the address itself is loopback.
    """

    try:
        return loopback_bind_sockaddr(host, port) is not None
    except UnsupportedBindFamily:
        return False


class UnsafeBindError(ValueError):
    """The requested bind would expose the service without authentication."""


class UnsupportedBindFamily(UnsafeBindError):
    """The host resolves to no address the ``AF_INET`` listener can bind."""


def _unsafe_bind_message(host: str) -> str:
    return (
        f"lares serve: refusing to bind host {host!r}: it is not loopback and "
        "authentication is disabled, so "
        f"{DSAR_ENDPOINTS} would be reachable without credentials from the "
        "network. Pass --token (or set LARES_TOKEN / LARES_AUTH_SECRET), or "
        f"pass {PUBLIC_BIND_FLAG} to accept the exposure."
    )


def _unsupported_bind_family_message(host: str) -> str:
    return (
        f"lares serve: refusing to bind host {host!r}: this server's listener "
        "is AF_INET (IPv4) only, so it cannot bind an IPv6 address. Pass an "
        "IPv4 loopback address such as 127.0.0.1, or a name that resolves to "
        "one."
    )


def _public_bind_warning(host: str) -> str:
    return (
        f"WARNING: {PUBLIC_BIND_FLAG}: authentication is disabled on "
        f"non-loopback host {host!r}; {DSAR_ENDPOINTS} are reachable without "
        "credentials from the network."
    )


class StreamReplay:
    """Bounded, process-local window of the frames one turn streamed (#519).

    A client that loses its connection keeps the cursor from the last frame it
    read (``Last-Event-ID``) and re-POSTs the same request; answering from here
    replays what it missed instead of opening a second turn. Deliberately
    in-process: a replica that never saw the turn answers 404 rather than
    inventing a reply. Turns are keyed by ``(tenant_id, turn_id)``: a turn id is
    guessable, so the tenant is part of the lookup rather than a check after it.
    """

    def __init__(
        self,
        *,
        max_frames: int = SSE_REPLAY_MAX_FRAMES,
        max_turns: int = SSE_REPLAY_MAX_TURNS,
        ttl: float = SSE_REPLAY_TTL,
        clock: Optional[Any] = None,
        store: Optional[Any] = None,
    ) -> None:
        self.max_frames = max(1, int(max_frames))
        self.max_turns = max(1, int(max_turns))
        self.ttl = max(0.0, float(ttl))
        self._clock = clock or time.time
        # #625 P07c-1: when the repository exposes the shared frame port, the
        # local window is a hot cache and every frame is also written through.
        # A replica that never saw the turn can then answer a resume from the
        # same database; without a store the window stays exactly process-local.
        self.store = store
        self._lock = threading.Lock()
        self._turns: "OrderedDict[Tuple[str, str], Dict[str, Any]]" = OrderedDict()
        # Turn ids that aged out, with the last seq they reached. Without them
        # an evicted turn looks like one that never existed, and the client
        # would be told 404 instead of "gap, the reply is still fetchable".
        self._gone: "OrderedDict[Tuple[str, str], int]" = OrderedDict()
        # Enough tombstones to outlive the turns that displaced them, still
        # finite: a process that streams forever cannot grow this unbounded.
        self.max_gone = max_turns * 8

    def open(self, tenant_id: str, turn_id: str) -> None:
        """Register a turn that is about to emit frames."""

        with self._lock:
            self._expire()
            key = (tenant_id, turn_id)
            self._turns[key] = {
                "frames": [],
                "done": None,
                "last_seq": 0,
                "touched": self._clock(),
            }
            self._turns.move_to_end(key)
            while len(self._turns) > self.max_turns:
                evicted, turn = self._turns.popitem(last=False)
                self._remember(evicted, turn["last_seq"])
        self._store_write(tenant_id, turn_id, 0, "__open__", {})

    def append(
        self, tenant_id: str, turn_id: str, event: str, payload: Any
    ) -> Optional[int]:
        """Record one frame and return its seq, or ``None`` if untracked."""

        key = (tenant_id, turn_id)
        with self._lock:
            turn = self._turns.get(key)
            if turn is None:
                return None
            turn["last_seq"] += 1
            seq = turn["last_seq"]
            frames = turn["frames"]
            frames.append((seq, event, payload))
            if len(frames) > self.max_frames:
                del frames[: len(frames) - self.max_frames]
            if event == "done":
                turn["done"] = payload
            turn["touched"] = self._clock()
            self._turns.move_to_end(key)
        self._store_write(tenant_id, turn_id, seq, event, payload)
        return seq

    def _store_write(
        self,
        tenant_id: str,
        turn_id: str,
        seq: int,
        event: str,
        payload: Any,
    ) -> None:
        """Write through to the shared window; the stream never blocks on it.

        The local window already holds the frame, so a journal failure degrades
        cross-replica resume to a 404 instead of failing a live stream. The
        per-turn cap and TTL are applied to the shared rows on the same call.
        """

        store = self.store
        if store is None:
            return
        now = self._clock()
        try:
            if seq == 0 and self.ttl > 0:
                store.prune_stream_frames(now - self.ttl)
            store.append_stream_frame(
                tenant_id, turn_id, seq, event, payload, now
            )
            store.prune_stream_frames(
                now - self.ttl, tenant_id=tenant_id, turn_id=turn_id,
                keep=self.max_frames,
            )
        except Exception:
            # The frame is still served from the local window. A gap in the
            # shared copy is reported by the next cross-replica resume, never
            # hidden behind a fabricated success.
            return

    def resume(self, tenant_id: str, turn_id: str, after_seq: int) -> Dict[str, Any]:
        """Frames after ``after_seq``, or why the gap cannot be filled.

        The local window wins when it knows the turn: it holds the frames this
        process wrote, including a turn whose shared copy has already been
        pruned. Otherwise the shared window is asked, so a client that moved to
        another replica still gets the same frames or the same ``stream_gap``.
        """

        key = (tenant_id, turn_id)
        with self._lock:
            self._expire()
            turn = self._turns.get(key)
            if turn is not None:
                frames = [frame for frame in turn["frames"] if frame[0] > after_seq]
                if frames and frames[0][0] != after_seq + 1:
                    # The head was trimmed, so seq+1..N is not contiguous with
                    # what is held: replaying it would hand over a hole.
                    return {"status": "evicted", "last_seq": turn["last_seq"]}
                turn["touched"] = self._clock()
                self._turns.move_to_end(key)
                return {
                    "status": "frames",
                    "frames": frames,
                    "last_seq": turn["last_seq"],
                }
            if key in self._gone:
                return {"status": "evicted", "last_seq": self._gone[key]}
        shared = self._resume_shared(tenant_id, turn_id, after_seq)
        return shared if shared is not None else {"status": "unknown", "last_seq": None}

    def _resume_shared(
        self, tenant_id: str, turn_id: str, after_seq: int
    ) -> Optional[Dict[str, Any]]:
        """Answer a resume from the database copy, or ``None`` when absent."""

        store = self.store
        if store is None:
            return None
        try:
            rows = store.list_stream_frames(tenant_id, turn_id, 0)
        except Exception:
            return None
        if not rows:
            return None
        last_seq = max(int(row["seq"]) for row in rows)
        frames = [row for row in rows if int(row["seq"]) > after_seq]
        if frames and int(frames[0]["seq"]) != (after_seq + 1):
            return {"status": "evicted", "last_seq": last_seq}
        if not frames and after_seq < last_seq:
            return {"status": "evicted", "last_seq": last_seq}
        return {
            "status": "frames",
            "frames": [
                (int(row["seq"]), row["event"], row["payload"])
                for row in frames
            ],
            "last_seq": last_seq,
        }

    def drop(self, tenant_id: str, conversation_id: str) -> int:
        """Forget every turn of one conversation, live or tombstoned (#545).

        Erasing a subject deletes the conversations their turns belong to, so
        the frames those turns streamed must stop being resident too: a window
        that outlived an erase would keep the reply text in process memory for
        the rest of its TTL, exactly what the session cache refuses to do.

        The tombstones go as well -- they name the erased turn, so leaving them
        would let ``stream_gap`` mention a conversation that no longer exists.
        Only keys under this ``(tenant, conversation)`` prefix are touched.
        """

        prefix = f"{conversation_id}:"
        removed = 0
        with self._lock:
            for store in (self._turns, self._gone):
                for key in [
                    key
                    for key in store
                    if key[0] == tenant_id and key[1].startswith(prefix)
                ]:
                    del store[key]
                    removed += 1
        if self.store is not None:
            try:
                self.store.drop_stream_frames(tenant_id, conversation_id)
            except Exception:
                # The erase itself must not fail because the replay journal is
                # down; the DSAR path still removed the conversation and the
                # in-process frames, and the next prune ages the rows out.
                pass
        return removed

    def _expire(self) -> None:
        cutoff = self._clock() - self.ttl
        while self.ttl > 0 and self._turns:
            key, turn = next(iter(self._turns.items()))
            if turn["touched"] >= cutoff:
                return
            self._turns.pop(key)
            self._remember(key, turn["last_seq"])

    def _remember(self, key: Tuple[str, str], last_seq: int) -> None:
        self._gone[key] = last_seq
        self._gone.move_to_end(key)
        while len(self._gone) > self.max_gone:
            self._gone.popitem(last=False)


class _Handler(BaseHTTPRequestHandler):
    server_version = "Lares/0.1"
    protocol_version = "HTTP/1.1"

    # ------------------------------------------------------------------ request
    def _handle(self) -> None:
        # ``LARES_TRACE_ENABLED=0`` means no trace output at all: no span
        # collection, no export, and no ``Traceparent`` on the response. An
        # inbound ``Traceparent`` is ignored rather than continued, because
        # advertising a span that is never recorded would be a lie.
        trace_enabled = bool(
            getattr(
                self.server.app,
                "trace_enabled",
                getattr(self.server.config, "trace_enabled", True),
            )
        )
        incoming = (
            parse_traceparent(
                self.headers.get("Traceparent")
                or self.headers.get("traceparent")
            )
            if trace_enabled
            else None
        )
        rate = float(
            getattr(
                self.server.app,
                "trace_sample_rate",
                getattr(self.server.config, "trace_sample_rate", 1.0),
            )
            or 0.0
        )
        inbound_trace_id = None
        if trace_enabled:
            raw_trace_id = (
                self.headers.get("X-Lares-Trace-Id")
                or self.headers.get("x-lares-trace-id")
                or ""
            ).strip()
            if INBOUND_TRACE_ID_RE.match(raw_trace_id):
                inbound_trace_id = raw_trace_id
        if inbound_trace_id is not None:
            # The caller owns this id for the whole call chain; start a fresh
            # span and do not fuse it with an unrelated ``Traceparent``.
            context = TraceContext(
                trace_id=inbound_trace_id,
                span_id=new_span_id(),
                sampled=should_sample(rate),
            )
            incoming = None
        else:
            context = incoming or TraceContext(
                trace_id=new_trace_id(),
                span_id=new_span_id(),
                sampled=should_sample(rate),
            )
        path = urlparse(self.path).path
        trace_this_request = (
            trace_enabled and path != "/metrics" and self.command != "OPTIONS"
        )
        http_trace = TraceCollector(
            None,
            turn_id="http:" + new_span_id(),
            trace_id=context.trace_id,
            parent_span_id=incoming.span_id if incoming is not None else None,
            exporter=getattr(self.server, "trace_exporter", None),
            sampled=context.sampled,
            persist=False,
            metrics=self.server.metrics,
            root_name="http.request",
            enabled=trace_this_request,
        )
        server_span_id = (
            http_trace.current_span_id()
            if trace_this_request
            else new_span_id()
        ) or new_span_id()
        bound = TraceContext(
            trace_id=context.trace_id,
            span_id=server_span_id,
            sampled=context.sampled,
            tracestate=context.tracestate,
        )
        self._http_trace = http_trace
        self._http_status = 500
        self._response_traceparent = (
            format_traceparent(bound) if trace_enabled else None
        )
        self._response_trace_id = inbound_trace_id if trace_enabled else None
        http_trace.set(
            {
                "http.method": self.command,
                "http.path": urlparse(self.path).path,
                "http.flavor": self.request_version,
            }
        )
        with bind_trace(bound), capture_trace(http_trace):
            try:
                self._handle_bound()
            except BaseException:
                self._http_status = 500
                raise
            finally:
                http_trace.set({"http.status_code": self._http_status})
                http_trace.finish(
                    status="error" if self._http_status >= 500 else None
                )

    def _handle_bound(self) -> None:
        self._private_response = False
        request_id = self.headers.get("X-Request-Id") or new_request_id()
        request_id_var.set(request_id)
        parsed = urlparse(self.path)
        origin = self._cors_origin()
        wants_stream = parse_qs(parsed.query).get("stream", ["0"])[0].lower() in (
            "1",
            "true",
            "yes",
        )

        if parsed.path == "/metrics":
            self._http_status = 200
            self._refresh_queue_metrics()
            self._send_text(200, self.server.metrics.render(), origin=origin)
            return

        if self.command == "OPTIONS":
            self._http_status = 204
            self._send_text(204, "", origin=origin)
            return

        route = route_template(parsed.path)
        method = (
            self.command
            if self.command
            in {"GET", "HEAD", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"}
            else "other"
        )
        timer = Timer(
            self.server.metrics,
            "lares_request_duration_seconds",
            {"method": method, "path": route},
        )
        status = 500
        started = time.perf_counter()
        with timer:
            try:
                status = self._dispatch(parsed, origin, wants_stream, request_id)
            finally:
                self._http_status = status
                elapsed = time.perf_counter() - started
                self.server.metrics.histogram(
                    "lares_request_latency_seconds",
                    elapsed,
                    REQUEST_LATENCY_BUCKETS,
                    labels={"method": method, "route": route},
                )
                self.server.metrics.inc(
                    "lares_requests_total",
                    labels={"method": method, "status": str(status)},
                )
                if status >= 400:
                    self.server.metrics.inc(
                        "lares_request_errors_total",
                        labels={
                            "route": route,
                            "status_class": f"{status // 100}xx",
                        },
                    )
                access_logger.info(
                    "request",
                    extra={
                        "fields": {
                            "method": self.command,
                            "path": parsed.path,
                            "status": status,
                            "duration_ms": round(elapsed * 1000, 3),
                            "remote": self.client_address[0]
                            if self.client_address
                            else "-",
                        }
                    },
                )

    @staticmethod
    def _static_name(path: str) -> Optional[str]:
        return STATIC_ROUTES.get(path)

    def _send_static(self, name: str, *, head: bool = False) -> None:
        root = WEB_DIR.resolve()
        target = (root / name).resolve()
        if name not in STATIC_FILES or not target.is_relative_to(root):
            self._send_json(
                404, {"error": {"code": "not_found", "message": "asset not found"}}
            )
            return
        try:
            body = target.read_bytes()
        except OSError:
            self._send_json(
                404, {"error": {"code": "not_found", "message": "asset not found"}}
            )
            return
        self.send_response(200)
        self.send_header("Content-Type", STATIC_FILES[name])
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", WEB_CSP)
        self.send_header("Referrer-Policy", "no-referrer")
        self.end_headers()
        if not head:
            self.wfile.write(body)

    def _dispatch(
        self,
        parsed: Any,
        origin: Optional[str],
        wants_stream: bool,
        request_id: str,
    ) -> int:
        if self.command in ("GET", "HEAD"):
            name = self._static_name(parsed.path)
            if name is not None:
                self._send_static(name, head=self.command == "HEAD")
                return 200
            if parsed.path.startswith("/assets/"):
                self._send_json(
                    404,
                    {"error": {"code": "not_found", "message": "asset not found"}},
                    request_id=request_id,
                    origin=origin,
                )
                return 404

        length = int(self.headers.get("Content-Length") or 0)
        if length > self.server.config.max_body_bytes:
            self._send_json(
                413,
                {"error": {"code": "payload_too_large", "message": "request body too large"}},
                request_id=request_id,
                origin=origin,
            )
            return 413

        key = bearer_token(dict(self.headers)) or (self.client_address[0] if self.client_address else "-")
        cost = route_cost(self.command, self.path)
        allowed, retry_after = self.server.limiter.allow(key, cost=cost)
        if not allowed:
            self._send_json(
                429,
                {
                    "error": {
                        "code": "rate_limited",
                        "message": "too many requests",
                        # The raw bearer token never goes into a body or a log;
                        # the bucket is the same digest the store holds.
                        "bucket": bucket_key(key),
                        "limit": self.server.limiter.rate_per_minute,
                        "cost": cost,
                        "retry_after": retry_after,
                    }
                },
                request_id=request_id,
                origin=origin,
                extra_headers={"Retry-After": str(max(1, math.ceil(retry_after)))},
            )
            return 429

        raw = self.rfile.read(length) if length else b""
        login_status = self.server.login.handle(self, parsed)
        if login_status is not None:
            return login_status
        if parsed.path.startswith("/v1/webhooks/"):
            parts = [part for part in parsed.path.split("/") if part]
            provider = parts[2] if len(parts) >= 3 else ""
            try:
                status, payload = self.server.app.handle_payment_webhook(
                    provider, raw, dict(self.headers)
                )
            except LaresError as error:
                status, payload = error.status, error.to_payload()
            self._send_json(
                status, payload, request_id=request_id, origin=origin
            )
            return status

        body_hash = hashlib.sha256(raw).hexdigest()
        body: Optional[Dict[str, Any]] = None
        if raw:
            try:
                body = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                self._send_json(
                    400,
                    {"error": {"code": "bad_request", "message": "invalid JSON body"}},
                    request_id=request_id,
                    origin=origin,
                )
                return 400

        idempotency_key = self.headers.get("Idempotency-Key")
        reservation: Optional[Dict[str, Any]] = None
        # Session responses carry a bearer token; a replay would outlive a DSAR
        # erase, so never cache this route. Compare parsed segments, not the raw
        # path: "/v1/auth/session/" and "/v1//auth/session" hit the same handler.
        segments = [part for part in parsed.path.split("/") if part]

        # A streaming chat completion is an SSE response, so it must bypass the
        # idempotency cache entirely: replaying buffered frames is not a stream
        # and would hide a disconnect from the turn's finalisation.
        if (
            self.command == "POST"
            and segments == ["v1", "chat", "completions"]
            and isinstance(body, dict)
            and body.get("stream") is True
        ):
            return self._dispatch_chat_completions_stream(
                body, request_id, origin
            )

        cacheable = segments != ["v1", "auth", "session"]
        if (
            cacheable
            and idempotency_key
            and self.command in ("POST", "PATCH", "DELETE")
            and not wants_stream
            # A resume replays frames; a cached JSON body is not a stream.
            and not self.headers.get("Last-Event-ID")
        ):
            if len(idempotency_key) > MAX_IDEMPOTENCY_KEY_LENGTH:
                self._send_json(
                    400,
                    {
                        "error": {
                            "code": "bad_request",
                            "message": "Idempotency-Key is too long",
                        }
                    },
                    request_id=request_id,
                    origin=origin,
                )
                return 400
            reservation = self.server.app.repo.begin_idempotency(
                idempotency_key,
                self.command,
                parsed.path,
                body_hash,
                ttl=self.server.config.idempotency_ttl,
                lease=self.server.config.idempotency_lease,
                owner=self._idempotency_owner(),
            )
            outcome = reservation["outcome"]
            if outcome in ("method_conflict", "path_conflict", "body_conflict"):
                # #625 P07c-3: a reused key with a different request is a
                # conflict, distinct from the ordinary replay below.
                self.server.metrics.inc("lares_idempotency_conflicts_total")
                message = (
                    "Idempotency-Key was reused with a different body"
                    if outcome == "body_conflict"
                    else "Idempotency-Key was reused for a different request"
                )
                self._send_json(
                    409,
                    {"error": {"code": "idempotency_conflict", "message": message}},
                    request_id=request_id,
                    origin=origin,
                )
                return 409
            if outcome == "in_flight":
                # Another owner holds an unexpired lease: also not a replay,
                # and the client is expected to retry after ``Retry-After``.
                self.server.metrics.inc("lares_idempotency_conflicts_total")
                self._send_json(
                    409,
                    {
                        "error": {
                            "code": "idempotency_in_progress",
                            "message": (
                                "another request with this Idempotency-Key is "
                                "still in progress"
                            ),
                        }
                    },
                    request_id=request_id,
                    origin=origin,
                    extra_headers={
                        "Retry-After": str(
                            max(1, math.ceil(reservation.get("retry_after", 0.0)))
                        )
                    },
                )
                return 409
            if outcome == "replay":
                self.server.metrics.inc("lares_idempotency_replays_total")
                row = reservation["row"]
                stored = dict(row.get("response_headers") or {})
                content_type = stored.pop("Content-Type", None)
                stored["Idempotent-Replayed"] = "true"
                status = int(row.get("status_code") or row["status"])
                self._send_json(
                    status,
                    row["response"],
                    request_id=request_id,
                    origin=origin,
                    extra_headers=stored,
                    json_headers=(
                        {"Content-Type": content_type} if content_type else None
                    ),
                )
                return status
            assert outcome == "owner"

        if (
            self.command == "POST"
            and parsed.path.endswith("/messages")
            # A reconnect names the turn it wants to continue. Routing on the
            # header as well as the query means a client that re-sends its last
            # request verbatim (without ?stream=1) still replays instead of
            # generating a duplicate turn (#519).
            and (wants_stream or self.headers.get("Last-Event-ID"))
        ):
            return self._dispatch_stream(parsed, body, request_id, origin)

        status, payload = self.server.app.dispatch(
            self.command, self.path, body, dict(self.headers)
        )

        if reservation is not None:
            # Owner-guarded: a request that overran its lease must not overwrite
            # the row its successor now owns.
            self.server.app.repo.finish_idempotency(
                idempotency_key,
                reservation["owner"],
                status,
                payload,
                dict(JSON_HEADERS),
                ttl=self.server.config.idempotency_ttl,
            )

        self._send_json(
            status,
            payload,
            request_id=request_id,
            origin=origin,
            extra_headers=self._turn_headers(segments, payload),
        )
        return status

    def _turn_headers(
        self, segments: list, payload: Any
    ) -> Optional[Dict[str, str]]:
        """Name the turn and trace a JSON response belongs to (#52).

        Native message writes and compat completions both answer with the turn
        they produced; clients (and the conformance tests) use these to join a
        reply to its trace without a second lookup.
        """

        if not isinstance(payload, dict):
            return None
        headers: Dict[str, str] = {}
        error = payload.get("error")
        if isinstance(error, dict) and error.get("code") == "overloaded":
            # A 429 without the header is invisible to well-behaved clients and
            # proxies, and the body's number is only useful if it is the same.
            # The code lives inside the envelope every other error uses.
            wait = error.get("retry_after")
            if isinstance(wait, (int, float)):
                headers["Retry-After"] = str(max(1, math.ceil(wait)))
        turn_id = None
        if (
            self.command == "POST"
            and segments == ["v1", "chat", "completions"]
        ):
            turn_id = (payload.get("lares") or {}).get("turn_id")
        elif (
            self.command == "POST"
            and len(segments) == 4
            and segments[:2] == ["v1", "conversations"]
            and segments[3] == "messages"
            and payload.get("turn") is not None
        ):
            turn_id = turn_key(segments[2], int(payload["turn"]))
        if turn_id:
            headers["X-Lares-Turn-Id"] = str(turn_id)
            trace_id = current_trace_id()
            if trace_id:
                headers["X-Lares-Trace-Id"] = trace_id
        return headers or None

    @staticmethod
    def _idempotency_owner() -> str:
        """Process-unique lease owner so a restart cannot reuse a stale lease."""

        return f"{os.getpid()}:{uuid.uuid4().hex}"

    def _dispatch_stream(
        self,
        parsed: Any,
        body: Optional[Dict[str, Any]],
        request_id: str,
        origin: Optional[str],
    ) -> int:
        from .errors import LaresError

        parts = [part for part in parsed.path.split("/") if part]
        if len(parts) != 4 or parts[:2] != ["v1", "conversations"]:
            status, payload = self.server.app.dispatch(
                "POST", parsed.path, body or {}, dict(self.headers)
            )
            self._send_json(status, payload, request_id=request_id, origin=origin)
            return status
        conversation_id = parts[2]

        last_event_id = self.headers.get("Last-Event-ID")
        if last_event_id:
            return self._resume_stream(
                conversation_id, last_event_id, request_id=request_id, origin=origin
            )

        try:
            handle = self.server.app.open_stream(
                conversation_id, body or {}, dict(self.headers)
            )
        except LaresError as error:
            self._send_json(
                error.status,
                error.to_payload(),
                request_id=request_id,
                origin=origin,
            )
            return error.status
        except Exception as error:  # pragma: no cover - defensive boundary
            self._send_json(
                500,
                {"error": {"code": "internal_error", "message": str(error)}},
                request_id=request_id,
                origin=origin,
            )
            return 500

        self._send_stream(handle, request_id=request_id, origin=origin)
        return 200

    @staticmethod
    def _parse_event_id(raw: str) -> Tuple[Optional[str], int]:
        """Split ``<turn_id>:<seq>`` from the right: the turn id has a colon."""

        turn, _, seq = raw.strip().rpartition(":")
        if not turn or not seq.isdigit():
            return None, 0
        return turn, int(seq)

    def _resume_tenant(self, conversation_id: str) -> Optional[str]:
        """The tenant a resume may read, or ``None`` if it may read nothing.

        Mirrors ``open_stream``'s chain on purpose: authenticate, set the
        principal, enforce the key's stream scope, then load the conversation
        under ``current_tenant()``. The load is also the erasure check -- a
        conversation that is gone has no stream to continue.
        """

        app = self.server.app
        try:
            principal = app._authenticate(dict(self.headers))
            if principal is None:
                principal = {
                    "sub": "local",
                    "mode": "local",
                    "tenant_id": "default",
                    "roles": ["admin"],
                }
            set_principal(principal)
            app._authorise_key(
                "POST", ["v1", "conversations", conversation_id, "stream"]
            )
            if (
                app.repo.get_conversation(
                    conversation_id, tenant_id=current_tenant()
                )
                is None
            ):
                return None
            return current_tenant()
        except Exception:
            return None
        finally:
            app.clear_principal()

    def _resume_stream(
        self,
        conversation_id: str,
        last_event_id: str,
        *,
        request_id: Optional[str],
        origin: Optional[str],
    ) -> int:
        """Replay the frames a reconnecting client missed (#519).

        The request body is ignored on purpose: the turn already exists, so
        running it again would be the duplicate-write this route exists to
        prevent. Nothing here opens a turn, so nothing here can create one.

        Every refusal is 404 ``unknown_turn`` with the same body as a turn that
        never existed: an unauthenticated caller, a key from another tenant and
        an erased conversation must not learn that frames were ever here.
        """

        turn_id, seq = self._parse_event_id(last_event_id)
        # A replay hands out the same frames a stream would, so it has to pass
        # the same gate: authentication, the key's stream scope, and a
        # conversation load under that tenant (``open_stream``,
        # ``service.py:3037-3051``). Turn ids are guessable
        # (``<conversation>:<turn>``), so the tenant is part of the window key
        # rather than a check after the lookup.
        tenant_id = self._resume_tenant(conversation_id)
        if (
            tenant_id is None
            or turn_id is None
            or not turn_id.startswith(f"{conversation_id}:")
        ):
            window = {"status": "unknown"}
        else:
            window = self.server.stream_replay.resume(tenant_id, turn_id, seq)
        self.server.metrics.inc("lares_stream_resumes_total")
        if window["status"] == "evicted":
            self.server.metrics.inc("lares_stream_gaps_total")
        if window["status"] == "unknown":
            self._send_json(
                404,
                {
                    "error": {
                        "code": "unknown_turn",
                        "message": "Last-Event-ID does not name a streamable turn",
                    }
                },
                request_id=request_id,
                origin=origin,
            )
            return 404

        self._open_sse(turn_id=turn_id, request_id=request_id, origin=origin)
        if window["status"] == "evicted":
            # The reply itself is persisted and fetchable from
            # GET /v1/conversations/{id}/messages; only the live frames are
            # gone. Say so instead of replaying a stream with a hole in it, and
            # deliberately do not fake a ``done``.
            self._sse(
                "stream_gap",
                {
                    "turn_id": turn_id,
                    "last_seq": window["last_seq"],
                    "reason": "evicted",
                },
            )
            return 200

        for frame_seq, event, payload in window["frames"]:
            self._sse(event, payload, frame_id=f"{turn_id}:{frame_seq}")
        return 200

    def _dispatch_chat_completions_stream(
        self,
        body: Dict[str, Any],
        request_id: str,
        origin: Optional[str],
    ) -> int:
        """Serve ``stream=true`` on ``POST /v1/chat/completions`` (#52)."""

        from .errors import LaresError

        try:
            handle = self.server.app.open_chat_completions_stream(
                body, dict(self.headers), abort_check=self._client_gone
            )
        except LaresError as error:
            self._send_json(
                error.status,
                error.to_payload(),
                request_id=request_id,
                origin=origin,
            )
            return error.status
        except Exception as error:  # pragma: no cover - defensive boundary
            self._send_json(
                500,
                {"error": {"code": "internal_error", "message": str(error)}},
                request_id=request_id,
                origin=origin,
            )
            return 500

        if handle.meta.get("aborted"):
            # The peer vanished before the first delta. The service already
            # finalised the partial turn and closed the trace; there is nobody
            # left to answer, so drop the connection without a response.
            self.close_connection = True
            return 499

        self._send_openai_stream(handle, request_id=request_id, origin=origin)
        return 200

    def _client_gone(self) -> bool:
        """Cheap non-consuming probe for a peer that closed its write side.

        Called between generated chunks while the reply is being buffered for
        screening. Reading with ``MSG_PEEK`` never consumes a pipelined request,
        so a keep-alive client that sends its next request early is not
        mistaken for a disconnect.
        """

        try:
            readable, _, _ = select.select([self.connection], [], [], 0)
            if not readable:
                return False
            return self.connection.recv(1, socket.MSG_PEEK) == b""
        except (OSError, ValueError):
            return True

    def _send_openai_stream(
        self,
        handle: Any,
        *,
        request_id: Optional[str] = None,
        origin: Optional[str] = None,
    ) -> None:
        extra = {}
        if handle.meta.get("turn_id"):
            extra["X-Lares-Turn-Id"] = str(handle.meta["turn_id"])
        if handle.meta.get("trace_id"):
            extra["X-Lares-Trace-Id"] = str(handle.meta["trace_id"])
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Accel-Buffering", "no")
        self.send_header("Connection", "close")
        self._common_headers(request_id, origin, extra)
        self.end_headers()
        self.close_connection = True

        lock = self._sse_guard()

        def write(raw: str) -> None:
            encoded = raw.encode("utf-8")
            with lock:
                self.wfile.write(encoded)
                self.wfile.flush()

        stop, heartbeat = self._start_sse_keepalive()
        try:
            for frame in handle.events:
                write(frame)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except LaresError as error:
            # A failure after the headers cannot change the status; report it
            # as an SSE error frame and close the stream cleanly.
            try:
                write(
                    "data: "
                    + json.dumps(
                        error.to_payload(), default=_project_unserializable
                    )
                    + "\n\n"
                )
                write(DONE_FRAME)
            except (BrokenPipeError, ConnectionResetError):
                pass
        finally:
            self._stop_sse_keepalive(stop, heartbeat)
            close = getattr(handle.events, "close", None)
            if close is not None:
                close()
            self.server.app.clear_principal()

    # ----------------------------------------------------------------- response
    def _send_json(
        self,
        status: int,
        payload: Dict[str, Any],
        *,
        request_id: Optional[str] = None,
        origin: Optional[str] = None,
        extra_headers: Optional[Dict[str, str]] = None,
        json_headers: Optional[Dict[str, str]] = None,
    ) -> None:
        data = json.dumps(
            payload, ensure_ascii=False, default=_project_unserializable
        ).encode("utf-8")
        self.send_response(status)
        for header, value in (json_headers or JSON_HEADERS).items():
            self.send_header(header, value)
        self.send_header("Content-Length", str(len(data)))
        self._common_headers(request_id, origin, extra_headers)
        self.end_headers()
        self.wfile.write(data)

    def _refresh_queue_metrics(self) -> None:
        """Recompute the queue gauges before rendering a scrape.

        A scrape is a request for the present, but most metrics here are pushed
        at the moment something happens. Depth is not: nobody writes it when a
        job merely sits there, so it is read from the repository here instead.

        Failure is counted, not raised: a database hiccup must not turn
        ``/metrics`` into a 500 that takes the collector's view of the whole
        process with it, and the counter makes the miss visible rather than
        silently freezing the last family (``replace_family`` would otherwise
        leave the previous scrape looking current).
        """

        repository = getattr(self.server.app, "repo", None)
        if repository is None:
            return
        reads = self.server.queue_reads(repository)
        try:
            emit_queue_metrics(self.server.metrics, reads)
        except Exception:  # noqa: BLE001 - see the docstring
            self.server.metrics.inc("lares_queue_metrics_failed_total")

    def _send_text(
        self,
        status: int,
        text: str,
        *,
        origin: Optional[str] = None,
        content_type: str = "text/plain; charset=utf-8",
    ) -> None:
        data = text.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self._common_headers(None, origin, None)
        self.end_headers()
        self.wfile.write(data)

    def _open_sse(
        self,
        *,
        turn_id: Optional[str] = None,
        trace_id: Optional[str] = None,
        request_id: Optional[str] = None,
        origin: Optional[str] = None,
    ) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Accel-Buffering", "no")
        self.send_header("Connection", "close")
        extra = {}
        if turn_id:
            extra["X-Lares-Turn-Id"] = str(turn_id)
        if trace_id:
            extra["X-Lares-Trace-Id"] = str(trace_id)
        self._common_headers(request_id, origin, extra or None)
        self.end_headers()
        self.close_connection = True

    def _send_stream(
        self,
        handle: Any,
        *,
        request_id: Optional[str] = None,
        origin: Optional[str] = None,
    ) -> None:
        self._open_sse(
            turn_id=handle.meta.get("turn_id"),
            trace_id=handle.meta.get("trace_id"),
            request_id=request_id,
            origin=origin,
        )

        turn_id = handle.meta.get("turn_id")
        tenant_id = current_tenant()
        replay = self.server.stream_replay

        def emit(event: str, data: Dict[str, Any]) -> None:
            # Record before the write: a frame that dies on the socket is still
            # part of the turn the client is about to resume.
            seq = (
                replay.append(tenant_id, turn_id, event, data) if turn_id else None
            )
            self._sse(event, data, frame_id=f"{turn_id}:{seq}" if seq else None)

        if turn_id:
            replay.open(tenant_id, turn_id)
        emit("meta", handle.meta)
        stop, heartbeat = self._start_sse_keepalive()
        try:
            for frame in handle.events:
                event = frame.get("event")
                if event == "chunk":
                    emit("chunk", {"text": frame.get("text")})
                else:
                    emit(str(event), frame.get("payload") or {})
        finally:
            self._stop_sse_keepalive(stop, heartbeat)
            # A client that vanishes mid-stream leaves the generator suspended
            # at a yield. Close it here so the partial attempt is billed instead
            # of waiting for GC to finalize the frame.
            close = getattr(handle.events, "close", None)
            if close is not None:
                close()
            self.server.app.clear_principal()

    def _sse_guard(self) -> threading.Lock:
        """The lock that serialises SSE writes and the keepalive thread."""

        lock = getattr(self, "_sse_lock", None)
        if lock is None:
            lock = threading.Lock()
            self._sse_lock = lock
        return lock

    def _start_sse_keepalive(
        self,
    ) -> Tuple[threading.Event, threading.Thread]:
        """Send an SSE comment while the frame loop is blocked on the model.

        A provider that takes 20 seconds to emit its first token otherwise
        leaves the socket silent long enough for a proxy to close it, which the
        client can only read as a dead stream. Comments are ignored by every
        SSE parser, so this adds liveness without inventing a frame.
        """

        stop = threading.Event()
        lock = self._sse_guard()

        def beat() -> None:
            while not stop.wait(SSE_KEEPALIVE_SECONDS):
                try:
                    with lock:
                        self.wfile.write(SSE_KEEPALIVE_FRAME)
                        self.wfile.flush()
                except OSError:
                    # The peer is gone. The frame loop will notice on its next
                    # write; there is nothing useful to raise from this thread.
                    return

        thread = threading.Thread(
            target=beat, name="lares-sse-keepalive", daemon=True
        )
        thread.start()
        return stop, thread

    def _stop_sse_keepalive(
        self, stop: threading.Event, thread: threading.Thread
    ) -> None:
        stop.set()
        thread.join(timeout=1.0)

    def _sse(
        self,
        event: str,
        data: Dict[str, Any],
        *,
        frame_id: Optional[str] = None,
    ) -> None:
        """Write one frame.

        ``frame_id`` is the reconnect cursor (#519) and goes first: a client
        that dies mid-frame must still be able to tell which frame it holds,
        and SSE readers take the last complete ``id:`` they parsed. The id is
        turn-scoped (``<turn_id>:<seq>``) because seq restarts at 1 per turn.
        """

        prefix = f"id: {frame_id}\n" if frame_id else ""
        frame = (
            prefix
            + f"event: {event}\ndata: "
            + json.dumps(data, ensure_ascii=False, default=_project_unserializable)
            + "\n\n"
        )
        encoded = frame.encode("utf-8")
        lock = getattr(self, "_sse_lock", None)
        if lock is None:
            self.wfile.write(encoded)
            self.wfile.flush()
            return
        with lock:
            self.wfile.write(encoded)
            self.wfile.flush()

    def _common_headers(
        self,
        request_id: Optional[str],
        origin: Optional[str],
        extra_headers: Optional[Dict[str, str]],
    ) -> None:
        if getattr(self, "_private_response", False):
            self.send_header("Cache-Control", "private, no-store")
        if request_id:
            self.send_header("X-Request-Id", request_id)
        # #60: the shed phase is on every response, not just on the ones that
        # were shed, so a client (and a dashboard) can see the service is
        # holding itself back even while its own request succeeded.
        phase = getattr(
            getattr(getattr(self, "server", None), "app", None), "loadshed", None
        )
        if phase is not None:
            self.send_header("x-lares-degraded", phase.phase())
        traceparent = getattr(self, "_response_traceparent", None)
        if traceparent:
            self.send_header("Traceparent", traceparent)
        trace_id = getattr(self, "_response_trace_id", None)
        # Only a validated 32-hex id may reach a response header; the inbound
        # value is already checked, this keeps the header sink defense in depth.
        if isinstance(trace_id, str) and INBOUND_TRACE_ID_RE.match(trace_id):
            self.send_header("X-Lares-Trace-Id", trace_id)
        if origin:
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Vary", "Origin")
            self.send_header(
                "Access-Control-Allow-Headers",
                "Authorization, Content-Type, Idempotency-Key, X-Request-Id, "
                "X-Lares-Trace-Id, Traceparent, Tracestate",
            )
            self.send_header(
                "Access-Control-Allow-Methods", "GET, POST, PATCH, DELETE, OPTIONS"
            )
        if extra_headers:
            for header, value in extra_headers.items():
                self.send_header(header, value)

    def _cors_origin(self) -> Optional[str]:
        origin = self.headers.get("Origin")
        allowed = self.server.config.allowed_origins
        if not origin or not allowed:
            return None
        if "*" in allowed:
            return "*"
        return origin if origin in allowed else None

    def do_GET(self) -> None:
        self._handle()

    def do_POST(self) -> None:
        self._handle()

    def do_PATCH(self) -> None:
        self._handle()

    def do_DELETE(self) -> None:
        self._handle()

    def do_OPTIONS(self) -> None:
        self._handle()

    def do_HEAD(self) -> None:
        # Only the console has a meaningful HEAD: static assets can be probed
        # for freshness without reading the API. Everything else is a 404 with
        # no body, so a HEAD never fabricates a JSON document.
        parsed = urlparse(self.path)
        name = self._static_name(parsed.path)
        if name is not None:
            self._send_static(name, head=True)
            return
        self.send_response(404)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def log_message(self, fmt: str, *args: Any) -> None:
        if getattr(self.server, "verbose", False) and "/auth/" not in self.path:
            super().log_message(fmt, *args)


class _CachedQueueReads:
    """One queue snapshot per second, whatever the scrape rate is.

    ``/metrics`` is answered before ``_dispatch`` runs, so it takes no
    credential, and a scrape's only expensive work is the two aggregate reads
    below (``job_stats`` and ``job_aging``). Left uncached, a plain ``curl``
    loop turns an unauthenticated endpoint into unbounded SQLite work.

    Only these reads are cached: counters written by real requests keep
    counting, so a scrape still reflects traffic immediately. Depth and age can
    be up to ``ttl`` stale, which is inside Prometheus' own scrape interval and
    is the trade this exists to make.

    The lock makes a miss single-flight: a burst of concurrent scrapes waits for
    one aggregate read instead of each doing its own, which is the same
    unauthenticated amplification with fewer requests.
    """

    def __init__(self, repository: Any, ttl: float = QUEUE_METRICS_TTL) -> None:
        self._repository = repository
        self._ttl = ttl
        self._lock = threading.Lock()
        self._snapshot: Optional[Tuple[float, Dict[str, Any], Dict[str, Any]]] = None

    def _current(self) -> Tuple[float, Dict[str, Any], Dict[str, Any]]:
        with self._lock:
            now = time.monotonic()
            snapshot = self._snapshot
            if snapshot is not None and now - snapshot[0] < self._ttl:
                return snapshot
            # Both reads happen on a miss, so one scrape is one snapshot even
            # though ``emit_queue_metrics`` asks for them separately.
            fresh = (now, self._repository.job_stats(), self._repository.job_aging())
            self._snapshot = fresh
            return fresh

    def matches(self, repository: Any) -> bool:
        return self._repository is repository

    def job_stats(self) -> Dict[str, Any]:
        return self._current()[1]

    def job_aging(self) -> Dict[str, Any]:
        return self._current()[2]


class LaresServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def queue_reads(self, repository: Any) -> "_CachedQueueReads":
        """The snapshot cache these scrapes read through.

        Rebuilt when the repository differs, so a server that swaps its app
        (tests do) cannot serve numbers from the previous database.
        """

        reads = self._queue_reads
        if reads is None or not reads.matches(repository):
            reads = _CachedQueueReads(repository)
            self._queue_reads = reads
        return reads

    def _drop_replay_window(
        self, tenant_id: str, conversation_ids: Sequence[str]
    ) -> None:
        """Forget the frames of conversations a DSAR erase removed (#545).

        Subscribed to ``App`` at construction rather than called from the erase
        path: the window lives here, and ``service`` must not import a
        transport.
        """

        for conversation_id in conversation_ids:
            self.stream_replay.drop(tenant_id, conversation_id)

    def __init__(
        self,
        app: App,
        config: Optional[Config] = None,
        host: str = "127.0.0.1",
        port: int = 8787,
        verbose: bool = False,
        allow_unauthenticated_public: bool = False,
    ) -> None:
        self.app = app
        self.config = config or Config()
        self.login = Login(self.config, getattr(app, "auth_secret", None))
        self.verbose = verbose
        # #519: the SSE replay window. Per-server, not module-global, so two
        # servers in one process (and two tests) never share frames. #625:
        # the repository is the shared copy, so a second replica can answer a
        # resume; an adapter without the stream port leaves it process-local.
        repository = getattr(app, "repo", None)
        shared = (
            repository
            if hasattr(repository, "append_stream_frame")
            else None
        )
        self.stream_replay = StreamReplay(
            max_frames=self.config.stream_replay_max_frames,
            max_turns=self.config.stream_replay_max_turns,
            ttl=self.config.stream_replay_ttl,
            store=shared,
        )
        # #545: erasing a subject removes the conversations their turns belong
        # to, so the window subscribes to that event. The seam sits on the
        # ``App`` side (``conversation_erase_hooks``) because ``service`` must
        # not import this module.
        app.conversation_erase_hooks.append(self._drop_replay_window)
        self.metrics = getattr(app, "metrics", None) or Metrics()
        # #380: one queue snapshot per second, shared by every scrape this
        # server answers. Kept per-server rather than module-global so two
        # servers in one process (and two tests) never share a snapshot.
        self._queue_reads: Optional[_CachedQueueReads] = None
        self.trace_exporter = getattr(app, "trace_exporter", None)
        # #234: with ``LARES_RATE_LIMIT_STORE`` unset this is the same
        # in-process limiter as before; ``database`` puts the buckets in the
        # configured database so N replicas share one limit.
        self.limiter = build_rate_limiter(self.config)
        # The guard lives at the bind decision, so a library caller
        # (``LaresServer(host="")``) and the container path hit the same check
        # as the CLI.  Credentials: ``--token`` (``app.token``), ``LARES_TOKEN``
        # (``config.token``), ``LARES_AUTH_SECRET`` (either object).
        authenticated = bool(
            getattr(app, "token", None)
            or getattr(app, "auth_secret", None)
            or self.config.token
            or self.config.auth_secret
        )
        sockaddr = loopback_bind_sockaddr(host, port)
        if not authenticated and sockaddr is None:
            if not allow_unauthenticated_public:
                raise UnsafeBindError(_unsafe_bind_message(host))
            print(_public_bind_warning(host), file=sys.stderr)
        super().__init__(sockaddr if sockaddr is not None else (host, port), _Handler)
        if sockaddr is not None:
            # ``bind()`` would have resolved the name again; the accepted
            # listener must be on the very address the guard approved.
            bound = str(self.server_address[0])
            if not _is_loopback_address(bound) or bound != sockaddr[0]:
                self.server_close()
                raise UnsafeBindError(_unsafe_bind_message(host))


def serve(
    app: Optional[App] = None,
    *,
    host: Optional[str] = None,
    port: Optional[int] = None,
    token: Optional[str] = None,
    verbose: bool = False,
    config: Optional[Config] = None,
    allow_unauthenticated_public: bool = False,
) -> int:
    config = config or Config.from_env()
    configure_logging(config.log_level, config.log_json)

    resolved_host = host or config.host
    resolved_port = config.port if port is None else port
    resolved_token = config.token if token is None else token

    if app is None:
        app = build_app(config, token=resolved_token)

    authenticated = bool(
        getattr(app, "token", None)
        or getattr(app, "auth_secret", None)
        or resolved_token
        or config.token
        or config.auth_secret
    )

    try:
        server = LaresServer(
            app,
            config,
            host=resolved_host,
            port=resolved_port,
            verbose=verbose,
            allow_unauthenticated_public=allow_unauthenticated_public,
        )
    except UnsafeBindError as error:
        print(error, file=sys.stderr)
        app.shutdown()  # close what we built, though we never served
        app.repo.close()
        return 2
    actual_host, actual_port = server.server_address[:2]
    print(f"Lares listening on http://{actual_host}:{actual_port}")
    if authenticated:
        print("Bearer token required.")

    def request_shutdown(signum: int, _frame: Any) -> None:
        print(f"\nreceived signal {signum}, shutting down")
        threading.Thread(target=server.shutdown, daemon=True).start()

    previous = {}
    try:
        previous[signal.SIGTERM] = signal.signal(signal.SIGTERM, request_shutdown)
        previous[signal.SIGINT] = signal.signal(signal.SIGINT, request_shutdown)
    except ValueError:  # pragma: no cover - not the main thread
        previous = {}

    try:
        server.serve_forever()
    except KeyboardInterrupt:  # pragma: no cover - handler normally wins
        print("\nshutting down")
    finally:
        for sig, handler in previous.items():
            try:
                signal.signal(sig, handler)
            except (ValueError, OSError):  # pragma: no cover - defensive
                pass
        server.server_close()
        try:
            app.shutdown()
        except Exception:
            pass
        try:
            app.repo.close()
        except Exception:
            pass
    return 0
