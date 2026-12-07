"""OTLP/HTTP trace export built on the standard library.

The local ``turn_traces`` store is the source of truth; this module is an
optional, best-effort mirror for operators who already run an OpenTelemetry
collector. It deliberately has no dependency on ``opentelemetry-sdk`` or
``protobuf``: OTLP/HTTP accepts JSON, and ``urllib`` is enough to POST it.

Failure policy:

* export never runs on the request thread;
* the queue is bounded and drops the oldest pending record under pressure;
* a transient network error or ``429``/``5xx`` is retried with exponential
  backoff;
* a permanent ``4xx`` is not retried, because the payload will never become
  valid;
* every terminal failure increments ``lares_trace_export_failures_total`` and
  the turn itself still succeeds.
"""

from __future__ import annotations

import copy
import json
import random
import socket
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from typing import Any, Callable, Deque, Dict, Iterable, Mapping, Optional, Tuple

DEFAULT_ATTRIBUTE_ALLOWLIST = (
    "tenant_id",
    "character_id",
    "conversation_id",
    "turn",
    "engine",
    "model",
    "provider",
    "prompt_hash",
    "reasons",
    "relic_ids",
    "scores",
    "prompt_tokens",
    "completion_tokens",
    "cached_tokens",
    "cache_hit",
    "cost_micros",
    "currency",
    "price_version",
    "attempts",
    "estimated",
    "first_token_ms",
    "streamed_chars",
    "written",
    "skipped",
    "superseded",
    "verdict",
    "candidates",
    "selected",
    "threshold",
    "quiet",
    "max_per_day",
    "min_gap",
    "opt_in",
    "regenerated",
    "http.method",
    "http.path",
    "http.route",
    "http.status_code",
    "tool.name",
    "tool.argument_hash",
    "tool.argument_keys",
    "mcp.method",
    "mcp.tool",
    "result_count",
    "ok",
    "error_code",
    "latency_ms",
)

_STATUS_ERROR = 2
_KIND_INTERNAL = 1
_KIND_SERVER = 2
_ROOT_NAMES = (
    "chat.turn",
    "proactive.decide",
    "extract.run",
    "http.request",
    "mcp.request",
    "tool.call",
)


def normalize_endpoint(endpoint: Optional[str]) -> Optional[str]:
    """Return the OTLP/HTTP traces URL for ``endpoint``.

    Operators commonly configure either the collector base
    (``http://collector:4318``) or the full signal URL
    (``http://collector:4318/v1/traces``). Both are accepted.
    """

    value = (endpoint or "").strip()
    if not value:
        return None
    value = value.rstrip("/")
    if value.endswith("/v1/traces"):
        return value
    return value + "/v1/traces"


def should_sample(rate: float, *, rng: Optional[Callable[[], float]] = None) -> bool:
    """Head-sampling decision; ``rate`` is clamped to ``[0, 1]``."""

    try:
        value = float(rate)
    except (TypeError, ValueError):
        value = 0.0
    value = min(1.0, max(0.0, value))
    if value <= 0.0:
        return False
    if value >= 1.0:
        return True
    draw = (rng or random.random)()
    return draw < value


def record_has_failure(record: Mapping[str, Any]) -> bool:
    """True when the trace contains an error or a slow span.

    These traces bypass head sampling: the acceptance criterion is that a 10%
    sample still exports every error and every slow turn.
    """

    if str(record.get("status") or "ok") == "error":
        return True
    for span in record.get("spans") or []:
        if str(span.get("status") or "ok") in ("error", "slow"):
            return True
    return False


def should_export(record: Mapping[str, Any], *, sampled: bool) -> bool:
    return bool(sampled) or record_has_failure(record)


def _span_kind(name: str) -> int:
    return _KIND_SERVER if name == "http.request" else _KIND_INTERNAL


def _otlp_value(value: Any) -> Optional[Dict[str, Any]]:
    if value is None:
        return None
    if isinstance(value, bool):
        return {"boolValue": value}
    if isinstance(value, int):
        # OTLP JSON encodes 64-bit integers as strings.
        return {"intValue": str(value)}
    if isinstance(value, float):
        return {"doubleValue": value}
    if isinstance(value, str):
        return {"stringValue": value}
    if isinstance(value, (list, tuple)):
        values = [item for item in (_otlp_value(v) for v in value) if item]
        return {"arrayValue": {"values": values}}
    if isinstance(value, Mapping):
        values = []
        for key, item in value.items():
            converted = _otlp_value(item)
            if converted is not None:
                values.append({"key": str(key), "value": converted})
        return {"kvlistValue": {"values": values}}
    return {"stringValue": str(value)}


def _allowlist_items(allowlist: Optional[Iterable[str]]) -> Tuple[str, ...]:
    """Normalise an allowlist value, including the string spellings.

    ``None``, ``[]``, ``()`` and ``""`` all mean "no attributes"; a bare
    string is one entry (not a sequence of characters), so ``"*"`` is the
    wildcard and ``"tenant_id"`` is one key.
    """

    if allowlist is None:
        return ()
    if isinstance(allowlist, str):
        return (allowlist,) if allowlist else ()
    return tuple(str(item) for item in allowlist)


def _allowed(attributes: Mapping[str, Any], allowlist: Iterable[str]) -> Dict[str, Any]:
    allowed = {str(item) for item in allowlist}
    if "*" in allowed:
        return dict(attributes)
    return {
        key: value for key, value in attributes.items() if str(key) in allowed
    }


def _attributes_payload(attributes: Mapping[str, Any]) -> list:
    payload = []
    for key, value in attributes.items():
        converted = _otlp_value(value)
        if converted is not None:
            payload.append({"key": str(key), "value": converted})
    return payload


def _root_index(spans: list) -> int:
    # A collector may finish its children first, so name order alone does not
    # identify the root. The root is the span whose parent is outside this
    # record (or absent); a known root name is the fallback.
    ids = {str(span.get("span_id")) for span in spans if span.get("span_id")}
    for index, span in enumerate(spans):
        parent = span.get("parent_span_id")
        if not parent or str(parent) not in ids:
            return index
    for index, span in enumerate(spans):
        if span.get("name") in _ROOT_NAMES:
            return index
    return max(0, len(spans) - 1)


def build_otlp_payload(
    record: Mapping[str, Any],
    *,
    service_name: str = "lares",
    attribute_allowlist: Iterable[str] = DEFAULT_ATTRIBUTE_ALLOWLIST,
    tenant_allowlists: Optional[Mapping[str, Iterable[str]]] = None,
) -> Dict[str, Any]:
    """Build an OTLP/HTTP JSON request body for one turn trace."""

    tenant = str(record.get("tenant_id") or "default")
    tenant_allowlists = tenant_allowlists or {}
    if tenant in tenant_allowlists:
        # A present key always wins: ``[]``, ``()``, ``""`` and ``None`` mean
        # "export nothing for this tenant", ``"*"`` means everything. Only an
        # absent key falls back to the global list, so an empty override can
        # never leak it.
        allowlist = _allowlist_items(tenant_allowlists[tenant])
    else:
        # The global list keeps its historical default: empty means the
        # built-in allowlist, never "export everything".
        allowlist = _allowlist_items(attribute_allowlist) or _allowlist_items(
            DEFAULT_ATTRIBUTE_ALLOWLIST
        )
    spans = [
        {**span, "attributes": dict(span.get("attributes") or {})}
        for span in (record.get("spans") or [])
    ]
    if spans and record.get("prompt_hash"):
        index = _root_index(spans)
        spans[index].setdefault("attributes", {})
        spans[index]["attributes"]["prompt_hash"] = record["prompt_hash"]

    exported = []
    root_index = _root_index(spans) if spans else -1
    record_error = str(record.get("status") or "ok") == "error"
    for index, span in enumerate(spans):
        attributes = _allowed(span.get("attributes") or {}, allowlist)
        start = float(span.get("started_at") or record.get("created_at") or 0.0)
        end = float(span.get("ended_at") or start)
        status = str(span.get("status") or "ok")
        is_error = status == "error" or (record_error and index == root_index)
        parent = span.get("parent_span_id")
        item: Dict[str, Any] = {
            "traceId": str(span.get("trace_id") or record.get("trace_id") or ""),
            "spanId": str(span.get("span_id") or ""),
            "name": str(span.get("name") or "span"),
            "kind": _span_kind(str(span.get("name") or "")),
            "startTimeUnixNano": str(int(round(start * 1_000_000_000))),
            "endTimeUnixNano": str(int(round(end * 1_000_000_000))),
            "attributes": _attributes_payload(attributes),
            "status": {"code": _STATUS_ERROR if is_error else 0},
        }
        if parent:
            item["parentSpanId"] = str(parent)
        if attributes.get("http.status_code") is not None:
            item["status"]["code"] = (
                _STATUS_ERROR
                if int(attributes["http.status_code"]) >= 500
                else item["status"]["code"]
            )
        exported.append(item)

    return {
        "resourceSpans": [
            {
                "resource": {
                    "attributes": _attributes_payload(
                        {
                            "service.name": service_name or "lares",
                            "telemetry.sdk.name": "lares",
                            "telemetry.sdk.language": "python",
                        }
                    )
                },
                "scopeSpans": [
                    {
                        "scope": {"name": "lares.tracing"},
                        "spans": exported,
                    }
                ],
            }
        ]
    }


class OtlpExporter:
    """A bounded background exporter for OTLP/HTTP JSON."""

    def __init__(
        self,
        endpoint: Optional[str],
        *,
        service_name: str = "lares",
        timeout: float = 5.0,
        headers: Optional[Mapping[str, str]] = None,
        max_queue: int = 1000,
        retries: int = 2,
        backoff: float = 0.5,
        attribute_allowlist: Iterable[str] = DEFAULT_ATTRIBUTE_ALLOWLIST,
        tenant_allowlists: Optional[Mapping[str, Iterable[str]]] = None,
        metrics: Optional[Any] = None,
        transport: Optional[Callable[..., int]] = None,
        sleeper: Optional[Callable[[float], Any]] = None,
    ) -> None:
        self.endpoint = normalize_endpoint(endpoint)
        self.enabled = self.endpoint is not None
        self.service_name = service_name or "lares"
        self.timeout = max(0.1, float(timeout))
        self.headers = {
            str(key): str(value) for key, value in (headers or {}).items()
        }
        self.max_queue = max(1, int(max_queue))
        self.retries = max(0, int(retries))
        self.backoff = max(0.0, float(backoff))
        self.attribute_allowlist = tuple(attribute_allowlist or ())
        self.tenant_allowlists = {
            str(key): tuple(value or ())
            for key, value in (tenant_allowlists or {}).items()
        }
        self.metrics = metrics
        self._transport = transport or self._urllib_post
        self._sleeper = sleeper or time.sleep
        self._queue: Deque[Dict[str, Any]] = deque()
        self._lock = threading.Condition()
        self._closed = False
        self._inflight = 0
        self.sent = 0
        self.failed = 0
        self.dropped = 0
        self.attempts = 0
        self.last_error: Optional[str] = None
        self._thread: Optional[threading.Thread] = None
        if self.enabled:
            try:
                self._thread = threading.Thread(
                    target=self._worker, daemon=True, name="lares-otlp"
                )
                self._thread.start()
            except Exception:
                # A collector mirror that cannot start is disabled, not fatal.
                self.enabled = False
                self._thread = None
                self.last_error = "start_failed"

    # --------------------------------------------------------------- transport
    def _urllib_post(
        self, url: str, data: bytes, headers: Dict[str, str], timeout: float
    ) -> int:
        request = urllib.request.Request(
            url, data=data, headers=headers, method="POST"
        )
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return int(getattr(response, "status", 200))

    def _post(self, payload: Dict[str, Any]) -> Tuple[bool, bool, str]:
        """Send once. Returns ``(ok, retryable, reason)``."""

        data = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "User-Agent": "lares-otlp/0.1",
        }
        headers.update(self.headers)
        self.attempts += 1
        try:
            status = int(
                self._transport(
                    self.endpoint or "", data, headers, self.timeout
                )
            )
        except urllib.error.HTTPError as error:
            status = int(getattr(error, "code", 0) or 0)
            if status == 429 or status >= 500:
                return False, True, f"http_{status}"
            return False, False, f"http_{status}"
        except (urllib.error.URLError, socket.timeout, TimeoutError, OSError):
            return False, True, "network"
        except Exception:  # a broken custom transport must not kill the thread
            return False, False, "transport"
        if 200 <= status < 300:
            return True, False, ""
        if status == 429 or status >= 500:
            return False, True, f"http_{status}"
        return False, False, f"http_{status}"

    def _send(self, payload: Dict[str, Any]) -> bool:
        reason = "unknown"
        for attempt in range(self.retries + 1):
            ok, retryable, reason = self._post(payload)
            if ok:
                self.sent += 1
                return True
            if not retryable:
                break
            if attempt < self.retries and self.backoff:
                self._sleeper(self.backoff * (2 ** attempt))
        self.failed += 1
        self.last_error = reason
        if self.metrics is not None:
            self.metrics.inc(
                "lares_trace_export_failures_total", labels={"reason": reason}
            )
        return False

    # ------------------------------------------------------------------ worker
    def _worker(self) -> None:
        while True:
            with self._lock:
                while not self._queue and not self._closed:
                    self._lock.wait(timeout=0.5)
                if self._closed and not self._queue:
                    return
                record = self._queue.popleft()
                self._inflight += 1
            try:
                payload = build_otlp_payload(
                    record,
                    service_name=self.service_name,
                    attribute_allowlist=self.attribute_allowlist,
                    tenant_allowlists=self.tenant_allowlists,
                )
                self._send(payload)
            except Exception as error:  # a payload bug must not kill export
                self.failed += 1
                self.last_error = f"payload:{type(error).__name__}"
                if self.metrics is not None:
                    self.metrics.inc(
                        "lares_trace_export_failures_total",
                        labels={"reason": "payload"},
                    )
            finally:
                with self._lock:
                    self._inflight -= 1
                    if not self._queue and self._inflight == 0:
                        self._lock.notify_all()

    def submit(self, record: Mapping[str, Any]) -> bool:
        """Queue one trace for export. Never blocks on the network."""

        if not self.enabled or self._closed:
            return False
        snapshot = copy.deepcopy(dict(record))
        with self._lock:
            if len(self._queue) >= self.max_queue:
                self._queue.popleft()
                self.dropped += 1
                if self.metrics is not None:
                    self.metrics.inc(
                        "lares_trace_dropped_total",
                        labels={"reason": "export_queue"},
                    )
            self._queue.append(snapshot)
            self._lock.notify()
        return True

    def flush(self, timeout: float = 5.0) -> bool:
        """Wait until the queue and the in-flight request are done."""

        if not self.enabled:
            return True
        deadline = time.monotonic() + max(0.0, float(timeout))
        with self._lock:
            while self._queue or self._inflight:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._lock.wait(timeout=remaining)
            return True

    def close(self, timeout: float = 5.0) -> bool:
        """Drain the queue, stop the worker, and report whether it exited."""

        if not self.enabled:
            return True
        with self._lock:
            self._closed = True
            self._lock.notify_all()
        thread = self._thread
        if thread is not None:
            thread.join(timeout=max(0.0, float(timeout)))
            return not thread.is_alive()
        return True

    def export_now(self, record: Mapping[str, Any]) -> bool:
        """Synchronous export, for tests and explicit backfills."""

        if not self.enabled:
            return False
        payload = build_otlp_payload(
            record,
            service_name=self.service_name,
            attribute_allowlist=self.attribute_allowlist,
            tenant_allowlists=self.tenant_allowlists,
        )
        return self._send(payload)
