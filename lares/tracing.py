"""W3C trace context and a bounded local turn-provenance store.

The local store is always on: a chat turn writes one ``turn_traces`` row with
the spans that explain it. OTLP export is a separate, opt-in adapter layered on
the same spans (see ``lares.tracing_export``); with no collector configured the
request still succeeds and the local trace stays readable.

Span attributes are deliberately small: keys are bounded, strings are redacted
and truncated, and a turn drops its least useful spans rather than growing
without limit. Raw prompts are never stored; a SHA-256 digest and a redacted
preview are.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import re
import time
import uuid
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

from .otlp import should_export, should_sample
from .pii import redact as redact_pii
from .promptguard import redact_canaries

TRACE_ID_RE = re.compile(r"^[0-9a-f]{32}$")
SPAN_ID_RE = re.compile(r"^[0-9a-f]{16}$")
TRACEPARENT_RE = re.compile(
    r"^(?P<version>[0-9a-f]{2})-(?P<trace>[0-9a-f]{32})-"
    r"(?P<span>[0-9a-f]{16})-(?P<flags>[0-9a-f]{2})(?:-(?P<rest>.*))?$"
)

MAX_SPANS = 48
MAX_ATTRIBUTES = 24
MAX_ATTRIBUTE_LENGTH = 256
MAX_LIST_ITEMS = 20
MAX_TRACE_BYTES = 128 * 1024
PROMPT_PREVIEW_CHARS = 200
SLOW_SPAN_MS = 1000.0

_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_BEARER_RE = re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/=-]+")
_API_KEY_RE = re.compile(
    r"\b(?:sk|pk|rk|api|tok)[-_][A-Za-z0-9]{8,}\b", re.IGNORECASE
)
_AWS_KEY_RE = re.compile(r"\bAKIA[0-9A-Z]{16}\b")
_PHONE_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:\+?\d[\d ()-]{8,}\d)(?![A-Za-z0-9_])"
)
_EXTRA_REDACTIONS: Tuple["re.Pattern[str]", ...] = ()
# A digest is an integrity handle, not prose. Lowercase hex cannot spell a
# phone number, an address or a name, but the CN mobile rule reads eleven
# digits inside one as a number and splices a token into the hash, so a stored
# digest stops being the digest of anything (#790). Values of this exact shape
# are stored verbatim.
_HEX_DIGEST_RE = re.compile(r"[0-9a-f]{32,128}")


def configure_redaction(patterns: Sequence[str] = ()) -> None:
    """Install tenant/operator-supplied PII patterns.

    Patterns are validated at startup so a bad expression cannot turn every
    span write into a runtime failure.
    """

    global _EXTRA_REDACTIONS
    compiled = []
    for pattern in patterns:
        text = str(pattern).strip()
        if not text:
            continue
        try:
            compiled.append(re.compile(text, re.IGNORECASE))
        except re.error as error:
            raise ValueError(f"invalid trace redaction pattern {text!r}: {error}")
    _EXTRA_REDACTIONS = tuple(compiled)


# Names that must be present for a chat turn's provenance to be "complete".
REQUIRED_CHAT_SPANS = (
    "chat.turn",
    "memory.retrieve",
    "prompt.assemble",
    "model",
    "memory.write",
)
MODEL_SPANS = ("model.call", "model.stream")

# An MCP tool call is its own provenance unit: the request root owns the
# ``tool.call`` child, which in turn owns the retrieval or write spans the tool
# performs through the service layer.
MCP_ROOT_SPAN = "mcp.request"
TOOL_SPAN = "tool.call"


@dataclass(frozen=True)
class TraceContext:
    """A parsed W3C ``traceparent``."""

    trace_id: str
    span_id: str
    sampled: bool = True
    tracestate: str = ""


def new_trace_id() -> str:
    value = uuid.uuid4().hex
    return value if value.strip("0") else "0" * 31 + "1"


def new_span_id() -> str:
    value = uuid.uuid4().hex[:16]
    return value if value.strip("0") else "0" * 15 + "1"


def parse_traceparent(value: Optional[str]) -> Optional[TraceContext]:
    """Parse a W3C trace-context header without trusting it.

    Invalid, all-zero, or unsupported-version values are ignored: the caller
    starts a new trace rather than failing the request on a malformed inbound
    header.
    """

    if not value or not isinstance(value, str):
        return None
    match = TRACEPARENT_RE.match(value.strip().lower())
    if match is None:
        return None
    if match.group("version") == "ff":
        return None
    trace_id = match.group("trace")
    span_id = match.group("span")
    if trace_id == "0" * 32 or span_id == "0" * 16:
        return None
    if not TRACE_ID_RE.match(trace_id) or not SPAN_ID_RE.match(span_id):
        return None
    flags = int(match.group("flags"), 16)
    return TraceContext(
        trace_id=trace_id,
        span_id=span_id,
        sampled=bool(flags & 0x01),
        tracestate=(match.group("rest") or "").strip(),
    )


def format_traceparent(context: TraceContext) -> str:
    flags = "01" if context.sampled else "00"
    return f"00-{context.trace_id}-{context.span_id}-{flags}"


_trace_var: ContextVar[Optional[TraceContext]] = ContextVar(
    "lares_trace_context", default=None
)
_collector_var: ContextVar[Optional["TraceCollector"]] = ContextVar(
    "lares_trace_collector", default=None
)


def current_trace() -> Optional[TraceContext]:
    return _trace_var.get()


def current_collector() -> Optional["TraceCollector"]:
    return _collector_var.get()


def current_trace_id() -> Optional[str]:
    collector = _collector_var.get()
    if collector is not None:
        return collector.trace_id
    context = _trace_var.get()
    return context.trace_id if context is not None else None


@contextlib.contextmanager
def bind_trace(context: TraceContext) -> Iterator[TraceContext]:
    token = _trace_var.set(context)
    try:
        yield context
    finally:
        _trace_var.reset(token)


@contextlib.contextmanager
def capture_trace(collector: Optional["TraceCollector"]) -> Iterator[Optional["TraceCollector"]]:
    token = _collector_var.set(collector)
    try:
        yield collector
    finally:
        _collector_var.reset(token)


def redact_text(value: str) -> str:
    """Default PII redaction for anything that enters a span."""

    # Canaries run before PII rules: random hex can contain a digit run the CN
    # phone rule matches, and splicing it breaks the ``CANARY-`` match so most
    # of the marker would survive into a trace preview.
    text = redact_canaries(str(value))
    if _HEX_DIGEST_RE.fullmatch(text):
        # #790: a digest that reaches a span must keep its bytes, or the hash
        # check in ``lares audit`` reports a correct turn as tampered with.
        return text
    text = _BEARER_RE.sub("Bearer [redacted]", text)
    text = _API_KEY_RE.sub("[redacted-key]", text)
    text = _AWS_KEY_RE.sub("[redacted-key]", text)
    text = _EMAIL_RE.sub("[email]", text)
    text = _PHONE_RE.sub("[number]", text)
    # The ad-hoc rules above predate the policy. Keep their tokens for
    # compatibility, then run the versioned detector for the classes they do
    # not cover (card, government id, IBAN) and let the trace surface keep the
    # last four characters.
    text = redact_pii(text, "traces")[0]
    for pattern in _EXTRA_REDACTIONS:
        text = pattern.sub("[redacted]", text)
    return text


# Identifier-valued attributes are opaque handles, not prose: ``conv_`` plus a
# digit-heavy uuid is a legitimate id and must survive redaction, while the
# phone rule (any run of ten or more digits) would rewrite it. Keys are matched
# by name, so callers keep using the obvious ``*_id`` spelling.
_IDENTIFIER_KEY_SUFFIXES = ("_id", "_ids")
_IDENTIFIER_KEYS = frozenset({"id", "ids", "traceparent", "request_id"})


def is_identifier_key(key: str) -> bool:
    """Whether an attribute key holds an opaque identifier, not free text."""

    lowered = str(key).lower()
    return lowered in _IDENTIFIER_KEYS or lowered.endswith(_IDENTIFIER_KEY_SUFFIXES)


def redact_identifier(value: str) -> str:
    """Redact an identifier without the phone rule (#246, CI red on tracing).

    Secrets, e-mails, and operator/tenant patterns are still applied; the one
    rule skipped is the digit-run phone matcher, because an identifier like
    ``conv_423730561100`` is exactly a run of digits that means nothing to the
    redactor and everything to the caller.
    """

    text = str(value)
    text = _BEARER_RE.sub("Bearer [redacted]", text)
    text = _API_KEY_RE.sub("[redacted-key]", text)
    text = _AWS_KEY_RE.sub("[redacted-key]", text)
    text = _EMAIL_RE.sub("[email]", text)
    # The new classes are not phone-shaped: a gov id, a card and an IBAN all
    # match their own rules, so running the policy here costs an opaque handle
    # nothing and stops ``{"card_id": "4111 1111 1111 1111"}`` from being
    # stored raw under the natural key spelling (#48, CR at 9701b989).
    text = redact_pii(text, "traces", exclude=("phone",))[0]
    # Operator/tenant patterns apply to identifiers too: an id can carry a
    # national id or card fragment, and skipping the configured rules here
    # silently exported it. The one rule still skipped is the phone matcher,
    # because a digit-heavy opaque handle is not a phone number.
    for pattern in _EXTRA_REDACTIONS:
        text = pattern.sub("[redacted]", text)
    return text


def _safe_redact(value: str) -> str:
    """Redaction is a privacy boundary: if it fails, never pass text through.

    ``configure_redaction`` validates operator patterns at startup, but a
    replacement can still fail on an unusual string at runtime. Turning that
    into ``[redaction-failed]`` keeps a span write from breaking the turn it
    observes and, more importantly, never exports the unredacted value.
    """

    try:
        return redact_text(value)
    except Exception:
        return "[redaction-failed]"


def _clean_key(value: Any) -> str:
    return _safe_redact(str(value))[:64]


def _clean_value(value: Any, depth: int = 0, key: Any = None) -> Any:
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        if key is not None and is_identifier_key(str(key)):
            try:
                return redact_identifier(value)[:MAX_ATTRIBUTE_LENGTH]
            except Exception:
                return "[redaction-failed]"
        return _safe_redact(value)[:MAX_ATTRIBUTE_LENGTH]
    if depth >= 2:
        return _safe_redact(str(value))[:MAX_ATTRIBUTE_LENGTH]
    if isinstance(value, (list, tuple)):
        return [
            _clean_value(item, depth + 1, key)
            for item in list(value)[:MAX_LIST_ITEMS]
        ]
    if isinstance(value, Mapping):
        cleaned: Dict[str, Any] = {}
        for nested_key, item in list(value.items())[:MAX_ATTRIBUTES]:
            cleaned[_clean_key(nested_key)] = _clean_value(
                item, depth + 1, nested_key
            )
        return cleaned
    return _safe_redact(str(value))[:MAX_ATTRIBUTE_LENGTH]


def clean_attributes(attributes: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    if not attributes:
        return {}
    cleaned: Dict[str, Any] = {}
    for key, value in list(attributes.items())[:MAX_ATTRIBUTES]:
        if value is None:
            continue
        cleaned[_clean_key(key)] = _clean_value(value, key=key)
    return cleaned


def canonical_digest(value: Any) -> str:
    """A stable SHA-256 over a JSON value, used instead of raw arguments."""

    canonical = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        default=str,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def redact_arguments(
    arguments: Optional[Mapping[str, Any]],
    limit: int = PROMPT_PREVIEW_CHARS,
) -> str:
    """A bounded, redacted ``key=value`` summary of tool arguments.

    This is the only place argument values enter a trace, and every key and
    value passes through the same redactor as prompts. The summary stays local:
    ``tool.argument_preview`` is not in the default OTLP allowlist.
    """

    if not arguments:
        return ""
    parts: List[str] = []
    for key, value in list(arguments.items())[:MAX_ATTRIBUTES]:
        if isinstance(value, str):
            rendered = value
        else:
            try:
                rendered = json.dumps(
                    value,
                    ensure_ascii=False,
                    sort_keys=True,
                    default=str,
                    separators=(",", ":"),
                )
            except (TypeError, ValueError):
                rendered = str(value)
        parts.append(
            "{}={}".format(_safe_redact(str(key)), _safe_redact(rendered))
        )
    return " | ".join(parts)[: max(0, limit)]


def tool_attributes(
    name: str,
    arguments: Optional[Mapping[str, Any]] = None,
    **extra: Any,
) -> Dict[str, Any]:
    """Attributes for one ``tool.call`` span.

    Raw arguments never enter a span. The caller gets the redacted tool name,
    the argument keys, a SHA-256 digest, and a bounded redacted preview; the
    preview is local-only because it is not part of the default export
    allowlist.
    """

    payload: Dict[str, Any] = {
        "tool.name": _safe_redact(str(name))[:80],
        "tool.argument_hash": canonical_digest(arguments or {}),
        "tool.argument_keys": sorted(
            {_safe_redact(str(key))[:64] for key in (arguments or {})}
        )[:MAX_LIST_ITEMS],
    }
    preview = redact_arguments(arguments)
    if preview:
        payload["tool.argument_preview"] = preview
    payload.update(extra)
    return clean_attributes(payload)


def prompt_digest(messages: Sequence[Mapping[str, Any]]) -> str:
    canonical = json.dumps(
        list(messages), ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def prompt_preview(
    messages: Sequence[Mapping[str, Any]], limit: int = PROMPT_PREVIEW_CHARS
) -> str:
    """A redacted summary, never the prompt itself."""

    parts: List[str] = []
    for message in messages:
        role = str(message.get("role") or "")
        content = str(message.get("content") or "")
        parts.append(f"{role}: {_safe_redact(content)}")
    return " | ".join(parts)[: max(0, limit)]


def looks_complete(span_names: Sequence[str]) -> bool:
    names = set(span_names)
    return all(
        requirement in names if requirement != "model"
        else any(name in names for name in MODEL_SPANS)
        for requirement in REQUIRED_CHAT_SPANS
    )


def _span_bytes(span: Mapping[str, Any]) -> int:
    return len(
        json.dumps(span, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    )


class TraceCollector:
    """Collect and persist the spans of one turn.

    ``finish`` is idempotent. When an async extraction writes into a turn whose
    HTTP trace already finished, it creates a linked collector with the same
    ``turn_id``/``trace_id``; ``finish`` merges the new spans into the stored
    row instead of replacing it.
    """

    def __init__(
        self,
        repository: Any,
        *,
        turn_id: str,
        trace_id: str,
        tenant_id: str = "default",
        user_id: Optional[str] = None,
        conversation_id: Optional[str] = None,
        turn: int = 0,
        parent_span_id: Optional[str] = None,
        metrics: Optional[Any] = None,
        enabled: bool = True,
        clock: Optional[Any] = None,
        root_name: str = "chat.turn",
        preview_chars: int = PROMPT_PREVIEW_CHARS,
        exporter: Optional[Any] = None,
        sampled: bool = True,
        persist: bool = True,
    ) -> None:
        self.repository = repository
        self.turn_id = str(turn_id)
        self.trace_id = str(trace_id)
        self.tenant_id = str(tenant_id or "default")
        self.user_id = user_id
        self.conversation_id = conversation_id
        self.turn = int(turn)
        self.parent_span_id = parent_span_id
        self.metrics = metrics
        self.enabled = bool(enabled)
        self.exporter = exporter
        self.sampled = bool(sampled)
        self.persist = bool(persist)
        self._clock = clock or time.time
        self.preview_chars = max(0, int(preview_chars))
        self.prompt_hash: Optional[str] = None
        self.prompt_preview: Optional[str] = None
        # P53b (#56): the replay store needs the exact message list, not only
        # its digest. These fields live on the collector in memory and are
        # never serialised into ``turn_traces``; ``enabled`` only controls the
        # trace row, so a deployment that turned tracing off still records
        # replayable turns.
        self.replay_prompt: Optional[List[Dict[str, str]]] = None
        self.replay_params: Dict[str, Any] = {}
        self.replay_usage: Dict[str, Any] = {}
        self.status = "ok"
        self.created_at = float(self._clock())
        self._spans: List[Dict[str, Any]] = []
        self._stack: List[Dict[str, Any]] = []
        self._finished = False
        self._root_name = root_name
        if self.enabled:
            self._stack.append(self._new_span(root_name, {}, self.parent_span_id))

    def _new_span(
        self,
        name: str,
        attributes: Optional[Mapping[str, Any]],
        parent_span_id: Optional[str],
    ) -> Dict[str, Any]:
        return {
            "name": redact_text(str(name))[:80],
            "span_id": new_span_id(),
            "parent_span_id": parent_span_id,
            "trace_id": self.trace_id,
            "started_at": float(self._clock()),
            "ended_at": None,
            "duration_ms": 0.0,
            "status": "ok",
            "attributes": clean_attributes(attributes),
        }

    def set(self, attributes: Mapping[str, Any]) -> None:
        if not self.enabled or not self._stack:
            return
        root = self._stack[0]
        root["attributes"].update(clean_attributes(attributes))
        # Re-apply the key cap after an update.
        if len(root["attributes"]) > MAX_ATTRIBUTES:
            root["attributes"] = dict(
                list(root["attributes"].items())[:MAX_ATTRIBUTES]
            )

    def current_span_id(self) -> Optional[str]:
        """The active span id, used to parent a nested collector."""

        if self._stack:
            return str(self._stack[-1]["span_id"])
        return self.parent_span_id

    @contextlib.contextmanager
    def span(
        self,
        name: str,
        attributes: Optional[Mapping[str, Any]] = None,
    ) -> Iterator[Optional[Dict[str, Any]]]:
        if not self.enabled:
            yield None
            return
        parent = self._stack[-1]["span_id"] if self._stack else self.parent_span_id
        span = self._new_span(name, attributes, parent)
        self._stack.append(span)
        try:
            yield span
        except BaseException:
            span["status"] = "error"
            raise
        finally:
            self._stack.pop()
            self._close(span)

    def set_prompt(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        params: Optional[Mapping[str, Any]] = None,
        model: Optional[str] = None,
    ) -> None:
        """Remember the exact prompt for replay; keep only a digest in the trace.

        Every leaf assembly lands here, so the last call wins: a fallback or a
        fixture re-assembly describes the prompt that actually produced the
        reply. The trace keeps the first digest and preview, as before.
        """

        self.replay_prompt = [
            {"role": str(item.get("role") or ""), "content": str(item.get("content") or "")}
            for item in messages
        ]
        self.replay_params = dict(params or {})
        if model:
            self.replay_params.setdefault("model", str(model))
        if not self.enabled or self.prompt_hash is not None:
            return
        self.prompt_hash = prompt_digest(messages)
        self.prompt_preview = (
            prompt_preview(messages, self.preview_chars) if self.preview_chars else ""
        )

    def record_usage(self, model: str, usage: Optional[Mapping[str, Any]]) -> None:
        """Accumulate the usage of this turn's successful leaf calls (#56).

        A continuation or a fallback answers from more than one call; the
        replay record keeps the summed tokens and the model that answered last
        instead of pretending the turn was one request.
        """

        self.replay_usage["model"] = str(model)
        self.replay_usage["calls"] = int(self.replay_usage.get("calls", 0)) + 1
        for key in ("prompt_tokens", "completion_tokens", "cached_tokens", "reasoning_tokens"):
            value = (usage or {}).get(key)
            if value is not None:
                self.replay_usage[key] = int(self.replay_usage.get(key, 0)) + int(value)

    def _close(self, span: Dict[str, Any]) -> None:
        span["ended_at"] = float(self._clock())
        span["duration_ms"] = max(
            0.0, (float(span["ended_at"]) - float(span["started_at"])) * 1000.0
        )
        if span["status"] != "error" and span["duration_ms"] >= SLOW_SPAN_MS:
            span["status"] = "slow"
        self._spans.append(span)
        self._count_span(span)

    def _count_span(self, span: Mapping[str, Any]) -> None:
        self._inc(
            "lares_trace_spans_total",
            labels={"name": str(span.get("name") or "unknown")},
        )

    def _drop(self, reason: str) -> None:
        self._inc("lares_trace_dropped_total", labels={"reason": reason})

    def _inc(self, name: str, *, labels: Dict[str, str]) -> None:
        """Count without letting a broken counter break the trace (#593).

        A counter is a diagnostic, never a gate. ``finish`` is reachable from
        request paths that do not guard it, so a metrics object that raises
        must not turn a limit trim into a lost row or a completed turn into a
        refused trace.
        """

        if self.metrics is None:
            return
        try:
            self.metrics.inc(name, labels=labels)
        except Exception:
            # The counter is the only channel, so a failing one cannot be
            # reported; swallowing it keeps the trace itself correct.
            pass

    def _enforce_limits(self) -> None:
        # Keep errors and slow spans first; drop the shortest plain spans.
        while len(self._spans) > MAX_SPANS:
            candidates = [
                index
                for index, span in enumerate(self._spans)
                if span["name"] not in (
                    "chat.turn",
                    "extract.run",
                    "proactive.decide",
                    "http.request",
                    MCP_ROOT_SPAN,
                    TOOL_SPAN,
                )
                and span["status"] == "ok"
                and span["duration_ms"] < SLOW_SPAN_MS
            ]
            index = candidates[0] if candidates else len(self._spans) - 1
            del self._spans[index]
            self._drop("span_cap")

        def total() -> int:
            return sum(_span_bytes(span) for span in self._spans)

        while total() > MAX_TRACE_BYTES and len(self._spans) > 1:
            candidates = [
                (len(span.get("attributes") or {}), index)
                for index, span in enumerate(self._spans)
                if span["name"]
                not in (
                    "chat.turn",
                    "extract.run",
                    "proactive.decide",
                    "http.request",
                    MCP_ROOT_SPAN,
                    TOOL_SPAN,
                )
            ]
            if not candidates:
                break
            _, index = max(candidates)
            span = self._spans[index]
            if span.get("attributes"):
                span["attributes"] = {}
            else:
                del self._spans[index]
            self._drop("size_cap")

    def finish(
        self,
        *,
        status: Optional[str] = None,
        require_existing_conversation: bool = False,
    ) -> Optional[Dict[str, Any]]:
        """Close the span and persist the trace, merging any earlier write.

        ``require_existing_conversation`` (#582) makes the existence predicate
        part of the store write instead of a read taken here: an erase that
        lands between this call and the store then refuses the row rather than
        leaving ``prompt_preview`` -- which quotes the erased prompt -- behind
        for ``dsar_export`` to return. A refused trace is counted and neither
        stored nor exported.

        A conversation-less trace (#592) always goes through that same store
        sink: it has no conversation row to check, so the store anchors it to
        ``user_id`` and the surviving ``dsar.erased`` marker. That covers MCP
        tool calls (``conversation_id=None``) without a per-route check.
        """

        if not self.enabled:
            return None
        if self._finished:
            return None
        while self._stack:
            self._close(self._stack.pop())
        if status is not None:
            self.status = str(status)
        self._finished = True
        self._enforce_limits()
        record = {
            "turn_id": self.turn_id,
            "tenant_id": self.tenant_id,
            "user_id": self.user_id,
            "conversation_id": self.conversation_id,
            "turn": self.turn,
            "trace_id": self.trace_id,
            "spans": list(self._spans),
            "prompt_hash": self.prompt_hash,
            "prompt_preview": self.prompt_preview,
            "status": self.status,
            "created_at": self.created_at,
            "updated_at": float(self._clock()),
        }
        try:
            result: Optional[Dict[str, Any]] = None
            if self.persist:
                guarded = getattr(
                    self.repository,
                    "merge_turn_trace_if_conversation_exists",
                    None,
                )
                if require_existing_conversation and guarded is not None:
                    result = guarded(record)
                    if result is None:
                        # The conversation this turn belongs to is gone, so
                        # the trace is the erased turn's last copy: drop it
                        # before the store and the exporter see it, exactly
                        # as ``_append_message`` refuses the settlement.
                        self._drop("conversation_erased")
                        return None
                elif guarded is not None and self.conversation_id is None:
                    # #592: a conversation-less trace has no conversation row
                    # to check, so the store's sink guards it through its
                    # ``user_id`` and the surviving ``dsar.erased`` marker.
                    # Going through the sink here (rather than writing
                    # unguarded and asking each caller to opt in) is what
                    # makes every conversation-less caller covered.
                    result = guarded(record)
                    if result is None:
                        self._drop("user_erased")
                        return None
                else:
                    result = self._write_merged(record)
            else:
                result = record
        except Exception:  # tracing never breaks the turn it observes
            self._drop("write_failed")
            result = record if not self.persist else None
        if self.exporter is not None and should_export(
            record, sampled=self.sampled
        ):
            try:
                self.exporter.submit(record)
            except Exception:
                self._drop("export_failed")
        return result

    def _write_merged(self, record: Dict[str, Any]) -> Dict[str, Any]:
        """Write one trace row through the store's unguarded merge."""

        merge = getattr(self.repository, "merge_turn_trace", None)
        if merge is not None:
            return merge(record)
        existing = self.repository.get_turn_trace(self.turn_id)
        if existing is not None:
            record = merge_trace_records(existing, record)
        return self.repository.save_turn_trace(record)


def turn_key(conversation_id: str, turn: int) -> str:
    """The stable public id of a chat turn.

    The service has always identified a turn by ``(conversation_id, turn)``;
    the trace API uses the unambiguous composite ``<conversation>:<turn>``.
    """

    return f"{conversation_id}:{int(turn)}"


def start_turn_trace(
    repository: Any,
    *,
    conversation_id: str,
    turn: int,
    tenant_id: str,
    user_id: Optional[str] = None,
    metrics: Optional[Any] = None,
    enabled: bool = True,
    clock: Optional[Any] = None,
    trace_id: Optional[str] = None,
    root_name: str = "chat.turn",
    exporter: Optional[Any] = None,
    sampled: Optional[bool] = None,
    sample_rate: float = 1.0,
    persist: bool = True,
    parent_span_id: Optional[str] = None,
) -> TraceCollector:
    parent = current_trace()
    active = current_collector()
    resolved_sampled = sampled
    if resolved_sampled is None:
        resolved_sampled = (
            parent.sampled if parent is not None else should_sample(sample_rate)
        )
    resolved_trace = (
        trace_id
        or (parent.trace_id if parent is not None else None)
        or new_trace_id()
    )
    if active is not None:
        resolved_parent = active.current_span_id()
    else:
        resolved_parent = parent.span_id if parent is not None else None
    if parent_span_id is not None:
        resolved_parent = parent_span_id
    return TraceCollector(
        repository,
        turn_id=turn_key(conversation_id, turn),
        trace_id=resolved_trace,
        tenant_id=tenant_id,
        user_id=user_id,
        conversation_id=conversation_id,
        turn=turn,
        parent_span_id=resolved_parent,
        metrics=metrics,
        enabled=enabled,
        clock=clock,
        root_name=root_name,
        exporter=exporter,
        sampled=bool(resolved_sampled),
        persist=persist,
    )


def record_prompt(
    messages: Sequence[Mapping[str, Any]],
    *,
    params: Optional[Mapping[str, Any]] = None,
    model: Optional[str] = None,
) -> None:
    collector = current_collector()
    if collector is not None:
        collector.set_prompt(messages, params=params, model=model)


def render_trace(trace: Mapping[str, Any], *, as_json: bool = False) -> str:
    if as_json:
        return json.dumps(dict(trace), ensure_ascii=False, indent=2, sort_keys=True)
    lines = [
        f"turn       {trace.get('turn_id')}",
        f"trace_id   {trace.get('trace_id')}",
        f"status     {trace.get('status')}",
        f"prompt     {trace.get('prompt_hash') or '-'}",
    ]
    if trace.get("prompt_preview"):
        lines.append(f"preview    {trace['prompt_preview']}")
    for span in trace.get("spans") or []:
        attributes = span.get("attributes") or {}
        selected: List[str] = []
        for key in (
            "tenant_id",
            "model",
            "provider",
            "reasons",
            "relic_ids",
            "prompt_tokens",
            "completion_tokens",
            "cost_micros",
            "written",
            "superseded",
        ):
            if key in attributes:
                selected.append(f"{key}={attributes[key]}")
        suffix = (" " + " ".join(selected)) if selected else ""
        lines.append(
            f"{span.get('status', 'ok'):5} {span.get('duration_ms', 0):9.3f}ms "
            f"{span.get('name')}{suffix}"
        )
    return "\n".join(lines)


def span_names(trace: Mapping[str, Any]) -> Tuple[str, ...]:
    return tuple(str(span.get("name")) for span in trace.get("spans") or [])


def merge_trace_records(
    existing: Mapping[str, Any], incoming: Dict[str, Any]
) -> Dict[str, Any]:
    """Merge two records for the same turn, deduplicated by span id.

    The HTTP turn and a later async extraction can both finish for one
    ``turn_id``; whichever lands last must keep the other's spans. Adapters
    call this inside their own lock/transaction so the read-merge-write is
    atomic.
    """

    by_id: Dict[str, Dict[str, Any]] = {}
    order: List[str] = []
    for span in list(existing.get("spans") or []) + list(incoming["spans"]):
        span_id = str(span.get("span_id"))
        if span_id not in by_id:
            order.append(span_id)
        by_id[span_id] = span
    merged = dict(incoming)
    merged["created_at"] = min(
        float(existing.get("created_at") or incoming["created_at"]),
        float(incoming["created_at"]),
    )
    merged["spans"] = [by_id[span_id] for span_id in order]
    for field in ("prompt_hash", "prompt_preview", "conversation_id", "user_id"):
        if not merged.get(field) and existing.get(field):
            merged[field] = existing[field]
    if existing.get("status") == "error":
        merged["status"] = "error"
    return merged
