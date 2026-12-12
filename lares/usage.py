"""Usage metering: a versioned price book and a per-attempt cost ledger.

The ledger is deliberately integer-only. Provider prices are expressed as
**micros per million tokens** (``$1.00 / Mtok == 1_000_000``), and a record
stores the price-book version that priced it, so a later price change cannot
rewrite history.

Only leaf gateways are observed. A leaf is one real provider call, which means
``RetryingGateway`` produces one row per retry and ``FallbackGateway`` prices
the model that actually answered. The current turn context travels in
``contextvars``; when it is absent (direct gateway use, CLI probes) the row
still lands with a ``default`` tenant and empty join keys.

Ledger writes are best-effort by design: losing a metering row is bad, but
failing a user's turn because the ledger is unavailable is worse. The failure
counter is the alerting signal.
"""

from __future__ import annotations

import contextlib
import contextvars
import logging
import math
import re
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterator, Mapping, Optional, Sequence, Tuple

from .auth import current_tenant
from .errors import BadRequest
from .observability import log_event
from .tracing import current_collector

LOGGER = logging.getLogger("lares.usage")

PRICE_BOOK_VERSION = "2026-11-30"


@dataclass(frozen=True)
class ModelPrice:
    """Micros charged per million tokens for one model."""

    input_per_mtok: int = 0
    output_per_mtok: int = 0
    cached_per_mtok: int = 0


# Published list prices, in micros per million tokens. Unknown models price at
# zero but still produce a ledger row, so an unpriced model is visible in the
# report instead of silently disappearing.
DEFAULT_PRICE_BOOK: Dict[str, ModelPrice] = {
    "deepseek-chat": ModelPrice(270_000, 1_100_000, 27_000),
    "deepseek-reasoner": ModelPrice(550_000, 2_190_000, 55_000),
    "reference": ModelPrice(0, 0, 0),
    "*": ModelPrice(0, 0, 0),
}


CURRENCY_PATTERN = re.compile(r"^[a-z]{3}$")


def normalize_currency(value: Optional[Any]) -> Optional[str]:
    """Lowercase a currency code so ``USD`` and ``usd`` mean one currency."""

    if value is None:
        return None
    return str(value).strip().lower()


@dataclass(frozen=True)
class PriceEntry:
    """One effective-dated price card for a model."""

    model: str
    version: str
    price: ModelPrice
    currency: str = "usd"
    effective_at: float = 0.0

    # Convenience readers so ``lookup(...).input_per_mtok`` matches the way the
    # rest of the ledger talks about rates. ``price`` stays the canonical field.
    @property
    def input_per_mtok(self) -> int:
        return self.price.input_per_mtok

    @property
    def output_per_mtok(self) -> int:
        return self.price.output_per_mtok

    @property
    def cached_per_mtok(self) -> int:
        return self.price.cached_per_mtok


RATE_FIELDS = ("input_per_mtok", "output_per_mtok", "cached_per_mtok")


def normalize_model_price(record: Mapping[str, Any]) -> Dict[str, Any]:
    """Validate one ``model_prices`` row.

    Money is integer micros and the currency is a lowercase ISO-4217 code. A
    card missing either is not a billable fact, so malformed input raises
    ``BadRequest`` instead of silently pricing a model at zero.
    """

    if not isinstance(record, Mapping):
        raise BadRequest("model price must be a mapping")
    model = str(record.get("model") or "").strip()
    version = str(record.get("version") or "").strip()
    if not model:
        raise BadRequest("model price requires a model")
    if not version:
        raise BadRequest("model price requires a version")
    raw_currency = record.get("currency")
    if raw_currency is None or not str(raw_currency).strip():
        raise BadRequest("model price requires a currency")
    currency = str(raw_currency).strip().lower()
    if not CURRENCY_PATTERN.match(currency):
        raise BadRequest("model price currency must be a three-letter ISO code")
    value: Dict[str, Any] = {
        "model": model,
        "version": version,
        "currency": currency,
    }
    for field in RATE_FIELDS:
        raw = record.get(field)
        # ``True`` is an ``int`` in Python and ``int("300000")``/``int(3.9)``
        # would round a float or parse a string, so only a real integral rate
        # is accepted. A missing key is a defect, not a zero price.
        if isinstance(raw, bool) or not isinstance(raw, int):
            raise BadRequest(f"model price {field} must be an integer")
        if raw < 0:
            raise BadRequest(f"model price {field} must not be negative")
        value[field] = raw
    raw_effective = record.get("effective_at")
    if raw_effective is None:
        effective_at = 0.0
    elif isinstance(raw_effective, bool) or not isinstance(
        raw_effective, (int, float)
    ):
        raise BadRequest("model price effective_at must be a timestamp")
    else:
        effective_at = float(raw_effective)
    if not math.isfinite(effective_at) or effective_at < 0:
        raise BadRequest("model price effective_at must be a non-negative timestamp")
    value["effective_at"] = effective_at
    return value


MODEL_PRICE_FIELDS = RATE_FIELDS + ("currency", "effective_at")


def model_price_changed(
    existing: Mapping[str, Any], value: Mapping[str, Any]
) -> bool:
    """A published ``(model, version)`` card is immutable.

    Ledger rows keep only the version label, so a version that silently changed
    meaning would make past reports unexplainable. Changing a rate, the currency
    or the date means publishing a new version.
    """

    return any(existing.get(field) != value[field] for field in MODEL_PRICE_FIELDS)


class PriceBook:
    """Effective-dated model prices with lookup by exact or routed name.

    Built-in cards are the historical baseline. Rows loaded from storage are
    layered on top: the card with the newest ``effective_at`` at or before the
    billed instant wins, and its ``version`` is exposed so a ledger row can be
    stamped.
    """

    def __init__(
        self,
        prices: Optional[Mapping[str, ModelPrice]] = None,
        *,
        version: str = PRICE_BOOK_VERSION,
        entries: Optional[Sequence[Mapping[str, Any]]] = None,
    ) -> None:
        self.version = str(version)
        cards: Dict[Tuple[str, str, float], PriceEntry] = {}
        for name, price in (DEFAULT_PRICE_BOOK if prices is None else prices).items():
            cards[(str(name), self.version, 0.0)] = PriceEntry(
                model=str(name), version=self.version, price=price
            )
        for record in entries or ():
            value = normalize_model_price(record)
            card = PriceEntry(
                model=value["model"],
                version=value["version"],
                price=ModelPrice(
                    input_per_mtok=value["input_per_mtok"],
                    output_per_mtok=value["output_per_mtok"],
                    cached_per_mtok=value["cached_per_mtok"],
                ),
                currency=value["currency"],
                effective_at=value["effective_at"],
            )
            cards[(card.model, card.version, card.effective_at)] = card
        self._entries: Dict[str, list] = {}
        for card in cards.values():
            self._entries.setdefault(card.model, []).append(card)
        for history in self._entries.values():
            history.sort(key=lambda card: (card.effective_at, card.version))

    def _resolve(self, model: str) -> str:
        """Bound a provider-reported model name to this book's own keys."""

        name = str(model or "").strip()
        if name in self._entries:
            return name
        if "/" in name:
            tail = name.rsplit("/", 1)[-1]
            if tail in self._entries:
                return tail
        return "*"

    def label(self, model: str) -> str:
        """Bound a provider-reported model name to this book's own keys.

        The served model in a provider response is remote-controlled input, so
        it must never become an unbounded label value. Anything the book does
        not price collapses to ``*``; the full name still reaches the ledger
        row, where it is data rather than a label.
        """

        return self._resolve(model)

    def lookup(self, model: str, at: Optional[float] = None) -> PriceEntry:
        """Return the card in force at ``at`` (epoch seconds, default now)."""

        stamp = time.time() if at is None else float(at)
        name = self._resolve(model)
        eligible = [
            card
            for card in self._entries.get(name, ())
            if card.effective_at <= stamp
        ]
        if not eligible:
            # Only future-dated cards exist for this model. Applying one early
            # would bill a price nobody made effective, so the row stays
            # zero-priced and visible as unpriced instead.
            return PriceEntry(model=name, version=self.version, price=ModelPrice())
        return max(eligible, key=lambda card: (card.effective_at, card.version))

    def price(
        self, model: str, at: Optional[float] = None
    ) -> Tuple[str, ModelPrice]:
        card = self.lookup(model, at=at)
        return card.version, card.price

    def currency(self, model: str, at: Optional[float] = None) -> str:
        return self.lookup(model, at=at).currency


def estimate_tokens(text: str) -> int:
    """Conservative provider-agnostic estimate: four characters per token."""

    value = str(text or "")
    return int(math.ceil(len(value) / 4.0)) if value else 0


def cost_micros(
    prompt_tokens: int,
    completion_tokens: int,
    price: ModelPrice,
    *,
    cached_tokens: int = 0,
) -> int:
    """Integer micro-cost; cached prompt tokens use the cached rate."""

    prompt = max(0, int(prompt_tokens))
    completion = max(0, int(completion_tokens))
    cached = min(prompt, max(0, int(cached_tokens)))
    uncached = prompt - cached

    def charge(tokens: int, rate: int) -> int:
        return (tokens * int(rate) + 999_999) // 1_000_000

    return (
        charge(uncached, price.input_per_mtok)
        + charge(cached, price.cached_per_mtok)
        + charge(completion, price.output_per_mtok)
    )


@dataclass(frozen=True)
class UsageContext:
    tenant_id: str = "default"
    user_id: Optional[str] = None
    character_id: Optional[str] = None
    conversation_id: Optional[str] = None
    turn_id: Optional[str] = None
    trace_id: Optional[str] = None


_context_var: contextvars.ContextVar[Optional[UsageContext]] = contextvars.ContextVar(
    "lares_usage_context", default=None
)
_attempt_var: contextvars.ContextVar[int] = contextvars.ContextVar(
    "lares_usage_attempt", default=1
)


def current_usage_context() -> UsageContext:
    context = _context_var.get()
    if context is None:
        return UsageContext(tenant_id=current_tenant())
    return context


@contextlib.contextmanager
def usage_context(**values: Any) -> Iterator[UsageContext]:
    """Bind the current turn's tenant/user/conversation identity."""

    context = UsageContext(
        tenant_id=str(values.get("tenant_id") or current_tenant()),
        user_id=_optional_str(values.get("user_id")),
        character_id=_optional_str(values.get("character_id")),
        conversation_id=_optional_str(values.get("conversation_id")),
        turn_id=_optional_str(values.get("turn_id")),
        trace_id=_optional_str(values.get("trace_id")),
    )
    token = _context_var.set(context)
    try:
        yield context
    finally:
        _context_var.reset(token)


@contextlib.contextmanager
def attempt_context(attempt: int) -> Iterator[int]:
    token = _attempt_var.set(max(1, int(attempt)))
    try:
        yield _attempt_var.get()
    finally:
        _attempt_var.reset(token)


_leaf_usage_var: contextvars.ContextVar[Optional[Dict[str, Any]]] = (
    contextvars.ContextVar("lares_leaf_usage", default=None)
)


@contextlib.contextmanager
def leaf_usage() -> Iterator[Dict[str, Any]]:
    """Collect the provider usage of exactly one leaf call in this context.

    A ``ModelGateway`` instance is shared by concurrent requests, so its
    ``last_usage``/``last_model`` fields are convenience values for single-call
    probes and must never be read back for billing. A caller that needs the
    usage of *its own* call installs this sink; the leaf publishes there.

    The sink is a ``contextvars`` value: it follows a task, not an instance.
    A dispatcher that starts a bare thread (``run_in_executor`` does not copy
    the context; ``asyncio.to_thread`` does) therefore sees no sink and gets an
    estimated row instead of another request's tokens.
    """
    sink: Dict[str, Any] = {}
    token = _leaf_usage_var.set(sink)
    try:
        yield sink
    finally:
        _leaf_usage_var.reset(token)


@contextlib.contextmanager
def _suspended_leaf_usage() -> Iterator[None]:
    """Run consumer code with no ambient sink installed.

    ``stream_reply`` holds a sink for the duration of its own provider call.
    The consumer runs between chunks in the same context, so leaving that sink
    installed would let an unrelated leaf publish into this call's row. Save
    the ambient value, clear it across the ``yield``, and restore it on resume.
    """

    token = _leaf_usage_var.set(None)
    try:
        yield
    finally:
        _leaf_usage_var.reset(token)


def publish_leaf_usage(
    gateway: Any,
    model: str,
    usage: Optional[Mapping[str, Any]],
) -> None:
    """Publish one finished leaf call to its context sink and instance fields.

    Leaf gateways call this once per call with the served model and the
    normalized usage (``None`` when the provider reported none). The instance
    fields are still written so existing single-call code keeps working; the
    sink is the only source used for billing.
    """

    normalized = dict(usage) if isinstance(usage, Mapping) else None
    # Probe mirror only: a shared gateway is written by concurrent calls, so
    # billing reads the context sink below and never these instance fields.
    gateway.last_model = str(model)
    gateway.last_usage = normalized
    # #56: the replay record keeps the turn's own usage. The collector is bound
    # for the whole turn, unlike this leaf sink, so a continuation or fallback
    # adds up instead of overwriting the earlier call.
    collector = current_collector()
    if collector is not None:
        collector.record_usage(str(model), normalized)
    sink = _leaf_usage_var.get()
    if sink is None:
        return
    sink.clear()
    sink["model"] = str(model)
    if normalized:
        sink.update(normalized)


def _optional_str(value: Any) -> Optional[str]:
    text = str(value).strip() if value is not None else ""
    return text or None


class UsageRecorder:
    """Write one ledger row per leaf model attempt."""

    def __init__(
        self,
        repository: Any,
        *,
        price_book: Optional[PriceBook] = None,
        metrics: Optional[Any] = None,
        clock: Optional[Callable[[], float]] = None,
        on_record: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> None:
        self.repository = repository
        self.price_book = price_book or PriceBook()
        self.metrics = metrics
        self._clock = clock or time.time
        self.on_record = on_record

    def attach_metrics(self, metrics: Any) -> None:
        self.metrics = metrics

    def record_attempt(
        self,
        *,
        provider: str,
        model: str,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        cached_tokens: int = 0,
        reasoning_tokens: int = 0,
        estimated: bool = True,
        status: str = "ok",
        error_class: Optional[str] = None,
        latency_ms: int = 0,
        attempt: Optional[int] = None,
    ) -> Optional[Dict[str, Any]]:
        context = current_usage_context()
        # One clock read prices the attempt and stamps it, so a card that
        # becomes effective mid-flight cannot price and date one row differently.
        created_at = float(self._clock())
        card = self.price_book.lookup(model, at=created_at)
        price_version, price, currency = (
            card.version,
            card.price,
            card.currency,
        )
        prompt = max(0, int(prompt_tokens))
        completion = max(0, int(completion_tokens))
        cached = min(prompt, max(0, int(cached_tokens)))
        charge = cost_micros(prompt, completion, price, cached_tokens=cached)
        record = {
            "tenant_id": context.tenant_id,
            "user_id": context.user_id,
            "character_id": context.character_id,
            "conversation_id": context.conversation_id,
            "turn_id": context.turn_id,
            "trace_id": context.trace_id,
            "attempt": max(1, int(attempt if attempt is not None else _attempt_var.get())),
            "provider": str(provider or "unknown"),
            "model": str(model or "unknown"),
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "cached_tokens": cached,
            "reasoning_tokens": max(0, int(reasoning_tokens)),
            "cost_micros": charge if status == "ok" else 0,
            "currency": currency,
            "price_version": price_version,
            "estimated": 1 if estimated else 0,
            "status": status,
            "error_class": error_class,
            "latency_ms": max(0, int(latency_ms)),
            "created_at": created_at,
        }
        try:
            self.repository.append_usage_record(record)
        except Exception as error:  # noqa: BLE001 - metering must not break a turn
            if self.metrics is not None:
                self.metrics.inc("lares_usage_ledger_failures_total")
            log_event(
                LOGGER,
                "usage ledger write failed",
                tenant_id=context.tenant_id,
                model=record["model"],
                error=type(error).__name__,
            )
            return None

        if self.metrics is not None:
            # The served model is provider-controlled: label it only through
            # the price book's own keys so a hostile upstream cannot mint
            # unbounded label values. Tenant identity stays in the ledger row;
            # putting it on /metrics would expose one tenant's spend to another.
            label = self.price_book.label(record["model"])
            labels = {"model": label}
            self.metrics.inc(
                "lares_tokens_total",
                record["prompt_tokens"],
                labels={**labels, "kind": "prompt"},
            )
            self.metrics.inc(
                "lares_tokens_total",
                record["completion_tokens"],
                labels={**labels, "kind": "completion"},
            )
            self.metrics.inc(
                "lares_cost_micros_total",
                record["cost_micros"],
                labels={"model": label},
            )
            if record["estimated"]:
                self.metrics.inc("lares_usage_estimated_total")
        if self.on_record is not None:
            try:
                self.on_record(record)
            except Exception as error:  # noqa: BLE001 - metering stays best-effort
                log_event(
                    LOGGER,
                    "usage ledger callback failed",
                    tenant_id=record["tenant_id"],
                    model=record["model"],
                    error=type(error).__name__,
                )
        return record


def _prompt_text(
    memories: Sequence[Any],
    user_text: str,
    history: Sequence[Mapping[str, Any]],
) -> str:
    parts = [str(user_text or "")]
    parts.extend(str(getattr(memory, "text", "")) for memory in memories or ())
    for item in history or ():
        parts.append(str(item.get("text") or item.get("content") or ""))
    return "\n".join(part for part in parts if part)


def _provider_name(gateway: Any) -> str:
    explicit = getattr(gateway, "provider", None)
    if explicit:
        return str(explicit)
    return str(getattr(gateway, "name", type(gateway).__name__))


class ObservedGateway:
    """Wrap one leaf gateway and record every completed or failed attempt."""

    def __init__(self, inner: Any, recorder: UsageRecorder) -> None:
        self.inner = inner
        self.recorder = recorder
        self.name = str(getattr(inner, "name", type(inner).__name__))

    @property
    def model(self) -> str:
        return str(getattr(self.inner, "model", self.name))

    def attach_metrics(self, metrics: Any) -> None:
        self.recorder.attach_metrics(metrics)
        attach = getattr(self.inner, "attach_metrics", None)
        if attach is not None:
            attach(metrics)

    def _record(
        self,
        *,
        prompt_text: str,
        reply_text: str,
        started: float,
        status: str,
        error_class: Optional[str] = None,
        usage: Optional[Dict[str, Any]] = None,
        attempt: Optional[int] = None,
    ) -> None:
        captured = dict(usage) if isinstance(usage, dict) else {}
        # A leaf publishes the served model even when the provider reported no
        # usage. Model-only means the token counts below are estimates, so the
        # row must not be labelled as provider-reported.
        has_provider_usage = (
            captured.get("prompt_tokens") is not None
            or captured.get("completion_tokens") is not None
        )
        prompt_tokens = int(
            captured.get("prompt_tokens") or estimate_tokens(prompt_text)
        )
        completion_tokens = int(
            captured.get("completion_tokens") or estimate_tokens(reply_text)
        )
        self.recorder.record_attempt(
            provider=_provider_name(self.inner),
            model=str(
                captured.get("model")
                or getattr(self.inner, "model", None)
                or self.name
            ),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cached_tokens=int(captured.get("cached_tokens") or 0),
            reasoning_tokens=int(captured.get("reasoning_tokens") or 0),
            estimated=not has_provider_usage,
            status=status,
            error_class=error_class,
            latency_ms=int((time.perf_counter() - started) * 1000),
            attempt=attempt,
        )

    def reply(
        self,
        spec: Any,
        memories: Sequence[Any],
        user_text: str,
        history: Sequence[Mapping[str, Any]] = (),
    ) -> str:
        prompt = _prompt_text(memories, user_text, history)
        started = time.perf_counter()
        attempt = _attempt_var.get()
        with leaf_usage() as observed:
            try:
                text = self.inner.reply(spec, memories, user_text, history)
            except Exception as error:
                self._record(
                    prompt_text=prompt,
                    reply_text="",
                    started=started,
                    status="error",
                    error_class=type(error).__name__,
                    usage=dict(observed),
                    attempt=attempt,
                )
                raise
            self._record(
                prompt_text=prompt,
                reply_text=str(text),
                started=started,
                status="ok",
                usage=dict(observed),
                attempt=attempt,
            )
        return text

    def stream_reply(
        self,
        spec: Any,
        memories: Sequence[Any],
        user_text: str,
        history: Sequence[Mapping[str, Any]] = (),
    ) -> Iterator[str]:
        prompt = _prompt_text(memories, user_text, history)
        started = time.perf_counter()
        attempt = _attempt_var.get()
        parts: list = []
        recorded = False
        with leaf_usage() as observed:
            try:
                for delta in self.inner.stream_reply(
                    spec, memories, user_text, history
                ):
                    parts.append(str(delta))
                    # The sink belongs to this call, not to consumer code that
                    # runs between chunks: clear it across the yield and
                    # restore it when the next delta is requested.
                    with _suspended_leaf_usage():
                        yield str(delta)
            except GeneratorExit:
                # The consumer disconnected. The leaf never reached its final
                # usage chunk, so bill the delivered text as a documented lower
                # bound rather than dropping the attempt.
                self._record(
                    prompt_text=prompt,
                    reply_text="".join(parts),
                    started=started,
                    status="ok",
                    error_class="client_disconnect",
                    usage=dict(observed),
                    attempt=attempt,
                )
                recorded = True
                raise
            except Exception as error:
                self._record(
                    prompt_text=prompt,
                    reply_text="".join(parts),
                    started=started,
                    status="error",
                    error_class=type(error).__name__,
                    usage=dict(observed),
                    attempt=attempt,
                )
                recorded = True
                raise
            finally:
                if not recorded:
                    self._record(
                        prompt_text=prompt,
                        reply_text="".join(parts),
                        started=started,
                        status="ok",
                        usage=dict(observed),
                        attempt=attempt,
                    )

    def __getattr__(self, name: str) -> Any:
        return getattr(self.inner, name)
