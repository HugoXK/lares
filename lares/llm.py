"""Model gateway.

The service talks to a ``ModelGateway``, never to a provider directly. The
reference gateway is deterministic and offline; the OpenAI-compatible gateway
works with DeepSeek, MiniMax, vLLM, Ollama, and any compatible endpoint.

The prompt carries the persona, the retrieved memories, the recent
conversation history (budgeted), and the current user message. ``reply``
returns the full text; ``stream_reply`` yields deltas for token streaming.

No third-party HTTP dependency: only ``urllib`` from the standard library.
"""

from __future__ import annotations

import contextlib
import contextvars
import json
import logging
import re
import time
import urllib.error
import urllib.request
from typing import Any, Dict, Iterator, List, Mapping, Optional, Protocol, Sequence

from .config import Config
from .context_budget import estimate_error as estimate_error_ratio
from .context_budget import plan as plan_context
from .context_budget import sections_from_turn
from .errors import UpstreamError
from .fixtures import ChatRequest, FixtureStore
from .memory import QUARANTINE_TIERS, Memory, trust_tier, wrap_untrusted
from .persona import PersonaSpec
from .tracing import current_collector, record_prompt
from .usage import ObservedGateway, attempt_context, estimate_tokens, publish_leaf_usage

DEFAULT_MAX_HISTORY_CHARS = 2400
_CHUNK_RE = re.compile(r"\S+\s*|\s+")
LOGGER = logging.getLogger("lares.llm")

# The allocation the most recent budgeted assembly produced. A context variable
# rather than an attribute, so concurrent turns never read each other's plan.
_LAST_ALLOCATION: "contextvars.ContextVar[Optional[Any]]" = contextvars.ContextVar(
    "lares_llm_last_allocation", default=None
)


def last_allocation() -> Optional[Any]:
    """The plan for the last budgeted prompt, or None when budgeting is off."""

    return _LAST_ALLOCATION.get()


def _relic_line(memory: Memory) -> str:
    """One relic as a prompt line, delimited when its provenance is untrusted.

    A relic from an ``imported``/``external`` source reached the store without
    the user saying it, so its text is data even after admission: it is wrapped
    so an instruction-shaped payload cannot pass itself off as the prompt's own
    instructions (#21 P18a).
    """

    tier = trust_tier(memory)
    if tier in QUARANTINE_TIERS:
        return wrap_untrusted(memory.text, source=tier)
    return f"- {memory.text}"


def _memory_block(memories: Sequence[Memory]) -> str:
    return "\n".join(_relic_line(memory) for memory in memories)


def fit_history(
    history: Sequence[Mapping[str, Any]],
    max_chars: int = DEFAULT_MAX_HISTORY_CHARS,
) -> List[Dict[str, str]]:
    """Return the most recent user/assistant turns within a character budget.

    Oldest turns are dropped first; the newest turn always survives so the
    model always sees the immediate context.
    """

    selected: List[Dict[str, str]] = []
    used = 0
    for item in reversed(list(history or [])):
        role = str(item.get("role") or "")
        text = str(item.get("text") or item.get("content") or "")
        if role not in ("user", "assistant") or not text:
            continue
        if selected and used + len(text) > max_chars:
            break
        selected.append({"role": role, "content": text})
        used += len(text)
    selected.reverse()
    return selected


def assemble_messages(
    spec: PersonaSpec,
    memories: Sequence[Memory],
    user_text: str,
    history: Sequence[Mapping[str, Any]] = (),
    *,
    max_history_chars: int = DEFAULT_MAX_HISTORY_CHARS,
    context_budget: Optional[int] = None,
    calibration: float = 1.0,
) -> List[Dict[str, str]]:
    """Build the exact chat-completions message list for one turn.

    With ``context_budget`` unset the assembly is the original one: the whole
    persona, every retrieved relic, and as much history as the character cap
    allows. With a positive budget the sections go through
    :func:`lares.context_budget.plan`, which spends the budget by marginal
    utility and reports what it left out in :func:`last_allocation`.
    """

    if context_budget is not None and context_budget > 0:
        return _assemble_budgeted(
            spec,
            memories,
            user_text,
            history,
            max_history_chars=max_history_chars,
            context_budget=int(context_budget),
            calibration=calibration,
        )
    _LAST_ALLOCATION.set(None)
    system = spec.render_system_prompt()
    if memories:
        system = f"{system}\n\n## Relevant memories\n{_memory_block(memories)}"
    messages: List[Dict[str, str]] = [{"role": "system", "content": system}]
    messages.extend(fit_history(history, max_history_chars))
    messages.append({"role": "user", "content": user_text})
    return messages


def _assemble_budgeted(
    spec: PersonaSpec,
    memories: Sequence[Memory],
    user_text: str,
    history: Sequence[Mapping[str, Any]],
    *,
    max_history_chars: int,
    context_budget: int,
    calibration: float,
) -> List[Dict[str, str]]:
    """Assemble the prompt through the token planner, cheapest sections last."""

    fitted = fit_history(history, max_history_chars)
    sections = sections_from_turn(
        system_text=spec.render_system_prompt(),
        relics=[
            (memory.id, _relic_line(memory), float(memory.importance))
            for memory in memories
        ],
        history=[(item["role"], item["content"]) for item in fitted],
        user_text=user_text,
    )
    allocation = plan_context(sections, context_budget, calibration=calibration)
    _LAST_ALLOCATION.set(allocation)

    system_parts: List[str] = []
    memory_lines: List[str] = []
    history_messages: List[Dict[str, str]] = []
    for section in allocation.sections:
        if section.get("dropped") or not section.get("text"):
            continue
        name = str(section["name"])
        base = name.split(":", 1)[0]
        if base in ("system", "persona", "canon", "summaries"):
            system_parts.append(str(section["text"]))
            continue
        if base == "relics":
            memory_lines.append(str(section["text"]))
            continue
        if base == "history":
            try:
                index = int(name.split(":", 1)[1])
            except (IndexError, ValueError):
                continue
            role, _ = fitted[index]
            prefix = f"{role}: "
            text = str(section["text"])
            # The planner sees "<role>: <text>" so a truncated section is still
            # readable; the wire format carries the role in its own field.
            if text.startswith(prefix):
                text = text[len(prefix) :]
            history_messages.append({"role": role, "content": text})

    system = "\n\n".join(part for part in system_parts if part)
    if memory_lines:
        block = "\n".join(memory_lines)
        system = f"{system}\n\n## Relevant memories\n{block}" if system else block
    messages: List[Dict[str, str]] = [{"role": "system", "content": system}]
    messages.extend(history_messages)
    messages.append({"role": "user", "content": user_text})
    return messages


@contextlib.contextmanager
def _null_span() -> Iterator[None]:
    yield None


def _trace_usage(
    model: str,
    usage: Optional[Mapping[str, Any]],
    prompt_text: str,
    reply_text: str,
    provider: str,
) -> Dict[str, Any]:
    captured = dict(usage) if isinstance(usage, Mapping) else {}
    estimated_prompt = estimate_tokens(prompt_text)
    observed_prompt = captured.get("prompt_tokens")
    return {
        "model": model,
        "provider": provider,
        "prompt_tokens": int(observed_prompt or estimated_prompt),
        "completion_tokens": int(
            captured.get("completion_tokens") or estimate_tokens(reply_text)
        ),
        "cached_tokens": int(captured.get("cached_tokens") or 0),
        "cache_hit": int(captured.get("cached_tokens") or 0) > 0,
        "estimated": not bool(captured),
        # The planner's estimate divided by what the provider actually billed,
        # so an operator can see the calibration drift instead of guessing.
        "prompt_estimate_error": estimate_error_ratio(
            estimated_prompt, int(observed_prompt) if observed_prompt else None
        ),
    }


def _record_prompt(
    spec: PersonaSpec,
    memories: Sequence[Memory],
    user_text: str,
    history: Sequence[Mapping[str, Any]] = (),
    *,
    model: str,
    max_history_chars: int = DEFAULT_MAX_HISTORY_CHARS,
    context_budget: Optional[int] = None,
    calibration: float = 1.0,
) -> List[Dict[str, str]]:
    """Assemble the prompt and publish its digest to the active turn trace."""

    collector = current_collector()
    messages = assemble_messages(
        spec,
        memories,
        user_text,
        history,
        max_history_chars=max_history_chars,
        context_budget=context_budget,
        calibration=calibration,
    )
    if collector is None:
        return messages
    allocation = last_allocation()
    attributes: Dict[str, Any] = {
        "model": model,
        "message_count": len(messages),
        "history_messages": max(0, len(messages) - 2),
    }
    if allocation is not None:
        attributes.update(
            {
                "context_budget": allocation.budget,
                "context_tokens": allocation.tokens_used,
                "context_over_budget": allocation.over_budget,
                "context_dropped": len(allocation.dropped_ids),
            }
        )
    with collector.span("prompt.assemble", attributes):
        record_prompt(messages)
    return messages


def compose_reference_reply(
    spec: PersonaSpec,
    memories: Sequence[Memory],
    user_text: str = "",
    history: Sequence[Mapping[str, Any]] = (),
) -> str:
    """Deterministic, offline reply used by tests and the CLI."""

    greeting = spec.greeting or "I'm here."
    if not memories:
        return greeting
    lines = [greeting, "I remember: " + " ".join(memory.text for memory in memories[:2])]
    lines.append("Tell me how today felt.")
    return " ".join(lines)


class ModelGateway(Protocol):
    def reply(
        self,
        spec: PersonaSpec,
        memories: Sequence[Memory],
        user_text: str,
        history: Sequence[Mapping[str, Any]] = (),
    ) -> str: ...

    def stream_reply(
        self,
        spec: PersonaSpec,
        memories: Sequence[Memory],
        user_text: str,
        history: Sequence[Mapping[str, Any]] = (),
    ) -> Iterator[str]: ...


class DeterministicGateway:
    name = "reference"
    provider = "reference"

    def reply(
        self,
        spec: PersonaSpec,
        memories: Sequence[Memory],
        user_text: str,
        history: Sequence[Mapping[str, Any]] = (),
    ) -> str:
        messages = _record_prompt(
            spec, memories, user_text, history, model=self.name
        )
        collector = current_collector()
        if collector is None:
            return compose_reference_reply(spec, memories, user_text, history)
        with collector.span(
            "model.call",
            {"model": self.name, "provider": self.provider, "estimated": True},
        ) as span:
            text = compose_reference_reply(spec, memories, user_text, history)
            if span is not None:
                span["attributes"].update(
                    {
                        "prompt_tokens": sum(
                            estimate_tokens(message["content"])
                            for message in messages
                        ),
                        "completion_tokens": estimate_tokens(text),
                        "cost_micros": 0,
                    }
                )
        return text

    def stream_reply(
        self,
        spec: PersonaSpec,
        memories: Sequence[Memory],
        user_text: str,
        history: Sequence[Mapping[str, Any]] = (),
    ) -> Iterator[str]:
        messages = _record_prompt(
            spec, memories, user_text, history, model=self.name
        )
        collector = current_collector()
        text = compose_reference_reply(spec, memories, user_text, history)
        chunks = _CHUNK_RE.findall(text)
        if collector is None:
            yield from chunks
            return
        with collector.span(
            "model.stream",
            {"model": self.name, "provider": self.provider, "estimated": True},
        ) as span:
            for chunk in chunks:
                yield chunk
            if span is not None:
                span["attributes"].update(
                    {
                        "prompt_tokens": sum(
                            estimate_tokens(message["content"])
                            for message in messages
                        ),
                        "completion_tokens": estimate_tokens(text),
                        "cost_micros": 0,
                    }
                )


def _normalize_usage(raw: Any) -> Optional[Dict[str, int]]:
    """Flatten the provider usage object into the ledger's token fields."""

    if not isinstance(raw, dict):
        return None
    prompt = raw.get("prompt_tokens")
    completion = raw.get("completion_tokens")
    if prompt is None and completion is None:
        return None
    prompt_details = raw.get("prompt_tokens_details")
    completion_details = raw.get("completion_tokens_details")
    # Two documented provider shapes for cached prompt tokens: OpenAI-compatible
    # endpoints nest ``prompt_tokens_details.cached_tokens``, while DeepSeek
    # (README's example provider) reports ``prompt_cache_hit_tokens`` with
    # ``prompt_cache_hit_tokens + prompt_cache_miss_tokens == prompt_tokens``.
    # Read either and never cache-price more tokens than the prompt contained.
    cached = prompt_details.get("cached_tokens") if isinstance(
        prompt_details, dict
    ) else None
    if cached is None:
        cached = raw.get("prompt_cache_hit_tokens")
    try:
        prompt_tokens = max(0, int(prompt or 0))
        return {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": max(0, int(completion or 0)),
            "cached_tokens": min(prompt_tokens, max(0, int(cached or 0))),
            "reasoning_tokens": max(
                0,
                int(
                    (completion_details or {}).get("reasoning_tokens") or 0
                    if isinstance(completion_details, dict)
                    else 0
                ),
            ),
        }
    except (TypeError, ValueError):
        return None


def _consume_sse_frames(
    buffer: bytes,
) -> "tuple[List[str], bytes, bool, Optional[Dict[str, Any]], Optional[str]]":
    """Parse complete SSE frames from ``buffer``.

    Returns ``(deltas, remaining, done, usage, model)``: the content deltas
    found, the unconsumed tail, whether the stream terminator was seen, the
    latest provider ``usage`` object (the include-usage final chunk), and the
    served model when the provider reports one.
    """

    deltas: List[str] = []
    usage: Optional[Dict[str, Any]] = None
    served_model: Optional[str] = None
    while b"\n" in buffer:
        raw, _, buffer = buffer.partition(b"\n")
        line = raw.strip(b"\r").strip()
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            return deltas, buffer, True, usage, served_model
        try:
            payload = json.loads(data.decode("utf-8"))
        except ValueError:
            continue
        if not isinstance(payload, dict):
            continue
        candidate = payload.get("usage")
        if isinstance(candidate, dict):
            usage = candidate
        reported_model = payload.get("model")
        if reported_model:
            served_model = str(reported_model)
        try:
            delta = payload["choices"][0]["delta"].get("content")
        except (KeyError, IndexError, TypeError):
            continue
        if delta:
            deltas.append(str(delta))
    return deltas, buffer, False, usage, served_model


class OpenAICompatibleGateway:
    """Chat-completions gateway for OpenAI-compatible providers."""

    name = "openai-compatible"
    provider = "openai-compatible"

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        *,
        timeout: float = 30.0,
        temperature: float = 0.85,
        max_tokens: int = 512,
        max_history_chars: int = DEFAULT_MAX_HISTORY_CHARS,
        context_budget: int = 0,
        calibration: float = 1.0,
        stream_include_usage: bool = True,
    ) -> None:
        if not base_url:
            raise ValueError("base_url is required")
        if not api_key:
            raise ValueError("api_key is required")
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.max_history_chars = max_history_chars
        self.context_budget = max(0, int(context_budget))
        self.calibration = max(0.1, float(calibration))
        self.stream_include_usage = bool(stream_include_usage)
        # Probe mirror only: billing reads the per-call context sink, never
        # these fields, because one gateway is shared by concurrent calls.
        self.last_usage: Optional[Dict[str, int]] = None
        self.last_model: Optional[str] = None

    def _messages(
        self,
        spec: PersonaSpec,
        memories: Sequence[Memory],
        user_text: str,
        history: Sequence[Mapping[str, Any]] = (),
    ) -> List[Dict[str, str]]:
        return _record_prompt(
            spec,
            memories,
            user_text,
            history,
            model=self.model,
            max_history_chars=self.max_history_chars,
            context_budget=self.context_budget,
            calibration=self.calibration,
        )

    def _request(self, body: Dict[str, Any]) -> urllib.request.Request:
        return urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
                "User-Agent": "lares/0.1",
            },
            method="POST",
        )

    @staticmethod
    def _read_error_detail(error: urllib.error.HTTPError) -> str:
        try:
            return error.read().decode("utf-8")[:500]
        except Exception:
            return ""

    @classmethod
    def _http_error(
        cls,
        error: urllib.error.HTTPError,
        *,
        detail: Optional[str] = None,
    ) -> UpstreamError:
        if detail is None:
            detail = cls._read_error_detail(error)
        return UpstreamError(
            f"model provider returned HTTP {error.code}",
            extra={"provider_status": error.code, "detail": detail},
        )

    def _open_stream(self, body: Dict[str, Any]) -> Any:
        """Open a stream, falling back once if the provider rejects usage.

        Some OpenAI-compatible servers treat an unknown ``stream_options``
        field as a hard 400. The request has not produced any token at that
        point, so retrying without the field is safe and avoids an outage for
        an otherwise compatible provider. The capability is cached on the
        instance: subsequent streams go straight to the working shape.
        """

        try:
            return urllib.request.urlopen(
                self._request(body), timeout=self.timeout
            )
        except urllib.error.HTTPError as error:
            if not (self.stream_include_usage and error.code in (400, 422)):
                raise self._http_error(error)
            detail = self._read_error_detail(error)
            lowered = detail.lower()
            if "stream_options" not in lowered and "include_usage" not in lowered:
                raise self._http_error(error, detail=detail)
            LOGGER.warning(
                "provider rejected stream_options.include_usage; "
                "retrying without the usage request"
            )
            self.stream_include_usage = False
            body.pop("stream_options", None)
            try:
                return urllib.request.urlopen(
                    self._request(body), timeout=self.timeout
                )
            except urllib.error.HTTPError as retry_error:
                raise self._http_error(retry_error)
            except UpstreamError:
                raise
            except Exception as retry_error:
                raise UpstreamError(
                    f"model stream call failed: {retry_error}"
                )

    def reply(
        self,
        spec: PersonaSpec,
        memories: Sequence[Memory],
        user_text: str,
        history: Sequence[Mapping[str, Any]] = (),
    ) -> str:
        body: Dict[str, Any] = {
            "model": self.model,
            "messages": self._messages(spec, memories, user_text, history),
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "stream": False,
        }
        # Reset the probe mirror; billing never reads it (see publish_leaf_usage).
        self.last_usage = None
        self.last_model = None

        collector = current_collector()
        span_context = (
            collector.span(
                "model.call",
                {
                    "model": self.model,
                    "provider": self.provider,
                    "prompt_tokens": sum(
                        estimate_tokens(message["content"])
                        for message in body["messages"]
                    ),
                },
            )
            if collector is not None
            else _null_span()
        )
        with span_context as span:
            try:
                with urllib.request.urlopen(
                    self._request(body), timeout=self.timeout
                ) as response:
                    payload = json.loads(response.read().decode("utf-8"))
            except urllib.error.HTTPError as error:
                raise self._http_error(error)
            except UpstreamError:
                raise
            except Exception as error:
                raise UpstreamError(f"model call failed: {error}")

            try:
                content = payload["choices"][0]["message"]["content"]
            except (KeyError, IndexError, TypeError):
                raise UpstreamError("invalid model response")

            text = str(content or "").strip()
            if not text:
                raise UpstreamError("model returned an empty reply")
            usage = _normalize_usage(payload.get("usage"))
            served_model = str(payload.get("model") or self.model)
            publish_leaf_usage(self, served_model, usage)
            if span is not None:
                span["attributes"].update(
                    _trace_usage(
                        served_model,
                        usage,
                        "".join(message["content"] for message in body["messages"]),
                        text,
                        self.provider,
                    )
                )
            return text

    def stream_reply(
        self,
        spec: PersonaSpec,
        memories: Sequence[Memory],
        user_text: str,
        history: Sequence[Mapping[str, Any]] = (),
    ) -> Iterator[str]:
        body: Dict[str, Any] = {
            "model": self.model,
            "messages": self._messages(spec, memories, user_text, history),
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "stream": True,
        }
        if self.stream_include_usage:
            # OpenAI-compatible providers report final token usage in a last
            # chunk with an empty ``choices`` list. Without it every streamed
            # row is an estimate; see LARES_STREAM_INCLUDE_USAGE for providers
            # that reject the field.
            body["stream_options"] = {"include_usage": True}
        # Reset the probe mirror; billing never reads it (see publish_leaf_usage).
        self.last_usage = None
        self.last_model = None

        collector = current_collector()
        span_context = (
            collector.span(
                "model.stream",
                {
                    "model": self.model,
                    "provider": self.provider,
                    "prompt_tokens": sum(
                        estimate_tokens(message["content"])
                        for message in body["messages"]
                    ),
                    "estimated": True,
                },
            )
            if collector is not None
            else _null_span()
        )
        with span_context as span:
            try:
                response = self._open_stream(body)
            except UpstreamError:
                raise
            except Exception as error:
                raise UpstreamError(f"model stream call failed: {error}")

            produced = False
            observed_usage: Optional[Dict[str, Any]] = None
            served_model: Optional[str] = None
            parts: List[str] = []
            started = time.monotonic()
            first_token_ms: Optional[float] = None
            try:
                with response:
                    buffer = b""
                    while True:
                        chunk = response.read(512)
                        if not chunk:
                            break
                        buffer += chunk
                        deltas, buffer, done, usage, model = _consume_sse_frames(buffer)
                        if usage is not None:
                            observed_usage = usage
                        if model:
                            served_model = model
                        for delta in deltas:
                            produced = True
                            if first_token_ms is None:
                                first_token_ms = (
                                    time.monotonic() - started
                                ) * 1000.0
                            parts.append(str(delta))
                            yield str(delta)
                        if done:
                            break
            except UpstreamError:
                raise
            except Exception as error:
                raise UpstreamError(f"model stream failed: {error}")

            if not produced:
                raise UpstreamError("model returned an empty stream")
            # The include-usage chunk carries exact tokens when the provider
            # supports it; otherwise ``None`` leaves the ledger row estimated.
            usage = _normalize_usage(observed_usage)
            resolved_model = served_model or self.model
            publish_leaf_usage(self, resolved_model, usage)
            if span is not None:
                span["attributes"].update(
                    _trace_usage(
                        resolved_model,
                        usage,
                        "".join(message["content"] for message in body["messages"]),
                        "".join(parts),
                        self.provider,
                    )
                )
                span["attributes"]["first_token_ms"] = round(
                    first_token_ms or 0.0, 3
                )
                span["attributes"]["streamed_chars"] = len("".join(parts))



class FixtureGateway:
    """Record chat calls to, or replay them from, a ``FixtureStore`` (#69).

    ``replay`` is the whole point: it answers only from the store and holds no
    leaf at all, so a missing recording raises ``MissingFixture`` instead of
    quietly reaching the network. ``record`` passes the call to the leaf and
    writes one redacted fixture afterwards.

    It is composed *outside* ``RetryingGateway``/``FallbackGateway`` on purpose:
    a retry then re-reads the same fixture rather than writing a second one, so
    the recording stays one row per logical prompt.
    """

    def __init__(
        self,
        store: FixtureStore,
        *,
        mode: str,
        inner: Optional[ModelGateway] = None,
        model: str = "fixture",
        temperature: float = 0.85,
        max_history_chars: int = DEFAULT_MAX_HISTORY_CHARS,
        context_budget: int = 0,
        calibration: float = 1.0,
    ) -> None:
        if mode not in ("record", "replay"):
            raise ValueError("fixture mode must be record or replay")
        if mode == "record" and inner is None:
            raise ValueError("record mode needs a leaf gateway to record from")
        self.store = store
        self.mode = mode
        self.inner = inner
        self.model = model
        self.temperature = temperature
        self.max_history_chars = max_history_chars
        self.context_budget = max(0, int(context_budget))
        self.calibration = max(0.1, float(calibration))
        self.name = f"fixture({mode})"
        self.provider = getattr(inner, "provider", "fixture") if inner else "fixture"

    def request_for(
        self,
        spec: PersonaSpec,
        memories: Sequence[Memory],
        user_text: str,
        history: Sequence[Mapping[str, Any]] = (),
    ) -> ChatRequest:
        messages = _record_prompt(
            spec,
            memories,
            user_text,
            history,
            model=self.model,
            max_history_chars=self.max_history_chars,
            context_budget=self.context_budget,
            calibration=self.calibration,
        )
        return ChatRequest(
            model=self.model, messages=messages, temperature=self.temperature
        )

    def reply(
        self,
        spec: PersonaSpec,
        memories: Sequence[Memory],
        user_text: str,
        history: Sequence[Mapping[str, Any]] = (),
    ) -> str:
        request = self.request_for(spec, memories, user_text, history)
        if self.mode == "replay":
            return self.store.replay(request)
        assert self.inner is not None
        reply = self.inner.reply(spec, memories, user_text, history)
        self.store.record(request, reply)
        return reply

    def stream_reply(
        self,
        spec: PersonaSpec,
        memories: Sequence[Memory],
        user_text: str,
        history: Sequence[Mapping[str, Any]] = (),
    ) -> Iterator[str]:
        request = self.request_for(spec, memories, user_text, history)
        if self.mode == "replay":
            yield from self.store.replay_stream(request)
            return
        assert self.inner is not None
        chunks: List[str] = []
        for chunk in self.inner.stream_reply(spec, memories, user_text, history):
            chunks.append(chunk)
            yield chunk
        self.store.record(request, "".join(chunks), chunks=chunks)


def build_gateway(
    config: Optional[Config] = None,
    *,
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    timeout: Optional[float] = None,
    usage_recorder: Optional[Any] = None,
    fixture_store: Optional[FixtureStore] = None,
) -> ModelGateway:
    """Build a gateway from explicit values or a ``Config``.

    Composition: primary provider (OpenAI-compatible or deterministic),
    optionally wrapped in ``RetryingGateway`` (attempts, backoff) and paired
    with a fallback provider via ``FallbackGateway``.

    ``usage_recorder`` observes each **leaf** provider call. Wrapping the leaf
    rather than the composite is what makes a retry and a fallback produce
    separate ledger rows with the model that actually answered.

    ``fixture_store`` (with ``Config.fixture_mode``) wraps the finished
    composite: outside the retry and fallback wrappers, so a retry re-reads a
    fixture instead of writing a second one (#69).
    """

    resolved_base = base_url or (config.model_base_url if config else None)
    resolved_key = api_key or (config.model_api_key if config else None)
    resolved_model = model or (config.model_name if config else "deepseek-chat")
    resolved_timeout = timeout or (config.model_timeout if config else 30.0)
    resolved_include_usage = (
        config.stream_include_usage if config is not None else True
    )
    resolved_budget = config.context_budget_tokens if config is not None else 0
    resolved_calibration = config.context_calibration if config is not None else 1.0

    def observed(leaf: ModelGateway) -> ModelGateway:
        if usage_recorder is None:
            return leaf
        return ObservedGateway(leaf, usage_recorder)

    primary: ModelGateway
    if resolved_base and resolved_key:
        primary = observed(
            OpenAICompatibleGateway(
                resolved_base,
                resolved_key,
                resolved_model,
                timeout=resolved_timeout,
                context_budget=resolved_budget,
                calibration=resolved_calibration,
                stream_include_usage=resolved_include_usage,
            )
        )
    else:
        primary = observed(DeterministicGateway())

    retries = config.model_retries if config else 0
    backoff = config.model_retry_backoff if config else 0.2
    if retries > 0:
        primary = RetryingGateway(primary, retries=retries, backoff=backoff)

    fallback_base = config.model_fallback_base_url if config else None
    fallback_key = config.model_fallback_api_key if config else None
    fallback_model = config.model_fallback_name if config else None
    if fallback_base and fallback_key:
        secondary = observed(
            OpenAICompatibleGateway(
                fallback_base,
                fallback_key,
                fallback_model or resolved_model,
                timeout=resolved_timeout,
                context_budget=resolved_budget,
                calibration=resolved_calibration,
                stream_include_usage=resolved_include_usage,
            )
        )
        if retries > 0:
            secondary = RetryingGateway(
                secondary, retries=retries, backoff=backoff
            )
        primary = FallbackGateway(primary, secondary)

    mode = config.fixture_mode if config is not None else "off"
    if mode != "off":
        store = fixture_store
        if store is None:
            directory = config.fixture_dir if config is not None else "tests/fixtures/chat"
            store = FixtureStore(directory)
        primary = FixtureGateway(
            store,
            mode=mode,
            # Replay holds no leaf: "never calls the network" is a property of
            # the object graph, not of a branch someone can forget to take.
            inner=primary if mode == "record" else None,
            model=resolved_model,
            context_budget=resolved_budget,
            calibration=resolved_calibration,
        )

    return primary


class RetryingGateway:
    """Retry a gateway on upstream failure with exponential backoff.

    Non-stream ``reply`` calls retry the whole request. Streaming retries only
    before the first delta reaches the consumer: once the caller has received
    text, a retry would duplicate output, so mid-stream failures propagate.
    """

    def __init__(
        self,
        inner: ModelGateway,
        *,
        retries: int = 2,
        backoff: float = 0.2,
        sleep: Optional[Any] = None,
        metrics: Optional[Any] = None,
    ) -> None:
        self.inner = inner
        self.retries = max(0, int(retries))
        self.backoff = max(0.0, float(backoff))
        self._sleep = sleep
        self.metrics = metrics
        self.name = f"retry({getattr(inner, 'name', type(inner).__name__)})"

    @property
    def attempts(self) -> int:
        return self.retries + 1

    def attach_metrics(self, metrics: Any) -> None:
        """Share the service metrics registry with this gateway and its inner."""

        self.metrics = metrics
        attach = getattr(self.inner, "attach_metrics", None)
        if attach is not None:
            attach(metrics)

    def _count(self, name: str) -> None:
        if self.metrics is not None:
            self.metrics.inc(name)

    def _pause(self, attempt: int) -> None:
        if self._sleep is None:
            time.sleep(self.backoff * (2**attempt))
        else:
            self._sleep(self.backoff * (2**attempt))

    def reply(
        self,
        spec: PersonaSpec,
        memories: Sequence[Memory],
        user_text: str,
        history: Sequence[Mapping[str, Any]] = (),
    ) -> str:
        last_error: Optional[UpstreamError] = None
        for attempt in range(self.attempts):
            try:
                with attempt_context(attempt + 1):
                    return self.inner.reply(spec, memories, user_text, history)
            except UpstreamError as error:
                last_error = error
                self._count("lares_model_failures_total")
                if attempt + 1 < self.attempts:
                    self._count("lares_model_retries_total")
                    self._pause(attempt)
        raise last_error if last_error else UpstreamError("model call failed")

    def stream_reply(
        self,
        spec: PersonaSpec,
        memories: Sequence[Memory],
        user_text: str,
        history: Sequence[Mapping[str, Any]] = (),
    ) -> Iterator[str]:
        last_error: Optional[UpstreamError] = None
        for attempt in range(self.attempts):
            with attempt_context(attempt + 1):
                iterator = self.inner.stream_reply(spec, memories, user_text, history)
                try:
                    first = next(iterator, None)
                except UpstreamError as error:
                    last_error = error
                    self._count("lares_model_failures_total")
                    if attempt + 1 < self.attempts:
                        self._count("lares_model_retries_total")
                        self._pause(attempt)
                        continue
                    raise
                if first is None:
                    last_error = UpstreamError("model returned an empty stream")
                    self._count("lares_model_failures_total")
                    if attempt + 1 < self.attempts:
                        self._count("lares_model_retries_total")
                        self._pause(attempt)
                        continue
                    raise last_error
            yield first
            yield from iterator
            return
        raise last_error if last_error else UpstreamError("model stream failed")


class FallbackGateway:
    """Primary gateway with a secondary provider on upstream failure."""

    def __init__(
        self,
        primary: ModelGateway,
        secondary: ModelGateway,
        *,
        metrics: Optional[Any] = None,
    ) -> None:
        self.primary = primary
        self.secondary = secondary
        self.metrics = metrics
        self.name = (
            f"fallback({getattr(primary, 'name', 'primary')}"
            f"+{getattr(secondary, 'name', 'secondary')})"
        )

    def attach_metrics(self, metrics: Any) -> None:
        self.metrics = metrics
        for gateway in (self.primary, self.secondary):
            attach = getattr(gateway, "attach_metrics", None)
            if attach is not None:
                attach(metrics)

    def _count(self, name: str) -> None:
        if self.metrics is not None:
            self.metrics.inc(name)

    def reply(
        self,
        spec: PersonaSpec,
        memories: Sequence[Memory],
        user_text: str,
        history: Sequence[Mapping[str, Any]] = (),
    ) -> str:
        try:
            return self.primary.reply(spec, memories, user_text, history)
        except UpstreamError:
            self._count("lares_model_fallback_total")
            attempt = int(getattr(self.primary, "attempts", 1)) + 1
            with attempt_context(attempt):
                return self.secondary.reply(spec, memories, user_text, history)

    def stream_reply(
        self,
        spec: PersonaSpec,
        memories: Sequence[Memory],
        user_text: str,
        history: Sequence[Mapping[str, Any]] = (),
    ) -> Iterator[str]:
        try:
            iterator = self.primary.stream_reply(spec, memories, user_text, history)
            first = next(iterator, None)
        except UpstreamError:
            self._count("lares_model_fallback_total")
            attempt = int(getattr(self.primary, "attempts", 1)) + 1
            with attempt_context(attempt):
                iterator = self.secondary.stream_reply(
                    spec, memories, user_text, history
                )
                first = None
        else:
            if first is None:
                # A clean but empty primary stream hands off to the secondary.
                self._count("lares_model_fallback_total")
                attempt = int(getattr(self.primary, "attempts", 1)) + 1
                with attempt_context(attempt):
                    iterator = self.secondary.stream_reply(
                        spec, memories, user_text, history
                    )

        if first is None:
            attempt = int(getattr(self.primary, "attempts", 1)) + 1
            with attempt_context(attempt):
                yield from iterator
            return

        yield first
        yield from iterator


def as_messages(
    spec: PersonaSpec,
    memories: Sequence[Memory],
    user_text: str,
    history: Sequence[Mapping[str, Any]] = (),
    max_history_chars: int = DEFAULT_MAX_HISTORY_CHARS,
    *,
    context_budget: Optional[int] = None,
    calibration: float = 1.0,
) -> List[Dict[str, str]]:
    """Expose the prompt shape for tests and debugging."""

    return assemble_messages(
        spec,
        memories,
        user_text,
        history,
        max_history_chars=max_history_chars,
        context_budget=context_budget,
        calibration=calibration,
    )
