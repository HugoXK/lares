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

import json
import re
import time
import urllib.error
import urllib.request
from typing import Any, Dict, Iterator, List, Mapping, Optional, Protocol, Sequence

from .config import Config
from .errors import UpstreamError
from .memory import Memory
from .persona import PersonaSpec
from .usage import ObservedGateway, attempt_context, publish_leaf_usage

DEFAULT_MAX_HISTORY_CHARS = 2400
_CHUNK_RE = re.compile(r"\S+\s*|\s+")


def _memory_block(memories: Sequence[Memory]) -> str:
    return "\n".join(f"- {memory.text}" for memory in memories)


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
        return compose_reference_reply(spec, memories, user_text, history)

    def stream_reply(
        self,
        spec: PersonaSpec,
        memories: Sequence[Memory],
        user_text: str,
        history: Sequence[Mapping[str, Any]] = (),
    ) -> Iterator[str]:
        for chunk in _CHUNK_RE.findall(self.reply(spec, memories, user_text, history)):
            yield chunk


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


def _consume_sse_frames(buffer: bytes) -> "tuple[List[str], bytes, bool]":
    """Parse complete SSE frames from ``buffer``.

    Returns ``(deltas, remaining, done)``: the content deltas found, the
    unconsumed tail, and whether the stream terminator was seen.
    """

    deltas: List[str] = []
    while b"\n" in buffer:
        raw, _, buffer = buffer.partition(b"\n")
        line = raw.strip(b"\r").strip()
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            return deltas, buffer, True
        try:
            payload = json.loads(data.decode("utf-8"))
            delta = payload["choices"][0]["delta"].get("content")
        except (ValueError, KeyError, IndexError, TypeError):
            continue
        if delta:
            deltas.append(str(delta))
    return deltas, buffer, False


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
        system = spec.render_system_prompt()
        if memories:
            system = f"{system}\n\n## Relevant memories\n{_memory_block(memories)}"
        messages: List[Dict[str, str]] = [{"role": "system", "content": system}]
        messages.extend(fit_history(history, self.max_history_chars))
        messages.append({"role": "user", "content": user_text})
        return messages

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
    def _http_error(error: urllib.error.HTTPError) -> UpstreamError:
        detail = ""
        try:
            detail = error.read().decode("utf-8")[:500]
        except Exception:
            detail = ""
        return UpstreamError(
            f"model provider returned HTTP {error.code}",
            extra={"provider_status": error.code, "detail": detail},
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
        publish_leaf_usage(
            self,
            str(payload.get("model") or self.model),
            _normalize_usage(payload.get("usage")),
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
        # Reset the probe mirror; billing never reads it (see publish_leaf_usage).
        self.last_usage = None
        self.last_model = None

        try:
            response = urllib.request.urlopen(
                self._request(body), timeout=self.timeout
            )
        except urllib.error.HTTPError as error:
            raise self._http_error(error)
        except UpstreamError:
            raise
        except Exception as error:
            raise UpstreamError(f"model stream call failed: {error}")

        produced = False
        try:
            with response:
                buffer = b""
                while True:
                    chunk = response.read(512)
                    if not chunk:
                        break
                    buffer += chunk
                    deltas, buffer, done = _consume_sse_frames(buffer)
                    for delta in deltas:
                        produced = True
                        yield str(delta)
                    if done:
                        break
        except UpstreamError:
            raise
        except Exception as error:
            raise UpstreamError(f"model stream failed: {error}")

        if not produced:
            raise UpstreamError("model returned an empty stream")
        # The streaming request asks for no usage block, so there is nothing to
        # publish but the model that answered; the row is marked estimated.
        publish_leaf_usage(self, self.model, None)


def build_gateway(
    config: Optional[Config] = None,
    *,
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    timeout: Optional[float] = None,
    usage_recorder: Optional[Any] = None,
) -> ModelGateway:
    """Build a gateway from explicit values or a ``Config``.

    Composition: primary provider (OpenAI-compatible or deterministic),
    optionally wrapped in ``RetryingGateway`` (attempts, backoff) and paired
    with a fallback provider via ``FallbackGateway``.

    ``usage_recorder`` observes each **leaf** provider call. Wrapping the leaf
    rather than the composite is what makes a retry and a fallback produce
    separate ledger rows with the model that actually answered.
    """

    resolved_base = base_url or (config.model_base_url if config else None)
    resolved_key = api_key or (config.model_api_key if config else None)
    resolved_model = model or (config.model_name if config else "deepseek-chat")
    resolved_timeout = timeout or (config.model_timeout if config else 30.0)

    def observed(leaf: ModelGateway) -> ModelGateway:
        if usage_recorder is None:
            return leaf
        return ObservedGateway(leaf, usage_recorder)

    primary: ModelGateway
    if resolved_base and resolved_key:
        primary = observed(
            OpenAICompatibleGateway(
                resolved_base, resolved_key, resolved_model, timeout=resolved_timeout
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
            )
        )
        if retries > 0:
            secondary = RetryingGateway(
                secondary, retries=retries, backoff=backoff
            )
        primary = FallbackGateway(primary, secondary)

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
) -> List[Dict[str, str]]:
    """Expose the prompt shape for tests and debugging."""

    system = spec.render_system_prompt()
    if memories:
        system += "\n\n## Relevant memories\n" + _memory_block(memories)
    messages: List[Dict[str, str]] = [{"role": "system", "content": system}]
    messages.extend(fit_history(history, max_history_chars))
    messages.append({"role": "user", "content": user_text})
    return messages
