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
import json
import logging
import re
import time
import urllib.error
import urllib.request
from contextvars import ContextVar
from typing import Any, Dict, Iterator, List, Mapping, Optional, Protocol, Sequence

from .config import Config
from .context_budget import Section as BudgetSection
from .context_budget import estimate_tokens as estimate_context_tokens
from .context_budget import plan as plan_sections
from .errors import ModelFiltered, ModelTruncated, StreamIncomplete, UpstreamError
from .fixtures import ChatRequest, FixtureStore
from .memory import Memory
from .persona import PersonaSpec
from .promptguard import wrap_retrieved
from .tracing import current_collector, record_prompt
from .untrusted import UNTRUSTED_RULE
from .usage import ObservedGateway, attempt_context, estimate_tokens, publish_leaf_usage

DEFAULT_MAX_HISTORY_CHARS = 2400
#: A provider will refuse a larger completion budget; validating here keeps a
#: typo in ``LARES_MODEL_MAX_TOKENS`` from reaching the wire as a provider 400.
MAX_OUTPUT_TOKENS = 131072
# A recalled relic is worth more than a raw turn: the history band tops out at
# 1.0 in ``context_budget.sections_from_turn``, so ranking relics above it keeps
# overflow on the oldest conversation turns first.
RELIC_UTILITY_TOP = 2.0
RELIC_UTILITY_STEP = 0.001
RELIC_UTILITY_FLOOR = 1.01
#: #27 P24c: exemplars are style guidance, so they drop before memory or history.
VOICE_EXEMPLAR_K = 3
VOICE_EXEMPLAR_UTILITY = 0.01
_CHUNK_RE = re.compile(r"\S+\s*|\s+")
LOGGER = logging.getLogger("lares.llm")

#: The lore rows selected for the turn being assembled (#31). The service
#: publishes them around the gateway call, exactly as ``tracing`` publishes its
#: collector, so no gateway signature changes. Empty by default.
_LORE_ENTRIES: ContextVar[tuple] = ContextVar("lares_lore_entries", default=())


@contextlib.contextmanager
def capture_lore(entries: Sequence[Mapping[str, Any]]) -> Iterator[None]:
    """Publish the selected lore to prompt assembly for one turn."""

    token = _LORE_ENTRIES.set(tuple(entries or ()))
    try:
        yield
    finally:
        _LORE_ENTRIES.reset(token)


def current_lore() -> List[Mapping[str, Any]]:
    """The lore rows selected for the turn being assembled, if any."""

    return list(_LORE_ENTRIES.get())


def _lore_text(position: str) -> str:
    """One lore section, or ``""`` when no selected entry has that position."""

    blocks = [
        str(entry.get("content") or "").strip()
        for entry in _LORE_ENTRIES.get()
        if str(entry.get("position") or "after") == position
    ]
    blocks = [block for block in blocks if block]
    if not blocks:
        return ""
    return "## Lore\n" + "\n\n".join(blocks)


def _system_prompt(spec: PersonaSpec) -> str:
    """The pinned system text: before-lore, persona, after-lore.

    The persona block stays in the middle so ``position="after"`` reads as
    below it, and empty lore sections leave the prompt byte for byte unchanged.
    """

    parts = [
        part
        for part in (
            _lore_text("before"),
            spec.render_system_prompt(),
            _lore_text("after"),
        )
        if part
    ]
    return "\n\n".join(parts)


def provider_hint(status: Optional[int]) -> Optional[str]:
    """A safe, actionable sentence for a provider HTTP status.

    The message never contains a credential or the response body. It names the
    likely cause so an operator can fix a 401/404/402 without reading code.
    """

    if status in (401, 403):
        return "the provider rejected the API key (check LARES_MODEL_API_KEY)"
    if status == 404:
        return "the provider does not know this model (check LARES_MODEL_NAME)"
    if status == 402:
        return "the provider reports no quota or credit for this key"
    if status == 429:
        return "the provider is rate-limiting this key; retry later or raise the limit"
    if status is not None and 500 <= status < 600:
        return (
            "the provider itself failed; check its status or configure "
            "LARES_MODEL_FALLBACK_*"
        )
    return None


def _untrusted_section(blocks: Sequence[str]) -> str:
    """The data rule followed by the blocks it governs.

    A labelled block is only data to a model that was told the label means
    data, so the sentence :mod:`lares.untrusted` already owns for its nonce
    delimiter travels with every set of wrapped memories, on both assembly
    paths.
    """

    return UNTRUSTED_RULE + "\n\n" + "\n".join(blocks)


def _memory_block(memories: Sequence[Memory]) -> str:
    return _untrusted_section(
        [wrap_retrieved("memory", memory.text) for memory in memories]
    )


def voice_exemplar_content(text: str) -> str:
    """One clearly delimited, untrusted few-shot exemplar message (#27 P24c)."""

    return _untrusted_section([wrap_retrieved("exemplar", str(text or ""))])


def voice_exemplar_cost(text: str) -> int:
    """Context-budget tokens one rendered exemplar message charges."""

    return estimate_context_tokens(voice_exemplar_content(text))


def voice_exemplar_snapshot(spec: PersonaSpec) -> List[Dict[str, str]]:
    """The replayable ``[{"id", "text"}]`` snapshot of a turn's exemplars."""

    return [
        {"id": str(item.get("id") or ""), "text": str(item.get("text") or "")}
        for item in getattr(spec, "voice_exemplars", None) or ()
        if isinstance(item, Mapping) and str(item.get("text") or "").strip()
    ]


def world_fact_snapshot(spec: PersonaSpec) -> List[Dict[str, str]]:
    """The replayable ``[{"id", "text"}]`` snapshot of a turn's world facts."""

    return [
        {"id": str(item.get("id") or ""), "text": str(item.get("text") or "")}
        for item in getattr(spec, "world_facts", None) or ()
        if isinstance(item, Mapping) and str(item.get("text") or "").strip()
    ]


def world_fact_content(text: str) -> str:
    """One clearly delimited world fact, labelled untrusted data (#30 P27b)."""

    return wrap_retrieved("world_fact", str(text or ""))


def world_fact_block(facts: Sequence[Mapping[str, str]]) -> str:
    """The turn's world knowledge: a header, the data rule, then the facts."""

    return "## World knowledge\n" + _untrusted_section([world_fact_content(item["text"]) for item in facts])


def world_fact_cost(text: str) -> int:
    """Context-budget tokens one rendered world fact charges."""

    return estimate_context_tokens(world_fact_content(text))


def world_fact_header_cost() -> int:
    """Context-budget tokens the shared world-knowledge header charges once."""

    return estimate_context_tokens("## World knowledge\n" + _untrusted_section([]))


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


def _history_turns(
    history: Optional[Sequence[Mapping[str, Any]]],
) -> List[tuple[str, str]]:
    """The user/assistant turns of ``history`` that may be spent, oldest first."""

    turns: List[tuple[str, str]] = []
    for item in history or ():
        role = str(item.get("role") or "")
        text = str(item.get("text") or item.get("content") or "")
        if role in ("user", "assistant") and text:
            turns.append((role, text))
    return turns


def _legacy_messages(
    spec: PersonaSpec,
    memories: Sequence[Memory],
    user_text: str,
    history: Optional[Sequence[Mapping[str, Any]]],
    max_history_chars: int,
) -> List[Dict[str, str]]:
    """The pre-P20a assembly: one character cap on history and nothing else."""

    system = _system_prompt(spec)
    if memories:
        system = f"{system}\n\n## Relevant memories\n{_memory_block(memories)}"
    facts = world_fact_snapshot(spec)
    if facts:
        # #30 P27b: world knowledge rides in the system message, cached with the
        # persona and never reordered away.
        system = f"{system}\n\n{world_fact_block(facts)}"
    messages: List[Dict[str, str]] = [{"role": "system", "content": system}]
    messages.extend(
        {"role": "assistant", "content": voice_exemplar_content(item["text"])}
        for item in voice_exemplar_snapshot(spec)
    )
    messages.extend(fit_history(history or (), max_history_chars))
    messages.append({"role": "user", "content": user_text})
    return messages


def _budgeted_messages(
    spec: PersonaSpec,
    memories: Sequence[Memory],
    user_text: str,
    history: Optional[Sequence[Mapping[str, Any]]],
    budget_tokens: int,
) -> tuple[List[Dict[str, str]], Any]:
    """Spend one token budget across the turn and return its allocation too.

    The pinned sections -- the rendered persona/canon and the user's turn -- are
    kept whole at any budget; when they alone exceed it the turn still renders
    and ``Allocation.over_budget`` says so. That is the one overflow policy this
    repository has (``context_budget``): no exception and no second rule.

    A recalled relic is worth more than a raw turn (relics rank above the
    history band's ceiling of 1.0), so overflow spends the oldest history first
    and only then the least relevant memory.
    """

    turns = _history_turns(history)
    relics = list(memories or ())
    exemplars = voice_exemplar_snapshot(spec)
    system_prompt = _system_prompt(spec)
    facts = world_fact_snapshot(spec)
    if facts:
        # #30 P27b: already capped at its own token budget by the service, so it
        # is pinned with the persona rather than dropped silently.
        system_prompt = f"{system_prompt}\n\n{world_fact_block(facts)}"
    sections = [
        BudgetSection(name="system", text=system_prompt, droppable=False)
    ]
    for index, item in enumerate(exemplars):
        sections.append(
            BudgetSection(
                name=f"exemplars:{index:04d}",
                text=voice_exemplar_content(item["text"]),
                utility=max(0.001, VOICE_EXEMPLAR_UTILITY - 0.001 * index),
                droppable=True,
                item_id=item["id"] or f"exemplar-{index}",
            )
        )
    for index, memory in enumerate(relics):
        sections.append(
            BudgetSection(
                name=f"relics:{index:04d}",
                text=wrap_retrieved("memory", memory.text),
                utility=max(
                    RELIC_UTILITY_FLOOR,
                    RELIC_UTILITY_TOP - RELIC_UTILITY_STEP * index,
                ),
                droppable=True,
                item_id=str(getattr(memory, "id", "") or f"relic-{index}"),
            )
        )
    count = len(turns)
    newest = count - 1
    for index, (role, text) in enumerate(turns):
        sections.append(
            BudgetSection(
                name=f"history:{index:04d}",
                text=text,
                utility=(index + 1) / count if count else 0.0,
                # The newest turn is the immediate context: dropping it hands a
                # continuation a "continue from where you stopped" with nothing
                # to continue, so the model restarts and the caller gets
                # ``partial + a whole new answer`` (CR at a82b17dd).
                droppable=index != newest,
                item_id=f"history:{index:04d}",
            )
        )
    sections.append(BudgetSection(name="user", text=user_text, droppable=False))

    allocation = plan_sections(sections, int(budget_tokens))
    kept = [row for row in allocation.sections if not row["dropped"]]
    system_text = next(row["text"] for row in kept if row["name"] == "system")
    relic_lines = [row["text"] for row in kept if row["name"].startswith("relics:")]
    if relic_lines:
        system_text = (
            f"{system_text}\n\n## Relevant memories\n" + _untrusted_section(relic_lines)
        )
    messages: List[Dict[str, str]] = [{"role": "system", "content": system_text}]
    kept_names = {row["name"] for row in kept}
    for index, item in enumerate(exemplars):
        if f"exemplars:{index:04d}" in kept_names:
            messages.append(
                {"role": "assistant", "content": voice_exemplar_content(item["text"])}
            )
    for index, (role, text) in enumerate(turns):
        if f"history:{index:04d}" in kept_names:
            messages.append({"role": role, "content": text})
    messages.append({"role": "user", "content": user_text})
    return messages, allocation


def assemble_messages(
    spec: PersonaSpec,
    memories: Sequence[Memory],
    user_text: str,
    history: Sequence[Mapping[str, Any]] = (),
    *,
    max_history_chars: int = DEFAULT_MAX_HISTORY_CHARS,
    budget_tokens: Optional[int] = None,
) -> List[Dict[str, str]]:
    """Build the exact chat-completions message list for one turn.

    With ``budget_tokens`` set, the whole turn is spent from one token budget
    (persona/canon, relics, history, user turn) and overflow drops the oldest
    history first. With it unset or ``0`` the legacy character cap on history is
    unchanged, so an operator who has not configured a budget keeps the old
    prompt byte for byte.
    """

    if budget_tokens and budget_tokens > 0:
        messages, _ = _budgeted_messages(
            spec, memories, user_text, history, int(budget_tokens)
        )
        return messages
    return _legacy_messages(spec, memories, user_text, history, max_history_chars)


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
    return {
        "model": model,
        "provider": provider,
        "prompt_tokens": int(
            captured.get("prompt_tokens") or estimate_tokens(prompt_text)
        ),
        "completion_tokens": int(
            captured.get("completion_tokens") or estimate_tokens(reply_text)
        ),
        "cached_tokens": int(captured.get("cached_tokens") or 0),
        "cache_hit": int(captured.get("cached_tokens") or 0) > 0,
        "estimated": not bool(captured),
    }


def _record_prompt(
    spec: PersonaSpec,
    memories: Sequence[Memory],
    user_text: str,
    history: Sequence[Mapping[str, Any]] = (),
    *,
    model: str,
    max_history_chars: int = DEFAULT_MAX_HISTORY_CHARS,
    budget_tokens: Optional[int] = None,
    params: Optional[Mapping[str, Any]] = None,
) -> List[Dict[str, str]]:
    """Assemble the prompt and publish it to the active turn trace/replay."""

    collector = current_collector()
    allocation = None
    if budget_tokens and budget_tokens > 0:
        messages, allocation = _budgeted_messages(
            spec, memories, user_text, history, int(budget_tokens)
        )
    else:
        messages = _legacy_messages(
            spec, memories, user_text, history, max_history_chars
        )
    knobs = dict(params or {})
    exemplars = voice_exemplar_snapshot(spec)
    if exemplars:
        knobs.setdefault("voice_exemplars", exemplars)
    facts = world_fact_snapshot(spec)
    if facts:
        # #30 P27b: replay restores this snapshot instead of re-reading the
        # world, so a retcon after the turn cannot rewrite an old prompt.
        knobs.setdefault("world_facts", facts)
    # The audit replays a stored turn with the budget it was assembled under;
    # recording it here is what lets ``audit replay --verify`` tell a data
    # change from a LARES_CONTEXT_BUDGET_TOKENS change. A turn assembled without
    # a budget records ``None``: "no budget" is a decision too, so a verifier
    # never has to guess today's value.
    knobs.setdefault(
        "budget_tokens", int(allocation.budget) if allocation is not None else None
    )
    knobs.setdefault("max_history_chars", int(max_history_chars))
    if spec.relationship_state:
        # #29: family posture is rendered into the prompt, so the replay
        # record carries the exact instruction that shaped it.
        knobs.setdefault("relationship_state", str(spec.relationship_state))
    if collector is None:
        return messages
    if allocation is not None:
        kept_names = {
            row["name"] for row in allocation.sections if not row["dropped"]
        }
        kept_exemplars = sum(
            1 for name in kept_names if name.startswith("exemplars:")
        )
        kept_history = sum(
            1 for name in kept_names if name.startswith("history:")
        )
    else:
        kept_exemplars = len(exemplars)
        kept_history = max(0, len(messages) - 2 - kept_exemplars)
    attributes: Dict[str, Any] = {
        "model": model,
        "message_count": len(messages),
        "history_messages": kept_history,
        "exemplar_messages": kept_exemplars,
    }
    if facts:
        attributes["world_fact_count"] = len(facts)
    if allocation is not None:
        # An over-budget turn is a decision, not an error: it stays on the trace
        # with what was dropped and what the pinned sections cost, so an operator
        # can answer "why did this prompt not fit" from the trace alone.
        attributes.update(
            {
                "context_budget_tokens": allocation.budget,
                "context_tokens_used": allocation.tokens_used,
                "context_over_budget": allocation.over_budget,
                "context_dropped_ids": list(allocation.dropped_ids),
                "context_section_count": len(allocation.sections),
            }
        )
    with collector.span("prompt.assemble", attributes):
        record_prompt(messages, params=knobs, model=model)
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

    def __init__(self, budget_tokens: Optional[int] = None) -> None:
        self.budget_tokens = budget_tokens

    def reply(
        self,
        spec: PersonaSpec,
        memories: Sequence[Memory],
        user_text: str,
        history: Sequence[Mapping[str, Any]] = (),
    ) -> str:
        messages = _record_prompt(
            spec,
            memories,
            user_text,
            history,
            model=self.name,
            budget_tokens=self.budget_tokens,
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
            spec,
            memories,
            user_text,
            history,
            model=self.name,
            budget_tokens=self.budget_tokens,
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
) -> "tuple[List[str], bytes, bool, Optional[Dict[str, Any]], Optional[str], Optional[str]]":
    """Parse complete SSE frames from ``buffer``.

    Returns ``(deltas, remaining, done, usage, model, finish_reason)``: the
    content deltas found, the unconsumed tail, whether the stream terminator
    was seen, the latest provider ``usage`` object (the include-usage final
    chunk), the served model when the provider reports one, and the terminal
    ``finish_reason`` when the provider reports one.

    ``finish_reason`` is what makes truncation visible: ``length`` means the
    provider stopped at the output budget, while a missing terminator means the
    stream itself ended early. Neither may be treated as a finished reply.
    """

    deltas: List[str] = []
    usage: Optional[Dict[str, Any]] = None
    served_model: Optional[str] = None
    finish_reason: Optional[str] = None
    while b"\n" in buffer:
        raw, _, buffer = buffer.partition(b"\n")
        line = raw.strip(b"\r").strip()
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            return deltas, buffer, True, usage, served_model, finish_reason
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
        choices = payload.get("choices")
        if not isinstance(choices, list) or not choices:
            continue
        choice = choices[0]
        if not isinstance(choice, dict):
            continue
        reason = choice.get("finish_reason")
        if reason:
            finish_reason = str(reason)
        delta = (choice.get("delta") or {}).get("content")
        if delta:
            deltas.append(str(delta))
    return deltas, buffer, False, usage, served_model, finish_reason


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
        max_tokens: int = 2048,
        max_history_chars: int = DEFAULT_MAX_HISTORY_CHARS,
        budget_tokens: Optional[int] = None,
        stream_include_usage: bool = True,
    ) -> None:
        if not base_url:
            raise ValueError("base_url is required")
        if not api_key:
            raise ValueError("api_key is required")
        if not 1 <= int(max_tokens) <= MAX_OUTPUT_TOKENS:
            raise ValueError(
                f"max_tokens must be between 1 and {MAX_OUTPUT_TOKENS}"
            )
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.max_history_chars = max_history_chars
        self.budget_tokens = budget_tokens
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
            budget_tokens=self.budget_tokens,
            params={"temperature": self.temperature, "max_tokens": self.max_tokens},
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
        extra: Dict[str, Any] = {
            "provider_status": error.code,
            "detail": detail,
        }
        hint = provider_hint(error.code)
        if hint:
            extra["hint"] = hint
        return UpstreamError(
            f"model provider returned HTTP {error.code}", extra=extra
        )

    def _raise_if_cut(self, finish_reason: Optional[str]) -> None:
        """Turn a provider's terminal reason into an honest failure.

        ``length`` is not a provider error: the call succeeded, but the answer
        is incomplete. Rendering it as a finished turn is the silent
        truncation this slice removes. ``content_filter`` is the same problem
        with a safety cause. Other reasons (``stop``, ``tool_calls``, or a
        provider that reports none) keep the historical behaviour.
        """

        if finish_reason == "length":
            raise ModelTruncated(
                f"model reply reached the {self.max_tokens}-token output budget",
                extra={"finish_reason": "length", "max_tokens": self.max_tokens},
            )
        if finish_reason == "content_filter":
            raise ModelFiltered(
                "model reply was stopped by the provider's content filter",
                extra={"finish_reason": "content_filter"},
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
                raise UpstreamError(
                    f"model call failed: {error}",
                    extra={
                        "hint": (
                            "check LARES_MODEL_BASE_URL and outbound "
                            "connectivity from this host"
                        )
                    },
                )

            try:
                choice = payload["choices"][0]
                content = choice["message"]["content"]
            except (KeyError, IndexError, TypeError):
                raise UpstreamError("invalid model response")

            text = str(content or "").strip()
            if not text:
                raise UpstreamError("model returned an empty reply")
            usage = _normalize_usage(payload.get("usage"))
            served_model = str(payload.get("model") or self.model)
            self.last_model = served_model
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
            try:
                self._raise_if_cut(
                    choice.get("finish_reason") if isinstance(choice, dict) else None
                )
            except ModelTruncated as error:
                # The caller needs the text a continuation would append to; a
                # stream consumer already has it from the deltas.
                error.extra["partial"] = text
                raise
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
            finish_reason: Optional[str] = None
            terminated = False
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
                        deltas, buffer, done, usage, model, reason = (
                            _consume_sse_frames(buffer)
                        )
                        if usage is not None:
                            observed_usage = usage
                        if model:
                            served_model = model
                        if reason:
                            finish_reason = reason
                        for delta in deltas:
                            produced = True
                            if first_token_ms is None:
                                first_token_ms = (
                                    time.monotonic() - started
                                ) * 1000.0
                            parts.append(str(delta))
                            yield str(delta)
                        if done:
                            terminated = True
                            break
            except UpstreamError:
                raise
            except Exception as error:
                raise UpstreamError(
                    f"model stream failed: {error}",
                    extra={
                        "hint": (
                            "check LARES_MODEL_BASE_URL and outbound "
                            "connectivity from this host"
                        )
                    },
                )

            if not produced:
                raise UpstreamError("model returned an empty stream")
            # The include-usage chunk carries exact tokens when the provider
            # supports it; otherwise ``None`` leaves the ledger row estimated.
            # Publish before the completeness check: a cut or interrupted
            # stream still cost the tokens it produced.
            usage = _normalize_usage(observed_usage)
            resolved_model = served_model or self.model
            self.last_model = resolved_model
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
            # A provider that reports a terminal reason is complete even when
            # it omits the ``[DONE]`` sentinel; some OpenAI-compatible servers
            # do. Without either signal this is an interrupted stream, not a
            # finished reply, and must not be stored as one.
            if not terminated and finish_reason is None:
                raise StreamIncomplete(
                    "model stream ended before completion",
                    extra={"streamed_chars": len("".join(parts))},
                )
            self._raise_if_cut(finish_reason)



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
        budget_tokens: Optional[int] = None,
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
        self.budget_tokens = budget_tokens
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
            budget_tokens=self.budget_tokens,
            params={"temperature": self.temperature, "fixture_mode": self.mode},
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
    max_tokens: Optional[int] = None,
    usage_recorder: Optional[Any] = None,
    fixture_store: Optional[FixtureStore] = None,
    budget_tokens: Optional[int] = None,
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
    resolved_max_tokens = (
        max_tokens
        if max_tokens is not None
        else (config.model_max_tokens if config is not None else 2048)
    )
    resolved_include_usage = (
        config.stream_include_usage if config is not None else True
    )
    resolved_continuations = (
        max(0, min(8, int(config.model_continuations)))
        if config is not None
        else 0
    )
    # One token budget for the whole turn (#23). ``None``/0 keeps the legacy
    # character cap, so an operator who never set it sees the old prompt.
    resolved_budget = (
        budget_tokens
        if budget_tokens is not None
        else (config.context_budget_tokens if config is not None else None)
    )

    def observed(leaf: ModelGateway) -> ModelGateway:
        if usage_recorder is None:
            return leaf
        return ObservedGateway(leaf, usage_recorder)

    def continued(leaf: ModelGateway) -> ModelGateway:
        if resolved_continuations <= 0:
            return leaf
        return ContinuingGateway(leaf, continuations=resolved_continuations)

    # A half-configured provider is a typo, not a request for the demo: one of
    # the pair set means the other was meant to be. Fail at startup instead of
    # silently answering with the deterministic gateway (#681 P07d-5).
    if bool(resolved_base) != bool(resolved_key):
        raise ValueError(
            "LARES_MODEL_BASE_URL and LARES_MODEL_API_KEY must be set together"
        )
    fallback_base = config.model_fallback_base_url if config else None
    fallback_key = config.model_fallback_api_key if config else None
    fallback_model = config.model_fallback_name if config else None
    if bool(fallback_base) != bool(fallback_key):
        raise ValueError(
            "LARES_MODEL_FALLBACK_BASE_URL and LARES_MODEL_FALLBACK_API_KEY "
            "must be set together"
        )
    mode = config.fixture_mode if config is not None else "off"
    if (
        not resolved_base
        and config is not None
        and config.model_required
        and mode != "replay"
    ):
        raise ValueError(
            "LARES_MODEL_REQUIRED is set but no model provider is configured; "
            "set LARES_MODEL_BASE_URL and LARES_MODEL_API_KEY, or unset "
            "LARES_MODEL_REQUIRED for a local demo"
        )

    primary: ModelGateway
    if resolved_base and resolved_key:
        primary = continued(
            observed(
                OpenAICompatibleGateway(
                    resolved_base,
                    resolved_key,
                    resolved_model,
                    timeout=resolved_timeout,
                    max_tokens=resolved_max_tokens,
                    budget_tokens=resolved_budget,
                    stream_include_usage=resolved_include_usage,
                )
            )
        )
    else:
        primary = continued(
            observed(DeterministicGateway(budget_tokens=resolved_budget))
        )

    retries = config.model_retries if config else 0
    backoff = config.model_retry_backoff if config else 0.2
    if retries > 0:
        primary = RetryingGateway(primary, retries=retries, backoff=backoff)

    if fallback_base and fallback_key:
        secondary = continued(
            observed(
                OpenAICompatibleGateway(
                    fallback_base,
                    fallback_key,
                    fallback_model or resolved_model,
                    timeout=resolved_timeout,
                    max_tokens=resolved_max_tokens,
                    budget_tokens=resolved_budget,
                    stream_include_usage=resolved_include_usage,
                )
            )
        )
        if retries > 0:
            secondary = RetryingGateway(
                secondary, retries=retries, backoff=backoff
            )
        primary = FallbackGateway(primary, secondary)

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
        )

    return primary


#: A continuation is a narrow instruction, not a new turn. Models asked to
#: "continue" often summarize or restart; both are worse than the cut answer.
CONTINUE_PROMPT = (
    "Continue the previous reply from exactly where it stopped. "
    "Do not repeat what you already wrote, do not add a preamble, and do not "
    "summarize. Output only the remaining text."
)


class ContinuingGateway:
    """Append bounded continuations when a provider stops at its budget (#681).

    A ``ModelTruncated`` is deterministic: the same request with the same
    budget cuts at the same place, so retrying is waste. This wrapper instead
    sends one more request with the partial reply in history and a narrow
    "continue" turn. The assembled text is a single reply to the caller, so the
    service screens and stores it exactly once. The default is off; an operator
    opts in with ``LARES_MODEL_CONTINUATIONS`` and pays for the extra calls.
    """

    def __init__(self, inner: ModelGateway, *, continuations: int = 1) -> None:
        self.inner = inner
        self.continuations = max(0, min(8, int(continuations)))
        self.name = f"continue({getattr(inner, 'name', type(inner).__name__)})"
        self.provider = getattr(inner, "provider", "reference")

    @staticmethod
    def _history_with(
        history: Sequence[Mapping[str, Any]],
        prompt: str,
        segment: str,
    ) -> List[Dict[str, str]]:
        return list(history) + [
            {"role": "user", "text": prompt},
            {"role": "assistant", "text": segment},
        ]

    @property
    def model(self) -> Any:
        """The served model id of the leaf, as the service reports it (#688)."""

        return getattr(self.inner, "model", None)

    def attach_metrics(self, metrics: Any) -> None:
        """Share the metrics registry with the leaf under this wrapper (#688).

        Without this hop the recorder below never sees the registry, so a
        continued turn keeps its summed tokens but loses its usage metrics.
        """

        attach = getattr(self.inner, "attach_metrics", None)
        if attach is not None:
            attach(metrics)

    @staticmethod
    def _snapshot_prompt(collector: Any) -> Any:
        """Capture the turn's own prompt before the first continuation (#688)."""

        if collector is None:
            return None
        return (
            getattr(collector, "replay_prompt", None),
            dict(getattr(collector, "replay_params", {}) or {}),
            getattr(collector, "prompt_hash", None),
            getattr(collector, "prompt_preview", ""),
        )

    @staticmethod
    def _restore_prompt(collector: Any, snapshot: Any) -> None:
        """Put the turn's prompt back after a helper call overwrote it (#688).

        ``record_prompt`` keeps the last leaf assembly, which is right for a
        fallback (that call produced the reply) but wrong here: the durable
        record would otherwise say the user's ask was "Continue the previous
        reply…". Replay reads that record, so the turn's own prompt has to
        survive the extra call.
        """

        if collector is None or snapshot is None:
            return
        prompt, params, digest, preview = snapshot
        collector.replay_prompt = prompt
        collector.replay_params = params
        collector.prompt_hash = digest
        collector.prompt_preview = preview

    def reply(
        self,
        spec: PersonaSpec,
        memories: Sequence[Memory],
        user_text: str,
        history: Sequence[Mapping[str, Any]] = (),
    ) -> str:
        segments: List[str] = []
        call_history = list(history)
        prompt = user_text
        collector = current_collector()
        turn_prompt: Any = None
        try:
            for attempt in range(self.continuations + 1):
                try:
                    segment = self.inner.reply(
                        spec, memories, prompt, call_history
                    )
                except ModelTruncated as error:
                    segment = str(error.extra.get("partial") or "")
                    if attempt >= self.continuations or not segment.strip():
                        error.extra["partial"] = "".join(segments + [segment])
                        raise
                    if turn_prompt is None:
                        turn_prompt = self._snapshot_prompt(collector)
                    segments.append(segment)
                    call_history = self._history_with(
                        call_history, prompt, segment
                    )
                    prompt = CONTINUE_PROMPT
                    continue
                segments.append(segment)
                return "".join(segments)
            raise AssertionError("unreachable")  # pragma: no cover
        finally:
            self._restore_prompt(collector, turn_prompt)

    def stream_reply(
        self,
        spec: PersonaSpec,
        memories: Sequence[Memory],
        user_text: str,
        history: Sequence[Mapping[str, Any]] = (),
    ) -> Iterator[str]:
        segments: List[str] = []
        call_history = list(history)
        prompt = user_text
        collector = current_collector()
        turn_prompt: Any = None
        try:
            for attempt in range(self.continuations + 1):
                produced: List[str] = []
                try:
                    for delta in self.inner.stream_reply(
                        spec, memories, prompt, call_history
                    ):
                        produced.append(str(delta))
                        yield str(delta)
                except ModelTruncated as error:
                    segment = "".join(produced)
                    if attempt >= self.continuations or not segment.strip():
                        error.extra["partial"] = "".join(segments + [segment])
                        raise
                    if turn_prompt is None:
                        turn_prompt = self._snapshot_prompt(collector)
                    segments.append(segment)
                    call_history = self._history_with(
                        call_history, prompt, segment
                    )
                    prompt = CONTINUE_PROMPT
                    continue
                return
        finally:
            self._restore_prompt(collector, turn_prompt)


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
                # A deterministic cut (the output budget) is not a transport
                # failure: the same call produces the same cut, so retrying it
                # only doubles the bill and the latency.
                if not getattr(error, "retryable", True):
                    raise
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
                    if not getattr(error, "retryable", True):
                        raise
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
    budget_tokens: Optional[int] = None,
) -> List[Dict[str, str]]:
    """Expose the prompt shape for tests and debugging."""

    return assemble_messages(
        spec,
        memories,
        user_text,
        history,
        max_history_chars=max_history_chars,
        budget_tokens=budget_tokens,
    )
