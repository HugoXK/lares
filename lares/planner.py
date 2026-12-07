"""Compose a proactive message from a memory, and say why (#37 / P34a).

The planner is a pure function over data the caller already has: the decision
from :mod:`lares.proactive`, the relics retrieval returned, the last messages,
and the recent sends. It makes no model call and opens no socket, so a send can
be explained (and replayed) without trusting a generator.

A planned message is *grounded*: its ``text`` is built around one relic's text,
``memory_ids`` names that relic, and every id is one the caller passed in. A
candidate is refused with ``redundant`` when its text repeats a recent message
and with ``used_recently`` when its relic was sent inside the novelty window.
When no message is produced the plan is ``no_send`` with empty text, and
``refusal`` names the last candidate's refusal (if any) -- the caller must not
invent content.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

#: Channel name -> maximum body length. ``push`` is one line, so it is short.
CHANNEL_CAPS: Dict[str, int] = {"inbox": 1000, "push": 160, "email": 2000}
#: Subjects are bounded separately; only ``email`` uses one.
SUBJECT_CAP = 120
#: Why a message was or was not produced.
REASON_CODES = ("sent", "redundant", "used_recently", "no_send")

_WORD = re.compile(r"\w+", re.UNICODE)


@dataclass(frozen=True)
class PlanPolicy:
    """Novelty knobs. Defaults are conservative: five messages, 60%, two weeks."""

    novelty_window: int = 5
    novelty_max_overlap: float = 0.6
    novelty_days: float = 14.0


DEFAULT_POLICY = PlanPolicy()


@dataclass(frozen=True)
class PlannedMessage:
    text: str = ""
    memory_ids: Tuple[str, ...] = ()
    reason_code: str = "no_send"
    format: str = ""
    subject: str = ""
    #: Why the last candidate was refused (``used_recently``/``redundant``);
    #: empty when there was nothing to consider. ``reason_code`` stays
    #: ``no_send`` whenever no message was produced.
    refusal: str = ""


def _text(item: Any) -> str:
    if isinstance(item, Mapping):
        return str(item.get("text") or "")
    return str(getattr(item, "text", "") or "")


def _memory_id(item: Any) -> str:
    if isinstance(item, Mapping):
        return str(item.get("id") or item.get("memory_id") or "")
    return str(getattr(item, "id", "") or "")


def _number(item: Any, key: str, default: float = 0.0) -> float:
    value = item.get(key) if isinstance(item, Mapping) else getattr(item, key, None)
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _tokens(text: str) -> List[str]:
    return _WORD.findall(text.lower())


def _overlap(candidate: str, other: str) -> float:
    """Share of the candidate's distinct tokens that ``other`` also carries."""

    left = set(_tokens(candidate))
    if not left:
        return 0.0
    return len(left & set(_tokens(other))) / len(left)


def _redundant(text: str, recent_messages: Sequence[Any], policy: PlanPolicy) -> bool:
    window = max(0, int(policy.novelty_window))
    if window == 0:
        return False
    for message in list(recent_messages)[-window:]:
        if _overlap(text, _text(message)) >= policy.novelty_max_overlap:
            return True
    return False


def _send_ids(send: Any) -> Sequence[str]:
    if isinstance(send, Mapping):
        direct = send.get("memory_ids")
        if direct:
            return [str(value) for value in direct]
        payload = send.get("payload")
        if isinstance(payload, Mapping) and payload.get("memory_ids"):
            return [str(value) for value in payload["memory_ids"]]
    return ()


def _used_recently(
    memory_id: str, recent_sends: Sequence[Any], *, now: float, policy: PlanPolicy
) -> bool:
    horizon = max(0.0, float(policy.novelty_days)) * 86400.0
    for send in recent_sends:
        sent_at = _number(send, "sent_at") or _number(send, "created_at")
        if sent_at and now - sent_at > horizon:
            continue
        if memory_id in _send_ids(send):
            return True
    return False


def _one_line(text: str) -> str:
    return " ".join(text.split())


def _format(channel: str, fact: str) -> Tuple[str, str]:
    """Return ``(body, subject)`` for ``channel``, capped to the documented length."""

    cap = CHANNEL_CAPS.get(channel, CHANNEL_CAPS["inbox"])
    if channel == "push":
        body = _one_line(fact)
        subject = ""
    elif channel == "email":
        body = f"I wanted to share this with you.\n\n{fact}"
        subject = "A thought for you"
    else:
        body = f"I was thinking of you. {fact}"
        subject = ""
    if len(body) > cap:
        body = body[: cap - 3].rstrip() + "..."
    return body, subject[:SUBJECT_CAP]


def plan(
    decision: Mapping[str, Any],
    memories: Iterable[Any],
    recent_messages: Sequence[Any],
    channel: str,
    *,
    policy: PlanPolicy = DEFAULT_POLICY,
    now: Optional[float] = None,
) -> PlannedMessage:
    """Choose one relic and compose a grounded message, or refuse with a reason.

    ``memories`` may be :class:`lares.memory.Memory` objects or mappings with
    ``id``/``text`` (plus optional ``importance``/``created_at``). Ordering is
    the caller's relevance order; ties prefer higher importance and newer
    relics. ``decision["recent_sends"]`` is a list of send/decision rows that
    may carry ``memory_ids`` directly or under ``payload``.
    """

    channel = channel if channel in CHANNEL_CAPS else "inbox"
    selected = list(decision.get("selected") or [])
    candidates = [memory for memory in memories if _memory_id(memory)]
    if not selected or not candidates:
        return PlannedMessage(format=channel)

    timestamp = time.time() if now is None else float(now)
    candidates.sort(
        key=lambda memory: (
            _number(memory, "importance"),
            _number(memory, "created_at"),
        ),
        reverse=True,
    )

    recent_sends = list(decision.get("recent_sends") or [])
    refusal = ""
    for memory in candidates:
        memory_id = _memory_id(memory)
        fact = _text(memory).strip()
        if not fact:
            continue
        if _used_recently(memory_id, recent_sends, now=timestamp, policy=policy):
            refusal = "used_recently"
            continue
        if _redundant(fact, recent_messages, policy):
            refusal = "redundant"
            continue
        body, subject = _format(channel, fact)
        return PlannedMessage(
            text=body,
            memory_ids=(memory_id,),
            reason_code="sent",
            format=channel,
            subject=subject,
        )
    return PlannedMessage(reason_code="no_send", format=channel, refusal=refusal)
