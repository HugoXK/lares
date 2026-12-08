"""Deterministic episode segmentation (P12a).

An episode is a run of consecutive turns that belong to one thread. The
boundaries here are computed from three observable signals and one cap, so the
same conversation always yields the same boundaries and a rebuild is
idempotent:

1. a time gap between two turns above a threshold;
2. an explicit transition phrase in a user turn ("by the way", "换个话题");
3. topic drift over a sliding window, measured with the existing ``tokens()``
   tokenizer and plain Jaccard overlap -- no embeddings, no model;
4. a maximum number of turns per episode.

Nothing in this module produces summary text: an episode is a range, a reason,
and links to the relics written inside it.
"""

from __future__ import annotations

import hashlib
import os
from collections.abc import Mapping
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from .memory import tokens

DEFAULT_GAP_SECONDS = 6 * 3600.0
DEFAULT_MAX_TURNS = 40
DRIFT_WINDOW = 6
DRIFT_MIN_TURNS = 3
DRIFT_THRESHOLD = 0.05

TRANSITION_PHRASES = (
    "by the way",
    "anyway",
    "speaking of",
    "on another note",
    "changing the subject",
    "different topic",
    "another thing",
    "换个话题",
    "换一个话题",
    "另外",
    "顺便",
    "对了",
    "说回",
)


def episodes_enabled(environ: Optional[dict] = None) -> bool:
    """Episode storage is on unless ``LARES_EPISODES`` is explicitly off."""

    raw = (environ if environ is not None else os.environ).get("LARES_EPISODES")
    if raw is None:
        return True
    return str(raw).strip().lower() not in ("0", "false", "off", "no", "")


def episode_id(
    conversation_id: str, ordinal: int, *, tenant_id: str = "default"
) -> str:
    """A stable id, so rebuilding the same range reuses the same row.

    The tenant is part of the digest: two tenants may reuse a conversation id,
    and their episode rows must not collide on the primary key.
    """

    seed = f"{tenant_id}:{conversation_id}:{int(ordinal)}"
    digest = hashlib.sha1(seed.encode("utf-8"))
    return "ep_" + digest.hexdigest()[:20]


def _content_tokens(text: str) -> set:
    return set(tokens(text or ""))


def _has_transition(text: str) -> bool:
    lowered = (text or "").lower()
    return any(phrase in lowered for phrase in TRANSITION_PHRASES)


def _drifted(window: Sequence[set], current: set) -> bool:
    """True when ``current`` barely overlaps the last ``DRIFT_WINDOW`` turns."""

    if len(window) < DRIFT_MIN_TURNS or not current:
        return False
    recent = set()
    for tokens_set in window[-DRIFT_WINDOW:]:
        recent |= tokens_set
    if not recent:
        return False
    overlap = len(recent & current) / len(recent | current)
    return overlap < DRIFT_THRESHOLD


def segment_turns(
    turns: Iterable[Dict[str, Any]],
    *,
    gap_seconds: float = DEFAULT_GAP_SECONDS,
    max_turns: int = DEFAULT_MAX_TURNS,
) -> List[Dict[str, Any]]:
    """Split a conversation into episode ranges.

    ``turns`` is the message stream in order, each item carrying ``turn``,
    ``role``, ``text`` and ``created_at``. The returned rows describe ranges:
    ``ordinal``, ``turn_start``, ``turn_end``, ``started_at``, ``ended_at``
    and the ``boundary_reason`` that *started* the range.
    """

    ordered = list(turns)
    if not ordered:
        return []
    if max_turns < 1:
        raise ValueError("max_turns must be >= 1")

    episodes: List[Dict[str, Any]] = []
    current: Optional[Dict[str, Any]] = None
    window: List[set] = []
    previous_at: Optional[float] = None
    previous_turn = -1

    for item in ordered:
        turn = int(item.get("turn", 0))
        text = str(item.get("text") or "")
        created_at = float(item.get("created_at") or 0.0)
        role = str(item.get("role") or "user")

        reason = None
        if current is None:
            reason = "conversation_start"
        elif turn == previous_turn:
            reason = None
        elif previous_at is not None and created_at - previous_at >= gap_seconds:
            reason = "time_gap"
        elif role == "user" and _has_transition(text):
            reason = "topic_shift"
        elif role == "user" and _drifted(window, _content_tokens(text)):
            reason = "topic_shift"
        elif turn - current["turn_start"] + 1 > max_turns:
            reason = "max_turns"

        if reason is not None or current is None:
            if current is not None:
                current["ended_at"] = previous_at if previous_at is not None else created_at
                episodes.append(current)
                window = []
            current = {
                "ordinal": len(episodes),
                "turn_start": turn,
                "turn_end": turn,
                "started_at": created_at,
                "ended_at": created_at,
                "boundary_reason": reason or "conversation_start",
            }
        else:
            current["turn_end"] = max(current["turn_end"], turn)
            current["ended_at"] = created_at

        if role == "user":
            window.append(_content_tokens(text))
            window = window[-DRIFT_WINDOW:]
        previous_at = created_at
        previous_turn = turn

    if current is not None:
        episodes.append(current)
    return episodes


def build_episode_rows(
    conversation_id: str,
    turns: Iterable[Dict[str, Any]],
    *,
    tenant_id: str = "default",
    character_id: Optional[str] = None,
    branch_id: str = "main",
    gap_seconds: float = DEFAULT_GAP_SECONDS,
    max_turns: int = DEFAULT_MAX_TURNS,
) -> List[Dict[str, Any]]:
    """Segmentation rows ready for ``Repository.save_episode``."""

    items = list(turns)
    ranges = segment_turns(items, gap_seconds=gap_seconds, max_turns=max_turns)
    rows: List[Dict[str, Any]] = []
    turn_count = len(items)
    for item in ranges:
        rows.append(
            {
                "id": episode_id(
                    conversation_id, int(item["ordinal"]), tenant_id=tenant_id
                ),
                "tenant_id": tenant_id,
                "conversation_id": conversation_id,
                "character_id": character_id,
                "branch_id": branch_id,
                "ordinal": int(item["ordinal"]),
                "started_at": float(item["started_at"]),
                "ended_at": float(item["ended_at"]),
                "turn_start": int(item["turn_start"]),
                "turn_end": int(item["turn_end"]),
                "boundary_reason": str(item["boundary_reason"]),
                "meta": {"turn_count": int(item["turn_end"] - item["turn_start"] + 1),
                         "total_turns": turn_count},
            }
        )
    return rows


def episode_for_turn(
    episodes: Sequence[Dict[str, Any]], turn: int
) -> Optional[Dict[str, Any]]:
    """The episode whose turn range contains ``turn``, if any."""

    for episode in episodes:
        if int(episode["turn_start"]) <= turn <= int(episode["turn_end"]):
            return episode
    return None


SUMMARY_MAX_TOKENS = 60


def _relic_fields(relic: Any) -> Tuple[str, str, str, int]:
    """``(id, status, text, source_turn)`` for a Memory or a plain mapping."""

    if isinstance(relic, Mapping):
        return (
            str(relic.get("id") or ""),
            str(relic.get("status") or "active"),
            str(relic.get("text") or ""),
            int(relic.get("source_turn") or 0),
        )
    return (
        str(getattr(relic, "id", "") or ""),
        str(getattr(relic, "status", "active") or "active"),
        str(getattr(relic, "text", "") or ""),
        int(getattr(relic, "source_turn", 0) or 0),
    )


def episode_summary_hash(relics: Iterable[Any]) -> str:
    """Digest of the linked relics a summary was built from.

    The status and the text are in the digest on purpose: correcting a relic
    supersedes the old row in place, so the recorded hash stops matching the
    live set and the summary can be recognised as stale without a second table
    or a reverse index.
    """

    lines = []
    for relic in sorted(relics, key=lambda item: _relic_fields(item)[0]):
        relic_id, status, text, _ = _relic_fields(relic)
        lines.append(f"{relic_id}|{status}|{text}")
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()


def _cited_line(turn: int, text: str) -> str:
    return f"[turn {int(turn)}] {text}".rstrip()


def summarize_episode(
    episode: Dict[str, Any],
    relics: Iterable[Any],
    *,
    max_tokens: int = SUMMARY_MAX_TOKENS,
) -> Dict[str, Any]:
    """Extractive summary of one episode: every line quotes a linked relic.

    Nothing here is generated or paraphrased, so no summary sentence can claim
    something no source turn says: a line is ``[turn N]`` plus the relic body.
    Lines are added in turn order until the token budget is spent; when the
    first line alone does not fit it is shortened, and no later line is cut.
    """

    if max_tokens < 1:
        raise ValueError("max_tokens must be >= 1")
    ordered = sorted(
        (relic for relic in relics if _relic_fields(relic)[2].strip()),
        key=lambda item: (_relic_fields(item)[3], _relic_fields(item)[0]),
    )
    lines: List[str] = []
    turns: List[int] = []
    relic_ids: List[str] = []
    budget_left = int(max_tokens)
    for relic in ordered:
        relic_id, _, text, turn = _relic_fields(relic)
        body = " ".join(str(text).split())
        line = _cited_line(turn, body)
        if len(tokens(line)) > budget_left:
            if lines:
                break
            words = body.split()
            while words and len(tokens(_cited_line(turn, " ".join(words)))) > budget_left:
                words.pop()
            if not words:
                continue
            line = _cited_line(turn, " ".join(words))
        lines.append(line)
        turns.append(int(turn))
        relic_ids.append(relic_id)
        budget_left -= len(tokens(line))
        if budget_left <= 0:
            break
    return {
        "text": "\n".join(lines),
        "turns": turns,
        "relic_ids": relic_ids,
        "content_hash": episode_summary_hash(relics),
        "token_count": int(max_tokens) - budget_left,
    }


def episode_summary_stale(
    episode: Dict[str, Any], relics: Iterable[Any]
) -> bool:
    """True when the stored summary no longer matches its source relics.

    A missing summary is not stale -- it has not been written yet. A summary
    whose digest differs from the live linked relics is: the caller should
    rebuild before serving it.
    """

    meta = episode.get("meta") if isinstance(episode, Mapping) else None
    summary = meta.get("summary") if isinstance(meta, Mapping) else None
    if not isinstance(summary, Mapping):
        return False
    return str(summary.get("content_hash") or "") != episode_summary_hash(relics)
