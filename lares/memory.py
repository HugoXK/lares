"""Causal memory: scoring, decay, branch isolation, and retrieval.

Memories are append-only in the product; this module provides the pure
mechanics the runtime and tests share. The reference implementation keeps the
scoring deterministic and dependency-free so it can be replayed.
"""

from __future__ import annotations

import math
import re
import time
import uuid
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set

KINDS = ("fact", "event", "preference", "promise", "relationship")
STATUSES = ("active", "superseded", "tombstoned")

_WORD_RE = re.compile(r"[a-z0-9']+")
_CJK_RE = re.compile(
    "[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uac00-\ud7af]+"
)
_STOP = frozenset(
    "a an and are as at be but by for from had has have he her hers him his i if "
    "in into is it its me my no not of on or our she so than that the their them "
    "then there they this to was we were what when where which who will with you your".split()
)

DEFAULT_WEIGHTS = (0.6, 0.25, 0.15)
DEFAULT_HALF_LIFE = 7 * 24 * 3600
EMBEDDING_BLEND = 0.5


def cosine(left: Sequence[float], right: Sequence[float]) -> float:
    """Cosine similarity of two vectors; ``0.0`` when undefined."""

    if not left or not right or len(left) != len(right):
        return 0.0
    dot = 0.0
    norm_left = 0.0
    norm_right = 0.0
    for a, b in zip(left, right):
        dot += a * b
        norm_left += a * a
        norm_right += b * b
    if norm_left <= 0.0 or norm_right <= 0.0:
        return 0.0
    return max(-1.0, min(1.0, dot / math.sqrt(norm_left * norm_right)))


def _stem(word: str) -> str:
    """A deliberately small stemmer for deterministic keyword matching."""

    for suffix in ("ing", "ed", "es", "s"):
        if len(word) > len(suffix) + 2 and word.endswith(suffix):
            stem = word[: -len(suffix)]
            if len(stem) >= 3:
                return stem
    return word


def _cjk_tokens(run: str) -> List[str]:
    """Deterministic character bigrams for a run of CJK characters."""

    if len(run) == 1:
        return [run]
    return [run[index : index + 2] for index in range(len(run) - 1)]


def tokens(text: str) -> List[str]:
    """Tokenize and lightly stem text for keyword scoring.

    Latin text is tokenized by word and lightly stemmed; CJK text is tokenized
    into character bigrams so relevance works for Chinese, Japanese, and Korean
    without third-party segmenters. The result stays deterministic.
    """

    lowered = (text or "").lower()
    result: List[str] = [
        _stem(word)
        for word in _WORD_RE.findall(lowered)
        if word not in _STOP
    ]
    for run in _CJK_RE.findall(lowered):
        result.extend(_cjk_tokens(run))
    return result


def _token_set(text: str) -> Set[str]:
    return set(tokens(text))


def relevance(query: str, memory: "Memory") -> float:
    """Jaccard similarity, with a substring boost for CJK bigrams."""

    query_tokens = _token_set(query)
    if not query_tokens:
        return 0.0
    memory_tokens = set(memory.keywords) | _token_set(memory.text)
    if not memory_tokens:
        return 0.0
    score = len(query_tokens & memory_tokens) / len(query_tokens | memory_tokens)

    lowered = (memory.text or "").lower()
    for run in _CJK_RE.findall((query or "").lower()):
        for bigram in _cjk_tokens(run):
            if bigram in lowered:
                score = max(score, 0.8)
                break
    return score


def recency(memory: "Memory", now: float, half_life: float = DEFAULT_HALF_LIFE) -> float:
    """Exponential recency in ``[0, 1]``."""

    if half_life <= 0:
        return 0.0
    age = max(0.0, now - memory.last_accessed_at)
    return 0.5 ** (age / half_life)


def importance(memory: "Memory") -> float:
    return max(0.0, min(1.0, memory.importance))


def blended_relevance(
    query: str,
    memory: "Memory",
    *,
    query_embedding: Optional[Sequence[float]] = None,
    embeddings: Optional[Mapping[str, Sequence[float]]] = None,
) -> float:
    """Token relevance, blended with vector similarity when both exist.

    Without embeddings the score is the plain Jaccard relevance, so retrieval
    behaviour is unchanged for callers that do not provide vectors.
    """

    base = relevance(query, memory)
    if query_embedding is None:
        return base
    vector = (embeddings or {}).get(memory.id)
    if not vector or len(vector) != len(query_embedding):
        return base
    return (1.0 - EMBEDDING_BLEND) * base + EMBEDDING_BLEND * cosine(
        query_embedding, vector
    )


def score(
    memory: "Memory",
    query: str,
    now: float,
    *,
    weights: Sequence[float] = DEFAULT_WEIGHTS,
    half_life: float = DEFAULT_HALF_LIFE,
    query_embedding: Optional[Sequence[float]] = None,
    embeddings: Optional[Mapping[str, Sequence[float]]] = None,
) -> float:
    """Hybrid score: relevance + importance + recency (+ vector similarity)."""

    w_relevance, w_importance, w_recency = weights
    return (
        w_relevance
        * blended_relevance(
            query,
            memory,
            query_embedding=query_embedding,
            embeddings=embeddings,
        )
        + w_importance * importance(memory)
        + w_recency * recency(memory, now, half_life)
    )


@dataclass
class Memory:
    """A single memory record."""

    id: str
    kind: str
    text: str
    importance: float = 0.5
    confidence: float = 0.8
    created_at: float = field(default_factory=time.time)
    last_accessed_at: float = 0.0
    last_decayed_at: float = 0.0
    branch_id: str = "main"
    source_turn: int = 0
    source_id: Optional[str] = None
    status: str = "active"
    keywords: List[str] = field(default_factory=list)
    parent_id: Optional[str] = None
    meta: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"unknown memory kind: {self.kind!r}")
        if self.status not in STATUSES:
            raise ValueError(f"unknown memory status: {self.status!r}")
        if not self.keywords:
            self.keywords = tokens(self.text)
        if not self.last_accessed_at:
            self.last_accessed_at = self.created_at
        if not self.last_decayed_at:
            self.last_decayed_at = self.created_at

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Memory":
        allowed = {field_name for field_name in cls.__dataclass_fields__}
        return cls(**{key: value for key, value in data.items() if key in allowed})

    def touch(self, now: float) -> None:
        self.last_accessed_at = now


def new_memory(kind: str, text: str, **kwargs: Any) -> Memory:
    """Create a memory with a fresh id."""

    kwargs.setdefault("id", uuid.uuid4().hex)
    return Memory(kind=kind, text=text, **kwargs)


def retrieve(
    memories: Iterable[Memory],
    query: str,
    now: float,
    *,
    k: int = 8,
    max_chars: int = 2000,
    branch: Optional[str] = None,
    weights: Sequence[float] = DEFAULT_WEIGHTS,
    half_life: float = DEFAULT_HALF_LIFE,
    query_embedding: Optional[Sequence[float]] = None,
    embeddings: Optional[Mapping[str, Sequence[float]]] = None,
) -> List[Memory]:
    """Retrieve a budgeted set of active memories for a query.

    ``max_chars`` models the context budget. Selected memories are touched so
    recency reflects actual use. When ``query_embedding`` and per-memory
    ``embeddings`` are supplied, relevance blends token overlap with vector
    similarity.
    """

    pool = [
        memory
        for memory in memories
        if memory.status == "active"
        and (branch is None or memory.branch_id == branch)
    ]
    ranked = sorted(
        pool,
        key=lambda memory: (
            score(
                memory,
                query,
                now,
                weights=weights,
                half_life=half_life,
                query_embedding=query_embedding,
                embeddings=embeddings,
            ),
            memory.created_at,
        ),
        reverse=True,
    )

    selected: List[Memory] = []
    used = 0
    for memory in ranked[: max(0, k * 4)]:
        cost = len(memory.text)
        if selected and used + cost > max_chars:
            continue
        selected.append(memory)
        used += cost
        memory.touch(now)
        if len(selected) >= k:
            break
    return selected


def decay(
    memory: Memory,
    now: float,
    half_life: float = DEFAULT_HALF_LIFE,
    *,
    floor: float = 0.05,
) -> Memory:
    """Apply time-based decay since the last decay, never below ``floor``.

    Pinned memories (``meta.pinned``) never decay; the keeper has marked them
    as permanent.
    """

    if half_life > 0 and not memory.meta.get("pinned"):
        elapsed = max(0.0, now - memory.last_decayed_at)
        factor = 0.5 ** (elapsed / half_life)
        memory.importance = max(floor, memory.importance * factor)
        memory.last_decayed_at = now
    return memory


def fork(
    memories: Iterable[Memory],
    from_branch: str,
    to_branch: str,
) -> List[Memory]:
    """Copy active memories into a new branch (copy-on-write)."""

    if not from_branch or not to_branch or from_branch == to_branch:
        raise ValueError("fork requires two distinct branch ids")

    clones: List[Memory] = []
    for memory in memories:
        if memory.branch_id != from_branch or memory.status != "active":
            continue
        clones.append(
            Memory(
                id=uuid.uuid4().hex,
                kind=memory.kind,
                text=memory.text,
                importance=memory.importance,
                confidence=memory.confidence,
                created_at=memory.created_at,
                last_accessed_at=memory.last_accessed_at,
                last_decayed_at=memory.last_decayed_at,
                branch_id=to_branch,
                source_turn=memory.source_turn,
                source_id=memory.source_id,
                status="active",
                keywords=list(memory.keywords),
                parent_id=memory.id,
                meta=dict(memory.meta),
            )
        )
    return clones


def rollback(
    memories: Iterable[Memory],
    branch: str,
    to_turn: int,
    *,
    reason: str = "branch rollback",
) -> List[Memory]:
    """Tombstone memories on ``branch`` written after ``to_turn``."""

    changed: List[Memory] = []
    for memory in memories:
        if (
            memory.branch_id == branch
            and memory.status == "active"
            and memory.source_turn > to_turn
        ):
            memory.status = "tombstoned"
            memory.meta["tombstone_reason"] = reason
            changed.append(memory)
    return changed


def tombstone(
    memory: Memory,
    *,
    reason: str = "user correction",
) -> Memory:
    """Mark a memory as tombstoned without deleting its history."""

    memory.status = "tombstoned"
    memory.meta["tombstone_reason"] = reason
    return memory


# ------------------------------------------------------------------ write plan

_NORMALIZE_RE = re.compile(
    r"[^a-z0-9\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uac00-\ud7af]+"
)

# Longest markers first so multi-word and negated forms win over single words.
_POLARITY_NEGATIVE = (
    "don't like",
    "do not like",
    "not like",
    "no longer",
    "can't stand",
    "cannot stand",
    "hate",
    "dislike",
    "不再喜欢",
    "不再爱",
    "不喜欢",
    "不爱",
    "讨厌",
    "不再",
)
_POLARITY_POSITIVE = (
    "like",
    "love",
    "prefer",
    "enjoy",
    "favorite",
    "favourite",
    "喜欢",
    "最爱",
    "爱",
)
_ALL_MARKERS = tuple(
    sorted(_POLARITY_NEGATIVE + _POLARITY_POSITIVE, key=len, reverse=True)
)

NEAR_DUP_THRESHOLD = 0.8


def _normalize(text: str) -> str:
    lowered = (text or "").lower()
    stripped = _NORMALIZE_RE.sub(" ", lowered)
    return " ".join(stripped.split())


def _polarity(text: str) -> Optional[int]:
    """Preference polarity: ``+1`` positive, ``-1`` negative, ``None`` unknown."""

    lowered = (text or "").lower()
    for marker in _POLARITY_NEGATIVE:
        if marker in lowered:
            return -1
    for marker in _POLARITY_POSITIVE:
        if marker in lowered:
            return 1
    return None


def _object_tokens(text: str) -> Set[str]:
    stripped = (text or "").lower()
    for marker in _ALL_MARKERS:
        stripped = stripped.replace(marker, " ")
    return set(tokens(stripped))


def _jaccard(left: Set[str], right: Set[str]) -> float:
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


@dataclass
class WritePlan:
    """The reconciliation outcome for a batch of memory candidates."""

    writes: List[Memory] = field(default_factory=list)
    superseded: List[Memory] = field(default_factory=list)
    refreshed: List[Memory] = field(default_factory=list)
    skipped: List[Dict[str, Any]] = field(default_factory=list)


def plan_writes(
    existing: Iterable[Memory],
    candidates: Iterable[Dict[str, Any]],
    *,
    branch_id: str = "main",
    source_turn: int = 0,
    source_id: Optional[str] = None,
    created_at: Optional[float] = None,
    meta: Optional[Dict[str, Any]] = None,
) -> WritePlan:
    """Decide what to write, dedupe, and supersede on contradiction.

    Deterministic write pipeline per MEMORY.md §3:

    - exact or near-duplicate of an active memory of the same kind is skipped
      and the existing memory's importance/confidence is refreshed;
    - a preference flip (``I like X`` later ``I hate X``) supersedes the old
      relic instead of leaving both active;
    - everything else is a new write.

    Superseding is an append-only status change; nothing is deleted.
    """

    base_meta = dict(meta or {})
    plan = WritePlan()

    pool: List[Memory] = [
        memory for memory in existing if memory.status == "active"
    ]
    batch_ids: Set[int] = set()

    for candidate in candidates:
        pending = new_memory(
            str(candidate.get("kind", "fact")),
            str(candidate.get("text", "")),
            importance=float(candidate.get("importance", 0.5)),
            confidence=float(candidate.get("confidence", 0.6)),
            created_at=created_at if created_at is not None else time.time(),
            branch_id=branch_id,
            source_turn=source_turn,
            source_id=source_id,
            meta=dict(base_meta),
        )

        duplicate: Optional[Memory] = None
        contradictions: List[Memory] = []
        for other in pool:
            if other.kind != pending.kind:
                continue
            if _normalize(other.text) == _normalize(pending.text):
                duplicate = other
                break
            other_tokens = set(other.keywords) | _token_set(other.text)
            if _jaccard(_token_set(pending.text), other_tokens) >= NEAR_DUP_THRESHOLD:
                duplicate = other
                break

        if duplicate is None and pending.kind == "preference":
            polarity = _polarity(pending.text)
            if polarity is not None:
                pending_objects = _object_tokens(pending.text)
                for other in pool:
                    if other.kind != "preference":
                        continue
                    other_polarity = _polarity(other.text)
                    if other_polarity is None or other_polarity == polarity:
                        continue
                    if _object_tokens(other.text) & pending_objects:
                        contradictions.append(other)

        if duplicate is not None:
            duplicate.importance = max(duplicate.importance, pending.importance)
            duplicate.confidence = max(duplicate.confidence, pending.confidence)
            duplicate.meta["dedup_refresh"] = True
            if duplicate not in plan.refreshed:
                plan.refreshed.append(duplicate)
            plan.skipped.append(
                {"text": pending.text, "reason": "duplicate"}
            )
            continue

        for old in contradictions:
            if id(old) in batch_ids and old in plan.writes:
                plan.writes.remove(old)
            old.status = "superseded"
            old.meta["superseded_by"] = pending.id
            old.meta["supersede_reason"] = "contradiction"
            pending.meta.setdefault("contradicts", []).append(old.id)
            if old not in plan.superseded:
                plan.superseded.append(old)

        plan.writes.append(pending)
        pool.append(pending)
        batch_ids.add(id(pending))

    return plan
