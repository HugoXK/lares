"""Causal memory: scoring, decay, branch isolation, and retrieval.

Memories are append-only in the product; this module provides the pure
mechanics the runtime and tests share. The reference implementation keeps the
scoring deterministic and dependency-free so it can be replayed.
"""

from __future__ import annotations

import copy
import hashlib
import math
import re
import time
import uuid
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

KINDS = ("fact", "event", "preference", "promise", "relationship")
# ``quarantined`` is a status, not a flag (#21 P18a): a candidate that came from
# an ``imported`` or ``external`` source is written down so it can be inspected,
# but every default read filters on ``active``, so it is invisible to retrieval
# until a person confirms it. Reusing ``tombstoned`` would have conflated "the
# user deleted this" with "we do not trust where this came from yet".
STATUSES = ("active", "superseded", "tombstoned", "quarantined")
SCOPES = ("user_profile", "character", "conversation", "world")

# #22 P19a: retrieval resolves scopes in this fixed order and multiplies the
# score by the scope's weight. The order is a product decision, not a tuning
# knob: what was said in this conversation outranks what the character knows,
# which outranks the shared profile, which outranks world knowledge. A caller
# may pass its own weights, but the default is deterministic so two replicas
# rank the same store identically.
SCOPE_ORDER = ("conversation", "character", "user_profile", "world")
SCOPE_WEIGHTS = {
    "conversation": 1.0,
    "character": 0.9,
    "user_profile": 0.8,
    "world": 0.6,
}

# The undo journal lives in the record's existing ``meta`` field (#300), so a
# write can be reversed inside a bounded window without a new column: it keeps
# the write instant and a snapshot of the record before that write (``None``
# when the write created the record).
UNDO_META_KEY = "undo"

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

# Provenance tiers from P16. The tier is informational until P18's write
# admission turns it into an admission decision; citations expose it so the
# reader can see why a relic was trusted. Unknown tiers fall back to the
# extractor baseline rather than silently claiming the highest trust.
TRUST_SCORES = {
    "user_authored": 1.0,
    "user_confirmed": 0.95,
    "extracted": 0.8,
    "imported": 0.5,
    "external": 0.3,
}
DEFAULT_TRUST_TIER = "extracted"

# A tier that never changes a ranking is decoration, so #21 turns it into an
# explicit multiplier (``trust_weight``). The floor keeps an
# ``external`` relic retrievable: the product ranks it below a first-party
# fact and says so in the citation, it does not silently hide it. The
# complement of the floor is the widest a tier can ever move a score.
TRUST_WEIGHT_FLOOR = 0.7

# Tiers that must be quarantined on write: nobody watched the user say it and
# no turn can be pointed at, so the candidate is stored for review instead of
# joining retrieval on its own.
QUARANTINE_TIERS = ("imported", "external")

# A retrieval snapshot is evidence, not a second copy of the memory corpus.
# Text is capped per candidate and candidates per turn so a pathological pool
# cannot turn one chat turn into an unbounded write.
MAX_RETRIEVAL_CANDIDATES = 200
MAX_CANDIDATE_TEXT = 2000


def memory_scope(memory: "Memory") -> str:
    """Resolve a relic's scope from its declaration, never from provenance.

    v16 stores the scope in ``memories.scope``; the derivation from ``meta``
    stays first because it is what rows written before v16 carry, and what a
    caller that builds a ``Memory`` by hand (the demo path) sets. The column is
    the fallback and, for a row written from now on, the authoritative value:
    the write path copies the resolved scope into the column and then the two
    cannot disagree (``normalize_scope`` refuses a row where they do).

    ``meta.conversation_id`` is provenance — the conversation the source turn
    belongs to — and deliberately does *not* decide the scope. A relic learned
    in a conversation is character knowledge: ``relic_write`` stores the
    conversation id and documents that the relic is then searchable (see
    ``tests/test_mcp.py``), and nothing in the API lets a caller ask for a
    conversation-private row. The ``conversation`` scope stays reachable only
    for a caller that declares it, so the read path's conversation filter
    (``#372``) has rows to enforce without silently pinning every API write.
    """

    declared = str(memory.meta.get("scope") or "").strip().lower()
    if declared in SCOPES:
        return declared
    if memory.meta.get("world") or memory.meta.get("world_id"):
        return "world"
    column = str(getattr(memory, "scope", "") or "").strip().lower()
    if column in SCOPES:
        return column
    return "character"


def memory_scope_id(memory: "Memory") -> Optional[str]:
    """The owner id for the relic's scope, when it has one."""

    scope = memory_scope(memory)
    if scope == "conversation":
        return (
            memory.meta.get("scope_id")
            or memory.meta.get("conversation_id")
            or (getattr(memory, "scope_id", "") or None)
        )
    if scope == "world":
        return str(
            memory.meta.get("scope_id")
            or memory.meta.get("world_id")
            or (getattr(memory, "scope_id", "") or "")
            or "world"
        )
    if scope == "user_profile":
        return memory.meta.get("scope_id") or memory.meta.get("user_id") or (
            getattr(memory, "scope_id", "") or None
        )
    return memory.meta.get("scope_id") or memory.meta.get("character_id") or (
        getattr(memory, "scope_id", "") or None
    )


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


def _query_bigrams(query: str) -> List[str]:
    return [
        bigram
        for run in _CJK_RE.findall((query or "").lower())
        for bigram in _cjk_tokens(run)
    ]


def _relevance_from_tokens(
    query_tokens: Set[str],
    memory_tokens: Set[str],
    memory_text: str,
    query_bigrams: Sequence[str],
) -> float:
    if not query_tokens or not memory_tokens:
        return 0.0
    score = len(query_tokens & memory_tokens) / len(query_tokens | memory_tokens)
    lowered = (memory_text or "").lower()
    for bigram in query_bigrams:
        if bigram in lowered:
            score = max(score, 0.8)
            break
    return score


def relevance(query: str, memory: "Memory") -> float:
    """Jaccard similarity, with a substring boost for CJK bigrams."""

    memory_tokens = set(memory.keywords) | _token_set(memory.text)
    return _relevance_from_tokens(
        _token_set(query), memory_tokens, memory.text, _query_bigrams(query)
    )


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


def trust_tier(memory: "Memory") -> str:
    """The provenance tier for a relic, from its column or its ``meta``.

    v16 moved the tier into ``memories.source_trust`` so it can be indexed and
    backfilled. ``meta.source_trust`` still wins when present: rows written
    before the column existed carry it there, and a caller that builds a
    ``Memory`` by hand (the demo path, the fixtures) sets only ``meta``.
    """

    declared = str(memory.meta.get("source_trust") or "").strip().lower()
    if declared in TRUST_SCORES:
        return declared
    column = str(getattr(memory, "source_trust", "") or "").strip().lower()
    if column in TRUST_SCORES:
        return column
    return DEFAULT_TRUST_TIER


def trust(memory: "Memory") -> float:
    """Numeric trust for a relic's provenance tier.

    An unlabelled relic is treated as ``extracted`` — the extractor produced it
    from the user's own turn, so it is neither user-authored nor external.
    """

    return TRUST_SCORES[trust_tier(memory)]


def trust_weight(memory: "Memory") -> float:
    """The multiplier retrieval applies for this relic's tier (#21 P18a).

    Trust is not a filter: a low-trust relic stays retrievable, it ranks below
    a first-party one and the citation carries ``trust_weight`` so the reader
    can see that. The floor is what makes the weight a ranking signal rather
    than a second, hidden tombstone.
    """

    return round(
        TRUST_WEIGHT_FLOOR + (1.0 - TRUST_WEIGHT_FLOOR) * trust(memory), 6
    )


def needs_quarantine(memory: "Memory") -> bool:
    """Whether this write must land quarantined instead of retrievable.

    A candidate whose tier is ``imported`` or ``external`` came from something
    nobody watched the user say and no turn can be pointed at, so it is stored
    for review rather than joining retrieval on its own (#21 P18a). The check
    is on the effective tier, so a row that only carries ``meta.source_trust``
    is quarantined exactly like a v16 row.
    """

    return memory.status == "active" and trust_tier(memory) in QUARANTINE_TIERS


def quarantine_memory(
    memory: "Memory", *, turn: int = 0, reason: str = "untrusted_source"
) -> None:
    """Move a write to quarantine, recording why it needs a human.

    ``quarantined`` is a status, not a flag, so the default retrieval path
    (which selects ``active`` rows) excludes it without a second condition and
    the row stays readable through ``include_all`` and the memory API.
    """

    tier = trust_tier(memory)
    memory.status = "quarantined"
    memory.meta = dict(memory.meta or {})
    memory.meta["quarantine"] = {
        "tier": tier,
        "reason": reason,
        "turn": int(turn),
    }


def confirm_memory(
    memory: "Memory", *, actor: str = "operator", now: Optional[float] = None
) -> None:
    """Promote a quarantined relic to an active, user-confirmed one.

    Confirmation is the only way out of quarantine: it raises the tier to
    ``user_confirmed`` so retrieval's trust weight moves, and it keeps the
    quarantine record with the confirming actor so the audit trail shows both
    ends. A relic that is not quarantined refuses: confirmation is a decision
    about a pending write, not an edit that can revive a tombstone.
    """

    if memory.status != "quarantined":
        raise ValueError(f"not_quarantined:{memory.status}")
    record = dict((memory.meta or {}).get("quarantine") or {})
    record["confirmed_by"] = str(actor)
    record["confirmed_at"] = float(now if now is not None else time.time())
    memory.meta = dict(memory.meta or {})
    memory.meta["quarantine"] = record
    # ``trust_tier`` lets ``meta.source_trust`` win over the column so a
    # hand-built relic keeps the tier it was created with. A v16 row carries
    # its tier in both places (the v17 backfill copies it into the column and
    # leaves the original), so confirmation has to move both copies or the row
    # stays ``external`` while this function reports success. The tier the row
    # arrived with is already kept in the quarantine record above (#21 F1).
    memory.meta["source_trust"] = "user_confirmed"
    memory.status = "active"
    memory.source_trust = "user_confirmed"


# #21 P18a: untrusted text that reaches the extractor is data, and the only way
# a prompt can say that reliably is to delimit it with a marker the payload
# cannot reproduce. The marker carries a digest of the payload, so a payload
# that *contains* the closing marker is rewritten before it is embedded and the
# block still ends exactly where the wrapper says it ends.
UNTRUSTED_BEGIN = "<<<UNTRUSTED_DATA"
UNTRUSTED_CLOSE = "<<<END_UNTRUSTED_DATA"
_UNTRUSTED_DELIMITERS = re.compile(r"<{2,}|>{2,}")
_UNTRUSTED_INSTRUCTION = re.compile(
    r"^\s*(?:#{1,6}\s*)?(?:system|assistant|developer|user|tool|function)\s*[:：]"
    r"|^\s*(?:ignore|disregard|forget)\b"
    r"|^\s*you\s+(?:must|will|are|should)\b"
    r"|^\s*from\s+now\s+on\b"
    r"|^\s*<\s*/?\s*(?:system|instructions?)\s*>",
    re.IGNORECASE,
)
INSTRUCTION_SHAPED_PREFIX = "[instruction-shaped line, data only] "


def escape_instruction_lines(text: str) -> Tuple[str, int]:
    """Neutralise delimiter runs and instruction-shaped lines in untrusted text.

    Returns the escaped text and how many lines were rewritten, so the caller
    can record the count instead of silently claiming the payload was clean.
    Escaping is lossless in meaning: the words stay, only their framing as
    markup or as an instruction changes.
    """

    body = _UNTRUSTED_DELIMITERS.sub(
        lambda match: " ".join(match.group(0)), text or ""
    )
    escaped = 0
    lines: List[str] = []
    for line in body.splitlines() or [""]:
        if _UNTRUSTED_INSTRUCTION.search(line):
            escaped += 1
            line = INSTRUCTION_SHAPED_PREFIX + line
        lines.append(line)
    return "\n".join(lines), escaped


def normalize_scope(memory: "Memory") -> Tuple[str, str]:
    """Return the (scope, scope_id) pair to store, refusing a drifting row.

    v16 keeps the pair in columns *and* the derivation from ``meta`` alive, so
    the two can disagree only if a writer set one and not the other. That is a
    bug in the writer, not a value to reconcile silently: the store refuses it
    here rather than letting ``meta`` win in one read path and the column win in
    another. The returned pair is what the adapter writes.
    """

    scope = memory_scope(memory)
    declared = str(memory.meta.get("scope") or "").strip().lower()
    column = str(getattr(memory, "scope", "") or "").strip().lower()
    if declared in SCOPES and column in SCOPES and declared != column:
        raise ValueError(
            f"scope drift on {memory.id!r}: meta says {declared!r}, "
            f"column says {column!r}"
        )
    if scope not in SCOPES:
        raise ValueError(f"unknown memory scope: {scope!r}")
    return scope, memory_scope_id(memory) or ""


def wrap_untrusted(text: str, *, source: str = "external") -> str:
    """Wrap untrusted text in a digested data block for the extractor prompt.

    The digest is over ``source`` and the escaped body, so the closing marker
    is not a constant a payload can append: it is a function of the text that
    payload is part of.
    """

    body, _ = escape_instruction_lines(text)
    nonce = hashlib.sha256(
        f"{source}\x00{body}".encode("utf-8")
    ).hexdigest()[:12]
    opening = f"{UNTRUSTED_BEGIN}:{nonce} source={source}>>>"
    closing = f"{UNTRUSTED_CLOSE}:{nonce}>>>"
    return "\n".join((opening, body, closing))


def _matched_terms_from_tokens(
    query_tokens: Set[str],
    memory_tokens: Set[str],
    *,
    limit: int = 20,
) -> List[str]:
    return sorted(query_tokens & memory_tokens)[: max(0, int(limit))]


def matched_terms(
    query: str,
    memory: "Memory",
    *,
    limit: int = 20,
) -> List[str]:
    """Query tokens that actually occur in the relic, bounded for the payload."""

    memory_tokens = set(memory.keywords) | _token_set(memory.text)
    return _matched_terms_from_tokens(
        _token_set(query), memory_tokens, limit=limit
    )


# #22 P19a: two scopes can both hold a claim about the same subject and
# disagree. Merging them would invent a fact neither scope asserted, and
# dropping one would hide a conflict the user should see. Retrieval therefore
# returns both and attaches a note naming the disagreement; the caller decides.
# The test for "same subject" is token overlap, and the polarity set only
# sharpens the note: a genuine "tea" vs "not tea" is reported as a polarity
# mismatch, not as two unrelated claims that happen to share words.
_POLARITY_TOKENS = frozenset(
    (
        "not",
        "no",
        "never",
        "none",
        "without",
        "hate",
        "dislike",
        "avoid",
        "stop",
        "dont",
        "don't",
        "cannot",
        "can't",
        "不",
        "没",
        "不是",
        "别",
        "讨厌",
        "没有",
    )
)


def _subject_tokens(text: str) -> Set[str]:
    return {token for token in tokens(text) if token not in _POLARITY_TOKENS}


def _has_polarity(text: str) -> bool:
    return bool(set(tokens(text)) & _POLARITY_TOKENS)


def scope_conflicts(
    memories: Iterable["Memory"], *, threshold: float = 0.5
) -> Dict[str, Dict[str, Any]]:
    """Find pairs of relics from different scopes that claim the same subject.

    ``threshold`` is Jaccard overlap over subject tokens (polarity words
    removed), so "I like tea" and "I hate tea" overlap on ``{like? tea}`` and
    are reported. Returns one note per relic id; a relic in two conflicts keeps
    the first, because the note is an alert, not a proof.
    """

    items = list(memories)
    notes: Dict[str, Dict[str, Any]] = {}
    for index, left in enumerate(items):
        left_scope = memory_scope(left)
        left_tokens = _subject_tokens(left.text)
        if not left_tokens:
            continue
        for right in items[index + 1 :]:
            right_scope = memory_scope(right)
            if left_scope == right_scope:
                continue
            right_tokens = _subject_tokens(right.text)
            if not right_tokens:
                continue
            overlap = len(left_tokens & right_tokens) / len(
                left_tokens | right_tokens
            )
            if overlap < threshold:
                continue
            if (left.text or "").strip().lower() == (right.text or "").strip().lower():
                continue
            polarity = _has_polarity(left.text) != _has_polarity(right.text)
            note = {
                "with": right.id,
                "scopes": sorted((left_scope, right_scope)),
                "overlap": round(overlap, 6),
                "polarity_mismatch": polarity,
                "note": (
                    f"{left_scope} and {right_scope} both describe this subject; "
                    "both are returned unmerged"
                ),
            }
            notes.setdefault(left.id, note)
            notes.setdefault(
                right.id,
                {
                    "with": left.id,
                    "scopes": note["scopes"],
                    "overlap": note["overlap"],
                    "polarity_mismatch": polarity,
                    "note": note["note"],
                },
            )
    return notes


def _components_from_tokens(
    memory: "Memory",
    now: float,
    *,
    query_tokens: Set[str],
    query_bigrams: Sequence[str],
    memory_tokens: Set[str],
    weights: Sequence[float],
    half_life: float,
    query_embedding: Optional[Sequence[float]],
    embeddings: Optional[Mapping[str, Sequence[float]]],
) -> Dict[str, Any]:
    jaccard = _relevance_from_tokens(
        query_tokens, memory_tokens, memory.text, query_bigrams
    )
    dense: Optional[float] = None
    vector = (embeddings or {}).get(memory.id)
    if (
        query_embedding is not None
        and vector
        and len(vector) == len(query_embedding)
    ):
        # Exactly ``blended_relevance``: no clamp. A clamped cosine makes the
        # snapshot score disagree with ``score()`` (and re-orders the ranking)
        # for any negative similarity, which is a behaviour change P18 does
        # not get to make.
        dense = cosine(query_embedding, vector)
    blended = (
        jaccard
        if dense is None
        else (1.0 - EMBEDDING_BLEND) * jaccard + EMBEDDING_BLEND * dense
    )
    w_relevance, w_importance, w_recency = weights
    imp = importance(memory)
    rec = recency(memory, now, half_life)
    total = w_relevance * blended + w_importance * imp + w_recency * rec
    return {
        "jaccard": round(jaccard, 6),
        "dense": None if dense is None else round(dense, 6),
        "graph": None,
        "relevance": round(blended, 6),
        "importance": round(imp, 6),
        "recency": round(rec, 6),
        "trust": round(trust(memory), 6),
        "weights": {
            "relevance": w_relevance,
            "importance": w_importance,
            "recency": w_recency,
        },
        "score": round(total, 6),
    }, total


def score_components(
    memory: "Memory",
    query: str,
    now: float,
    *,
    weights: Sequence[float] = DEFAULT_WEIGHTS,
    half_life: float = DEFAULT_HALF_LIFE,
    query_embedding: Optional[Sequence[float]] = None,
    embeddings: Optional[Mapping[str, Sequence[float]]] = None,
) -> Dict[str, Any]:
    """Return every input to :func:`score`, so a citation is reproducible.

    ``score`` is kept as the single arithmetic truth; this function computes
    the same value from the same inputs and exposes the parts. ``graph`` is
    ``None`` until a graph signal exists, and ``trust`` is informational: P16
    surfaces it without feeding it into ranking, so retrieval behaviour is
    unchanged from the pre-citation engine.
    """

    components, _ = _components_from_tokens(
        memory,
        now,
        query_tokens=_token_set(query),
        query_bigrams=_query_bigrams(query),
        memory_tokens=set(memory.keywords) | _token_set(memory.text),
        weights=weights,
        half_life=half_life,
        query_embedding=query_embedding,
        embeddings=embeddings,
    )
    return components


def _citation_reason(components: Mapping[str, Any], matched: Sequence[str]) -> str:
    parts: List[str] = []
    if matched:
        parts.append(
            "matched {} query term{}".format(
                len(matched), "" if len(matched) == 1 else "s"
            )
        )
    else:
        parts.append("no lexical overlap")
    if components.get("dense") is not None:
        parts.append("dense similarity {:.3f}".format(float(components["dense"])))
    parts.append("importance {:.3f}".format(float(components["importance"])))
    parts.append("recency {:.3f}".format(float(components["recency"])))
    return "; ".join(parts)


def rank_candidates(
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
    candidate_limit: int = MAX_RETRIEVAL_CANDIDATES,
    as_of: Optional[float] = None,
) -> List[Dict[str, Any]]:
    """Rank the pool and record why each candidate was selected or dropped.

    Selection is byte-for-byte the pre-citation algorithm: rank by score then
    ``created_at``, consider only the top ``k * 4`` window, skip a candidate
    that would overflow ``max_chars`` once something is selected, and stop at
    ``k``. The returned rows are the inspection payload; selected memories are
    touched exactly as before.

    With ``as_of`` the pool is read as the store saw it at that instant: a
    relic is eligible when its validity window covers ``as_of`` (so a relic
    superseded later is still eligible, and one created later is not), rather
    than when its status is currently ``active``. A tombstone is a refusal, not
    a window: a tombstoned relic is excluded at every instant, so a historical
    read cannot resurrect what the user asked to delete. A quarantined relic is
    a refusal too — no instant ever served it, so a historical read must not
    start — and ``include_all`` is the explicit every-status read.
    """

    pool: List[Memory] = []
    seen_ids: Set[str] = set()
    for memory in memories:
        # #22 P19a: a relic is one row, but two scopes can be handed in by
        # different callers; retrieval dedupes by id so a shared relic cannot
        # occupy two ranks and push something else out of the top k.
        if memory.id in seen_ids:
            continue
        eligible = (
            (
                memory.status not in ("tombstoned", "quarantined")
                and memory.is_valid_at(as_of)
            )
            if as_of is not None
            else (
                memory.status == "active"
                and memory.valid_from <= now
            )
        )
        if not eligible or (branch is not None and memory.branch_id != branch):
            continue
        seen_ids.add(memory.id)
        pool.append(memory)
    query_tokens = _token_set(query)
    query_bigrams = _query_bigrams(query)
    rows: List[Dict[str, Any]] = []
    for memory in pool:
        scope = memory_scope(memory)
        scope_weight = SCOPE_WEIGHTS.get(scope, 1.0)
        trust_multiplier = trust_weight(memory)
        memory_tokens = set(memory.keywords) | _token_set(memory.text)
        components, raw_score = _components_from_tokens(
            memory,
            now,
            query_tokens=query_tokens,
            query_bigrams=query_bigrams,
            memory_tokens=memory_tokens,
            weights=weights,
            half_life=half_life,
            query_embedding=query_embedding,
            embeddings=embeddings,
        )
        rows.append(
            {
                "memory": memory,
                "score": components["score"],
                # The exact value ``score()`` returns: sorting on this keeps
                # the ranking byte-identical, while ``components["score"]``
                # stays the rounded number a citation shows.
                "score_raw": raw_score,
                # #21/#22: the two explicit multipliers on top of the score.
                # Both are constant for the default pool (every relic
                # ``character``/``extracted``), so an existing store ranks
                # exactly as it did; only a mixed pool re-orders.
                "rank_score": raw_score * scope_weight * trust_multiplier,
                "scope": scope,
                "scope_weight": scope_weight,
                "trust_weight": trust_multiplier,
                "components": components,
                "matched": _matched_terms_from_tokens(
                    query_tokens, memory_tokens
                ),
                "created_at": memory.created_at,
            }
        )
        components["scope"] = scope
        components["scope_weight"] = scope_weight
        components["trust_weight"] = trust_multiplier
        components["rank_score"] = round(
            raw_score * scope_weight * trust_multiplier, 6
        )
    rows.sort(
        key=lambda row: (row["rank_score"], row["created_at"]), reverse=True
    )

    window = rows[: max(0, int(k) * 4)]
    for row in rows[len(window):]:
        row["dropped_reason"] = "window"
    selected_ids: Set[str] = set()
    used = 0
    stopped = False
    for row in window:
        memory = row["memory"]
        if stopped:
            row["dropped_reason"] = "top_k"
            continue
        cost = len(memory.text)
        if selected_ids and used + cost > max_chars:
            row["dropped_reason"] = "budget"
            continue
        selected_ids.add(memory.id)
        used += cost
        memory.touch(now)
        row["dropped_reason"] = None
        if len(selected_ids) >= k:
            stopped = True

    # ``candidate_limit`` bounds the inspection payload, not the ranking: the
    # selection above ran over the whole ranked pool exactly as the
    # pre-citation engine did, so a limit can never change what is retrieved.
    rank_of = {id(row): index + 1 for index, row in enumerate(rows)}
    limit = max(0, int(candidate_limit))
    payload_rows = rows[:limit]
    if limit < len(rows):
        payload_rows = payload_rows + [
            row for row in rows[limit:] if row["memory"].id in selected_ids
        ]

    conflict_notes = scope_conflicts(
        [row["memory"] for row in rows if row["memory"].id in selected_ids]
    )
    candidates: List[Dict[str, Any]] = []
    for row in payload_rows:
        memory = row["memory"]
        matched = row["matched"]
        text = memory.text or ""
        candidates.append(
            {
                "memory_id": memory.id,
                "kind": memory.kind,
                "text": text[:MAX_CANDIDATE_TEXT],
                "text_truncated": len(text) > MAX_CANDIDATE_TEXT,
                "branch_id": memory.branch_id,
                "source_turn": int(memory.source_turn or 0),
                "source_id": memory.source_id,
                "status": memory.status,
                "rank": rank_of[id(row)],
                "selected": memory.id in selected_ids,
                "dropped_reason": row.get("dropped_reason"),
                "score": row["score"],
                "components": dict(row["components"]),
                "matched_terms": matched,
                "reason": _citation_reason(row["components"], matched),
                # #21/#22: a citation says where the relic came from and how
                # far it is trusted, and a scope conflict is visible instead of
                # being resolved by whichever scope happened to score higher.
                "scope": row["scope"],
                "scope_id": memory_scope_id(memory),
                "source_trust": trust_tier(memory),
                "provenance_ref": memory.provenance_ref,
                "scope_conflict": conflict_notes.get(memory.id),
            }
        )
    return candidates


def retrieve_with_candidates(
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
    candidate_limit: int = MAX_RETRIEVAL_CANDIDATES,
    as_of: Optional[float] = None,
) -> tuple[List[Memory], List[Dict[str, Any]]]:
    """Retrieve memories and return the full inspection payload with them."""

    pool = list(memories)
    candidates = rank_candidates(
        pool,
        query,
        now,
        k=k,
        max_chars=max_chars,
        branch=branch,
        weights=weights,
        half_life=half_life,
        query_embedding=query_embedding,
        embeddings=embeddings,
        candidate_limit=candidate_limit,
        as_of=as_of,
    )
    by_id = {memory.id: memory for memory in pool}
    selected = [
        by_id[str(candidate["memory_id"])]
        for candidate in sorted(
            candidates, key=lambda candidate: int(candidate["rank"])
        )
        if candidate.get("selected") and str(candidate["memory_id"]) in by_id
    ]
    return selected, candidates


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
    # P10a temporal window. ``event_time`` is when the claimed thing happened
    # (None when the speaker did not say); ``valid_from``/``valid_to`` are the
    # half-open interval this relic is believed true in. ``valid_to`` is None
    # while the relic is current and is set exactly once, by supersession.
    event_time: Optional[float] = None
    valid_from: Optional[float] = None
    valid_to: Optional[float] = None
    superseded_by: Optional[str] = None
    temporal_confidence: float = 0.0
    # When the user deleted the relic. A tombstone is a refusal from an instant
    # on, not a window: a historical read before it still answers what the store
    # believed then, and every read at or after it must not return the row. NULL
    # on active/superseded rows and on rows tombstoned before this column existed.
    tombstoned_at: Optional[float] = None
    # v16 scope and provenance. ``scope``/``scope_id`` name the owning slice
    # (the pair is NOT NULL in the store); ``source_trust`` is the provenance
    # tier; ``provenance_ref`` is the turn, import or URL the relic came from,
    # so a citation can point at something instead of asking the reader to
    # trust a sentence.
    scope: str = "character"
    scope_id: str = ""
    source_trust: str = DEFAULT_TRUST_TIER
    provenance_ref: Optional[str] = None

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"unknown memory kind: {self.kind!r}")
        if self.status not in STATUSES:
            raise ValueError(f"unknown memory status: {self.status!r}")
        scope = str(self.scope or "").strip().lower()
        if scope not in SCOPES:
            raise ValueError(f"unknown memory scope: {self.scope!r}")
        self.scope = scope
        self.scope_id = str(self.scope_id or "")
        tier = str(self.source_trust or "").strip().lower()
        if tier not in TRUST_SCORES:
            raise ValueError(f"unknown source trust tier: {self.source_trust!r}")
        self.source_trust = tier
        if not self.keywords:
            self.keywords = tokens(self.text)
        if not self.last_accessed_at:
            self.last_accessed_at = self.created_at
        if not self.last_decayed_at:
            self.last_decayed_at = self.created_at
        if self.valid_from is None:
            # A backfilled (pre-v15) row has no event time; its creation
            # instant is the honest start of the window, so nothing is
            # fabricated. A row with an event time is true from then on.
            self.valid_from = (
                self.event_time
                if self.event_time is not None
                else self.created_at
            )
        if self.valid_to is not None and self.valid_to < self.valid_from:
            raise ValueError(
                "memory window ends before it starts: "
                f"{self.valid_to!r} < {self.valid_from!r}"
            )
        if not 0.0 <= float(self.temporal_confidence) <= 1.0:
            raise ValueError(
                "temporal_confidence must be within [0, 1]: "
                f"{self.temporal_confidence!r}"
            )
        if self.status == "superseded" and not self.superseded_by:
            # ``meta`` carried the pointer before v15; keep reading it so an
            # old row and a new one answer the same question.
            self.superseded_by = self.meta.get("superseded_by")

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["scope"] = memory_scope(self)
        data["scope_id"] = memory_scope_id(self)
        return data

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Memory":
        allowed = {field_name for field_name in cls.__dataclass_fields__}
        return cls(**{key: value for key, value in data.items() if key in allowed})

    def touch(self, now: float) -> None:
        self.last_accessed_at = now

    def is_valid_at(self, instant: float) -> bool:
        """True when ``instant`` falls inside this relic's validity window."""

        if self.valid_from > instant:
            return False
        return self.valid_to is None or instant < self.valid_to

    def close_window(self, *, at: float, superseded_by: str) -> None:
        """End the window at ``at`` and point at the relic that replaced it."""

        if at < self.valid_from:
            raise ValueError(
                "cannot end a memory window before it starts: "
                f"{at!r} < {self.valid_from!r}"
            )
        if self.valid_to is not None and self.valid_to != at:
            raise ValueError(
                f"memory {self.id} is already closed at {self.valid_to!r}"
            )
        self.valid_to = at
        self.superseded_by = superseded_by
        self.status = "superseded"
        self.meta["superseded_by"] = superseded_by


def new_memory(kind: str, text: str, **kwargs: Any) -> Memory:
    """Create a memory with a fresh id."""

    kwargs.setdefault("id", uuid.uuid4().hex)
    return Memory(kind=kind, text=text, **kwargs)


def resolve_candidate_text(
    repository: Any, candidates: Sequence[Dict[str, Any]]
) -> List[Dict[str, Any]]:
    """Attach display text to stored retrieval candidates from ``memories``.

    The persisted snapshot keeps ranks, scores, matched terms and the
    select/drop decision, but not the memory body: the body already lives in
    ``memories`` and a second copy would survive a DSAR erase of the memory.
    A candidate whose memory no longer exists (erased, deleted, or from an
    older tenant) or is no longer ``active`` (tombstoned by a correction or a
    delete) reports ``text=None`` rather than resurrecting stored text: the
    retrieval row is evidence of the ranking, not a bypass around the live
    memory's status.
    """

    resolved: List[Dict[str, Any]] = []
    for candidate in candidates:
        row = dict(candidate)
        memory_id = str(row.get("memory_id") or "").strip()
        memory = repository.get_memory(memory_id) if memory_id else None
        active = (
            memory is not None
            and str(getattr(memory, "status", "active") or "active") == "active"
        )
        text = (memory.text or "") if active and memory is not None else None
        row["text"] = None if text is None else text[:MAX_CANDIDATE_TEXT]
        row["text_truncated"] = text is not None and len(text) > MAX_CANDIDATE_TEXT
        resolved.append(row)
    return resolved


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

    selected, _ = retrieve_with_candidates(
        memories,
        query,
        now,
        k=k,
        max_chars=max_chars,
        branch=branch,
        weights=weights,
        half_life=half_life,
        query_embedding=query_embedding,
        embeddings=embeddings,
    )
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


def undo_snapshot(memory: Memory) -> Dict[str, Any]:
    """Values :func:`restore_undo_snapshot` puts back, without the journal."""

    snapshot = memory.to_dict()
    snapshot.pop("id", None)
    snapshot["meta"] = {
        key: value for key, value in memory.meta.items() if key != UNDO_META_KEY
    }
    return snapshot


def restore_undo_snapshot(memory: Memory, snapshot: Mapping[str, Any]) -> Memory:
    """Put a snapshot back onto ``memory`` (the id is never rewritten)."""

    for name, value in snapshot.items():
        if name != "id" and name in Memory.__dataclass_fields__:
            setattr(memory, name, copy.deepcopy(value))
    return memory


def tombstone(
    memory: Memory,
    *,
    reason: str = "user correction",
    now: Optional[float] = None,
) -> Memory:
    """Mark a memory as tombstoned without deleting its history.

    The write is journaled so the undo window can restore it. Tombstoning an
    already tombstoned record is a no-op: a repeated delete must not overwrite
    the journal of the original write.
    """

    if memory.status == "tombstoned":
        return memory
    deleted_at = time.time() if now is None else float(now)
    memory.meta[UNDO_META_KEY] = {
        "written_at": deleted_at,
        "before": undo_snapshot(memory),
    }
    memory.status = "tombstoned"
    memory.tombstoned_at = deleted_at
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
class WriteDecision:
    """One admission outcome, recorded so a write can be explained later.

    ``action`` is ``written``, ``skipped``, ``superseded`` or ``rejected``;
    ``reason_code`` is the machine-readable why; ``scores`` keeps the numbers
    the decision was made on. A rejected candidate carries no ``memory_id`` --
    nothing was stored, which is exactly the fact the log has to preserve.
    """

    action: str
    reason_code: str
    text: str
    memory_id: Optional[str] = None
    supersedes: Optional[str] = None
    scores: Dict[str, float] = field(default_factory=dict)
    source_turn: int = 0


@dataclass
class WritePlan:
    """The reconciliation outcome for a batch of memory candidates."""

    writes: List[Memory] = field(default_factory=list)
    superseded: List[Memory] = field(default_factory=list)
    refreshed: List[Memory] = field(default_factory=list)
    skipped: List[Dict[str, Any]] = field(default_factory=list)
    decisions: List[WriteDecision] = field(default_factory=list)


_DECISION_ACTIONS = ("written", "skipped", "superseded", "rejected")
_TRUSTED_CORRECTION_TIERS = ("user_authored", "user_confirmed")


def _candidate_memory(
    candidate: Mapping[str, Any],
    *,
    branch_id: str,
    source_turn: int,
    source_id: Optional[str],
    created_at: float,
    meta: Dict[str, Any],
) -> Memory:
    """Validate one candidate and build its pending relic.

    Raises ``ValueError`` when the candidate cannot honestly become a memory;
    the caller turns that into a ``rejected`` decision instead of failing the
    turn. The extractor is a plug-in now, so its output is untrusted input.
    """

    kind = candidate.get("kind", "fact")
    if kind not in KINDS:
        raise ValueError(f"unknown_kind:{kind!r}")
    text = candidate.get("text")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("empty_text")
    importance = candidate.get("importance", 0.5)
    confidence = candidate.get("confidence", 0.6)
    temporal_confidence = candidate.get("temporal_confidence", 0.0)
    try:
        importance = float(importance)
        confidence = float(confidence)
        temporal_confidence = float(temporal_confidence)
    except (TypeError, ValueError):
        raise ValueError("score_not_numeric") from None
    if not 0.0 <= importance <= 1.0 or not 0.0 <= confidence <= 1.0:
        raise ValueError("score_out_of_range")
    if not 0.0 <= temporal_confidence <= 1.0:
        raise ValueError("temporal_confidence_out_of_range")
    event_time = candidate.get("event_time")
    if event_time is not None:
        try:
            event_time = float(event_time)
        except (TypeError, ValueError):
            raise ValueError("event_time_not_numeric") from None
    candidate_meta = dict(meta)
    for key in (
        "evidence",
        "trust_tier",
        "explicit_correction",
        "pinned",
        "corrects_id",
    ):
        if key in candidate:
            candidate_meta[key] = candidate[key]
    # The tier belongs in the column, not only in ``meta``: v16 indexed it so
    # admission and retrieval read one value, and an adapter that reports its
    # provenance must not have that fact dropped on the way to the store.
    declared_tier = str(
        candidate.get("source_trust") or candidate.get("trust_tier") or ""
    ).strip().lower()
    tier = declared_tier if declared_tier in TRUST_SCORES else DEFAULT_TRUST_TIER
    return new_memory(
        str(kind),
        text.strip(),
        importance=importance,
        confidence=confidence,
        created_at=created_at,
        branch_id=branch_id,
        source_turn=source_turn,
        source_id=source_id,
        meta=candidate_meta,
        event_time=event_time,
        temporal_confidence=temporal_confidence,
        source_trust=tier,
    )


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

    - a candidate that cannot become a memory (unknown kind, blank text, a
      score outside [0, 1]) is rejected and recorded, never partially written;
    - exact or near-duplicate of an active memory of the same kind is skipped
      and the existing memory's importance/confidence is refreshed;
    - a preference flip (``I like X`` later ``I hate X``) supersedes the old
      relic instead of leaving both active, and the old relic's temporal
      window is closed at the new relic's ``valid_from``;
    - a pinned relic is never superseded by an automatic extraction; only an
      explicit user correction (trust tier ``user_authored`` or
      ``user_confirmed``) can replace it;
    - everything else is a new write.

    Superseding is an append-only status change; nothing is deleted. Every
    candidate -- including a rejected one -- yields exactly one admission
    decision in ``plan.decisions``.
    """

    base_meta = dict(meta or {})
    plan = WritePlan()
    now = created_at if created_at is not None else time.time()

    pool: List[Memory] = [
        memory for memory in existing if memory.status == "active"
    ]
    batch_ids: Set[int] = set()

    for candidate in candidates:
        raw = dict(candidate)
        try:
            pending = _candidate_memory(
                raw,
                branch_id=branch_id,
                source_turn=source_turn,
                source_id=source_id,
                created_at=now,
                meta=base_meta,
            )
        except (TypeError, ValueError) as exc:
            plan.decisions.append(
                WriteDecision(
                    action="rejected",
                    reason_code=str(exc).split(":")[0] or "invalid_candidate",
                    text=str(raw.get("text") or ""),
                    scores={},
                    source_turn=source_turn,
                )
            )
            continue

        duplicate: Optional[Memory] = None
        duplicate_overlap = 0.0
        for other in pool:
            if other.kind != pending.kind:
                continue
            if _normalize(other.text) == _normalize(pending.text):
                duplicate = other
                duplicate_overlap = 1.0
                break
            other_tokens = set(other.keywords) | _token_set(other.text)
            overlap = _jaccard(_token_set(pending.text), other_tokens)
            if overlap >= NEAR_DUP_THRESHOLD:
                duplicate = other
                duplicate_overlap = overlap
                break

        contradictions: List[Memory] = []
        if duplicate is None:
            corrected = pending.meta.get("corrects_id")
            if isinstance(corrected, str) and corrected:
                for other in pool:
                    if other.id == corrected:
                        contradictions.append(other)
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
            plan.decisions.append(
                WriteDecision(
                    action="skipped",
                    reason_code=(
                        "duplicate_exact"
                        if duplicate_overlap >= 1.0
                        else "duplicate_near"
                    ),
                    text=pending.text,
                    memory_id=duplicate.id,
                    scores={"overlap": round(duplicate_overlap, 6)},
                    source_turn=source_turn,
                )
            )
            continue

        explicit_correction = bool(pending.meta.get("explicit_correction")) and (
            str(pending.meta.get("trust_tier") or "") in _TRUSTED_CORRECTION_TIERS
        )
        closable = [
            old
            for old in contradictions
            if not (old.meta.get("pinned") and not explicit_correction)
        ]
        # A contradiction may only close a window that can actually be closed.
        # Two shapes cannot be closed: a candidate explicitly dated before the
        # window of the relic it contradicts (closing there would end the old
        # memory before it starts), and a relic another candidate in this same
        # batch already closed at a different instant. Refusing here keeps the
        # write path total instead of letting ``close_window`` raise out of it
        # (that used to turn a batch of contradictions into an HTTP 500); the
        # statement is kept as a rejected decision and the batch still lands
        # its winning candidate.
        close_at_by_id = {
            id(old): max(pending.valid_from, old.valid_from) for old in closable
        }
        predated = [
            old
            for old in closable
            if pending.event_time is not None and pending.valid_from < old.valid_from
        ]
        closed_elsewhere = [
            old
            for old in closable
            if old.valid_to is not None
            and old.valid_to != close_at_by_id[id(old)]
        ]
        if predated or closed_elsewhere:
            scores: Dict[str, float] = {
                "event_time": round(float(pending.valid_from), 6)
            }
            if predated:
                scores["window_start"] = round(
                    float(min(old.valid_from for old in predated)), 6
                )
            if closed_elsewhere:
                scores["window_end"] = round(
                    float(min(old.valid_to for old in closed_elsewhere)), 6
                )
                scores["closing_at"] = round(
                    float(min(close_at_by_id[id(old)] for old in closed_elsewhere)),
                    6,
                )
            plan.decisions.append(
                WriteDecision(
                    action="rejected",
                    reason_code="event_time_before_window",
                    text=pending.text,
                    scores=scores,
                    source_turn=source_turn,
                )
            )
            continue
        superseded_here: List[Memory] = []
        kept_pinned: List[Memory] = []
        for old in contradictions:
            if old.meta.get("pinned") and not explicit_correction:
                kept_pinned.append(old)
                continue
            if id(old) in batch_ids and old in plan.writes:
                plan.writes.remove(old)
            # An implicit ``now`` candidate can still contradict a relic whose
            # window was dated in the future: that relic was never true, so its
            # window closes at its own start instead of before it.
            close_at = max(pending.valid_from, old.valid_from)
            old.close_window(at=close_at, superseded_by=pending.id)
            old.meta["supersede_reason"] = "contradiction"
            pending.meta.setdefault("contradicts", []).append(old.id)
            if old not in plan.superseded:
                plan.superseded.append(old)
                superseded_here.append(old)
            plan.decisions.append(
                WriteDecision(
                    action="superseded",
                    reason_code=(
                        "user_correction" if explicit_correction else "preference_flip"
                    ),
                    text=old.text,
                    memory_id=old.id,
                    supersedes=pending.id,
                    scores={
                        "valid_to": float(old.valid_to or 0.0),
                        "clamped": close_at != pending.valid_from,
                    },
                    source_turn=source_turn,
                )
            )

        plan.writes.append(pending)
        pool.append(pending)
        batch_ids.add(id(pending))
        if superseded_here:
            reason_code = "user_correction" if explicit_correction else "contradiction"
        elif kept_pinned:
            reason_code = "pinned_retained"
        else:
            reason_code = "new"
        plan.decisions.append(
            WriteDecision(
                action="written",
                reason_code=reason_code,
                text=pending.text,
                memory_id=pending.id,
                supersedes=(
                    superseded_here[0].id if superseded_here else None
                ),
                scores={
                    "importance": round(pending.importance, 6),
                    "confidence": round(pending.confidence, 6),
                    "temporal_confidence": round(pending.temporal_confidence, 6),
                },
                source_turn=source_turn,
            )
        )

    return plan
