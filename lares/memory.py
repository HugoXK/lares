"""Causal memory: scoring, decay, branch isolation, and retrieval.

Memories are append-only in the product; this module provides the pure
mechanics the runtime and tests share. The reference implementation keeps the
scoring deterministic and dependency-free so it can be replayed.
"""

from __future__ import annotations

import copy
import json
import math
import os
import re
import time
import uuid
from dataclasses import asdict, dataclass, field
from typing import (
    Any,
    Dict,
    Iterable,
    List,
    Mapping,
    Optional,
    Sequence,
    Set,
    Tuple,
)

KINDS = ("fact", "event", "preference", "promise", "relationship")
# ``quarantined`` is a status, not a hidden flag (#21 21b): a candidate from an
# ``imported`` or ``external`` source is written down so it can be inspected,
# but every default read selects ``active``, so it never reaches retrieval
# until a person releases it. Reusing ``tombstoned`` would have conflated "the
# user deleted this" with "nobody watched the user say it yet".
STATUSES = ("active", "superseded", "tombstoned", "quarantined")
SCOPES = ("user_profile", "character", "conversation", "world")

# Retrieval resolves scopes in this fixed order (#22 P19a). The order is a
# product decision, not a tuning knob: what was said in this conversation
# outranks what the character knows, which outranks the shared profile, which
# outranks world knowledge. A caller may pass its own weights to
# ``rank_candidates``; the default is deterministic so two replicas rank the
# same store identically.
SCOPE_ORDER = ("conversation", "character", "user_profile", "world")
SCOPE_WEIGHTS = {
    "conversation": 1.0,
    "character": 1.0,
    "user_profile": 0.8,
    "world": 0.6,
}

# The operator knob for the order (#618), read once at construction: a weight
# that could change mid-request would make the reported ranking unreproducible.
SCOPE_WEIGHTS_ENV = "LARES_SCOPE_WEIGHTS"
SOURCE_ENV = SCOPE_WEIGHTS_ENV


def resolve_scope_weights(
    override: Optional[Mapping[str, float]] = None,
    source: Optional[str] = None,
) -> Dict[str, float]:
    """``SCOPE_WEIGHTS`` overlaid by an operator mapping, validated here rather
    than at ranking time so a typo refuses to start instead of quietly ranking
    with the defaults.

    ``source`` names the mapping in the error text: the same validation guards
    an environment read, an ``App(scope_weights=...)`` argument and a direct
    ``rank_candidates`` call, and an operator log should say which one was
    wrong.
    """

    weights = dict(SCOPE_WEIGHTS)
    if override is None:
        source = SOURCE_ENV
        text = os.environ.get(SOURCE_ENV)
        if not text or not text.strip():
            return weights
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(
                "%s is not valid JSON: %s" % (SOURCE_ENV, exc.msg)
            ) from exc
        if not isinstance(parsed, dict):
            raise ValueError(
                "%s must be a JSON object of scope -> weight" % SOURCE_ENV
            )
        override = parsed
    if source is None:
        source = "scope weights"
    if not isinstance(override, Mapping):
        raise ValueError("scope weights must be a mapping of scope -> weight")
    for name, weight in override.items():
        if name not in SCOPES:
            raise ValueError(
                "unknown scope %r in %s (known: %s)"
                % (name, source, ", ".join(SCOPES))
            )
        if isinstance(weight, bool) or not isinstance(weight, (int, float)):
            raise ValueError("weight for scope %r must be a number" % name)
        if not 0 < float(weight) <= 1:
            raise ValueError(
                "weight for scope %r in %s must satisfy 0 < w <= 1, got %r"
                % (name, source, weight)
            )
        weights[name] = float(weight)
    return weights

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

# Tiers that must be quarantined on write: nobody watched the user say it and
# no first-party turn can vouch for it, so the candidate is stored for review
# instead of joining retrieval on its own.
QUARANTINE_TIERS = ("imported", "external")

# A retrieval snapshot is evidence, not a second copy of the memory corpus.
# Text is capped per candidate and candidates per turn so a pathological pool
# cannot turn one chat turn into an unbounded write.
MAX_RETRIEVAL_CANDIDATES = 200
MAX_CANDIDATE_TEXT = 2000


def memory_scope(memory: "Memory") -> str:
    """Resolve a relic's scope from its explicit tag or its provenance.

    Scope is derived, not a new column: a relic imported with
    ``meta["scope"]`` keeps that scope, conversation-owned relics are
    ``conversation``, explicit world relics are ``world``, and everything else
    belongs to the character. This keeps existing rows readable without a
    migration and makes the bulk filters honest about what they select.
    """

    declared = str(memory.meta.get("scope") or "").strip().lower()
    if declared in SCOPES:
        return declared
    if memory.meta.get("conversation_id"):
        return "conversation"
    if memory.meta.get("world") or memory.meta.get("world_id"):
        return "world"
    return "character"


def memory_scope_id(memory: "Memory") -> Optional[str]:
    """The owner id for the relic's scope, when it has one."""

    scope = memory_scope(memory)
    if scope == "conversation":
        return (
            memory.meta.get("scope_id")
            or memory.meta.get("conversation_id")
        )
    if scope == "world":
        return str(memory.meta.get("scope_id") or memory.meta.get("world_id") or "world")
    if scope == "user_profile":
        return memory.meta.get("scope_id") or memory.meta.get("user_id")
    return memory.meta.get("scope_id") or memory.meta.get("character_id")


# #464: the key a writer uses to say "these relics are about the same thing".
# Retrieval cannot infer that from text — "likes jazz" and "likes jazz, hates
# clubs" share almost every word and do not disagree — so the subject is
# declared, never guessed. A relic without this key never conflicts.
SUBJECT_META_KEY = "about"


def _conflict_display(memory: "Memory") -> str:
    return " ".join(str(memory.text or "").split())


def _conflict_text(memory: "Memory") -> str:
    return _conflict_display(memory).casefold()


def memory_conflicts(memories: Iterable["Memory"]) -> List[str]:
    """Notes for relics that disagree about one declared subject.

    A conflict needs three things at once: two relics declare the same
    non-empty ``meta["about"]``, they resolve to different scopes, and their
    normalised text differs. Same text is agreement, not a conflict; a relic
    with no ``about`` is never compared, because nothing says what it is about.

    Each note names both scopes and both values, so a reader sees the
    disagreement rather than a winner. Pairs are emitted in ``SCOPE_ORDER``,
    then by text, so two replicas over the same store produce the same notes.
    Agreement never launders a disagreement: with three relics on one subject,
    the disagreeing pair is still reported even though one text matches another.
    """

    groups: Dict[str, List["Memory"]] = {}
    for memory in memories:
        about = str(memory.meta.get(SUBJECT_META_KEY) or "").strip().casefold()
        if about:
            groups.setdefault(about, []).append(memory)

    notes: List[str] = []
    for about in sorted(groups):
        rows = [
            memory
            for memory in groups[about]
            if memory_scope(memory) in SCOPE_ORDER and _conflict_text(memory)
        ]
        if len({_conflict_text(memory) for memory in rows}) < 2:
            continue
        rows.sort(
            key=lambda memory: (
                SCOPE_ORDER.index(memory_scope(memory)),
                _conflict_text(memory),
            )
        )
        for index, left in enumerate(rows):
            for right in rows[index + 1 :]:
                if memory_scope(left) == memory_scope(right):
                    continue
                if _conflict_text(left) == _conflict_text(right):
                    continue
                note = "conflict: %s says %s, %s says %s" % (
                    memory_scope(left),
                    _conflict_display(left),
                    memory_scope(right),
                    _conflict_display(right),
                )
                if note not in notes:
                    notes.append(note)
    return notes


def memory_trust_tier(memory: "Memory") -> str:
    """The trust tier a relic carries: one derivation for every reader.

    ``meta`` is the input; the frozen v19 column is the answer this code gave
    when the row was admitted, so a later edit to ``meta`` cannot rewrite the
    history of a relic that was written under the old declaration.

    ``meta["source_trust"]`` is the frozen answer and wins, and
    ``meta["trust_tier"]`` is what an extractor adapter declares on a candidate
    before the write is admitted, so admission reads it here and writes
    ``source_trust`` once. The ``source_trust`` *column* is the fallback: it is
    the same value frozen onto the row, and a row whose declaration is gone
    (migrated before v19, meta rewritten, column-only fixture) still answers
    with the tier it was written under instead of silently reading as
    ``extracted`` and becoming retrievable (#447 review F1). Reading the column
    here is what keeps the column, the ranker and the quarantine decision from
    disagreeing; ``Memory.source_trust`` is a dataclass field so
    ``Memory.from_dict`` keeps it when a row is read back.
    """

    for key in ("source_trust", "trust_tier"):
        tier = str(memory.meta.get(key) or "").strip().lower()
        if tier in TRUST_SCORES:
            return tier
    frozen = str(getattr(memory, "source_trust", "") or "").strip().lower()
    if frozen in TRUST_SCORES:
        return frozen
    return DEFAULT_TRUST_TIER


def admit_write(memory: "Memory", *, source_turn: int = 0) -> "Memory":
    """Freeze a write's provenance tier and quarantine untrusted sources.

    The tier is resolved once, from what the extractor declared, and written to
    ``meta["source_trust"]`` before the row is saved: the repository freezes
    that same key into ``memories.source_trust`` and retrieval applies it as
    ``trust_factor``, so the column, the ranker, and the admission decision
    cannot disagree. A candidate that declares ``imported`` or ``external`` was
    not watched by the user and no first-party turn can vouch for it, so it is
    stored ``quarantined`` rather than joining retrieval; releasing it is an
    explicit act (``Memory.release``). The turn the write came with is kept as
    evidence of where it was read from; quarantine never rewrites provenance.
    """

    tier = memory_trust_tier(memory)
    memory.meta = dict(memory.meta or {})
    memory.meta["source_trust"] = tier
    # Only an active write is quarantined. A superseded or tombstoned write is
    # already out of retrieval for a stronger reason -- the user moved on or
    # deleted it -- so re-quarantining it would overwrite that reason with a
    # "pending" one and lose what actually happened.
    if memory.status == "active" and tier in QUARANTINE_TIERS:
        memory.status = "quarantined"
        memory.meta["quarantine"] = {
            "tier": tier,
            "reason": "untrusted_source",
            "turn": int(source_turn),
        }
    return memory
def resolve_scopes(scopes: Iterable[str]) -> Tuple[str, ...]:
    """Put the scopes a caller asked for into ``SCOPE_ORDER``, without repeats.

    Two callers can hand in overlapping scope lists for one turn (the runtime
    asks for the conversation's and the character's), so resolution is a set
    operation with a fixed order rather than the union of whatever arrived: a
    relic reachable through two scopes must rank once. An unknown scope is a
    caller bug, not a silent no-op - a typo would otherwise widen or narrow
    recall without anybody noticing.
    """

    wanted = {str(scope).strip() for scope in scopes}
    unknown = sorted(wanted - set(SCOPES))
    if unknown:
        raise ValueError(f"unknown_scope:{','.join(unknown)}")
    return tuple(scope for scope in SCOPE_ORDER if scope in wanted)


def shared_scope_ids(shares: Iterable[Mapping[str, Any]]) -> frozenset:
    """The relic ids a set of share rows makes readable right now.

    The rows are whatever ``list_shares`` returned for one grantee; this is the
    half that decides *which* of them still count. A revoked grant keeps its row
    (ADR 0011) but stops granting, so the filter is ``revoked_at is None`` and
    nothing else - the tenant, grantee kind and grantee id were already the
    query's business, and repeating those checks here would let the two drift.
    """

    return frozenset(
        str(row["memory_id"])
        for row in shares
        if row.get("memory_id") and row.get("revoked_at") is None
    )


def visible_in_scope(
    memory: "Memory",
    *,
    character_id: Optional[str] = None,
    conversation_id: Optional[str] = None,
    user_id: Optional[str] = None,
    scopes: Optional[Iterable[str]] = None,
    shared_ids: Optional[Iterable[str]] = None,
) -> bool:
    """Whether a relic may take part in a read by this character in this turn.

    The rule is the scope, never the provenance: a ``character`` relic belongs to
    the character it was learned by, a ``conversation`` relic to the one
    conversation it was said in, a ``user_profile`` relic to the person it is
    about (so it follows them across characters), and a ``world`` relic to
    everybody. A relic whose owner the caller did not name is not visible - an
    absent id means "unknown", not "all".

    ``scopes`` narrows the read to the listed scopes: a conversation-scoped turn
    that wants only what was said here passes ``("conversation",)`` and does not
    get world knowledge mixed in. The owner rule still applies inside each of
    them, so narrowing never widens.

    ``shared_ids`` is the set of relics a live share names this character on
    (``shared_scope_ids``). It only ever *admits* a ``user_profile`` relic the
    character was granted; it cannot widen any other scope, and an id-less read
    stays unable to use a grant because ``character_id`` is what the grant names.
    """

    scope = memory_scope(memory)
    owner = memory_scope_id(memory)
    if scopes is not None and scope not in resolve_scopes(scopes):
        return False
    if scope == "world":
        return True
    if not owner:
        return False
    if scope == "user_profile":
        if bool(user_id) and owner == user_id:
            return True
        return bool(character_id) and memory.id in (
            frozenset(shared_ids) if shared_ids is not None else frozenset()
        )
    if scope == "conversation":
        return bool(conversation_id) and owner == conversation_id
    return bool(character_id) and owner == character_id


def filter_visible(
    memories: Iterable["Memory"],
    **scope: Any,
) -> List["Memory"]:
    """``visible_in_scope`` as a filter, keeping the caller's order.

    ``scope`` is passed through untouched, so a caller that gained a new
    narrowing argument (``shared_ids``) does not have to teach this function
    about it.
    """

    return [memory for memory in memories if visible_in_scope(memory, **scope)]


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
    """Hybrid score: relevance + importance + recency, times the trust factor.

    This is a thin wrapper over the same arithmetic the retrieval snapshot
    publishes (``_components_from_tokens``): one implementation, so ``score()``
    and a citation row can never disagree about what a relic was worth.
    """

    _, total = _components_from_tokens(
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
    return total


def trust(memory: "Memory") -> float:
    """Numeric trust for a relic's provenance tier.

    ``meta.source_trust`` is written by the admission path (P18). Until then an
    unlabelled relic is treated as ``extracted`` — the extractor produced it
    from the user's own turn, so it is neither user-authored nor external.
    """

    return TRUST_SCORES[memory_trust_tier(memory)]


def trust_factor(memory: "Memory") -> float:
    """The multiplier retrieval applies for this relic's provenance tier.

    The extractor baseline is the unit: an ``extracted`` relic scores exactly
    as it did before P18, an ``imported`` card keeps ``0.5/0.8 = 0.625`` of its
    score and an ``external`` one ``0.3/0.8 = 0.375``. The cap at ``1.0`` means
    a confirmed or user-authored relic can never inflate its score above the
    baseline: trust is a ranking penalty for unverified provenance, not a
    second way to boost what the user already said.
    """

    return min(1.0, trust(memory) / TRUST_SCORES[DEFAULT_TRUST_TIER])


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
    # #21 21b: the provenance tier is one explicit multiplier on the same total
    # ``score()`` returns, applied exactly here -- the shared path behind both
    # ``score()`` and the ranked snapshot -- so the citation cannot disagree
    # with the function and the factor is never applied twice.
    factor = trust_factor(memory)
    total = (
        w_relevance * blended + w_importance * imp + w_recency * rec
    ) * factor
    return {
        "jaccard": round(jaccard, 6),
        "dense": None if dense is None else round(dense, 6),
        "graph": None,
        "relevance": round(blended, 6),
        "importance": round(imp, 6),
        "recency": round(rec, 6),
        "trust": round(trust(memory), 6),
        "trust_factor": round(factor, 6),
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
    ``None`` until a graph signal exists. ``trust`` is the tier's numeric
    score and ``trust_factor`` is the multiplier actually applied to the
    total (#21 21b), so a citation can reproduce the number without guessing
    which tier was used.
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


# P15a-1: Okapi BM25 and reciprocal-rank fusion. The constants are part of the
# receipt: a stored citation names the fusion it was ranked under, so a later
# tuning change is visible instead of silently rewriting history.
BM25_K1 = 1.2
BM25_B = 0.75
# P15a-2 (#624): a reranker scores only the fused head, bounded by count and
# wall-clock. Off by default: an LLM reranker is the operator's choice, and a
# deterministic baseline must not change the reference arithmetic unless asked.
RERANK_ENV = "LARES_RERANK"
RERANK_OFF = "off"
RERANK_LEXICAL = "lexical"
RERANK_VERSION = 1
RERANK_TOP_N = 20
RERANK_TIMEOUT = 0.25

# P15a-3 (#624): maximal marginal relevance reorders the head so the prompt is
# not five paraphrases of one fact. ``lambda=1`` is pure relevance (a no-op),
# ``lambda=0`` is pure diversity. Off by default; the operator opts in.
MMR_ENV = "LARES_MMR_LAMBDA"
MMR_VERSION = 1
MMR_TOP_N = 32

# P13d (#882): the lexical leg can come from the repository's own FTS5/tsvector
# index behind BM25. ``python`` keeps the reference tokenizer and scoring as the
# default; ``fts`` supplies the backend's lexical ranking to RRF.
LEXICAL_BACKEND_ENV = "LARES_LEXICAL_BACKEND"
LEXICAL_PYTHON = "python"
LEXICAL_FTS = "fts"

RRF_K = 60
# ``quality`` carries the non-lexical signals (importance, recency, trust and
# scope); lexical and dense carry the two relevance views. Weighting quality
# lower keeps RRF from counting the same overlap twice, because the legacy
# composite already folds relevance in through Jaccard.
FUSION_WEIGHTS = {"quality": 0.3, "lexical": 1.0, "dense": 1.0}
FUSION_VERSION = "rrf-1"


def bm25_scores(
    documents: Mapping[str, Sequence[str]],
    query_tokens: Iterable[str],
    *,
    k1: float = BM25_K1,
    b: float = BM25_B,
) -> Dict[str, float]:
    """Okapi BM25 over the turn's own pool.

    Document frequencies come from the pool this reader may see, so idf never
    counts another tenant's relics. A token in no document scores zero; the
    caller ranks only positive rows, so no spurious lexical rank is created.
    """

    terms = {token for token in query_tokens if token}
    if not terms or not documents:
        return {memory_id: 0.0 for memory_id in documents}
    total = len(documents)
    lengths = {memory_id: len(doc) for memory_id, doc in documents.items()}
    average = (sum(lengths.values()) / total) if total else 0.0
    if average <= 0:
        return {memory_id: 0.0 for memory_id in documents}
    frequency: Dict[str, int] = {term: 0 for term in terms}
    for doc in documents.values():
        seen = set(doc)
        for term in terms:
            if term in seen:
                frequency[term] += 1
    idf = {
        term: math.log(1.0 + (total - frequency[term] + 0.5) / (frequency[term] + 0.5))
        for term in terms
    }
    scores: Dict[str, float] = {}
    for memory_id, doc in documents.items():
        length = lengths[memory_id]
        norm = k1 * (1.0 - b + b * (length / average))
        score = 0.0
        for term in terms:
            tf = doc.count(term)
            if not tf:
                continue
            score += idf[term] * (tf * (k1 + 1.0)) / (tf + norm)
        scores[memory_id] = score
    return scores


def _fuse_rankings(
    rows: List[Dict[str, Any]],
    *,
    rrf_k: int,
    weights: Mapping[str, float],
) -> None:
    """Reciprocal-rank fusion with deterministic tie-breaks.

    ``quality`` (importance/recency/trust/scope), ``lexical`` (BM25) and
    ``dense`` (cosine) have different scales, so RRF combines positions rather
    than raw scores. Every sort falls through to ``created_at``, the declared
    scope order and finally the memory id, so replicas over the same pool agree
    byte for byte and a tie does not hand the order to an arbitrary id.
    """

    def positions(value) -> Dict[str, int]:
        eligible = [row for row in rows if value(row) is not None]
        eligible.sort(
            key=lambda row: (
                -float(value(row)),
                -row["created_at"],
                # Without the scope term two identical relics inside one table
                # are ordered by id, and the id decides the fused rank too --
                # so `conversation` lost to `character` on every exact tie.
                # Ascending here, unlike the legacy path: this sort is not
                # reversed, so the earlier scope must carry the smaller index.
                _scope_order_index(row["scope"]),
                row["memory"].id,
            )
        )
        return {
            row["memory"].id: index + 1 for index, row in enumerate(eligible)
        }

    # The operator's scope weight multiplies every table, not only ``quality``:
    # lexical and dense are otherwise scale-free with respect to scopes, so a
    # tuned weight would move the composite score and leave the fused order
    # untouched -- the exact "silently ignored" failure #618 is about. A pool of
    # one scope multiplies every value by the same constant and ranks as before.
    scales = {row["memory"].id: float(row.get("scope_weight") or 1.0) for row in rows}

    def scaled(row, value):
        return None if value is None else float(value) * scales[row["memory"].id]

    tables = {
        "quality": positions(lambda row: scaled(row, row["quality_score"])),
        "lexical": positions(
            lambda row: scaled(row, row["bm25"]) if row["bm25"] > 0.0 else None
        ),
        "dense": positions(
            lambda row: scaled(row, row["components"].get("dense"))
        ),
    }
    for row in rows:
        memory_id = row["memory"].id
        ranks: Dict[str, Optional[int]] = {}
        contributions: Dict[str, float] = {}
        total = 0.0
        for name, table in tables.items():
            position = table.get(memory_id)
            ranks[name] = position
            weight = float(weights.get(name, 0.0))
            if position is None or weight <= 0.0:
                continue
            contribution = weight / (rrf_k + position)
            contributions[name] = contribution
            total += contribution
        row["ranks"] = ranks
        row["rrf"] = total
        row["rrf_components"] = contributions
    rows.sort(
        key=lambda row: (
            -row["rrf"],
            -row["rank_score"],
            -row["created_at"],
            # The fused path is the prompt path, so the declared order has to
            # survive a tie here too (#22): without this term two relics of
            # equal text and score are ordered by memory id, which is arbitrary.
            _scope_order_index(row["scope"]),
            row["memory"].id,
        )
    )


@dataclass(frozen=True)
class RerankOutcome:
    """One bounded rerank call: a score per text, plus what it cost."""

    scores: Tuple[float, ...]
    cost_micros: int = 0
    model: str = "lexical-overlap"


class RerankError(Exception):
    """A reranker answered a shape the caller cannot use."""


class LexicalReranker:
    """Deterministic, zero-cost cross-encoder stand-in.

    It scores query-document relevance rather than position: term coverage,
    CJK bigram presence and an exact-phrase bonus. It is deliberately simple
    and local, so the port, the timeout path and the receipt can be exercised
    without a provider; an LLM reranker implements the same ``rerank`` method.
    """

    name = "lexical-overlap"

    def rerank(
        self,
        query: str,
        texts: Sequence[str],
        *,
        timeout: float = RERANK_TIMEOUT,
    ) -> RerankOutcome:
        deadline = time.monotonic() + max(0.0, float(timeout))
        query_terms = _token_set(query)
        bigrams = _query_bigrams(query)
        phrase = str(query or "").strip().lower()
        scores: List[float] = []
        for text in texts:
            if time.monotonic() > deadline:
                raise TimeoutError("rerank deadline exceeded")
            lowered = str(text or "").lower()
            document = _token_set(lowered)
            coverage = (
                len(query_terms & document) / len(query_terms)
                if query_terms
                else 0.0
            )
            score = coverage
            if bigrams and any(bigram in lowered for bigram in bigrams):
                score += 0.5
            if len(phrase) >= 2 and phrase in lowered:
                score += 1.0
            scores.append(score)
        return RerankOutcome(tuple(scores), 0, self.name)


def build_reranker(mode: Optional[str]) -> Optional[Any]:
    """The configured reranker, or ``None``; an unknown value refuses to start."""

    value = str(mode or RERANK_OFF).strip().lower()
    if value in ("", RERANK_OFF):
        return None
    if value == RERANK_LEXICAL:
        return LexicalReranker()
    raise ValueError(
        f"{RERANK_ENV} must be {RERANK_OFF} or {RERANK_LEXICAL}, not {value!r}"
    )


def _apply_rerank(
    rows: List[Dict[str, Any]],
    query: str,
    reranker: Any,
    *,
    top_n: int,
    timeout: float,
) -> Dict[str, Any]:
    """Reorder the fused head, or restore it on any failure.

    A provider error, a timeout, a wrong-length answer or a non-finite score
    leaves the fused order exactly as it was: a failed rerank can cost latency
    but never a result. Every row still receives a receipt.
    """

    limit = max(0, min(int(top_n), len(rows)))
    model = str(getattr(reranker, "name", type(reranker).__name__))
    receipt: Dict[str, Any] = {
        "version": RERANK_VERSION,
        "model": model,
        "top_n": limit,
        "status": "empty" if limit == 0 else "ok",
    }
    head = rows[:limit]
    tail = rows[limit:]
    if limit == 0:
        return receipt
    started = time.monotonic()
    try:
        outcome = reranker.rerank(
            query, [row["memory"].text or "" for row in head], timeout=timeout
        )
        elapsed = time.monotonic() - started
        scores = [float(score) for score in outcome.scores]
        if len(scores) != len(head):
            raise RerankError(
                f"reranker returned {len(scores)} scores for {len(head)} texts"
            )
        if not all(math.isfinite(score) for score in scores):
            raise RerankError("reranker returned a non-finite score")
        if elapsed > max(0.0, float(timeout)):
            raise TimeoutError(
                f"reranker took {elapsed:.3f}s over its {float(timeout):.3f}s budget"
            )
    except Exception as error:  # provider failure, timeout, bad shape
        reason = "%s: %s" % (type(error).__name__, error)
        for index, row in enumerate(head):
            row["rerank"] = dict(
                receipt, status="fallback", score=None, rank=index + 1,
                reason=reason, cost_micros=0,
            )
        for row in tail:
            row["rerank"] = dict(receipt, status="outside_window", score=None,
                                 rank=None, cost_micros=0)
        receipt.update(status="fallback", reason=reason, cost_micros=0)
        return receipt

    ordered = sorted(range(limit), key=lambda index: (-scores[index], index))
    rank_of = {id(head[index]): position + 1
               for position, index in enumerate(ordered)}
    rows[:limit] = [head[index] for index in ordered]
    for index, row in enumerate(head):
        row["rerank"] = dict(
            receipt, status="reranked", score=round(scores[index], 6),
            rank=rank_of[id(row)], cost_micros=int(outcome.cost_micros),
        )
    for row in tail:
        row["rerank"] = dict(receipt, status="outside_window", score=None,
                             rank=None, cost_micros=int(outcome.cost_micros))
    receipt["cost_micros"] = int(outcome.cost_micros)
    return receipt


def resolve_mmr_lambda(value: Optional[str]) -> Optional[float]:
    """The configured MMR balance, or ``None``; out-of-range refuses to start."""

    text = str(value).strip().lower() if value is not None else ""
    if text in ("", "off"):
        return None
    try:
        weight = float(text)
    except ValueError as error:
        raise ValueError(f"{MMR_ENV} must be a number in [0, 1]") from error
    if not math.isfinite(weight) or weight < 0.0 or weight > 1.0:
        raise ValueError(f"{MMR_ENV} must be a number in [0, 1]")
    return weight


def resolve_lexical_backend(value: Optional[str]) -> str:
    """The configured lexical backend; an unknown value refuses to start."""

    text = str(value).strip().lower() if value is not None else ""
    if not text:
        return LEXICAL_PYTHON
    if text not in (LEXICAL_PYTHON, LEXICAL_FTS):
        raise ValueError(
            f"{LEXICAL_BACKEND_ENV} must be '{LEXICAL_PYTHON}' or "
            f"'{LEXICAL_FTS}'"
        )
    return text


def _mmr_similarity(
    left: Set[str],
    right: Set[str],
    left_vector: Optional[Sequence[float]],
    right_vector: Optional[Sequence[float]],
) -> float:
    """Cosine when both vectors exist, token Jaccard otherwise."""

    if left_vector is not None and right_vector is not None:
        try:
            dot = sum(float(a) * float(b) for a, b in zip(left_vector, right_vector))
            norm_left = math.sqrt(sum(float(a) * float(a) for a in left_vector))
            norm_right = math.sqrt(sum(float(b) * float(b) for b in right_vector))
        except (TypeError, ValueError):
            return 0.0
        if norm_left <= 0.0 or norm_right <= 0.0:
            return 0.0
        return max(0.0, min(1.0, dot / (norm_left * norm_right)))
    if not left and not right:
        return 1.0
    union = left | right
    return len(left & right) / len(union) if union else 0.0


def _apply_mmr(
    rows: List[Dict[str, Any]],
    *,
    weight: float,
    top_n: int,
    embeddings: Optional[Mapping[str, Sequence[float]]],
) -> Optional[Dict[str, Any]]:
    """Greedy maximal marginal relevance over the head, in place.

    Relevance is the fused RRF score normalised to the head's maximum; a
    candidate with no fusion score falls back to its position. Redundancy is
    the highest similarity to anything already chosen. Every pick records its
    own relevance, redundancy and combined score, so the order is explainable
    without re-running the algorithm.
    """

    limit = max(0, min(int(top_n), len(rows)))
    if limit == 0:
        return None
    head = rows[:limit]
    ceiling = max((max(0.0, float(row.get("rrf") or 0.0)) for row in head), default=0.0)
    relevance = [
        (max(0.0, float(row.get("rrf") or 0.0)) / ceiling)
        if ceiling > 0.0
        else 1.0 - index / max(1, limit)
        for index, row in enumerate(head)
    ]
    terms = [_token_set(row["memory"].text or "") for row in head]
    vectors: List[Optional[Sequence[float]]] = []
    for row in head:
        vector = None
        if embeddings is not None:
            vector = embeddings.get(row["memory"].id)
        vectors.append(vector)
    remaining = list(range(limit))
    ordered: List[int] = []
    receipt = {"version": MMR_VERSION, "lambda": round(weight, 6), "top_n": limit}
    while remaining:
        best_index: Optional[int] = None
        best_score = 0.0
        best_redundancy = 0.0
        for index in remaining:
            redundancy = max(
                (
                    _mmr_similarity(
                        terms[index], terms[chosen], vectors[index], vectors[chosen]
                    )
                    for chosen in ordered
                ),
                default=0.0,
            )
            score = weight * relevance[index] - (1.0 - weight) * redundancy
            if best_index is None or score > best_score:
                best_index, best_score, best_redundancy = index, score, redundancy
        ordered.append(best_index)
        remaining.remove(best_index)
        head[best_index]["mmr"] = dict(
            receipt,
            relevance=round(relevance[best_index], 6),
            redundancy=round(best_redundancy, 6),
            score=round(best_score, 6),
            rank=len(ordered),
        )
    rows[:limit] = [head[index] for index in ordered]
    return receipt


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


def _scope_order_index(scope: Any) -> int:
    """Where a scope sits in ``SCOPE_ORDER``, last for anything unknown."""

    name = str(scope or "")
    return SCOPE_ORDER.index(name) if name in SCOPE_ORDER else len(SCOPE_ORDER)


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
    scope_weights: Optional[Mapping[str, float]] = None,
    fusion: bool = False,
    rrf_k: int = RRF_K,
    fusion_weights: Optional[Mapping[str, float]] = None,
    rerank: Optional[Any] = None,
    rerank_top_n: int = RERANK_TOP_N,
    rerank_timeout: float = RERANK_TIMEOUT,
    mmr_lambda: Optional[float] = None,
    mmr_top_n: int = MMR_TOP_N,
    lexical_scores: Optional[Mapping[str, float]] = None,
) -> List[Dict[str, Any]]:
    """Rank the pool and record why each candidate was selected or dropped.

    Selection is byte-for-byte the pre-citation algorithm: rank by score then
    ``created_at``, consider only the top ``k * 4`` window, skip a candidate
    that would overflow ``max_chars`` once something is selected, and stop at
    ``k``. The returned rows are the inspection payload; selected memories are
    touched exactly as before.

    ``fusion`` opts into P15a-1: BM25 over the same pool is fused with the
    dense ranking and the quality score by reciprocal-rank fusion. The default
    keeps the reference arithmetic, so ``score()``, the parity tests and a
    replay of an older snapshot keep their exact order. The service turns it
    on for prompt retrieval, where hybrid evidence matters.

    ``mmr_lambda`` opts into P15a-3: greedy maximal marginal relevance over the
    head, balancing fused relevance against redundancy with everything already
    chosen. ``1.0`` is a no-op (pure relevance); ``None`` leaves the order and
    the payload untouched.

    ``lexical_scores`` supplies the lexical leg from the repository's FTS5 or
    tsvector index (P13d, #882): when given, those per-memory scores replace
    the reference BM25 table in the fusion, and the default ``None`` keeps the
    byte-for-byte Python path.

    ``rerank`` opts into P15a-2: a bounded reranker scores only the fused head
    (``rerank_top_n``), and a provider error, a timeout or a malformed answer
    restores the fused order. ``None`` keeps every existing caller on the
    fusion order, and each row carries its rerank receipt only when the port
    was supplied.

    With ``as_of`` the pool is read as the store saw it at that instant: a
    relic is eligible when its validity window covers ``as_of`` (so a relic
    superseded later is still eligible, and one created later is not), rather
    than when its status is currently ``active``. A tombstone is a refusal, not
    a window: a tombstoned relic is excluded at every instant, so a historical
    read cannot resurrect what the user asked to delete. A quarantined relic is
    a refusal too — no instant ever served it, so a historical read must not
    start — while the live path already selects ``active`` only.
    ``tombstoned_at`` records when it went, not how far recall reaches;
    ``list_memories(include_all=True)`` is the explicit every-status read
    (``rank_candidates`` itself has no ``include_all`` argument).
    """

    pool: List[Memory] = []
    seen_ids: Set[str] = set()
    for memory in memories:
        # A relic is one row, but two callers can hand in the same pool under
        # different scopes; retrieval dedupes by id so a shared relic cannot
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
    # A caller may hand over a partial mapping ({"world": 0.1}); merge it over the
    # defaults so an unspecified scope keeps its documented weight rather than
    # silently jumping to 1.0.
    weights_for_scope = resolve_scope_weights(scope_weights, source="scope_weights")
    if fusion and lexical_scores is not None:
        bm25 = {
            memory.id: max(0.0, float(lexical_scores.get(memory.id, 0.0)))
            for memory in pool
        }
    elif fusion:
        bm25 = bm25_scores(
            {
                memory.id: tuple(tokens(memory.text)) + tuple(memory.keywords)
                for memory in pool
            },
            query_tokens,
        )
    else:
        bm25 = {}
    rows: List[Dict[str, Any]] = []
    for memory in pool:
        scope = memory_scope(memory)
        scope_weight = float(weights_for_scope.get(scope, 1.0))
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
                # The scope weight on top of the score. It is constant for a
                # pool that is all one scope, so an existing store ranks
                # exactly as it did; only a mixed pool re-orders.
                "rank_score": raw_score * scope_weight,
                # P15a-1: non-lexical half of the legacy composite, so fusion
                # does not count term overlap twice.
                # The scope weight is applied by whoever consumes this: the
                # legacy path multiplies ``rank_score`` and fusion multiplies
                # each table, so carrying it here too would square it on the
                # quality table only.
                "quality_score": (
                    weights[1] * importance(memory)
                    + weights[2] * recency(memory, now, half_life)
                )
                * trust_factor(memory),
                "scope": scope,
                "scope_weight": scope_weight,
                "components": components,
                "matched": _matched_terms_from_tokens(
                    query_tokens, memory_tokens
                ),
                "bm25": bm25.get(memory.id, 0.0),
                "created_at": memory.created_at,
            }
        )
    if fusion:
        _fuse_rankings(
            rows,
            rrf_k=max(1, int(rrf_k)),
            weights=FUSION_WEIGHTS if fusion_weights is None else fusion_weights,
        )
    else:
        # ``conversation`` and ``character`` carry the same default weight (#22),
        # so a tie is expected rather than exceptional: the declared order breaks
        # it, which is what makes "what was said here outranks what the character
        # knows" true even when both score the same text.
        rows.sort(
            key=lambda row: (
                row["rank_score"],
                row["created_at"],
                -_scope_order_index(row["scope"]),
            ),
            reverse=True,
        )

    if rerank is not None:
        _apply_rerank(
            rows,
            query,
            rerank,
            top_n=rerank_top_n,
            timeout=rerank_timeout,
        )
    if mmr_lambda is not None:
        _apply_mmr(
            rows,
            weight=float(mmr_lambda),
            top_n=mmr_top_n,
            embeddings=embeddings,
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

    candidates: List[Dict[str, Any]] = []
    fusion_receipt = {
        "version": FUSION_VERSION,
        "k": max(1, int(rrf_k)),
        "weights": dict(
            FUSION_WEIGHTS if fusion_weights is None else fusion_weights
        ),
    }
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
                # The scope the row resolved to and the weight it carried. They
                # are payload, not ``components``: a stored retrieval snapshot
                # pins the component set exactly, so a new key there would be a
                # contract change for a value that explains the ranking rather
                # than composing the score.
                "scope": row["scope"],
                "scope_weight": row["scope_weight"],
                "selected": memory.id in selected_ids,
                "dropped_reason": row.get("dropped_reason"),
                "score": row["score"],
                # The exact value ``score()`` returns, alongside its rounded
                # citation copy: a caller proving the ranking can compare the
                # function to the stored row without guessing the rounding.
                "score_raw": row["score_raw"],
                "components": dict(row["components"]),
                "matched_terms": matched,
                "reason": _citation_reason(row["components"], matched),
                # P15a-1: per-signal receipt; ``None`` on the legacy path so an
                # old snapshot keeps its shape.
                # P15a-3: the diversity receipt; ``None`` when MMR is off.
                "mmr": None if mmr_lambda is None else dict(row.get("mmr") or {}),
                # P15a-2: the rerank receipt, including the fallback reason
                # and the batch cost. ``None`` when no reranker was supplied.
                "rerank": (
                    None if rerank is None else dict(row.get("rerank") or {})
                ),
                "fusion": (
                    None
                    if not fusion
                    else dict(
                        fusion_receipt,
                        bm25=round(row["bm25"], 6),
                        rrf=round(row["rrf"], 6),
                        ranks=row["ranks"],
                        signals={
                            name: round(value, 9)
                            for name, value in row["rrf_components"].items()
                        },
                    )
                ),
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
    scopes: Optional[Iterable[str]] = None,
    character_id: Optional[str] = None,
    conversation_id: Optional[str] = None,
    user_id: Optional[str] = None,
    shared_ids: Optional[Iterable[str]] = None,
    pool_out: Optional[List[Memory]] = None,
    fusion: bool = False,
    rrf_k: int = RRF_K,
    fusion_weights: Optional[Mapping[str, float]] = None,
    scope_weights: Optional[Mapping[str, float]] = None,
    rerank: Optional[Any] = None,
    rerank_top_n: int = RERANK_TOP_N,
    rerank_timeout: float = RERANK_TIMEOUT,
    mmr_lambda: Optional[float] = None,
    mmr_top_n: int = MMR_TOP_N,
    lexical_scores: Optional[Mapping[str, float]] = None,
) -> tuple[List[Memory], List[Dict[str, Any]]]:
    """Retrieve memories and return the full inspection payload with them.

    ``scopes`` is the turn's own view of the store: when a caller names the
    scopes it may read (and the owner ids those scopes are anchored to), the
    pool is narrowed by ``filter_visible`` *before* ranking, so a relic from a
    scope the turn did not ask for cannot occupy a ranking slot or reach the
    prompt. Default ``None`` keeps every existing caller unchanged: the scope
    is opt-in at the reader, not a silent change to what ``retrieve`` returns.

    ``pool_out`` receives the post-``filter_visible`` pool: the relics the
    ranking was allowed to see. A caller that reasons about candidates the
    budget dropped (#464's conflict note) must read this, not the store — a
    note built from an unfiltered pool would quote a relic the reader may not
    read, which is a disclosure even when ``items`` is correct.
    """

    pool = list(memories)
    if scopes is not None:
        pool = filter_visible(
            pool,
            scopes=scopes,
            character_id=character_id,
            conversation_id=conversation_id,
            user_id=user_id,
            shared_ids=shared_ids,
        )
    if pool_out is not None:
        pool_out.extend(pool)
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
        fusion=fusion,
        rrf_k=rrf_k,
        fusion_weights=fusion_weights,
        scope_weights=scope_weights,
        rerank=rerank,
        rerank_top_n=rerank_top_n,
        rerank_timeout=rerank_timeout,
        mmr_lambda=mmr_lambda,
        mmr_top_n=mmr_top_n,
        lexical_scores=lexical_scores,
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
    # The v19 column, frozen at admission: the provenance tier this row was
    # written under. A dataclass field on purpose -- ``from_dict`` keeps
    # dataclass fields only, so ``SELECT *`` used to read the column and drop
    # it, leaving a row whose ``meta`` lost its declaration reading as
    # ``extracted`` and becoming retrievable (#447 review F1).
    source_trust: Optional[str] = None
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

    def release(
        self, *, confirmed_by: str = "operator", now: Optional[float] = None
    ) -> None:
        """Promote a quarantined relic to active, recording who confirmed it.

        Release is the only way out of quarantine. It keeps the provenance tier
        the relic was written under, so retrieval goes on applying that tier's
        weight — confirming that a card may be shown does not turn it into words
        the user said. A relic that is not quarantined refuses: release is a
        decision about a pending write, not an edit that can revive a tombstone.
        """

        if self.status != "quarantined":
            raise ValueError(f"not_quarantined:{self.status}")
        record = dict(self.meta.get("quarantine") or {})
        record["confirmed_by"] = str(confirmed_by)
        record["confirmed_at"] = float(now if now is not None else time.time())
        self.meta["quarantine"] = record
        self.status = "active"


def new_memory(kind: str, text: str, **kwargs: Any) -> Memory:
    """Create a memory with a fresh id."""

    kwargs.setdefault("id", uuid.uuid4().hex)
    return Memory(kind=kind, text=text, **kwargs)


def resolve_candidate_text(
    repository: Any,
    candidates: Sequence[Dict[str, Any]],
    *,
    tenant_id: Optional[str] = None,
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

    ``tenant_id`` is optional and additive: ``None`` keeps the offline read
    used by callers without a request claim. A caller that knows its tenant
    passes it so a snapshot naming another tenant's memory id cannot render
    that tenant's body.
    """

    resolved: List[Dict[str, Any]] = []
    for candidate in candidates:
        row = dict(candidate)
        memory_id = str(row.get("memory_id") or "").strip()
        memory = (
            repository.get_memory(memory_id, tenant_id=tenant_id)
            if memory_id
            else None
        )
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
    *,
    user_id: str,
) -> List[Memory]:
    """Copy one owner's active memories into a new branch (copy-on-write).

    ``main`` is shared by every conversation on a character, so a branch filter
    alone would copy another owner's private text into the caller's child
    branch (#621). A branch is a per-user history, not a per-character bucket.
    """

    if not from_branch or not to_branch or from_branch == to_branch:
        raise ValueError("fork requires two distinct branch ids")
    owner = str(user_id or "")
    if not owner:
        raise ValueError("fork requires an owner")

    clones: List[Memory] = []
    for memory in memories:
        if (
            memory.branch_id != from_branch
            or memory.status != "active"
            or str(memory.meta.get("user_id") or "") != owner
        ):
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
    user_id: str,
    source_ids: Optional[Iterable[str]] = None,
    reason: str = "branch rollback",
) -> List[Memory]:
    """Tombstone one owner's memories on ``branch`` written after ``to_turn``.

    ``source_ids`` names the messages this rollback removes. A branch is shared
    by every conversation on the character, and one person may hold several
    conversations there, so the turn number alone cannot separate them: two
    conversations both have a turn 3. When the caller passes the removed
    message ids, a relic that names a different source is kept, which stops a
    rollback to conversation A from undoing conversation B (#621). A relic
    without a source id (legacy or manually seeded) has no conversation to
    distinguish, so the turn-only rule still applies to it. ``None`` keeps the
    turn-only rule for callers that are not scoped to one conversation, such as
    a child branch that only one conversation can hold.
    """

    owner = str(user_id or "")
    if not owner:
        raise ValueError("rollback requires an owner")
    removed = None if source_ids is None else {str(value) for value in source_ids}
    changed: List[Memory] = []
    for memory in memories:
        if (
            memory.branch_id == branch
            and memory.status == "active"
            and str(memory.meta.get("user_id") or "") == owner
            and memory.source_turn > to_turn
            and (
                removed is None
                or not memory.source_id
                or str(memory.source_id) in removed
            )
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
    - a candidate whose tier is ``imported`` or ``external`` is written
      ``quarantined`` before any reconciliation, so it can neither dedupe into
      nor supersede an active relic (#21 21b);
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

        # #21 21b: admission runs before reconciliation. A candidate from an
        # untrusted source is quarantined and must not dedupe into, refresh, or
        # supersede an active relic: the whole point is that text nobody vouched
        # for cannot change what the user already said.
        admit_write(pending, source_turn=source_turn)
        if pending.status == "quarantined":
            plan.writes.append(pending)
            plan.decisions.append(
                WriteDecision(
                    action="written",
                    reason_code="quarantined",
                    text=pending.text,
                    memory_id=pending.id,
                    scores={"tier": pending.meta["source_trust"]},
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
