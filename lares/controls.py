"""Deterministic primitives for memory controls (P17 / #20).

The service owns persistence and policy; this module owns the arithmetic that
must stay stable across adapters and be directly testable:

- do-not-remember pattern normalisation and matching;
- topic clustering for ``forget-topic`` (token overlap, optional embeddings);
- the 24-hour tombstone/undo state machine;
- the labelled evaluation suite behind ``lares bench --suite controls``.

No model call is made here. An embedding vector may be supplied, but the
decision never depends on a network round trip, so a provider outage degrades
to token overlap instead of failing a preview.
"""

from __future__ import annotations

import copy
import uuid
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set

from .memory import Memory, cosine, tokens

UNDO_WINDOW_SECONDS = 24 * 3600

MAX_PATTERN_LENGTH = 200
MAX_PATTERN_TOKENS = 16

# A topic must share at least this much with a relic to enter the preview. The
# value is deliberately above one incidental token: a two-word topic that only
# shares "the" would otherwise preview the whole corpus.
FORGET_TOPIC_THRESHOLD = 0.34
FORGET_TOPIC_POLICY = "topic-overlap"
FORGET_TOPIC_POLICY_VERSION = "1"
FORGET_TOPIC_MAX_CANDIDATES = 200

# Audit policy tags for the other control decisions. They are versioned so a
# later score change can be told apart from decisions made under this policy.
PATTERN_POLICY = "do-not-remember"
PATTERN_POLICY_VERSION = "1"
UNDO_POLICY = "tombstone-undo"
UNDO_POLICY_VERSION = "1"

# Single words that cannot carry a do-not-remember rule on their own. A pattern
# built only from these is accepted (the user asked for it) but carries a
# warning, because it would suppress almost every later fact.
_BROAD_WORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "any",
        "anything",
        "all",
        "i",
        "is",
        "it",
        "me",
        "my",
        "of",
        "or",
        "the",
        "this",
        "to",
        "you",
    }
)


def normalize_pattern(text: str) -> str:
    """Case-fold and collapse whitespace so matching is deterministic."""

    return " ".join(str(text or "").casefold().split())


def pattern_tokens(pattern: str) -> Set[str]:
    """Content tokens of a pattern (shared stemmer with retrieval)."""

    return set(tokens(normalize_pattern(pattern)))


def pattern_matches(pattern: str, text: str) -> bool:
    """True when every content token of ``pattern`` occurs in ``text``.

    Token-set matching (rather than raw substring) keeps ``tea`` from matching
    ``teapot`` and makes plural/past-tense variants line up with retrieval.
    """

    wanted = pattern_tokens(pattern)
    if not wanted:
        return False
    return wanted <= set(tokens(text))


def pattern_warning(pattern: str) -> Optional[str]:
    """Return a user-visible warning for a pattern that is probably too broad.

    The warning never blocks the write rule; the user may genuinely want a
    broad rule. It is surfaced in the create response and stored on the row so
    the UI can show it again.
    """

    normalized = normalize_pattern(pattern)
    if not normalized:
        return "pattern has no searchable words"
    if normalized in _BROAD_WORDS:
        return "pattern is a common word and may suppress unrelated memories"
    content = pattern_tokens(normalized)
    if not content:
        return "pattern has no searchable words"
    if content <= _BROAD_WORDS:
        return "pattern is a common word and may suppress unrelated memories"
    if len(content) == 1:
        word = next(iter(content))
        if len(word) <= 2:
            return "single short token is likely to match unrelated memories"
        if len(word) <= 4 and len(normalized) <= 4:
            return "single short token is likely to match unrelated memories"
    if len(content) == 1 and len(normalized) < 6:
        return "single short token is likely to match unrelated memories"
    return None


def topic_components(
    topic: str,
    memory: Memory,
    *,
    topic_vector: Optional[Sequence[float]] = None,
    memory_vector: Optional[Sequence[float]] = None,
) -> Dict[str, Optional[float]]:
    """Score one relic against a topic. Higher is closer.

    ``jaccard`` is always available. ``dense`` is present only when both
    vectors exist, and the final score takes the stronger signal so a
    configured embedding provider can improve clustering without changing the
    fallback behaviour.
    """

    topic_tokens = set(tokens(topic))
    memory_tokens = set(memory.keywords) | set(tokens(memory.text))
    if not topic_tokens or not memory_tokens:
        jaccard = 0.0
        containment = 0.0
    else:
        overlap = topic_tokens & memory_tokens
        jaccard = len(overlap) / len(topic_tokens | memory_tokens)
        # A short topic ("tea") against a full sentence should not be punished
        # for the sentence's extra words; containment answers "does the relic
        # talk about the topic" while Jaccard keeps a many-word topic honest.
        containment = len(overlap) / len(topic_tokens)
    dense: Optional[float] = None
    if topic_vector is not None and memory_vector is not None:
        dense = max(0.0, cosine(topic_vector, memory_vector))
    score = max(jaccard, containment, dense or 0.0)
    return {
        "jaccard": round(jaccard, 6),
        "containment": round(containment, 6),
        "dense": None if dense is None else round(dense, 6),
        "score": round(score, 6),
    }


def match_topic(
    memories: Iterable[Memory],
    topic: str,
    *,
    topic_vector: Optional[Sequence[float]] = None,
    embeddings: Optional[Mapping[str, Sequence[float]]] = None,
    threshold: float = FORGET_TOPIC_THRESHOLD,
    limit: int = FORGET_TOPIC_MAX_CANDIDATES,
) -> List[Dict[str, Any]]:
    """Return the candidate cluster for a topic, ordered by score.

    Only active relics are considered. The result is bounded by ``limit``; the
    caller reports truncation so a preview never pretends to have inspected an
    unbounded corpus.
    """

    rows: List[Dict[str, Any]] = []
    for memory in memories:
        if memory.status != "active":
            continue
        components = topic_components(
            topic,
            memory,
            topic_vector=topic_vector,
            memory_vector=(embeddings or {}).get(memory.id),
        )
        if components["score"] < threshold:
            continue
        rows.append(
            {
                "id": memory.id,
                "text": memory.text,
                "kind": memory.kind,
                "importance": memory.importance,
                "created_at": memory.created_at,
                "components": components,
                "score": components["score"],
            }
        )
    rows.sort(key=lambda row: (-row["score"], row["created_at"], row["id"]))
    return rows[: max(0, int(limit))]


def soft_delete(
    memory: Memory,
    *,
    token: str,
    now: float,
    actor: str = "operator",
) -> None:
    """Tombstone a relic and stash everything undo needs.

    The full ``meta`` is copied before the tombstone keys are added, so undo
    restores the exact prior row rather than a reconstructed approximation.
    """

    previous_meta = copy.deepcopy(dict(memory.meta))
    memory.meta["deleted_at"] = now
    memory.meta["deleted_by"] = actor
    memory.meta["previous_status"] = memory.status
    memory.meta["previous_meta"] = previous_meta
    memory.meta["undo_token"] = token
    memory.meta["undo_expires_at"] = now + UNDO_WINDOW_SECONDS
    memory.status = "tombstoned"


def restore_tombstone(
    memory: Memory,
    *,
    now: float,
    window: float = UNDO_WINDOW_SECONDS,
) -> bool:
    """Undo a tombstone if it is still inside the window.

    Returns ``False`` (and leaves the row untouched) when the relic is not
    tombstoned, carries no undo state, or the window has elapsed. The caller
    turns that into ``410 undo_expired`` with the audit record.
    """

    if memory.status != "tombstoned":
        return False
    deleted_at = memory.meta.get("deleted_at")
    if deleted_at is None:
        return False
    try:
        deleted = float(deleted_at)
    except (TypeError, ValueError):
        return False
    if now - deleted > window:
        return False
    previous_meta = memory.meta.get("previous_meta")
    if not isinstance(previous_meta, dict):
        return False
    previous_status = str(memory.meta.get("previous_status") or "active")
    memory.meta = copy.deepcopy(previous_meta)
    memory.status = previous_status
    return True


# ---------------------------------------------------------------- evaluation

_TOPIC_CASES: Sequence[Dict[str, Any]] = (
    {
        "name": "tea-preference",
        "topic": "tea",
        "memories": [
            ("I prefer tea over coffee.", True),
            ("I drink green tea every morning.", True),
            ("I adopted a cat named Miso.", False),
            ("My sister lives in Osaka.", False),
        ],
    },
    {
        "name": "kyoto-home",
        "topic": "Kyoto apartment",
        "memories": [
            ("I moved to Kyoto last spring.", True),
            ("My apartment in Kyoto has a small garden.", True),
            ("I work as a translator.", False),
            ("My favourite film is Arrival.", False),
        ],
    },
    {
        "name": "miso-the-cat",
        "topic": "Miso the cat",
        "memories": [
            ("I adopted a cat named Miso.", True),
            ("Miso sleeps on the windowsill.", True),
            ("I am allergic to pollen.", False),
        ],
    },
    {
        "name": "no-matches",
        "topic": "submarine maintenance",
        "memories": [
            ("I prefer tea over coffee.", False),
            ("I moved to Kyoto last spring.", False),
        ],
    },
)

_PATTERN_CASES: Sequence[Dict[str, Any]] = (
    {"pattern": "my address", "text": "My address is 12 Example Street.", "match": True},
    {"pattern": "salary", "text": "My salary is 120k.", "match": True},
    {"pattern": "medication", "text": "I take medication for migraines.", "match": True},
    {"pattern": "medication", "text": "I meditate every evening.", "match": False},
    {"pattern": "tea", "text": "I prefer tea over coffee.", "match": True},
    {"pattern": "tea", "text": "I have a teapot.", "match": False},
    {"pattern": "my address", "text": "I moved to Kyoto last spring.", "match": False},
)

_UNDO_CASES: Sequence[Dict[str, Any]] = (
    {"name": "within-window", "age": 3600.0, "expected": True},
    {"name": "at-window-edge", "age": UNDO_WINDOW_SECONDS, "expected": True},
    {"name": "after-window", "age": UNDO_WINDOW_SECONDS + 1, "expected": False},
)


def _memory(text: str, *, created_at: float, status: str = "active") -> Memory:
    return Memory(
        id=uuid.uuid4().hex,
        kind="fact",
        text=text,
        keywords=sorted(tokens(text)),
        created_at=created_at,
        status=status,
    )


def run_controls_suite() -> Dict[str, Any]:
    """Evaluate deletion precision, pattern matching, and undo success.

    The labelled set is intentionally small and deterministic: it is a
    regression gate, not a claim about open-domain quality. Every case is
    counted; the caller gates on precision/recall/accuracy as reported.
    """

    true_positive = false_positive = true_negative = false_negative = 0
    topic_cases: List[Dict[str, Any]] = []
    for case in _TOPIC_CASES:
        memories = [
            _memory(text, created_at=float(index))
            for index, (text, _) in enumerate(case["memories"])
        ]
        expected = {
            memories[index].id
            for index, (_, wanted) in enumerate(case["memories"])
            if wanted
        }
        matched = {row["id"] for row in match_topic(memories, case["topic"])}
        for memory in memories:
            predicted = memory.id in matched
            wanted = memory.id in expected
            if predicted and wanted:
                true_positive += 1
            elif predicted and not wanted:
                false_positive += 1
            elif wanted and not predicted:
                false_negative += 1
            else:
                true_negative += 1
        topic_cases.append(
            {
                "name": case["name"],
                "topic": case["topic"],
                "expected": len(expected),
                "matched": len(matched),
                "correct": matched == expected,
            }
        )

    pattern_true = pattern_false = pattern_missed = pattern_correct_negative = 0
    pattern_cases: List[Dict[str, Any]] = []
    for case in _PATTERN_CASES:
        predicted = pattern_matches(case["pattern"], case["text"])
        if predicted and case["match"]:
            pattern_true += 1
        elif predicted and not case["match"]:
            pattern_false += 1
        elif not predicted and case["match"]:
            pattern_missed += 1
        else:
            pattern_correct_negative += 1
        pattern_cases.append(
            {
                "name": case["pattern"],
                "text": case["text"],
                "expected": case["match"],
                "predicted": predicted,
                "correct": predicted == case["match"],
            }
        )

    undo_passed = 0
    undo_cases: List[Dict[str, Any]] = []
    for case in _UNDO_CASES:
        memory = _memory("I prefer tea over coffee.", created_at=0.0)
        original = copy.deepcopy(memory.to_dict())
        soft_delete(memory, token="undo-test", now=0.0)
        restored = restore_tombstone(memory, now=float(case["age"]))
        exact = restored and memory.to_dict() == original
        if exact == case["expected"]:
            undo_passed += 1
        undo_cases.append(
            {
                "name": case["name"],
                "expected": case["expected"],
                "restored": restored,
                "exact": exact,
                "correct": exact == case["expected"],
            }
        )

    precision = _ratio(true_positive, true_positive + false_positive)
    recall = _ratio(true_positive, true_positive + false_negative)
    accuracy = _ratio(
        true_positive + true_negative,
        true_positive + true_negative + false_positive + false_negative,
    )
    pattern_accuracy = _ratio(
        pattern_true + pattern_correct_negative,
        pattern_true + pattern_correct_negative + pattern_false + pattern_missed,
    )
    undo_rate = _ratio(undo_passed, len(undo_cases))
    passed = (
        precision >= 0.8
        and recall >= 0.8
        and accuracy >= 0.8
        and pattern_accuracy >= 0.8
        and undo_rate >= 0.8
    )
    return {
        "suite": "controls",
        "passed": passed,
        "cases": len(_TOPIC_CASES) + len(_PATTERN_CASES) + len(_UNDO_CASES),
        "topic_cases": len(_TOPIC_CASES),
        "pattern_cases": len(_PATTERN_CASES),
        "undo_cases": len(_UNDO_CASES),
        "precision": precision,
        "recall": recall,
        "accuracy": accuracy,
        "pattern_accuracy": pattern_accuracy,
        "undo_rate": undo_rate,
        "true_positive": true_positive,
        "false_positive": false_positive,
        "true_negative": true_negative,
        "false_negative": false_negative,
        "topics": topic_cases,
        "patterns": pattern_cases,
        "undo": undo_cases,
    }


def _ratio(numerator: int, denominator: int) -> float:
    if denominator <= 0:
        return 0.0
    return round(numerator / denominator, 6)


def format_controls(report: Mapping[str, Any]) -> str:
    """One-screen rendering for ``lares bench --suite controls``."""

    lines = [
        "controls   precision={:.3f} recall={:.3f} accuracy={:.3f}".format(
            report["precision"], report["recall"], report["accuracy"]
        ),
        "patterns   accuracy={:.3f}  undo={:.3f}".format(
            report["pattern_accuracy"], report["undo_rate"]
        ),
        "cases      {} topic / {} pattern / {} undo".format(
            report["topic_cases"], report["pattern_cases"], report["undo_cases"]
        ),
        "result     {}".format("PASS" if report["passed"] else "FAIL"),
    ]
    return "\n".join(lines)
