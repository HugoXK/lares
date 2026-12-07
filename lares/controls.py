"""Deterministic do-not-remember pattern primitives (P17 / #20).

Normalising a rule, matching it on token boundaries, and advising when it is too
broad. No model call or network round trip happens here, so a provider outage
cannot change whether a rule matches.

The undo section (#300) is the other half of the P17 controls: one write is
reversible for a bounded window, and the decision is made from the stored
journal with an injected clock, so it is replayable.
"""

from __future__ import annotations

import copy
import time
import uuid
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

from .memory import (
    UNDO_META_KEY,
    Memory,
    cosine,
    restore_undo_snapshot,
    tokens,
    undo_snapshot,
)

# Configuration, not a document: bound it so a client cannot write an unbounded rule.
MAX_PATTERN_LENGTH = 200
# A pattern is a lookup rule, not a paragraph: bound the token count too, so a
# pasted document cannot become a matching cost on every write.
MAX_PATTERN_TOKENS = 16

# Audit policy tags, versioned so a later score change is distinguishable.
PATTERN_POLICY = "do-not-remember"
PATTERN_POLICY_VERSION = "1"

# Topic clustering bounds for ``forget-topic``: a preview reports truncation
# rather than pretending to have inspected an unbounded corpus.
FORGET_TOPIC_THRESHOLD = 0.34
FORGET_TOPIC_POLICY = "topic-overlap"
FORGET_TOPIC_POLICY_VERSION = "1"
FORGET_TOPIC_MAX_CANDIDATES = 200

# Tombstone policy tag, versioned like the others.
UNDO_POLICY = "tombstone-undo"
UNDO_POLICY_VERSION = "1"

# Credentials whose ``sub`` is a service identity rather than a person, so they
# may name the subject they act for instead of being refused for it. Public
# because every place that decides "may this caller name somebody else" must use
# the same set; a second copy of it is how an OIDC principal got treated as an
# operator by a helper that only knew the word ``session``.
SERVICE_MODES = frozenset({"static", "api_key"})

_SERVICE_MODES = SERVICE_MODES

# Accepted but flagged, since it would suppress nearly all later facts.
_BROAD_WORDS = frozenset({"all", "anything", "every", "everything", "my", "the", "you"})


class PatternOwnerError(ValueError):
    """A rule's subject key could not be derived from this principal."""

    def __init__(self, code: str, message: str = "") -> None:
        self.code = code
        super().__init__(message or code)


def pattern_owner(
    principal: Optional[Mapping[str, Any]],
    requested_user_id: Optional[str] = None,
) -> str:
    """The subject a do-not-remember rule belongs to - the only producer.

    A rule is enforced against the subject that wrote it, so the key has to come
    from the authenticated principal, never from a body the caller controls. The
    write path and the rule routes both ask this function, so the rule row and
    ``meta["user_id"]`` cannot disagree about who owns a memory.

    ``requested_user_id`` exists for the credentials that legitimately speak for
    somebody else: an ``admin``, and the service modes ``static`` and ``api_key``
    (an operator token, whose ``sub`` is ``service`` or ``apikey:<id>`` and is
    not a personal identity at all). A person - a session or OIDC principal -
    naming another subject is a refusal, not a silent reassignment. With no
    principal at all (auth disabled) the requested id is kept, and ``keeper`` is
    the default - the same value the conversation path defaults to, so an
    unauthenticated turn is consistent.
    """

    visitor = principal or {}
    subject = str(visitor.get("sub") or "").strip()
    requested = "" if requested_user_id is None else str(requested_user_id).strip()
    if not subject:
        return requested or "keeper"
    if not requested or requested == subject:
        return subject
    roles = visitor.get("roles") or []
    mode = str(visitor.get("mode") or "")
    privileged = "admin" in roles or mode in _SERVICE_MODES
    if privileged:
        return requested
    raise PatternOwnerError(
        "subject_mismatch",
        f"principal '{subject}' may not own rules for '{requested}'",
    )


def may_read_all_subjects(principal: Optional[Mapping[str, Any]]) -> bool:
    """Whether this credential may list every rule in its tenant.

    Same privileged set as ``pattern_owner``: an ``admin`` and the service modes
    ``static``/``api_key``. A member may only ever see its own rules, and with
    auth disabled (no principal) the deployment is single-operator by
    construction, so the tenant view is allowed.
    """

    visitor = principal or {}
    if not visitor:
        return True
    roles = visitor.get("roles") or []
    return "admin" in roles or str(visitor.get("mode") or "") in _SERVICE_MODES


def annotate_rule_reachability(
    rules: Iterable[Mapping[str, Any]],
    stored_subjects: Iterable[str],
    caller_subject: Optional[str] = None,
) -> Tuple[List[Dict[str, Any]], int]:
    """Mark each rule with whether its subject still exists in the tenant.

    A rule is enforced against the subject that wrote it. When that subject has
    no conversation and no memory any more, the rule is stored and listed but can
    never match, and nothing said so. ``subject_present`` is a fact about the
    stored data, not about the caller's privileges: an admin may write as any
    subject, but that does not make an abandoned subject reachable. The one
    exception is ``caller_subject``: the caller can write as itself right now, so
    its own rule is enforceable even before a conversation exists, and a rule a
    member has just created is not reported as abandoned.

    Returns the annotated copies and the number of orphaned rules.
    """

    present = {str(subject) for subject in stored_subjects if subject}
    if caller_subject:
        present.add(str(caller_subject))
    annotated: List[Dict[str, Any]] = []
    orphaned = 0
    for rule in rules:
        row = dict(rule)
        row["subject_present"] = str(rule.get("user_id") or "") in present
        if not row["subject_present"]:
            orphaned += 1
        annotated.append(row)
    return annotated, orphaned


def normalize_pattern(text: str) -> str:
    """Case-fold and collapse whitespace so matching is deterministic."""

    return " ".join(str(text or "").casefold().split())


def pattern_tokens(pattern: str) -> Set[str]:
    """Content tokens of a pattern (shared stemmer with retrieval)."""

    return set(tokens(normalize_pattern(pattern)))


def pattern_matches(pattern: str, text: str) -> bool:
    """Every content token of ``pattern`` occurs in ``text`` (``tea`` ≠ ``teapot``)."""

    wanted = pattern_tokens(pattern)
    return bool(wanted) and wanted <= set(tokens(text))


def pattern_warning(pattern: str) -> Optional[str]:
    """Warning for a probably-too-broad pattern; never blocks the write."""

    normalized = normalize_pattern(pattern)
    if normalized in _BROAD_WORDS:
        return "pattern is a common word and may suppress unrelated memories"
    content = pattern_tokens(normalized)
    if not content:
        return "pattern has no searchable words"
    if len(content) == 1:
        word = next(iter(content))
        if len(word) <= 4 and len(normalized) <= 4:
            return "single short token is likely to match unrelated memories"
    return None




# ---------------------------------------------------------------- undo (#300)
# A write is reversible for a bounded window: the record's existing ``meta``
# carries the write instant and the state it replaced, so undo needs no new
# column and no history table. Exactly ``UNDO_WINDOW_SECONDS`` after the write
# is still inside; one second later it is not.
UNDO_WINDOW_SECONDS = 24 * 3600

# The undo appends one row to the repository's event journal, next to the
# ``memory.tombstoned`` entries the service already writes. The undone record
# keeps no audit field: that is what lets the readback equal the pre-write state.
UNDO_EVENT_TYPE = "memory.undone"

UNDO_NOTHING = "undo_nothing"
UNDO_EXPIRED = "undo_expired"


class UndoError(Exception):
    """A documented refusal; ``code`` is stable and machine-readable."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        memory_id: Optional[str] = None,
        written_at: Optional[float] = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.memory_id = memory_id
        self.written_at = written_at

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ok": False,
            "code": self.code,
            "message": self.message,
            "memory_id": self.memory_id,
            "written_at": self.written_at,
        }


def _undo_journal(memory: Memory) -> Optional[Dict[str, Any]]:
    """The live undo journal of a written record, when it has one."""

    journal = memory.meta.get(UNDO_META_KEY)
    if not isinstance(journal, dict) or "before" not in journal:
        return None
    try:
        float(journal["written_at"])
    except (KeyError, TypeError, ValueError):
        return None
    return journal


def write_memory(
    repository: Any,
    memory: Memory,
    *,
    now: Optional[float] = None,
) -> Memory:
    """Save one write, journaling the state it replaces.

    ``before`` is ``None`` when the write created the record, so undo removes
    it; otherwise undo puts the snapshot back. The journal is replaced on every
    write, never nested, so "the last write" stays a single entry.
    """

    # The caller is about to overwrite the id it owns; the journal is
    # internal bookkeeping, not a client read, so it makes no tenant claim.
    existing = repository.get_memory(memory.id, tenant_id=None)
    memory.meta[UNDO_META_KEY] = {
        "written_at": time.time() if now is None else float(now),
        "before": None if existing is None else undo_snapshot(existing),
    }
    repository.save_memory(memory)
    return memory


def latest_written(memories: Iterable[Memory]) -> Optional[Memory]:
    """The most recent journaled record, or ``None``; ties break on the id."""

    newest: Optional[Memory] = None
    newest_key: Optional[tuple] = None
    for memory in memories:
        journal = _undo_journal(memory)
        if journal is None:
            continue
        key = (float(journal["written_at"]), memory.id)
        if newest_key is None or key > newest_key:
            newest, newest_key = memory, key
    return newest


def undo_last_write(
    repository: Any,
    *,
    now: Optional[float] = None,
    window: float = UNDO_WINDOW_SECONDS,
    character_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Undo the most recent write, inside the bounded window.

    Returns ``action == "restore"`` with the restored record, or
    ``action == "delete"`` with ``memory is None`` when the write created the
    record and undo removed it. ``trace.id`` is the ``memory.undone`` event row.
    Raises :class:`UndoError` with ``UNDO_NOTHING`` when no undo record exists and
    with ``UNDO_EXPIRED`` once the window has closed; both write nothing.

    ``now`` is the injected clock, never a sleep. ``character_id`` narrows the
    search; by default the newest write in the store is the candidate.
    """

    instant = time.time() if now is None else float(now)
    target = latest_written(
        repository.list_memories(character_id=character_id, include_all=True)
    )
    journal = _undo_journal(target) if target is not None else None
    if target is None or journal is None:
        raise UndoError(
            UNDO_NOTHING,
            "nothing to undo: no memory carries an undo record",
        )
    written_at = float(journal["written_at"])
    age = instant - written_at
    if age > window:
        raise UndoError(
            UNDO_EXPIRED,
            "undo window expired: written {:.0f}s ago (window {:.0f}s)".format(
                age, window
            ),
            memory_id=target.id,
            written_at=written_at,
        )

    before = journal["before"]
    if before is None:
        repository.delete_memory(target.id)
        repository.delete_embeddings([target.id])
        action = "delete"
    else:
        restore_undo_snapshot(target, before)
        repository.save_memory(target)
        action = "restore"
    event_id = "evt_" + uuid.uuid4().hex[:16]
    repository.append_event(
        {
            "id": event_id,
            "type": UNDO_EVENT_TYPE,
            "created_at": instant,
            "payload": {
                "memory_id": target.id,
                "kind": target.kind,
                "action": action,
                "written_at": written_at,
                "age_seconds": round(age, 6),
                "window_seconds": float(window),
                "character_id": target.meta.get("character_id"),
                "user_id": target.meta.get("user_id"),
            },
        }
    )
    return {
        "ok": True,
        "action": action,
        "memory": target.to_dict() if action == "restore" else None,
        "memory_id": target.id,
        "written_at": written_at,
        "age_seconds": round(age, 6),
        "window_seconds": float(window),
        "trace": {"id": event_id, "type": UNDO_EVENT_TYPE},
    }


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
