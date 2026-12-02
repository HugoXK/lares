"""Sentence-level attribution of a reply to the relics it cites (P16).

The engine already knows which relics it put in the prompt. This module answers
the next question: which sentences of the reply are actually supported by
those relics, and which are confabulated?

The default decision is deterministic token overlap, so an audit can replay it
without a model. A caller may inject a `judge` for the narrow band where overlap
is ambiguous; the judge is only consulted there, and its answer is rejected
unless it names a relic that was actually in the retrieval candidate set.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set

from .memory import tokens

# A sentence needs enough content to make a factual claim. Short greetings and
# acknowledgements are not scored as claims, and neither are questions.
MIN_CLAIM_TOKENS = 3

# Fraction of a sentence's content tokens that must occur in the supporting
# relic. Above `SUPPORT_THRESHOLD` is supported; below `AMBIGUOUS_FLOOR` is
# unsupported; the band in between is what a judge (when configured) sees.
SUPPORT_THRESHOLD = 0.6
AMBIGUOUS_FLOOR = 0.3

MAX_CITATIONS_PER_SENTENCE = 2
GROUNDING_POLICY = "token-coverage"
GROUNDING_POLICY_VERSION = "2"

_SENTENCE_TERMINATORS = ".!?。！？"
# Imperatives ask for something instead of asserting it, so they are not
# scored. Greetings are peeled off before the test instead of exempting the
# whole sentence: the default no-canon engine answers a memory question with
# "hi I remember: ...", and that clause is a declarative claim.
_IMPERATIVE_OPENERS = frozenset(("tell", "say", "let", "please", "share"))
_GREETING_OPENERS = frozenset(
    (
        "hi",
        "hello",
        "hey",
        "goodbye",
        "thanks",
        "thank",
    )
)
# Unpunctuated, multi-token greetings are free text on a character card, so
# they are peeled as phrases: "Good morning I remember: ..." must not charge
# "good"/"morning" against the coverage of the clause that follows.
_GREETING_PHRASES = (
    ("good", "morning"),
    ("good", "afternoon"),
    ("good", "evening"),
    ("good", "night"),
    ("good", "day"),
    ("you're", "back"),
    ("you’re", "back"),
)
_CITATION_FIELDS = (
    "memory_id",
    "kind",
    "text",
    "text_truncated",
    "branch_id",
    "source_turn",
    "source_id",
    "status",
    "rank",
    "score",
    "components",
    "matched_terms",
    "reason",
)


def split_sentences(text: str) -> List[str]:
    """Split a reply into sentences, keeping terminal punctuation.

    A deterministic splitter is enough for attribution and keeps the audit
    replayable. Newlines are hard boundaries as well.
    """

    sentences: List[str] = []
    start = 0
    for index, char in enumerate(text or ""):
        if char in _SENTENCE_TERMINATORS or char == "\n":
            piece = text[start:index + 1].strip()
            if piece:
                sentences.append(piece)
            start = index + 1
    tail = (text or "")[start:].strip()
    if tail:
        sentences.append(tail)
    return sentences


def claim_remainder(sentence: str) -> Optional[str]:
    """The clause of ``sentence`` a relic must support, or ``None``.

    Questions are not claims, and neither are short greetings or imperative
    openers. A greeting glued to a declarative clause is scored on the clause
    alone: ``hi I remember: I prefer tea over coffee.`` is a claim, and the
    tokens that decide support are ``I remember: I prefer tea over coffee.`` --
    the peeled greeting stays out of the coverage arithmetic too, or an
    unpunctuated multi-token greeting ("Good morning I remember: ...") would
    dilute a fully quoted relic below the 60% floor and report a false
    unsupported.
    """

    text = (sentence or "").strip()
    while text:
        if text.endswith(("?", "？")):
            return None
        content = tokens(text)
        if len(content) < MIN_CLAIM_TOKENS:
            return None
        words = text.split()
        lowered = [word.lower().strip(",:;.!?。！？") for word in words]
        if lowered[0] in _IMPERATIVE_OPENERS:
            return None
        consumed = 1 if lowered[0] in _GREETING_OPENERS else 0
        if not consumed:
            for phrase in _GREETING_PHRASES:
                if tuple(lowered[: len(phrase)]) == phrase:
                    consumed = len(phrase)
                    break
        if not consumed:
            return text
        text = " ".join(words[consumed:]).lstrip(" ,:;.!?。！？-—").strip()
    return None


def is_claim(sentence: str) -> bool:
    """Whether a sentence asserts something a relic could support."""

    return claim_remainder(sentence) is not None


def _support(sentence_tokens: Set[str], candidate: Mapping[str, Any]) -> float:
    memory_tokens = set(tokens(str(candidate.get("text") or "")))
    if not sentence_tokens or not memory_tokens:
        return 0.0
    return len(sentence_tokens & memory_tokens) / len(sentence_tokens)


def _citation(candidate: Mapping[str, Any]) -> Dict[str, Any]:
    payload = {field: candidate.get(field) for field in _CITATION_FIELDS}
    payload["components"] = dict(candidate.get("components") or {})
    payload["matched_terms"] = list(candidate.get("matched_terms") or [])
    return payload


def ground_reply(
    reply: str,
    candidates: Sequence[Mapping[str, Any]],
    *,
    threshold: float = SUPPORT_THRESHOLD,
    ambiguous_floor: float = AMBIGUOUS_FLOOR,
    max_citations: int = MAX_CITATIONS_PER_SENTENCE,
    judge: Optional[Callable[[str, Sequence[Mapping[str, Any]]], Optional[str]]] = None,
) -> Dict[str, Any]:
    """Attribute every claim sentence to at most `max_citations` relics.

    Only `selected` candidates were in the prompt, so only they may be cited.
    The returned top-level `citations` list is de-duplicated and contains the
    candidate fields the API exposes; `grounding.sentences` carries the
    per-sentence primary/supporting roles.
    """

    allowed = [
        candidate
        for candidate in candidates
        if candidate.get("selected") and candidate.get("memory_id")
    ]
    allowed_by_id = {str(candidate["memory_id"]): candidate for candidate in allowed}
    cited: Dict[str, Dict[str, Any]] = {}
    rows: List[Dict[str, Any]] = []
    claims = 0
    supported_claims = 0

    for sentence in split_sentences(reply):
        scored_text = claim_remainder(sentence)
        if scored_text is None:
            rows.append(
                {
                    "text": sentence,
                    "claim": False,
                    "supported": None,
                    "support": None,
                    "citations": [],
                    "reason": "not a factual claim",
                }
            )
            continue

        claims += 1
        # Score the peeled clause, not the raw sentence: the claim decision and
        # the coverage arithmetic must look at the same tokens.
        sentence_tokens = set(tokens(scored_text))
        union: Set[str] = set()
        for candidate in allowed:
            union |= set(tokens(str(candidate.get("text") or "")))
        coverage = (
            0.0
            if not sentence_tokens
            else len(sentence_tokens & union) / len(sentence_tokens)
        )
        scored = sorted(
            (
                (_support(sentence_tokens, candidate), candidate)
                for candidate in allowed
            ),
            key=lambda item: (item[0], item[1].get("score") or 0.0),
            reverse=True,
        )
        # A sentence can combine two supported claims ("tea and Kyoto"). Cite
        # each relic that contributes above the floor, up to the cap, even when
        # no single relic covers the whole sentence.
        supporting = [
            (value, candidate)
            for value, candidate in scored
            if value >= ambiguous_floor and value > 0.0
        ][: max(1, int(max_citations))]

        reason = ""
        judged = False
        if coverage >= threshold:
            reason = "lexical coverage {:.3f}".format(coverage)
        elif coverage >= ambiguous_floor and judge is not None:
            decision = judge(sentence, allowed)
            if decision is not None and str(decision) in allowed_by_id:
                chosen = allowed_by_id[str(decision)]
                value = _support(sentence_tokens, chosen)
                supporting = [(max(value, ambiguous_floor), chosen)]
                coverage = max(coverage, value)
                judged = True
                reason = "model judge attributed to relic"
            elif decision is not None:
                # A judge must never invent a citation id.
                supporting = []
                reason = "judge named an unknown relic; treated as unsupported"
            else:
                supporting = []
                reason = "model judge found no support"
        elif coverage >= ambiguous_floor:
            supporting = []
            reason = "ambiguous coverage {:.3f}; no judge configured".format(
                coverage
            )
        else:
            supporting = []
            reason = "no supporting relic above {:.2f}".format(threshold)

        citation_rows: List[Dict[str, Any]] = []
        for index, (value, candidate) in enumerate(supporting):
            citation_rows.append(
                {
                    "memory_id": str(candidate["memory_id"]),
                    "role": "primary" if index == 0 else "supporting",
                    "support": round(value, 6),
                }
            )
            cited.setdefault(str(candidate["memory_id"]), _citation(candidate))

        supported = (coverage >= threshold or judged) and bool(citation_rows)
        if not supported and coverage >= threshold:
            # Union coverage cleared the bar but no single relic reached the
            # floor, so no citation could be filed. Say that instead of echoing
            # a support fraction next to supported=False, which an auditor
            # cannot tell apart from "unsupported".
            reason = (
                "lexical coverage {:.3f} spread across relics; "
                "no single relic reached the {:.2f} floor"
            ).format(coverage, ambiguous_floor)
        if supported:
            supported_claims += 1
        rows.append(
            {
                "text": sentence,
                "claim": True,
                "supported": supported,
                "support": round(coverage, 6),
                "citations": citation_rows,
                "reason": reason,
            }
        )

    if claims == 0:
        status = "no_claims"
    elif supported_claims == claims:
        status = "grounded"
    elif supported_claims == 0:
        status = "unsupported"
    else:
        status = "partial"

    input_hash = hashlib.sha256((reply or "").encode("utf-8")).hexdigest()
    decision_id = hashlib.sha256(
        json.dumps(
            {
                "reply_hash": input_hash,
                "candidates": [
                    [
                        str(candidate.get("memory_id")),
                        str(candidate.get("score")),
                    ]
                    for candidate in allowed
                ],
                "policy": GROUNDING_POLICY,
                "version": GROUNDING_POLICY_VERSION,
            },
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()
    judge_name = (
        getattr(judge, "__name__", None) or "judge" if judge is not None else None
    )
    return {
        "citations": list(cited.values()),
        "grounding": {
            "decision_id": decision_id,
            "input_hash": input_hash,
            "policy": GROUNDING_POLICY,
            "policy_version": GROUNDING_POLICY_VERSION,
            "model": judge_name or "none",
            "threshold": threshold,
            "ambiguous_floor": ambiguous_floor,
            "status": status,
            "claims": claims,
            "supported": supported_claims,
            "unsupported": claims - supported_claims,
            "support_rate": (
                0.0 if claims == 0 else round(supported_claims / claims, 6)
            ),
            "sentences": rows,
        },
    }


def evaluate_grounding(cases: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Score unsupported-claim detection on a labelled set.

    Each case is ``{sentence, candidates, expected_supported}``. Precision is
    computed for the "unsupported" class, which is the risky one: flagging a
    grounded claim as confabulation erodes trust just as much as the reverse.
    """

    true_positive = false_positive = false_negative = true_negative = 0
    failures: List[Dict[str, Any]] = []
    for case in cases:
        result = ground_reply(
            str(case["sentence"]),
            list(case.get("candidates") or []),
        )
        row = result["grounding"]["sentences"][0]
        predicted = bool(row["supported"])
        expected = bool(case["expected_supported"])
        if predicted and expected:
            true_positive += 1
        elif predicted and not expected:
            false_positive += 1
        elif not predicted and expected:
            false_negative += 1
        else:
            true_negative += 1
        if predicted != expected:
            failures.append(
                {
                    "sentence": case["sentence"],
                    "expected_supported": expected,
                    "predicted_supported": predicted,
                    "reason": row["reason"],
                }
            )

    unsupported_precision = (
        1.0
        if true_negative + false_positive == 0
        else true_negative / (true_negative + false_positive)
    )
    support_recall = (
        1.0
        if true_positive + false_negative == 0
        else true_positive / (true_positive + false_negative)
    )
    total = len(cases)
    return {
        "cases": total,
        "supported": true_positive,
        "unsupported": true_negative,
        "false_positives": false_positive,
        "false_negatives": false_negative,
        "precision": round(unsupported_precision, 6),
        "recall": round(support_recall, 6),
        "accuracy": (
            0.0
            if total == 0
            else round((true_positive + true_negative) / total, 6)
        ),
        "failures": failures,
    }


def _default_cases() -> List[Dict[str, Any]]:
    """A small labelled set that pins the decision boundary.

    The fixtures are intentionally prose, not copied from the deterministic
    gateway, so the suite measures the rule rather than the fixture.
    """

    tea = {
        "memory_id": "mem_tea",
        "kind": "preference",
        "text": "The keeper prefers tea over coffee.",
        "selected": True,
        "rank": 1,
        "score": 0.9,
        "components": {"jaccard": 0.6, "importance": 0.7, "recency": 0.8},
        "matched_terms": ["tea", "coffee"],
        "reason": "matched 2 query terms",
    }
    city = {
        "memory_id": "mem_city",
        "kind": "fact",
        "text": "The keeper moved to Kyoto last spring.",
        "selected": True,
        "rank": 2,
        "score": 0.8,
        "components": {"jaccard": 0.5, "importance": 0.6, "recency": 0.7},
        "matched_terms": ["kyoto"],
        "reason": "matched 1 query term",
    }
    cat = {
        "memory_id": "mem_cat",
        "kind": "fact",
        "text": "The keeper adopted a cat named Miso.",
        "selected": True,
        "rank": 3,
        "score": 0.7,
        "components": {"jaccard": 0.4, "importance": 0.6, "recency": 0.7},
        "matched_terms": ["cat"],
        "reason": "matched 1 query term",
    }
    return [
        {
            "sentence": "You prefer tea over coffee.",
            "candidates": [tea],
            "expected_supported": True,
        },
        {
            "sentence": "You moved to Kyoto last spring.",
            "candidates": [city],
            "expected_supported": True,
        },
        {
            "sentence": "You adopted a cat named Miso.",
            "candidates": [cat],
            "expected_supported": True,
        },
        {
            "sentence": "You own three motorcycles in Osaka.",
            "candidates": [tea, city, cat],
            "expected_supported": False,
        },
        {
            "sentence": "You work as a marine biologist in Lisbon.",
            "candidates": [tea, city, cat],
            "expected_supported": False,
        },
        {
            "sentence": "You have two brothers and a sister.",
            "candidates": [tea, city, cat],
            "expected_supported": False,
        },
        {
            "sentence": "You won a chess tournament in Reykjavik.",
            "candidates": [tea, city, cat],
            "expected_supported": False,
        },
        {
            "sentence": "You prefer tea over coffee and moved to Kyoto last spring.",
            "candidates": [tea, city],
            "expected_supported": True,
        },
        {
            "sentence": "You adopted a cat named Miso in Kyoto.",
            "candidates": [cat, city],
            "expected_supported": True,
        },
        {
            "sentence": "You dislike tea and never drink coffee.",
            "candidates": [tea],
            "expected_supported": False,
        },
        {
            "sentence": "You moved to Kyoto to study marine biology.",
            "candidates": [city],
            "expected_supported": False,
        },
        {
            "sentence": "You adopted a dog named Rex last year.",
            "candidates": [cat],
            "expected_supported": False,
        },
        {
            "sentence": "You prefer tea over coffee because you grew up in Kyoto.",
            "candidates": [tea],
            "expected_supported": False,
        },
        {
            "sentence": "You adopted a cat named Miso and own three motorcycles.",
            "candidates": [cat],
            "expected_supported": False,
        },
        {
            "sentence": "You adopted a cat named Miso from a shelter.",
            "candidates": [cat],
            "expected_supported": True,
        },
        {
            "sentence": "You adopted two dogs from a shelter.",
            "candidates": [cat],
            "expected_supported": False,
        },
        {
            "sentence": "You told me that you prefer tea over coffee.",
            "candidates": [tea],
            "expected_supported": True,
        },
        {
            "sentence": "You visited Kyoto with your cousin last summer.",
            "candidates": [city],
            "expected_supported": False,
        },
        {
            "sentence": "You are learning to play the violin.",
            "candidates": [tea, city, cat],
            "expected_supported": False,
        },
        {
            "sentence": "You spent the winter in Buenos Aires.",
            "candidates": [tea, city, cat],
            "expected_supported": False,
        },
        {
            "sentence": "You moved to Kyoto last spring and you love it.",
            "candidates": [city],
            "expected_supported": True,
        },
        {
            # The default no-canon reply shape: a greeting prefix must not
            # swallow the factual clause that follows it.
            "sentence": "hi I remember: you prefer tea over coffee.",
            "candidates": [tea],
            "expected_supported": True,
        },
        {
            # A greeting with no terminal punctuation and more than one token
            # must not dilute the coverage of the clause it precedes.
            "sentence": "Good morning I remember: you prefer tea over coffee.",
            "candidates": [tea],
            "expected_supported": True,
        },
    ]


def run_grounding_suite() -> Dict[str, Any]:
    """Run the labelled grounding set and decide whether it passes."""

    report = evaluate_grounding(_default_cases())
    report["passed"] = report["precision"] >= 0.8 and report["cases"] > 0
    report["gate"] = "unsupported precision >= 0.8"
    return report


def format_grounding(report: Mapping[str, Any]) -> str:
    lines = [
        "grounding  precision={:.3f} recall={:.3f} accuracy={:.3f}".format(
            float(report.get("precision") or 0.0),
            float(report.get("recall") or 0.0),
            float(report.get("accuracy") or 0.0),
        ),
        "cases      {} ({} supported, {} unsupported, {} FP, {} FN)".format(
            report.get("cases", 0),
            report.get("supported", 0),
            report.get("unsupported", 0),
            report.get("false_positives", 0),
            report.get("false_negatives", 0),
        ),
    ]
    for failure in report.get("failures") or []:
        lines.append(
            "MISS       expected={} predicted={} {}".format(
                failure["expected_supported"],
                failure["predicted_supported"],
                failure["sentence"],
            )
        )
    lines.append("result     " + ("PASS" if report.get("passed") else "FAIL"))
    return "\n".join(lines)
