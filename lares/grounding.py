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
