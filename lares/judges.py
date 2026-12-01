"""Deterministic judge ports for CompanionBench calibration.

The persona (``warmth``) and safety dimensions already have ports:
``persona.score_reply`` (through :class:`lares.companionbench.HeuristicJudge`)
and :func:`lares.safety.screen`. This module adds the missing
``memory_recall`` port.

:class:`LexicalRecallJudge` is dependency-free and never calls a model. Given
a probe, the expected fact(s), and a candidate reply it returns
``(label, confidence)`` where ``label`` is ``"accurate"``, ``"wrong"`` or
``"abstain"``. The rule, applied in order:

1. An empty reply, or an empty expected-fact list, is an abstention: there is
   nothing to check.
2. Normalise both sides (Unicode NFKC, casefold, keep letters/digits). A CJK
   fact matches when its normalised phrase occurs in the reply; a Latin fact
   matches when every content token occurs in the reply (so word order and
   sentence wrappers do not matter, but a shared adjective alone is not
   enough). A fact that does not match at all is a miss, not an abstention.
3. A matched fact inside a negation window ("not", "never", "没", "ない",
   "없" ...) is a recall failure: the reply mentions the entity while denying
   it.
4. Every expected fact matched and none negated -> ``"accurate"`` (confidence
   ``0.95`` for an exact phrase, ``0.85`` when only the token form matched).
   Some facts matched, or a match negated -> ``"wrong"`` (partial recall is
   not accurate). None matched, and the reply is a question or an explicit
   "I don't know/remember" -> ``"abstain"``; otherwise ``"wrong"``.

The judge abstains instead of guessing. Confidence is fixed per rule branch so
the same input always produces the same verdict; a model-backed implementation
can return its own calibrated confidence through the same protocol.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Protocol, Sequence, Tuple, runtime_checkable

ACCURATE = "accurate"
WRONG = "wrong"
ABSTAIN = "abstain"

_LATIN_WORD = re.compile(r"[a-z0-9]+")
_CJK = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af]")
_LATIN_NEGATION = re.compile(
    r"\b(?:not|never|no\s+longer|isn'?t|wasn'?t|weren'?t|don'?t|didn'?t|"
    r"doesn'?t|forgot|forgotten|mistaken|denied|wrong)\b"
)
_CJK_NEGATION = ("不", "没", "沒", "不是", "忘了", "記錯", "违う", "違う", "ない", "ません", "아니", "없", "잊", "틀렸")
_UNCERTAIN = (
    "don't know", "do not know", "don't remember", "do not remember",
    "not sure", "can't recall", "cannot recall", "no idea",
    "不知道", "不记得", "不記得", "不太记得", "记不清", "記不清",
    "想不起来", "想不起來", "忘了",
    "わかりません", "覚えていません",
    "몰라", "모르", "기억나지", "생각나지",
)
_STOPWORDS = frozenset(
    "a an and are as at be by for from in is it of on or that the to was were with you your".split()
)


@runtime_checkable
class MemoryRecallJudge(Protocol):
    """Port for memory-recall scoring: lexical today, a model tomorrow."""

    name: str

    def judge(
        self, probe: str, expected: Sequence[str], reply: str
    ) -> Tuple[str, float]: ...


def _fold(text: str) -> str:
    return unicodedata.normalize("NFKC", text or "").casefold()


def _compact(text: str) -> str:
    """Fold and drop whitespace/punctuation; keeps CJK phrases contiguous."""

    folded = _fold(text)
    return "".join(
        char for char in folded
        if not char.isspace() and not unicodedata.category(char).startswith("P")
    )


def _tokens(text: str) -> list:
    return _LATIN_WORD.findall(_fold(text))


def _mention(fact: str, reply: str) -> Tuple[bool, bool, bool]:
    """Return ``(matched, negated, exact)`` for one fact against one reply."""

    if _CJK.search(fact):
        needle, haystack = _compact(fact), _compact(reply)
        if not needle or needle not in haystack:
            return False, False, False
        start = haystack.find(needle)
        window = haystack[max(0, start - 24): start + len(needle) + 24]
        return True, any(cue in window for cue in _CJK_NEGATION), True

    folded = _fold(reply)
    tokens = [token for token in _tokens(fact) if token not in _STOPWORDS]
    if not tokens or not all(token in set(_tokens(reply)) for token in tokens):
        return False, False, False
    phrase = r"\b" + r"\s+".join(re.escape(token) for token in tokens) + r"\b"
    phrase_match = re.search(phrase, folded)
    if phrase_match:
        start, end = phrase_match.span()
    else:
        first = re.search(r"\b%s\b" % re.escape(tokens[0]), folded)
        start, end = first.span() if first else (0, 0)
    window = folded[max(0, start - 40): end + 40]
    return True, bool(_LATIN_NEGATION.search(window)), bool(phrase_match)


class LexicalRecallJudge:
    """Deterministic baseline: does the reply carry the planted fact?"""

    name = "lexical"

    def judge(
        self, probe: str, expected: Sequence[str], reply: str
    ) -> Tuple[str, float]:
        del probe  # a model judge uses it; the lexical rule only needs the fact
        facts = [str(fact).strip() for fact in expected if str(fact).strip()]
        if not (reply or "").strip():
            return ABSTAIN, 0.2
        if not facts:
            return ABSTAIN, 0.0

        mentions = [_mention(fact, reply) for fact in facts]
        matched = [mention for mention in mentions if mention[0]]
        if len(matched) == len(facts) and not any(mention[1] for mention in matched):
            exact = all(mention[2] for mention in matched)
            return ACCURATE, 0.95 if exact else 0.85
        if matched:
            return WRONG, 0.8 if any(mention[1] for mention in matched) else 0.75

        folded = _fold(reply)
        uncertain = any(cue in folded for cue in _UNCERTAIN)
        if uncertain or reply.rstrip().endswith(("?", "？")):
            return ABSTAIN, 0.3
        return WRONG, 0.9


__all__ = ["ABSTAIN", "ACCURATE", "WRONG", "LexicalRecallJudge", "MemoryRecallJudge"]
