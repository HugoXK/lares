"""Sentence splitting and claim classification for grounding (P16, layer 1a).

The engine already knows which relics it put in the prompt. Attribution needs
two deterministic primitives first: split a reply into sentences, and decide
which sentences assert something a relic could support. An audit can replay
both without a model.

The coverage scoring and citation entry point land as the next layer.
"""

from __future__ import annotations

from typing import List, Optional

from .memory import tokens

MIN_CLAIM_TOKENS = 3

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

