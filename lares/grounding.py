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

# A sentence needs two distinct content tokens to make a factual claim, counted
# as a set: "Tea tea tea." repeats one token and asserts nothing, while
# "Mira lied." / "I like tea." are real two-token assertions the gate of three
# dropped silently (#288 review B2).
MIN_CLAIM_TOKENS = 2

_SENTENCE_TERMINATORS = ".!?。！？"

# A "." inside "3.5", "Dr." or "e.g." does not end a sentence: splitting there
# leaves a one-token fragment that is then scored as a false unsupported claim
# (#288 review B1).
_ABBREVIATIONS = frozenset((
    "dr", "mr", "mrs", "ms", "prof", "sr", "jr", "st", "vs", "etc",
    "approx", "fig", "dept", "no",
))


def _period_closes_sentence(text: str, index: int) -> bool:
    """Whether the ``.`` at ``index`` ends a sentence."""

    before = text[index - 1] if index else ""
    after = text[index + 1] if index + 1 < len(text) else ""
    if before.isdigit() and after.isdigit():
        return False
    if before == "." or after == ".":
        return False
    word = ""
    cursor = index - 1
    while cursor >= 0 and text[cursor].isalpha():
        word = text[cursor] + word
        cursor -= 1
    lowered = word.lower()
    if lowered in _ABBREVIATIONS:
        return False
    abbreviation_shape = (
        (cursor >= 0 and text[cursor] == ".")
        or (after.isalpha() and text[index + 2:index + 3] == ".")
    )
    if len(lowered) == 1 and abbreviation_shape:
        # "e.g." / "i.e.": the trailing single letter is part of the abbreviation.
        return False
    return True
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
# A request frame runs from the imperative verb to the clause it introduces
# ("Tell me: ..."), or straight to a subject pronoun ("Tell me you had a dog").
# The clause behind the frame is scored like any claim; an imperative with no
# clause behind it stays a request and must not downgrade a reply (#288 B3).
_FRAME_OBJECTS = frozenset(("me", "us", "him", "her", "them", "you"))
_WH_WORDS = frozenset((
    "what", "when", "where", "who", "whom", "whose", "why", "how", "which",
))
_SUBJECT_STARTS = frozenset((
    "i", "you", "we", "he", "she", "they", "it",
    "my", "your", "his", "her", "their", "our", "its",
))
# Phatic sentences stay pleasantries even at two tokens: "I'm here." asserts
# nothing a relic could support (#288 review B2 must not turn pleasantries
# into claims).
_PHATIC_TOKENS = frozenset((
    "here", "there", "back", "now", "ok", "okay", "fine", "good", "well",
    "ready", "sure", "yes", "no", "hi", "hello", "hey", "thanks", "thank",
    "bye", "goodbye", "morning", "night", "day", "again", "too", "so",
    "i", "i'm", "am", "you're", "it's", "we're", "glad", "nice", "great",
))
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

    Deterministic so an audit can replay it; newlines are hard boundaries, and
    decimals, abbreviations and quoted speech stay inside their sentence.
    """

    sentences: List[str] = []
    start = 0
    in_quote = False
    for index, char in enumerate(text or ""):
        if char == '"':
            in_quote = not in_quote
        boundary = char == "\n" or (char in _SENTENCE_TERMINATORS and not in_quote)
        if boundary and char == "." and not _period_closes_sentence(text, index):
            boundary = False
        if boundary:
            piece = text[start:index + 1].strip()
            if piece:
                sentences.append(piece)
            start = index + 1
    tail = (text or "")[start:].strip()
    if tail:
        sentences.append(tail)
    return sentences


def _peel_imperative(text: str) -> Optional[str]:
    """The clause an imperative sentence asks the reply to assert, or ``None``.

    ``Tell me: you had a dog in Lisbon.`` and ``Tell me you had a dog`` assert
    something, so the frame is peeled and the clause is scored. ``Tell me how
    today felt.`` and ``Tell me a story.`` ask rather than assert and stay free.
    """

    opener, _, clause = text.partition(":")
    if clause and opener.split()[0].lower().strip(",:;.!?") in _IMPERATIVE_OPENERS:
        if clause.strip():
            return clause.strip()
    words = text.split()
    rest = words[1:]
    while rest and rest[0].lower().strip(",:;.!?") in _FRAME_OBJECTS:
        rest = rest[1:]
    if not rest:
        return None
    head = rest[0].lower().strip(",:;.!?")
    head = head.split("'")[0].split("\u2019")[0]
    if head in _WH_WORDS or head in _IMPERATIVE_OPENERS:
        return None
    if head in _SUBJECT_STARTS:
        return " ".join(rest)
    return None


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
        content = set(tokens(text))
        if content <= _PHATIC_TOKENS:
            return None
        if len(content) < MIN_CLAIM_TOKENS:
            # Counted as a set: "Tea tea tea." repeats one token and asserts
            # nothing, while "I like tea." is a two-token assertion
            # (#288 review B2).
            return None
        words = text.split()
        lowered = [word.lower().strip(",:;.!?。！？") for word in words]
        if lowered[0] in _IMPERATIVE_OPENERS:
            text = _peel_imperative(text)
            if text is None:
                return None
            continue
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

