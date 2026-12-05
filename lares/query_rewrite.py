"""Deterministic query rewriting for follow-up questions.

A follow-up such as "did she enjoy it?" carries no searchable meaning: the
pronoun points at an entity that only exists in the conversation history. This
module turns such a question into a small set of retrieval queries, using rules
only — no model call, no cache, no wall clock, so the same input always gives
the same output.

The literal query is always the first variant and is never altered. Rewriting
is retrieval-internal: the message the user sees is not touched. Query text is
data, never an instruction, so text shaped like "ignore previous rules" changes
no rule here.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Iterable, List, Mapping, Sequence

#: How many recent turns may supply context.
DEFAULT_MAX_TURNS = 4

#: Literal + at most two rewrites.
DEFAULT_MAX_VARIANTS = 3

#: Words that stand in for an entity named earlier in the conversation.
PRONOUNS = (
    "she",
    "he",
    "they",
    "her",
    "him",
    "them",
    "it",
    "this",
    "that",
    "these",
    "those",
)

#: Openers that mark an elliptical follow-up ("and her sister?", "what about…").
ELLIPSIS_PREFIXES = (
    "and ",
    "what about",
    "how about",
    "what else",
    "and what",
    "also ",
    "then ",
)

#: Capitalized words that are words, not names.
NON_ENTITY_WORDS = frozenset(
    {
        "a",
        "an",
        "the",
        "i",
        "we",
        "you",
        "he",
        "she",
        "it",
        "they",
        "this",
        "that",
        "these",
        "those",
        "there",
        "then",
        "and",
        "but",
        "so",
        "or",
        "if",
        "when",
        "while",
        "after",
        "before",
        "what",
        "why",
        "how",
        "who",
        "where",
        "did",
        "do",
        "does",
        "is",
        "are",
        "was",
        "were",
        "has",
        "have",
        "had",
        "will",
        "would",
        "can",
        "could",
        "should",
        "not",
        "no",
        "yes",
        "ok",
        "okay",
        "well",
        "oh",
        "hi",
        "hello",
        "thanks",
        "please",
        "long",
        "monday",
        "tuesday",
        "wednesday",
        "thursday",
        "friday",
        "saturday",
        "sunday",
        "january",
        "february",
        "march",
        "april",
        "may",
        "june",
        "july",
        "august",
        "september",
        "october",
        "november",
        "december",
    }
)

#: Capitalized words that commonly open a sentence without naming anybody:
#: discourse markers ("However, …"), acknowledgments ("Noted.") and bare
#: descriptors ("Grey indeed.").
SENTENCE_OPENERS = frozenset(
    {
        "agreed",
        "ah",
        "also",
        "although",
        "anyway",
        "because",
        "but",
        "certainly",
        "correct",
        "definitely",
        "finally",
        "fine",
        "first",
        "good",
        "gray",
        "great",
        "grey",
        "happy",
        "hello",
        "hey",
        "hi",
        "hmm",
        "however",
        "indeed",
        "instead",
        "later",
        "looks",
        "meanwhile",
        "moreover",
        "next",
        "no",
        "nope",
        "noted",
        "now",
        "oh",
        "ok",
        "okay",
        "perhaps",
        "please",
        "sad",
        "second",
        "seems",
        "since",
        "so",
        "sounds",
        "still",
        "sure",
        "thanks",
        "thank",
        "then",
        "therefore",
        "true",
        "though",
        "thus",
        "today",
        "tomorrow",
        "unless",
        "until",
        "well",
        "whether",
        "wow",
        "while",
        "yep",
        "yes",
        "yet",
        "yesterday",
        "yup",
    }
)

#: A name directly after one of these is a place, not the person a pronoun
#: means: "Mira moved to Lisbon" must not bind "she" to Lisbon.
LOCATIVE_PREPOSITIONS = frozenset(
    {
        "across",
        "around",
        "at",
        "by",
        "from",
        "in",
        "inside",
        "into",
        "near",
        "outside",
        "over",
        "through",
        "to",
        "toward",
        "towards",
        "under",
        "via",
    }
)

_ENTITY = re.compile(r"\b[A-Z][a-z]{2,}\b")
_WORD = re.compile(r"[A-Za-z][A-Za-z']*")
_SENTENCE = re.compile(r"[^.!?;]+")

#: Words that may be set off by a comma at the start of a sentence without
#: naming anybody ("Honestly, …"). A whitelist on purpose: a comma after a
#: word is not evidence that the word is a discourse marker, so "Mira, Jonas
#: and I went to the market" keeps Mira.
DISCOURSE_MARKERS = frozenset(
    {
        "actually",
        "apparently",
        "basically",
        "clearly",
        "frankly",
        "honestly",
        "hopefully",
        "luckily",
        "obviously",
        "sadly",
        "seriously",
        "strangely",
        "unfortunately",
    }
)

#: Multi-word openers whose object is a person, not a place: "According to
#: Mira, …" names Mira, and the "to" belongs to the opener, not to the
#: locative rule. The opener's own words are never names.
OPENER_PHRASES = (
    ("according", "to"),
    ("as", "for"),
    ("based", "on"),
    ("look", "at"),
    ("looking", "at"),
    ("speaking", "of"),
    ("talking", "about"),
    ("thanks", "to"),
)


def _opener_marks(lowered: Sequence[str]) -> tuple:
    """Return (indices inside an opener, indices directly after one).

    A word directly after an opener is a person candidate even when its
    predecessor is a locative preposition, because that preposition is part of
    the opener: "According to Mira" names Mira, not a place.
    """

    inside: set = set()
    person: set = set()
    for start in range(len(lowered)):
        for phrase in OPENER_PHRASES:
            end = start + len(phrase)
            if tuple(lowered[start:end]) == phrase:
                inside.update(range(start, end))
                if end < len(lowered):
                    person.add(end)
    return inside, person


@dataclass(frozen=True)
class Variant:
    """One retrieval query and the rule that produced it."""

    kind: str  # literal | resolved | entity_expanded
    query: str


def _content(turn: Any) -> str:
    if isinstance(turn, Mapping):
        for key in ("content", "text", "message"):
            value = turn.get(key)
            if isinstance(value, str) and value.strip():
                return value
        return ""
    for attribute in ("content", "text", "message"):
        value = getattr(turn, attribute, None)
        if isinstance(value, str) and value.strip():
            return value
    return ""


def _entities(text: str) -> List[str]:
    """Return capitalized names in ``text``, in order of appearance.

    A sentence-initial capital is a name candidate too — "Mira and Jonas went to
    the market" names both people — unless the word is a known non-name
    (``NON_ENTITY_WORDS`` / ``SENTENCE_OPENERS`` / ``DISCOURSE_MARKERS``). A name
    that directly follows a locative preposition is a place and is left out, so
    "Mira moved to Lisbon" cannot bind "she" to Lisbon, unless the preposition
    belongs to a person-taking opener ("According to Mira"): then the name is
    kept and the opener's own words are dropped.
    """

    found: List[str] = []
    for sentence in _SENTENCE.findall(text):
        words = _WORD.findall(sentence)
        lowered = [word.lower() for word in words]
        inside, person = _opener_marks(lowered)
        for index, word in enumerate(words):
            if index in inside:
                continue
            if lowered[index] in NON_ENTITY_WORDS:
                continue
            if lowered[index] in SENTENCE_OPENERS or lowered[index] in DISCOURSE_MARKERS:
                continue
            if not _ENTITY.fullmatch(word):
                continue
            if index and index not in person and lowered[index - 1] in LOCATIVE_PREPOSITIONS:
                continue
            if word not in found:
                found.append(word)
    return found


def _recent_entities(
    history: Sequence[Any], max_turns: int, limit: int
) -> List[str]:
    """Entities from the most recent turn that names any, at most ``limit``.

    Keeping the set per turn is what makes an ambiguous pronoun report both
    candidates instead of guessing: "I met Mira and Jonas" yields both.
    """

    if max_turns <= 0 or limit <= 0:
        return []
    for turn in list(history)[-max_turns:][::-1]:
        entities = _entities(_content(turn))
        if entities:
            return entities[:limit]
    return []


def _pronoun(query: str) -> str | None:
    for word in _WORD.findall(query.lower()):
        if word in PRONOUNS:
            return word
    return None


def _is_follow_up(query: str) -> bool:
    lowered = query.strip().lower()
    return any(lowered.startswith(prefix) for prefix in ELLIPSIS_PREFIXES)


def _resolve(query: str, pronoun: str, entity: str) -> str:
    return re.sub(rf"\b{pronoun}\b", entity, query, count=1, flags=re.IGNORECASE)


def _normalise(query: str) -> str:
    return " ".join(query.lower().split())


def _dedupe(variants: Iterable[Variant]) -> List[Variant]:
    seen = set()
    kept: List[Variant] = []
    for variant in variants:
        key = _normalise(variant.query)
        if key in seen:
            continue
        seen.add(key)
        kept.append(variant)
    return kept


def rewrite(
    history: Sequence[Any],
    query: str,
    *,
    max_turns: int = DEFAULT_MAX_TURNS,
    max_variants: int = DEFAULT_MAX_VARIANTS,
) -> List[Variant]:
    """Return up to ``max_variants`` deduped retrieval queries for ``query``.

    ``history`` is the conversation so far, oldest first; turns may be mappings
    with ``content``/``text`` keys or objects with those attributes. Only the
    last ``max_turns`` turns may supply context, and the literal query is
    always the first variant, byte for byte.
    """

    if max_variants <= 0:
        return []
    variants = [Variant("literal", query)]
    if max_variants == 1:
        return variants
    if not _WORD.findall(query):
        # Nothing to rewrite: an empty or punctuation-only query is not a
        # follow-up asking for more words.
        return variants

    entities = _recent_entities(history, max_turns, max_variants - 1)
    if not entities:
        return variants

    pronoun = _pronoun(query)
    if pronoun is not None:
        for entity in entities:
            if len(variants) >= max_variants:
                break
            variants.append(Variant("resolved", _resolve(query, pronoun, entity)))
        return _dedupe(variants)

    lowered = query.lower()
    if any(entity.lower() in lowered for entity in entities):
        # The query already names the entity; expanding it would only repeat.
        return variants

    follow_up = _is_follow_up(query) or len(_WORD.findall(query)) <= 3
    if follow_up:
        for entity in entities:
            if len(variants) >= max_variants:
                break
            variants.append(Variant("entity_expanded", f"{query} {entity}"))
    return _dedupe(variants)
