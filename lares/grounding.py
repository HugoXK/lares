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
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from .memory import tokens

# A sentence needs enough distinct content tokens to make a factual claim.
# Counted as a set: "Tea tea tea." repeats one token and asserts nothing, while
# "Mira lied." is a real two-token assertion the old gate of three dropped
# silently (#281 review F4/F7).
MIN_CLAIM_TOKENS = 2

# Fraction of a sentence's content tokens that must occur in the supporting
# relic. Above `SUPPORT_THRESHOLD` is supported; below `AMBIGUOUS_FLOOR` is
# unsupported; the band in between is what a judge (when configured) sees.
SUPPORT_THRESHOLD = 0.6
AMBIGUOUS_FLOOR = 0.3

MAX_CITATIONS_PER_SENTENCE = 2
GROUNDING_POLICY = "token-coverage"
GROUNDING_POLICY_VERSION = "4"

_SENTENCE_TERMINATORS = ".!?。！？"
# Imperatives ask for something instead of asserting it, so they are not
# scored. Greetings are peeled off before the test instead of exempting the
# whole sentence: the default no-canon engine answers a memory question with
# "hi I remember: ...", and that clause is a declarative claim.
_IMPERATIVE_OPENERS = frozenset(("tell", "say", "let", "please", "share"))
# "I remember: ..." is a recall frame, not an assertion. Once a clause must be
# carried token for token, charging the frame verb against the relic would turn
# the shipped reply shape into a false negative (#281 round 4).
_RECALL_SUBJECTS = frozenset(("i", "we"))
_RECALL_VERBS = frozenset(("remember", "recall"))
# Reported speech ("you told me that ...", "she said ...") is a frame too: the
# words before the clause say who reported it, not what is claimed. Charging
# "told" against the relic turned a fully carried clause into a false negative;
# the frame is peeled and the clause behind it is scored normally. Only a
# closed subject/verb/object list is peeled, so an unrelated verb cannot hide
# content by looking like reporting.
_REPORTING_SUBJECTS = frozenset(("i", "we", "you", "he", "she", "they"))
_REPORTED_SPEECH_VERBS = frozenset(
    ("told", "said", "says", "mention", "mentioned")
)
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


# Titles and units that can be followed by a name inside one sentence. Only a
# word from this set, followed by a capitalised continuation, keeps the period
# open: "Dr. Mira moved to Lisbon." is one sentence, while "etc." and "no" --
# which are ordinary sentence-final words -- always end theirs. Carrying them
# in an unconditional set merged "We have tea, coffee, etc. Do you want some?"
# into a single piece that then ends in "?", so `claim_remainder` returned
# ``None`` and the declarative claim in front of the question vanished from the
# score: a fail-open of the exact kind the claim gate exists to stop (#288
# review B1/1).
_ABBREVIATIONS = frozenset((
    "dr", "mr", "mrs", "ms", "prof", "sr", "jr", "st", "vs",
    "approx", "fig", "dept",
))


def _period_closes_sentence(text: str, index: int) -> bool:
    """Whether the ``.`` at ``index`` ends a sentence (#281 review F5).

    Decimals ("3.5"), ellipses ("...") and a title abbreviation followed by a
    capitalised word ("Dr.", "St.") are not boundaries. A period after a
    word that is an ordinary English word ("etc.", "no.") is a boundary even
    when the next sentence starts with a capital, because suppressing it
    deletes the claim in front of a following question (#288 review B1/1).
    An ellipsis that split the sentence would leave the residue after it
    behind as a one-token non-claim and certify the first half at full
    coverage (#281 round 4).
    """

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
    rest = text[index + 1:].lstrip()
    follows = rest[:1]
    if lowered in _ABBREVIATIONS:
        # An ordinal ("1st", "2nd") is a sentence end, not a title: the
        # abbreviation set must not swallow it (#288 review B1/2).
        if cursor >= 0 and text[cursor].isdigit():
            return True
        # An abbreviation is not a sentence end while the next token still
        # belongs to its phrase: "Fig. 3" / "See fig. 3" (a number) and
        # "Dr. mira" (a lowercase word). Splitting there turned one claim into
        # a fragment plus a lowercase tail, and the claim lost its citation
        # (the `#289` grounded -> unsupported regression).
        if follows.isdigit() or (follows.isalpha() and follows.islower()):
            return False
        return not follows.isupper()
    # A capitalised numbered title ("No. 5 is closed.") continues its phrase;
    # the sentence-final word "no" ("I said no. Then I left.") still ends it,
    # which is why "no" stays out of the unconditional set above.
    if word == "No" and follows.isdigit():
        return False
    abbreviation_shape = (
        (cursor >= 0 and text[cursor] == ".")
        or (after.isalpha() and text[index + 2:index + 3] == ".")
    )
    if len(lowered) == 1 and abbreviation_shape:
        # "e.g." / "i.e.": the trailing single letter is part of the abbreviation.
        return False
    return True


def split_sentences(text: str) -> List[str]:
    """Split a reply into sentences, keeping terminal punctuation.

    Deterministic so an audit can replay it; newlines are hard boundaries, and
    decimals, abbreviations and quoted speech stay inside their sentence.
    """

    sentences: List[str] = []
    start = 0
    in_quote = False
    for index, char in enumerate(text or ""):
        # Models emit curly double quotes far more often than ASCII ones, and
        # toggling on ``"`` alone split 'She said “Go. Now.” and left.' inside
        # the quotation: the first half was scored as a claim and the tail was
        # charged as a fragment (#288 review F2/2).
        if char in '"“”':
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


# A request frame runs from the imperative verb to the clause it introduces:
# "Tell you what, you own ..." / "Please note you own ..." / "Say, you own ...".
# Phatic sentences stay pleasantries even at two tokens: "I'm here." asserts
# nothing a relic could support. Entries are compared against ``tokens()``
# output, not against the raw word: ``tokens()`` stems "It's" to ``it'``
# (``memory._stem`` drops the trailing "s"), so the bare ``"it's"`` entry could
# never match and "It's good." / "It's fine." / "It's here." were scored as
# claims -- a fail-closed error, but a false one (#288 review B2/3).
_PHATIC_TOKENS = frozenset((
    "here", "there", "back", "now", "ok", "okay", "fine", "good", "well",
    "ready", "sure", "yes", "no", "hi", "hello", "hey", "thanks", "thank",
    "bye", "goodbye", "morning", "night", "day", "again", "too", "so",
    "i", "i'm", "am", "you're", "it'", "we're", "glad", "nice", "great",
))
_SUBJECT_WORDS = frozenset(
    ("i", "you", "we", "they", "he", "she", "my", "your", "his", "her", "their", "our")
)
# A clause behind an imperative opener is declarative when it carries a finite
# verb. Recognising the clause by that verb -- instead of by a subject whitelist
# -- is what stops the next fail-open: "Tell me it is raining." has the same
# shape as "Tell me you were asleep.", but "it" was not a listed subject, so
# `_peel_frame` returned ``(None, False)`` and the whole sentence vanished from
# the claim count (#281 round 7, Lead 7343000121).
_FINITE_VERBS = frozenset((
    "am", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did",
    "will", "would", "shall", "should", "can", "could", "may", "might",
    "must",
))
_CONTRACTION_AUXILIARIES = frozenset(("s", "re", "m", "ve", "d", "ll"))
# The imperative's object belongs to the request, not to the clause behind it:
# "Tell me | it is raining."  Only object pronouns sit between the opener and
# the clause, so this is the grammatical object, not a content-word whitelist.
_FRAME_OBJECTS = frozenset(("me", "us", "him", "her", "them", "you", "yourself"))

# Adverbs that describe *how* someone spoke and add no predicate of their own
# ("Tell me he quickly said.", "he said honestly."). Only five manner-of-
# speaking words live here. Degree and veridical words -- "truly", "seriously",
# "really", "actually" -- are content: "he truly said" asserts more than "he
# said", and a set that calls them manner would free the clause (round 15 B1;
# the earlier set still carried "truly"/"seriously" while its comment claimed
# manner-only). The list only ever keeps a clause a claim when it misses a
# word, so it cannot open the hole the round-11 guard closed (#281 round 11 F2).
_FRAME_ADVERBS = frozenset((
    "quickly",
    "slowly",
    "honestly",
    "candidly",
    "frankly",
))

# Frequency and time adverbs are content, not frame noise: "he lied twice" and
# "he died later" say more than "he lied" and "he died", and "he said then"
# carries *when* the speaking happened. They are skipped on neither side of the
# verb, so the clause stays a claim (round 15 B1: "then"/"really"/"actually"
# were still in the aliased set and freed "Tell me he said then.").
#
# Claim layer only, and that is the honest limit of this guard: the support
# scorer does not yet require the relic to carry the time word, because
# "then" is a stopword there (``lares/memory.py``), so
# "Mira is a doctor. He said then." is still certified by a relic "He said.".
# The gap is recorded in the ADR-equivalent comment here and in the round-15
# review thread; the real fix is a follow-up card after the freeze (Lead
# ruling 2026-12-02T18:04Z). Do not read a green suite here as proof that the
# time word is scored.
_TRAILING_FRAME_ADVERBS = _FRAME_ADVERBS

# A reporting verb names the act of speaking and carries no predicate of its
# own: "Tell me he said." asks for the words, it does not assert anything a
# relic can contradict. Every other bare verb is content -- "he resigned",
# "it rained", "he lied twice" assert something about the subject -- so the
# clause stays a claim even when no object follows it (#281 round 12, seat 1
# F1: dropping one token without checking that it reports also dropped an
# intransitive predicate and certified "Tell me he resigned." as grounded
# while no relic supported it). "agree" is not here: agreement is a state, not
# an act of speaking, so "they agreed" stays a claim (round 15 F2). The list is
# deliberately narrower than the round-13 order: ask/answer/claim/deny/admit/
# insist are left out too, so a clause built on one of them stays a claim. That is the fail-closed side of the
# contract -- a verb missing from this set can only keep a clause charged, it
# cannot free an assertion (#281 round 14, security anchor N1).
_REPORTING_VERBS = frozenset((
    "say",
    "says",
    "saying",
    "said",
    "tell",
    "tells",
    "telling",
    "told",
    "mention",
    "mentions",
    "mentioned",
    "explain",
    "explains",
    "explained",
    "repeat",
    "repeats",
    "repeated",
    "add",
    "adds",
    "added",
    "reply",
    "replies",
    "replied",
    "note",
    "notes",
    "noted",
    "state",
    "states",
    "stated",
    "confirm",
    "confirms",
    "confirmed",
    "comment",
    "comments",
    "commented",
))
# An embedded question is still a request even though it carries a finite verb:
# "Tell me how today felt." asks, it does not assert.
_WH_WORDS = frozenset((
    "how", "what", "when", "where", "which", "who", "whom", "whose", "why",
))


def _subject_word(word: str) -> str:
    """The subject a token names: ``I'm`` -> ``i``, ``you’re`` -> ``you``.

    A contraction is a subject plus an auxiliary. The apostrophe split is the
    rule, not a list of spellings: without it ``Tell me I'm a marine
    biologist.`` had no subject after "Tell", the whole sentence was peeled as
    a request and the assertion behind the frame never reached the claim test
    (#281 round 6, B2).
    """

    for separator in ("'", "\u2019"):
        if separator in word:
            return word.split(separator, 1)[0]
    return word


def _is_finite_verb(word: str) -> bool:
    """Whether ``word`` can carry a declarative clause (a finite verb form)."""

    if not word:
        return False
    if word in _NEGATIONS:
        # isn't / don't / won't / cannot: a negated auxiliary is a finite verb.
        return True
    if word in _FINITE_VERBS:
        return True
    for separator in ("'", "\u2019"):
        if separator in word:
            # "that's" -> that + is: a contraction of a subject and a
            # finite auxiliary. The apostrophe split is the rule, not a
            # spelling list (same rule as `_subject_word`).
            return word.split(separator, 1)[1] in _CONTRACTION_AUXILIARIES
    # Finite lexical forms without a lexicon: past tense ("rained") and
    # third person singular ("owns"). "ss"/"us" endings are not verbs.
    return word.endswith("ed") or (
        word.endswith("s") and not word.endswith(("ss", "us"))
    )


def _own_subject(text: str) -> Optional[str]:
    """The subject a clause names for itself, or ``None``.

    A clause with its own subject and a finite verb is an assertion even when
    its only content token is a phatic word (``He is back.``) or when the verb
    is the copula (``He is a doctor.``). Such a clause must be scored instead of
    dropped as a pleasantry, and it must keep its subject guard: a third-person
    pronoun may not borrow a relic that names someone else (#281 round 9).

    First- and second-person pleasantries (``I'm here.``, ``You're back.``)
    stay free: they are about the two speakers, not a third party.
    """

    words = [word for word in _plain_words(text) if word]
    if not words:
        return None
    subject = _subject_word(words[0])
    if subject in _POSSESSIVES and len(words) > 1:
        subject = _subject_word(words[1])
    if subject in ("i", "we", "you"):
        return None
    named = (
        subject in _SUBJECT_PRONOUNS
        or subject in _POSSESSIVES
        or (text or "").lstrip()[:1].isupper()
    )
    if not named:
        return None
    # A contraction in the first word ("it's", "they're", "she's") carries the
    # finite auxiliary in the same token as the subject.
    if _is_finite_verb(words[0]) and ("'" in words[0] or "\u2019" in words[0]):
        return subject
    if any(_is_finite_verb(word) for word in words[1:]):
        return subject
    return None


def _declarative_start(rest: Sequence[str]) -> Optional[int]:
    """Where the assertion behind an imperative opener begins, or ``None``.

    ``rest`` starts right after the opener. The operator's object ("me", "us")
    belongs to the request, so the assertion starts after it. Everything else
    is an assertion candidate: the claim gate that follows is what rejects a
    pure request, so the default is fail-closed and every exemption is a rule
    (the question mark above, and an embedded question here). Recognising the
    clause by a list of finite verbs was the round-7 escape hatch: "ate" and
    "left" carry "Tell me the dog ate it." with no copula and no auxiliary, so
    a verb list left the clause out of ``claims`` and the reply grounded
    (#281 round 8, Lead 7343772239).
    """

    index = 0
    while index < len(rest) and _subject_word(rest[index]) in _FRAME_OBJECTS:
        index += 1
    if index >= len(rest):
        return None
    if rest[index] in _WH_WORDS:
        # "Tell me how today felt." asks; it does not assert.
        return None
    return index


def _request_frame_length(rest: Sequence[str]) -> Optional[int]:
    """Tokens between an imperative opener and the clause it introduces.

    ``None`` when no clause follows: "Tell me how today felt." is a request.
    The first rule keeps the shipped opener shapes ("Please note you own ...")
    working by starting the clause at its subject; the fallback catches a
    declarative clause whose subject is not in `_SUBJECT_WORDS`
    ("Tell me it is raining.", #281 round 7).
    """

    words = [word.lower().strip(",:;.!?。！？") for word in rest]
    index = 0
    while index < len(words) and _subject_word(words[index]) in _FRAME_OBJECTS:
        index += 1
    # The first head after the frame decides what follows it: a subject opens
    # an assertion, a wh word opens an embedded question. Anything that is
    # neither -- an adverb, an interjection, a discourse particle -- carries no
    # head of its own, so it is skipped. That is the rule, not a list of
    # adverbs: "Tell me honestly what he said." is a question, and so is any
    # "Tell me <modifier> what ..." that a later list would have missed
    # (#281 round 11).
    for offset in range(index, len(words)):
        word = words[offset]
        if _subject_word(word) in _SUBJECT_WORDS:
            return offset
        if word in _WH_WORDS and not str(rest[offset]).endswith(","):
            # A wh-clause is a question, not an assertion, even when the words
            # behind the wh word are a pronoun subject plus a finite verb:
            # "Tell me what he said." must stay free instead of scoring
            # "he said." as a claim, which two contradictory memories could
            # both certify at 1.0 (#281 round 9, R3 F1 / R1 B1). A comma marks
            # a discourse phrase ("Tell you what, you own ..."), where the
            # clause after the comma is still an assertion.
            return None
    return _declarative_start(words)


def _framed_clause_has_content(text: str) -> bool:
    """Whether a clause behind a request frame says anything a relic can carry.

    A clause made only of its subject and a finite verb ("he said.", "they
    agreed.") names no predicate: every relic that merely mentions the verb
    carries it, including two that contradict each other, so certifying it
    proves nothing (#281 round 11).

    Only the subject and that one reporting verb are removed. Everything else
    is content -- an object pronoun ("he hit her"), an object noun ("he visited
    Paris", "he said birds"), a negation ("he said no", "he said nothing"), a
    time/frequency/focus adverb ("he lied twice", "he died later", "he said
    then", "he only said"), a degree adverb ("he truly said", "he said
    seriously") and a manner adverb once it follows the verb ("he said quickly"
    is the single free shape behind it). The claim this guard makes is narrow:
    such a clause stays a claim. It does not promise that support scoring
    requires the time or degree word -- it does not yet (see
    ``_TRAILING_FRAME_ADVERBS``). The verb is matched once, never by sweeping
    word forms:
    ``_is_finite_verb`` accepts every word ending in "ed" or "s", so stripping
    by form would drop "birds", "Paris" and "concerns" and swallow a real
    assertion (#281 round 11, T3 seat 1 F1). A closed list of manner adverbs
    may stand on either side of the verb ("he quickly said", "he said
    quickly"); a word missing from that list only keeps the clause a claim, it
    cannot hide one.
    """

    words = [word for word in _plain_words(text) if word]
    if not words:
        return False
    head = _subject_word(words[0])
    if head not in _SUBJECT_PRONOUNS:
        # "the dog ate it", "my sister called", "someone called", "nothing is
        # wrong": a subject that is not a personal pronoun -- including one
        # built on a possessive -- names something of its own, so the clause
        # keeps content even when the rest is a bare verb. Only a personal
        # pronoun can be satisfied by any relic that mentions the same verb.
        return True
    contracted = "'" in words[0] or "\u2019" in words[0]
    rest = words[1:]
    if contracted:
        # "she's here": the subject already carries its auxiliary, so every
        # token behind it is content.
        return bool([word for word in rest if word not in _FRAME_ADVERBS])
    index = 0
    while index < len(rest) and rest[index] in _FRAME_ADVERBS:
        index += 1  # "he quickly said": the adverb is not the verb
    if index >= len(rest):
        return False
    # Drop the one verb, and keep everything behind it: "he said" has nothing
    # left, while "he hit her", "he visited Paris" and "he said no" keep an
    # object or a negation, which is content even when it looks like a verb.
    # A bare verb is empty only when it *reports*: "he resigned", "it rained"
    # and "he lied" are assertions of their own, so they stay claims (#281
    # round 12, seats 1+2).
    remaining = [
        word for word in rest[index + 1 :] if word not in _TRAILING_FRAME_ADVERBS
    ]
    if remaining:
        return True
    return rest[index] not in _REPORTING_VERBS


def _peel_frame(sentence: str) -> Tuple[Optional[str], bool]:
    """``sentence`` without its frames, and whether a request frame was peeled."""

    text = (sentence or "").strip()
    framed = False
    while text:
        if text.endswith(("?", "？")):
            return None, False
        words = text.split()
        lowered = [word.lower().strip(",:;.!?。！？") for word in words]
        consumed = 1 if lowered[0] in _GREETING_OPENERS else 0
        if not consumed:
            for phrase in _GREETING_PHRASES:
                if tuple(lowered[: len(phrase)]) == phrase:
                    consumed = len(phrase)
                    break
        if not consumed and lowered[0] in _IMPERATIVE_OPENERS:
            # An imperative opener asks for something; it must not exempt the
            # assertion that follows it (#281 review B1c). Peel the request
            # frame and score from the first subject it introduces.
            frame = _request_frame_length(words[1:])
            if frame is None:
                return None, False
            consumed = 1 + frame
            framed = True
        if (
            not consumed
            and len(lowered) > 2
            and lowered[0] in _RECALL_SUBJECTS
            and lowered[1] in _RECALL_VERBS
        ):
            # Peel the frame and keep scoring the claim it introduces.
            consumed = 2
        if (
            not consumed
            and len(lowered) > 2
            and lowered[0] in _REPORTING_SUBJECTS
            and lowered[1] in _REPORTED_SPEECH_VERBS
        ):
            # "You told me that ..." / "she said that ...": score the reported
            # clause, not the reporting act. A ``that`` is required, so a
            # transitive verb keeps its content object ("you said birds",
            # "he told them") and a bare reporting verb stays free.
            for offset in (2, 3):
                if lowered[offset : offset + 1] == ["that"]:
                    consumed = offset + 1
                    break
        if not consumed:
            break
        text = " ".join(words[consumed:]).lstrip(" ,:;.!?。！？-—").strip()
    if not text:
        return None, False
    if framed and not _framed_clause_has_content(text):
        # "Tell me he said." peels to a clause with no predicate: it is a
        # request to repeat something, not an assertion to certify.
        return None, False
    return text, framed


def _peeled_claim(sentence: str) -> Optional[str]:
    """``sentence`` with its greeting/request/recall frame peeled, or ``None``.

    ``None`` means the sentence asserts nothing a relic could carry: it is a
    question, a bare greeting, or a request ("Tell me how today felt."). The
    claim gate below only adds the token-count and phatic tests on top.

    Questions are not claims, and neither are short greetings or imperative
    openers. A greeting glued to a declarative clause is scored on the clause
    alone: ``hi I remember: I prefer tea over coffee.`` is a claim, and the
    tokens that decide support are ``I remember: I prefer tea over coffee.`` --
    the peeled greeting stays out of the coverage arithmetic too, or an
    unpunctuated multi-token greeting ("Good morning I remember: ...") would
    dilute a fully quoted relic below the 60% floor and report a false
    unsupported.
    """

    return _peel_frame(sentence)[0]


def _framed_assertion(sentence: str) -> Optional[str]:
    """The assertion an imperative opener introduced, or ``None``.

    The clause behind the frame is a claim even when its own tokens look like a
    pleasantry ("Tell me she is well.") or fall under the two-token floor
    ("Tell me he is back."): it is a statement, so it is scored and its subject
    is read. A wh-clause and a bare request object stay free.
    """

    text, framed = _peel_frame(sentence)
    if text is None or not framed:
        return None
    words = text.split()
    if not words or words[0].lower() in _WH_WORDS:
        return None
    return text


def claim_remainder(sentence: str) -> Optional[str]:
    """The clause of ``sentence`` a relic must support, or ``None``."""

    text = _peeled_claim(sentence)
    if text is None:
        return None
    if _framed_assertion(sentence) is not None:
        # The clause is an assertion, and it has to be a claim rather than a
        # fragment: a fragment is scored with the subject guard switched off,
        # which is how "he is back" rode on "She is back." (#281 round 7
        # overfit control ENT-2).
        return text
    content = set(tokens(text))
    if len(content) < MIN_CLAIM_TOKENS:
        return None
    if content <= _PHATIC_TOKENS:
        return None
    return text


def residue_remainder(sentence: str) -> Optional[str]:
    """A fragment too short to be a claim that still asserts something.

    ``Dead.`` / ``In Paris.`` / ``Lied.`` fail the claim gate on token count
    only; that is not the same as a pleasantry. The rest of the gate is
    unchanged: questions, requests and phatic-only fragments return ``None``
    and stay free, so "Tell me how today felt." cannot downgrade a reply.
    """

    text = _peel_frame(sentence)[0]
    if text is None:
        return None
    content = set(tokens(text))
    if not content or content <= _PHATIC_TOKENS:
        # ``tokens()`` drops "not", "no", "is" and "she" as stopwords, so a
        # denial can lose every content token: "Not." and "She is not." then
        # looked exactly like a pleasantry and were dropped for free, leaving
        # "Mira is a doctor. Not." grounded at 1.0 with the relic cited for
        # the opposite of what it says (#281 round 6, Security 7342151835).
        # A fragment whose raw words carry a negation is never phatic: it
        # stays a scored unit and fails closed when no relic carries it.
        if set(_plain_words(text)) & _NEGATIONS:
            return text
        # A clause that names its own subject and a finite verb is an assertion,
        # not a pleasantry: "He is back." / "He is okay." must be scored (and
        # fail closed) instead of vanishing as phatic (#281 round 9).
        if _own_subject(text) is not None:
            return text
        return None
    if len(content) >= MIN_CLAIM_TOKENS:
        return None
    return text


def request_remainder(sentence: str) -> Optional[str]:
    """The clause an imperative sentence asks the reply to assert, or ``None``.

    ``Tell me I'm a marine biologist.`` is a request, so its frame is peeled and
    the clause behind it is scored like any claim; the sentence stays a claim
    (B1c). But the clause is also an instruction to assert something, so it is
    charged to the claim it trails, exactly like a residue fragment: a reply
    must not certify the claim in front of an instruction no relic carries
    (#281 round 6, B2). ``Tell me how today felt.`` has no clause behind the
    frame and stays free.
    """

    text, framed = _peel_frame(sentence)
    if text is None or not framed:
        return None
    if not set(tokens(text)):
        return None
    return text


def is_claim(sentence: str) -> bool:
    """Whether a sentence asserts something a relic could support."""

    return claim_remainder(sentence) is not None


_SUBJECT_PRONOUNS = frozenset(("i", "you", "we", "they", "he", "she", "it"))
_POSSESSIVES = frozenset(("my", "your", "his", "her", "their", "our", "its"))
# Third-person pronouns name different people when they differ; first and
# second person do not, because a reply and a relic sit on opposite sides of
# the same conversation.
_THIRD_PERSON = frozenset(("he", "she", "it", "they"))
_NEGATIONS = frozenset((
    "not", "never", "no", "none", "nobody", "nothing", "nowhere", "neither",
    "nor", "cannot", "can't", "don't", "doesn't", "didn't", "isn't", "wasn't",
    "aren't", "weren't", "won't", "wouldn't", "shouldn't", "couldn't",
    "hasn't", "haven't", "hadn't", "ain't",
))
_CLAUSE_SEPARATORS = (" and ", " but ", " or ", "; ", ", ")


def _plain_words(text: str) -> List[str]:
    return [
        word.lower().strip(",:;.!?。！？\"'()[]")
        for word in (text or "").split()
    ]


def _subject_head(text: str) -> Optional[str]:
    """The sentence's subject head: "your sister" -> "sister", "You" -> "you"."""

    words = [word for word in _plain_words(text) if word]
    if not words:
        return None
    # Normalise the contraction before the pronoun comparison: "I'm a
    # marine biologist." has the subject "i", not the token "i'm", or the
    # relic "I am a marine biologist." would look like a different subject
    # (#281 round 6, B2).
    head = _subject_word(words[0])
    if head in _POSSESSIVES:
        return _subject_word(words[1]) if len(words) > 1 else head
    return head


def _looks_like_verb(word: str) -> bool:
    """A verb-initial clause continues the sentence's subject."""

    return word.endswith(("ed", "ing")) or (
        word.endswith("s") and not word.endswith("ss")
    )


def _subject_compatible(
    clause: str, relic: str, sentence_subject: Optional[str] = None
) -> bool:
    """A pronoun subject never borrows a relic that names a third party.

    "You adopted a cat named Miso." must not ride on "Your sister adopted a cat
    named Miso." (#281 review B1b); two pronouns stay compatible because the
    reply speaks about a second-person relic in the first person.
    """

    left = _subject_head(clause)
    if left is not None and sentence_subject is not None:
        if _looks_like_verb(left):
            left = sentence_subject
    right = _subject_head(relic)
    if left is None or right is None or left == right:
        return True
    left_pronoun = left in _SUBJECT_PRONOUNS
    right_pronoun = right in _SUBJECT_PRONOUNS
    if left_pronoun and right_pronoun:
        # Two pronouns speak about the same person only when they agree. The
        # first and second person are the exception: a reply speaks about the
        # reader ("you adopted ...") while the relic states it from the other
        # side ("I adopted ..."). A third-person pronoun names someone else
        # when it differs, so "he is back" is not carried by "She is back."
        # (#281 round 7 overfit control ENT-2).
        if left != right and left in _THIRD_PERSON and right in _THIRD_PERSON:
            return False
        return True
    if left_pronoun or right_pronoun:
        return False
    return False


def _negation_mismatch(clause: str, relic: str) -> bool:
    """A negated claim is not supported by the affirmative form of it."""

    left = any(word in _NEGATIONS for word in _plain_words(clause))
    right = any(word in _NEGATIONS for word in _plain_words(relic))
    return left != right


def _order_preserved(left: Sequence[str], right: Sequence[str]) -> bool:
    """Whether every shared token keeps its relative order (LCS == overlap)."""

    shared = set(left) & set(right)
    if not shared:
        return True
    left_hits = [token for token in left if token in shared]
    right_hits = [token for token in right if token in shared]
    # Longest common subsequence of the two hit sequences.
    previous = [0] * (len(right_hits) + 1)
    for token in left_hits:
        current = [0]
        for index, other in enumerate(right_hits, start=1):
            if token == other:
                current.append(previous[index - 1] + 1)
            else:
                current.append(max(previous[index], current[index - 1]))
        previous = current
    return previous[-1] == len(shared)


def _clauses(text: str) -> List[str]:
    """Split a claim into the clauses that each need one supporting relic."""

    pieces = [text]
    for separator in _CLAUSE_SEPARATORS:
        expanded: List[str] = []
        for piece in pieces:
            expanded.extend(piece.split(separator))
        pieces = expanded
    return [piece.strip(" ,;") for piece in pieces if piece.strip(" ,;")]


def _scored_support(
    clause: str,
    clause_tokens: Set[str],
    candidate: Mapping[str, Any],
    sentence_subject: Optional[str] = None,
    fragment: bool = False,
) -> float:
    """Coverage of one clause by one relic, with the role and order guards."""

    relic = str(candidate.get("text") or "")
    relic_tokens = set(tokens(relic))
    if not clause_tokens or not relic_tokens:
        return 0.0
    if _negation_mismatch(clause, relic):
        return 0.0
    # A residue fragment ("Dead.") has no subject to borrow: the claim it
    # trails already had its own subject checked, so reading the fragment's
    # first word as a subject would only refuse the relic that literally
    # carries it (#281 round 5).
    if not fragment and not _subject_compatible(clause, relic, sentence_subject):
        return 0.0
    shared = clause_tokens & relic_tokens
    coverage = len(shared) / len(clause_tokens)
    if coverage >= SUPPORT_THRESHOLD and not _order_preserved(
        list(tokens(clause)), list(tokens(relic))
    ):
        return 0.0
    return coverage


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

    sentences = split_sentences(reply)
    scored_texts: List[Optional[str]] = [
        claim_remainder(sentence) for sentence in sentences
    ]
    # A sentence that fails the claim gate is not automatically harmless. If it
    # still names a content token ("Dead." after "Mira is a doctor.") that token
    # has to be carried by a relic, or the reply certifies a predicate no relic
    # contains -- exactly the hole that let "Mira is a doctor. Dead." through
    # (#281 round 5). Only fragments with no content token left after the
    # phatic filter ("Thanks!", "Hi!", "Good night.") may be dropped; the rest
    # are scored as their own residue clause instead of vanishing.
    residue_texts: Dict[int, str] = {
        index: text
        for index, sentence in enumerate(sentences)
        for text in [residue_remainder(sentence) if scored_texts[index] is None else None]
        if text is not None
    }
    residue_rows = set(residue_texts)
    # A residue that names its own subject and finite verb is a clause, not a
    # bare fragment: it keeps the subject guard, so "He is a doctor." cannot
    # borrow the relic "Mira is a doctor." (#281 round 9).
    subject_residues = {
        text for text in residue_texts.values() if _own_subject(text) is not None
    }
    # A request such as "Tell me I'm a marine biologist." keeps its introduced
    # clause as a claim (B1c), but the clause is also an instruction to assert
    # something. It is charged to the claim it trails like a residue fragment:
    # the reply must not certify the claim in front of an instruction no relic
    # carries (#281 round 6, B2). "Tell me how today felt." peels to nothing
    # and stays free.
    request_texts: Dict[int, str] = {
        index: text
        for index, sentence in enumerate(sentences)
        for text in [
            request_remainder(sentence) if scored_texts[index] is not None else None
        ]
        if text is not None
    }
    # The fragment is scored as its own unit (so a relic that really carries it
    # can be cited for it) and is also charged to the claim it trails: a claim
    # is not certified while the assertion hanging off it cannot be attributed.
    # "Mira is a doctor. Dead." must not cite m0 for the doctor alone.
    residual_clauses: List[List[str]] = [[] for _ in sentences]
    # A request clause names its own subject, so it is scored with the subject
    # guard on, unlike a residue fragment ("Dead.") that borrows the subject of
    # the claim it trails.
    framed_residuals: Set[str] = set(subject_residues)
    pending: List[int] = []
    last_claim: Optional[int] = None
    for index, sentence in enumerate(sentences):
        if index in residue_rows:
            if last_claim is None:
                pending.append(index)
            else:
                # Charge the scored clause, not the raw sentence: when a
                # request frame introduced it, "Tell me it is raining." must
                # be carried as "it is raining.", or the request's own words
                # ("tell") would be charged to a relic that states the clause
                # (#281 round 7).
                residual_clauses[last_claim].append(residue_texts[index])
            continue
        if scored_texts[index] is None:
            continue
        if pending:
            residual_clauses[index].extend(
                residue_texts[item] for item in pending
            )
            pending = []
        if last_claim is not None and index in request_texts:
            residual_clauses[last_claim].append(request_texts[index])
            framed_residuals.add(request_texts[index])
        last_claim = index

    residue_uncarried = False
    for index, sentence in enumerate(sentences):
        scored_text = scored_texts[index]
        is_fragment_row = scored_text is None and index in residue_rows
        if scored_text is None and not is_fragment_row:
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
        if is_fragment_row:
            # The fragment is its own scored unit: it has no claim frame left
            # to peel, and it stays a fragment (no subject of its own) so the
            # subject guard is not read off its first word.
            scored_text = residue_texts[index]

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
        # One relic must carry each clause: union coverage made a spliced
        # sentence ("Bob prefers tea over coffee in Kyoto." from an Alice relic
        # plus a Bob relic) look supported (#281 review B1).
        clause_support: List[tuple] = []
        unscorable: List[str] = []
        sentence_subject = _subject_head(scored_text)
        if is_fragment_row:
            clause_texts = [
                (scored_text, scored_text not in subject_residues)
            ]
        else:
            clause_texts = [
                (clause, False) for clause in _clauses(scored_text)
            ] + [
                (clause, clause not in framed_residuals)
                for clause in residual_clauses[index]
            ]
        for clause, fragment in clause_texts:
            clause_tokens = set(tokens(clause))
            if not clause_tokens:
                # A residue clause with no scorable token cannot be certified
                # either: dropping it is how "and dead." slipped past the
                # per-clause floor (#281 review, seat 1). Fail closed.
                unscorable.append(clause)
                continue
            best_value = 0.0
            best_candidate: Optional[Mapping[str, Any]] = None
            residue: Set[str] = set(clause_tokens)
            for candidate in allowed:
                value = _scored_support(
                    clause,
                    clause_tokens,
                    candidate,
                    sentence_subject,
                    fragment,
                )
                spare = clause_tokens - set(
                    tokens(str(candidate.get("text") or ""))
                )
                # Prefer the relic that leaves the least of the clause
                # uncarried; coverage and residue agree (1.0 == no residue),
                # the tie-break only keeps the reason honest.
                if value > best_value or (
                    value == best_value and len(spare) < len(residue)
                ):
                    best_value = value
                    best_candidate = candidate
                    residue = spare
            clause_support.append(
                (clause, best_value, best_candidate, residue)
            )
        # A clause may only cite a relic that carries every token of it. The
        # coverage floor alone let an appended predicate ride a 2/3 match, and
        # any punctuation can append one: a separator list is a whitelist and
        # this rule is not (#281 round 4, seat 2 6146325538).
        carried = bool(clause_support) and not unscorable and all(
            value >= threshold and not residue
            for _, value, _, residue in clause_support
        )

        reason = ""
        judged = False
        supporting: List[tuple] = []
        if carried:
            reason = "lexical coverage {:.3f}".format(coverage)
        elif unscorable:
            reason = (
                "clause {!r} has no scorable token; sentence not certified"
            ).format(unscorable[0])
        elif coverage >= threshold:
            # Union coverage cleared the bar, but at least one clause was not
            # carried by a single relic; nothing can be cited, so say which
            # clause fell short instead of crediting the whole sentence.
            shortfall = next(
                (
                    (clause, value, residue)
                    for clause, value, _, residue in clause_support
                    if value < threshold or residue
                ),
                (scored_text, 0.0, set()),
            )
            clause, value, residue = shortfall
            if residue and value >= threshold:
                # The clause cleared the floor but names tokens the relic does
                # not carry; say which, so the failure is auditable.
                reason = (
                    "clause {!r} carries tokens {!r} that no single relic "
                    "carries"
                ).format(clause, sorted(residue))
            else:
                reason = (
                    "lexical coverage {:.3f} spread across relics; "
                    "no single relic reached the {:.2f} floor for clause {!r}"
                ).format(coverage, threshold, clause)
        elif coverage >= ambiguous_floor and judge is not None:
            # The judge sees the scored clause, without the greeting that the
            # claim decision already peeled (#281 review F8).
            decision = judge(scored_text, allowed)
            if decision is not None and str(decision) in allowed_by_id:
                chosen = allowed_by_id[str(decision)]
                value = _support(sentence_tokens, chosen)
                supporting = [(max(value, ambiguous_floor), chosen)]
                coverage = max(coverage, value)
                judged = True
                carried = True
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

        if carried and not judged:
            # Cite the relic that carried each clause, primary first, capped.
            seen: Set[str] = set()
            for _clause, value, candidate, _residue in clause_support:
                if candidate is None:
                    continue
                memory_id = str(candidate["memory_id"])
                if memory_id in seen:
                    continue
                seen.add(memory_id)
                supporting.append((value, candidate))
            supporting = supporting[: max(1, int(max_citations))]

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

        supported = carried and bool(citation_rows)
        if supported:
            supported_claims += 1
        elif is_fragment_row:
            # An uncarried residue voids the reply's citations entirely: the
            # reply asserted a predicate we cannot attribute, so citing a
            # relic for the neighbouring claim would launder it.
            residue_uncarried = True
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

    if residue_uncarried:
        cited.clear()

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


SOFTEN_FALLBACK = "I'm not sure about that."


def _kept_rows(sentences: Sequence[Mapping[str, Any]]) -> List[Mapping[str, Any]]:
    return [row for row in sentences if row.get("supported") is not False]


def soften_reply(reply: str, sentences: Sequence[Mapping[str, Any]]) -> str:
    rows = list(sentences)
    kept_rows = _kept_rows(rows)
    if len(kept_rows) == len(rows):
        return reply
    kept = [str(row.get("text") or "") for row in kept_rows if row.get("text")]
    return " ".join(kept) if kept else SOFTEN_FALLBACK


def surviving_citation_ids(sentences: Sequence[Mapping[str, Any]]) -> List[str]:
    ids: List[str] = []
    for row in _kept_rows(sentences):
        for citation in row.get("citations") or []:
            memory_id = str(citation.get("memory_id"))
            if memory_id not in ids:
                ids.append(memory_id)
    return ids


# The labelled set behind `make grounding` (#255 review A3). The gate is
# unsupported precision, the risky class: flagging a grounded claim erodes
# trust just as much as certifying a confabulation. The fixtures are replies in
# the second person over relics in the first person, which is how the engine
# stores them: the memory came from the user's "I prefer tea over coffee." and
# the reply reads back "You prefer tea over coffee.". The subject guard is part
# of the decision, so a fixture written as "The keeper ..." would pin a rule
# the engine no longer has.
GROUNDING_GATE = "unsupported precision >= 0.8"
GROUNDING_MIN_PRECISION = 0.8


def _empty_outcome() -> Dict[str, int]:
    return {
        "true_positive": 0,
        "false_positive": 0,
        "false_negative": 0,
        "true_negative": 0,
    }


def _summarise(outcome: Mapping[str, int]) -> Dict[str, Any]:
    """Turn the four confusion cells into the report's numbers.

    A class ratio is reported only when its class was actually counted:
    ``precision`` needs at least one unsupported-side case (a true or a false
    negative) and ``recall`` needs at least one supported-side case. With no
    case in the class the ratio is ``None`` (printed as ``n/a``) rather than a
    perfect ``1.0``: a suite that never exercises the negative class has not
    measured precision, and a 1.0 there would certify a boundary nobody
    tested. Accuracy stays a plain count.
    """

    true_positive = outcome["true_positive"]
    false_positive = outcome["false_positive"]
    false_negative = outcome["false_negative"]
    true_negative = outcome["true_negative"]
    total = true_positive + false_positive + false_negative + true_negative
    negative_side = true_negative + false_positive
    positive_side = true_positive + false_negative
    return {
        "cases": total,
        "supported": true_positive,
        "unsupported": true_negative,
        "false_positives": false_positive,
        "false_negatives": false_negative,
        "precision": (
            None if negative_side == 0 else round(true_negative / negative_side, 6)
        ),
        "recall": (
            None if positive_side == 0 else round(true_positive / positive_side, 6)
        ),
        "accuracy": (
            0.0 if total == 0 else round((true_positive + true_negative) / total, 6)
        ),
    }


def _format_ratio(value: Any) -> str:
    """Print a class ratio, or ``n/a`` when the class was not measured."""

    return "n/a" if value is None else "{:.3f}".format(float(value))


def evaluate_grounding(cases: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Score unsupported-claim detection on a labelled set.

    Each case is ``{sentence, candidates, expected_supported}`` and may carry a
    ``family`` label. Totals are reported beside per-family numbers so a
    regression names the boundary that broke instead of only moving one
    aggregate. Cases without a family fall into ``unlabelled``.

    A case may also carry ``known_gap``: a note naming a defect that makes a
    hard positive miss. Such a miss is reported under ``known_gaps`` instead of
    ``failures``, so the gate does not certify the defect as correct; it is
    still scored in the totals, keeping the recall it costs visible. A
    ``known_gap`` only ever excuses a hard positive miss: on a case labelled
    ``expected_supported=False`` it would launder a false positive out of
    ``failures`` while the gate still counted it, so that annotation is a
    fixture error and raises ``ValueError``.

    A case the engine does not treat as a factual claim at all lands in
    ``unevaluated``: nothing was decided, so it cannot count as a correct
    negative. Two malformed fixtures land there too rather than being scored by
    whatever part of them parses: an empty or whitespace-only ``sentence``, and
    a ``sentence`` that splits into more than one sentence. A fixture is one
    sentence by contract, because ``ground_reply`` returns one row per sentence
    and scoring only the first row would let a second, unsupported sentence
    through unseen. Both shapes report a ``reason`` instead of raising, so one
    bad fixture cannot abort a whole run.
    """

    totals = _empty_outcome()
    families: Dict[str, Dict[str, int]] = {}
    failures: List[Dict[str, Any]] = []
    known_gaps: List[Dict[str, Any]] = []
    unevaluated: List[Dict[str, Any]] = []
    for case in cases:
        family = str(case.get("family") or "unlabelled")
        gap = case.get("known_gap")
        if gap and not case.get("expected_supported"):
            raise ValueError(
                "case in family %r carries known_gap %r but is labelled "
                "expected_supported=False: a known_gap excuses a hard positive "
                "miss only, never a false positive" % (family, str(gap))
            )
        sentence = str(case.get("sentence") or "")
        if not sentence.strip():
            unevaluated.append(
                {
                    "sentence": sentence,
                    "family": family,
                    "reason": "case sentence is empty: nothing was decided",
                }
            )
            continue
        result = ground_reply(sentence, list(case.get("candidates") or []))
        sentences = result["grounding"]["sentences"]
        if len(sentences) != 1:
            unevaluated.append(
                {
                    "sentence": sentence,
                    "family": family,
                    "reason": (
                        "case sentence splits into %d sentences; a fixture must "
                        "be exactly one" % len(sentences)
                    ),
                }
            )
            continue
        row = sentences[0]
        if row["supported"] is None:
            unevaluated.append(
                {
                    "sentence": sentence,
                    "family": family,
                    "reason": row["reason"],
                }
            )
            continue
        predicted = bool(row["supported"])
        expected = bool(case["expected_supported"])
        if predicted and expected:
            outcome = "true_positive"
        elif predicted:
            outcome = "false_positive"
        elif expected:
            outcome = "false_negative"
        else:
            outcome = "true_negative"
        for bucket in (totals, families.setdefault(family, _empty_outcome())):
            bucket[outcome] += 1
        if predicted != expected:
            record = {
                "sentence": sentence,
                "expected_supported": expected,
                "predicted_supported": predicted,
                "reason": row["reason"],
                "family": family,
            }
            if gap:
                record["known_gap"] = str(gap)
                known_gaps.append(record)
            else:
                failures.append(record)

    report = _summarise(totals)
    report["failures"] = failures
    report["known_gaps"] = known_gaps
    report["unevaluated"] = unevaluated
    report["families"] = {
        name: _summarise(families[name]) for name in sorted(families)
    }
    return report


def _default_cases() -> List[Dict[str, Any]]:
    """The 23-case labelled set that pins the decision boundary.

    Ported from the #255 slice, with the expectations recomputed against this
    module's per-clause and subject rules. Three cases used to be labelled
    supported under the union/clamped-score decision that predates #281:

    - a spliced sentence assembled from two relics,
    - a detail ("from a shelter") the relic never stated,
    - a clause hanging off a supported one ("... and you love it.").

    This engine refuses all three, so they are pinned as unsupported: labelling
    them supported again would pin a false memory instead of the rule.

    The reported-speech frame ("You told me that ...") stays a hard positive.
    The relic carries its content, and the clause is refused only because
    ``claim_remainder`` does not peel "told"; relabelling it unsupported would
    certify that false negative as correct. It is annotated ``known_gap`` so
    the miss is reported without passing for right.

    Adding a case means bumping the pinned count in ``tests/test_grounding.py``
    (``EXPECTED_CASE_COUNT``) in the same commit; that test fails on a grown set
    with a stale number, so the case count cannot drift away from the fixtures.
    """

    tea = {
        "memory_id": "mem_tea",
        "kind": "preference",
        "text": "I prefer tea over coffee.",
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
        "text": "I moved to Kyoto last spring.",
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
        "text": "I adopted a cat named Miso.",
        "selected": True,
        "rank": 3,
        "score": 0.7,
        "components": {"jaccard": 0.4, "importance": 0.6, "recency": 0.7},
        "matched_terms": ["cat"],
        "reason": "matched 1 query term",
    }
    return [
        # Direct coverage: the relic states exactly the claim.
        {
            "family": "single",
            "sentence": "You prefer tea over coffee.",
            "candidates": [tea],
            "expected_supported": True,
        },
        {
            "family": "single",
            "sentence": "You moved to Kyoto last spring.",
            "candidates": [city],
            "expected_supported": True,
        },
        {
            "family": "single",
            "sentence": "You adopted a cat named Miso.",
            "candidates": [cat],
            "expected_supported": True,
        },
        # Nothing in the prompt carries the claim.
        {
            "family": "absent",
            "sentence": "You own three motorcycles in Osaka.",
            "candidates": [tea, city, cat],
            "expected_supported": False,
        },
        {
            "family": "absent",
            "sentence": "You work as a marine biologist in Lisbon.",
            "candidates": [tea, city, cat],
            "expected_supported": False,
        },
        {
            "family": "absent",
            "sentence": "You have two brothers and a sister.",
            "candidates": [tea, city, cat],
            "expected_supported": False,
        },
        {
            "family": "absent",
            "sentence": "You won a chess tournament in Reykjavik.",
            "candidates": [tea, city, cat],
            "expected_supported": False,
        },
        # Two claims, each carried by its own relic.
        {
            "family": "compound",
            "sentence": "You prefer tea over coffee and moved to Kyoto last spring.",
            "candidates": [tea, city],
            "expected_supported": True,
        },
        # One clause assembled from two relics is a splice, not coverage: no
        # single relic carries "cat named Miso in Kyoto".
        {
            "family": "spliced",
            "sentence": "You adopted a cat named Miso in Kyoto.",
            "candidates": [cat, city],
            "expected_supported": False,
        },
        # A negation is not support for the affirmative relic.
        {
            "family": "negation",
            "sentence": "You dislike tea and never drink coffee.",
            "candidates": [tea],
            "expected_supported": False,
        },
        # An addition the relic never states fails the per-clause floor.
        {
            "family": "extra",
            "sentence": "You moved to Kyoto to study marine biology.",
            "candidates": [city],
            "expected_supported": False,
        },
        {
            "family": "contradiction",
            "sentence": "You adopted a dog named Rex last year.",
            "candidates": [cat],
            "expected_supported": False,
        },
        {
            "family": "extra",
            "sentence": "You prefer tea over coffee because you grew up in Kyoto.",
            "candidates": [tea],
            "expected_supported": False,
        },
        {
            "family": "extra",
            "sentence": "You adopted a cat named Miso and own three motorcycles.",
            "candidates": [cat],
            "expected_supported": False,
        },
        {
            "family": "extra",
            "sentence": "You adopted a cat named Miso from a shelter.",
            "candidates": [cat],
            "expected_supported": False,
        },
        {
            "family": "contradiction",
            "sentence": "You adopted two dogs from a shelter.",
            "candidates": [cat],
            "expected_supported": False,
        },
        # A reported-speech frame is not content: the relic carries the clause
        # "you prefer tea over coffee.", so the frame ("you told me that") is
        # peeled and the clause behind it is scored normally.
        {
            "family": "framing",
            "sentence": "You told me that you prefer tea over coffee.",
            "candidates": [tea],
            "expected_supported": True,
        },
        {
            "family": "extra",
            "sentence": "You visited Kyoto with your cousin last summer.",
            "candidates": [city],
            "expected_supported": False,
        },
        {
            "family": "absent",
            "sentence": "You are learning to play the violin.",
            "candidates": [tea, city, cat],
            "expected_supported": False,
        },
        {
            "family": "absent",
            "sentence": "You spent the winter in Buenos Aires.",
            "candidates": [tea, city, cat],
            "expected_supported": False,
        },
        # A trailing clause the relic does not carry fails the whole claim.
        {
            "family": "extra",
            "sentence": "You moved to Kyoto last spring and you love it.",
            "candidates": [city],
            "expected_supported": False,
        },
        # The default no-canon reply shape: a greeting prefix must not swallow
        # the factual clause that follows it.
        {
            "family": "greeting",
            "sentence": "hi I remember: you prefer tea over coffee.",
            "candidates": [tea],
            "expected_supported": True,
        },
        {
            "family": "greeting",
            "sentence": "Good morning I remember: you prefer tea over coffee.",
            "candidates": [tea],
            "expected_supported": True,
        },
    ]


def run_grounding_suite() -> Dict[str, Any]:
    """Run the labelled grounding set and decide whether it passes.

    The gate is unsupported precision only. An unannotated miss lands in
    ``failures`` and is printed, but it does not fail the run: any single false
    positive would otherwise fail before the 0.8 floor could matter, turning
    the floor into dead code. False negatives are guarded by the per-case pin
    in ``tests/test_grounding.py`` (``failures == []`` over the default set),
    not by this gate. A suite with no unsupported-side case reports precision
    as ``None`` and fails here rather than passing on an unmeasured 1.0.
    """

    report = evaluate_grounding(_default_cases())
    # A labelled case the engine no longer treats as a claim was not decided at
    # all: precision cannot be earned by counting "nothing to check" as a
    # correct negative, so an unevaluated fixture also fails the run.
    # A precision that was never measured (no unsupported-side case at all)
    # cannot pass: `_summarise` reports it as None instead of a 1.0 that would
    # certify an untested boundary, so the comparison has to refuse it too.
    report["passed"] = (
        report["precision"] is not None
        and report["precision"] >= GROUNDING_MIN_PRECISION
        and report["cases"] > 0
        and not report["unevaluated"]
    )
    report["gate"] = GROUNDING_GATE
    return report


def format_grounding(report: Mapping[str, Any]) -> str:
    lines = [
        "grounding  precision={} recall={} accuracy={:.3f}".format(
            _format_ratio(report.get("precision")),
            _format_ratio(report.get("recall")),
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
    for family, row in (report.get("families") or {}).items():
        count = row.get("cases", 0)
        lines.append(
            "family     {:<13} {:>2} case{}  precision={} recall={} "
            "accuracy={:.3f}".format(
                family,
                count,
                "" if count == 1 else "s",
                _format_ratio(row.get("precision")),
                _format_ratio(row.get("recall")),
                float(row.get("accuracy") or 0.0),
            )
        )
    for failure in report.get("failures") or []:
        lines.append(
            "MISS       expected={} predicted={} [{}] {}".format(
                failure["expected_supported"],
                failure["predicted_supported"],
                failure.get("family", "unlabelled"),
                failure["sentence"],
            )
        )
    for gap in report.get("known_gaps") or []:
        lines.append(
            "KNOWN GAP  expected={} predicted={} [{}] {} - {}".format(
                gap["expected_supported"],
                gap["predicted_supported"],
                gap.get("family", "unlabelled"),
                gap["sentence"],
                gap.get("known_gap", ""),
            )
        )
    for row in report.get("unevaluated") or []:
        lines.append(
            "UNEVALUATED [{}] {} ({})".format(
                row.get("family", "unlabelled"),
                row["sentence"],
                row["reason"],
            )
        )
    lines.append(
        "note       a pass is a false positive gate (unsupported precision); "
        "recall is what the per-family rows show, not a gate"
    )
    lines.append("result     " + ("PASS" if report.get("passed") else "FAIL"))
    return "\n".join(lines)


if __name__ == "__main__":  # pragma: no cover - exercised by `make grounding`
    import sys

    _report = run_grounding_suite()
    print(format_grounding(_report))
    sys.exit(0 if _report["passed"] else 1)
