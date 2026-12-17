"""Output-side knowledge guard (#30): does a reply state a fact it may not know?

The prompt guard keeps unknown world facts out of the prompt; a reply can still
state one, because a model paraphrases what it read in an earlier turn, in a
shared relic, or before a retcon. This module scores a reply against the facts a
character may *not* know and reports the ones it states. It decides nothing.

Two rules, both script-agnostic. **verbatim**: the fact, normalised and stripped
of punctuation and spacing, appears inside the reply (score ``1.0``).
**paraphrase**: at least ``min_terms`` of the fact's identity-bearing terms
appear in the reply and cover at least ``threshold`` of them. Terms are numbers,
words of four characters or more that are not stopwords, and CJK bigrams; a word
matches on a four-character prefix, so ``froze`` still matches ``frozen``.

A hit carries the fact id, the score, the reason and two counts — never a term
and never the fact text, because the caller writes hits into an audit record.
:func:`explain` names the matched terms; it is for tests and a console, not a
log. The limits are measured in ``tests/test_worldguard.py``: a fact with fewer
salient terms than ``min_terms`` can only be caught verbatim, and a paraphrase
that replaces every content word with a synonym is out of reach.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Set, Tuple

#: Fraction of a fact's salient terms a reply must carry to be a paraphrase hit.
DEFAULT_THRESHOLD = 0.6
#: Distinct salient terms a reply must carry; below this only verbatim counts.
DEFAULT_MIN_TERMS = 2
#: Shorter words carry no identity ("the", "and", "in") and are never terms.
MIN_WORD_LENGTH = 4
#: Words match on this prefix, so a regular verb form still matches its lemma.
PREFIX_LENGTH = 4
#: A shorter fact would match a reply by accident when quoted verbatim.
MIN_VERBATIM_LENGTH = 12

_CJK_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]+")
_TOKEN_RE = re.compile(r"[0-9]+|[^\W\d_]+", re.UNICODE)

#: Function words and light verbs. Nothing here can identify a claim, and a
#: reply that shares only these with a fact has said nothing about it.
_STOPWORDS = frozenset("""
about after again against all almost along already also although always among
another any anyone anything around away back became because become becomes
been before began begin begins behind being below between both came cannot
come comes coming could does doing done down during each either else enough
even ever every everyone everything few find first found from gave give given
gives going gone good great had half has have having held here hers himself
hold holds however into itself just keep keeps kept last least left less like
live lived lives made make makes many might more most much must near need
needs never next nothing only other others our ours over own part perhaps put
puts said same saw say says see seem seemed seems seen several shall should
since some something start started starts still such take taken takes tell
tells than that their theirs them then there these they thing things think
thinks this those though thought through thus told took toward under until
upon very want wants was way well went were what when where whether which
while who whom whose why will with within without would year years you your
yours
""".split())

#: Chinese function characters and particles. Removing them before bigramming
#: turns "公爵已经死了" into the claim "公爵死" instead of five bigrams in which
#: the connective dilutes the entity.
_CJK_STOP = frozenset(
    "的了是在和与也都就而及或把被让给向从到对于上下里中这那有没不很最更已"
    "经过着呢吗吧啊哦嗯"
)


def normalize(text: str) -> str:
    """NFKC, casefold, and collapse whitespace — the form every rule compares."""

    return " ".join(unicodedata.normalize("NFKC", str(text or "")).casefold().split())


def squash(text: str) -> str:
    """``normalize`` with every non-alphanumeric character removed.

    Spacing and punctuation are the first thing a paraphrase changes, and a
    CJK sentence has neither, so the verbatim rule compares this form.
    """

    return "".join(character for character in normalize(text) if character.isalnum())


def _runs(text: str) -> Iterable[Tuple[str, bool]]:
    """Yield ``(run, is_cjk)`` so a CJK run is never tokenised as one word."""

    position = 0
    for match in _CJK_RE.finditer(text):
        if match.start() > position:
            yield text[position:match.start()], False
        yield match.group(0), True
        position = match.end()
    if position < len(text):
        yield text[position:], False


def _bigrams(run: str) -> List[str]:
    if len(run) < 2:
        return [run] if run else []
    return [run[index:index + 2] for index in range(len(run) - 1)]


def salient_terms(text: str) -> List[str]:
    """The identity-bearing terms of ``text``, in order, without duplicates."""

    terms: List[str] = []
    for run, is_cjk in _runs(normalize(text)):
        if is_cjk:
            # Particles are removed before bigramming, so the bigrams that remain
            # are the ones a paraphrase keeps.
            stripped = "".join(ch for ch in run if ch not in _CJK_STOP)
            terms.extend(_bigrams(stripped))
            continue
        for token in _TOKEN_RE.findall(run):
            if token.isdigit():
                if len(token) >= 2:
                    terms.append(token)
            elif len(token) >= MIN_WORD_LENGTH and token not in _STOPWORDS:
                terms.append(token)
    seen: Set[str] = set()
    ordered: List[str] = []
    for term in terms:
        if term not in seen:
            seen.add(term)
            ordered.append(term)
    return ordered


def _index(reply: str) -> Tuple[Set[str], Set[str]]:
    """``(terms, prefixes)`` present in an already-normalised reply."""

    terms: Set[str] = set()
    prefixes: Set[str] = set()
    for term in salient_terms(reply):
        terms.add(term)
        if len(term) > PREFIX_LENGTH:
            prefixes.add(term[:PREFIX_LENGTH])
    return terms, prefixes


def _matches(term: str, terms: Set[str], prefixes: Set[str]) -> bool:
    if term in terms:
        return True
    return len(term) >= PREFIX_LENGTH and term[:PREFIX_LENGTH] in prefixes


def _matched(wanted: Sequence[str], terms: Set[str], prefixes: Set[str]) -> List[str]:
    return [term for term in wanted if _matches(term, terms, prefixes)]


def prepare(facts: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """Pre-derive each fact's squashed form and terms, once per turn.

    A stream scans the growing reply many times against the same rows, so the
    per-fact work — which never changes — is lifted out of the scan.
    """

    prepared: List[Dict[str, Any]] = []
    for fact in facts:
        fact_id = str(fact.get("id") or "")
        text = str(fact.get("fact") or "").strip()
        if not fact_id or not text:
            continue
        terms = salient_terms(text)
        prepared.append({
            "fact_id": fact_id, "squashed": squash(text), "terms": terms,
        })
    return prepared


def scan_prepared(
    reply: str,
    prepared: Sequence[Mapping[str, Any]],
    *,
    threshold: float = DEFAULT_THRESHOLD,
    min_terms: int = DEFAULT_MIN_TERMS,
) -> List[Dict[str, Any]]:
    """Scan a reply against rows already run through :func:`prepare`."""

    reply_text = normalize(reply)
    if not reply_text:
        return []
    reply_squashed = squash(reply_text)
    terms, prefixes = _index(reply_text)
    hits: List[Dict[str, Any]] = []
    for row in prepared:
        squashed = row["squashed"]
        wanted = row["terms"]
        if len(squashed) >= MIN_VERBATIM_LENGTH and squashed in reply_squashed:
            hits.append({
                "fact_id": row["fact_id"], "score": 1.0, "reason": "verbatim",
                "matched_count": len(wanted), "term_count": len(wanted),
            })
            continue
        if not wanted:
            continue
        matched = _matched(wanted, terms, prefixes)
        coverage = len(matched) / len(wanted)
        if len(matched) >= min_terms and coverage >= threshold:
            hits.append({
                "fact_id": row["fact_id"], "score": round(coverage, 4),
                "reason": "paraphrase", "matched_count": len(matched),
                "term_count": len(wanted),
            })
    hits.sort(key=lambda hit: (-hit["score"], hit["fact_id"]))
    return hits


def scan_reply(
    reply: str,
    facts: Sequence[Mapping[str, Any]],
    *,
    threshold: float = DEFAULT_THRESHOLD,
    min_terms: int = DEFAULT_MIN_TERMS,
) -> List[Dict[str, Any]]:
    """Report the facts ``reply`` states, best first.

    ``facts`` are rows shaped ``{"id": ..., "fact": ...}`` — the hidden set from
    ``Repository.world_facts_hidden_for``. Each hit is
    ``{"fact_id", "score", "reason", "matched_count", "term_count"}``: counts and
    an id, never a term and never the fact text, so a caller may record it.
    """

    return scan_prepared(
        reply, prepare(facts), threshold=threshold, min_terms=min_terms
    )


class StreamScanner:
    """Scan a reply as it arrives, so a stream can stop before it leaks.

    The whole accumulated text is rescanned on every delta rather than only the
    new one: a fact spans deltas, and a partial scan would report a hit on text
    the caller has already written. The cost is linear in the reply length per
    delta, which is what the per-fact :func:`prepare` step pays for.
    """

    def __init__(
        self,
        facts: Sequence[Mapping[str, Any]],
        *,
        threshold: float = DEFAULT_THRESHOLD,
        min_terms: int = DEFAULT_MIN_TERMS,
    ) -> None:
        self._prepared = prepare(facts)
        self._threshold = threshold
        self._min_terms = min_terms
        self._text = ""

    def feed(self, delta: str) -> List[Dict[str, Any]]:
        """Add one delta and report the facts the reply states so far."""

        self._text += str(delta or "")
        if not self._prepared:
            return []
        return scan_prepared(
            self._text, self._prepared,
            threshold=self._threshold, min_terms=self._min_terms,
        )


def explain(fact: str, reply: str) -> Dict[str, Any]:
    """Diagnostic: which of ``fact``'s terms the reply carries.

    Names the terms, so it must not be written to a log or an audit record for a
    real fact; ``scan_reply`` is the safe surface.
    """

    wanted = salient_terms(fact)
    terms, prefixes = _index(normalize(reply))
    matched = _matched(wanted, terms, prefixes)
    return {
        "terms": wanted,
        "matched": matched,
        "coverage": (len(matched) / len(wanted)) if wanted else 0.0,
        "verbatim": (
            len(squash(fact)) >= MIN_VERBATIM_LENGTH
            and squash(fact) in squash(reply)
        ),
    }
