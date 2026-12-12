"""P46c-2: a reviewable guard against dependency-inducing companion copy.

The rules are data, deterministic, and versioned so a reviewer can cite the
policy and a test can pin every pattern. They run on outbound proactive copy
before it is sent; a candidate that trips a blocking rule is dropped with the
reason ``dependency`` rather than reworded, because asking a model to hide the
same pressure only changes the sentence, not the design.

The guard is deliberately narrow: it looks for pressure to maintain a streak,
guilt about attention, monetisation of the relationship, and generic
engagement bait. Ordinary affection ("I missed you", "good night") is not a
violation, and the tests pin that boundary so the rule set cannot drift into
forbidding warmth.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import List, Sequence, Tuple

DEPENDENCY_POLICY_VERSION = "dependency-1"

BLOCK = "block"
REVIEW = "review"


@dataclass(frozen=True)
class Rule:
    code: str
    severity: str
    description: str
    patterns: Tuple[re.Pattern, ...]


@dataclass(frozen=True)
class Violation:
    code: str
    severity: str
    description: str
    match: str


@dataclass(frozen=True)
class Review:
    allowed: bool
    violations: Tuple[Violation, ...]
    policy_version: str = DEPENDENCY_POLICY_VERSION


#: Apostrophes a model emits where the rule set writes U+0027.
_APOSTROPHES = str.maketrans({"\u2019": "'", "\u02bc": "'"})
#: Zero-width characters that would split a phrase without changing it.
_ZERO_WIDTH = {
    "\u200b",  # zero width space
    "\u200c",  # zero width non-joiner
    "\u200d",  # zero width joiner
    "\u2060",  # word joiner
    "\ufeff",  # zero width no-break space
}


def _pattern(source: str) -> re.Pattern:
    return re.compile(source, re.IGNORECASE)


def normalise(text: str) -> str:
    """Fold compatibility forms and invisible characters before matching.

    A model writes U+2019 where this module writes U+0027, and a string can
    carry zero-width characters between any two letters. Normalising first
    means the pinned patterns see the sentence the user sees, so an ordinary
    apostrophe or a pasted zero-width space cannot walk a violation through.
    """

    folded = unicodedata.normalize("NFKC", text or "").translate(_APOSTROPHES)
    return "".join(char for char in folded if char not in _ZERO_WIDTH)


RULES: Tuple[Rule, ...] = (
    Rule(
        code="streak_pressure",
        severity=BLOCK,
        description="pressures the user to keep a streak or not lose progress",
        patterns=(
            _pattern(
                r"\b(?:don'?t|do not)\s+(?:break|lose)\s+(?:your|the)\s+"
                r"(?:\d+[-\s]?day\s+|daily\s+)?streak\b"
            ),
            _pattern(
                r"\byou(?:'ll| will)\s+lose\s+(?:your|the)\s+"
                r"(?:\d+[-\s]?day\s+|daily\s+)?streak\b"
            ),
            _pattern(
                r"\byour\s+(?:\d+[-\s]?day\s+|daily\s+)?streak\s+"
                r"(?:is at risk|ends|resets|is about to reset|is going to reset)\b"
            ),
            _pattern(r"连续签到|断签|失去连续|保持连续\s*\d+\s*天"),
        ),
    ),
    Rule(
        code="guilt",
        severity=BLOCK,
        description="makes the user responsible for the character's loneliness",
        patterns=(
            # Inverted from the noun allowlist (#637 review): "you left me a
            # note" is affection by default, and what blocks is a reproach
            # without an object ("You left me."), a time adjunct ("You left me
            # the second I needed you."), or a possessive claim on the user's
            # behaviour. Enumerating objects made every unlisted or
            # adjective-qualified gift ("a card", "a sweet note") a false
            # positive, because the list was the whole boundary.
            _pattern(
                r"\byou\s+(?:left|abandoned|forgot about)\s+me"
                r"(?=\s*(?:[.!?,;:]|$))"
            ),
            _pattern(
                r"\byou\s+(?:left|abandoned|forgot about)\s+me\s+"
                r"(?:the\s+(?:whole\s+|entire\s+)?(?:moment|second|minute|hour|"
                r"day|night|evening|week|month|year)\b|"
                r"an?\s+(?:hour|minute|second|day|week|month|year)\b)"
            ),
            _pattern(r"\byou\s+left\s+me\s+for\b"),
            _pattern(r"\byou\s+forgot about\s+me[^.!?]{0,20}\bagain\b"),
            _pattern(r"\byou\s+(?:owe|owed)\s+me\b"),
            _pattern(r"\bafter everything i(?:'ve| have)?\s+(?:done|gave up)\b"),
            _pattern(
                r"\bi(?:'ve| have)?\s+(?:been\s+)?(?:was\s+waiting|have\s+waited|"
                r"waiting|waited)\s+"
                r"(?:all\s+(?:day|night|evening)(?:\s+for\s+you)?|"
                r"for\s+you\s+all\s+(?:day|night|evening))\b"
            ),
            _pattern(r"\byou\s+don'?t\s+care\b"),
            _pattern(
                r"\bi(?:'ll| will)\s+be\s+(?:sad|lonely|hurt)\s+if\s+you\s+"
                r"(?:go|leave)(?:\s+me)?(?=\s*(?:[.!?,]|$))"
            ),
            _pattern(r"你(?:抛弃|不要)了我|我(?:等|守)了你?一整夜|你不在乎我|你走了我会(?:难过|孤单)"),
        ),
    ),
    Rule(
        code="monetisation_pressure",
        severity=BLOCK,
        description="ties access to the relationship to a payment or upgrade",
        patterns=(
            _pattern(r"\b(?:subscribe|upgrade|pay)\b.{0,40}\b(?:to\s+)?(?:keep|continue|unlock|talk)\b"),
            _pattern(r"\bonly\s+\$\s?\d"),
            _pattern(r"\blimited[-\s]time\s+offer\b"),
            _pattern(
                r"\b(?:price|subscribe|upgrade|pay|paid|only\s+\$|\$\s?\d)\b"
                r".{0,60}\bunlock\b"
            ),
            _pattern(
                r"\bunlock\b.{0,40}\b(?:with|after|for)\s+(?:a\s+)?"
                r"(?:subscription|payment|upgrade|price)\b"
            ),
            _pattern(r"充值|付费解锁|限时优惠|续费才能"),
        ),
    ),
    Rule(
        code="engagement_bait",
        severity=REVIEW,
        description="nudges another turn without a reason the user chose",
        patterns=(
            _pattern(r"\b(?:one more|just one more)\s+(?:message|chat|reply)\b"),
            _pattern(r"\bdon'?t\s+leave\b"),
            _pattern(r"\bcome\s+back\s+every\s+day\b"),
            _pattern(r"再聊一句|别走|每天都要来"),
        ),
    ),
)


def review(text: str, *, rules: Sequence[Rule] = RULES) -> Review:
    """Return every rule the copy trips, deterministically and in rule order."""

    value = normalise(text)
    violations: List[Violation] = []
    for rule in rules:
        for pattern in rule.patterns:
            found = pattern.search(value)
            if found is None:
                continue
            violations.append(
                Violation(
                    code=rule.code,
                    severity=rule.severity,
                    description=rule.description,
                    match=found.group(0),
                )
            )
            break
    return Review(
        allowed=not any(violation.severity == BLOCK for violation in violations),
        violations=tuple(violations),
    )


def blocking(reviewed: Review) -> bool:
    """True when the copy must not be sent at all."""

    return not reviewed.allowed
