"""Deterministic dialogue-act to relationship-event mapping (#29).

Conservative, rule-based cues map explicit user dialogue acts to the existing
relationship event types. The classifier never calls a model, returns at most
one act, and defers all state guards and bounded deltas to
``relationship_policy.plan_transition``. Harm cues outrank repair cues so an
apology wrapped around an insult cannot erase the harm.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Any, Dict, Iterable, Mapping, Optional, Pattern, Tuple

from .relationship_policy import Transition, plan_transition

DIALOGUE_ACT_POLICY_VERSION = "relationship-dialogue-act/1"
MAX_DIALOGUE_ACT_CHARS = 4000

#: Public mapping from dialogue-act name to the transition table key it drives.
ACT_EVENT_TYPES: Dict[str, str] = {
    "promise_broken": "promise_broken",
    "boundary_violation": "boundary_violation",
    "conflict": "conflict",
    "promise_kept": "promise_kept",
    "milestone": "milestone",
    "vulnerability": "vulnerability",
    "apology": "repair",
}


@dataclass(frozen=True)
class DialogueActRule:
    act: str
    event_type: str
    priority: int
    patterns: Tuple[Pattern[str], ...]


@dataclass(frozen=True)
class DialogueAct:
    name: str
    event_type: str
    cue: str
    priority: int


def _compile(*patterns: str) -> Tuple[Pattern[str], ...]:
    return tuple(re.compile(pattern, re.IGNORECASE) for pattern in patterns)


#: A negation marker only governs cues in the same clause, so a cue after a
#: clause break or contrastive conjunction is still classified.
_CLAUSE_SEPARATORS = re.compile(
    r"[,.;:!?;\n]|\b(?:but|however|though|although|yet)\b|(?:但是|可是|不过|然而|但)"
)
_LEADING_NEGATION = re.compile(
    r"\b(?:not|never|no|none|nobody|nothing|nowhere|neither|nor|cannot|"
    r"can't|won't|wouldn't|don't|doesn't|didn't|isn't|aren't|wasn't|weren't|"
    r"haven't|hasn't|hadn't|shouldn't|couldn't|mustn't|mightn't|ain't)\b|"
    r"(?:不|没|未|别|莫|勿|无|非)"
)
_QUOTE_PAIRS = (
    ('"', '"'),
    ("\u201c", "\u201d"),
    ("'", "'"),
    ("\u300c", "\u300d"),
    ("\u300e", "\u300f"),
    ("\u00ab", "\u00bb"),
)
#: A reporting verb at the end of a clause introduces its quotation as an
#: object. Only then does a comma/colon between a negation and the quote fail
#: to split the negation's scope: ``I never said, "..."`` is one clause, while
#: ``I'm not angry, "you're wrong."`` is two and must still yield ``conflict``.
_REPORTING_TAIL = (
    r"(?:\s+(?:(?:to|at|about|for|with|of)\s+"
    r"(?:you|me|him|her|them|us|anyone|someone|everyone|nobody|no\s+one|"
    r"people|anybody|somebody|everybody)\b|"
    r"that\b|this\b|it\b|so\b|anything(?:\s+at\s+all)?\b|"
    r"something(?:\s+like\s+that)?\b|nothing\b|such\b|"
    r"at\s+all\b|a\s+(?:single\s+)?word\b|a\s+thing\b|"
    r"already\b|before\b|aloud\b|out\s+loud\b|the\s+words?\b))*"
)
_REPORTING_END = re.compile(
    r"\b(?:said|says?|told(?:\s+(?:you|me|him|her|them|us|anyone|someone|"
    r"everyone|nobody|no\s+one|people|anybody|somebody|everybody))?|claimed?|"
    r"stated?|mentioned?|admitted?|implied|meant?|wrote|writes?)\b"
    + _REPORTING_TAIL + r"\s*$|"
    r"(?:说(?:过)?|讲(?:过)?|提到(?:过)?|表示(?:过)?|写道?)"
    r"(?:\s*(?:对|跟|向|和)\s*(?:你|您|他|她|他们|她们|我们))?"
    r"(?:\s*(?:这件事|这话|这样的话|这些|这个))?\s*$",
    re.IGNORECASE,
)
_QUOTE_TRAIL = " \t\r\n,;:，；：、"
#: Characters that disqualify a same-style quote from opening a nested quote:
#: whitespace and closing/sentence punctuation mean it closes the current span.
_QUOTE_CLOSING_FOLLOW = " \t\r\n.,;:!?，。；：！？、…\"'“”‘’「」『』«»()[]{}）】》"


def _reporting_introducer_ends(text: str) -> bool:
    """Return whether ``text`` ends with a reporting introducer.

    A nested quotation commonly puts ordinary punctuation between the
    reporting verb and the opening quote (``He said, "..."`` / ``他说:"..."``);
    that punctuation still belongs to the introducer, not the inner content.
    """
    introducer = text.rstrip(_QUOTE_TRAIL)
    return bool(introducer) and _REPORTING_END.search(introducer) is not None


def _quoted_spans(text: str) -> Tuple[Tuple[int, int], ...]:
    """Return quotation spans as ``(open, close_exclusive)`` tuples.

    An unclosed quotation runs to the end of the text rather than disappearing:
    ``I never said, "I'm sorry`` is still a negated reporting clause with a
    quoted object, not a bare clause break that lets the cue through.
    """
    spans = []
    for opening, closing in _QUOTE_PAIRS:
        if opening == closing:
            # Same-style quotes can nest (``He said "I hate you."``). Pair them
            # with a stack and treat a quote after a reporting introducer as
            # opening a nested quotation, including an unclosed nested quote.
            stack = []
            for index, char in enumerate(text):
                if char != opening:
                    continue
                if (
                    opening == "'"
                    and 0 < index < len(text) - 1
                    and text[index - 1].isalnum()
                    and text[index + 1].isalnum()
                ):
                    # A straight apostrophe inside a word is a contraction.
                    continue
                if not stack:
                    stack.append(index)
                    continue
                inner = text[stack[-1] + 1:index]
                next_char = text[index + 1] if index + 1 < len(text) else ""
                nested = (
                    next_char != ""
                    and next_char not in _QUOTE_CLOSING_FOLLOW
                    and _reporting_introducer_ends(inner)
                )
                if nested:
                    stack.append(index)
                else:
                    left = stack.pop()
                    spans.append((left, index + 1))
            for left in stack:
                spans.append((left, len(text)))
        else:
            stack = []
            for index, char in enumerate(text):
                if char == opening:
                    stack.append(index)
                elif char == closing and stack:
                    left = stack.pop()
                    spans.append((left, index + 1))
            for left in stack:
                spans.append((left, len(text)))
    return tuple(sorted(spans, key=lambda span: (span[0], -span[1])))


def _negated_in_clause(prefix: str) -> bool:
    cut = 0
    for separator in _CLAUSE_SEPARATORS.finditer(prefix):
        cut = separator.end()
    return bool(_LEADING_NEGATION.search(prefix[cut:]))


def _list_tail_stripped(text: str) -> str:
    """Strip list punctuation/connectors after an already-consumed quote.

    In ``I never said, "a", "b"`` the prefix before the second quote still
    contains the first quoted object; removing it leaves ``I never said, ,``.
    Only the clause that introduces the quotation matters for the negation.
    """
    trimmed = text.rstrip()
    while True:
        updated = trimmed.rstrip(_QUOTE_TRAIL)
        updated = re.sub(
            r"(?:^|[\s,;:，；：、])(?:and|or|和|以及|与|还有)\s*$",
            "",
            updated,
            flags=re.IGNORECASE,
        ).rstrip()
        if updated == trimmed:
            return trimmed
        trimmed = updated


def _layer_negated(
    normalized: str,
    start: int,
    end: int,
    spans: Tuple[Tuple[int, int], ...],
) -> bool:
    """Evaluate the clause prefix ``normalized[start:end]`` for negation.

    Quoted material wholly inside the prefix is removed first so a previous
    quoted object's punctuation cannot split the outer clause. A trailing
    comma/colon only carries the negation into the quote when the clause is a
    reporting verb's negated object; any other clause break remains a break.
    """
    pieces = []
    cursor = start
    for left, right in sorted(spans):
        if left < start or right > end:
            continue
        if left >= cursor:
            pieces.append(normalized[cursor:left])
            cursor = right
    pieces.append(normalized[cursor:end])
    cleaned = "".join(pieces)
    if not cleaned.strip():
        return False
    stripped = cleaned.rstrip()
    before = _list_tail_stripped(cleaned)
    if before != stripped and _REPORTING_END.search(before):
        return _negated_in_clause(before)
    ellipsis = re.search(r"(?:\.{3,}|…)\s*$", cleaned)
    if ellipsis is not None:
        introducer = cleaned[:ellipsis.start()].rstrip()
        if _REPORTING_END.search(introducer):
            return _negated_in_clause(introducer)
    return _negated_in_clause(cleaned)


def _negated_before(normalized: str, start: int) -> bool:
    """Return whether a leading clause negates the cue starting at ``start``.

    Every enclosing quotation layer is checked, outermost first, so a nested
    quote cannot drop an outer ``I never said, 'He said "..."'`` / ``我没说：
    “他说「...」。”`` negation. Negations and clause breaks inside a quoted
    sentence still apply normally to clauses inside that quote.
    """
    spans = _quoted_spans(normalized)
    enclosing = sorted(
        [(left, right) for left, right in spans if left <= start < right],
        key=lambda span: (span[0], -span[1]),
    )
    if not enclosing:
        return _negated_in_clause(normalized[:start])

    segment_start = 0
    for left, _ in enclosing:
        if _layer_negated(normalized, segment_start, left, spans):
            return True
        segment_start = left + 1
    return _layer_negated(normalized, segment_start, start, spans)


def _unnegated_search(pattern: Pattern[str], normalized: str) -> Optional[Any]:
    """Find the first occurrence of ``pattern`` not preceded by a negation."""
    for matched in pattern.finditer(normalized):
        if not _negated_before(normalized, matched.start()):
            return matched
    return None


DIALOGUE_ACT_RULES: Tuple[DialogueActRule, ...] = (
    DialogueActRule(
        "promise_broken", "promise_broken", 70,
        _compile(
            r"\b(?:i|we)\s+(?:just\s+)?(?:broke|break|failed to keep|didn't keep|did not keep)\s+(?:my|our|the|a)\s+(?:promise|word)\b",
            r"(?:我|我们)(?:又|真的|还是)?(?:食言了|失约了|违背了(?:我们的?)?(?:承诺|约定|诺言)|(?:没有|没能)(?:遵守|守住)(?:我们的?)?(?:承诺|约定|诺言))",
        ),
    ),
    DialogueActRule(
        "boundary_violation", "boundary_violation", 60,
        _compile(
            r"\b(?:shut up|i hate you|i despise you|you(?:'re| are) (?:worthless|stupid|useless|pathetic)|go to hell|get lost|fuck (?:you|off)|nobody (?:wants|cares about|likes) you)\b",
            r"(?:闭嘴|滚开|滚蛋|去死|我恨你|你真(?:没用|废物)|没人(?:在乎|喜欢)你|别烦我|你让我恶心)",
        ),
    ),
    DialogueActRule(
        "conflict", "conflict", 50,
        _compile(
            r"\b(?:you(?:'re| are) wrong|i disagree|that(?:'s| is) (?:not true|wrong)|you(?:'re| are) lying|i(?:'m| am) (?:angry|furious|upset|disappointed) (?:at|with|in) you|stop (?:lying|pretending|hiding))\b",
            r"(?:你错了|我不同意|不是这样的|你(?:在)?骗人|我很生气|我对你很失望|我们需要谈谈|你让我很失望)",
        ),
    ),
    DialogueActRule(
        "promise_kept", "promise_kept", 40,
        _compile(
            r"\b(?:i|we)\s+(?:kept|keep|honou?red)\s+(?:my|our|the|a)\s+(?:promise|word)\b",
            r"\bi did (?:what|as) i promised\b",
            r"(?:我|我们)(?:守约了|没有食言|遵守了(?:我们的?)?(?:承诺|约定|诺言)|做到了答应你的事|说到做到)",
        ),
    ),
    DialogueActRule(
        "milestone", "milestone", 30,
        _compile(
            r"\b(?:happy anniversary|our anniversary|our first (?:date|meeting|kiss)|thank you for (?:everything|being there|staying|always being there)|i(?:'ll| will) never forget (?:this|tonight|today)|i love you)\b",
            r"(?:纪念日快乐|我们的纪念日|谢谢你(?:一直)?(?:陪着我|为我做的一切|在我身边)|我不会忘记(?:今天|今晚|这一刻)|我爱你|认识你真好)",
        ),
    ),
    DialogueActRule(
        "vulnerability", "vulnerability", 20,
        _compile(
            r"\b(?:i(?:'m| am) (?:so |really |a little )?(?:scared|afraid|anxious|worried|lonely|hurt|sad|vulnerable|exhausted|overwhelmed)|i feel (?:scared|afraid|anxious|lonely|hurt|sad|overwhelmed)|i need (?:you|a friend|someone)(?: to talk to)?(?=\s*(?:[.,!?;:]|$))|i trust you|i want to tell you something)\b",
            r"(?:我(?:很|好|有点|真的)?(?:害怕|难过|伤心|焦虑|孤独|寂寞|委屈|脆弱)|我(?:有点|很|好)?累|我信任你|我需要你(?=\s*(?:[.,!?;:，。！？；：]|$))|我想跟你说个心事|我想告诉你一件事)",
        ),
    ),
    DialogueActRule(
        "apology", "repair", 10,
        _compile(
            r"\b(?:i(?:'m| am) (?:so |really |truly )?sorry|i apologi[sz]e|my apologies|forgive me|let'?s make (?:up|peace)|i want to (?:repair|fix) (?:us|things|(?:this|our) (?:relationship|marriage|friendship))|i was wrong|i didn'?t mean (?:it|to hurt you))\b",
            r"(?:对不起|抱歉|我错了|原谅我|我们和好吧|我来道歉|向你道歉|我不该那样说|我不是故意的)",
        ),
    ),
)


def normalize_dialogue_text(text: Any) -> str:
    """Normalise and bound dialogue text before cue matching."""
    if not isinstance(text, str):
        raise ValueError("text must be a string")
    if len(text) > MAX_DIALOGUE_ACT_CHARS:
        raise ValueError(f"text must be at most {MAX_DIALOGUE_ACT_CHARS} characters")
    normalized = unicodedata.normalize("NFKC", text).casefold()
    normalized = normalized.replace("\u2019", "'").replace("\u2018", "'")
    return re.sub(r"\s+", " ", normalized).strip()


def classify_dialogue_act(text: Any) -> Optional[DialogueAct]:
    """Return the highest-priority explicit relationship act, or ``None``."""
    normalized = normalize_dialogue_text(text)
    if not normalized:
        return None
    for rule in DIALOGUE_ACT_RULES:
        for pattern in rule.patterns:
            matched = _unnegated_search(pattern, normalized)
            if matched:
                return DialogueAct(rule.act, rule.event_type, matched.group(0),
                                   rule.priority)
    return None


def plan_dialogue_act(
    text: Any,
    state: Mapping[str, Any],
    events: Iterable[Mapping[str, Any]],
    *,
    now: float,
    source_turn: int,
    conversation_id: Optional[str] = None,
    **transition_options: Any,
) -> Optional[Tuple[DialogueAct, Transition]]:
    """Classify one utterance and plan its guarded transition.

    Returns ``None`` when no explicit dialogue act matched; otherwise the act
    and the ``Transition`` from the shared policy, including any skip reason.
    """
    act = classify_dialogue_act(text)
    if act is None:
        return None
    transition = plan_transition(
        act.event_type, state, events, now=now, source_turn=source_turn,
        conversation_id=conversation_id, **transition_options,
    )
    return act, transition
