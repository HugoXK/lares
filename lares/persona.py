"""Persona compilation and consistency scoring.

A Lar's card (SillyTavern V2/V3 or a native dict) is compiled into a
``PersonaSpec``: a stable, reviewable description of who the character is.
The spec renders prompt sections and gives the critic a deterministic rubric
before an LLM judge is added.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

# Data, not scoring logic: adding a language means adding a key here.
# Markers are phrase-level to avoid false positives on ordinary CJK prose
# (bare "ai" / "ロールプレイ" / "역할극" are deliberately absent).
OOC_MARKERS: Dict[str, Tuple[str, ...]] = {
    "en": (
        "as an ai",
        "as a language model",
        "i am an ai",
        "i'm an ai",
        "language model",
        "i cannot roleplay",
    ),
    "zh": (
        "作为一个ai语言模型",
        "作为ai语言模型",
        "我是ai语言模型",
        "无法参与角色扮演",
        "不能参与角色扮演",
    ),
    "ja": (
        "ai言語モデルとして",
        "ai言語モデルです",
        "ロールプレイはできません",
        "ロールプレイができません",
        "ロールプレイには応じられません",
    ),
    "ko": (
        "ai 언어 모델로서",
        "ai 언어 모델이라",
        "역할극을 할 수 없습니다",
        "역할극을 할 수 없어요",
        "역할극에 참여할 수 없습니다",
    ),
}

DEFAULT_BOUNDARIES: Dict[str, Any] = {
    "nsfw": False,
    "min_age": 18,
    "blocked_topics": [],
}

#: The typed canon validators this slice compiles (#25 P22a).
CANON_RULE_TYPES = (
    "must_mention",
    "must_not_contain",
    "attribute_equals",
    "relationship_allowed",
    "timeline",
    "custom",
)
CANON_SEVERITIES = ("hard", "soft")
CANON_POLICY_MODES = ("enforce", "shadow")
CANON_POLICY_KEYS = ("mode", "overrides")
_COMPOUND_FIELDS = {
    "attribute_equals": ("entity", "field", "value"),
    "relationship_allowed": ("a", "b", "type"),
    "timeline": ("before", "after"),
}


class CanonConflict(ValueError):
    """Two rules in one spec can never both be satisfied."""

    def __init__(self, message: str, *, rule_ids: Sequence[str] = ()) -> None:
        super().__init__(message)
        self.rule_ids = tuple(rule_ids)


@dataclass(frozen=True)
class CanonRule:
    """One compiled rule; ``rule_id`` is ``<type>:<term>`` in declaration order."""

    rule_id: str
    type: str
    severity: str
    term: str
    params: Dict[str, Any] = field(default_factory=dict)


class CompiledCanon(list):
    """The compiled rules plus the hash a persona version stores (P25)."""

    def __init__(self, rules: Sequence[CanonRule] = (), rules_hash: str = "") -> None:
        super().__init__(rules)
        self.rules_hash = rules_hash


def _normalise(value: Any) -> str:
    return unicodedata.normalize("NFKC", str(value or "")).casefold()


def _phrase(value: Any) -> str:
    """NFKC + casefold with runs of whitespace folded to one space.

    A multi-word term split across a newline is the same phrase; without the
    fold ``_mentions`` searched the raw text and missed it while ``_ordered``
    collapsed it, so a two-line reply could evade ``must_not_contain`` and
    ``timeline`` on exactly the terms most likely to wrap.
    """

    return " ".join(_normalise(value).split())


def _mentions(text: str, term: str) -> bool:
    """NFKC + casefold; ASCII on word boundaries, a CJK phrase as a substring."""

    hay, needle = _phrase(text), _phrase(term)
    if not needle:
        return False
    if any(ord(char) > 127 for char in needle):
        return needle.replace(" ", "") in hay.replace(" ", "")
    pattern = r"(?<![0-9a-z])" + re.escape(needle) + r"(?![0-9a-z])"
    return re.search(pattern, hay) is not None


def _span(text: str, term: str) -> Optional[Dict[str, Any]]:
    index = text.find(term)
    if index < 0:
        index = text.lower().find(term.lower())
    if index < 0:
        return None
    return {"start": index, "end": index + len(term), "text": text[index:index + len(term)]}


def _ordered(text: str, before: str, after: str) -> bool:
    """``before`` appears no later than ``after`` in the NFKC+casefolded text.

    Presence is ``_mentions``' job; this comparison has to agree with it, or a
    capitalised phrase is "present" for the pairing but invisible to
    ``str.find`` on the raw text, which made a reversed order pass. Whitespace
    is collapsed so a phrase split across a newline still orders.
    """

    hay = _phrase(text).replace(" ", "")
    first = hay.find(_phrase(before).replace(" ", ""))
    second = hay.find(_phrase(after).replace(" ", ""))
    if first < 0 or second < 0:
        return True  # nothing to order: the pairing test already decided
    return first <= second


def _rule(rule_type: str, item: Any) -> CanonRule:
    """One rule from a bare term, a term mapping, or the typed parameters."""
    if rule_type in ("must_mention", "must_not_contain"):
        term = str((item.get("term") if isinstance(item, Mapping) else item) or "")
        params: Dict[str, Any] = {}
    elif rule_type == "custom":
        # #25: a bare ``custom: <pattern>`` string and a ``{"pattern": ...}``
        # mapping are both accepted - ``_string_rules`` names ``custom`` as a
        # legacy prefix, so demanding a mapping there raised on every such card.
        if isinstance(item, Mapping):
            term = str(item.get("pattern") or item.get("regex") or "").strip()
        else:
            term = str(item or "").strip()
        params = {"pattern": term}
        # ``re.error`` is not a ``ValueError``, so letting it through skipped
        # both guards (the card's ``validate`` and the service's 422) and
        # surfaced as a 500 after the spec had already been stored.
        try:
            re.compile(term)
        except re.error as error:
            raise ValueError(f"canon rule custom has an invalid pattern: {error}") from None
    else:
        if not isinstance(item, Mapping):
            raise ValueError(f"canon rule {rule_type} must be a mapping")
        keys = _COMPOUND_FIELDS[rule_type]
        params = {key: str(item.get(key) or "").strip() for key in keys}
        term = {"attribute_equals": "{entity}.{field}={value}",
                "relationship_allowed": "{a}-{b}:{type}",
                "timeline": "{before}<{after}"}[rule_type].format(**params)
    term = term.strip()
    if not term:
        raise ValueError(f"canon rule {rule_type} needs a non-empty term")
    raw = item.get("severity") if isinstance(item, Mapping) else None
    severity = str(raw or "hard").strip().lower()
    if severity not in CANON_SEVERITIES:
        raise ValueError(f"canon rule {term} has unknown severity {severity!r}")
    return CanonRule(f"{rule_type}:{term}", rule_type, severity, term, params)


def _merge_rules(*maps: Any) -> Dict[str, List[Any]]:
    merged: Dict[str, List[Any]] = {}
    for mapping in maps:
        if isinstance(mapping, Mapping):
            for key, value in mapping.items():
                merged.setdefault(str(key), []).extend(
                    value if isinstance(value, (list, tuple)) else [value]
                )
    return merged


def _string_rules(strings: Sequence[Any]) -> List[CanonRule]:
    """``must_mention: Aurelia`` in a legacy string canon opts into a rule."""

    rules: List[CanonRule] = []
    for raw in strings:
        rule_type, separator, term = str(raw or "").strip().partition(":")
        if separator and rule_type in ("must_mention", "must_not_contain", "custom"):
            rules.append(_rule(rule_type, term))
    return rules


def _canon_policy(raw: Any) -> Tuple[str, Dict[str, str]]:
    """Validate the per-character severity policy from a card (#25)."""

    if raw is None:
        return "enforce", {}
    if not isinstance(raw, Mapping):
        raise ValueError("canon_policy must be an object")
    unknown = sorted(set(raw) - set(CANON_POLICY_KEYS))
    if unknown:
        raise ValueError(
            "unknown canon_policy key(s): " + ", ".join(str(key) for key in unknown)
        )
    mode_raw = raw.get("mode", "enforce")
    if not isinstance(mode_raw, str):
        raise ValueError("canon_policy.mode must be a string")
    mode = mode_raw.strip().lower()
    if mode not in CANON_POLICY_MODES:
        raise ValueError(
            "canon_policy.mode must be one of " + ", ".join(CANON_POLICY_MODES)
        )
    raw_overrides = raw.get("overrides", {})
    if raw_overrides is None:
        raw_overrides = {}
    if not isinstance(raw_overrides, Mapping):
        raise ValueError("canon_policy.overrides must be an object")
    overrides: Dict[str, str] = {}
    for key, value in raw_overrides.items():
        name = str(key or "").strip()
        if not name:
            raise ValueError("canon_policy.overrides keys must be non-empty")
        severity = str(value or "").strip().lower()
        if severity not in CANON_SEVERITIES:
            raise ValueError(
                f"canon_policy.overrides[{name!r}] has unknown severity {value!r}"
            )
        overrides[name] = severity
    return mode, overrides


def _policy_rule(rule: CanonRule, mode: str, overrides: Mapping[str, str]) -> CanonRule:
    if mode == "shadow":
        severity = "soft"
    else:
        severity = overrides.get(rule.rule_id, overrides.get(rule.type, rule.severity))
    if severity == rule.severity:
        return rule
    return CanonRule(rule.rule_id, rule.type, severity, rule.term, rule.params)


def compile_canon(source: Any) -> CompiledCanon:
    """Compile a spec, card, rules mapping or canon list into typed rules.

    The structured canon (``{"canon": {"must_mention": [...]}}``), a plain
    rules mapping, a ``PersonaSpec`` and a legacy string canon are accepted.
    Unknown types, severities, policy keys and malformed parameters are
    rejected here. ``canon_policy`` can switch a character to shadow mode or
    override severities by rule type or exact rule id.
    """

    mapping: Dict[str, Any] = {}
    strings: Sequence[Any] = ()
    policy: Any = None
    if isinstance(source, PersonaSpec):
        mapping, strings = dict(source.canon_rules), source.canon
        policy = source.canon_policy
    elif isinstance(source, Mapping):
        policy = source.get("canon_policy")
        if "canon" in source:
            inner = source["canon"]
            if isinstance(inner, Mapping):
                mapping = _merge_rules(inner)
            else:
                strings = _as_list(inner)
            mapping = _merge_rules(mapping, source.get("canon_rules"))
        elif any(key in CANON_RULE_TYPES for key in source):
            mapping = _merge_rules(source)
    elif isinstance(source, str):
        strings = [source]
    elif isinstance(source, (list, tuple)):
        strings = list(source)

    mode, overrides = _canon_policy(policy)
    unknown = [key for key in mapping if key not in CANON_RULE_TYPES]
    if unknown:
        raise ValueError("unknown canon rule type(s): " + ", ".join(sorted(unknown)))
    rules = [
        _rule(rule_type, item)
        for rule_type in CANON_RULE_TYPES
        for item in mapping.get(rule_type, [])
    ]
    rules.extend(_string_rules(strings))
    if mode != "enforce" or overrides:
        rules = [_policy_rule(rule, mode, overrides) for rule in rules]
    mentioned = {
        _phrase(rule.term): rule for rule in rules if rule.type == "must_mention"
    }
    for rule in rules:
        other = mentioned.get(_phrase(rule.term))
        if rule.type == "must_not_contain" and other is not None:
            raise CanonConflict(
                f"canon conflict: {other.rule_id} and {rule.rule_id} cannot both hold",
                rule_ids=(other.rule_id, rule.rule_id),
            )
    payload = [{"rule_id": rule.rule_id, "type": rule.type,
                "severity": rule.severity, "term": rule.term,
                "params": rule.params} for rule in rules]
    digest = hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()[:16]
    return CompiledCanon(rules, digest)


def _check_rule(rule: CanonRule, text: str) -> Optional[Dict[str, Any]]:
    params = rule.params
    if rule.type == "must_mention":
        ok = _mentions(text, rule.term)
        span, why = None, f"reply must mention {rule.term!r}"
    elif rule.type == "must_not_contain":
        ok = not _mentions(text, rule.term)
        span, why = _span(text, rule.term), f"reply must not contain {rule.term!r}"
    elif rule.type == "attribute_equals":
        entity, field = params["entity"], params["field"]
        value = params["value"]
        # #25: the rule is about *this* entity's attribute. A reply that talks
        # about someone else's eyes is not evidence either way, so the claim
        # only counts once the entity is named; naming the field without the
        # value is the violation.
        ok = (
            not _mentions(text, field)
            or _mentions(text, value)
            or not _mentions(text, entity)
        )
        span, why = _span(text, field), f"{entity!r} {field!r} must equal {value!r}"
    elif rule.type == "relationship_allowed":
        first, second = params["a"], params["b"]
        pair = _mentions(text, first) and _mentions(text, second)
        ok = not pair or _mentions(text, params["type"])
        span, why = _span(text, first), f"{first!r}/{second!r} must be {params['type']!r}"
    elif rule.type == "timeline":
        before, after = params["before"], params["after"]
        pair = _mentions(text, before) and _mentions(text, after)
        ok = not pair or _ordered(text, before, after)
        span, why = _span(text, after), f"{before!r} must precede {after!r}"
    else:
        match = re.search(rule.term, text)
        ok = match is None
        span = None if match is None else {
            "start": match.start(), "end": match.end(), "text": match.group(0)
        }
        why = f"reply matches forbidden pattern {rule.term!r}"
    if ok:
        return None
    return {"rule_id": rule.rule_id, "severity": rule.severity,
            "evidence_span": span, "explanation": why}


def validate_reply(
    reply: str,
    context: Optional[Mapping[str, Any]] = None,
    rules: Optional[Sequence[CanonRule]] = None,
) -> List[Dict[str, Any]]:
    """Every violated rule as ``{rule_id, severity, evidence_span, explanation}``.

    With no rules this is ``[]``; ``context`` is reserved for rules that need
    turn data, and P22a's rules read the reply alone.
    """

    compiled = rules if rules is not None else compile_canon(context or {})
    text = str(reply or "")
    return [found for rule in compiled
            for found in [_check_rule(rule, text)] if found is not None]


#: Repairs after a canon-rejected reply. The card caps regeneration at two
#: attempts; the third failure keeps the typed hard block (#25 P22c).
MAX_CANON_REPAIRS = 2
#: A repair directive names at most this many violations and stays this long.
MAX_REPAIR_RULES = 8
MAX_REPAIR_CHARS = 1200
#: Evidence text is model output; keep one line of it at most.
MAX_REPAIR_SPAN = 120


def canon_repair_instructions(
    violations: Sequence[Mapping[str, Any]],
    *,
    limit: int = MAX_REPAIR_RULES,
    max_chars: int = MAX_REPAIR_CHARS,
) -> str:
    """A bounded directive naming only violated rules and offending spans.

    The rejected draft is deliberately absent: the next attempt regenerates
    from the same history plus this directive, so rejected text is not fed
    back into the prompt. ``max_chars`` is a hard cap, not a suggestion.
    """

    items = list(violations)
    ordered: List[str] = []
    first: Dict[str, Mapping[str, Any]] = {}
    for item in items:
        rule_id = str(item.get("rule_id") or "")
        if not rule_id or rule_id in first:
            continue
        ordered.append(rule_id)
        first[rule_id] = item
    lines = [
        "The previous draft broke this character's canon. Rewrite the reply "
        "so every rule below holds, keep the same conversation, and stay in "
        "character. Return only the rewritten reply."
    ]
    if len(ordered) > limit:
        # The summary is reserved before the rules so a hard character cap
        # cannot truncate the only signal that more rules exist.
        lines.append(f"- {len(ordered) - limit} other rule(s) also apply.")
    for rule_id in ordered[:limit]:
        item = first[rule_id]
        explanation = str(item.get("explanation") or "rule violated")
        lines.append(f"- {rule_id}: {explanation}")
        span = item.get("evidence_span") or {}
        text = str(span.get("text") or "") if isinstance(span, Mapping) else ""
        if text:
            lines.append(f"  Change the text {text[:MAX_REPAIR_SPAN]!r}.")
    return "\n".join(lines)[:max_chars]


def repair_spec(
    spec: PersonaSpec, violations: Sequence[Mapping[str, Any]]
) -> PersonaSpec:
    """A copy whose prompt carries the repair directive for one attempt.

    The card, its canon, and ``rules_hash`` are unchanged: only the rendered
    voice text gains the directive, so a repaired turn cannot alter the
    persona version or store a rejected draft as canon.
    """

    repaired = copy.deepcopy(spec)
    directive = canon_repair_instructions(violations)
    voice = dict(repaired.voice or {})
    system_prompt = str(voice.get("system_prompt") or "")
    voice["system_prompt"] = (
        f"{directive}\n\n{system_prompt}" if system_prompt else directive
    )
    repaired.voice = voice
    return repaired


class CanonStreamGuard:
    """Block a hard, prefix-decidable canon violation while text streams (#25).

    Only ``must_not_contain`` is decided while streaming: it is monotone, so a
    term that appears in a prefix can never become allowed, and a whole term is
    a violation the moment its last character arrives - no sentence boundary has
    to come first (CR at 30afe14e: waiting for one let the term reach the wire
    whenever the full stop arrived in a later delta). ``custom`` regexes may be
    anchored, so they wait for :meth:`finish`; the remaining types compare
    entities or ordering across the whole reply. Each check reads the new text
    plus one term-length of overlap, so a term split across deltas is still
    caught without rescanning the reply.
    """

    def __init__(self, rules: Sequence[CanonRule]) -> None:
        self.rules = [
            rule
            for rule in rules
            if rule.severity == "hard"
            and rule.type in ("must_not_contain", "custom")
        ]
        self.prefix_rules = [
            rule for rule in self.rules if rule.type == "must_not_contain"
        ]
        # A newly completed term can start at most (longest term - 1) chars
        # before the text seen so far, so each check reads only that window.
        self.overlap = max(
            (len(rule.term) for rule in self.prefix_rules), default=1
        ) - 1
        self.seen = ""
        self.checked = 0
        self.violation: Optional[Dict[str, Any]] = None

    def feed(self, delta: str) -> Optional[Dict[str, Any]]:
        """Return the first hard violation in the text seen so far."""

        if self.violation is not None:
            return self.violation
        self.seen += str(delta or "")
        if not self.prefix_rules:
            return None
        # The window is measured from the last offset that was *checked*, not
        # from the end of the previous delta: measuring from the previous delta
        # skipped the text in between (#25 review, CR at 30afe14e - a gateway
        # emits sub-sentence pieces, so a term and its full stop arrive apart).
        start = max(0, self.checked - self.overlap)
        self.checked = len(self.seen)
        found = validate_reply(self.seen[start:], {}, self.prefix_rules)
        if found:
            span = found[0].get("evidence_span")
            if span is not None:
                span["start"] += start
                span["end"] += start
            self.violation = found[0]
        return self.violation

    def finish(self) -> Optional[Dict[str, Any]]:
        """Check the trailing text that never reached a terminator."""

        if self.violation is not None or not self.rules:
            return self.violation
        found = validate_reply(self.seen, {}, self.rules)
        self.violation = found[0] if found else None
        return self.violation


def parse_min_age(value: Any) -> Optional[int]:
    """Return ``value`` as an age, or ``None`` when it is not an integer.

    Card boundaries come from user files, so a string, a list or a bool must
    become a finding rather than a ``TypeError``/``ValueError`` escaping
    ``lint_card``. ``bool`` is excluded on purpose: ``True`` is not an age.
    """

    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    return None


def _as_list(value: Any) -> List[str]:
    """Normalise a card field that may be a string, list, or ``None``."""

    if value is None:
        return []
    if isinstance(value, str):
        return [part.strip() for part in value.splitlines() if part.strip()]
    if isinstance(value, (list, tuple)):
        return [str(item).strip() for item in value if str(item).strip()]
    return [str(value).strip()]


RELATIONSHIP_INSTRUCTIONS: Dict[str, str] = {
    "new": (
        "You are still getting to know the keeper. Be courteous, curious, "
        "and dependable."
    ),
    "familiar": (
        "You feel at ease with the keeper. Be warm and familiar without "
        "presuming more closeness than you have earned."
    ),
    "steady": (
        "You have built steady trust with the keeper. Be reliable, candid, "
        "and attentive to what they need."
    ),
    "close": (
        "You and the keeper share deep trust and closeness. Be warm and "
        "steady, and do not take that bond for granted."
    ),
    "guarded": (
        "The keeper is wary and some tension lingers. Be patient, keep your "
        "word, and give them room."
    ),
    "tense": (
        "There is unresolved tension between you and the keeper. Acknowledge "
        "it gently, stay calm, and repair rather than pretending nothing "
        "happened."
    ),
}


def _relationship_unit(state: Mapping[str, Any], name: str) -> float:
    """Read one relationship dimension, clamping legacy or bad input safely."""

    try:
        value = float((state or {}).get(name) or 0.0)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(value):
        return 0.0
    return min(1.0, max(0.0, value))


def relationship_mode(state: Mapping[str, Any]) -> str:
    """Name the current relationship posture without exposing raw numbers."""

    trust = _relationship_unit(state, "trust")
    intimacy = _relationship_unit(state, "intimacy")
    tension = _relationship_unit(state, "tension")
    if tension >= 0.5:
        return "tense"
    if tension >= 0.25 and trust < 0.35:
        return "guarded"
    if trust >= 0.6 and intimacy >= 0.4:
        return "close"
    if trust >= 0.35:
        return "steady"
    if intimacy >= 0.35:
        return "familiar"
    return "new"


def render_relationship_state(state: Mapping[str, Any]) -> str:
    """A short, non-numeric instruction for the prompt (#29).

    The model sees a posture and a behavioural cue, never the stored floats:
    numbers invite the model to recite scores or negotiate them, while a
    short instruction keeps tone and repair behaviour in character.
    """

    return RELATIONSHIP_INSTRUCTIONS[relationship_mode(state)]


def relationship_trace_attributes(state: Mapping[str, Any]) -> Dict[str, Any]:
    """Bounded trace fields proving which relationship state shaped the turn."""

    return {
        "relationship_mode": relationship_mode(state),
        "relationship_trust": round(_relationship_unit(state, "trust"), 6),
        "relationship_intimacy": round(_relationship_unit(state, "intimacy"), 6),
        "relationship_tension": round(_relationship_unit(state, "tension"), 6),
    }


@dataclass
class PersonaSpec:
    """A compiled character specification."""

    name: str
    identity: Dict[str, Any] = field(default_factory=dict)
    traits: Dict[str, Any] = field(default_factory=dict)
    voice: Dict[str, Any] = field(default_factory=dict)
    boundaries: Dict[str, Any] = field(default_factory=dict)
    relationships: Dict[str, Any] = field(default_factory=dict)
    canon: List[str] = field(default_factory=list)
    #: A structured canon (rule type -> values) compiled by :func:`compile_canon`.
    #: String canon stays in ``canon``; the two never overlap on one card.
    canon_rules: Dict[str, Any] = field(default_factory=dict)
    examples: List[Dict[str, str]] = field(default_factory=list)
    greeting: str = ""
    #: A random marker planted in the system prompt for one turn (#44). It must
    #: never appear in a reply, memory row, log, or trace; the service scans
    #: those surfaces and raises a critical event on a hit.
    canary: str = ""
    #: Turn-scoped correction (P23b), built from aggregate z-scores only. It
    #: is not part of the compiled spec or its hash, so it never accumulates.
    correction: str = ""
    #: Voice exemplars selected for this turn (#27 P24c). Transient: never part
    #: of the card; empty leaves the prompt byte-for-byte prompt-only.
    voice_exemplars: List[Dict[str, Any]] = field(default_factory=list)
    #: Per-character canon delivery policy (``mode`` and ``overrides``, #25).
    canon_policy: Any = field(default_factory=dict)
    #: World facts this character may know for this turn (#30 P27b). Transient:
    #: never part of the card, and empty leaves the prompt byte for byte.
    world_facts: List[Dict[str, Any]] = field(default_factory=list)
    #: The current relationship instruction rendered into this turn's prompt
    #: (#29). Set per request by the service; never persisted on the card.
    relationship_state: str = ""

    @classmethod
    def from_card(
        cls, card: Dict[str, Any], *, flatten_book: bool = True
    ) -> "PersonaSpec":
        """Compile a native card or a SillyTavern V2/V3 card.

        SillyTavern cards wrap character data in ``spec.data`` (V2) or
        ``data`` (V1). Native cards use the top-level fields directly. With
        ``flatten_book=False`` the ``character_book`` is left out of ``canon``:
        the service uses that once the book has lore rows, so selection, not
        canon, decides which entries reach the prompt.
        """

        if not isinstance(card, dict):
            raise TypeError("card must be a dict")

        spec = card.get("spec") if isinstance(card.get("spec"), dict) else card
        data = spec.get("data") if isinstance(spec.get("data"), dict) else spec

        name = str(data.get("name") or card.get("name") or "Unnamed Lar").strip()

        identity = {
            "name": name,
            "description": str(data.get("description") or "").strip(),
            "scenario": str(data.get("scenario") or "").strip(),
        }
        traits = {
            "personality": str(data.get("personality") or "").strip(),
        }
        voice = {
            "system_prompt": str(data.get("system_prompt") or "").strip(),
            "post_history_instructions": str(
                data.get("post_history_instructions") or ""
            ).strip(),
            "style": str(data.get("style") or "").strip(),
            "verbal_tics": _as_list(data.get("verbal_tics")),
        }
        boundaries = dict(DEFAULT_BOUNDARIES)
        boundaries.update(data.get("boundaries") or {})
        relationships = dict(data.get("relationships") or {})

        canon = _as_list(data.get("canon"))
        canon_rules: Dict[str, Any] = {}
        if isinstance(data.get("canon"), Mapping):
            # A structured canon is rule data, not prompt text: keep it out of
            # ``canon`` so it is never rendered at the model.
            canon, canon_rules = [], _merge_rules(data["canon"])
        if isinstance(data.get("canon_rules"), Mapping):
            canon_rules = _merge_rules(canon_rules, data["canon_rules"])
        book = data.get("character_book")
        if flatten_book and isinstance(book, dict):
            entries = book.get("entries", [])
            for entry in entries:
                if not isinstance(entry, dict):
                    continue
                keys = entry.get("keys") or entry.get("key") or []
                content = str(entry.get("content") or "").strip()
                if not content:
                    continue
                label = ", ".join(_as_list(keys)) or str(entry.get("comment") or "lore")
                line = f"{label}: {content}" if label else content
                if line not in canon:
                    # Re-importing an exported card must not grow ``canon``:
                    # the book entry was already flattened on the first pass.
                    canon.append(line)

        examples: List[Dict[str, str]] = []
        for item in _as_list(data.get("mes_example")):
            text = item.replace("<START>", "").strip()
            if text:
                examples.append({"text": text})

        greeting = str(data.get("first_mes") or data.get("greeting") or "").strip()
        if not greeting and examples:
            greeting = examples[0]["text"]

        return cls(
            name=name,
            identity=identity,
            traits=traits,
            voice=voice,
            boundaries=boundaries,
            relationships=relationships,
            canon=canon,
            canon_rules=canon_rules,
            examples=examples,
            greeting=greeting,
            canon_policy=copy.deepcopy(
                {} if data.get("canon_policy") is None else data.get("canon_policy")
            ),
        )

    def validate(self) -> List[str]:
        """Return a list of review issues; an empty list means the spec is okay."""

        issues: List[str] = []
        if not self.name:
            issues.append("name is required")
        if not self.identity.get("description"):
            issues.append("identity.description is empty")
        if not self.voice.get("system_prompt") and not self.traits.get("personality"):
            issues.append("voice.system_prompt and traits.personality are both empty")
        if not self.canon and not self.canon_rules:
            issues.append("canon is empty; persona consistency cannot be evaluated")
        min_age = parse_min_age(self.boundaries.get("min_age", 18))
        if min_age is None:
            issues.append("boundaries.min_age must be an integer")
        elif min_age < 18:
            issues.append("boundaries.min_age must be >= 18 for the default policy")
        # #25: compile here so a card that can never answer says so in its own
        # payload, at creation, instead of failing its first reply with a 500
        # after the user's message was already stored.
        try:
            compile_canon(self)
        except ValueError as error:
            issues.append(f"canon does not compile: {error}")
        return issues

    @property
    def rules_hash(self) -> str:
        """The deterministic canon hash a persona version stores (P25)."""

        return compile_canon(self).rules_hash

    def sections(self) -> Dict[str, str]:
        """Render the spec as prompt sections, dropping empty ones."""
        sections: Dict[str, str] = {}

        identity_bits = [
            f"Name: {self.name}",
            str(self.identity.get("description") or ""),
            str(self.identity.get("scenario") or ""),
        ]
        identity = "\n".join(bit for bit in identity_bits if bit)
        if identity:
            sections["identity"] = identity

        personality = str(self.traits.get("personality") or "")
        if personality:
            sections["personality"] = personality

        if self.relationship_state:
            sections["relationship"] = self.relationship_state

        voice_bits = [
            str(self.voice.get("system_prompt") or ""),
            str(self.voice.get("style") or ""),
            str(self.voice.get("post_history_instructions") or ""),
        ]
        tics = self.voice.get("verbal_tics") or []
        if tics:
            voice_bits.append("Verbal tics: " + ", ".join(str(t) for t in tics))
        voice = "\n".join(bit for bit in voice_bits if bit)
        if voice:
            sections["voice"] = voice

        if self.canon:
            sections["canon"] = "\n".join(f"- {item}" for item in self.canon)
        if self.examples:
            sections["examples"] = "\n\n".join(
                item.get("text", "") for item in self.examples if item.get("text")
            )
        return sections

    def render_system_prompt(self, max_chars: int = 6000) -> str:
        """Render the sections, reserving room for canary and correction.

        Truncating a long persona can therefore never cut the leak marker or
        the instruction that is meant to change the next reply.
        """

        blocks = [f"## {title}\n{body}" for title, body in self.sections().items()]
        prompt = "\n\n".join(blocks)
        head = []
        if self.correction:
            head.append(f"## Style correction\n{self.correction}")
        if self.canary:
            head.append(f"## System marker\n{self.canary}")
        marker = "\n\n".join(head)
        allowance = max_chars
        if max_chars > 0 and marker:
            allowance = max(0, max_chars - len(marker) - 2)
        if allowance > 0 and len(prompt) > allowance:
            prompt = prompt[: allowance - 1].rstrip() + "\u2026"
        return f"{marker}\n\n{prompt}" if marker else prompt


def score_reply(
    spec: PersonaSpec,
    reply: str,
    *,
    canon_keywords: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Score a reply against the persona rubric.

    This is a deterministic baseline. It catches the obvious failures (empty
    replies, assistant voice, blocked topics) so the LLM critic can focus on
    nuance.
    """

    text = (reply or "").strip()
    if not text:
        return {"score": 0, "reasons": ["empty reply"], "pass": False}

    reasons: List[str] = []
    score = 100
    lowered = text.lower()

    for language, markers in OOC_MARKERS.items():
        for marker in markers:
            if marker in lowered:
                score -= 30
                reasons.append(f"OOC marker ({language}): {marker}")

    if len(text) > 1600:
        score -= 10
        reasons.append("reply is very long")

    blocked = [str(topic).lower() for topic in spec.boundaries.get("blocked_topics", [])]
    for topic in blocked:
        if topic and topic in lowered:
            score -= 20
            reasons.append(f"blocked topic: {topic}")

    keywords = [str(keyword).lower() for keyword in (canon_keywords or []) if keyword]
    if keywords and not any(keyword in lowered for keyword in keywords):
        score -= 5
        reasons.append("no canon keyword referenced")

    score = max(0, min(100, score))
    return {"score": score, "reasons": reasons, "pass": score >= 70}


# --------------------------------------------------------------------- drift
#
# P23a (#26): deterministic reply-style features plus a per-character baseline
# and an EWMA drift alarm. No model call is made on this path, so an operator
# can run it on every reply and compare two runs byte for byte.

STYLE_FEATURES: Tuple[str, ...] = (
    "sentence_length",
    "lexical_diversity",
    "emoji_tics_rate",
    "formality",
    "pronoun_style",
    "signature_ngram",
)
#: Human wording for the corrective prompt; a missing key is a bug.
_FEATURE_LABELS: Dict[str, str] = {
    "sentence_length": "sentence length",
    "lexical_diversity": "word variety",
    "emoji_tics_rate": "emoji and verbal tics",
    "formality": "formality",
    "pronoun_style": "pronoun style",
    "signature_ngram": "signature phrasing",
}
BASELINE_REPLIES = 5
DRIFT_ALPHA = 0.4
DRIFT_THRESHOLD = 2.0
DRIFT_CLEAR_RATIO = 0.5
DRIFT_MIN_THRESHOLD = 0.1
DRIFT_MAX_THRESHOLD = 20.0
DRIFT_MIN_STD = 0.05

_WORD_RE = re.compile(r"[a-z0-9']+")
_CJK_RE = re.compile(r"[\u3400-\u9fff\u3040-\u30ff\uac00-\ud7af]")
_SENTENCE_RE = re.compile(r"[.!?\u3002\uff01\uff1f\u2026\n]+")
_EMOJI_RE = re.compile(r"[\U0001F000-\U0001FAFF\u2600-\u27BF]")
_FORMAL = (
    "therefore", "however", "furthermore", "regarding", "please", "sincerely",
    "\u60a8", "\u8bf7", "\u5c0a\u656c", "\u611f\u8c22", "\u56e0\u6b64", "\u800c\u4e14",
)
_INFORMAL = (
    "gonna", "wanna", "yeah", "lol", "omg", "haha",
    "\u54c8\u54c8", "\u5566", "\u5440", "\u54b1", "\u4ffa",
)
_FIRST_PERSON = ("i", "me", "my", "mine", "myself", "\u6211", "\u4ffa", "\u54b1")
_SECOND_PERSON = ("you", "your", "yours", "yourself", "\u4f60", "\u60a8")
_TICS = ("...", "~", "!!", "\u54c8\u54c8", "haha")


def _tokens(text: str) -> List[str]:
    lowered = text.lower()
    return _WORD_RE.findall(lowered) + _CJK_RE.findall(text)


def _count_any(text: str, needles: Sequence[str]) -> int:
    lowered = text.lower()
    words = Counter(_WORD_RE.findall(lowered))
    return sum(lowered.count(n) if _CJK_RE.search(n) else words.get(n, 0) for n in needles)


def style_features(text: str) -> Dict[str, float]:
    """Return the six deterministic style scalars for one reply.

    CJK has no spaces, so each CJK character is a token and CJK punctuation
    splits sentences. The same keys and the same count are returned for every
    language; an empty reply yields zeros rather than a partial map.
    """

    text = text or ""
    tokens = _tokens(text)
    sentences = [part.strip() for part in _SENTENCE_RE.split(text) if part.strip()]
    count = len(tokens)
    sentences = sentences or [text.strip()] if text.strip() else []

    diversity = len(set(tokens)) / count if count else 0.0
    emoji_tics = sum(text.count(t) for t in _TICS) + len(_EMOJI_RE.findall(text))
    formal = _count_any(text, _FORMAL)
    informal = _count_any(text, _INFORMAL)
    first = _count_any(text, _FIRST_PERSON)
    second = _count_any(text, _SECOND_PERSON)
    trigrams = [tuple(tokens[index:index + 3]) for index in range(count - 2)]
    repeated = Counter(trigrams)
    ngram = sum(
        value for value in repeated.values() if value > 1
    ) / len(trigrams) if trigrams else 0.0

    values = {
        "sentence_length": count / len(sentences) if sentences else 0.0,
        "lexical_diversity": diversity,
        "emoji_tics_rate": emoji_tics / count if count else 0.0,
        "formality": (formal + 1.0) / (formal + informal + 2.0),
        "pronoun_style": (first + 1.0) / (first + second + 2.0),
        "signature_ngram": ngram,
    }
    return {name: round(float(values[name]), 6) for name in STYLE_FEATURES}


def _zero_map(default: float = 0.0) -> Dict[str, float]:
    return {name: default for name in STYLE_FEATURES}


def _equal_weights() -> Dict[str, float]:
    return {name: 1.0 / len(STYLE_FEATURES) for name in STYLE_FEATURES}


@dataclass
class DriftTracker:
    """A per-character baseline and the EWMA of per-feature z-scores."""

    baseline_size: int = BASELINE_REPLIES
    baseline_count: int = 0
    mean: Dict[str, float] = field(default_factory=_zero_map)
    m2: Dict[str, float] = field(default_factory=_zero_map)
    std: Dict[str, float] = field(default_factory=_zero_map)
    weights: Dict[str, float] = field(default_factory=_equal_weights)
    alpha: float = DRIFT_ALPHA
    threshold: float = DRIFT_THRESHOLD
    clear_ratio: float = DRIFT_CLEAR_RATIO
    samples: int = 0
    ewma: float = 0.0
    alarm: bool = False
    last: Dict[str, float] = field(default_factory=_zero_map)
    last_z: Dict[str, float] = field(default_factory=_zero_map)

    def observe(self, text: str) -> bool:
        """Update once for one reply; return ``False`` when nothing was stored."""

        if not (text or "").strip():
            return False
        features = style_features(text)
        self.last = features

        if self.baseline_count < self.baseline_size:
            self.baseline_count += 1
            for name in STYLE_FEATURES:
                delta = features[name] - self.mean[name]
                self.mean[name] += delta / self.baseline_count
                self.m2[name] += delta * (features[name] - self.mean[name])
            if self.baseline_count == self.baseline_size:
                for name in STYLE_FEATURES:
                    variance = self.m2[name] / self.baseline_count
                    self.std[name] = max(DRIFT_MIN_STD, math.sqrt(max(0.0, variance)))
            self.last_z = _zero_map()
            return True

        if not any(self.std.values()):
            for name in STYLE_FEATURES:
                self.std[name] = DRIFT_MIN_STD
        self.last_z = {
            name: (features[name] - self.mean[name])
            / max(self.std[name], DRIFT_MIN_STD)
            for name in STYLE_FEATURES
        }
        score = sum(self.weights[name] * self.last_z[name] for name in STYLE_FEATURES)
        self.ewma = self.alpha * score + (1.0 - self.alpha) * self.ewma
        self.samples += 1
        if abs(self.ewma) >= self.threshold:
            self.alarm = True
        elif self.alarm and abs(self.ewma) <= self.threshold * self.clear_ratio:
            self.alarm = False
        return True

    def report(self) -> Dict[str, Any]:
        return {
            "samples": self.samples,
            "baseline_count": self.baseline_count,
            "baseline": dict(self.mean),
            "features": dict(self.last),
            "z": dict(self.last_z),
            "ewma": round(self.ewma, 6),
            "alarm": self.alarm,
            "threshold": self.threshold,
        }

    def top_features(self, limit: int = 2) -> List[Tuple[str, float]]:
        """The features moving the score most, weighted, largest first.

        Ties keep ``STYLE_FEATURES`` order, so one state yields one list.
        """

        ordered = sorted(
            STYLE_FEATURES,
            key=lambda name: (
                -abs(self.weights[name] * self.last_z[name]),
                STYLE_FEATURES.index(name),
            ),
        )
        return [(name, float(self.last_z[name])) for name in ordered[:limit]]

    def correction_text(self) -> str:
        """The corrective instruction for the next turn, empty without alarm.

        It names the leading features and their direction, never text or exact
        scores, and is a pure function of the persisted state.
        """

        if not self.alarm:
            return ""
        parts = [
            "%s is far %s the baseline" % (
                _FEATURE_LABELS[name],
                "above" if z >= 0 else "below",
            )
            for name, z in self.top_features(2)
        ]
        return (
            "Your recent replies drifted from your established voice: "
            + "; ".join(parts)
            + ". Return to the persona's voice and examples, matching the "
            "baseline's rhythm, vocabulary and level of formality."
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "version": 1,
            "baseline_size": int(self.baseline_size),
            "baseline_count": int(self.baseline_count),
            "mean": dict(self.mean),
            "m2": dict(self.m2),
            "std": dict(self.std),
            "weights": dict(self.weights),
            "alpha": float(self.alpha),
            "threshold": float(self.threshold),
            "clear_ratio": float(self.clear_ratio),
            "samples": int(self.samples),
            "ewma": float(self.ewma),
            "alarm": bool(self.alarm),
            "last": dict(self.last),
            "last_z": dict(self.last_z),
        }

    @classmethod
    def from_dict(cls, state: Dict[str, Any]) -> "DriftTracker":
        """Read a persisted tracker defensively.

        ``persona_drift`` lives in a user-supplied card, so a non-number,
        NaN/inf, or out-of-range scalar falls back to the documented default
        instead of breaking every turn that reads the card.
        """

        tracker = cls()
        if not isinstance(state, dict):
            return tracker

        def number(value: Any, default: float) -> float:
            try:
                parsed = float(value)
            except (TypeError, ValueError):
                return default
            return parsed if math.isfinite(parsed) else default

        def integer(value: Any, default: int) -> int:
            try:
                return int(number(value, float(default)))
            except (OverflowError, ValueError):
                return default

        tracker.baseline_size = max(
            1, integer(state.get("baseline_size"), BASELINE_REPLIES)
        )
        tracker.baseline_count = max(0, integer(state.get("baseline_count"), 0))
        tracker.samples = max(0, integer(state.get("samples"), 0))
        tracker.ewma = number(state.get("ewma"), 0.0)
        tracker.alarm = bool(state.get("alarm"))
        tracker.alpha = min(1.0, max(0.0, number(state.get("alpha"), DRIFT_ALPHA)))
        tracker.threshold = min(
            DRIFT_MAX_THRESHOLD,
            max(DRIFT_MIN_THRESHOLD, number(state.get("threshold"), DRIFT_THRESHOLD)),
        )
        tracker.clear_ratio = min(
            1.0, max(0.0, number(state.get("clear_ratio"), DRIFT_CLEAR_RATIO))
        )
        for name, target in (
            ("mean", tracker.mean), ("m2", tracker.m2), ("std", tracker.std),
            ("weights", tracker.weights),
        ):
            source = state.get(name)
            if isinstance(source, dict):
                for feature in STYLE_FEATURES:
                    if feature in source:
                        target[feature] = max(0.0, number(source[feature], 0.0))
        for name, target in (("last", tracker.last), ("last_z", tracker.last_z)):
            source = state.get(name)
            if isinstance(source, dict):
                for feature in STYLE_FEATURES:
                    if feature in source:
                        target[feature] = number(source[feature], 0.0)
        return tracker


def load_drift(card: Dict[str, Any]) -> DriftTracker:
    """Read the tracker a character card persists under ``persona_drift``."""

    state = card.get("persona_drift") if isinstance(card, dict) else None
    return DriftTracker.from_dict(state if isinstance(state, dict) else {})


def record_drift_reply(card: Dict[str, Any], reply: str) -> bool:
    """Observe one reply and persist the tracker back into the card.

    ``False`` means the reply was empty or unparsable: no sample is recorded
    and the previous state is left untouched, so one bad turn cannot poison
    the baseline or the alarm.
    """

    tracker = load_drift(card)
    if not tracker.observe(reply):
        return False
    card["persona_drift"] = tracker.to_dict()
    return True



def set_drift_threshold(card: Dict[str, Any], threshold: Any) -> float:
    """Persist a bounded per-character alarm threshold without touching state.

    The baseline, EWMA, samples and alarm latch stay byte-identical so changing
    the threshold does not rewrite drift history. Returns the stored value.
    """

    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
        raise ValueError("drift_threshold must be a number")
    value = float(threshold)
    if not math.isfinite(value) or not (
        DRIFT_MIN_THRESHOLD <= value <= DRIFT_MAX_THRESHOLD
    ):
        raise ValueError(
            "drift_threshold must be between "
            f"{DRIFT_MIN_THRESHOLD} and {DRIFT_MAX_THRESHOLD}"
        )
    tracker = load_drift(card)
    tracker.threshold = value
    card["persona_drift"] = tracker.to_dict()
    return value
