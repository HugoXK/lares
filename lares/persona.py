"""Persona compilation and consistency scoring.

A Lar's card (SillyTavern V2/V3 or a native dict) is compiled into a
``PersonaSpec``: a stable, reviewable description of who the character is.
The spec renders prompt sections and gives the critic a deterministic rubric
before an LLM judge is added.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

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
    examples: List[Dict[str, str]] = field(default_factory=list)
    greeting: str = ""
    #: A random marker planted in the system prompt for one turn (#44). It must
    #: never appear in a reply, memory row, log, or trace; the service scans
    #: those surfaces and raises a critical event on a hit.
    canary: str = ""
    #: Turn-scoped correction (P23b), built from aggregate z-scores only. It
    #: is not part of the compiled spec or its hash, so it never accumulates.
    correction: str = ""

    @classmethod
    def from_card(cls, card: Dict[str, Any]) -> "PersonaSpec":
        """Compile a native card or a SillyTavern V2/V3 card.

        SillyTavern cards wrap character data in ``spec.data`` (V2) or
        ``data`` (V1). Native cards use the top-level fields directly.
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
        book = data.get("character_book")
        if isinstance(book, dict):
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
            examples=examples,
            greeting=greeting,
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
        if not self.canon:
            issues.append("canon is empty; persona consistency cannot be evaluated")
        min_age = parse_min_age(self.boundaries.get("min_age", 18))
        if min_age is None:
            issues.append("boundaries.min_age must be an integer")
        elif min_age < 18:
            issues.append("boundaries.min_age must be >= 18 for the default policy")
        return issues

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
        tracker.threshold = max(0.1, number(state.get("threshold"), DRIFT_THRESHOLD))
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
