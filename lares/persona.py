"""Persona compilation and consistency scoring.

A Lar's card (SillyTavern V2/V3 or a native dict) is compiled into a
``PersonaSpec``: a stable, reviewable description of who the character is.
The spec renders prompt sections and gives the critic a deterministic rubric
before an LLM judge is added.
"""

from __future__ import annotations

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
        """Render a bounded system prompt from the compiled sections."""

        blocks = [f"## {title}\n{body}" for title, body in self.sections().items()]
        prompt = "\n\n".join(blocks)
        marker = f"## System marker\n{self.canary}" if self.canary else ""
        allowance = max_chars
        if max_chars > 0 and marker:
            # Reserve the marker's room before truncating the persona, so a
            # hash-like marker at the front can never be cut in half.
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
