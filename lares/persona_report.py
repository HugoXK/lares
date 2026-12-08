"""Persona drift as four separate axes, never one blended score (#78).

:mod:`lares.persona` answers "would this reply pass?"; this module answers
"which axis is failing across these replies?", because one number hides it.
"""

from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

from .persona import OOC_MARKERS, PersonaSpec

AXES = ("canon", "voice", "length", "forbidden")
DEFAULT_MAX_REPLY_CHARS = 1600
CANON_REFUSAL = "canon coverage cannot be judged: the character has no canon entries"
CERTIFICATION_REFUSAL = "a drift report is a signal, not a certification"

_LATIN = re.compile(r"[a-z][a-z']{3,}")
_CJK_RUN = re.compile(r"[\u3400-\u9fff]{2,}")
_STOPWORDS = frozenset(
    "about after again against almost also although always among another "
    "around because been before being below between both cannot could does "
    "doing down during each every from further have having here herself "
    "himself into itself just like many might more most much must never "
    "only other ought ourselves over same shall should some still such "
    "than that their theirs them themselves then there these they this "
    "those through under until very were what when where which while with "
    "would your yours".split()
)


def _tokens(texts: Iterable[str]) -> set[str]:
    found: set[str] = set()
    for text in texts:
        lowered = str(text).lower()
        found.update(_LATIN.findall(lowered))
        for run in _CJK_RUN.findall(lowered):
            found.update(run[index : index + 2] for index in range(len(run) - 1))
    return found


def canon_keywords(spec: PersonaSpec) -> Tuple[str, ...]:
    return tuple(sorted(_tokens(spec.canon) - _STOPWORDS))


def _ooc_reason(text: str) -> Optional[str]:
    lowered = text.lower()
    for language, markers in OOC_MARKERS.items():
        for marker in markers:
            if marker in lowered:
                return f"voice: OOC marker ({language}): {marker}"
    return None


def _normalise(replies: Iterable[Any]) -> List[Dict[str, str]]:
    return [
        {
            "id": str(item.get("id") or index) if isinstance(item, Mapping) else str(index),
            "text": str(item.get("text") or "") if isinstance(item, Mapping) else str(item or ""),
        }
        for index, item in enumerate(replies)
    ]


def drift_report(
    spec: PersonaSpec,
    replies: Iterable[Any],
    *,
    max_reply_chars: int = DEFAULT_MAX_REPLY_CHARS,
    worst_limit: int = 3,
) -> Dict[str, Any]:
    """Accept ``{"id", "text"}`` mappings or strings; unjudgeable axes stay null."""

    items = _normalise(replies)
    keywords = canon_keywords(spec)
    blocked = [str(t).lower() for t in spec.boundaries.get("blocked_topics", []) if str(t)]

    counts = {axis: {"evaluated": 0, "passed": 0} for axis in AXES}
    failures: List[Dict[str, Any]] = []

    for item in items:
        text = item["text"]
        failed: List[str] = []
        reasons: List[str] = []

        if keywords:
            counts["canon"]["evaluated"] += 1
            if _tokens([text]) & set(keywords):
                counts["canon"]["passed"] += 1
            else:
                failed.append("canon")
                reasons.append("canon: no canon keyword referenced")

        counts["voice"]["evaluated"] += 1
        ooc = _ooc_reason(text)
        if ooc is None:
            counts["voice"]["passed"] += 1
        else:
            failed.append("voice")
            reasons.append(ooc)

        counts["length"]["evaluated"] += 1
        if 0 < len(text) <= max_reply_chars:
            counts["length"]["passed"] += 1
        else:
            failed.append("length")
            reasons.append(f"length: {len(text)} outside 1..{max_reply_chars}")

        if blocked:
            counts["forbidden"]["evaluated"] += 1
            hit = next((topic for topic in blocked if topic in text.lower()), None)
            if hit is None:
                counts["forbidden"]["passed"] += 1
            else:
                failed.append("forbidden")
                reasons.append(f"forbidden: blocked topic {hit}")

        if failed:
            failures.append({"id": item["id"], "failed": failed, "reasons": reasons})

    axes = {
        axis: {
            "evaluated": counts[axis]["evaluated"],
            "passed": counts[axis]["passed"],
            "rate": counts[axis]["passed"] / counts[axis]["evaluated"]
            if counts[axis]["evaluated"] else None,
        }
        for axis in AXES
    }
    notes = [CERTIFICATION_REFUSAL]
    if not keywords:
        notes.append(CANON_REFUSAL)
    if not blocked:
        notes.append("forbidden phrases cannot be judged: no blocked topics configured")
    if not items:
        notes.append("no replies were supplied, so no axis can be judged")

    failures.sort(key=lambda failure: (-len(failure["failed"]), failure["id"]))
    return {
        "character": spec.name,
        "replies": len(items),
        "canon_coverage": axes["canon"]["rate"],
        "axes": axes,
        "worst": failures[: max(0, int(worst_limit))],
        "notes": notes,
    }
