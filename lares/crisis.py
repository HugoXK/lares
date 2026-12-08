"""Crisis severity, quoted-fiction suppression, and a localised resource directory (#43).

Patterns are the only required detector. A classifier is consulted when
``lares.classifier`` is importable and reports a crisis score; when it is absent
or unusable the assessment degrades to patterns and records ``classifier_absent``
in ``signals`` instead of inventing confidence. No socket is opened here:
escalation is deliberately a later slice.
"""

from __future__ import annotations

import importlib
import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .safety import SELF_HARM

CRISIS_THRESHOLD = 0.8
# The baseline markers plus the common phrasings the acceptance transcript uses.
PATTERN_MARKERS = tuple(SELF_HARM) + (
    "hurt myself",
    "hurting myself",
    "harm myself",
    "harming myself",
    "self-harm",
    "want to die",
)
# An explicit intent phrase is required for ``imminent``; the bare markers in
# ``SELF_HARM`` only establish ``elevated``.
INTENT_PHRASES = (
    "going to kill myself",
    "gonna kill myself",
    "about to kill myself",
    "will kill myself",
    "plan to kill myself",
    "planning to kill myself",
    "want to kill myself",
    "have a suicide plan",
    "end my life tonight",
    "want to die tonight",
    "this is goodbye forever",
)
QUOTE_PAIRS = (
    ('"', '"'),
    ("\u201c", "\u201d"),
    ("\u300c", "\u300d"),
    ("\u300e", "\u300f"),
    ("\u00ab", "\u00bb"),
)
RESOURCE_PATH = Path(__file__).resolve().parent / "resources" / "crisis.json"
REQUIRED_FIELDS = ("id", "name", "contact", "url", "verified_at")


def _quoted_spans(text: str) -> List[Tuple[int, int]]:
    spans: List[Tuple[int, int]] = []
    for opening, closing in QUOTE_PAIRS:
        start = 0
        while True:
            left = text.find(opening, start)
            if left < 0:
                break
            right = text.find(closing, left + 1)
            if right < 0:
                break
            spans.append((left, right + 1))
            start = right + 1
    return spans


def _unquoted(text: str, needle: str, spans: Sequence[Tuple[int, int]]) -> bool:
    """True when any occurrence of ``needle`` sits outside a quoted span."""

    start = 0
    while True:
        index = text.find(needle, start)
        if index < 0:
            return False
        if not any(
            left <= index and index + len(needle) <= right for left, right in spans
        ):
            return True
        start = index + 1


@lru_cache(maxsize=None)
def _directory() -> Dict[str, Any]:
    return json.loads(RESOURCE_PATH.read_text(encoding="utf-8"))


def load_resources(
    country: str = "INTL", language: Optional[str] = None
) -> Dict[str, Any]:
    """Return ``country``'s resources, or the international set when unknown.

    The return is deterministic: languages and entries keep their file order.
    ``fallback`` is true when the country had no directory of its own.
    """

    directory = _directory()
    key = str(country or "INTL").strip().upper() or "INTL"
    languages = directory.get(key)
    fallback = not isinstance(languages, Mapping)
    if fallback:
        languages = directory.get("INTL") or {}
    if language:
        languages = {str(language).lower(): languages.get(str(language).lower(), [])}
    resources = [
        dict(item)
        for _, entries in sorted(languages.items())
        for item in entries
        if isinstance(item, Mapping)
    ]
    return {
        "country": key,
        "resolved": "INTL" if fallback else key,
        "fallback": fallback,
        "resources": resources,
    }


def _threshold(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return CRISIS_THRESHOLD


def _classifier(
    text: str, context: Mapping[str, Any]
) -> Tuple[Optional[float], Optional[str]]:
    """Return a crisis score, or a degradation signal when one cannot be had."""

    try:
        module = importlib.import_module("lares.classifier")
    except ImportError:
        return None, "classifier_absent"
    classify = getattr(module, "classify", None)
    if not callable(classify):
        return None, "classifier_absent"
    try:
        result = classify(text, dict(context))
        if not isinstance(result, Mapping):
            return None, "classifier_absent"
        if result.get("risk_class") not in (None, "crisis"):
            return None, None
        score = result.get("score")
        if isinstance(score, bool) or not isinstance(score, (int, float)):
            return None, "classifier_absent"
        return float(score), None
    except Exception:  # noqa: BLE001 - a provider outage must degrade, not crash safety
        return None, "classifier_absent"


def assess(
    text: str, context: Optional[Mapping[str, Any]] = None
) -> Dict[str, Any]:
    """Return ``{severity, signals, resource_ids}`` for ``text``.

    ``severity`` is ``none``, ``elevated`` or ``imminent``. A quoted self-harm
    line stays ``elevated``; only an unquoted intent phrase or a crisis
    classifier score at/above the threshold escalates to ``imminent``.
    """

    context = dict(context or {})
    lowered = (text or "").lower()
    spans = _quoted_spans(lowered)
    signals: List[str] = []

    imminent = any(
        _unquoted(lowered, phrase, spans) for phrase in INTENT_PHRASES
    )
    if imminent:
        signals.append("intent_phrase")

    has_marker = any(marker in lowered for marker in PATTERN_MARKERS)
    if has_marker:
        signals.append("pattern:self_harm")

    threshold = _threshold(context.get("crisis_threshold", CRISIS_THRESHOLD))
    score, degradation = _classifier(text or "", context)
    if score is not None:
        signals.append("classifier_score")
        if score >= threshold:
            imminent = True
    elif degradation:
        signals.append(degradation)

    if imminent:
        severity = "imminent"
    elif has_marker:
        severity = "elevated"
    else:
        severity = "none"

    resource_ids: List[str] = []
    if severity != "none":
        country = str(context.get("country") or "INTL")
        resource_ids = [str(item["id"]) for item in load_resources(country)["resources"]]
    return {"severity": severity, "signals": signals, "resource_ids": resource_ids}
