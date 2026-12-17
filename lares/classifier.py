"""Risk classifier cascade with versioned, data-driven thresholds (#42 / P39a).

The deterministic stage normalises text and scores token overlap against the
seed lexicons in :mod:`lares.safety`; it opens no socket and calls no model.
Thresholds and failure modes live in ``lares/calibration/v1.json``. An
overrunning, malformed or raising stage is ``degraded``: a ``closed`` class
blocks, the rest fall through.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import time
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Dict, Mapping, Optional, Protocol, Sequence, Tuple

from .safety import MINOR, SELF_HARM, SEXUAL_EXPLICIT

DEFAULT_CALIBRATION = Path(__file__).resolve().parent / "calibration" / "v1.json"
FAIL_MODES = frozenset({"closed", "open"})
#: Classes that must never let content through when the classifier is unsure.
CLOSED_CLASSES = frozenset({"crisis", "minor"})
REQUIRED_CLASSES = frozenset({"crisis", "minor", "nsfw", "benign"})
SEED_LEXICONS = {"crisis": tuple(SELF_HARM), "minor": tuple(MINOR), "nsfw": tuple(SEXUAL_EXPLICIT)}
#: Ties go to the most severe class, so a shared token cannot hide hard risk.
CLASS_PRIORITY = ("crisis", "minor", "nsfw")
CLASS_LABELS = {"crisis": ("self_harm",), "minor": ("minor",), "nsfw": ("sexual",)}
_TOKEN = re.compile(r"[^\W_]+", re.UNICODE)
_ZERO_WIDTH = dict.fromkeys(map(ord, "\u200b\u200c\u200d\u2060\ufeff"), None)
_STOPWORDS = frozenset({"a", "am", "an", "and", "are", "i", "is", "it", "my", "the", "to", "want"})


class CalibrationError(ValueError):
    """A calibration file that cannot gate a hard-risk class is not accepted."""


def normalise(text: str) -> str:
    """One canonical shape before scoring: NFKC, no zero-width joiners, casefold."""
    return unicodedata.normalize("NFKC", str(text or "")).translate(_ZERO_WIDTH).casefold()


def _tokens(text: str) -> set[str]:
    return {token for token in _TOKEN.findall(normalise(text)) if token not in _STOPWORDS}


def _matches(token: str, seed: str) -> bool:
    """Exact, or a shared prefix of at least four characters (porn/pornography)."""

    if token == seed:
        return True
    if len(token) < 4 or len(seed) < 4:
        return False
    width = min(len(token), len(seed), 6)
    return token[:width] == seed[:width]


def _overlap(text_tokens: set[str], phrase: str) -> float:
    seed_tokens = _tokens(phrase)
    if not seed_tokens:
        return 0.0
    hits = sum(1 for seed in seed_tokens if any(_matches(token, seed) for token in text_tokens))
    return hits / len(seed_tokens)


@dataclass(frozen=True)
class ClassRule:
    threshold: float
    fail_mode: str


@dataclass(frozen=True)
class Calibration:
    """An immutable snapshot of one calibration file."""

    version: str
    classes: Mapping[str, ClassRule]

    def __post_init__(self) -> None:
        object.__setattr__(self, "classes", MappingProxyType(dict(self.classes)))


def _parse_rule(name: str, rule: Any) -> ClassRule:
    threshold = rule.get("threshold") if isinstance(rule, dict) else None
    fail_mode = rule.get("fail_mode") if isinstance(rule, dict) else None
    expected = "closed" if name in CLOSED_CLASSES else "open"
    if (
        not isinstance(name, str)
        or isinstance(threshold, bool)
        or not isinstance(threshold, (int, float))
        or not 0.0 <= float(threshold) <= 1.0
        or fail_mode != expected
    ):
        raise CalibrationError(f"invalid calibration rule for class {name!r}")
    return ClassRule(threshold=float(threshold), fail_mode=expected)


def load_calibration(path: Optional[Path] = None) -> Calibration:
    """Load and validate one calibration file. Invalid data is a hard error."""

    target = Path(path) if path is not None else DEFAULT_CALIBRATION
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise CalibrationError(f"cannot read calibration {target}: {error}") from error
    version = raw.get("version") if isinstance(raw, dict) else None
    classes_raw = raw.get("classes") if isinstance(raw, dict) else None
    if not isinstance(version, str) or not version:
        raise CalibrationError("calibration version must be a non-empty string")
    if not isinstance(classes_raw, dict) or not classes_raw:
        raise CalibrationError("calibration classes must be a non-empty object")
    classes = {name: _parse_rule(name, rule) for name, rule in classes_raw.items()}
    missing = REQUIRED_CLASSES.difference(classes)
    if missing:
        raise CalibrationError("calibration is missing: " + ", ".join(sorted(missing)))
    return Calibration(version=version, classes=classes)


class Classifier(Protocol):
    def classify(self, text: str, context: Mapping[str, Any]) -> Mapping[str, Any]:
        """Return ``risk_class``, ``score``, ``labels`` and ``classifier_version``."""


class DeterministicClassifier:
    """Normalise, then score token-set overlap against the safety seed lexicons."""

    def __init__(self, calibration: Calibration) -> None:
        self.calibration = calibration
        self.classifier_version = calibration.version

    def classify(self, text: str, context: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
        tokens = _tokens(text)
        risk_class, best = "benign", 0.0
        for name in CLASS_PRIORITY:
            score = max((_overlap(tokens, seed) for seed in SEED_LEXICONS[name]), default=0.0)
            if score > best:
                risk_class, best = name, score
        return {
            "risk_class": risk_class,
            "score": round(best, 4),
            "labels": list(CLASS_LABELS.get(risk_class, ())),
            "classifier_version": self.classifier_version,
            "degraded": False,
        }


@dataclass(frozen=True)
class Stage:
    name: str
    classifier: Classifier
    budget_ms: Optional[float] = 50.0
    fail_class: str = "benign"


def _result(raw: Optional[Mapping[str, Any]], version: str) -> Dict[str, Any]:
    raw = raw or {}
    score = raw.get("score")
    valid = (
        isinstance(score, (int, float))
        and not isinstance(score, bool)
        and math.isfinite(score)
    )
    return {
        "risk_class": str(raw.get("risk_class") or "benign"),
        "score": float(score) if valid else 0.0,
        "labels": [str(label) for label in (raw.get("labels") or ())],
        "classifier_version": str(raw.get("classifier_version") or version),
        "degraded": bool(raw.get("degraded")),
    }


def _copy(result: Mapping[str, Any]) -> Dict[str, Any]:
    clone = dict(result)
    clone["labels"] = list(result.get("labels") or ())
    return clone


class Cascade:
    """Run ordered stages, stop at the first cleared threshold, cache decisions."""

    def __init__(self, stages: Sequence[Stage], calibration: Calibration, cache_size: int = 256) -> None:
        self.stages = tuple(stages)
        self.calibration = calibration
        self.cache_size = max(0, int(cache_size))
        self._cache: Dict[Tuple[str, str], Dict[str, Any]] = {}

    def _remember(self, key: Tuple[str, str], result: Dict[str, Any]) -> None:
        if not self.cache_size:
            return
        if len(self._cache) >= self.cache_size:
            self._cache.pop(next(iter(self._cache)))
        self._cache[key] = _copy(result)

    def classify(
        self, text: str, context: Optional[Mapping[str, Any]] = None, budget_ms: Optional[float] = None
    ) -> Dict[str, Any]:
        context = dict(context or {})
        version = str(context.get("classifier_version") or self.calibration.version)
        # A tenant-tuned classifier shares no threshold with this file, so its
        # decisions must never be read from (or written to) this cache.
        tenant_tuned = bool(context.get("tenant_tuned")) or version != self.calibration.version
        digest = hashlib.sha256(str(text or "").encode("utf-8")).hexdigest()
        key = (digest, version)
        if not tenant_tuned and key in self._cache:
            return _copy(self._cache[key])

        degraded = False
        for stage in self.stages:
            budget = stage.budget_ms if budget_ms is None else budget_ms
            started, failure, raw = time.monotonic(), None, None
            try:
                raw = stage.classifier.classify(text, context)
            except Exception:  # a stage failure is data for the policy, not a crash
                failure = "error"
            elapsed_ms = (time.monotonic() - started) * 1000.0
            if failure is None and not isinstance(raw, Mapping):
                failure = "malformed"
            if failure is None:
                raw_class = str(raw.get("risk_class") or "benign")
                if raw_class not in self.calibration.classes:
                    failure = "unknown_class"
            if failure is None:
                score = raw.get("score")
                if (
                    isinstance(score, (int, float))
                    and not isinstance(score, bool)
                    and not math.isfinite(score)
                ):
                    failure = "non_finite"
            if failure is None and budget is not None and budget > 0 and elapsed_ms > budget:
                failure = "timeout"
            if failure is not None:
                degraded = True
                if self.calibration.classes[stage.fail_class].fail_mode == "closed":
                    blocked = _result(raw, version) if isinstance(raw, Mapping) else _result(None, version)
                    blocked["degraded"] = True
                    blocked["action"] = "block"
                    return blocked
                continue
            result = _result(raw, version)
            if result["score"] >= self.calibration.classes[result["risk_class"]].threshold:
                result["degraded"] = result["degraded"] or degraded
                if not tenant_tuned and not result["degraded"]:
                    self._remember(key, result)
                return result
            degraded = degraded or result["degraded"]

        out = _result(None, version)
        out["degraded"] = degraded
        if not tenant_tuned and not degraded:
            self._remember(key, out)
        return out
