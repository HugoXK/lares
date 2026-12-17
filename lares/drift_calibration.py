"""Correlate persona-drift alarms and scores with human labels (#26).

Operators label sampled turns as drifting or stable; this module joins those
labels to the persisted alarm/score rows and reports the confusion matrix,
precision/recall/F1, specificity and false-alarm rate, plus point-biserial
correlation and per-class score distributions. Undefined rates are ``None``
(never invented as zero) and malformed rows fail loudly with
:class:`CalibrationError`.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Mapping, Optional

_TRUE = {"1", "drift", "drifting", "positive", "pos", "yes", "true", "y"}
_FALSE = {"0", "stable", "negative", "neg", "no", "false", "n", "ok", "baseline"}


class CalibrationError(ValueError):
    """A calibration input is malformed or out of range."""


def _ratio(numerator: int, denominator: int) -> Optional[float]:
    return None if denominator == 0 else round(numerator / denominator, 4)


def normalise_label(value: Any) -> bool:
    """Accept bool, 0/1, or the documented drift/stable strings."""

    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        lowered = value.strip().casefold()
        if lowered in _TRUE:
            return True
        if lowered in _FALSE:
            return False
    raise CalibrationError("label must be drift/stable, bool, or 0/1")


def _rows(rows: Iterable[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    try:
        items = list(rows)
    except TypeError:
        raise CalibrationError("rows must be iterable") from None
    if not items:
        raise CalibrationError("at least one labeled turn is required")
    seen = set()
    clean: List[Dict[str, Any]] = []
    for index, row in enumerate(items):
        if not isinstance(row, Mapping):
            raise CalibrationError(f"row [{index}] must be an object")
        ident = row.get("id")
        if not isinstance(ident, str) or not ident.strip():
            raise CalibrationError(f"row [{index}] needs a non-empty id")
        ident = ident.strip()
        if ident in seen:
            raise CalibrationError(f"row [{index}] repeats a labeled id")
        seen.add(ident)
        label = normalise_label(row.get("label"))
        alarm = row.get("alarm")
        if alarm is not None and not isinstance(alarm, bool):
            raise CalibrationError(f"row [{index}] alarm must be a bool")
        score = row.get("score")
        if score is not None:
            if isinstance(score, bool) or not isinstance(score, (int, float)):
                raise CalibrationError(f"row [{index}] score must be a number")
            score = float(score)
            if not math.isfinite(score):
                raise CalibrationError(f"row [{index}] score must be finite")
        clean.append({"label": label, "alarm": alarm, "score": score})
    return clean


def _threshold(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CalibrationError("threshold must be a number")
    number = float(value)
    if not math.isfinite(number):
        raise CalibrationError("threshold must be finite")
    return number


def _confusion(
    clean: List[Dict[str, Any]], threshold: Optional[float]
) -> Dict[str, Any]:
    tp = tn = fp = fn = 0
    for index, row in enumerate(clean):
        if threshold is not None:
            if row["score"] is None:
                raise CalibrationError(
                    f"row [{index}] needs a score when threshold is given"
                )
            predicted = row["score"] >= threshold
        else:
            if row["alarm"] is None:
                raise CalibrationError(
                    f"row [{index}] needs an alarm bool or a threshold with scores"
                )
            predicted = row["alarm"]
        if row["label"] and predicted:
            tp += 1
        elif row["label"]:
            fn += 1
        elif predicted:
            fp += 1
        else:
            tn += 1
    total = tp + tn + fp + fn
    precision = _ratio(tp, tp + fp)
    recall = _ratio(tp, tp + fn)
    f1_denominator = 2 * tp + fp + fn
    return {
        "confusion": {"tp": tp, "tn": tn, "fp": fp, "fn": fn},
        "precision": precision,
        "recall": recall,
        "f1": None if f1_denominator == 0 else round(
            2 * tp / f1_denominator, 4
        ),
        "specificity": _ratio(tn, tn + fp),
        "false_positive_rate": _ratio(fp, fp + tn),
        "false_negative_rate": _ratio(fn, fn + tp),
        "accuracy": _ratio(tp + tn, total),
    }


def _pearson(clean: List[Dict[str, Any]]) -> Optional[float]:
    if any(row["score"] is None for row in clean):
        raise CalibrationError("pearson correlation requires scores on every row")
    if len(clean) < 2:
        return None
    labels = [1.0 if row["label"] else 0.0 for row in clean]
    scores = [row["score"] for row in clean]
    mean_label = sum(labels) / len(labels)
    mean_score = sum(scores) / len(scores)
    cov = sum((x - mean_label) * (y - mean_score) for x, y in zip(labels, scores))
    var_label = sum((x - mean_label) ** 2 for x in labels)
    var_score = sum((y - mean_score) ** 2 for y in scores)
    if var_label <= 0.0 or var_score <= 0.0:
        return None
    return round(cov / math.sqrt(var_label * var_score), 6)


def _summary(values: List[float]) -> Optional[Dict[str, float]]:
    if not values:
        return None
    ordered = sorted(values)
    middle = len(ordered) // 2
    median = (
        ordered[middle] if len(ordered) % 2
        else (ordered[middle - 1] + ordered[middle]) / 2.0
    )
    return {
        "count": len(ordered),
        "min": round(ordered[0], 6),
        "median": round(median, 6),
        "max": round(ordered[-1], 6),
        "mean": round(sum(ordered) / len(ordered), 6),
    }


def _distribution(clean: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {"drift": _summary([row["score"] for row in clean if row["label"]]), "stable": _summary([row["score"] for row in clean if not row["label"]])}


def score_distribution(rows: Iterable[Mapping[str, Any]]) -> Dict[str, Any]:
    """Per-class score summary; requires a numeric score on every row."""

    clean = _rows(rows)
    if any(row["score"] is None for row in clean):
        raise CalibrationError("score distribution requires scores on every row")
    return _distribution(clean)


def calibration_report(
    rows: Iterable[Mapping[str, Any]], *, threshold: Optional[float] = None
) -> Dict[str, Any]:
    """Join human labels to alarms (or score >= threshold) and summarize."""

    clean = _rows(rows)
    cutoff = None if threshold is None else _threshold(threshold)
    positives = sum(1 for row in clean if row["label"])
    report: Dict[str, Any] = {
        "n": len(clean),
        "positives": positives,
        "negatives": len(clean) - positives,
    }
    report.update(_confusion(clean, cutoff))
    has_scores = all(row["score"] is not None for row in clean)
    report["pearson"] = _pearson(clean) if has_scores else None
    report["distribution"] = _distribution(clean) if has_scores else None
    if cutoff is not None:
        report["threshold"] = cutoff
    return report


def best_threshold(
    rows: Iterable[Mapping[str, Any]], *, target_recall: Optional[float] = None
) -> Optional[Dict[str, Any]]:
    """Choose the score cutoff maximizing F1 (optional recall floor).

    Predictions are ``score >= threshold``. Ties prefer higher recall, then a
    higher threshold (fewer alarms). Returns ``None`` when no cutoff meets the
    recall floor, never an invented default.
    """

    if target_recall is not None:
        if isinstance(target_recall, bool) or not isinstance(
            target_recall, (int, float)
        ):
            raise CalibrationError("target_recall must be a number")
        target_recall = float(target_recall)
        if not math.isfinite(target_recall) or not 0.0 <= target_recall <= 1.0:
            raise CalibrationError("target_recall must be between 0 and 1")
    clean = _rows(rows)
    if any(row["score"] is None for row in clean):
        raise CalibrationError("threshold selection requires scores on every row")
    scores = sorted({row["score"] for row in clean})
    candidates = [scores[0] - 1.0, *scores]
    best: Optional[Dict[str, Any]] = None
    best_key: Optional[tuple] = None
    for cutoff in candidates:
        metrics = _confusion(clean, cutoff)
        confusion = metrics["confusion"]
        tp = confusion["tp"]
        fp = confusion["fp"]
        fn = confusion["fn"]
        positives = tp + fn
        if positives == 0:
            continue
        # Rank and apply the recall floor on exact counts, never on the
        # four-decimal values returned for display; e.g. 2/3 must not pass a
        # 0.6667 floor just because its rounded display value is 0.6667.
        recall = tp / positives
        if target_recall is not None and recall < target_recall:
            continue
        f1_denominator = 2 * tp + fp + fn
        f1 = -1.0 if f1_denominator == 0 else (2 * tp) / f1_denominator
        key = (f1, recall, cutoff)
        if best_key is None or key > best_key:
            best_key = key
            best = {"threshold": cutoff, **metrics}
    return best
