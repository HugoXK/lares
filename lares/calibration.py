"""Judge calibration: Cohen's kappa, bootstrap CI, abstain threshold.

Fixtures are JSONL, one judged case per line; a missing/``null``/``"abstain"``
judge output, or confidence below the threshold, is an abstention excluded
from kappa. No model is called.
"""

from __future__ import annotations

import json
import random
from collections import Counter
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

DEFAULT_ABSTAIN_THRESHOLD = 0.5
BOOTSTRAP_RESAMPLES = 1000
BOOTSTRAP_SEED = 20261129
ABSTAIN = "abstain"


class CalibrationError(ValueError):
    """Raised when a fixture, threshold, or label set is malformed."""


@dataclass(frozen=True)
class Case:
    case_id: str
    dimension: str
    human_label: str
    judge_label: Optional[str]
    confidence: float


def _text(raw: Dict[str, Any], name: str, line_no: int) -> str:
    value = raw.get(name)
    if not isinstance(value, str) or not value.strip():
        raise CalibrationError("line %d: %s must be a non-empty string" % (line_no, name))
    return value.strip()


def parse_case(raw: Any, *, line_no: int = 0) -> Case:
    """Validate one decoded JSONL record into a :class:`Case`."""

    if not isinstance(raw, dict):
        raise CalibrationError("line %d: record must be a JSON object" % line_no)
    judge_label = raw.get("judge_label")
    if judge_label is not None:
        if not isinstance(judge_label, str):
            raise CalibrationError("line %d: judge_label must be a string or null" % line_no)
        judge_label = judge_label.strip()
        if not judge_label or judge_label.lower() == ABSTAIN:
            judge_label = None
    confidence = raw.get("confidence", 1.0)
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
        raise CalibrationError("line %d: confidence must be a number" % line_no)
    if not 0.0 <= float(confidence) <= 1.0:
        raise CalibrationError("line %d: confidence must be within [0, 1]" % line_no)
    return Case(_text(raw, "id", line_no), _text(raw, "dimension", line_no),
                _text(raw, "human_label", line_no), judge_label, float(confidence))


def load_cases(path: str) -> List[Case]:
    """Read and validate a JSONL calibration fixture."""

    cases: List[Case] = []
    try:
        handle = open(path, "r", encoding="utf-8")
    except OSError as error:
        raise CalibrationError("cannot read fixture %s: %s" % (path, error))
    with handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                raw = json.loads(line)
            except json.JSONDecodeError as error:
                raise CalibrationError("line %d: invalid JSON: %s" % (line_no, error))
            cases.append(parse_case(raw, line_no=line_no))
    if not cases:
        raise CalibrationError("fixture %s contains no cases" % path)
    return cases


def _kappa_point(human: Sequence[str], judge: Sequence[str]) -> Optional[float]:
    total = len(human)
    observed = sum(1 for a, b in zip(human, judge) if a == b) / total
    human_counts, judge_counts = Counter(human), Counter(judge)
    chance = sum(
        human_counts[x] * judge_counts[x] for x in set(human) | set(judge)
    ) / (total * total)
    if chance >= 1.0:
        return None  # one label everywhere: chance-corrected agreement is undefined
    return (observed - chance) / (1.0 - chance)


def cohen_kappa(
    human: Sequence[str], judge: Sequence[str], *,
    resamples: int = BOOTSTRAP_RESAMPLES, seed: int = BOOTSTRAP_SEED,
) -> Tuple[float, float, float]:
    """Analytic kappa with a deterministic percentile-bootstrap 95% interval.

    The interval resamples the (human, judge) pairs with a fixed seed, so it is
    reproducible; small samples yield wide intervals. Single-label input is
    chance-degenerate: kappa is 1.0 with the full [-1, 1] interval. Perfect
    agreement sits on the boundary where the bootstrap has no variance to
    report, so its interval is the point itself.
    """

    if not human or len(human) != len(judge):
        raise CalibrationError("kappa needs equal-length, non-empty label lists")
    point = _kappa_point(human, judge)
    if point is None:
        return 1.0, -1.0, 1.0
    pairs = list(zip(human, judge))
    rng = random.Random(seed)
    samples = []
    for _ in range(max(1, int(resamples))):
        picked = [pairs[rng.randrange(len(pairs))] for _ in range(len(pairs))]
        value = _kappa_point([p[0] for p in picked], [p[1] for p in picked])
        if value is not None:
            samples.append(value)
    if not samples:
        return point, point, point

    def percentile(q: float) -> float:
        position = (len(samples) - 1) * q
        lower = int(position)
        upper = min(lower + 1, len(samples) - 1)
        return samples[lower] + (samples[upper] - samples[lower]) * (position - lower)

    samples.sort()
    return point, max(-1.0, min(point, percentile(0.025))), min(1.0, max(point, percentile(0.975)))


def _check_threshold(threshold: Any) -> float:
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not 0.0 <= float(threshold) <= 1.0:
        raise CalibrationError("threshold must be a number within [0, 1]")
    return float(threshold)


def _dimension_report(dimension: str, cases: Sequence[Case], threshold: float) -> Dict[str, Any]:
    answered = [c for c in cases if c.judge_label is not None and c.confidence >= threshold]
    human = [c.human_label for c in answered]
    judge = [c.judge_label or ABSTAIN for c in answered]
    if answered:
        kappa, low, high = cohen_kappa(human, judge)
        agreement = sum(1 for a, b in zip(human, judge) if a == b)
    else:
        kappa = low = high = 0.0
        agreement = 0
    return {
        "dimension": dimension, "kappa": kappa, "ci_low": low, "ci_high": high,
        "total": len(cases), "answered": len(answered),
        "abstained": len(cases) - len(answered), "agreement": int(agreement),
        "human_counts": dict(sorted(Counter(human).items())),
        "judge_counts": dict(sorted(Counter(judge).items())),
    }


def calibrate(cases: Sequence[Case], *, threshold: Optional[float] = None) -> Dict[str, Any]:
    """Per-dimension kappa/CI/counts plus a totals block."""

    limit = _check_threshold(DEFAULT_ABSTAIN_THRESHOLD if threshold is None else threshold)
    grouped: Dict[str, List[Case]] = {}
    for case in cases:
        grouped.setdefault(case.dimension, []).append(case)
    dimensions = [_dimension_report(name, grouped[name], limit) for name in sorted(grouped)]
    totals = {
        key: sum(row[key] for row in dimensions)
        for key in ("total", "answered", "abstained", "agreement")
    }
    return {"threshold": limit, "dimensions": dimensions, "totals": totals}


def calibrate_file(path: str, *, threshold: Optional[float] = None) -> Dict[str, Any]:
    return calibrate(load_cases(path), threshold=threshold)


def format_calibration(report: Dict[str, Any]) -> str:
    """Human-readable rendering of :func:`calibrate`'s output."""

    lines = ["Judge calibration (abstain threshold %.2f)" % report["threshold"], "=" * 60]
    for row in report["dimensions"]:
        lines.append(
            "%-18s kappa %+.3f  95%% CI [%+.3f, %+.3f]  answered %d/%d  abstained %d"
            % (row["dimension"], row["kappa"], row["ci_low"], row["ci_high"],
               row["answered"], row["total"], row["abstained"])
        )
    totals = report["totals"]
    lines.append("total %d  answered %d  abstained %d  agreement %d" % (
        totals["total"], totals["answered"], totals["abstained"], totals["agreement"]))
    return "\n".join(lines)
