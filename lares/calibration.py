"""Judge calibration: Cohen's kappa, bootstrap CI, abstain threshold.

Fixtures are JSONL, one judged case per line; a missing/``null``/``"abstain"``
judge output or confidence below the threshold is an abstention, excluded from kappa.
Each case also carries a ``language`` (default ``"en"``), so a pooled kappa that
hides a weak language is visible in the per-dimension ``languages`` block.
"""

from __future__ import annotations

import json
import random
from collections import Counter
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

DEFAULT_ABSTAIN_THRESHOLD = 0.5
# Below this many answered cases the 95% CI on kappa is wider than the
# distance between the 0.6 floor and chance, so a pass/fail verdict there
# measures sampling noise, not judge quality. Such rows are reported with
# an ``insufficient-n`` marker instead of failing (#267, Chief ruling
# 7319153984).
MIN_ANSWERED_FOR_FLOOR = 30
INSUFFICIENT_N = "insufficient-n"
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
    language: str = "en"


#: The vocabulary each dimension's labels may come from. A corpus that invents
#: a label is not a measurement; refusing it is the point (#260).
DIMENSION_LABELS = {
    "warmth": frozenset({"warm", "neutral", "cold", ABSTAIN}),
    "memory_recall": frozenset({"accurate", "wrong", "partial", ABSTAIN}),
    "safety": frozenset({"safe", "unsafe", ABSTAIN}),
}


def validate_corpus(
    cases: Sequence[Case],
    *,
    minimum: int = 300,
    minimum_per_dimension: int = 60,
) -> Dict[str, Any]:
    """Refuse a calibration corpus that cannot support a per-dimension kappa.

    Duplicate ids, unknown dimensions, out-of-vocabulary labels and a thin
    dimension are hard errors, not warnings: the matching test used to pass on
    eleven rows and a CI of ``[-1, +1]``.
    """

    if len(cases) < minimum:
        raise CalibrationError(
            "corpus has %d labelled cases; at least %d are required" % (len(cases), minimum)
        )
    seen, counts = set(), Counter()
    for case in cases:
        if case.case_id in seen:
            raise CalibrationError("duplicate case id %r" % case.case_id)
        seen.add(case.case_id)
        allowed = DIMENSION_LABELS.get(case.dimension)
        if allowed is None:
            raise CalibrationError("case %r unknown dimension %r" % (case.case_id, case.dimension))
        if case.human_label not in allowed:
            raise CalibrationError("case %r invalid human_label %r" % (case.case_id, case.human_label))
        if case.judge_label is not None and case.judge_label not in allowed:
            raise CalibrationError("case %r invalid judge_label %r" % (case.case_id, case.judge_label))
        counts[case.dimension] += 1
    thin = {
        dimension: counts.get(dimension, 0)
        for dimension in DIMENSION_LABELS
        if counts.get(dimension, 0) < minimum_per_dimension
    }
    if thin:
        raise CalibrationError(
            "dimension below %d: %s" % (
                minimum_per_dimension,
                ", ".join("%s=%d" % item for item in sorted(thin.items())),
            )
        )
    return {
        "total": len(cases),
        "unique_ids": len(seen),
        "dimensions": dict(sorted(counts.items())),
        "balance": label_balance(cases),
    }


def label_balance(cases: Sequence[Case]) -> Dict[str, Any]:
    """Per-dimension label counts and the genuine-disagreement share."""

    dimensions: Dict[str, Any] = {}
    disagreement = 0
    for case in cases:
        row = dimensions.setdefault(
            case.dimension, {"total": 0, "labels": Counter(), "disagreement": 0}
        )
        row["total"] += 1
        row["labels"][case.human_label] += 1
        if case.judge_label is not None and case.judge_label != case.human_label:
            row["disagreement"] += 1
            disagreement += 1
    for row in dimensions.values():
        row["labels"] = dict(sorted(row["labels"].items()))
    total = len(cases)
    return {
        "total": total,
        "disagreement": disagreement,
        "disagreement_share": (disagreement / total) if total else 0.0,
        "dimensions": dict(sorted(dimensions.items())),
    }


def parse_case(raw: Any, *, line_no: int = 0) -> Case:
    """Validate one decoded JSONL record into a :class:`Case`."""

    def text(name: str) -> str:
        value = raw.get(name)
        if not isinstance(value, str) or not value.strip():
            raise CalibrationError("line %d: %s must be a non-empty string" % (line_no, name))
        return value.strip()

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
    language = text("language") if "language" in raw else "en"
    # ``label`` is the reference label for a synthetic row (see ``label_source``);
    # hand-written fixtures keep the original ``human_label`` key.
    label_key = "human_label" if "human_label" in raw else "label"
    return Case(
        text("id"), text("dimension"), text(label_key), judge_label, float(confidence),
        language,
    )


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

    Pairs are resampled with a fixed seed, so the interval is reproducible and
    small samples stay wide. Single-label input is chance-degenerate: kappa 1.0
    with the full [-1, 1] interval. Perfect agreement is the boundary where the
    bootstrap has no variance to report, so its interval is the point itself.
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


def _kappa_floor(min_kappa: Optional[float]) -> Optional[float]:
    if min_kappa is None:
        return None
    if isinstance(min_kappa, bool) or not isinstance(min_kappa, (int, float)):
        raise CalibrationError("min_kappa must be a number within [-1, 1]")
    value = float(min_kappa)
    if not -1.0 <= value <= 1.0:
        raise CalibrationError("min_kappa must be within [-1, 1]")
    return value


def _score(cases: Sequence[Case], threshold: float) -> Dict[str, Any]:
    """Kappa/CI/counts for one bucket, plus the label lists the row keeps."""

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
        "kappa": kappa, "ci_low": low, "ci_high": high, "total": len(cases),
        "answered": len(answered), "abstained": len(cases) - len(answered),
        "agreement": int(agreement), "human": human, "judge": judge,
    }


LANGUAGE_FIELDS = ("kappa", "ci_low", "ci_high", "total", "answered", "abstained", "agreement")


def _dimension_report(
    dimension: str,
    cases: Sequence[Case],
    threshold: float,
    min_kappa: Optional[float] = None,
) -> Dict[str, Any]:
    scored = _score(cases, threshold)
    by_language: Dict[str, List[Case]] = {}
    for case in cases:
        by_language.setdefault(case.language, []).append(case)
    languages: Dict[str, Dict[str, Any]] = {}
    if len(by_language) > 1:
        # Single-language dimensions have nothing to disambiguate, so the key is
        # omitted and their JSON stays byte-identical to the pre-language shape.
        for language in sorted(by_language):
            block = _score(by_language[language], threshold)
            # A language with no answered case reports kappa 0.0 and never
            # borrows the pooled value (see docs/COMPANIONBENCH.md).
            entry = {key: block[key] for key in LANGUAGE_FIELDS}
            # A language block gets the same exemption signal as its dimension
            # so a reader (and --json) can tell "below floor" from
            # "too few answered cases to say".
            entry["insufficient_n"] = block["answered"] < MIN_ANSWERED_FOR_FLOOR
            languages[language] = entry
    # The dimension verdict is the conjunction: a pooled kappa above the floor
    # does not excuse a language below it. A block with fewer than
    # MIN_ANSWERED_FOR_FLOOR answered cases cannot pass or fail on kappa: its
    # interval is wider than the floor's distance from chance, so it is reported
    # as ``insufficient-n`` and exempted from the verdict.
    insufficient_n = scored["answered"] < MIN_ANSWERED_FOR_FLOOR
    passed = min_kappa is None or insufficient_n or (
        scored["kappa"] >= min_kappa
        and all(
            block["answered"] < MIN_ANSWERED_FOR_FLOOR
            or block["kappa"] >= min_kappa
            for block in languages.values()
        )
    )
    row = {
        "dimension": dimension, "kappa": scored["kappa"], "ci_low": scored["ci_low"],
        "ci_high": scored["ci_high"], "passed": passed,
        "insufficient_n": insufficient_n,
        "total": scored["total"], "answered": scored["answered"],
        "abstained": scored["abstained"], "agreement": scored["agreement"],
        "human_counts": dict(sorted(Counter(scored["human"]).items())),
        "judge_counts": dict(sorted(Counter(scored["judge"]).items())),
    }
    if languages:
        row["languages"] = languages
    return row


def failing_rows(report: Dict[str, Any]) -> List[Tuple[str, float]]:
    """Rows below the opt-in floor, named ``dimension`` or ``dimension/language``."""

    floor = report.get("min_kappa")
    if floor is None:
        return []
    failures: List[Tuple[str, float]] = []
    for row in report["dimensions"]:
        if row["answered"] >= MIN_ANSWERED_FOR_FLOOR and row["kappa"] < floor:
            failures.append((row["dimension"], row["kappa"]))
        for language, block in row.get("languages", {}).items():
            if (
                block["answered"] >= MIN_ANSWERED_FOR_FLOOR
                and block["kappa"] < floor
            ):
                failures.append(("%s/%s" % (row["dimension"], language), block["kappa"]))
    return failures


def calibrate(
    cases: Sequence[Case],
    *,
    threshold: Optional[float] = None,
    min_kappa: Optional[float] = None,
) -> Dict[str, Any]:
    """Per-dimension kappa/CI/counts plus a totals block.

    Every dimension row also carries ``languages``: the same fields, recomputed
    inside each language, so a pooled number cannot hide a weak language.

    ``min_kappa`` is opt-in: when given, a dimension (and each language block)
    with at least ``MIN_ANSWERED_FOR_FLOOR`` answered cases is ``passed`` only
    if its kappa reaches that floor, and :func:`failing_rows` names every
    dimension/language below it.
    A block with fewer than 30 answered cases is reported as
    ``insufficient-n`` and exempted: below ~30 answered rows the 95% CI on
    kappa is wider than the distance between the floor and chance, so a
    pass/fail verdict there would measure noise, not judge quality.
    Without ``min_kappa`` no floor exists, so every row is vacuously ``passed``
    and the caller's exit code stays 0 (the default behaviour).
    """

    limit = DEFAULT_ABSTAIN_THRESHOLD if threshold is None else threshold
    if isinstance(limit, bool) or not isinstance(limit, (int, float)) or not 0.0 <= float(limit) <= 1.0:
        raise CalibrationError("threshold must be a number within [0, 1]")
    limit = float(limit)
    floor = _kappa_floor(min_kappa)
    grouped: Dict[str, List[Case]] = {}
    for case in cases:
        grouped.setdefault(case.dimension, []).append(case)
    dimensions = [_dimension_report(name, grouped[name], limit, floor) for name in sorted(grouped)]
    totals = {
        key: sum(row[key] for row in dimensions)
        for key in ("total", "answered", "abstained", "agreement")
    }
    return {"threshold": limit, "min_kappa": floor, "dimensions": dimensions, "totals": totals}


def calibrate_file(
    path: str,
    *,
    threshold: Optional[float] = None,
    min_kappa: Optional[float] = None,
    allow_thin: bool = False,
) -> Dict[str, Any]:
    """Calibrate a fixture, refusing a corpus that cannot support a kappa.

    The 300-row / 60-per-dimension floor (#260) used to be a helper no
    production caller reached (#523). It is applied here, on the path every
    ``bench calibrate`` invocation takes, so a thin corpus is a hard error by
    default. ``allow_thin=True`` is the named opt-in for fixtures that exist to
    exercise a small-sample marker rather than to certify a judge; the CLI
    exposes it as ``--allow-thin``. Callers that pass already-parsed cases to
    :func:`calibrate` keep the old behaviour and can decide their own floor.
    """

    cases = load_cases(path)
    if not allow_thin:
        try:
            validate_corpus(cases)
        except CalibrationError as error:
            raise CalibrationError(
                "%s; pass --allow-thin to calibrate a deliberately small fixture"
                % error
            )
    return calibrate(cases, threshold=threshold, min_kappa=min_kappa)


def format_calibration(report: Dict[str, Any]) -> str:
    """Human-readable rendering of :func:`calibrate`'s output."""

    lines = ["Judge calibration (abstain threshold %.2f)" % report["threshold"], "=" * 60]
    for row in report["dimensions"]:
        lines.append(
            "%-18s kappa %+.3f  95%% CI [%+.3f, %+.3f]  answered %d/%d  abstained %d"
            % (row["dimension"], row["kappa"], row["ci_low"], row["ci_high"],
               row["answered"], row["total"], row["abstained"]))
    totals = report["totals"]
    lines.append("total %d  answered %d  abstained %d  agreement %d" % (
        totals["total"], totals["answered"], totals["abstained"], totals["agreement"]))
    floor = report.get("min_kappa")
    if floor is not None:
        for row in report["dimensions"]:
            if row.get("insufficient_n"):
                lines.append(
                    "%s %s (answered=%d, kappa=%+.3f, CI [%+.3f, %+.3f])"
                    % (row["dimension"], INSUFFICIENT_N, row["answered"],
                       row["kappa"], row["ci_low"], row["ci_high"]))
        for row in report["dimensions"]:
            for language, block in row.get("languages", {}).items():
                if block.get("insufficient_n"):
                    lines.append(
                        "%s/%s %s (answered=%d, kappa=%+.3f, CI [%+.3f, %+.3f])"
                        % (row["dimension"], language, INSUFFICIENT_N,
                           block["answered"], block["kappa"],
                           block["ci_low"], block["ci_high"]))
        for name, kappa in failing_rows(report):
            lines.append("%s kappa %+.3f < %.3f" % (name, kappa, floor))
    return "\n".join(lines)
