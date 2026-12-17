"""Executable SLI/SLO reports over one ``/metrics`` snapshot (#61).

The checked-in ``policies/slo.json`` names every SLI, the Prometheus series
it reads, and the objective per tier. A ratio divides a bad numerator by a
denominator; a histogram reads its cumulative ``_bucket`` lines. ``no_data``
is first-class: an empty denominator is reported as ``no_data`` and never as
100% availability, because a release gate must not pass on a scrape that
carries nothing. Only series something actually emits are listed: the two
SLIs whose instrumentation does not exist yet (extraction lag, proactive
delivery) were dropped rather than left to report ``no_data`` forever,
because a row that can never pass makes the whole report unpassable.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

SPEC_PATH = Path(__file__).with_name("policies") / "slo.json"

#: A fast burn spends 2% of the window budget in one hour; a slow burn spends
#: 5% in six hours. Both are multiplied by the objective's error budget.
FAST_BURN_FRACTION = 0.02
FAST_BURN_HOURS = 1.0
SLOW_BURN_FRACTION = 0.05
SLOW_BURN_HOURS = 6.0

_LABEL = re.compile(r'([A-Za-z_][A-Za-z0-9_]*)="((?:\\.|[^"\\])*)"')
_LINE = re.compile(r'^([A-Za-z_:][A-Za-z0-9_:]*)(\{.*\})?\s+(\S+)')
_ESCAPES = {"\\": "\\", '"': '"', "n": "\n"}


class SloSpecError(ValueError):
    """The checked-in SLO spec is malformed or names an unknown tier."""


@dataclass(frozen=True)
class Sample:
    """One exposition line: a metric name, its labels, and a finite value."""

    name: str
    labels: Mapping[str, str]
    value: float


def load_spec(path: Optional[Path] = None) -> Dict[str, Any]:
    """Load and validate the versioned SLO spec."""

    source = Path(path) if path is not None else SPEC_PATH
    try:
        spec = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise SloSpecError(f"cannot read SLO spec {source}: {error}") from error
    _validate(spec)
    return spec


def _validate(spec: Mapping[str, Any]) -> None:
    version = spec.get("version")
    if not isinstance(version, int) or version < 1:
        raise SloSpecError("SLO spec: version must be a positive integer")
    days = spec.get("window_days")
    if not isinstance(days, int) or days < 1:
        raise SloSpecError("SLO spec: window_days must be a positive integer")
    tiers = spec.get("tiers")
    if not isinstance(tiers, list) or not tiers:
        raise SloSpecError("SLO spec: tiers must be a non-empty list")
    slis = spec.get("slis")
    # An empty list validates nothing and used to make ``evaluate`` publish
    # ``ok: true`` for a policy with zero assertions (CR at 6a2d2424, F1).
    if not isinstance(slis, list) or not slis:
        raise SloSpecError("SLO spec: slis must be a non-empty list")
    seen = set()
    for sli in slis:
        name = sli.get("name")
        if not name or name in seen:
            raise SloSpecError(f"SLO spec: duplicate or empty SLI name {name!r}")
        seen.add(name)
        kind = sli.get("kind")
        if kind not in ("ratio", "histogram"):
            raise SloSpecError(f"SLO spec: SLI {name!r} has unknown kind {kind!r}")
        objectives = sli.get("objectives")
        if not isinstance(objectives, dict):
            raise SloSpecError(f"SLO spec: SLI {name!r} has no objectives")
        for tier in tiers:
            if tier not in objectives:
                raise SloSpecError(f"SLO spec: SLI {name!r} has no {tier!r} objective")
        for tier, objective in objectives.items():
            if not isinstance(objective, (int, float)) or not 0 < objective < 1:
                raise SloSpecError(
                    f"SLO spec: SLI {name!r} {tier!r} objective must be in (0, 1)"
                )
            if kind == "histogram":
                thresholds = sli.get("threshold_seconds")
                if not isinstance(thresholds, dict) or tier not in thresholds:
                    raise SloSpecError(
                        f"SLO spec: SLI {name!r} has no {tier!r} threshold"
                    )
                value = thresholds[tier]
                if not isinstance(value, (int, float)) or value <= 0:
                    raise SloSpecError(
                        f"SLO spec: SLI {name!r} {tier!r} threshold must be > 0"
                    )
        if kind == "ratio":
            if not isinstance(sli.get("bad_numerator"), bool):
                raise SloSpecError(
                    f"SLO spec: SLI {name!r} must say whether the numerator is bad"
                )
            for side in ("numerator", "denominator"):
                selector = sli.get(side)
                if not isinstance(selector, dict) or not selector.get("metric"):
                    raise SloSpecError(
                        f"SLO spec: SLI {name!r} has no {side} metric"
                    )
        elif not sli.get("metric"):
            raise SloSpecError(f"SLO spec: SLI {name!r} has no metric")


def parse_exposition(text: str) -> List[Sample]:
    """Parse Prometheus text exposition into finite samples.

    Comments, ``#`` lines, and ``NaN``/``Inf`` values are skipped: a non-finite
    value cannot contribute to a ratio or a bucket. Timestamps are ignored.
    """

    samples: List[Sample] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        match = _LINE.match(line)
        if match is None:
            continue
        name, label_text, value_token = match.groups()
        labels = {
            label.group(1): _unescape(label.group(2))
            for label in _LABEL.finditer(label_text or "")
        }
        try:
            value = float(value_token)
        except ValueError:
            continue
        if not math.isfinite(value):
            continue
        samples.append(Sample(name, labels, value))
    return samples


def _unescape(value: str) -> str:
    output = []
    index = 0
    while index < len(value):
        char = value[index]
        if char == "\\" and index + 1 < len(value):
            index += 1
            output.append(_ESCAPES.get(value[index], value[index]))
        else:
            output.append(char)
        index += 1
    return "".join(output)


def _select(samples: Sequence[Sample], selector: Mapping[str, Any]) -> Optional[float]:
    """Sum every series matching the selector, or ``None`` when none exist."""

    wanted = selector.get("labels") or {}
    values = [
        sample.value
        for sample in samples
        if sample.name == selector["metric"]
        and all(sample.labels.get(key) == value for key, value in wanted.items())
    ]
    return math.fsum(values) if values else None


def histogram_quantile(
    quantile: float, buckets: Sequence[Tuple[float, float]]
) -> Optional[float]:
    """Prometheus-style linear interpolation over cumulative buckets.

    ``buckets`` is ``(le, cumulative_count)`` sorted by ``le`` and ends at
    ``+inf``. Returns ``None`` when the sample is empty or every observation
    falls in the unbounded bucket.
    """

    if not 0 < quantile <= 1:
        raise ValueError("quantile must be in (0, 1]")
    if not buckets:
        return None
    total = buckets[-1][1]
    if total <= 0:
        return None
    rank = quantile * total
    previous_le = 0.0
    previous_count = 0.0
    for bound, cumulative in buckets:
        if cumulative >= rank:
            if math.isinf(bound):
                return previous_le if previous_count else None
            if cumulative == previous_count:
                return bound
            width = bound - previous_le
            step = (rank - previous_count) / (cumulative - previous_count)
            return previous_le + width * step
        previous_le = bound
        previous_count = cumulative
    return None


def _buckets(samples: Sequence[Sample], metric: str) -> List[Tuple[float, float]]:
    counts: Dict[float, float] = {}
    for sample in samples:
        if sample.name != metric + "_bucket":
            continue
        raw = sample.labels.get("le", "")
        try:
            bound = math.inf if raw in ("+Inf", "Inf", "inf") else float(raw)
        except ValueError:
            continue
        counts[bound] = counts.get(bound, 0.0) + sample.value
    return sorted(counts.items())


def _under(
    buckets: Sequence[Tuple[float, float]], threshold: float
) -> Tuple[float, float]:
    """``(good count <= threshold, total count)`` from cumulative buckets."""

    if not buckets:
        return 0.0, 0.0
    total = buckets[-1][1]
    good = 0.0
    for bound, cumulative in buckets:
        if bound <= threshold:
            good = cumulative
        else:
            break
    return good, total


def _row(
    sli: Mapping[str, Any],
    tier: str,
    good: float,
    total: float,
    detail: Mapping[str, Any],
) -> Dict[str, Any]:
    objective = float(sli["objectives"][tier])
    row: Dict[str, Any] = {
        "name": sli["name"],
        "kind": sli["kind"],
        "objective": objective,
        "detail": dict(detail),
    }
    if total <= 0:
        row.update(
            {
                "status": "no_data",
                "good_ratio": None,
                "bad_ratio": None,
                "budget_consumed": None,
                "burn_rate": None,
            }
        )
        return row
    good_ratio = min(1.0, max(0.0, good / total))
    bad_ratio = 1.0 - good_ratio
    budget = 1.0 - objective
    consumed = bad_ratio / budget if budget > 0 else math.inf
    row.update(
        {
            "status": "ok" if good_ratio >= objective else "burning",
            "good_ratio": good_ratio,
            "bad_ratio": bad_ratio,
            "budget_consumed": consumed,
            "burn_rate": consumed,
        }
    )
    return row


def evaluate(
    spec: Mapping[str, Any], samples: Sequence[Sample], tier: str = "standard"
) -> Dict[str, Any]:
    """Evaluate every SLI in the spec against one metrics snapshot."""

    if tier not in spec["tiers"]:
        raise SloSpecError(f"unknown tier {tier!r}; choose from {spec['tiers']}")
    rows = []
    for sli in spec["slis"]:
        if sli["kind"] == "ratio":
            numerator = _select(samples, sli["numerator"]) or 0.0
            denominator = _select(samples, sli["denominator"]) or 0.0
            good = (
                max(0.0, denominator - numerator)
                if sli["bad_numerator"]
                else numerator
            )
            rows.append(
                _row(
                    sli,
                    tier,
                    good,
                    denominator,
                    {"numerator": numerator, "denominator": denominator},
                )
            )
            continue
        buckets = _buckets(samples, sli["metric"])
        threshold = float(sli["threshold_seconds"][tier])
        good, total = _under(buckets, threshold)
        rows.append(
            _row(
                sli,
                tier,
                good,
                total,
                {
                    "threshold_seconds": threshold,
                    "p95_seconds": histogram_quantile(0.95, buckets),
                    "observations": total,
                },
            )
        )
    return {
        "version": spec["version"],
        "tier": tier,
        "window_days": spec["window_days"],
        "slis": rows,
        # ``all([])`` is True: a spec that names no SLI, or a report whose rows
        # all vanished, must not read as green (CR at 6a2d2424, F1).
        "ok": bool(rows) and all(row["status"] == "ok" for row in rows),
    }


def burn_alerts(
    error_ratio_1h: float,
    error_ratio_6h: float,
    objective: float,
    *,
    window_days: int = 30,
) -> Dict[str, Any]:
    """Decide the fast and slow burn alerts for one objective.

    A fast burn supersedes a slow one on the same incident: when the one-hour
    rate is already over the fast threshold the slow window is not reported.
    That is what makes a short spike page once and a sustained leak page later.

    Callers must wire this themselves: ``evaluate`` does not call it, and the
    ``burn_rate`` field on an evaluated row is not the number this function
    returns. That field is window budget consumption (``bad_ratio / budget``,
    1.0 means the thirty-day budget is exactly spent), not a rate over the
    one-hour or six-hour window that paging needs.
    """

    budget = 1.0 - float(objective)
    if budget <= 0:
        raise ValueError("objective must be below 1")
    window_hours = float(window_days) * 24.0
    fast_threshold = FAST_BURN_FRACTION * budget / (FAST_BURN_HOURS / window_hours)
    slow_threshold = SLOW_BURN_FRACTION * budget / (SLOW_BURN_HOURS / window_hours)
    fast = bool(error_ratio_1h >= fast_threshold)
    slow = bool(not fast and error_ratio_6h >= slow_threshold)
    return {
        "fast": fast,
        "slow": slow,
        "fast_threshold": fast_threshold,
        "slow_threshold": slow_threshold,
    }
