"""Integrity-checked A/B experiment reports (#28).

Joins deterministic persona-experiment definitions to persisted exposure rows
and optional per-conversation outcomes. Every exposure is re-derived from the
definition before aggregation: stale hashes, wrong algorithms/models, unknown
arms, duplicate conversations or tampered assignments fail with typed
:class:`ExperimentReportError` rather than contaminating per-arm totals.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Mapping, Optional

from .experiments import (
    ASSIGNMENT_ALGORITHM,
    Experiment,
    verify_assignment,
)

EXPERIMENT_REPORT_VERSION = "persona-experiment-report/1"


class ExperimentReportError(ValueError):
    """An exposure/outcome row cannot be trusted for the experiment report."""


def _text(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ExperimentReportError(f"{field} must be a non-empty string")
    return value.strip()


def _iterable(rows: Any, field: str) -> List[Any]:
    try:
        return list(rows)
    except TypeError:
        raise ExperimentReportError(f"{field} must be iterable") from None


def _verify_exposures(
    experiment: Experiment, exposures: Iterable[Mapping[str, Any]]
) -> List[Dict[str, Any]]:
    arms = {arm.name: arm for arm in experiment.arms}
    items = _iterable(exposures, "exposures")
    seen_ids, seen_conversations = set(), set()
    experiment_id: Optional[str] = None
    clean: List[Dict[str, Any]] = []
    for index, row in enumerate(items):
        if not isinstance(row, Mapping):
            raise ExperimentReportError(f"exposure [{index}] must be an object")
        ident = _text(row.get("id"), f"exposure [{index}] id")
        if ident in seen_ids:
            raise ExperimentReportError(f"exposure [{index}] repeats an id")
        seen_ids.add(ident)
        row_experiment = _text(
            row.get("experiment_id"), f"exposure [{index}] experiment_id"
        )
        if experiment_id is None:
            experiment_id = row_experiment
        elif row_experiment != experiment_id:
            raise ExperimentReportError("exposures span multiple experiments")
        conversation_id = _text(
            row.get("conversation_id"), f"exposure [{index}] conversation_id"
        )
        if conversation_id in seen_conversations:
            raise ExperimentReportError(
                f"exposure [{index}] repeats a conversation assignment"
            )
        seen_conversations.add(conversation_id)
        arm_name = _text(row.get("arm"), f"exposure [{index}] arm")
        arm = arms.get(arm_name)
        if arm is None:
            raise ExperimentReportError(
                f"exposure [{index}] names an unknown arm"
            )
        if row.get("persona_version_id") != arm.persona_version_id:
            raise ExperimentReportError(
                f"exposure [{index}] persona version does not match its arm"
            )
        if row.get("algorithm") != ASSIGNMENT_ALGORITHM:
            raise ExperimentReportError(
                f"exposure [{index}] has an unsupported assignment algorithm"
            )
        if row.get("experiment_hash") != experiment.definition_hash:
            raise ExperimentReportError(
                f"exposure [{index}] was recorded under another definition hash"
            )
        if not verify_assignment(
            experiment, conversation_id, arm=arm_name,
            persona_version_id=arm.persona_version_id,
        ):
            raise ExperimentReportError(
                f"exposure [{index}] does not match deterministic assignment"
            )
        created_at = row.get("created_at")
        if isinstance(created_at, bool) or not isinstance(created_at, (int, float)):
            raise ExperimentReportError(
                f"exposure [{index}] created_at must be a number"
            )
        created_at = float(created_at)
        if not math.isfinite(created_at):
            raise ExperimentReportError(
                f"exposure [{index}] created_at must be finite"
            )
        clean.append({
            "id": ident, "experiment_id": row_experiment,
            "conversation_id": conversation_id, "arm": arm_name,
            "created_at": created_at,
        })
    return clean


def _verify_outcomes(
    clean_exposures: List[Dict[str, Any]], outcomes: Optional[Iterable[Mapping[str, Any]]]
) -> Dict[str, Dict[str, float]]:
    if outcomes is None:
        return {}
    exposed = {row["conversation_id"] for row in clean_exposures}
    clean: Dict[str, Dict[str, float]] = {}
    for index, row in enumerate(_iterable(outcomes, "outcomes")):
        if not isinstance(row, Mapping):
            raise ExperimentReportError(f"outcome [{index}] must be an object")
        conversation_id = _text(
            row.get("conversation_id"), f"outcome [{index}] conversation_id"
        )
        if conversation_id not in exposed:
            raise ExperimentReportError(
                f"outcome [{index}] references a conversation with no exposure"
            )
        if conversation_id in clean:
            raise ExperimentReportError(f"outcome [{index}] is duplicated")
        metrics = row.get("metrics")
        if not isinstance(metrics, Mapping):
            raise ExperimentReportError(
                f"outcome [{index}] metrics must be an object"
            )
        if not metrics:
            raise ExperimentReportError(
                f"outcome [{index}] needs at least one metric"
            )
        parsed: Dict[str, float] = {}
        for key, value in metrics.items():
            name = _text(key, f"outcome [{index}] metric name")
            if name in parsed:
                raise ExperimentReportError(
                    f"outcome [{index}] repeats a metric name"
                )
            if isinstance(value, bool):
                parsed[name] = 1.0 if value else 0.0
                continue
            if not isinstance(value, (int, float)):
                raise ExperimentReportError(
                    f"outcome [{index}] metric {name} must be numeric or bool"
                )
            number = float(value)
            if not math.isfinite(number):
                raise ExperimentReportError(
                    f"outcome [{index}] metric {name} must be finite"
                )
            parsed[name] = number
        clean[conversation_id] = parsed
    return clean


def experiment_report(
    experiment: Experiment,
    exposures: Iterable[Mapping[str, Any]],
    *,
    outcomes: Optional[Iterable[Mapping[str, Any]]] = None,
) -> Dict[str, Any]:
    """Verify exposures and aggregate per-arm exposure/outcome metrics."""

    if not isinstance(experiment, Experiment):
        raise ExperimentReportError("experiment must be parsed with parse_experiment")
    clean = _verify_exposures(experiment, exposures)
    results = _verify_outcomes(clean, outcomes)
    total_weight = sum(arm.weight for arm in experiment.arms)
    metric_names = sorted({
        name for metrics in results.values() for name in metrics
    })
    arms: Dict[str, Any] = {}
    for arm in experiment.arms:
        assigned = [row for row in clean if row["arm"] == arm.name]
        arm_outcomes = [
            results[row["conversation_id"]] for row in assigned
            if row["conversation_id"] in results
        ]
        summary: Dict[str, Any] = {}
        for name in metric_names:
            values = [item[name] for item in arm_outcomes if name in item]
            summary[name] = {
                "n": len(values),
                "mean": None if not values else round(sum(values) / len(values), 6),
            }
        weight_share = arm.weight / total_weight
        share = None if not clean else len(assigned) / len(clean)
        arms[arm.name] = {
            "persona_version_id": arm.persona_version_id,
            "weight": arm.weight,
            "weight_share": round(weight_share, 6),
            "exposures": len(assigned),
            "share": None if share is None else round(share, 6),
            "share_delta": None if share is None else round(share - weight_share, 6),
            "outcomes": len(arm_outcomes),
            "metrics": summary,
        }
    return {
        "version": EXPERIMENT_REPORT_VERSION,
        "experiment": experiment.name,
        "definition_hash": experiment.definition_hash,
        "exposures": len(clean),
        "outcomes": len(results),
        "arms": arms,
    }
