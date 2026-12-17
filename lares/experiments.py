"""Deterministic persona A/B experiments (#28).

An experiment maps named arms to immutable persona versions. Assignment is a
pure hash of ``(salt, experiment name, conversation_id)`` so every process and
restart sees the same arm for a conversation and a persisted exposure can
always be re-derived. This slice owns validation and assignment; the service
wires the assignment into conversation creation and logs exposures.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from typing import Any, Dict, Mapping, Tuple

EXPERIMENT_VERSION = "persona-experiment/1"
ASSIGNMENT_ALGORITHM = "sha256-weighted-v1"
MAX_EXPERIMENT_NAME_CHARS = 120
MAX_ARM_NAME_CHARS = 60
MAX_SALT_CHARS = 120
MAX_ARMS = 20
MAX_WEIGHT = 1_000_000.0


class ExperimentError(ValueError):
    """An A/B experiment definition is malformed or unsafe to assign."""


@dataclass(frozen=True)
class ExperimentArm:
    name: str
    persona_version_id: str
    weight: float = 1.0


@dataclass(frozen=True)
class Experiment:
    name: str
    arms: Tuple[ExperimentArm, ...]
    salt: str = ""

    @property
    def definition_hash(self) -> str:
        """Canonical digest of the experiment definition for audit/exposure."""

        canonical = {
            "version": EXPERIMENT_VERSION,
            "name": self.name,
            "salt": self.salt,
            "arms": [
                {
                    "name": arm.name,
                    "persona_version_id": arm.persona_version_id,
                    "weight": arm.weight,
                }
                for arm in self.arms
            ],
        }
        encoded = json.dumps(
            canonical, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        )
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _text(value: Any, field: str, limit: int) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ExperimentError(f"{field} must be a non-empty string")
    clean = value.strip()
    if len(clean) > limit:
        raise ExperimentError(f"{field} must be at most {limit} characters")
    return clean


def _weight(value: Any, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ExperimentError(f"{field} must be a positive number")
    number = float(value)
    if not math.isfinite(number) or number <= 0.0 or number > MAX_WEIGHT:
        raise ExperimentError(
            f"{field} must be finite, positive and at most {MAX_WEIGHT:g}"
        )
    return number


def parse_experiment(payload: Any) -> Experiment:
    """Validate and normalise an experiment definition.

    Arms are sorted by name so definition order cannot change assignment or
    the definition hash. At least two arms are required; duplicate arm names
    and duplicate persona version ids are refused.
    """

    if not isinstance(payload, Mapping):
        raise ExperimentError("experiment must be an object")
    unknown = sorted(str(key) for key in set(payload) - {"name", "arms", "salt"})
    if unknown:
        raise ExperimentError("unknown experiment key(s): " + ", ".join(unknown))
    name = _text(payload.get("name"), "experiment name", MAX_EXPERIMENT_NAME_CHARS)
    salt_raw = payload.get("salt", "")
    if salt_raw is None:
        salt_raw = ""
    if not isinstance(salt_raw, str):
        raise ExperimentError("experiment salt must be a string")
    salt = salt_raw.strip()
    if len(salt) > MAX_SALT_CHARS:
        raise ExperimentError(
            f"experiment salt must be at most {MAX_SALT_CHARS} characters"
        )
    raw_arms = payload.get("arms")
    if not isinstance(raw_arms, (list, tuple)):
        raise ExperimentError("experiment arms must be a list")
    if not 2 <= len(raw_arms) <= MAX_ARMS:
        raise ExperimentError(
            f"experiment needs between 2 and {MAX_ARMS} arms"
        )
    arms = []
    seen_names = set()
    seen_versions = set()
    for index, raw in enumerate(raw_arms):
        if not isinstance(raw, Mapping):
            raise ExperimentError(f"experiment arms[{index}] must be an object")
        unknown = sorted(
            str(key)
            for key in set(raw) - {"name", "persona_version_id", "weight"}
        )
        if unknown:
            raise ExperimentError(
                f"experiment arms[{index}] has unknown key(s): "
                + ", ".join(unknown)
            )
        arm_name = _text(raw.get("name"), "arm name", MAX_ARM_NAME_CHARS)
        version_id = _text(
            raw.get("persona_version_id"),
            "arm persona_version_id",
            128,
        )
        if arm_name in seen_names:
            raise ExperimentError(f"duplicate experiment arm name: {arm_name}")
        if version_id in seen_versions:
            raise ExperimentError(
                "an experiment cannot assign the same persona version to "
                "more than one arm"
            )
        seen_names.add(arm_name)
        seen_versions.add(version_id)
        arms.append(
            ExperimentArm(
                name=arm_name,
                persona_version_id=version_id,
                weight=_weight(raw.get("weight", 1.0), "arm weight"),
            )
        )
    arms.sort(key=lambda arm: arm.name)
    return Experiment(name=name, arms=tuple(arms), salt=salt)


def _bucket(experiment: Experiment, conversation_id: str) -> float:
    material = "\x00".join(
        (
            EXPERIMENT_VERSION,
            experiment.salt,
            experiment.name,
            conversation_id,
        )
    )
    digest = hashlib.sha256(material.encode("utf-8")).digest()
    # 64 bits is plenty for bucketing and keeps the value exact in JSON.
    return int.from_bytes(digest[:8], "big") / float(1 << 64)


def assign_arm(experiment: Experiment, conversation_id: str) -> ExperimentArm:
    """Return the weighted arm for ``conversation_id`` deterministically."""

    if not isinstance(experiment, Experiment):
        raise ExperimentError("experiment must be parsed with parse_experiment")
    if not isinstance(conversation_id, str) or not conversation_id.strip():
        raise ExperimentError("conversation_id must be a non-empty string")
    bucket = _bucket(experiment, conversation_id.strip())
    total = sum(arm.weight for arm in experiment.arms)
    target = bucket * total
    cumulative = 0.0
    for arm in experiment.arms:
        cumulative += arm.weight
        if target < cumulative:
            return arm
    return experiment.arms[-1]


def assignment_record(
    experiment: Experiment, conversation_id: str
) -> Dict[str, Any]:
    """The assignment fields an exposure event or response may carry."""

    arm = assign_arm(experiment, conversation_id)
    return {
        "algorithm": ASSIGNMENT_ALGORITHM,
        "experiment": experiment.name,
        "experiment_hash": experiment.definition_hash,
        "arm": arm.name,
        "persona_version_id": arm.persona_version_id,
    }


def verify_assignment(
    experiment: Experiment,
    conversation_id: str,
    *,
    arm: str,
    persona_version_id: str,
) -> bool:
    """Check a stored exposure still matches the current definition."""

    chosen = assign_arm(experiment, conversation_id)
    return chosen.name == arm and chosen.persona_version_id == persona_version_id
