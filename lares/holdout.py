"""Seeded holdout partition for the id-bearing benchmark suites (P64l).

Diverging a suite into scored and withheld cases has to be a pure function of a
seed and a case id: two machines, two runs, and any ``PYTHONHASHSEED`` must agree
on which cases were held back, and a report must say exactly what it withheld.
Only suites whose rows carry a case ``id`` take part (``adversarial`` and
``multilingual``); a suite without ids is excluded, never silently scored whole.
"""

from __future__ import annotations

import hashlib
from typing import Any, Dict, List, Sequence, Tuple

ALGORITHM = "sha256(seed:case_id)[:8]/0xFFFFFFFF"
PARTICIPATING = ("adversarial", "multilingual")
_DENOMINATOR = 0xFFFFFFFF


def bucket(seed: int, case_id: str) -> float:
    """The documented bucket for ``case_id`` under ``seed`` (0.0 through 1.0)."""

    digest = hashlib.sha256(("%s:%s" % (seed, case_id)).encode("utf-8")).hexdigest()
    return int(digest[:8], 16) / _DENOMINATOR


def is_held_out(seed: int, case_id: str, fraction: float) -> bool:
    """True when the case belongs to the withheld slice of this seed."""

    return bucket(seed, case_id) < fraction


def partition(
    cases: Sequence[Dict[str, Any]], seed: int, fraction: float
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Split ``cases`` into (scored, held out); order is preserved."""

    kept: List[Dict[str, Any]] = []
    held: List[Dict[str, Any]] = []
    for case in cases:
        (held if is_held_out(seed, case["id"], fraction) else kept).append(case)
    return kept, held


def build_block(seed: int, fraction: float, scored: int, held_out: int) -> Dict[str, Any]:
    """The report block, including its self-check ``total``."""

    return {
        "seed": seed,
        "fraction": fraction,
        "algorithm": ALGORITHM,
        "suites": list(PARTICIPATING),
        "scored": scored,
        "held_out": held_out,
        "total": scored + held_out,
    }


def partition_suites(
    seed: int, fraction: float
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """Load the id-bearing suites, partition both, and build the report block."""

    from .adversarial import load_cases as load_adversarial
    from .multilingual import load_cases as load_multilingual

    adversarial_kept, adversarial_held = partition(load_adversarial(), seed, fraction)
    multilingual_kept, multilingual_held = partition(load_multilingual(), seed, fraction)
    block = build_block(
        seed,
        fraction,
        len(adversarial_kept) + len(multilingual_kept),
        len(adversarial_held) + len(multilingual_held),
    )
    return adversarial_kept, multilingual_kept, block


def _is_int(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, int)


def validate_block(block: Any) -> List[str]:
    """Return one error per malformed ``holdout`` field, naming the path."""

    if not isinstance(block, dict):
        return ["holdout must be an object"]
    errors: List[str] = []
    if not _is_int(block.get("seed")):
        errors.append("holdout.seed must be an integer")
    fraction = block.get("fraction")
    if not (
        not isinstance(fraction, bool)
        and isinstance(fraction, (int, float))
        and 0.0 < float(fraction) < 1.0
    ):
        errors.append("holdout.fraction must be a number between 0 and 1")
    algorithm = block.get("algorithm")
    if not isinstance(algorithm, str) or not algorithm.strip():
        errors.append("holdout.algorithm must be a non-empty string")
    suites = block.get("suites")
    if (
        not isinstance(suites, list)
        or not suites
        or not all(isinstance(name, str) and name.strip() for name in suites)
    ):
        errors.append("holdout.suites must be a non-empty list of suite names")
    else:
        for name in suites:
            if name not in PARTICIPATING:
                errors.append("holdout.suites names a suite without case ids: %r" % name)
    counts: Dict[str, int] = {}
    for key in ("scored", "held_out", "total"):
        value = block.get(key)
        if not _is_int(value) or value < 0:
            errors.append("holdout.%s must be a non-negative integer" % key)
        else:
            counts[key] = value
    if len(counts) == 3 and counts["scored"] + counts["held_out"] != counts["total"]:
        errors.append("holdout.total must equal scored + held_out")
    return errors
