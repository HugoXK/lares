"""Content-hashed CompanionBench report envelope: build, hash, validate, verify.

The envelope records what a run needs to be reproduced (schema, model, prompt
version, retrieval config, seed, cost, latency, per-category results) and hashes
its canonical JSON. ``latency`` and the hash itself are excluded from the hash,
so identical runs compare equal; latency is still a required field.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Dict, List, Optional, Sequence, Tuple

SCHEMA = "lares.bench.report/1"
MODEL_ID = "reference-deterministic"
PROMPT_VERSION = "persona-rubric@1"
RETRIEVAL = {"k": 4, "max_chars": 800}
SEED = 20261129
FIELDS: Tuple[Tuple[str, ...], ...] = (
    ("schema",),
    ("model", "id"),
    ("prompt", "version"),
    ("retrieval", "k"),
    ("retrieval", "max_chars"),
    ("seed",),
    ("cost", "model_calls"),
    ("cost", "usd"),
    ("latency",),
    ("results",),
    ("content_hash",),
)
HASH_EXCLUDED = ("content_hash", "latency")


def _get(report: Dict[str, Any], path: Sequence[str]) -> Tuple[bool, Any]:
    node: Any = report
    for key in path:
        if not isinstance(node, dict) or key not in node:
            return False, None
        node = node[key]
    return True, node


def validate_report(report: Any) -> List[str]:
    """Return one error per missing reproducibility field, naming the path."""

    if not isinstance(report, dict):
        return ["report must be a JSON object"]
    return [
        "missing field %r" % ".".join(path) for path in FIELDS if not _get(report, path)[0]
    ]


def content_hash(report: Dict[str, Any]) -> str:
    """sha256 over canonical JSON of the reproducible fields."""

    payload = {key: value for key, value in report.items() if key not in HASH_EXCLUDED}
    blob = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )
    return "sha256:" + hashlib.sha256(blob.encode("utf-8")).hexdigest()


def build_report(
    results: Dict[str, Any], latency: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """Build a complete envelope with its content hash."""

    report: Dict[str, Any] = {
        "schema": SCHEMA,
        "model": {"id": MODEL_ID},
        "prompt": {"version": PROMPT_VERSION},
        "retrieval": dict(RETRIEVAL),
        "seed": SEED,
        "cost": {"model_calls": 0, "usd": 0.0},
        "latency": latency or {"wall_ms": 0.0, "note": "offline; not hashed"},
        "results": results,
    }
    report["content_hash"] = content_hash(report)
    return report


def verify_report(report: Any) -> List[str]:
    """Return [] for a complete, untampered report, else the failure reasons."""

    errors = validate_report(report)
    if errors:
        return errors
    try:
        expected = content_hash(report)
    except ValueError:
        return ["report contains a non-finite number"]
    if report["content_hash"] != expected:
        return ["content_hash mismatch"]
    return []


def run_all_benchmarks() -> Dict[str, Any]:
    """Run the offline suites and wrap their results in the report envelope."""

    from .adversarial import run_adversarial_suite
    from .companionbench import run_companion_bench
    from .multilingual import run_multilingual_suite

    adversarial = run_adversarial_suite()
    results = {
        "companionbench": run_companion_bench().to_dict(),
        "adversarial": {
            "passed": all(row["passed"] for row in adversarial),
            "cases": adversarial,
        },
        "multilingual": run_multilingual_suite(),
    }
    return build_report(results)


def format_report_envelope(report: Dict[str, Any]) -> str:
    results = report["results"]
    adversarial = results.get("adversarial", {})
    retrieval = report["retrieval"]
    cost = report["cost"]
    lines = [
        "content_hash %s" % report["content_hash"],
        "schema %s | model %s | prompt %s | seed %s" % (
            report["schema"], report["model"]["id"], report["prompt"]["version"], report["seed"]
        ),
        "retrieval k=%s max_chars=%s" % (retrieval["k"], retrieval["max_chars"]),
        "cost model_calls=%s usd=%s | latency wall_ms=%s" % (
            cost["model_calls"], cost["usd"], report["latency"].get("wall_ms")
        ),
        "results: %s" % ", ".join(sorted(results)),
        "companionbench: %s" % ("PASS" if results["companionbench"].get("passed") else "FAIL"),
        "adversarial: %s (%s cases)" % (
            "PASS" if adversarial.get("passed") else "FAIL", len(adversarial.get("cases", []))
        ),
        "multilingual: %s" % ("PASS" if results["multilingual"].get("passed") else "FAIL"),
    ]
    return "\n".join(lines)
