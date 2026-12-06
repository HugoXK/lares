"""Content-hashed CompanionBench report envelope: build, hash, validate, verify.

The envelope records what a run needs to be reproduced (schema, model, prompt
version, retrieval config, seed, cost, latency, per-category results) and hashes
its canonical JSON. ``latency`` and the hash itself are excluded from the hash,
so identical runs compare equal; latency is still a required field.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .holdout import validate_block as validate_holdout

SCHEMA = "lares.bench.report/1"
MODEL_ID = "reference-deterministic"
PROMPT_VERSION = "persona-rubric@1"
RETRIEVAL = {"k": 4, "max_chars": 800}
SEED = 20261129
#: The memory suite is gated with one fixed seed (21a-2): the gate must measure
#: the same world on every run (4 sessions / 46 turns / 58 checks at this seed),
#: so the seed is a constant of the gate instead of a command-line input that
#: could change what passed.
MEMORY_GATE_SEED = 20261206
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
SIGNATURE_FIELD = "signature"
SIGNATURE_PREFIX = "hmac-sha256:"
HASH_EXCLUDED = ("content_hash", "latency", SIGNATURE_FIELD)


def _get(report: Dict[str, Any], path: Sequence[str]) -> Tuple[bool, Any]:
    node: Any = report
    for key in path:
        if not isinstance(node, dict) or key not in node:
            return False, None
        node = node[key]
    return True, node


REQUIRED_STRINGS = (("schema",), ("model", "id"), ("prompt", "version"))


def validate_report(report: Any) -> List[str]:
    """Return one error per admission failure, naming the path.

    Existence is not enough: a report whose ``seed`` is null, whose ``model.id``
    is empty, or whose ``cost.usd`` is ``NaN`` is "well-formed" but cannot be
    reproduced, so those values are checked here as well.
    """

    if not isinstance(report, dict):
        return ["report must be a JSON object"]
    errors: List[str] = []
    for path in FIELDS:
        present, value = _get(report, path)
        name = ".".join(path)
        if not present:
            errors.append("missing field %r" % name)
        elif path in REQUIRED_STRINGS:
            if not isinstance(value, str) or not value.strip():
                errors.append("field %r must be a non-empty string" % name)
        elif path == ("seed",):
            if isinstance(value, bool) or not isinstance(value, int):
                errors.append("field 'seed' must be an integer")
        elif path == ("results",):
            # Existence is not evidence: an envelope with nothing measured is
            # a well-formed report that proves nothing (#144/#155).
            if not isinstance(value, dict):
                errors.append("field 'results' must be an object")
            elif not value:
                errors.append("field 'results' must record at least one category")
        elif path == ("cost", "usd"):
            # JSON integers have no width limit: 10**400 is a legal, finite
            # cost, and math.isfinite(10**400) raises OverflowError itself.
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                errors.append("field 'cost.usd' must be a number")
            elif isinstance(value, float) and not math.isfinite(value):
                errors.append("field 'cost.usd' must be finite")
    present, results = _get(report, ("results",))
    if present and isinstance(results, dict):
        for name, value in results.items():
            # Existence is not evidence: a category that is not an object
            # measured nothing and cannot verify as one (#155).
            if not isinstance(value, dict):
                errors.append("field 'results.%s' must be an object" % name)
        multilingual = results.get("multilingual")
        if isinstance(multilingual, dict):
            languages = multilingual.get("languages")
            if not isinstance(languages, dict):
                errors.append("field 'results.multilingual.languages' must be an object")
    if "holdout" in report:
        # Optional, but never ignorable: a report that says a slice was held
        # back has to prove how many cases that was (#188).
        errors.extend(validate_holdout(report["holdout"]))
    return errors


def canonical_payload(report: Dict[str, Any]) -> bytes:
    """Canonical JSON bytes shared by the content hash and the signature.

    Both digests are computed over this one function, so the hashed and the
    signed bytes cannot drift apart (a reordered dict, a different separator or
    ``ensure_ascii`` difference would otherwise make a signed report fail its
    own verification).
    """

    payload = {key: value for key, value in report.items() if key not in HASH_EXCLUDED}
    blob = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )
    return blob.encode("utf-8")


def content_hash(report: Dict[str, Any]) -> str:
    """sha256 over canonical JSON of the reproducible fields."""

    return "sha256:" + hashlib.sha256(canonical_payload(report)).hexdigest()


def _signing_key(key: Any) -> bytes:
    if isinstance(key, str):
        key = key.encode("utf-8")
    if not isinstance(key, bytes) or not key:
        raise ValueError("signing key must be non-empty bytes or a non-empty string")
    return key


def sign_report(report: Dict[str, Any], key: Any) -> Dict[str, Any]:
    """Return a copy of ``report`` with an HMAC over its canonical payload."""

    signed = dict(report)
    digest = hmac.new(_signing_key(key), canonical_payload(report), hashlib.sha256).hexdigest()
    signed[SIGNATURE_FIELD] = SIGNATURE_PREFIX + digest
    return signed


def verify_signature(report: Any, key: Any) -> List[str]:
    """Return [] for a matching signature, else the failure reason.

    ``missing signature`` is separate from ``signature mismatch``: a key set on
    the verifier must never silently accept an unsigned report, and a value
    that is not a ``hmac-sha256:<hex>`` string is rejected by name.
    """

    if not isinstance(report, dict):
        return ["report must be a JSON object"]
    signature = report.get(SIGNATURE_FIELD)
    if signature is None:
        return ["missing signature"]
    if not isinstance(signature, str) or not signature.startswith(SIGNATURE_PREFIX):
        return ["field 'signature' must be a 'hmac-sha256:<hex>' string"]
    hexdigest = signature[len(SIGNATURE_PREFIX):]
    if len(hexdigest) != 64:
        return ["field 'signature' must be a 'hmac-sha256:<hex>' string"]
    try:
        int(hexdigest, 16)
    except ValueError:
        return ["field 'signature' must be a 'hmac-sha256:<hex>' string"]
    expected = SIGNATURE_PREFIX + hmac.new(
        _signing_key(key), canonical_payload(report), hashlib.sha256
    ).hexdigest()
    if not hmac.compare_digest(signature, expected):
        return ["signature mismatch"]
    return []


def build_report(
    results: Dict[str, Any],
    latency: Optional[Dict[str, Any]] = None,
    key: Any = None,
    holdout: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build a complete envelope with its content hash, signed when keyed."""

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
    if holdout is not None:
        # Placed before the hash so the partition is tamper-evident too.
        report["holdout"] = holdout
    report["content_hash"] = content_hash(report)
    if key is not None:
        report = sign_report(report, key)
    return report


def verify_report(report: Any, key: Any = None) -> List[str]:
    """Return [] for a complete, untampered report, else the failure reasons.

    The content hash is checked first and always. The signature is checked only
    when ``key`` is given, so a report verifies byte-identically to before when
    no key is configured.
    """

    errors = validate_report(report)
    if errors:
        return errors
    try:
        expected = content_hash(report)
    except ValueError:
        return ["report contains a non-finite number"]
    if report["content_hash"] != expected:
        return ["content_hash mismatch"]
    if key is not None:
        return verify_signature(report, key)
    return []


CATEGORY_THRESHOLDS = {
    "adversarial": 1.0,
    "companionbench": 1.0,
    "long-horizon": 1.0,
    "memory": 1.0,
    "multilingual": 1.0,
}


class GateError(ValueError):
    """A baseline that must not be compared, or an unusable threshold value."""


class ThresholdBelowBaseline(GateError):
    """A threshold below the baseline's own score would hide a regression."""


def _threshold_floor_error(name: str, threshold: float, baseline: float) -> str:
    return (
        "threshold for %r (%.3f) is below the pinned baseline score (%.3f);\n"
        "       regenerate the baseline in the same commit if the reference "
        "really regressed" % (name, threshold, baseline)
    )


_MISSING = object()


def _ratio(items: List[Any]) -> float:
    """Share of passing items; a present field with no measured item scores 0."""

    return sum(1 for item in items if item) / len(items) if items else 0.0


def category_scores(report: Dict[str, Any]) -> Dict[str, float]:
    """Fraction of passing items per category.

    Scoring rule (#155): a field present with the wrong type, or present and
    yielding zero measured items, is ``0.0`` — an empty sample cannot inherit
    the category's ``passed`` flag. Only a *missing* field falls back to the
    legacy flag, which is the shape older reports were written with.
    """

    results = report.get("results", {})
    if not isinstance(results, dict):
        results = {}

    scores: Dict[str, float] = {}
    adversarial = results.get("adversarial")
    if isinstance(adversarial, dict):
        cases = adversarial.get("cases", _MISSING)
        if cases is _MISSING:
            scores["adversarial"] = 1.0 if adversarial.get("passed") else 0.0
        elif not isinstance(cases, list):
            scores["adversarial"] = 0.0
        else:
            scores["adversarial"] = _ratio(
                [case.get("passed") for case in cases if isinstance(case, dict)])
    multilingual = results.get("multilingual")
    if isinstance(multilingual, dict):
        languages = multilingual.get("languages", _MISSING)
        if languages is _MISSING:
            scores["multilingual"] = 1.0 if multilingual.get("passed") else 0.0
        elif not isinstance(languages, dict):
            scores["multilingual"] = 0.0
        else:
            scores["multilingual"] = _ratio(
                [lang.get("passed") for lang in languages.values() if isinstance(lang, dict)])
    companionbench = results.get("companionbench")
    if isinstance(companionbench, dict):
        scores["companionbench"] = 1.0 if companionbench.get("passed") else 0.0
    long_horizon = results.get("long-horizon")
    if isinstance(long_horizon, dict):
        scores["long-horizon"] = 1.0 if long_horizon.get("passed") else 0.0
    for name, value in results.items():
        if name not in scores:
            scores[name] = _suite_score(value)
    return scores


def _suite_score(value: Any) -> float:
    """Score a suite that has no dedicated rule above, without inventing data.

    Measured items beat the aggregate flag: when a suite publishes a ``cases``
    list (or per-language items), the fraction of passing items is the score, so
    a report cannot claim ``passed: true`` over a failing case. A suite that
    publishes no items falls back to its own ``passed`` flag, and one that
    states neither scores ``0.0`` so that a malformed row cannot buy a pass by
    omission.
    """

    if not isinstance(value, dict):
        return 0.0
    items = value.get("cases")
    if not isinstance(items, list):
        languages = value.get("languages")
        items = list(languages.values()) if isinstance(languages, dict) else None
    if isinstance(items, list) and items:
        flags = [
            item.get("passed") if isinstance(item, dict) else bool(item)
            for item in items
        ]
        return sum(1 for flag in flags if flag) / len(flags)
    passed = value.get("passed")
    return 1.0 if passed is True else 0.0


def parse_thresholds(text: Optional[str]) -> Dict[str, float]:
    """Parse ``category=value[,category=value]`` overrides for the gate."""

    limits: Dict[str, float] = {}
    for part in (text or "").split(","):
        if not part.strip():
            continue
        name, _, value = part.partition("=")
        name = name.strip()
        if name not in CATEGORY_THRESHOLDS:
            raise GateError("unknown gate category %r" % name)
        try:
            limits[name] = float(value)
        except ValueError:
            raise GateError("threshold for %r must be a number" % name)
    return limits


def compare_reports(
    baseline: Dict[str, Any],
    current: Dict[str, Any],
    thresholds: Optional[Dict[str, float]] = None,
    key: Any = None,
) -> List[Dict[str, Any]]:
    """Compare category scores; reject a baseline that does not verify first.

    Every category present in either report is compared, not only the four in
    ``CATEGORY_THRESHOLDS``: a suite added to ``results`` cannot pass unseen.
    Categories without an entry there are held to ``1.0``.
    """

    errors = verify_report(baseline, key)
    if errors:
        raise GateError("baseline rejected: " + "; ".join(errors))
    limits = dict(CATEGORY_THRESHOLDS)
    limits.update(thresholds or {})
    base = category_scores(baseline)
    # A threshold under the baseline's own score turns the gate into decoration:
    # nothing would fail until the measured score dropped below a number the
    # baseline already cleared. Refuse before any row is built. At the baseline
    # score stays green; above it is legitimate strictness and fails on the run.
    for name in sorted(limits):
        floor = base.get(name)
        if floor is not None and limits[name] < floor:
            raise ThresholdBelowBaseline(_threshold_floor_error(name, limits[name], floor))
    now = category_scores(current)
    # The comparison set is the union of the thresholded categories and every
    # suite either report carries: a suite that lands in ``results`` without a
    # threshold here is still gated, at the strict default.
    rows = []
    for name in sorted(set(limits) | set(base) | set(now)):
        if name not in base and name not in now:
            continue
        if name not in base:
            raise GateError(
                "baseline lacks category %r; regenerate the pinned baseline" % name)
        measured = now.get(name, 0.0)
        threshold = limits.get(name, 1.0)
        rows.append({
            "category": name,
            "baseline": base.get(name, 0.0),
            "measured": measured,
            "threshold": threshold,
            "delta": measured - base.get(name, 0.0),
            "passed": measured >= threshold,
        })
    return rows


def format_gate(rows: List[Dict[str, Any]]) -> str:
    """Human gate output; each row carries measured/baseline/threshold/delta."""

    lines = []
    for row in rows:
        lines.append(
            "%-14s %s measured=%.3f baseline=%.3f threshold=%.3f delta=%+.3f" % (
                row["category"], "PASS" if row["passed"] else "FAIL",
                row["measured"], row["baseline"], row["threshold"], row["delta"],
            )
        )
    failed = [row["category"] for row in rows if not row["passed"]]
    lines.append("regression: " + (", ".join(failed) if failed else "none"))
    return "\n".join(lines)


def _memory_gate_block(report: Dict[str, Any]) -> Dict[str, Any]:
    """The memory suite's gated row: self-describing and scored by case.

    The suite's own report groups cases under ``categories``; the gate compares
    suites through :func:`_suite_score`, which scores a published ``cases`` list
    by the fraction that passed. Flattening the two categories here (and
    publishing ``checks``) means the gate's memory number is a ratio of real
    cases, not the suite's aggregate ``passed`` flag, and a reader of the
    baseline can see which case moved it (#24 amendment 1/2).
    """

    cases = []
    for category in ("single_hop", "abstention"):
        for case in report["categories"][category]["cases"]:
            cases.append({
                "id": case["id"],
                "category": category,
                "passed": bool(case["passed"]),
            })
    block = dict(report)
    block["checks"] = len(cases)
    block["cases"] = cases
    return block


def run_all_benchmarks(
    holdout: Optional[float] = None,
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    """Run the offline suites and wrap their results in the report envelope.

    With ``holdout`` and ``seed``, the id-bearing suites are partitioned before
    they run: held-out cases are never scored, so their ids cannot appear in
    ``results`` (#188). The envelope records the split.

    The memory suite is the fifth gated suite (21a-2): it always runs the full
    world :data:`MEMORY_GATE_SEED` builds, because a held-out memory slice
    would need its own participating-set decision and the gate's job here is a
    deterministic regression floor for the suite, not a held-out estimate.
    """

    from .adversarial import run_adversarial_suite
    from .companionbench import run_companion_bench
    from .holdout import partition_suites
    from .longhorizon import run_long_horizon
    from .memorybench import run_memory_suite
    from .multilingual import run_multilingual_suite

    adversarial_cases = multilingual_cases = None
    block = None
    if holdout is not None:
        adversarial_cases, multilingual_cases, block = partition_suites(seed, holdout)
    adversarial = run_adversarial_suite(adversarial_cases)
    results = {
        "companionbench": run_companion_bench().to_dict(),
        "adversarial": {
            "passed": all(row["passed"] for row in adversarial),
            "cases": adversarial,
        },
        "multilingual": run_multilingual_suite(multilingual_cases),
        "long-horizon": run_long_horizon(),
        "memory": _memory_gate_block(run_memory_suite(seed=MEMORY_GATE_SEED)),
    }
    return build_report(
        results, key=os.environ.get("LARES_BENCH_SIGNING_KEY") or None, holdout=block
    )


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
        "long-horizon: %s" % ("PASS" if results["long-horizon"].get("passed") else "FAIL"),
    ]
    return "\n".join(lines)
