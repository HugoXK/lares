"""P00c: a read-only registry of the suites behind the release gate.

The registry is a *view*, never a runner: it reads evidence already in the tree
and never writes, normalises or regenerates it. Each entry has exactly eight
keys — ``suite``, ``version``, ``fixture_hash``, ``metric``, ``threshold``,
``last_run_at``, ``last_value``, ``commit`` — from four inputs:

* ``benchmarks/thresholds.json`` — the gate's per-suite threshold, copied value
  for value (a "tidied" value would disagree with the gate that enforces it);
* ``benchmarks/pinned-baseline.json`` — the recorded last run; ``last_value`` is
  the category score from :func:`lares.report.category_scores`, the same
  function the gate compares, so the registry cannot invent a second rule;
* ``benchmarks/README.md`` — the baseline's provenance (source commit and date),
  so ``commit``/``last_run_at`` are quoted instead of guessed;
* the suite's fixture — ``fixture_hash`` is the raw SHA-256 of its bytes. A
  suite whose cases are built in code is identified by the module that builds
  them, because that module *is* the fixture.

A suite is listed only when it is gated **and** recorded. A gated suite missing
from the pinned baseline is an error naming it (the gate rejects that baseline
too); a suite whose run was never recorded is left out rather than printed with
``last_value = None``, which would look like a measurement. Standalone suites
outside the pinned baseline (``bench calibrate``) are therefore not listed —
recording their runs is a separate change. The memory suite joined the gated
set in 21a-2, so it is listed like the other four; its row's ``commit`` and
``last_value`` come from the baseline that slice generated from its own diff on
``aefb393d`` (that tree, not a merge commit — a merge sha cannot contain the
numbers before it exists), and the gate's fixed seed is ``MEMORY_GATE_SEED``.
"""

import hashlib
import json
import os
import re
from typing import Any, Dict, List, Optional, Tuple

from .report import category_scores

THRESHOLDS_PATH = "benchmarks/thresholds.json"
BASELINE_PATH = "benchmarks/pinned-baseline.json"
PROVENANCE_PATH = "benchmarks/README.md"

#: The file holding each suite's cases: a shipped case registry is hashed as
#: data, a suite built in code is identified by its defining module.
SUITE_FIXTURES = {
    "adversarial": "lares/adversarial_cases.json",
    "companionbench": "lares/companionbench.py",
    "long-horizon": "lares/longhorizon.py",
    "memory": "lares/memorybench.py",
    "multilingual": "lares/multilingual_cases.json",
}

#: What ``last_value`` measures; the value always comes from the gate's scoring.
SUITE_METRICS = {
    "adversarial": "case_pass_rate",
    "companionbench": "suite_pass",
    "long-horizon": "suite_pass",
    "memory": "case_pass_rate",
    "multilingual": "language_pass_rate",
}

_PROVENANCE = re.compile(r"Source commit: `([0-9a-f]{40})` \(main, (\d{4}-\d{2}-\d{2})\)")


class EvalRegistryError(ValueError):
    """A registry input is missing, malformed or inconsistent with the gate."""


def repo_root() -> str:
    """The checkout root; the same anchor the CLI uses for ``benchmarks/``."""

    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def fixture_path(suite: str) -> str:
    """Relative path of the file whose bytes are the suite's fixture."""

    if suite not in SUITE_FIXTURES:
        raise EvalRegistryError(
            "unknown eval suite %r: register its fixture in lares/eval_registry.py" % (suite,)
        )
    return SUITE_FIXTURES[suite]


def _read(root: str, relative: str, binary: bool = False) -> Any:
    path = os.path.join(root, relative)
    try:
        with open(path, "rb" if binary else "r", encoding=None if binary else "utf-8") as handle:
            return handle.read()
    except OSError as error:
        raise EvalRegistryError("cannot read %s: %s" % (relative, error))


def _load(root: str, relative: str) -> Any:
    text = _read(root, relative)
    try:
        return json.loads(text)
    except ValueError as error:
        raise EvalRegistryError("%s is not valid JSON: %s" % (relative, error))


def pinned_provenance(readme: str) -> Tuple[str, str]:
    """The pinned baseline's source commit and date, quoted from the README.

    The date keeps the README's precision (a day): the baseline records no
    clock, so the registry does not fabricate a midnight timestamp.
    """

    match = _PROVENANCE.search(readme)
    if match is None:
        raise EvalRegistryError(
            "benchmarks/README.md does not record "
            "`Source commit: `<sha>` (main, <date>)`; an entry must not guess "
            "the commit that produced the pinned baseline"
        )
    return match.group(1), match.group(2)


def build_registry(
    root: Optional[str] = None,
    *,
    baseline: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """One entry per gated suite, sorted by suite name.

    ``root`` and ``baseline`` are injection points for tests; production callers
    use the checkout itself and the recorded baseline document.
    """

    root = repo_root() if root is None else root
    thresholds = _load(root, THRESHOLDS_PATH)
    if not isinstance(thresholds, dict) or not thresholds:
        raise EvalRegistryError(
            "%s must be a non-empty object of suite -> threshold" % THRESHOLDS_PATH
        )
    if baseline is None:
        baseline = _load(root, BASELINE_PATH)
    if not isinstance(baseline, dict):
        raise EvalRegistryError("%s must be a report object" % BASELINE_PATH)
    commit, last_run_at = pinned_provenance(_read(root, PROVENANCE_PATH))
    scores = category_scores(baseline)
    missing = sorted(set(thresholds) - set(scores))
    if missing:
        raise EvalRegistryError(
            "pinned baseline lacks gated suite(s) %s; regenerate it with "
            "`python3 -m lares bench all --json > benchmarks/pinned-baseline.json`"
            % ", ".join(missing)
        )
    entries = []
    for suite in sorted(thresholds):
        threshold = thresholds[suite]
        if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
            raise EvalRegistryError(
                "threshold for suite %r in %s must be a number, got %r"
                % (suite, THRESHOLDS_PATH, threshold)
            )
        entries.append(
            {
                "suite": suite,
                "version": baseline.get("schema"),
                "fixture_hash": hashlib.sha256(
                    _read(root, fixture_path(suite), binary=True)
                ).hexdigest(),
                "metric": SUITE_METRICS[suite],
                "threshold": float(threshold),
                "last_run_at": last_run_at,
                "last_value": float(scores[suite]),
                "commit": commit,
            }
        )
    return entries


def format_registry(entries: List[Dict[str, Any]]) -> str:
    """One line per suite; the JSON form carries the full hashes."""

    lines = [
        "%-14s %-9s %-6s %-18s %-12s %-10s %s"
        % ("suite", "threshold", "last", "metric", "fixture", "commit", "last run")
    ]
    for entry in entries:
        lines.append(
            "%-14s %-9.3f %-6.3f %-18s %-12s %-10s %s"
            % (
                entry["suite"],
                entry["threshold"],
                entry["last_value"],
                entry["metric"],
                entry["fixture_hash"][:12],
                entry["commit"][:10],
                entry["last_run_at"],
            )
        )
    return "\n".join(lines)
