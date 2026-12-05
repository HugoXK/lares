"""Deterministic replay of judge fixtures: offline, no clock, no network.

A fixture is JSONL, one judge case per line with ``id``, ``dimension``,
``probe``, ``expected``, ``reply`` and the recorded ``label``; each case runs
through the deterministic port already wired for its dimension:

    python3 -m lares replay --fixtures tests/fixtures/replay/sample.jsonl [--strict]

One JSON object is printed per case, then
``{"cases": N, "matched": N, "mismatched": N}``; nothing comes from the clock,
the environment, or a set, so two runs are byte-identical. Exit codes: 0 every
case ran, 1 on ``--strict`` with a mismatch, 2 the fixture is unusable
(unreadable file, malformed line, unknown dimension, no cases) -- an unusable
fixture names its 1-based line and never looks green.

Only ``memory_recall`` is wired: :class:`lares.judges.LexicalRecallJudge`
already returns a label in the fixture vocabulary; another dimension fails
closed instead of inventing a label threshold.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Sequence, Tuple

from .judges import LexicalRecallJudge

EXIT_OK = 0
EXIT_MISMATCH = 1
EXIT_MALFORMED = 2


class ReplayError(ValueError):
    """A fixture the harness refuses; ``line_no`` is 1-based, 0 means the file."""

    def __init__(self, message: str, line_no: int = 0) -> None:
        super().__init__(("line %d: %s" % (line_no, message)) if line_no else message)
        self.line_no = line_no


@dataclass(frozen=True)
class ReplayCase:
    case_id: str
    dimension: str
    probe: str
    expected: Tuple[str, ...]
    reply: str
    label: str


def _memory_recall_label(case: ReplayCase) -> str:
    label, _confidence = LexicalRecallJudge().judge(case.probe, case.expected, case.reply)
    return label


# A new dimension means adding its existing port here, never a threshold
# invented inside this module.
PORTS: Dict[str, Callable[[ReplayCase], str]] = {"memory_recall": _memory_recall_label}


def parse_case(raw: Any, *, line_no: int = 0) -> ReplayCase:
    """Validate one decoded JSONL record."""

    if not isinstance(raw, dict):
        raise ReplayError("record must be a JSON object", line_no)
    for key in ("id", "dimension", "probe", "reply", "label"):
        if not isinstance(raw.get(key), str):
            raise ReplayError("%s must be a string" % key, line_no)
    case_id, dimension = raw["id"].strip(), raw["dimension"].strip()
    if not case_id:
        raise ReplayError("id must be a non-empty string", line_no)
    if dimension not in PORTS:
        raise ReplayError(
            "unsupported dimension %r (wired: %s)" % (dimension, ", ".join(sorted(PORTS))),
            line_no,
        )
    expected = raw.get("expected")
    if not isinstance(expected, list) or not all(isinstance(fact, str) for fact in expected):
        raise ReplayError("expected must be a list of strings", line_no)
    label = raw["label"].strip()
    if not label:
        raise ReplayError("label must be a non-empty string", line_no)
    return ReplayCase(
        case_id=case_id,
        dimension=dimension,
        probe=raw["probe"],
        expected=tuple(expected),
        reply=raw["reply"],
        label=label,
    )


def load_cases(path: str) -> List[ReplayCase]:
    """Read a JSONL fixture; blank lines are skipped, an empty file is an error."""

    try:
        with open(path, encoding="utf-8") as handle:
            lines = handle.read().splitlines()
    except OSError as exc:
        raise ReplayError("cannot read %s: %s" % (path, exc.strerror or exc)) from None
    cases: List[ReplayCase] = []
    for index, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            raw = json.loads(line)
        except ValueError as exc:
            raise ReplayError("record is not valid JSON: %s" % exc, index) from None
        cases.append(parse_case(raw, line_no=index))
    if not cases:
        raise ReplayError("no cases in %s" % path)
    return cases


def _record(case: ReplayCase) -> Dict[str, Any]:
    label = PORTS[case.dimension](case)
    return {
        "id": case.case_id,
        "dimension": case.dimension,
        "expected": case.label,
        "judge": label,
        "match": label == case.label,
    }


def summarize(records: Sequence[Dict[str, Any]]) -> Dict[str, int]:
    matched = sum(1 for record in records if record["match"])
    return {"cases": len(records), "matched": matched, "mismatched": len(records) - matched}


def _dumps(payload: Dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(", ", ": "))


def replay_fixtures(path: str, *, strict: bool = False, out=None, err=None) -> int:
    """Run ``path`` and return the exit code; prints to ``out``/``err``."""

    out = out if out is not None else sys.stdout
    err = err if err is not None else sys.stderr
    try:
        cases = load_cases(path)
    except ReplayError as exc:  # a broken fixture is never a pass
        print("replay: %s" % exc, file=err)
        return EXIT_MALFORMED
    records = [_record(case) for case in cases]
    for record in records:
        print(_dumps(record), file=out)
    summary = summarize(records)
    print(_dumps(summary), file=out)
    if strict and summary["mismatched"]:
        return EXIT_MISMATCH
    return EXIT_OK

