"""21a-2: the memory suite is the fifth gated suite behind `make bench-gate`.

The gate is only a gate if a memory regression can red it. These tests bind the
fifth suite to the same comparison the other four go through: the pinned
baseline carries its score, `bench gate` prints its row next to the untouched
four, a failing case exits non-zero naming `memory`, and the report repeats its
own `content_hash` because it reads no wall clock and no random source.
"""

import contextlib
import io
import json
import os
import tempfile
import unittest
from unittest import mock

from lares import eval_registry, memorybench
from lares import report as bench_report
from lares.cli import main

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

#: The four rows the gate prints at base, byte for byte. Adding a suite must
#: not move, reorder or reword any of them.
FOUR_ROWS = (
    "adversarial    PASS measured=1.000 baseline=1.000 threshold=1.000 delta=+0.000",
    "companionbench PASS measured=1.000 baseline=1.000 threshold=1.000 delta=+0.000",
    "long-horizon   PASS measured=1.000 baseline=1.000 threshold=1.000 delta=+0.000",
    "multilingual   PASS measured=1.000 baseline=1.000 threshold=1.000 delta=+0.000",
)


def _read(*parts):
    with open(os.path.join(ROOT, *parts), "r", encoding="utf-8") as handle:
        return json.load(handle)


def _run(argv):
    stdout, stderr = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        code = main(argv)
    return code, stdout.getvalue(), stderr.getvalue()


def _pinned_thresholds():
    limits = _read("benchmarks", "thresholds.json")
    return ",".join("%s=%s" % (name, value) for name, value in sorted(limits.items()))


def _gate(extra=()):
    return _run([
        "bench", "gate",
        "--baseline", os.path.join(ROOT, "benchmarks", "pinned-baseline.json"),
        "--threshold", _pinned_thresholds(),
    ] + list(extra))


def _row(out, category):
    for line in out.splitlines():
        if line.split() and line.split()[0] == category:
            return line
    return None


def _write(payload):
    handle = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8")
    with handle:
        json.dump(payload, handle)
    return handle.name


class WiringTests(unittest.TestCase):
    def test_run_all_benchmarks_carries_the_memory_suite(self):
        report = bench_report.run_all_benchmarks()
        self.assertIn("memory", report["results"])
        memory = report["results"]["memory"]
        self.assertEqual(memory["suite"], "memory")
        self.assertIs(memory["passed"], True)
        self.assertEqual(memory["seed"], bench_report.MEMORY_GATE_SEED)
        self.assertEqual(memory["sessions"], 4)
        # The world is built from the fixed seed, so the turn count is pinned
        # by that seed (46 turns at seed 20261206) rather than by a clock.
        self.assertEqual(memory["turns"], 46)
        # The block self-describes what the gate measured (#24 amendment 2):
        # the check count, and the per-case flags `_suite_score` turns into a
        # ratio.
        self.assertEqual(memory["checks"], 58)
        self.assertEqual(len(memory["cases"]), memory["checks"])
        self.assertEqual(
            {case["category"] for case in memory["cases"]},
            {"single_hop", "abstention"},
        )
        for case in memory["cases"]:
            self.assertIsInstance(case["id"], str)
            self.assertIsInstance(case["passed"], bool)
        checks = (len(memory["categories"]["single_hop"]["cases"])
                  + len(memory["categories"]["abstention"]["cases"]))
        self.assertEqual(checks, memory["checks"])

    def test_the_gate_seed_is_a_fixed_input_a_cli_flag_cannot_drift(self):
        # The gate must measure one world on every machine and every run, so the
        # seed is a module constant; the bench-wide --seed flag (the memory
        # suite's own world) must not move the gated comparison.
        self.assertIsInstance(bench_report.MEMORY_GATE_SEED, int)
        code, out, _ = _gate(extra=["--seed", "7"])
        self.assertEqual(code, 0)
        self.assertEqual(_row(out, "memory"), _row(_gate()[1], "memory"))

    def test_two_runs_share_the_report_content_hash(self):
        # Determinism is the repository's own hash, not a digest of a dumped
        # file: the same code and seed must rebuild the same report (#24
        # amendment 2). ``bench all`` zeroes the latency block, so a wall clock
        # on the memory path would also show up as a changed hash.
        first = bench_report.run_all_benchmarks()
        second = bench_report.run_all_benchmarks()
        self.assertEqual(first["content_hash"], second["content_hash"])
        self.assertEqual(first["results"]["memory"], second["results"]["memory"])
        self.assertEqual(first["latency"]["wall_ms"], 0.0)

    def test_the_memory_score_is_a_case_ratio_not_the_aggregate_flag(self):
        report = bench_report.run_all_benchmarks()
        memory = report["results"]["memory"]
        self.assertIs(memory["passed"], True)
        self.assertEqual(bench_report.category_scores(report)["memory"], 1.0)
        memory["cases"][0]["passed"] = False
        # A suite that published only its ``passed`` flag would still score 1.0;
        # the case list is what makes the gate measure the run.
        self.assertAlmostEqual(
            bench_report.category_scores(report)["memory"], 57 / 58
        )


class GateOutputTests(unittest.TestCase):
    def test_the_memory_row_is_a_fifth_suite_and_the_four_do_not_move(self):
        code, out, err = _gate()
        self.assertEqual((code, err), (0, ""), out + err)
        for row in FOUR_ROWS:
            self.assertIn(row, out)
        memory = _row(out, "memory")
        self.assertIsNotNone(memory, out)
        self.assertIn("PASS", memory)
        self.assertIn("measured=1.000", memory)
        self.assertIn("baseline=1.000", memory)
        self.assertIn("threshold=1.000", memory)
        self.assertEqual(len(out.strip().splitlines()), 6, out)
        self.assertTrue(out.rstrip().endswith("regression: none"), out)

    def test_json_output_carries_the_memory_category(self):
        code, out, _ = _gate(extra=["--json"])
        self.assertEqual(code, 0)
        payload = json.loads(out)
        categories = {row["category"]: row for row in payload["categories"]}
        self.assertIn("memory", categories)
        self.assertEqual(categories["memory"]["measured"], 1.0)
        self.assertTrue(categories["memory"]["passed"])
        for name in ("adversarial", "companionbench", "long-horizon", "multilingual"):
            self.assertTrue(categories[name]["passed"], name)

    def test_the_envelope_gains_only_the_results_line(self):
        # ``bench all`` names the fifth suite on the ``results:`` summary line;
        # the four per-suite PASS/FAIL lines stay byte-identical (#24).
        report = bench_report.run_all_benchmarks()
        text = bench_report.format_report_envelope(report)
        self.assertIn(
            "results: adversarial, companionbench, long-horizon, memory, multilingual",
            text,
        )
        self.assertNotIn("memory: PASS", text)
        for line in (
            "companionbench: PASS",
            "adversarial: PASS (10 cases)",
            "multilingual: PASS",
            "long-horizon: PASS",
        ):
            self.assertIn(line, text)


class SeededRegressionTests(unittest.TestCase):
    def _failing_suite(self):
        report = memorybench.run_memory_suite(seed=bench_report.MEMORY_GATE_SEED)
        failing = json.loads(json.dumps(report))
        # Leave the aggregate flag ``True``: a gate that only reads it would
        # stay green over a red case, which is the defect this pins.
        failing["categories"]["single_hop"]["cases"][0]["passed"] = False
        return failing

    def test_a_failing_case_reds_the_gate_and_names_the_category(self):
        failing = self._failing_suite()
        with mock.patch.object(
            memorybench, "run_memory_suite", lambda *args, **kwargs: failing
        ):
            code, out, err = _gate()
        self.assertEqual(code, 1, out + err)
        memory = _row(out, "memory")
        self.assertIsNotNone(memory, out)
        self.assertIn("FAIL", memory)
        self.assertIn("measured=0.983", memory)  # 57 of 58 cases
        self.assertIn("regression: memory", out)
        for row in FOUR_ROWS:
            self.assertIn(row, out)

    def test_a_baseline_without_the_memory_row_is_refused_by_name(self):
        # A pinned baseline that predates the fifth suite is a data error, not a
        # silent skip: the gate must name the missing category and fail.
        baseline = bench_report.build_report({
            "companionbench": {"passed": True},
            "adversarial": {"passed": True, "cases": [{"passed": True}]},
            "multilingual": {"passed": True, "languages": {"en": {"passed": True}}},
            "long-horizon": {"passed": True},
        })
        path = _write(baseline)
        try:
            code, out, _ = _run([
                "bench", "gate", "--baseline", path,
                "--threshold", _pinned_thresholds(),
            ])
        finally:
            os.unlink(path)
        self.assertEqual(code, 1, out)
        self.assertIn("baseline lacks category 'memory'", out)
        self.assertIn("regenerate the pinned baseline", out)


class ArtifactTests(unittest.TestCase):
    def test_thresholds_and_the_pinned_baseline_declare_the_fifth_suite(self):
        thresholds = _read("benchmarks", "thresholds.json")
        self.assertIn("memory", thresholds)
        self.assertEqual(thresholds["memory"], 1.0)
        baseline = _read("benchmarks", "pinned-baseline.json")
        self.assertEqual(bench_report.verify_report(baseline), [])
        scores = bench_report.category_scores(baseline)
        self.assertEqual(
            sorted(scores),
            ["adversarial", "companionbench", "long-horizon", "memory", "multilingual"],
        )
        self.assertEqual(scores["memory"], 1.0)
        memory = baseline["results"]["memory"]
        self.assertEqual(memory["seed"], bench_report.MEMORY_GATE_SEED)
        self.assertEqual(memory["checks"], 58)
        self.assertEqual(len(memory["cases"]), 58)
        self.assertIs(memory["passed"], True)
        for name in ("adversarial", "companionbench", "long-horizon", "multilingual"):
            self.assertEqual(scores[name], 1.0, name)

    def test_the_registry_lists_the_memory_suite(self):
        entries = {entry["suite"]: entry for entry in eval_registry.build_registry()}
        self.assertIn("memory", entries)
        self.assertEqual(entries["memory"]["threshold"], 1.0)
        self.assertEqual(entries["memory"]["last_value"], 1.0)
        self.assertEqual(entries["memory"]["metric"], "case_pass_rate")
        self.assertEqual(
            eval_registry.fixture_path("memory"), "lares/memorybench.py"
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
