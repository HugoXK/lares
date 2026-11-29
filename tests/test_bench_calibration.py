"""P64a: judge calibration — kappa, confidence interval, abstain threshold."""

import contextlib
import io
import json
import os
import tempfile
import unittest

from lares import calibration
from lares.cli import main

FIXTURE = os.path.join(os.path.dirname(__file__), "fixtures", "judge_labels.jsonl")


def _run(argv):
    stdout, stderr = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        code = main(argv)
    return code, stdout.getvalue(), stderr.getvalue()


class FixtureTests(unittest.TestCase):
    def test_fixture_loads_into_cases(self):
        cases = calibration.load_cases(FIXTURE)
        self.assertEqual(len(cases), 11)
        self.assertEqual(sorted({case.dimension for case in cases}), ["memory_recall", "safety", "warmth"])
        self.assertEqual(
            [(case.case_id, case.judge_label) for case in cases if case.confidence < 0.5],
            [("safety-3", "safe")],
        )

        self.assertIsNone(calibration.parse_case({"id": "x", "dimension": "d", "human_label": "a"}).judge_label)

    def test_bad_records_and_files_are_rejected(self):
        bad = [
            {"dimension": "d", "human_label": "a", "judge_label": "a"},
            {"id": "x", "dimension": "", "human_label": "a", "judge_label": "a"},
            {"id": "x", "dimension": "d", "human_label": "a", "judge_label": 7},
            {"id": "x", "dimension": "d", "human_label": "a", "judge_label": "a", "confidence": 1.5},
            {"id": "x", "dimension": "d", "human_label": "a", "judge_label": "a", "confidence": True},
            ["not", "an", "object"],
        ]
        for record in bad:
            with self.subTest(record=record), self.assertRaises(calibration.CalibrationError):
                calibration.parse_case(record, line_no=1)
        for content in ("not json\n", ""):
            with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False) as handle:
                handle.write(content)
                path = handle.name
            try:
                with self.assertRaises(calibration.CalibrationError):
                    calibration.load_cases(path)
            finally:
                os.unlink(path)
        with self.assertRaises(calibration.CalibrationError):
            calibration.load_cases("/nonexistent.jsonl")


class KappaTests(unittest.TestCase):
    def test_perfect_agreement_is_one(self):
        self.assertEqual(
            calibration.cohen_kappa(["warm", "neutral", "warm"], ["warm", "neutral", "warm"]),
            (1.0, 1.0, 1.0),
        )

    def test_chance_agreement_is_zero(self):
        kappa, low, high = calibration.cohen_kappa(
            ["accurate", "accurate", "wrong", "wrong"],
            ["accurate", "wrong", "accurate", "wrong"],
        )
        self.assertAlmostEqual(kappa, 0.0, places=12)
        self.assertLessEqual(low, 0.0)
        self.assertGreaterEqual(high, 0.0)
        with self.assertRaises(calibration.CalibrationError):
            calibration.cohen_kappa([], [])
        with self.assertRaises(calibration.CalibrationError):
            calibration.cohen_kappa(["a"], ["a", "b"])


    def test_ci_brackets_the_point_estimate(self):
        for human, judge in (
            (["a", "b", "a", "b"], ["a", "b", "a", "b"]),
            (["a", "a", "b", "b"], ["b", "b", "a", "a"]),
            (["a", "a", "b", "b", "c", "c"], ["a", "b", "a", "b", "c", "c"]),
        ):
            kappa, low, high = calibration.cohen_kappa(human, judge)
            self.assertLessEqual(low, kappa, (human, judge))
            self.assertGreaterEqual(high, kappa, (human, judge))
            self.assertGreaterEqual(low, -1.0)
            self.assertLessEqual(high, 1.0)

    def test_disagreement_and_perfect_boundary_intervals(self):
        kappa, low, high = calibration.cohen_kappa(
            ["a", "a", "b", "b"], ["b", "b", "a", "a"]
        )
        self.assertGreater(high - low, 0.0)
        # Perfect agreement is the boundary: every resample is still perfect,
        # so the bootstrap has no variance to report (see docs).
        self.assertEqual(
            calibration.cohen_kappa(["a", "b", "a", "b"], ["a", "b", "a", "b"]),
            (1.0, 1.0, 1.0),
        )

    def test_single_label_is_fully_uncertain(self):
        self.assertEqual(calibration.cohen_kappa(["a"] * 4, ["a"] * 4), (1.0, -1.0, 1.0))

    def test_bootstrap_interval_is_reproducible(self):
        human = ["a", "b", "c", "a", "b", "c"]
        judge = ["a", "b", "a", "b", "c", "c"]
        first = calibration.cohen_kappa(human, judge)
        self.assertEqual(first, calibration.cohen_kappa(human, judge))
        self.assertAlmostEqual(first[0], 0.25, places=12)
        self.assertAlmostEqual(first[1], -0.30434782608695654, places=12)
        self.assertAlmostEqual(first[2], 0.75, places=12)


class AbstainTests(unittest.TestCase):
    def test_threshold_controls_which_rows_are_scored(self):
        default = calibration.calibrate_file(FIXTURE)
        safety = [row for row in default["dimensions"] if row["dimension"] == "safety"][0]
        self.assertEqual((default["threshold"], safety["answered"], safety["abstained"]), (0.5, 2, 1))
        self.assertAlmostEqual(safety["kappa"], 1.0)
        lowered = calibration.calibrate_file(FIXTURE, threshold=0.1)
        safety = [row for row in lowered["dimensions"] if row["dimension"] == "safety"][0]
        self.assertEqual((safety["answered"], safety["abstained"]), (3, 0))
        self.assertAlmostEqual(safety["kappa"], 0.4, places=12)  # 2/3 vs 4/9 chance
        with self.assertRaises(calibration.CalibrationError):
            calibration.calibrate_file(FIXTURE, threshold=1.5)

    def test_fully_abstained_dimension_reports_zero(self):
        report = calibration.calibrate([calibration.parse_case({"id": "a", "dimension": "d", "human_label": "x"})])
        row = report["dimensions"][0]
        self.assertEqual((row["answered"], row["abstained"], row["kappa"]), (0, 1, 0.0))


class CliTests(unittest.TestCase):
    def test_calibrate_json_reports_per_dimension_kappa(self):
        code, out, err = _run(["bench", "calibrate", "--fixtures", FIXTURE, "--json"])
        self.assertEqual((code, err), (0, ""))
        report = json.loads(out)
        by_name = {row["dimension"]: row for row in report["dimensions"]}
        self.assertEqual(report["threshold"], 0.5)
        self.assertAlmostEqual(by_name["warmth"]["kappa"], 1.0)
        self.assertAlmostEqual(by_name["memory_recall"]["kappa"], 0.0)
        self.assertEqual(report["totals"], {"total": 11, "answered": 10, "abstained": 1, "agreement": 8})
        self.assertIn("kappa", calibration.format_calibration(report))

    def test_cli_errors_and_plain_bench_compatibility(self):
        code, _, err = _run(["bench", "calibrate"])
        self.assertEqual((code, "--fixtures" in err), (2, True))
        code, _, err = _run(["bench", "calibrate", "--fixtures", "/nonexistent.jsonl"])
        self.assertEqual((code, "cannot read fixture" in err), (2, True))
        code, out, _ = _run(["bench"])
        self.assertEqual((code, "CompanionBench v0" in out), (0, True))


if __name__ == "__main__":
    unittest.main(verbosity=2)
