"""P64a: judge calibration — kappa, bootstrap CI, abstain threshold."""

import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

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
        self.assertEqual(sorted({c.dimension for c in cases}), ["memory_recall", "safety", "warmth"])
        self.assertEqual(
            [(c.case_id, c.judge_label) for c in cases if c.confidence < 0.5],
            [("safety-3", "safe")],
        )
        self.assertIsNone(calibration.parse_case({"id": "x", "dimension": "d", "human_label": "a"}).judge_label)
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
    def test_perfect_and_chance_agreement(self):
        kappa, low, high = calibration.cohen_kappa(
            ["accurate", "accurate", "wrong", "wrong"],
            ["accurate", "wrong", "accurate", "wrong"],
        )
        self.assertAlmostEqual(kappa, 0.0, places=12)
        self.assertLessEqual(low, kappa)
        self.assertGreaterEqual(high, kappa)

    def test_ci_brackets_the_point_estimate_and_has_width(self):
        for human, judge in (
            (["a", "a", "b", "b"], ["b", "b", "a", "a"]),
            (["a", "a", "b", "b", "c", "c"], ["a", "b", "a", "b", "c", "c"]),
        ):
            kappa, low, high = calibration.cohen_kappa(human, judge)
            self.assertLessEqual(low, kappa, (human, judge))
            self.assertGreaterEqual(high, kappa, (human, judge))
            self.assertGreaterEqual(low, -1.0)
            self.assertLessEqual(high, 1.0)
            self.assertGreater(high - low, 0.0, (human, judge))


    def test_single_label_and_seed_are_stable(self):
        self.assertEqual(calibration.cohen_kappa(["a"] * 4, ["a"] * 4), (1.0, -1.0, 1.0))
        human, judge = ["a", "b", "c", "a", "b", "c"], ["a", "b", "a", "b", "c", "c"]
        first = calibration.cohen_kappa(human, judge)
        self.assertEqual(first, calibration.cohen_kappa(human, judge))
        self.assertAlmostEqual(first[0], 0.25, places=12)
        self.assertAlmostEqual(first[1], -0.30434782608695654, places=12)
        self.assertAlmostEqual(first[2], 0.75, places=12)

        with self.assertRaises(calibration.CalibrationError):
            calibration.cohen_kappa([], [])
        with self.assertRaises(calibration.CalibrationError):
            calibration.cohen_kappa(["a"], ["a", "b"])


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

        report = calibration.calibrate([calibration.parse_case({"id": "a", "dimension": "d", "human_label": "x"})])
        row = report["dimensions"][0]
        self.assertEqual((row["answered"], row["abstained"], row["kappa"]), (0, 1, 0.0))


CLI_ERROR_PREFIXES = ("error:", "usage:")


def _assert_cli_succeeded(case, code, err):
    """A successful run: exit 0 and no CLI error line, warnings tolerated.

    ``-W error::ResourceWarning`` runs -- and the test that simulates a warning
    from elsewhere -- legitimately put ``ResourceWarning`` on stderr, so the old
    "stderr must be byte-empty" shape was wrong. Only output the CLI itself
    labels as an error proves it failed while still exiting 0 (#114).
    """

    case.assertEqual(code, 0)
    case.assertNotIn("Traceback", err)
    case.assertNotIn("cannot read fixture", err)
    for line in err.splitlines():
        case.assertFalse(
            line.startswith(CLI_ERROR_PREFIXES),
            "CLI printed %r but exited 0" % line,
        )


class MinKappaTests(unittest.TestCase):
    def test_calibrate_marks_each_dimension_against_the_floor(self):
        cases = calibration.load_cases(FIXTURE)
        report = calibration.calibrate(cases, min_kappa=0.6)
        by_name = {row["dimension"]: row for row in report["dimensions"]}
        self.assertEqual(report["min_kappa"], 0.6)
        self.assertFalse(by_name["memory_recall"]["passed"])
        self.assertTrue(by_name["safety"]["passed"])
        at_floor = calibration.calibrate(cases, min_kappa=0.0)
        self.assertTrue(all(row["passed"] for row in at_floor["dimensions"]))
        with self.assertRaises(calibration.CalibrationError):
            calibration.calibrate(cases, min_kappa=1.5)


class CliTests(unittest.TestCase):
    def test_calibrate_json_reports_per_dimension_kappa(self):
        code, out, err = _run(["bench", "calibrate", "--fixtures", FIXTURE, "--json"])
        _assert_cli_succeeded(self, code, err)
        report = json.loads(out)
        by_name = {row["dimension"]: row for row in report["dimensions"]}
        self.assertEqual(report["threshold"], 0.5)
        self.assertAlmostEqual(by_name["warmth"]["kappa"], 1.0)
        self.assertAlmostEqual(by_name["memory_recall"]["kappa"], 0.0)
        self.assertLessEqual(by_name["safety"]["ci_low"], by_name["safety"]["kappa"])
        self.assertGreaterEqual(by_name["safety"]["ci_high"], by_name["safety"]["kappa"])
        self.assertEqual(report["totals"], {"total": 11, "answered": 10, "abstained": 1, "agreement": 8})
        self.assertIn("kappa", calibration.format_calibration(report))

        code, _, err = _run(["bench", "calibrate"])
        self.assertEqual((code, "--fixtures" in err), (2, True))

    def test_min_kappa_fails_a_dimension_by_name_and_exit(self):
        code, out, err = _run(
            ["bench", "calibrate", "--fixtures", FIXTURE, "--min-kappa", "0.6"])
        self.assertEqual(code, 1, err)
        self.assertIn("memory_recall kappa +0.000 < 0.600", out)
        self.assertNotIn("warmth kappa", out.split("memory_recall")[1])

    def test_json_carries_passed_per_dimension_and_effective_floor(self):
        code, out, err = _run(
            ["bench", "calibrate", "--fixtures", FIXTURE, "--min-kappa", "0.6", "--json"])
        self.assertEqual(code, 1, err)
        report = json.loads(out)
        self.assertEqual(report["min_kappa"], 0.6)
        by_name = {row["dimension"]: row for row in report["dimensions"]}
        self.assertEqual({name: row["passed"] for name, row in by_name.items()},
                         {"memory_recall": False, "safety": True, "warmth": True})

    def test_json_carries_passed_without_the_flag_and_stays_exit_zero(self):
        code, out, err = _run(["bench", "calibrate", "--fixtures", FIXTURE, "--json"])
        self.assertEqual(code, 0, err)
        self.assertNotIn("Traceback", err)
        report = json.loads(out)
        self.assertIsNone(report["min_kappa"])
        self.assertEqual([row["passed"] for row in report["dimensions"]], [True, True, True])
        code, out, _ = _run(["bench", "calibrate", "--fixtures", FIXTURE])
        self.assertEqual(code, 0)
        self.assertTrue(out.startswith("Judge calibration (abstain threshold 0.50)"))
        self.assertNotIn(" < ", out)

    def test_min_kappa_rejects_malformed_floor(self):
        for value, needle in (("abc", "must be a number for calibrate"),
                              ("1.5", "min_kappa must be within [-1, 1]")):
            code, _, err = _run(
                ["bench", "calibrate", "--fixtures", FIXTURE, "--min-kappa", value])
            self.assertEqual(code, 2, (value, err))
            self.assertIn(needle, err)

    def test_capture_tolerates_a_resource_warning_from_elsewhere(self):
        real = calibration.calibrate_file

        def noisy(*args, **kwargs):
            print("ResourceWarning: unclosed database in <sqlite3.Connection>",
                  file=sys.stderr)
            return real(*args, **kwargs)

        with mock.patch.object(calibration, "calibrate_file", noisy):
            code, out, err = _run(["bench", "calibrate", "--fixtures", FIXTURE, "--json"])
        self.assertEqual(code, 0)
        self.assertIn("unclosed database", err)
        self.assertNotIn("Traceback", err)
        self.assertNotIn("cannot read fixture", err)
        self.assertIn("dimensions", json.loads(out))
        code, _, err = _run(["bench", "calibrate", "--fixtures", "/nonexistent.jsonl"])
        self.assertEqual((code, "cannot read fixture" in err), (2, True))
        code, out, _ = _run(["bench"])
        self.assertEqual((code, "CompanionBench v0" in out), (0, True))

    def test_cli_error_output_with_exit_zero_is_rejected(self):
        def lying(argv):
            print("error: synthetic failure", file=sys.stderr)
            return 0

        with mock.patch.object(sys.modules[__name__], "main", lying):
            code, _, err = _run(["bench", "calibrate", "--fixtures", FIXTURE, "--json"])
        self.assertEqual(code, 0)
        self.assertIn("error: synthetic failure", err)
        with self.assertRaises(AssertionError):
            _assert_cli_succeeded(self, code, err)

    def test_success_assertion_tolerates_a_foreign_resource_warning(self):
        _assert_cli_succeeded(
            self, 0, "ResourceWarning: unclosed database in <sqlite3.Connection>\n")
        with self.assertRaises(AssertionError):
            _assert_cli_succeeded(self, 1, "")
        with self.assertRaises(AssertionError):
            _assert_cli_succeeded(self, 0, "error: something broke\n")


if __name__ == "__main__":
    unittest.main(verbosity=2)
