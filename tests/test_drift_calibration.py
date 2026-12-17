import math
import unittest

from lares.drift_calibration import (
    CalibrationError,
    best_threshold,
    calibration_report,
    normalise_label,
    score_distribution,
)

ROWS = [
    {"id": "t1", "label": "drift", "alarm": True, "score": 0.8},
    {"id": "t2", "label": "drift", "alarm": False, "score": 0.6},
    {"id": "t3", "label": "stable", "alarm": False, "score": 0.2},
    {"id": "t4", "label": "stable", "alarm": True, "score": 0.4},
]


class DriftCalibrationTests(unittest.TestCase):
    def test_labels_accept_documented_forms_and_reject_others(self):
        for raw in (True, 1, "drift", " Positive ", "Y"):
            self.assertTrue(normalise_label(raw))
        for raw in (False, 0, "stable", "baseline", "no", "N"):
            self.assertFalse(normalise_label(raw))
        for raw in (None, 2, 1.0, "unknown", ""):
            with self.subTest(raw=raw), self.assertRaises(CalibrationError):
                normalise_label(raw)

    def test_report_confusion_metrics_and_correlation_from_alarms(self):
        report = calibration_report(ROWS)
        self.assertEqual(
            report["confusion"], {"tp": 1, "tn": 1, "fp": 1, "fn": 1})
        self.assertEqual(
            (report["n"], report["positives"], report["negatives"]), (4, 2, 2))
        for name in ("precision", "recall", "f1", "specificity",
                     "false_positive_rate", "false_negative_rate", "accuracy"):
            self.assertAlmostEqual(report[name], 0.5, places=4)
        self.assertNotIn("threshold", report)
        self.assertAlmostEqual(report["pearson"], 0.4 / math.sqrt(0.2), places=5)
        self.assertEqual(report["distribution"]["drift"]["median"], 0.7)
        self.assertEqual(report["distribution"]["stable"]["median"], 0.3)
        self.assertEqual(report["distribution"]["drift"]["count"], 2)

    def test_perfect_alarm_and_threshold_evaluation(self):
        perfect = [
            {"id": "a", "label": 1, "alarm": True, "score": 0.9},
            {"id": "b", "label": "drift", "alarm": True, "score": 0.8},
            {"id": "c", "label": 0, "alarm": False, "score": 0.2},
            {"id": "d", "label": "stable", "alarm": False, "score": 0.1},
        ]
        report = calibration_report(perfect)
        for name in ("precision", "recall", "f1", "specificity", "accuracy"):
            self.assertEqual(report[name], 1.0)
        self.assertEqual(report["false_positive_rate"], 0.0)
        self.assertGreater(report["pearson"], 0.98)
        at_half = calibration_report(perfect, threshold=0.5)
        self.assertEqual(at_half["threshold"], 0.5)
        self.assertEqual(at_half["confusion"],
                         {"tp": 2, "tn": 2, "fp": 0, "fn": 0})
        mixed = calibration_report(ROWS, threshold=0.7)
        self.assertEqual(mixed["confusion"],
                         {"tp": 1, "tn": 2, "fp": 0, "fn": 1})
        self.assertEqual(mixed["precision"], 1.0)
        self.assertEqual(mixed["recall"], 0.5)
        self.assertEqual(mixed["accuracy"], 0.75)

    def test_undefined_rates_and_correlation_are_none_not_zero(self):
        stable_only = [
            {"id": "s1", "label": 0, "alarm": False, "score": 0.5},
            {"id": "s2", "label": "stable", "alarm": False, "score": 0.5},
        ]
        report = calibration_report(stable_only)
        self.assertIsNone(report["precision"])
        self.assertIsNone(report["recall"])
        self.assertIsNone(report["f1"])
        self.assertIsNone(report["false_negative_rate"])
        self.assertIsNone(report["pearson"])
        self.assertEqual(report["specificity"], 1.0)
        self.assertIsNone(report["distribution"]["drift"])

    def test_report_without_scores_leaves_score_fields_none(self):
        report = calibration_report([
            {"id": "x", "label": "drift", "alarm": True},
            {"id": "y", "label": "stable", "alarm": False},
        ])
        self.assertIsNone(report["pearson"])
        self.assertIsNone(report["distribution"])
        with self.assertRaises(CalibrationError):
            score_distribution([
                {"id": "x", "label": "drift", "alarm": True}])
        # Threshold reports on alarm-only rows fail rather than defaulting.
        with self.assertRaises(CalibrationError):
            calibration_report([
                {"id": "x", "label": "drift", "alarm": True}], threshold=0.5)

    def test_best_threshold_maximizes_f1_and_honours_recall_floor(self):
        chosen = best_threshold(ROWS)
        self.assertEqual(chosen["threshold"], 0.6)
        self.assertEqual(chosen["f1"], 1.0)
        self.assertEqual(chosen["confusion"],
                         {"tp": 2, "tn": 2, "fp": 0, "fn": 0})
        self.assertEqual(best_threshold(ROWS, target_recall=1.0)["threshold"],
                         0.6)
        tie_rows = [
            {"id": "a", "label": "drift", "score": 0.9},
            {"id": "b", "label": "stable", "score": 0.9},
        ]
        chosen = best_threshold(tie_rows)
        self.assertEqual(chosen["threshold"], 0.9)
        self.assertAlmostEqual(chosen["f1"], 2 / 3, places=4)
        all_stable = [{"id": "s", "label": "stable", "score": 0.1}]
        self.assertIsNone(best_threshold(all_stable))
        for bad in (-0.1, 1.1, math.nan, True, "0.5"):
            with self.subTest(target_recall=bad), self.assertRaises(
                CalibrationError
            ):
                best_threshold(ROWS, target_recall=bad)
        with self.assertRaises(CalibrationError):
            best_threshold([
                {"id": "x", "label": "drift", "alarm": True}])

    def test_recall_floor_and_ranking_use_exact_counts_not_rounded_metrics(self):
        rows = [
            {"id": "d1", "label": "drift", "score": 0.9},
            {"id": "d2", "label": "drift", "score": 0.8},
            {"id": "d3", "label": "drift", "score": 0.7},
            {"id": "s1", "label": "stable", "score": 0.85},
            {"id": "s2", "label": "stable", "score": 0.75},
            {"id": "s3", "label": "stable", "score": 0.74},
            {"id": "s4", "label": "stable", "score": 0.72},
            {"id": "s5", "label": "stable", "score": 0.71},
            {"id": "s6", "label": "stable", "score": 0.69},
            {"id": "s7", "label": "stable", "score": 0.68},
        ]
        chosen = best_threshold(rows, target_recall=0.6667)
        self.assertIsNotNone(chosen)
        assert chosen is not None
        self.assertNotEqual(chosen["threshold"], 0.8)
        self.assertEqual(chosen["threshold"], 0.7)
        c = chosen["confusion"]
        self.assertGreaterEqual(c["tp"] / (c["tp"] + c["fn"]), 0.6667)
        # The 0.8 cutoff has exact recall 2/3 < 0.6667 even though the
        # four-decimal display value of that cutoff is 0.6667.
        exact = best_threshold(rows, target_recall=1.0)
        self.assertIsNotNone(exact)
        assert exact is not None
        self.assertEqual(exact["threshold"], 0.7)

    def test_best_threshold_tie_break_prefers_recall_then_higher_threshold(self):
        rows = [
            {"id": "d1", "label": "drift", "score": 0.9},
            {"id": "d2", "label": "drift", "score": 0.5},
            {"id": "s1", "label": "stable", "score": 0.6},
            {"id": "s2", "label": "stable", "score": 0.5},
        ]
        chosen = best_threshold(rows)
        assert chosen is not None
        # Threshold 0.9 gives tp=1, fp=0, fn=1; threshold 0.5 gives
        # tp=2, fp=2, fn=0. Both have exact F1 2/3, so higher recall wins.
        self.assertEqual(chosen["threshold"], 0.5)
        self.assertEqual(chosen["confusion"],
                         {"tp": 2, "tn": 0, "fp": 2, "fn": 0})
        self.assertEqual(chosen["recall"], 1.0)
        same = [
            {"id": "a", "label": "drift", "score": 0.9},
            {"id": "b", "label": "stable", "score": 0.9},
        ]
        chosen_same = best_threshold(same)
        assert chosen_same is not None
        self.assertEqual(chosen_same["threshold"], 0.9)

    def test_malformed_rows_fail_loudly(self):
        bad_rows = (
            "not rows",
            [],
            ["row"],
            [{"label": "drift", "alarm": True}],
            [{"id": " ", "label": "drift", "alarm": True}],
            [{"id": "a", "label": "maybe", "alarm": True}],
            [{"id": "a", "label": "drift", "alarm": "yes"}],
            [{"id": "a", "label": "drift", "alarm": True, "score": True}],
            [{"id": "a", "label": "drift", "alarm": True, "score": "0.5"}],
            [{"id": "a", "label": "drift", "alarm": True, "score": math.nan}],
            [{"id": "a", "label": "drift", "alarm": True},
             {"id": "a", "label": "stable", "alarm": False}],
            [{"id": "a", "label": "drift"}],
        )
        for rows in bad_rows:
            with self.subTest(rows=rows), self.assertRaises(CalibrationError):
                calibration_report(rows)
        for bad in (math.nan, True, "0.5"):
            with self.subTest(threshold=bad), self.assertRaises(
                CalibrationError
            ):
                calibration_report(ROWS, threshold=bad)
        with self.assertRaises(CalibrationError):
            calibration_report([
                {"id": "a", "label": "drift", "alarm": True, "score": 0.9},
                {"id": "b", "label": "stable", "alarm": False},
            ], threshold=0.5)


if __name__ == "__main__":
    unittest.main()
