import copy
import math
import unittest

from lares.experiment_report import (
    EXPERIMENT_REPORT_VERSION,
    ExperimentReportError,
    experiment_report,
)
from lares.experiments import assignment_record, parse_experiment

PAYLOAD = {
    "name": "onboarding",
    "salt": "s1",
    "arms": [
        {"name": "treatment", "persona_version_id": "pv_treatment", "weight": 3},
        {"name": "control", "persona_version_id": "pv_control", "weight": 1},
    ],
}


def exposures_for(experiment, conversations=("conv_a", "conv_b", "conv_c")):
    rows = []
    for index, conversation_id in enumerate(conversations):
        assignment = assignment_record(experiment, conversation_id)
        rows.append({
            "id": f"pxp_{index}",
            "experiment_id": "pex_1",
            "conversation_id": conversation_id,
            "arm": assignment["arm"],
            "persona_version_id": assignment["persona_version_id"],
            "algorithm": assignment["algorithm"],
            "experiment_hash": assignment["experiment_hash"],
            "created_at": 1000.0 + index,
        })
    return rows


class ExperimentReportTests(unittest.TestCase):
    def setUp(self):
        self.experiment = parse_experiment(PAYLOAD)
        self.rows = exposures_for(self.experiment)

    def test_report_verifies_and_aggregates_exposures_and_outcomes(self):
        outcomes = [
            {"conversation_id": "conv_a", "metrics": {"retained": True, "drift": 0.2}},
            {"conversation_id": "conv_b", "metrics": {"retained": False, "canon_pass": True}},
            {"conversation_id": "conv_c", "metrics": {"drift": 0.8}},
        ]
        report = experiment_report(self.experiment, self.rows, outcomes=outcomes)
        self.assertEqual(report["version"], EXPERIMENT_REPORT_VERSION)
        self.assertEqual(report["experiment"], "onboarding")
        self.assertEqual(report["definition_hash"], self.experiment.definition_hash)
        self.assertEqual((report["exposures"], report["outcomes"]), (3, 3))
        counts = {
            arm: sum(1 for row in self.rows if row["arm"] == arm)
            for arm in ("control", "treatment")
        }
        for name, count in counts.items():
            arm = report["arms"][name]
            self.assertEqual(arm["exposures"], count)
            self.assertAlmostEqual(arm["share"], count / 3, places=4)
            self.assertAlmostEqual(
                arm["share"] + report["arms"][
                    "control" if name == "treatment" else "treatment"
                ]["share"], 1.0, places=4)
            self.assertAlmostEqual(arm["weight_share"], 0.25 if name == "control" else 0.75)
            self.assertAlmostEqual(arm["share_delta"], arm["share"] - arm["weight_share"], places=4)
        self.assertEqual(report["arms"]["control"]["persona_version_id"], "pv_control")
        self.assertEqual(report["arms"]["treatment"]["persona_version_id"], "pv_treatment")
        for name in ("drift", "retained", "canon_pass"):
            self.assertIn(name, report["arms"]["control"]["metrics"])
            self.assertIn(name, report["arms"]["treatment"]["metrics"])
        total_outcomes = report["arms"]["control"]["outcomes"] + report["arms"]["treatment"]["outcomes"]
        self.assertEqual(total_outcomes, 3)

    def test_metric_means_and_missing_values_are_honest(self):
        rows = [row for row in exposures_for(
            self.experiment, [f"conv_{i}" for i in range(20)])
            if row["arm"] == "control"][:2]
        self.assertEqual(len(rows), 2)
        report = experiment_report(
            self.experiment, rows,
            outcomes=[
                {"conversation_id": rows[0]["conversation_id"],
                 "metrics": {"retained": True, "x": 2}},
                {"conversation_id": rows[1]["conversation_id"],
                 "metrics": {"x": 4}},
            ],
        )
        control = report["arms"]["control"]
        self.assertEqual(control["metrics"]["x"], {"n": 2, "mean": 3.0})
        self.assertEqual(control["metrics"]["retained"], {"n": 1, "mean": 1.0})
        self.assertEqual(report["arms"]["treatment"]["metrics"]["x"],
                         {"n": 0, "mean": None})
        self.assertEqual(report["arms"]["treatment"]["exposures"], 0)
        self.assertEqual(report["arms"]["treatment"]["outcomes"], 0)

    def test_empty_exposures_report_zero_counts_without_fake_shares(self):
        report = experiment_report(self.experiment, [], outcomes=[])
        self.assertEqual((report["exposures"], report["outcomes"]), (0, 0))
        for arm in report["arms"].values():
            self.assertEqual(arm["exposures"], 0)
            self.assertIsNone(arm["share"])
            self.assertIsNone(arm["share_delta"])
            self.assertEqual(arm["metrics"], {})

    def test_tampered_or_stale_exposures_are_rejected(self):
        tamperings = (
            lambda r: "not a mapping",
            lambda r: {**r, "id": ""},
            lambda r: {**r, "experiment_id": "other"},
            lambda r: {**r, "arm": "unknown"},
            lambda r: {**r, "persona_version_id": "pv_wrong"},
            lambda r: {**r, "algorithm": "other-algorithm"},
            lambda r: {**r, "experiment_hash": "0" * 64},
            lambda r: {**r, "created_at": math.nan},
            lambda r: {**r, "created_at": True},
        )
        for index, tamper in enumerate(tamperings):
            with self.subTest(case=index):
                rows = copy.deepcopy(self.rows)
                rows[0] = tamper(rows[0])
                with self.assertRaises(ExperimentReportError):
                    experiment_report(self.experiment, rows)
        duplicate_id = copy.deepcopy(self.rows)
        duplicate_id[1]["id"] = duplicate_id[0]["id"]
        with self.assertRaises(ExperimentReportError):
            experiment_report(self.experiment, duplicate_id)
        duplicate_conv = copy.deepcopy(self.rows)
        duplicate_conv[1]["conversation_id"] = duplicate_conv[0]["conversation_id"]
        with self.assertRaises(ExperimentReportError):
            experiment_report(self.experiment, duplicate_conv)
        swapped = copy.deepcopy(self.rows)
        target = next(row for row in swapped
                      if row["arm"] != self.rows[0]["arm"])
        target["arm"] = swapped[0]["arm"]
        target["persona_version_id"] = swapped[0]["persona_version_id"]
        with self.assertRaises(ExperimentReportError) as caught:
            experiment_report(self.experiment, swapped)
        self.assertNotIn(self.rows[0]["conversation_id"], str(caught.exception))
        with self.assertRaises(ExperimentReportError):
            experiment_report(self.experiment, 5)
        with self.assertRaises(ExperimentReportError):
            experiment_report({"name": "not parsed"}, self.rows)

    def test_malformed_outcomes_fail_loudly(self):
        bad_outcomes = (
            "not rows",
            ["row"],
            [{"conversation_id": "conv_missing", "metrics": {"x": 1}}],
            [{"conversation_id": "conv_a", "metrics": {"x": 1}},
             {"conversation_id": "conv_a", "metrics": {"x": 2}}],
            [{"conversation_id": "conv_a", "metrics": []}],
            [{"conversation_id": "conv_a", "metrics": {}}],
            [{"conversation_id": "conv_a", "metrics": {"": 1}}],
            [{"conversation_id": "conv_a", "metrics": {"x": "bad"}}],
            [{"conversation_id": "conv_a", "metrics": {"x": math.nan}}],
        )
        for outcomes in bad_outcomes:
            with self.subTest(outcomes=outcomes), self.assertRaises(
                ExperimentReportError
            ):
                experiment_report(self.experiment, self.rows, outcomes=outcomes)
        report = experiment_report(
            self.experiment, self.rows,
            outcomes=[{"conversation_id": "conv_a", "metrics": {"ok": False}}])
        self.assertEqual(report["outcomes"], 1)
        for arm in report["arms"].values():
            if arm["outcomes"]:
                self.assertEqual(arm["metrics"]["ok"], {"n": 1, "mean": 0.0})


if __name__ == "__main__":
    unittest.main()
