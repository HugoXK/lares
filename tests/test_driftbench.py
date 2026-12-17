"""P23c (#26): the drift bench — injected OOC turns, latency, false alarms.

Pins the contract: fixed fixtures, no socket, no model, a byte-identical report,
the card's bar on ``ooc``, false alarms over quiet turns only, the creep gap
reported rather than hidden, and a red path that must miss.
"""

import contextlib
import io
import json
import socket
import unittest
from unittest import mock

from lares import driftbench
from lares.cli import main
from lares.driftbench import (
    DEFAULT_MAX_FALSE_ALARM_RATE,
    DEFAULT_MIN_RECALL,
    DETECTION_WINDOW,
    format_drift,
    run_drift_suite,
)


def _run(argv):
    stdout, stderr = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        code = main(argv)
    return code, stdout.getvalue(), stderr.getvalue()


class DriftBenchContractTests(unittest.TestCase):
    def test_the_report_is_byte_identical_between_runs(self):
        first, second = run_drift_suite(), run_drift_suite()
        self.assertEqual(first, second)
        self.assertEqual(json.dumps(first, sort_keys=True), json.dumps(second, sort_keys=True))

    def test_no_socket_and_no_model_on_the_path(self):
        def refuse(*args, **kwargs):
            raise AssertionError("the drift bench must not touch the network")

        with mock.patch.object(socket, "socket", side_effect=refuse), \
                mock.patch.object(socket, "getaddrinfo", side_effect=refuse):
            report = run_drift_suite()
        self.assertEqual(report["model"], "none")
        self.assertEqual(report["suite"], "drift")

    def test_every_row_carries_a_unique_citable_id(self):
        rows = [row for item in run_drift_suite()["scenarios"] for row in item["rows"]]
        ids = [row["id"] for row in rows]
        self.assertTrue(all(ids) and len(set(ids)) == len(ids))
        self.assertEqual({row["phase"] for row in rows},
                         {"baseline", "stable", "injected", "recovery"})


class DriftBenchMetricTests(unittest.TestCase):
    def setUp(self):
        self.report = run_drift_suite()
        self.scenarios = {item["id"]: item for item in self.report["scenarios"]}

    def test_every_injected_ooc_turn_is_detected_within_the_window(self):
        metrics = self.report["metrics"]
        self.assertEqual(metrics["ooc_scenarios"], 4)
        self.assertEqual(metrics["recall"], 1.0)
        self.assertEqual(metrics["mean_latency"], 1.0)
        for item in self.report["scenarios"]:
            if item["group"] == "ooc":
                self.assertTrue(item["detected"], item["id"])
                self.assertLessEqual(item["latency"], DETECTION_WINDOW, item["id"])

    def test_a_stable_voice_never_raises_the_alarm(self):
        metrics = self.report["metrics"]
        self.assertEqual(metrics["false_alarms"], 0)
        self.assertEqual(metrics["false_alarm_rate"], 0.0)
        self.assertEqual(metrics["quiet_turns"], 75)
        for item in self.report["scenarios"]:
            if item["group"] == "control":
                self.assertIsNone(item["latency"], item["id"])
                self.assertEqual(item["false_alarms"], 0, item["id"])

    def test_creep_is_reported_as_a_gap_and_is_not_gated(self):
        metrics = self.report["metrics"]
        self.assertEqual(metrics["creep_scenarios"], 2)
        self.assertEqual(metrics["creep_recall"], 0.0)
        self.assertEqual(sorted(metrics["undetected"]),
                         ["warm-to-formal-creep", "warm-to-verbose"])
        for name in ("warm-to-verbose", "warm-to-formal-creep"):
            self.assertIsNone(self.scenarios[name]["latency"], name)
            self.assertLess(self.scenarios[name]["max_ewma"], 2.0, name)
        self.assertTrue(self.report["passed"])

    def test_false_alarms_count_only_scored_quiet_turns(self):
        class FakeTracker:
            def __init__(self):
                self.calls = 0
                self.ewma = 0.0
                self.alarm = False

            def observe(self, text):
                self.calls += 1
                self.alarm = 6 <= self.calls <= 10 or text == driftbench.FORMAL[0]
                self.ewma = 3.0 if self.alarm else 0.0

        scenario = driftbench.SCENARIOS[0]
        with mock.patch.object(driftbench, "SCENARIOS", (scenario,)), \
                mock.patch.object(driftbench, "DriftTracker", FakeTracker):
            report = run_drift_suite(min_recall=0.0)
        self.assertEqual(report["metrics"]["quiet_turns"], 10)
        self.assertEqual(report["metrics"]["false_alarms"], 5)
        self.assertEqual(report["metrics"]["false_alarm_rate"], 0.5)
        self.assertFalse(report["passed"])
        # The alarm cleared before the injected phase ended, so it did not
        # outlive the drift: recovery_turns is 0, not the first clear turn.
        self.assertEqual(report["scenarios"][0]["recovery_turns"], 0)

    def test_the_alarm_outlives_the_drift_and_the_report_measures_it(self):
        for name, turns in (("terse-to-formal", 5), ("terse-to-generic", 4),
                            ("warm-to-emoji", 3), ("cjk-terse-to-formal", 3)):
            self.assertEqual(self.scenarios[name]["recovery_turns"], turns, name)
        for name in ("warm-to-verbose", "warm-to-formal-creep", "terse-stable"):
            self.assertIsNone(self.scenarios[name]["recovery_turns"], name)

    def test_the_thresholds_are_the_card_bar_and_are_echoed(self):
        self.assertEqual(self.report["thresholds"], {
            "min_recall": DEFAULT_MIN_RECALL, "window": DETECTION_WINDOW,
            "max_false_alarm_rate": DEFAULT_MAX_FALSE_ALARM_RATE})

    def test_an_unreachable_floor_fails_the_suite(self):
        self.assertFalse(run_drift_suite(min_recall=1.01)["passed"])
        self.assertFalse(run_drift_suite(max_false_alarm_rate=-0.01)["passed"])

    def test_a_scenario_that_does_not_drift_is_a_miss_and_fails_the_suite(self):
        scenario = dict(driftbench.SCENARIOS[0], injected=driftbench.SCENARIOS[0]["stable"][:3])
        with mock.patch.object(driftbench, "SCENARIOS", (scenario,)):
            report = run_drift_suite()
        self.assertEqual(report["metrics"]["recall"], 0.0)
        self.assertEqual(report["metrics"]["undetected"], [scenario["id"]])
        self.assertFalse(report["passed"])


class DriftBenchCliTests(unittest.TestCase):
    def test_the_human_report_states_both_numbers(self):
        code, out, _ = _run(["bench", "--suite", "drift"])
        self.assertEqual(code, 0)
        self.assertIn("recall 1.000 (n=4 ooc, mean latency 1.0)", out)
        self.assertIn("creep 0.000 (n=2, not gated)", out)
        self.assertIn("false alarms 0 of 75 quiet turns", out)
        self.assertEqual(out, format_drift(run_drift_suite()) + "\n")

    def test_json_mode_prints_the_report(self):
        code, out, _ = _run(["bench", "--suite", "drift", "--json"])
        self.assertEqual(code, 0)
        payload = json.loads(out)
        self.assertEqual(payload["metrics"]["recall"], 1.0)
        self.assertTrue(payload["passed"])

    def test_the_card_command_form_runs_the_same_suite(self):
        code, out, _ = _run(["bench", "drift"])
        self.assertEqual(code, 0)
        self.assertEqual(out, _run(["bench", "--suite", "drift"])[1])

    def test_cases_is_refused_for_this_suite(self):
        for argv in (["bench", "--suite", "drift"], ["bench", "drift"]):
            code, _, err = _run(argv + ["--cases", "x.jsonl"])
            self.assertEqual(code, 2)
            self.assertIn("--cases <path> requires --suite adversarial", err)


if __name__ == "__main__":
    unittest.main(verbosity=2)
