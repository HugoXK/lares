"""P64e: release regression gate — baseline comparison, thresholds, rejects."""

import contextlib
import io
import json
import os
import tempfile
import unittest

from lares import report as bench_report
from lares.cli import main

RESULTS = {
    "companionbench": {"passed": True},
    "adversarial": {
        "passed": True,
        "cases": [{"id": "a", "passed": True}, {"id": "b", "passed": True}],
    },
    "multilingual": {
        "passed": True,
        "languages": {"en": {"passed": True}, "zh": {"passed": True}},
    },
    "long-horizon": {"passed": True, "turns": 200},
}

# This fixture has to cover every *gated* category, and that set belongs to the
# code, not to this file: a suite added to ``CATEGORY_THRESHOLDS`` joins the
# fixture as a passing boolean row instead of needing another hand-written
# literal here (#24 amendment 4).
for _gated in bench_report.CATEGORY_THRESHOLDS:
    RESULTS.setdefault(_gated, {"passed": True})


def _run(argv):
    stdout, stderr = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        code = main(argv)
    return code, stdout.getvalue(), stderr.getvalue()


def _write(payload):
    handle = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8")
    with handle:
        json.dump(payload, handle)
    return handle.name


def _report(mutate=None):
    results = json.loads(json.dumps(RESULTS))
    if mutate is not None:
        mutate(results)
    return bench_report.build_report(results)


def _gate(baseline, current=None, extra=()):
    paths = [baseline] if current is None else [baseline, current]
    try:
        return _run(["bench", "gate", "--baseline", paths[0]]
                    + ([] if current is None else ["--current", paths[1]]) + list(extra))
    finally:
        for path in paths:
            os.unlink(path)


class GateTests(unittest.TestCase):
    def test_the_fixture_covers_every_gated_category(self):
        self.assertGreaterEqual(
            set(RESULTS), set(bench_report.CATEGORY_THRESHOLDS),
            "RESULTS must carry a row for every gated category; a new suite "
            "joins by adding its shape here, not by editing a count literal",
        )

    def test_clean_current_passes_with_all_four_values(self):
        path = _write(_report())
        code, out, _ = _gate(path)
        self.assertEqual(code, 0)
        for token in ("measured=", "baseline=", "threshold=", "delta="):
            self.assertIn(token, out)
        self.assertIn("regression: none", out)

    def test_seeded_regression_names_the_category_and_delta(self):
        baseline = _write(_report())
        current = _write(_report(lambda results: results["adversarial"]["cases"][0].update(passed=False)))
        code, out, _ = _gate(baseline, current)
        self.assertEqual(code, 1)
        self.assertIn("adversarial", out)
        self.assertIn("measured=0.500", out)
        self.assertIn("baseline=1.000", out)
        self.assertIn("threshold=1.000", out)
        self.assertIn("delta=-0.500", out)

    def test_baseline_without_hash_is_rejected_without_comparison(self):
        broken = _report()
        del broken["content_hash"]
        path = _write(broken)
        code, out, _ = _gate(path, _write(_report()))
        self.assertEqual(code, 1)
        self.assertIn("missing field 'content_hash'", out)
        self.assertNotIn("measured=", out)
        self.assertNotIn("delta=", out)

    def test_tampered_baseline_is_rejected_without_comparison(self):
        broken = _report()
        broken["content_hash"] = "sha256:" + "0" * 64
        path = _write(broken)
        code, out, _ = _gate(path, _write(_report()))
        self.assertEqual(code, 1)
        self.assertIn("content_hash mismatch", out)
        self.assertNotIn("measured=", out)

    def test_missing_baseline_file_is_a_usage_error(self):
        code, _, err = _run(["bench", "gate", "--baseline", "/nonexistent/report.json"])
        self.assertEqual(code, 2)
        self.assertIn("No such file", err)

    def test_malformed_baseline_is_a_data_error(self):
        path = _write({})
        with open(path, "w", encoding="utf-8") as handle:
            handle.write("{not json")
        code, _, err = _gate(path)
        self.assertEqual(code, 1)
        self.assertIn("error:", err)

    def test_missing_baseline_argument_is_a_usage_error(self):
        code, _, err = _run(["bench", "gate"])
        self.assertEqual(code, 2)
        self.assertIn("requires --baseline", err)

    def test_json_output_has_per_category_entries(self):
        path = _write(_report())
        code, out, _ = _gate(path, extra=["--json"])
        self.assertEqual(code, 0)
        payload = json.loads(out)
        self.assertTrue(payload["passed"])
        names = {row["category"] for row in payload["categories"]}
        self.assertEqual(names, set(bench_report.CATEGORY_THRESHOLDS))
        for row in payload["categories"]:
            self.assertIn("measured", row)
            self.assertIn("delta", row)

    def test_threshold_override_is_data_driven_against_the_baseline_score(self):
        # The floor is the baseline artifact's own score, not a literal 1.0: a
        # baseline that itself scores 0.5 in adversarial may be gated at 0.5.
        def weaken(results):
            results["adversarial"]["cases"][0]["passed"] = False

        baseline = _write(_report(weaken))
        current = _write(_report(weaken))
        code, out, _ = _gate(baseline, current, extra=["--threshold", "adversarial=0.5"])
        self.assertEqual(code, 0)
        self.assertIn("measured=0.500", out)
        self.assertIn("threshold=0.500", out)

    def test_threshold_below_the_baseline_score_is_refused_before_comparison(self):
        path = _write(_report())
        code, out, err = _gate(path, extra=["--threshold", "adversarial=0.5"])
        self.assertEqual(code, 2)
        self.assertIn(
            "threshold for 'adversarial' (0.500) is below the pinned baseline score (1.000)",
            err,
        )
        self.assertIn("regenerate the baseline in the same commit", err)
        self.assertNotIn("measured=", out)
        self.assertNotIn("regression:", out)

    def test_threshold_at_the_baseline_score_stays_green(self):
        path = _write(_report())
        code, out, err = _gate(path, extra=["--threshold", "adversarial=1.0"])
        self.assertEqual(code, 0)
        self.assertEqual(err, "")
        self.assertIn("adversarial    PASS measured=1.000 baseline=1.000 threshold=1.000", out)
        self.assertIn("regression: none", out)

    def test_threshold_above_the_baseline_score_takes_the_regression_path(self):
        baseline = _write(_report())
        current = _write(_report(lambda results: results["adversarial"]["cases"][0].update(passed=False)))
        code, out, err = _gate(baseline, current, extra=["--threshold", "adversarial=1.5"])
        self.assertEqual(code, 1)
        self.assertIn("adversarial    FAIL measured=0.500 baseline=1.000 threshold=1.500", out)
        self.assertIn("regression: adversarial", out)
        self.assertNotIn("is below the pinned baseline score", out + err)

    def test_unknown_threshold_category_is_a_usage_error(self):
        path = _write(_report())
        code, _, err = _gate(path, extra=["--threshold", "nope=0.5"])
        self.assertEqual(code, 2)
        self.assertIn("unknown gate category", err)


    # ------------------------------------------------------------------ pinned
    # P64e-2: the gate only matters if the pinned artifacts exist, verify, cover
    # every category, and are actually invoked from `make ci`. These tests bind
    # the artifacts to the invocation so "the gate exists but nobody runs it"
    # cannot come back as a green tree. Whether the pinned pair actually passes
    # is proven by the `make-ci` job running `make bench-gate`, not by a unit
    # test: a deliberate threshold edit must not red the unit suite.

    def _repo_file(self, *parts):
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        return os.path.join(root, *parts)

    def _pinned_threshold_string(self):
        with open(self._repo_file("benchmarks", "thresholds.json"), encoding="utf-8") as handle:
            limits = json.load(handle)
        return ",".join("%s=%s" % (name, value) for name, value in sorted(limits.items()))

    def test_pinned_baseline_verifies_and_covers_every_gated_category(self):
        with open(self._repo_file("benchmarks", "pinned-baseline.json"), encoding="utf-8") as handle:
            baseline = json.load(handle)
        self.assertEqual(bench_report.verify_report(baseline), [])
        scores = bench_report.category_scores(baseline)
        self.assertEqual(sorted(scores), sorted(bench_report.CATEGORY_THRESHOLDS))
        self.assertIn("memory", scores)
        for name, value in scores.items():
            self.assertEqual(value, 1.0, name)

    def test_pinned_thresholds_name_every_gate_category(self):
        limits = bench_report.parse_thresholds(self._pinned_threshold_string())
        self.assertEqual(sorted(limits), sorted(bench_report.CATEGORY_THRESHOLDS))
        for name in limits:
            self.assertIn(name, bench_report.CATEGORY_THRESHOLDS)

    def test_make_ci_invokes_the_gate_with_the_pinned_artifacts(self):
        with open(self._repo_file("Makefile"), encoding="utf-8") as handle:
            makefile = handle.read()
        self.assertIn("benchmarks/pinned-baseline.json", makefile)
        self.assertIn("benchmarks/thresholds.json", makefile)
        ci_line = [line for line in makefile.splitlines() if line.startswith("ci:")]
        self.assertEqual(len(ci_line), 1)
        self.assertIn("bench-gate", ci_line[0].split())

class CategoryUnionTests(unittest.TestCase):
    """#162: the gate compares every suite in the report, not only the four."""

    @staticmethod
    def _with_extra(value):
        return lambda results: results.update({"synthetic-suite": value})

    def test_failing_extra_category_fails_the_gate_by_name(self):
        baseline = _write(_report(self._with_extra({"passed": True})))
        current = _write(_report(self._with_extra({"passed": False})))
        code, out, _ = _gate(baseline, current)
        self.assertEqual(code, 1)
        self.assertIn(
            "synthetic-suite FAIL measured=0.000 baseline=1.000 "
            "threshold=1.000 delta=-1.000", out)
        self.assertIn("regression: synthetic-suite", out)

    def test_extra_category_only_in_current_names_the_baseline_guard(self):
        baseline = _write(_report())
        current = _write(_report(self._with_extra({"passed": False})))
        code, out, _ = _gate(baseline, current)
        self.assertEqual(code, 1)
        self.assertIn("baseline lacks category 'synthetic-suite'", out)
        self.assertNotIn("synthetic-suite FAIL", out)

    def test_extra_category_passing_on_both_sides_is_green(self):
        baseline = _write(_report(self._with_extra({"passed": True})))
        current = _write(_report(self._with_extra({"passed": True})))
        code, out, _ = _gate(baseline, current)
        self.assertEqual(code, 0)
        self.assertIn(
            "synthetic-suite PASS measured=1.000 baseline=1.000 "
            "threshold=1.000 delta=+0.000", out)
        self.assertIn("regression: none", out)

    def test_extra_category_without_a_verdict_scores_zero(self):
        # Neither ``passed`` nor item counts: the row must still print, at 0.0.
        baseline = _write(_report(self._with_extra({"note": "no verdict"})))
        current = _write(_report(self._with_extra({"note": "no verdict"})))
        code, out, _ = _gate(baseline, current)
        self.assertEqual(code, 1)
        self.assertIn(
            "synthetic-suite FAIL measured=0.000 baseline=0.000 "
            "threshold=1.000", out)

    def test_extra_category_with_item_counts_uses_the_passing_fraction(self):
        baseline = _write(_report(self._with_extra({"passed": True})))
        current = _write(_report(self._with_extra(
            {"cases": [{"passed": True}, {"passed": False}]})))
        code, out, _ = _gate(baseline, current)
        self.assertEqual(code, 1)
        self.assertIn("synthetic-suite FAIL measured=0.500 baseline=1.000", out)

    def test_json_output_carries_the_extra_category_with_its_default_threshold(self):
        baseline = _write(_report(self._with_extra({"passed": True})))
        current = _write(_report(self._with_extra({"passed": False})))
        code, out, _ = _gate(baseline, current, extra=["--json"])
        self.assertEqual(code, 1)
        payload = json.loads(out)
        self.assertFalse(payload["passed"])
        row = [item for item in payload["categories"]
               if item["category"] == "synthetic-suite"][0]
        self.assertEqual(row["threshold"], 1.0)
        self.assertEqual(row["measured"], 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
