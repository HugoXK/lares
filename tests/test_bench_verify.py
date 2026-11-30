"""P64f: leaderboard admission — strict envelope checks and array verify."""

import contextlib
import copy
import io
import json
import os
import tempfile
import unittest

from lares import report as bench_report
from lares.cli import main

FIXTURE = os.path.join(os.path.dirname(__file__), "fixtures", "bench_report.json")


def _run(argv):
    stdout, stderr = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        code = main(argv)
    return code, stdout.getvalue(), stderr.getvalue()


def _load():
    with open(FIXTURE, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _write(payload):
    handle = tempfile.NamedTemporaryFile(
        "w", suffix=".json", delete=False, encoding="utf-8"
    )
    with handle:
        json.dump(payload, handle)
    return handle.name


def _set(path, value):
    def apply(report):
        node = report
        for key in path[:-1]:
            node = node[key]
        node[path[-1]] = value

    return apply


def _drop(path):
    def apply(report):
        node = report
        for key in path[:-1]:
            node = node[key]
        del node[path[-1]]

    return apply


class AdmissionTests(unittest.TestCase):
    def test_valid_fixture_passes(self):
        self.assertEqual(bench_report.verify_report(_load()), [])

    def test_each_defect_is_rejected_by_name(self):
        cases = (
            ("null seed", _set(("seed",), None), "field 'seed' must be an integer"),
            ("bool seed", _set(("seed",), True), "field 'seed' must be an integer"),
            ("string seed", _set(("seed",), "20261129"), "field 'seed' must be an integer"),
            (
                "empty model id",
                _set(("model", "id"), ""),
                "field 'model.id' must be a non-empty string",
            ),
            (
                "null model",
                _set(("model",), None),
                "missing field 'model.id'",
            ),
            (
                "missing prompt version",
                _drop(("prompt", "version")),
                "missing field 'prompt.version'",
            ),
            (
                "non-finite cost",
                _set(("cost", "usd"), float("nan")),
                "field 'cost.usd' must be finite",
            ),
            (
                "hash mismatch",
                _set(("seed",), 1),
                "content_hash mismatch",
            ),
        )
        for name, mutate, expected in cases:
            with self.subTest(case=name):
                broken = copy.deepcopy(_load())
                mutate(broken)
                self.assertIn(expected, bench_report.verify_report(broken))

    def test_non_finite_cost_is_rejected_before_hashing(self):
        broken = copy.deepcopy(_load())
        broken["cost"]["usd"] = float("inf")
        self.assertEqual(
            bench_report.verify_report(broken),
            ["field 'cost.usd' must be finite"],
        )

    def test_non_object_entry_is_rejected(self):
        self.assertEqual(
            bench_report.verify_report([1, 2, 3]),
            ["report must be a JSON object"],
        )


class VerifyCliTests(unittest.TestCase):
    def test_single_entry_failure_is_index_zero(self):
        broken = copy.deepcopy(_load())
        broken["seed"] = None
        code, out, _ = _run(["bench", "verify", _write(broken)])
        self.assertEqual(code, 1)
        self.assertTrue(out.startswith("0: "), out)
        self.assertIn("field 'seed' must be an integer", out)

    def test_mixed_array_reports_the_bad_index_and_keeps_the_good_one(self):
        broken = copy.deepcopy(_load())
        broken["seed"] = 123
        code, out, _ = _run(
            ["bench", "verify", _write([_load(), broken, _load()])]
        )
        self.assertEqual(code, 1)
        self.assertEqual(out.strip(), "1: content_hash mismatch")

    def test_all_valid_array_passes(self):
        code, out, _ = _run(["bench", "verify", _write([_load(), _load()])])
        self.assertEqual(code, 0)
        self.assertIn("report ok: 2 entries", out)

    def test_non_object_inside_an_array_is_not_truncated(self):
        code, out, _ = _run(["bench", "verify", _write([_load(), "nope"])])
        self.assertEqual(code, 1)
        self.assertEqual(out.strip(), "1: report must be a JSON object")

    def test_missing_path_is_a_usage_error(self):
        code, _, err = _run(["bench", "verify"])
        self.assertEqual(code, 2)
        self.assertIn("requires <report.json>", err)

    def test_unreadable_file_exits_one(self):
        code, _, err = _run(["bench", "verify", "/nonexistent/leaderboard.json"])
        self.assertEqual(code, 1)
        self.assertIn("error:", err)


class AdmissionBoundaryTests(unittest.TestCase):
    def test_huge_integer_cost_is_a_valid_number(self):
        # JSON integers have no width limit; 10**400 must not raise.
        entry = copy.deepcopy(_load())
        entry["cost"]["usd"] = 10 ** 400
        entry["content_hash"] = bench_report.content_hash(entry)
        self.assertEqual(bench_report.verify_report(entry), [])

    def test_huge_integer_cost_with_a_stale_hash_is_named_not_a_traceback(self):
        entry = copy.deepcopy(_load())
        entry["cost"]["usd"] = 10 ** 400
        code, out, err = _run(["bench", "verify", _write(entry)])
        self.assertEqual(code, 1)
        self.assertIn("0: content_hash mismatch", out)
        self.assertNotIn("Traceback", out + err)

    def test_compare_reports_accepts_a_huge_integer_cost_baseline(self):
        results = {
            "companionbench": {"passed": True},
            "adversarial": {"passed": True, "cases": []},
            "multilingual": {"passed": True, "languages": {}},
        }
        baseline = bench_report.build_report(copy.deepcopy(results))
        baseline["cost"]["usd"] = 10 ** 400
        baseline["content_hash"] = bench_report.content_hash(baseline)
        current = bench_report.build_report(copy.deepcopy(results))
        self.assertTrue(bench_report.compare_reports(baseline, current))

    def test_two_bad_entries_report_two_lines(self):
        null_seed = copy.deepcopy(_load())
        null_seed["seed"] = None
        nan_cost = copy.deepcopy(_load())
        nan_cost["cost"]["usd"] = float("nan")
        code, out, _ = _run(["bench", "verify", _write([null_seed, nan_cost])])
        self.assertEqual(code, 1)
        lines = [line for line in out.splitlines() if line.strip()]
        self.assertEqual(len(lines), 2, out)
        self.assertTrue(lines[0].startswith("0: field 'seed'"), out)
        self.assertTrue(
            lines[1].startswith("1: field 'cost.usd' must be finite"), out
        )

    def test_cost_as_string_is_named(self):
        entry = copy.deepcopy(_load())
        entry["cost"]["usd"] = "1.5"
        self.assertIn(
            "field 'cost.usd' must be a number",
            bench_report.verify_report(entry),
        )

    def test_blank_schema_is_rejected(self):
        entry = copy.deepcopy(_load())
        entry["schema"] = "   "
        self.assertIn(
            "field 'schema' must be a non-empty string",
            bench_report.verify_report(entry),
        )

    def test_another_integer_seed_with_a_recomputed_hash_is_admitted(self):
        entry = copy.deepcopy(_load())
        entry["seed"] = 7
        entry["content_hash"] = bench_report.content_hash(entry)
        self.assertEqual(bench_report.verify_report(entry), [])
        code, out, _ = _run(["bench", "verify", _write(entry)])
        self.assertEqual(code, 0)
        self.assertIn("report ok: sha256:", out)

    def test_empty_array_is_accepted_with_an_explicit_message(self):
        code, out, _ = _run(["bench", "verify", _write([])])
        self.assertEqual(code, 0)
        self.assertEqual(out.strip(), "empty leaderboard accepted (no entries)")


if __name__ == "__main__":
    unittest.main()
