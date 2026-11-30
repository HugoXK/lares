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


if __name__ == "__main__":
    unittest.main()
