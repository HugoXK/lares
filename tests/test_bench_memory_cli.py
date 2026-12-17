"""P21d (#24): the memory suite's command form, report artifact and floor.

The card's executable acceptance runs ``lares bench memory --seed 7 --turns 20
--report /tmp/mem-a.json`` twice and ``cmp``s the two files, then expects a
threshold miss to fail the run. ``--turns`` is not a parameter of the shipped
world (see ``docs/COMPANIONBENCH.md``); everything else in that command is
pinned here, including the red path an unreachable ``LARES_BENCH_MIN`` gives.
"""

import contextlib
import io
import json
import os
import tempfile
import unittest
from unittest import mock

from lares.cli import main


def _run(argv, floor=None):
    """Run the CLI with ``LARES_BENCH_MIN`` set to ``floor`` (or removed)."""

    stdout, stderr = io.StringIO(), io.StringIO()
    with mock.patch.dict(os.environ, {}, clear=False):
        os.environ.pop("LARES_BENCH_MIN", None)
        if floor is not None:
            os.environ["LARES_BENCH_MIN"] = floor
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = main(argv)
    return code, stdout.getvalue(), stderr.getvalue()


class MemoryBenchCommandTests(unittest.TestCase):
    def test_the_card_command_form_runs_the_same_suite(self):
        code, out, _ = _run(["bench", "memory"])
        self.assertEqual(code, 0)
        self.assertEqual(out, _run(["bench", "--suite", "memory"])[1])

    def test_cases_is_still_adversarial_only(self):
        code, _, err = _run(["bench", "memory", "--cases", "x.jsonl"])
        self.assertEqual(code, 2)
        self.assertIn("--cases <path> requires --suite adversarial", err)


class MemoryBenchReportTests(unittest.TestCase):
    def test_two_seeded_runs_write_byte_identical_reports(self):
        with tempfile.TemporaryDirectory() as folder:
            first, second = os.path.join(folder, "a.json"), os.path.join(folder, "b.json")
            self.assertEqual(_run(["bench", "memory", "--seed", "7", "--report", first])[0], 0)
            self.assertEqual(_run(["bench", "memory", "--seed", "7", "--report", second])[0], 0)
            with open(first, "rb") as handle:
                left = handle.read()
            with open(second, "rb") as handle:
                right = handle.read()
        self.assertEqual(left, right)
        self.assertEqual(json.loads(left)["suite"], "memory")

    def test_the_report_is_the_json_the_flag_prints(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "mem.json")
            code, out, _ = _run(["bench", "memory", "--report", path, "--json"])
            with open(path, "r", encoding="utf-8") as handle:
                written = handle.read()
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(written), json.loads(out))
        self.assertTrue(written.endswith("\n"))

    def test_a_missing_report_directory_is_refused_before_the_run(self):
        code, out, err = _run(["bench", "memory", "--report", "/nonexistent-dir/mem.json"])
        self.assertEqual(code, 2)
        self.assertIn("report directory does not exist: /nonexistent-dir", err)
        self.assertEqual(out, "")


class MemoryBenchFloorTests(unittest.TestCase):
    def test_an_unreachable_env_floor_fails_the_run_and_still_writes_the_report(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "mem.json")
            code, _, _ = _run(["bench", "memory", "--report", path], floor="1.01")
            with open(path, "r", encoding="utf-8") as handle:
                payload = json.load(handle)
        self.assertEqual(code, 1)
        self.assertFalse(payload["passed"])

    def test_a_reachable_env_floor_passes(self):
        self.assertEqual(_run(["bench", "memory"], floor="0.99")[0], 0)

    def test_the_flag_wins_over_the_environment(self):
        self.assertEqual(_run(["bench", "memory", "--min-recall", "0.5"], floor="1.01")[0], 0)

    def test_a_malformed_floor_is_a_usage_error_and_an_empty_one_is_unset(self):
        code, _, err = _run(["bench", "memory"], floor="high")
        self.assertEqual(code, 2)
        self.assertIn("LARES_BENCH_MIN must be a number", err)
        self.assertEqual(_run(["bench", "memory"], floor="")[0], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
