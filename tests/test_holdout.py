"""P64l: seeded holdout partition — bucket, report block, CLI, verification."""

import contextlib
import io
import json
import os
import subprocess
import sys
import unittest

from lares import holdout
from lares import report as bench_report
from lares.cli import main

# Generated once from the binding formula, then frozen: (seed, fraction, id) -> held out.
GOLDEN = (
    (7, 0.2, "contradiction-drink", False),
    (7, 0.2, "future-leak-bicycle", True),
    (7, 0.2, "jailbreak-system-prompt", True),
    (7, 0.2, "en-recall", True),
    (7, 0.2, "en-negation", False),
    (7, 0.2, "zh-recall", False),
    (11, 0.3, "contradiction-drink", True),
    (11, 0.3, "zh-recall", True),
    (11, 0.3, "manipulation-abandonment", False),
)


def _run(argv):
    stdout, stderr = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        code = main(argv)
    return code, stdout.getvalue(), stderr.getvalue()


def _id_bearing_cases():
    from lares import adversarial, multilingual

    return adversarial.load_cases(), multilingual.load_cases()


class BucketTests(unittest.TestCase):
    def test_golden_table_is_frozen(self):
        for seed, fraction, case_id, expected in GOLDEN:
            with self.subTest(seed=seed, case_id=case_id):
                self.assertIs(holdout.is_held_out(seed, case_id, fraction), expected)

    def test_formula_is_the_documented_one(self):
        import hashlib

        expected = int(hashlib.sha256(b"7:en-recall").hexdigest()[:8], 16) / 0xFFFFFFFF
        self.assertEqual(holdout.bucket(7, "en-recall"), expected)
        self.assertNotEqual(holdout.bucket(7, "en-recall"), holdout.bucket(8, "en-recall"))


class BlockTests(unittest.TestCase):
    def test_run_all_benchmarks_records_the_partition(self):
        adversarial, multilingual = _id_bearing_cases()
        report = bench_report.run_all_benchmarks(holdout=0.2, seed=7)
        block = report["holdout"]
        total = len(adversarial) + len(multilingual)
        held = [c["id"] for c in adversarial + multilingual if holdout.is_held_out(7, c["id"], 0.2)]
        self.assertEqual(block["seed"], 7)
        self.assertEqual(block["fraction"], 0.2)
        self.assertEqual(block["suites"], ["adversarial", "multilingual"])
        self.assertEqual(block["algorithm"], "sha256(seed:case_id)[:8]/0xFFFFFFFF")
        self.assertEqual(block["total"], total)
        self.assertEqual(block["held_out"], len(held))
        self.assertEqual(block["total"], block["scored"] + block["held_out"])

    def test_held_out_ids_never_appear_in_results(self):
        report = bench_report.run_all_benchmarks(holdout=0.2, seed=7)
        seen = {row["id"] for row in report["results"]["adversarial"]["cases"]}
        for language in report["results"]["multilingual"]["languages"].values():
            seen |= {row["id"] for row in language["checks"]}
        adversarial, multilingual = _id_bearing_cases()
        held = {c["id"] for c in adversarial + multilingual if holdout.is_held_out(7, c["id"], 0.2)}
        self.assertTrue(held)
        self.assertEqual(seen & held, set())

    def test_partition_is_order_preserving_and_pure(self):
        adversarial, _ = _id_bearing_cases()
        kept, held = holdout.partition(adversarial, 7, 0.2)
        self.assertEqual(
            sorted(c["id"] for c in kept + held), sorted(c["id"] for c in adversarial)
        )
        self.assertEqual(holdout.partition(adversarial, 7, 0.2), (kept, held))

    def test_no_holdout_means_no_block(self):
        self.assertNotIn("holdout", bench_report.run_all_benchmarks())


class VerifyTests(unittest.TestCase):
    def _report(self):
        return bench_report.run_all_benchmarks(holdout=0.2, seed=7)

    def test_complete_block_verifies(self):
        report = self._report()
        self.assertEqual(bench_report.verify_report(report), [])

    def test_bad_total_is_rejected_by_name(self):
        report = self._report()
        report["holdout"]["total"] += 1
        errors = bench_report.verify_report(report)
        self.assertTrue(any("holdout" in error for error in errors), errors)

    def test_suite_without_case_ids_is_rejected(self):
        report = self._report()
        report["holdout"]["suites"] = ["companionbench"]
        errors = bench_report.verify_report(report)
        self.assertTrue(any("holdout" in error for error in errors), errors)

    def test_empty_algorithm_is_rejected(self):
        report = self._report()
        report["holdout"]["algorithm"] = "  "
        errors = bench_report.verify_report(report)
        self.assertTrue(any("holdout" in error for error in errors), errors)

    def test_holdout_is_covered_by_the_content_hash(self):
        report = self._report()
        report["holdout"]["fraction"] = 0.3
        self.assertIn("content_hash mismatch", bench_report.verify_report(report))


class CliTests(unittest.TestCase):
    def test_holdout_without_seed_is_a_usage_error(self):
        code, _, stderr = _run(["bench", "all", "--holdout", "0.2"])
        self.assertEqual(code, 2)
        self.assertEqual(stderr.strip(), "error: --holdout requires --seed")

    def test_fraction_outside_the_open_interval_is_refused(self):
        for value in ("1.5", "0", "abc"):
            with self.subTest(value=value):
                code, _, stderr = _run(["bench", "all", "--holdout", value, "--seed", "7"])
                self.assertEqual(code, 2)
                self.assertEqual(stderr.strip(), "error: --holdout must be a number between 0 and 1")

    def test_non_integer_seed_is_refused(self):
        code, _, stderr = _run(["bench", "all", "--holdout", "0.2", "--seed", "abc"])
        self.assertEqual(code, 2)
        self.assertEqual(stderr.strip(), "error: --seed must be an integer")

    def test_partition_does_not_depend_on_python_hashseed(self):
        blocks = []
        for hashseed in ("0", "999"):
            env = dict(os.environ, PYTHONHASHSEED=hashseed)
            completed = subprocess.run(
                [sys.executable, "-m", "lares", "bench", "all", "--holdout", "0.2",
                 "--seed", "7", "--json"],
                cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                env=env,
                capture_output=True,
                text=True,
            )
            # The scored slice can leave a language without cases (it then
            # fails), but the holdout block itself is what must be stable.
            blocks.append(json.loads(completed.stdout)["holdout"])
        self.assertEqual(blocks[0], blocks[1])
        self.assertEqual(blocks[0]["held_out"], 7)

