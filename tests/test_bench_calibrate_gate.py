"""#267: the judge-quality floor is wired into `make ci` and CI, and it bites.

The calibrate mode already computes per-dimension kappa; nothing ran it, so a
judge whose agreement collapsed still shipped green. These tests pin the wiring
(the Makefile target, the `ci:` prerequisite, the workflow step) and prove the
floor is not decorative: a corpus where the judge never agrees must exit 1,
while a clean corpus exits 0.
"""

import json
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MAKEFILE = ROOT / "Makefile"
WORKFLOW = ROOT / ".github" / "workflows" / "ci.yml"
FIXTURES = "tests/fixtures/judge_labels.jsonl"


def _rows(matching, total=40):
    """Balanced memory_recall rows, ``matching`` of them judge=human.

    The default has 40 answered rows on purpose: below 30 the floor is exempt
    (``insufficient-n``), so a floor test needs enough rows for the verdict to
    mean anything.
    """

    human = ["accurate", "accurate", "wrong", "wrong"] * (total // 4)
    judge = [
        label if index < matching else ("wrong" if label == "accurate" else "accurate")
        for index, label in enumerate(human)
    ]
    return [
        {
            "id": "row-%d" % index,
            "dimension": "memory_recall",
            "human_label": label,
            "judge_label": judge[index],
            "confidence": 0.8,
        }
        for index, label in enumerate(human)
    ]


def _write_corpus(rows):
    handle = tempfile.NamedTemporaryFile(
        "w", suffix=".jsonl", delete=False, encoding="utf-8"
    )
    with handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    return handle.name


def _calibrate(path, *extra):
    # The synthetic rows below are deliberately thin (40 cases, one
    # dimension): these tests pin the kappa floor, which needs enough answered
    # rows to bite, not the 300-row corpus floor (#523).
    return subprocess.run(
        [sys.executable, "-m", "lares", "bench", "calibrate",
         "--fixtures", path, "--allow-thin", *extra],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )


def _need_make(test):
    if shutil.which("make") is None:
        test.skipTest("make is not installed; the wiring is checked as text instead")


def _dry_run(target):
    return subprocess.run(
        ["make", "-n", target],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )


class MakefileWiringTests(unittest.TestCase):
    """The target exists, carries the floor, and `make ci` depends on it."""

    def setUp(self):
        self.makefile = MAKEFILE.read_text(encoding="utf-8")

    def test_bench_calibrate_is_phony_and_a_ci_prerequisite(self):
        phony = [line for line in self.makefile.splitlines() if line.startswith(".PHONY:")]
        self.assertEqual(len(phony), 1)
        self.assertIn("bench-calibrate", phony[0].split())
        ci_lines = [line for line in self.makefile.splitlines() if line.startswith("ci:")]
        self.assertEqual(len(ci_lines), 1, ci_lines)
        self.assertIn("bench-calibrate", ci_lines[0].split())

    def test_the_target_runs_calibrate_on_the_shipped_fixture_with_a_floor(self):
        _need_make(self)
        dry = _dry_run("bench-calibrate")
        self.assertEqual(dry.returncode, 0, dry.stderr)
        self.assertIn("-m lares bench calibrate", dry.stdout)
        self.assertIn(FIXTURES, dry.stdout)
        floors = re.findall(r"--min-kappa\s+([0-9]*\.?[0-9]+)", dry.stdout)
        self.assertEqual(len(floors), 1, dry.stdout)
        floor = float(floors[0])
        self.assertGreater(floor, 0.0, "a 0.0 floor would pass vacuously")
        self.assertLessEqual(floor, 1.0)

    def test_the_workflow_runs_the_same_target_and_does_not_restate_the_floor(self):
        workflow = WORKFLOW.read_text(encoding="utf-8")
        self.assertIn("make bench-calibrate", workflow)
        # The floor is written once, in the Makefile: a second literal here could
        # drift and make local and remote disagree.
        self.assertNotIn("--min-kappa", workflow)

    def test_help_names_the_new_step(self):
        _need_make(self)
        help_run = subprocess.run(
            ["make", "help"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(help_run.returncode, 0, help_run.stderr)
        self.assertIn("bench-calibrate", help_run.stdout)
        ci_line = [
            line for line in help_run.stdout.splitlines() if line.strip().startswith("make ci")
        ]
        self.assertEqual(len(ci_line), 1, help_run.stdout)
        self.assertIn("bench-calibrate", ci_line[0])


class GateBitesTests(unittest.TestCase):
    """The floor is load-bearing: disagreement fails, agreement passes."""

    def test_a_corpus_the_judge_never_agrees_with_exits_1(self):
        path = _write_corpus(_rows(0))
        try:
            run = _calibrate(path, "--min-kappa", "0.6")
        finally:
            Path(path).unlink()
        self.assertEqual(run.returncode, 1, run.stdout + run.stderr)
        self.assertIn("memory_recall kappa", run.stdout)
        self.assertIn("< 0.600", run.stdout)

    def test_a_clean_corpus_exits_0(self):
        path = _write_corpus(_rows(40))
        try:
            run = _calibrate(path, "--min-kappa", "0.6")
        finally:
            Path(path).unlink()
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        self.assertIn("memory_recall", run.stdout)
        self.assertNotIn("insufficient-n", run.stdout)

    def test_below_thirty_answered_rows_reports_insufficient_n_and_passes(self):
        path = _write_corpus(_rows(0, total=8))
        try:
            run = _calibrate(path, "--min-kappa", "0.6")
        finally:
            Path(path).unlink()
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        self.assertIn(
            "memory_recall insufficient-n (answered=8", run.stdout)
        self.assertNotIn("< 0.600", run.stdout)

    def test_the_shipped_fixture_now_clears_the_floor_on_its_own(self):
        # #260: the shipped corpus grew from 11 rows to 300+, so the floor bites
        # on real numbers instead of being exempted by insufficient-n.
        run = _calibrate(FIXTURES, "--min-kappa", "0.6")
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        self.assertRegex(run.stdout, r"memory_recall\s+kappa \+0\.\d{3}")
        self.assertNotIn("memory_recall insufficient-n", run.stdout)
        self.assertNotIn("< 0.600", run.stdout)

    def test_the_floor_is_opt_in_so_plain_calibrate_still_reports(self):
        path = _write_corpus(_rows(0))
        try:
            run = _calibrate(path)
        finally:
            Path(path).unlink()
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        self.assertNotIn("< 0.600", run.stdout)


if __name__ == "__main__":
    unittest.main()
