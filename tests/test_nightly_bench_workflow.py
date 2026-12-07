"""The nightly bench workflow is what makes a slow regression somebody's job (#262).

`ci.yml` runs the bench on every push, so anything that breaks on the next commit
is caught. What it cannot catch is a regression that only appears after a
dependency, fixture or model-card change — nobody pushes for that. These tests
read the workflow as text rather than parsing YAML, because the core keeps zero
third-party dependencies and a YAML parser here would be one.
"""

from __future__ import annotations

import hashlib
import re
import shutil
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / ".github" / "workflows" / "nightly.yml"


def _patterns(text):
    match = re.search(r"hashFiles\(([^)]*)\)", text)
    if match is None:
        return []
    return [part.strip().strip("'\"") for part in match.group(1).split(",") if part.strip()]


def _digest(root, patterns):
    """The inputs ``actions/cache`` hashes, computed locally."""

    digest, files = hashlib.sha256(), set()
    for pattern in patterns:
        # ``hashFiles('dir/**')`` is recursive; ``Path.glob`` needs ``/**/*``.
        local = pattern + "/*" if pattern.endswith("/**") else pattern
        files.update(path for path in root.glob(local) if path.is_file())
    for path in sorted(files):
        digest.update(path.relative_to(root).as_posix().encode("utf-8"))
        digest.update(b"\0" + path.read_bytes() + b"\0")
    return digest.hexdigest()


class NightlyWorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text = WORKFLOW.read_text(encoding="utf-8")

    def test_the_workflow_exists_in_the_workflows_directory(self):
        self.assertTrue(WORKFLOW.is_file(), f"missing {WORKFLOW}")
        self.assertEqual(WORKFLOW.parent.name, "workflows")

    def test_it_runs_on_a_utc_schedule_and_on_demand(self):
        self.assertIn("schedule:", self.text)
        # A cron line, and one that is unambiguously UTC (GitHub only speaks
        # UTC, but a five-field expression is what proves it was thought about).
        self.assertRegex(self.text, r'cron:\s*"\d{1,2} \d{1,2} \* \* \*"')
        self.assertIn("workflow_dispatch:", self.text)

    def test_it_runs_the_three_commands_the_card_names(self):
        for command in (
            "python -m lares bench all --json",
            "python -m lares bench gate",
            "make bench-calibrate",
        ):
            self.assertIn(command, self.text, f"nightly does not run: {command}")

    def test_it_caches_the_install_between_runs(self):
        self.assertIn("actions/cache", self.text)
        patterns = _patterns(self.text)
        # A cache that ignores the dependency files would be stale by design;
        # one that ignores fixtures would grade a changed corpus against a
        # warm cache, which is the regression this card exists to catch.
        self.assertIn("pyproject.toml", patterns)
        self.assertIn("tests/fixtures/**", patterns)

    def test_it_has_least_privilege_and_needs_no_secrets(self):
        self.assertIn("permissions:", self.text)
        self.assertIn("contents: read", self.text)
        # The nightly must be able to run on a fork with no secrets configured:
        # a missing credential would make every failure ambiguous.
        self.assertEqual(re.findall(r"secrets\.", self.text), [])

    def test_it_keeps_the_report(self):
        self.assertIn("upload-artifact", self.text)
        self.assertIn("nightly-report.json", self.text)


class ContentAddressedCacheTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        (self.root / "tests" / "fixtures").mkdir(parents=True)
        shutil.copy(
            ROOT / "tests" / "fixtures" / "judge_labels.jsonl",
            self.root / "tests" / "fixtures" / "judge_labels.jsonl",
        )
        (self.root / "pyproject.toml").write_text("[project]\n", encoding="utf-8")
        self.patterns = _patterns(WORKFLOW.read_text(encoding="utf-8"))

    def test_an_unchanged_tree_hits_and_a_changed_fixture_misses(self):
        first = _digest(self.root, self.patterns)
        self.assertEqual(first, _digest(self.root, self.patterns))
        fixture = self.root / "tests" / "fixtures" / "judge_labels.jsonl"
        original = fixture.read_text(encoding="utf-8")
        fixture.write_text(original + "\n", encoding="utf-8")
        self.assertNotEqual(first, _digest(self.root, self.patterns))
        fixture.write_text(original, encoding="utf-8")
        self.assertEqual(first, _digest(self.root, self.patterns))


if __name__ == "__main__":
    unittest.main()
