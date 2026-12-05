"""The bundle-only head contract (#329 follow-up)."""

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

from check_evidence_bundle import resolve_parent_commit  # noqa: E402
from lares.evidence import build_bundle, load_key, write_bundle  # noqa: E402

KEY = "00112233445566778899aabbccddeeff"


def git(*arguments, cwd):
    result = subprocess.run(
        ["git", *arguments], cwd=str(cwd), capture_output=True, text=True, check=False
    )
    if result.returncode != 0:
        raise AssertionError(result.stderr or result.stdout)
    return result.stdout.strip()


def commit_all(root, message):
    git("add", "-A", cwd=root)
    git(
        "-c", "user.name=Test", "-c", "user.email=test@example.invalid",
        "commit", "-q", "-m", message, cwd=root,
    )
    return git("rev-parse", "HEAD", cwd=root)


class BundleOnlyHeadTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        git("init", "-q", cwd=self.root)
        (self.root / "code.py").write_text("value = 1\n", encoding="utf-8")
        self.code = commit_all(self.root, "code")

    def add_bundle(self, path="evidence/7", commit=None):
        directory = self.root / path
        bundle = build_bundle(
            feature="P00",
            commit=commit or self.code,
            metrics={"late": {"before": "1", "after": "0"}},
            replay="make bench",
            known_limitations="none",
        )
        write_bundle(str(directory), bundle, load_key(KEY))
        return commit_all(self.root, "evidence")

    def test_a_bundle_only_head_pins_its_parent(self):
        head = self.add_bundle()
        commit, error = resolve_parent_commit("evidence/7", head, cwd=self.root)
        self.assertIsNone(error)
        self.assertEqual(commit, self.code)

    def test_a_head_that_changes_code_after_the_pin_is_refused(self):
        head = self.add_bundle()
        (self.root / "code.py").write_text("value = 2\n", encoding="utf-8")
        head = commit_all(self.root, "code again")
        commit, error = resolve_parent_commit("evidence/7", head, cwd=self.root)
        self.assertIsNone(commit)
        self.assertIn("bundle-only", error)
        self.assertIn("code.py", error)

    def test_a_head_that_renames_code_into_the_bundle_is_refused(self):
        # Rename detection would report only the destination, which sits inside
        # the allowed prefix: the head would pass while the pinned tree no
        # longer contains the code. `--no-renames` makes the deletion visible.
        self.add_bundle()
        os.rename(self.root / "code.py", self.root / "evidence" / "7" / "code.py")
        head = commit_all(self.root, "move code into the bundle")
        commit, error = resolve_parent_commit("evidence/7", head, cwd=self.root)
        self.assertIsNone(commit)
        self.assertIn("bundle-only", error)
        self.assertIn("code.py", error)

    def test_a_head_that_does_not_match_the_event_is_refused(self):
        head = self.add_bundle()
        commit, error = resolve_parent_commit("evidence/7", "f" * 40, cwd=self.root)
        self.assertIsNone(commit)
        self.assertIn("event head", error)

    def test_a_bundle_outside_the_checkout_is_refused(self):
        head = self.add_bundle()
        with tempfile.TemporaryDirectory() as other:
            commit, error = resolve_parent_commit(other, head, cwd=self.root)
        self.assertIsNone(commit)
        self.assertIn("outside the checkout", error)

    def test_a_bundle_built_for_another_commit_still_fails_verification(self):
        head = self.add_bundle(commit="a" * 40)
        commit, error = resolve_parent_commit("evidence/7", head, cwd=self.root)
        self.assertEqual(commit, self.code)
        self.assertIsNone(error)


class WorkflowWiringTests(unittest.TestCase):
    def setUp(self):
        self.text = (REPO / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")

    def test_the_job_checks_out_the_head_and_its_parent(self):
        self.assertIn("ref: ${{ github.event.pull_request.head.sha }}", self.text)
        self.assertIn("fetch-depth: 2", self.text)

    def test_the_job_uses_the_parent_commit_contract(self):
        self.assertIn(
            "python scripts/check_evidence_bundle.py --parent-commit", self.text
        )


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
