"""The ``audit:required`` evidence gate (#329).

The gate is a pure decision over a PR body, the required issue numbers, and a
``verify`` callable. These tests supply all three, so they need no network, no
GitHub token and no git checkout - and the worker's acceptance runs exactly
this module.
"""

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from lares.ci_gate import (
    GateResult,
    body_from_event,
    bundle_path,
    closed_issues,
    field_of,
    render,
    verdict,
)
from lares.evidence import build_bundle, load_key, write_bundle

VALID = "Fixes #1\nEvidence-Bundle: scratch/ev\n"


def refuse(field="commit", detail="the bundle was built for aaa, but the tree is bbb"):
    def verify(path):
        return 1, f"evidence: {field}: {detail}\n"

    return verify


class ClosedIssuesTests(unittest.TestCase):
    def test_the_four_closer_spellings_are_recognised(self):
        body = "Fixes #1\nCloses #2\nResolved #3\nclose #4\n"
        self.assertEqual(closed_issues(body), [1, 2, 3, 4])

    def test_a_comma_or_space_list_counts_every_number(self):
        self.assertEqual(closed_issues("Fixes #1, #2 #3\n"), [1, 2, 3])

    def test_references_are_not_closers(self):
        self.assertEqual(closed_issues("Refs #329\nPart of #73\n"), [])

    def test_a_number_appears_once(self):
        self.assertEqual(closed_issues("Fixes #7\nCloses #7\n"), [7])

    def test_an_empty_body_closes_nothing(self):
        self.assertEqual(closed_issues(""), [])


class BundlePathTests(unittest.TestCase):
    def test_the_line_is_read_verbatim(self):
        self.assertEqual(bundle_path("x\nEvidence-Bundle: /tmp/ev\ny"), "/tmp/ev")

    def test_backticks_and_spaces_are_stripped(self):
        self.assertEqual(bundle_path("Evidence-Bundle: `scratch/ev`  \n"), "scratch/ev")

    def test_the_name_is_case_insensitive(self):
        self.assertEqual(bundle_path("evidence-bundle: ev\n"), "ev")

    def test_no_line_means_none(self):
        self.assertIsNone(bundle_path("Fixes #1\n"))


class FieldTests(unittest.TestCase):
    def test_the_field_verify_named_is_reused(self):
        self.assertEqual(field_of("evidence: signature: nope\n"), "signature")

    def test_an_unrecognised_failure_falls_back_to_bundle(self):
        self.assertEqual(field_of("boom\n"), "bundle")
        self.assertEqual(field_of(""), "bundle")


class VerdictTests(unittest.TestCase):
    def assert_failure(self, result, field):
        self.assertIsInstance(result, GateResult)
        self.assertFalse(result.ok)
        self.assertEqual(result.exit_code, 1)
        self.assertEqual(result.field, field)

    def test_no_required_issue_is_a_pass_without_looking_for_a_bundle(self):
        def verify(path):  # pragma: no cover - must not be called
            raise AssertionError("verify must not run for an irrelevant PR")

        result = verdict("Fixes #1\n", {2}, verify)
        self.assertTrue(result.ok)
        self.assertFalse(result.required)
        self.assertEqual(result.exit_code, 0)
        self.assertIn("skipped", result.message)

    def test_a_required_issue_with_a_verifying_bundle_passes(self):
        result = verdict(VALID, {1}, lambda path: (0, ""))
        self.assertTrue(result.ok)
        self.assertTrue(result.required)
        self.assertIn("scratch/ev", result.message)
        self.assertIn("#1", result.message)

    def test_a_required_issue_without_the_line_fails_naming_bundle(self):
        self.assert_failure(verdict("Fixes #1\n", {1}, lambda path: (0, "")), "bundle")
        self.assertIn("Evidence-Bundle", verdict("Fixes #1\n", {1}, lambda p: (0, "")).message)

    def test_a_bundle_that_does_not_verify_fails_naming_the_field(self):
        result = verdict(VALID, {1}, refuse())
        self.assert_failure(result, "commit")
        self.assertIn("does not verify", result.message)
        self.assertIn("the tree is bbb", result.message)

    def test_only_the_labels_that_are_closed_count(self):
        # #1 is closed but not audited: no bundle needed.
        self.assertTrue(verdict("Fixes #1\n", {2}, lambda p: (1, "nope")).ok)

    def test_a_closed_number_without_the_label_does_not_arm_the_gate(self):
        result = verdict("Fixes #1\n", set(), lambda p: (1, "nope"))
        self.assertTrue(result.ok)

    def test_a_non_ascii_body_does_not_crash_the_parser(self):
        self.assertEqual(closed_issues("Fixes #1 — ünïcode\n"), [1])

    def test_render_names_the_field_in_the_headline(self):
        headline, message = render(verdict(VALID, {1}, refuse("signature")))
        self.assertIn("fail (signature)", headline)
        self.assertIn("does not verify", message)


class EventPayloadTests(unittest.TestCase):
    def test_the_body_comes_out_of_the_pull_request(self):
        self.assertEqual(body_from_event({"pull_request": {"body": "Fixes #1"}}), "Fixes #1")

    def test_a_missing_body_is_empty(self):
        self.assertEqual(body_from_event({}), "")
        self.assertEqual(body_from_event({"pull_request": None}), "")


class WorkflowWiringTests(unittest.TestCase):
    """The decision is useless if the job does not pass it the three inputs."""

    WORKFLOW = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "ci.yml"

    def setUp(self):
        self.text = self.WORKFLOW.read_text(encoding="utf-8")

    def test_the_evidence_job_runs_the_script(self):
        self.assertIn("  evidence:\n", self.text)
        self.assertIn("python scripts/check_evidence_bundle.py", self.text)

    def test_the_job_passes_the_pr_body_and_the_head_sha(self):
        self.assertIn("PR_BODY: ${{ github.event.pull_request.body }}", self.text)
        self.assertIn("GITHUB_SHA: ${{ github.event.pull_request.head.sha }}", self.text)

    def test_the_job_gets_the_evidence_key(self):
        # Without it `lares evidence verify` fails on `key` and the gate can
        # never pass - #349 shipped exactly that bug.
        self.assertIn(
            "LARES_EVIDENCE_KEY: ${{ secrets.LARES_EVIDENCE_KEY }}", self.text
        )

    def test_the_job_can_read_issue_labels(self):
        self.assertIn("issues: read", self.text)
        self.assertIn("GH_TOKEN: ${{ secrets.GITHUB_TOKEN }}", self.text)


class EndToEndTests(unittest.TestCase):
    """F1 on #349: the success path must run the real ``verify``, not a stub."""

    REPO = Path(__file__).resolve().parents[1]
    KEY = "00112233445566778899aabbccddeeff"
    COMMIT = "c" * 40

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.directory = os.path.join(self.tmp.name, "ev")
        bundle = build_bundle(
            feature="P00",
            commit=self.COMMIT,
            metrics={"recall@5": {"before": "0.72", "after": "0.91"}},
            replay="make bench",
            known_limitations="judge labels: 120 cases",
        )
        write_bundle(self.directory, bundle, load_key(self.KEY))

    def run_gate(self, body, *extra):
        env = dict(
            os.environ,
            PR_BODY=body,
            GITHUB_SHA=self.COMMIT,
            GITHUB_REPOSITORY="",
            LARES_EVIDENCE_KEY=self.KEY,
            PYTHONPATH=str(self.REPO),
        )
        env.pop("PR_BODY_FILE", None)
        return subprocess.run(
            [sys.executable, str(self.REPO / "scripts" / "check_evidence_bundle.py"), *extra],
            cwd=str(self.REPO),
            capture_output=True,
            text=True,
            env=env,
            timeout=180,
            check=False,
        )

    def test_a_real_bundle_for_the_head_passes_the_gate(self):
        body = f"Fixes #1\nEvidence-Bundle: {self.directory}\n"
        result = self.run_gate(body, "--required", "1")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("evidence gate: pass", result.stdout)

    def test_a_real_bundle_for_another_commit_fails_naming_commit(self):
        body = f"Fixes #1\nEvidence-Bundle: {self.directory}\n"
        env = dict(
            os.environ,
            PR_BODY=body,
            GITHUB_SHA="d" * 40,
            GITHUB_REPOSITORY="",
            LARES_EVIDENCE_KEY=self.KEY,
            PYTHONPATH=str(self.REPO),
        )
        result = subprocess.run(
            [sys.executable, str(self.REPO / "scripts" / "check_evidence_bundle.py"), "--required", "1"],
            cwd=str(self.REPO),
            capture_output=True,
            text=True,
            env=env,
            timeout=180,
            check=False,
        )
        self.assertEqual(result.returncode, 1)
        self.assertIn("fail (commit)", result.stdout)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
