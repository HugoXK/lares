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
    evidence_only,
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
        # `GITHUB_SHA` cannot be overridden by a workflow, so the job used to
        # pass the merge ref without saying so; #361's bundle named a commit the
        # squash then rewrote.
        self.assertIn("PR_HEAD_SHA: ${{ github.event.pull_request.head.sha }}", self.text)
        self.assertNotIn("GITHUB_SHA:", self.text.split("  evidence:\n", 1)[1])

    def test_the_run_line_hands_the_script_the_head_it_asserts(self):
        job = self.text.split("  evidence:\n", 1)[1]
        self.assertIn('--commit "$PR_HEAD_SHA"', job)

    def test_the_evidence_run_line_fails_closed_without_the_key(self):
        # A runner without the secret used to exit 0 here, so a green evidence
        # job proved that zero bundles were verified (#351). CI asks for the
        # strict outcome explicitly, and the opt-in skip never appears here.
        job = self.text.split("  evidence:\n", 1)[1]
        self.assertIn("--require-key", job)
        self.assertNotIn("--allow-skip-key", self.text)

    def test_the_job_gets_the_evidence_key(self):
        # Without it `lares evidence verify` fails on `key` and the gate can
        # never pass - #349 shipped exactly that bug.
        self.assertIn(
            "LARES_EVIDENCE_KEY: ${{ secrets.LARES_EVIDENCE_KEY }}", self.text
        )

    def test_the_checkout_holds_the_objects_the_ancestry_check_needs(self):
        # #357's first review: with the default depth the runner holds one
        # commit, so every real bundle failed closed on "not in this checkout".
        job = self.text.split("  evidence:\n", 1)[1]
        checkout = job.split("actions/checkout", 1)[1].split("- uses:", 1)[0]
        self.assertIn("fetch-depth: 0", checkout)
        self.assertIn("ref: ${{ github.event.pull_request.head.sha }}", checkout)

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


class EvidenceOnlyTests(unittest.TestCase):
    def test_paths_under_the_bundle_directory_are_evidence(self):
        ok, offenders = evidence_only(["evidence/57/bundle.json"], "evidence/57")
        self.assertTrue(ok)
        self.assertEqual(offenders, [])

    def test_a_code_path_is_never_evidence(self):
        ok, offenders = evidence_only(
            ["evidence/57/bundle.json", "lares/postgres.py"], "evidence/57"
        )
        self.assertFalse(ok)
        self.assertEqual(offenders, ["lares/postgres.py"])

    def test_a_sibling_directory_with_the_same_prefix_is_not_inside(self):
        ok, offenders = evidence_only(["evidence/570/x.json"], "evidence/57")
        self.assertFalse(ok)
        self.assertEqual(offenders, ["evidence/570/x.json"])

    def test_an_empty_directory_refuses_everything(self):
        ok, offenders = evidence_only(["a.py"], "  ")
        self.assertFalse(ok)
        self.assertEqual(offenders, ["a.py"])


class AncestryVerdictTests(unittest.TestCase):
    def test_a_passing_ancestry_check_leaves_the_gate_green(self):
        result = verdict("Fixes #1\nEvidence-Bundle: ev\n", {1}, lambda p: (0, ""),
                         ancestry=lambda p: (True, "", ""))
        self.assertTrue(result.ok)
        self.assertIn("verifies", result.message)

    def test_code_after_the_bundle_is_reported_as_an_evidence_failure(self):
        result = verdict(
            "Fixes #1\nEvidence-Bundle: ev\n", {1}, lambda p: (0, ""),
            ancestry=lambda p: (False, "evidence", "code changed after `abc`"),
        )
        self.assertFalse(result.ok)
        self.assertEqual(result.field, "evidence")
        self.assertIn("does not attest to this PR's code", result.message)

    def test_a_stale_commit_is_reported_as_a_commit_failure(self):
        result = verdict(
            "Fixes #1\nEvidence-Bundle: ev\n", {1}, lambda p: (0, ""),
            ancestry=lambda p: (False, "commit", "`abc` is not an ancestor"),
        )
        self.assertFalse(result.ok)
        self.assertEqual(result.field, "commit")


class AncestryCheckTests(unittest.TestCase):
    """The rule that makes an in-tree bundle possible at all (#329)."""

    KEY = "00112233445566778899aabbccddeeff"

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.git("init", "-q")
        self.git("config", "user.email", "gate@lares.invalid")
        self.git("config", "user.name", "Gate Test")
        (self.root / "code.py").write_text("x = 1\n")
        self.git("add", "code.py")
        self.git("commit", "-q", "-m", "code")
        self.code_commit = self.git("rev-parse", "HEAD").stdout.strip()
        self.module = self.load_module()
        self.bundle = self.make_bundle("evidence/57", self.code_commit)
        self.git("add", "evidence")
        self.git("commit", "-q", "-m", "evidence")
        self.head = self.git("rev-parse", "HEAD").stdout.strip()

    def git(self, *args):
        result = subprocess.run(["git", *args], cwd=str(self.root), capture_output=True,
                                text=True, timeout=60, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        return result

    def load_module(self):
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "check_evidence_bundle", Path(__file__).resolve().parents[1] / "scripts"
            / "check_evidence_bundle.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        module.REPO_ROOT = self.root
        return module

    def make_bundle(self, directory, commit):
        document = build_bundle(feature="P00", commit=commit, metrics={}, replay="make bench",
                                known_limitations="none")
        write_bundle(str(self.root / directory), document, load_key(self.KEY))
        return self.root / directory

    def test_a_bundle_plus_evidence_only_commits_passes(self):
        ok, field, reason = self.module.ancestry("evidence/57", self.head)
        self.assertTrue(ok, (field, reason))

    def test_code_after_the_bundle_fails_as_evidence(self):
        (self.root / "code.py").write_text("x = 2\n")
        self.git("commit", "-qam", "later code")
        head = self.git("rev-parse", "HEAD").stdout.strip()
        ok, field, reason = self.module.ancestry("evidence/57", head)
        self.assertFalse(ok)
        self.assertEqual(field, "evidence")
        self.assertIn("code.py", reason)

    def test_a_head_this_checkout_lacks_fails_as_commit(self):
        # It used to substitute the checked-out commit. That substitution let
        # #361's bundle into `main` naming a commit the squash merge rewrote,
        # and the gate still reported a pass. An unanswerable question is a
        # failure.
        ok, field, reason = self.module.ancestry("evidence/57", "d" * 40)
        self.assertFalse(ok)
        self.assertEqual(field, "commit")
        self.assertIn("not in this checkout", reason)

    def test_a_bundle_from_a_divergent_history_fails_as_commit(self):
        self.git("checkout", "-q", "--orphan", "other")
        self.git("rm", "-rq", "--cached", ".")
        (self.root / "other.py").write_text("y = 1\n")
        self.git("add", "other.py")
        self.git("commit", "-q", "-m", "unrelated")
        other = self.git("rev-parse", "HEAD").stdout.strip()
        ok, field, reason = self.module.ancestry("evidence/57", other)
        self.assertFalse(ok)
        self.assertEqual(field, "commit")
        self.assertIn("not an ancestor", reason)

    def test_a_rename_out_of_the_code_into_the_bundle_is_not_evidence(self):
        # Without `--no-renames` this diff is one line under evidence/57, and a
        # deleted module would pass as evidence. The reviewer reproduced it on
        # git 2.43; the flag is the difference between the two answers.
        self.git("mv", "code.py", "evidence/57/code.py")
        self.git("commit", "-qm", "move code into the bundle")
        head = self.git("rev-parse", "HEAD").stdout.strip()
        ok, field, reason = self.module.ancestry("evidence/57", head)
        self.assertFalse(ok)
        self.assertEqual(field, "evidence")
        self.assertIn("code.py", reason)

    def test_a_bundle_without_a_commit_is_refused(self):
        (self.root / "evidence/57/bundle.json").write_text("{}")
        ok, field, reason = self.module.ancestry("evidence/57", self.head)
        self.assertFalse(ok)
        self.assertEqual(field, "commit")
        self.assertIn("does not name a commit", reason)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
