"""P67: the release workflow keeps the invariants the release card promises.

`scripts/check_release_workflow.py` is a textual lint, not a proof. These
tests cover the lint itself: each invariant gets a mutated copy
that must fail, so a later edit cannot quietly weaken both the workflow and
the check that guards it.
"""

import os
import re
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORKFLOW = os.path.join(ROOT, ".github", "workflows", "release.yml")
CI_WORKFLOW = os.path.join(ROOT, ".github", "workflows", "ci.yml")
CHECKER = os.path.join(ROOT, "scripts", "check_release_workflow.py")
MAKEFILE = os.path.join(ROOT, "Makefile")


def run_checker(path):
    return subprocess.run(
        [sys.executable, CHECKER, path], capture_output=True, text=True
    )


class ReleaseWorkflowInvariantTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        with open(WORKFLOW, encoding="utf-8") as handle:
            self.text = handle.read()

    def mutate(self, old, new, count=1):
        self.assertIn(old, self.text, "mutation anchor is missing")
        path = os.path.join(self.tmp.name, "release.yml")
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(self.text.replace(old, new, count))
        return path

    def login_action(self):
        """The whole ghcr login `uses:` line, whatever its pin looks like.

        Anchored on the workflow itself instead of a literal tag, so
        re-pinning the action to a new commit sha (or back to a tag)
        cannot silently invalidate these mutation tests.
        """
        match = re.search(r"(?m)^.*docker/login-action@\S+.*$", self.text)
        self.assertIsNotNone(match, "login action anchor is missing")
        return match.group(0)

    def test_checker_passes_on_the_committed_workflow(self):
        result = run_checker(WORKFLOW)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_checker_fails_when_the_tag_trigger_disappears(self):
        path = self.mutate("    tags: ['v[0-9]+.[0-9]+.[0-9]+*']\n", "")
        result = run_checker(path)
        self.assertEqual(result.returncode, 1)
        self.assertIn("tag trigger", (result.stdout + result.stderr).lower())

    def test_checker_fails_when_oidc_token_write_disappears(self):
        path = self.mutate("id-token: write", "id-token: read", count=-1)
        result = run_checker(path)
        self.assertEqual(result.returncode, 1)
        self.assertIn("id-token: write", result.stdout + result.stderr)

    def test_checker_fails_on_a_pypi_password_or_token(self):
        path = os.path.join(self.tmp.name, "release.yml")
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(self.text + "\n# password: ${{ secrets.PYPI_TOKEN }}\n")
        result = run_checker(path)
        self.assertEqual(result.returncode, 1)
        self.assertIn("pypi", (result.stdout + result.stderr).lower())

    def test_checker_fails_when_one_image_platform_is_dropped(self):
        path = self.mutate("linux/amd64,linux/arm64", "linux/amd64")
        result = run_checker(path)
        self.assertEqual(result.returncode, 1)
        self.assertIn("arm64", result.stdout + result.stderr)

    def test_checker_fails_when_publish_stops_depending_on_the_ci_gate(self):
        path = self.mutate(
            "needs: [gate, build, attest, sign, stable]",
            "needs: [build, attest, sign, stable]",
        )
        result = run_checker(path)
        self.assertEqual(result.returncode, 1)
        self.assertIn("gate", result.stdout + result.stderr)

    def test_checker_fails_when_attest_cannot_push_to_ghcr(self):
        path = self.mutate(
            "      packages: write\n      id-token: write\n      attestations: write",
            "      id-token: write\n      attestations: write",
        )
        result = run_checker(path)
        self.assertEqual(result.returncode, 1)
        self.assertIn("packages: write", result.stdout + result.stderr)

    def test_checker_fails_when_sign_loses_registry_write(self):
        login = self.login_action()
        path = self.mutate(
            "      contents: read\n      packages: write\n      id-token: write\n"
            f"    steps:\n{login}",
            "      contents: read\n      packages: read\n      id-token: write\n"
            f"    steps:\n{login}",
        )
        result = run_checker(path)
        self.assertEqual(result.returncode, 1)
        self.assertIn("sign job", result.stdout + result.stderr)

    def test_checker_fails_when_sign_never_logs_in_to_ghcr(self):
        login = self.login_action()
        path = self.mutate(
            f"{login}\n        with:\n"
            "          registry: ghcr.io\n          username: ${{ github.actor }}\n"
            "          password: ${{ secrets.GITHUB_TOKEN }}\n",
            "",
        )
        result = run_checker(path)
        self.assertEqual(result.returncode, 1)
        self.assertIn("logs in to ghcr.io", result.stdout + result.stderr)

    def test_publish_is_guarded_by_a_stable_release_condition(self):
        self.assertIn(r"^v[0-9]+\.[0-9]+\.[0-9]+$", self.text)
        self.assertIn("needs.stable.outputs.stable == 'true'", self.text)
        self.assertRegex(
            self.text,
            r"(?s)publish-pypi:.*?if: needs\.stable\.outputs\.stable == 'true'",
        )

    def test_ci_workflow_exposes_a_callable_interface(self):
        with open(CI_WORKFLOW, encoding="utf-8") as handle:
            ci = handle.read()
        on_block = ci.split("jobs:", 1)[0]
        self.assertIn("workflow_call:", on_block)
        self.assertIn("uses: ./.github/workflows/ci.yml", self.text)

    def test_makefile_dry_run_is_local_only(self):
        with open(MAKEFILE, encoding="utf-8") as handle:
            makefile = handle.read()
        self.assertIn("release-dry-run:", makefile)
        target = makefile.split("release-dry-run:", 1)[1].split("\n\n", 1)[0]
        self.assertIn("check_release_workflow.py", target)
        self.assertNotIn("git tag", target)
        self.assertNotIn("pip install", target)
        self.assertNotIn("curl", target)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
