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


def job_names(text):
    """Every 2-space-indented job name in the workflow file."""

    return re.findall(r"(?m)^  ([A-Za-z0-9_-]+):\s*$", text)


def needs_map(text):
    """Map each job name to the set of jobs its ``needs:`` list names."""

    lines = text.splitlines()
    starts = [
        (index, match.group(1))
        for index, line in enumerate(lines)
        for match in [re.match(r"^  ([A-Za-z0-9_-]+):\s*$", line)]
        if match
    ]
    bounds = [index for index, _ in starts] + [len(lines)]
    result = {}
    for position, (start, name) in enumerate(starts):
        block = "\n".join(lines[start:bounds[position + 1]])
        match = re.search(r"(?m)^\s+needs:\s*\[([^\]]*)\]", block)
        result[name] = (
            {item.strip() for item in match.group(1).split(",") if item.strip()}
            if match
            else set()
        )
    return result


def job_block(text, name):
    """One 2-space-indented job block, or ``""`` when the job is absent.

    The login helper used to scan the whole file, so adding a login in another
    job silently re-pointed the mutation tests at the wrong job. Scoping is
    the fix; the same helper lives in ``scripts/check_release_workflow.py``
    and both are deliberately tiny.
    """

    lines = text.splitlines()
    starts = [
        (index, match.group(1))
        for index, line in enumerate(lines)
        for match in [re.match(r"^  ([A-Za-z0-9_-]+):\s*$", line)]
        if match
    ]
    for position, (start, job) in enumerate(starts):
        if job != name:
            continue
        end = starts[position + 1][0] if position + 1 < len(starts) else len(lines)
        return "\n".join(lines[start:end])
    return ""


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

    def login_action(self, job="sign"):
        """The ghcr login `uses:` line of one job, whatever its pin looks like.

        Anchored on the workflow itself instead of a literal tag, so
        re-pinning the action to a new commit sha (or back to a tag) cannot
        silently invalidate these mutation tests. Scoped to one job: the
        ``attest`` job grew its own login for #342, and a file-wide first
        match would have pointed the sign mutations at the wrong job.
        """
        block = job_block(self.text, job)
        self.assertNotEqual(block, "", f"the {job} job is missing")
        match = re.search(r"(?m)^.*docker/login-action@\S+.*$", block)
        self.assertIsNotNone(match, f"login action anchor is missing in {job}")
        return match.group(0)

    def test_release_needs_excludes_pypi(self):
        """PyPI is a report, not a gate: the Release must not wait for it.

        The release planner reads GitHub Releases. When `release` needed
        `publish-pypi`, one refused upload (an expired trusted publisher, an
        index outage) skipped `gh release create` while the tag stayed, and the
        planner never advanced again.
        """

        needs = needs_map(self.text)
        self.assertEqual(needs["release"], {"build", "attest", "sign", "stable"})
        self.assertNotIn("publish-pypi", needs["release"])

    def test_every_needs_target_exists(self):
        """A `needs:` naming a job that is not in the file blocks the run."""

        names = set(job_names(self.text))
        self.assertIn("release", names)
        for job, targets in needs_map(self.text).items():
            for target in sorted(targets - names):
                self.fail(f"{job} needs {target}, which is not a job in this file")

    def test_pypi_result_reported_without_gating_release(self):
        """`publish-pypi` is depended on by a reporter, never by the Release."""

        needs = needs_map(self.text)
        dependants = {job for job, targets in needs.items() if "publish-pypi" in targets}
        self.assertEqual(dependants, {"report-pypi"})
        self.assertIn("publish-pypi", needs["report-pypi"])

        # And the lint catches the regression that started all this: putting
        # the upload back in front of the Release must fail, not pass quietly.
        path = self.mutate(
            "    needs: [build, attest, sign, stable]\n",
            "    needs: [build, attest, sign, stable, publish-pypi]\n",
        )
        result = run_checker(path)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("skips the GitHub Release", result.stderr)

    def test_quoted_needs_entries_do_not_hide_the_upload(self):
        """`needs: ['publish-pypi']` must fail the lint, not just the exact-set test.

        YAML lets a job id be quoted. A checker that only strips whitespace
        reads ``'publish-pypi'`` as a different id and exits 0, which is a pin
        that decorates rather than guards.
        """

        for entry in ("'publish-pypi'", '"publish-pypi"'):
            with self.subTest(entry=entry):
                path = self.mutate(
                    "    needs: [build, attest, sign, stable]\n",
                    f"    needs: [build, attest, sign, stable, {entry}]\n",
                )
                result = run_checker(path)
                self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
                self.assertIn("skips the GitHub Release", result.stderr)

        # Quoted guards are still guards: the check must not reward a style.
        path = self.mutate(
            "    needs: [build, attest, sign, stable]\n",
            "    needs: [ build , attest , sign , 'stable' , ]\n",
        )
        result = run_checker(path)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_checker_fails_when_release_needs_reformat_hides_stable(self):
        """Jobs, spacing and indentation are style; a dropped `stable` is not."""

        path = self.mutate(
            "    needs: [build, attest, sign, stable]\n",
            "    needs:\n      - build\n      - attest\n      - sign\n",
        )
        result = run_checker(path)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("stable", result.stdout + result.stderr)

    def _stable_decision_line(self):
        """The single `=~` line in the `stable` job that decides stability."""

        block = self.text.split("\n  stable:\n", 1)[1].split("\n  publish-pypi:\n", 1)[0]
        lines = [line.strip().removesuffix("; then").rstrip(";").rstrip() for line in block.splitlines() if "=~" in line]
        self.assertEqual(len(lines), 1, lines)
        return lines[0]

    def test_stable_compares_the_full_tag_ref(self):
        """`refs/heads/v0.2.0` and `refs/tags/v0.2.0` share a `ref_name` (#332)."""

        guard = (
            'if [[ "${GITHUB_REF_TYPE}" == "tag" && '
            '"${GITHUB_REF}" =~ ^refs/tags/v[0-9]+\\.[0-9]+\\.[0-9]+$ ]]'
        )
        decision_line = self._stable_decision_line()
        self.assertEqual(decision_line, guard)

        # (a) the short name is back: a branch named like a version is stable.
        path = self.mutate(
            guard,
            'if [[ "${GITHUB_REF_NAME}" =~ ^v[0-9]+\\.[0-9]+\\.[0-9]+$ ]]',
        )
        result = run_checker(path)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("GITHUB_REF", result.stdout + result.stderr)

        # (b) the full ref is compared without the `refs/tags/` anchor, so a
        # branch ref can match a tag-shaped suffix.
        path = self.mutate(
            '"${GITHUB_REF}" =~ ^refs/tags/v[0-9]+\\.[0-9]+\\.[0-9]+$',
            '"${GITHUB_REF}" =~ v[0-9]+\\.[0-9]+\\.[0-9]+$',
        )
        result = run_checker(path)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("refs/tags/", result.stdout + result.stderr)

        # (c) the dispatch input decides stability again: `version: v0.2.0`
        # from any branch publishes a stable Release (#336 reopened #332).
        path = self.mutate(
            guard,
            'if [[ "${VERSION}" =~ ^v[0-9]+\\.[0-9]+\\.[0-9]+$ ]]',
        )
        result = run_checker(path)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("VERSION", result.stdout + result.stderr)

    def test_publish_pypi_gate_is_pinned(self):
        """Deleting `publish-pypi`'s own `if:` must fail the lint (probe M4)."""

        # The first occurrence is `publish-pypi`'s; `release` keeps its own.
        path = self.mutate(
            "    if: needs.stable.outputs.stable == 'true'\n", "", count=1
        )
        result = run_checker(path)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("publish-pypi does not gate on stable", result.stdout + result.stderr)

    def test_a_branch_shaped_ref_is_not_stable(self):
        """`refs/heads/v0.2.0` must not satisfy the stable guard either."""

        path = self.mutate(
            '"${GITHUB_REF}" =~ ^refs/tags/v[0-9]+\\.[0-9]+\\.[0-9]+$',
            '"${GITHUB_REF}" =~ ^refs/heads/v[0-9]+\\.[0-9]+\\.[0-9]+$',
        )
        result = run_checker(path)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("refs/tags/", result.stdout + result.stderr)

    def test_a_dispatch_version_must_match_the_ref(self):
        """`inputs.version` may retry a tag, not name an arbitrary one (#336)."""

        guard = (
            'if [[ -n "${REQUESTED_VERSION}" && '
            '"${REQUESTED_VERSION}" != "${GITHUB_REF_NAME}" ]]; then\n'
            '            echo "::error::inputs.version'
        )
        self.assertIn(guard, self.text)
        path = self.mutate(
            guard,
            'if false; then\n            echo "::error::inputs.version',
        )
        result = run_checker(path)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("inputs.version", result.stdout + result.stderr)

    def test_release_is_named_after_the_ref_not_the_input(self):
        """`gh release create "${VERSION}"` would create a tag that may not exist."""

        path = self.mutate(
            'gh release create "${GITHUB_REF_NAME}" --verify-tag',
            'gh release create "${VERSION}" --verify-tag',
        )
        result = run_checker(path)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("GITHUB_REF_NAME", result.stdout + result.stderr)

    def test_report_pypi_always_is_pinned(self):
        """Deleting `if: always()` must fail the lint, not stay 18/18 green."""

        path = self.mutate("    if: always()\n", "")
        result = run_checker(path)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("report-pypi", result.stdout + result.stderr)

    def test_gh_release_create_verifies_the_tag(self):
        path = self.mutate('gh release create "${GITHUB_REF_NAME}" --verify-tag', 'gh release create "${GITHUB_REF_NAME}"')
        result = run_checker(path)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("--verify-tag", result.stdout + result.stderr)

    def test_release_guard_ignores_a_step_level_if(self):
        """A decoy step-level `if:` must not stand in for the job-level one."""

        path = os.path.join(self.tmp.name, "release.yml")
        text = self.text.replace(
            "    needs: [build, attest, sign, stable]\n"
            "    if: needs.stable.outputs.stable == 'true'\n",
            "    needs: [build, attest, sign, stable]\n    if: always()\n",
        )
        text = text.replace(
            "    steps:\n"
            "      - uses: actions/download-artifact@"
            "d3f86a106a0bac45b974a628896c90dbdf5c8093  # v4.3.0\n"
            "        with:\n"
            "          path: artifacts/\n",
            "    steps:\n"
            "      - if: needs.stable.outputs.stable == 'true'\n"
            "        uses: actions/download-artifact@"
            "d3f86a106a0bac45b974a628896c90dbdf5c8093  # v4.3.0\n"
            "        with:\n"
            "          path: artifacts/\n",
        )
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(text)
        result = run_checker(path)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("does not gate on stable", result.stdout + result.stderr)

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

    def test_the_attest_job_logs_in_before_pushing_to_the_registry(self):
        """#342: `push-to-registry` authenticates from its own runner.

        The login in `image`/`sign` is another job on another runner, so
        without this step the attestation dies after the build with
        'No credentials found for registry ghcr.io'. The step is a ``run:``
        line, not ``docker/login-action``, so it is matched inside the
        ``attest`` block — a file-wide search would be satisfied by the
        ``image`` job's login.
        """

        block = job_block(self.text, "attest")
        self.assertNotEqual(block, "", "the attest job is missing")
        self.assertIn("Log in to GHCR", block)
        self.assertIn("docker login ghcr.io", block)
        self.assertLess(
            block.index("Log in to GHCR"),
            block.index("push-to-registry: true"),
            "the attest job must log in before it pushes",
        )

        # Dropping the step must fail the lint, not just this test: the
        # regression #343 merged without a pin.
        start = block.index("      # `push-to-registry`")
        end = block.index("      - name: Attest the image digest")
        path = os.path.join(self.tmp.name, "release.yml")
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(self.text.replace(block, block[:start] + block[end:]))
        result = run_checker(path)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("attest job never logs in", result.stderr)

    def test_the_attest_login_must_precede_the_push(self):
        """A login placed after the push authenticates nothing."""

        block = job_block(self.text, "attest")
        start = block.index("      # `push-to-registry`")
        end = block.index("      - name: Attest the image digest")
        moved = block[:start] + block[end:] + "\n" + block[start:end].rstrip("\n")
        path = os.path.join(self.tmp.name, "release.yml")
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(self.text.replace(block, moved))
        result = run_checker(path)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("after it pushes", result.stderr)

    def test_release_is_guarded_by_the_stable_job(self):
        """#332: an rc tag or a branch dispatch must not create a Release.

        `needs` alone is not the guard: on a branch dispatch `stable` still runs
        and emits `stable=false`, so the `if:` is load-bearing too. All three
        removals must fail the lint, or the pin is hollow.
        """

        needs = needs_map(self.text)
        self.assertIn("stable", needs["release"])
        self.assertRegex(
            self.text,
            r"(?s)release:.*?needs: \[build, attest, sign, stable\]"
            r".*?if: needs\.stable\.outputs\.stable == 'true'",
        )

        # (a) `stable` leaves `needs`.
        path = self.mutate(
            "    needs: [build, attest, sign, stable]\n",
            "    needs: [build, attest, sign]\n",
        )
        result = run_checker(path)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("stable", result.stdout + result.stderr)

        # (b) the need stays, the `if:` goes. `stable` is still all over the
        # file (the `stable` job, `publish-pypi`), so only a job-scoped
        # assertion can catch this one.
        path = self.mutate(
            "    needs: [build, attest, sign, stable]\n"
            "    if: needs.stable.outputs.stable == 'true'\n",
            "    needs: [build, attest, sign, stable]\n",
        )
        result = run_checker(path)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("does not gate on stable", result.stdout + result.stderr)

        # (c) both removals together, the shape the blocking head had.
        path = self.mutate(
            "    needs: [build, attest, sign, stable]\n"
            "    if: needs.stable.outputs.stable == 'true'\n",
            "    needs: [build, attest, sign]\n",
        )
        result = run_checker(path)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("stable", result.stdout + result.stderr)

        # (d) a condition that is present but unconditional must still fail.
        path = self.mutate(
            "    needs: [build, attest, sign, stable]\n"
            "    if: needs.stable.outputs.stable == 'true'\n",
            "    needs: [build, attest, sign, stable]\n    if: always()\n",
        )
        result = run_checker(path)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("does not gate on stable", result.stdout + result.stderr)

    def test_checker_accepts_an_equivalently_spelled_release_gate(self):
        """Quoting and `${{ }}` wrapping are style, not a weaker guard."""

        path = self.mutate(
            "    needs: [build, attest, sign, stable]\n"
            "    if: needs.stable.outputs.stable == 'true'\n",
            "    needs: [build, attest, sign, stable]\n"
            '    if: ${{ needs.stable.outputs.stable == "true" }}\n',
        )
        result = run_checker(path)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_checker_reads_needs_written_as_a_block_sequence(self):
        """A reformat to `needs:` + `- job` lines must not hide `publish-pypi`."""

        path = self.mutate(
            "    needs: [build, attest, sign, stable]\n",
            "    needs:\n      - build\n      - attest\n      - sign\n"
            "      - stable\n      - publish-pypi\n",
        )
        result = run_checker(path)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("skips the GitHub Release", result.stderr)

    def test_publish_is_guarded_by_a_stable_release_condition(self):
        self.assertIn(r"^refs/tags/v[0-9]+\.[0-9]+\.[0-9]+$", self.text)
        self.assertIn("needs.stable.outputs.stable == 'true'", self.text)
        self.assertRegex(
            self.text,
            r"(?s)publish-pypi:.*?if: needs\.stable\.outputs\.stable == 'true'",
        )

    def test_stable_job_decides_from_the_ref_not_a_name(self):
        block = self.text.split("\n  stable:\n", 1)[1].split("\n  publish-pypi:\n", 1)[0]
        self.assertIn("GITHUB_REF_TYPE", block)
        self.assertIn('"tag"', block)
        self.assertIn("${GITHUB_REF}", block)
        for line in block.splitlines():
            if "=~" in line:
                self.assertNotIn("GITHUB_REF_NAME", line)
                self.assertNotIn("VERSION", line)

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
