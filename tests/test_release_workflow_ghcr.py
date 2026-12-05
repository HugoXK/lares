"""Release blockers that fire before a tag produces any artifact.

The first `v0.1.0` run died twice: GHCR rejects an uppercase owner in the
repository name, and the SBOM step wrote into a directory that did not exist.
These are textual invariants because both failures happen before any Python
code under test can be imported.

They are a ``unittest.TestCase`` rather than bare functions: ``unittest
discover`` collects classes only, so a function module ran zero tests while
`python3 tests/test_release_workflow_ghcr.py` still exited 0 — a vacuous pass
that let the workflow drift from its own assertions.
"""
import re
import unittest
from pathlib import Path

WORKFLOW = Path(__file__).resolve().parents[1] / ".github/workflows/release.yml"


def job_block(text, name):
    """One 2-space-indented job block, or ``""`` when the job is absent."""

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


class ReleaseWorkflowGhcrTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text = WORKFLOW.read_text(encoding="utf-8")

    def test_ghcr_repository_name_is_lowercased(self):
        text = self.text
        # GHCR rejects an uppercase owner; the image tag, attestation subject
        # and signature must all name the same computed repository.
        self.assertNotIn("ghcr.io/${{ github.repository }}", text)
        self.assertIn("ghcr.io/${GITHUB_REPOSITORY,,}", text)
        self.assertIn("tags: ${{ steps.meta.outputs.name }}:${{ env.VERSION }}", text)
        self.assertIn("subject-name: ${{ steps.meta.outputs.name }}", text)

    def test_sbom_directory_exists_before_cyclonedx_writes_it(self):
        text = self.text
        index = text.index("cyclonedx-py environment")
        self.assertIn("mkdir -p sbom", text[:index])

    def test_a_dispatch_may_retry_a_tag_not_name_one(self):
        text = self.text
        # `VERSION` still names the image; it must not decide stability, and
        # the input is accepted only when it is the ref's own name.
        self.assertIn("VERSION: ${{ inputs.version || github.ref_name }}", text)
        self.assertIn('gh release create "${GITHUB_REF_NAME}" --verify-tag', text)
        self.assertIn(
            'if [[ "${GITHUB_REF_TYPE}" == "tag" && '
            '"${GITHUB_REF}" =~ ^refs/tags/v[0-9]+\\.[0-9]+\\.[0-9]+$ ]]',
            text,
        )
        self.assertIn('"${REQUESTED_VERSION}" != "${GITHUB_REF_NAME}"', text)
        self.assertNotIn('if [[ "${VERSION}" =~ ^v[0-9]+\\.[0-9]+\\.[0-9]+$ ]]', text)

    def test_image_attestation_logs_in_before_pushing_to_the_registry(self):
        """#342: `push-to-registry` authenticates from its own runner.

        The login is a ``run:`` step here, not ``docker/login-action``, so it
        is matched by text inside the ``attest`` job only — a file-wide search
        would be satisfied by the ``image`` job's own login at ``:82``.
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
