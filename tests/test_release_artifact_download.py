"""The release job downloads only the artifacts it publishes.

`v0.1.0` failed in `Attach artifacts to the release` because a bare
`download-artifact` also fetched buildx's cache and that download flaked.
The job does not need the cache; naming the three artifacts decouples the
release from it.

These are a ``unittest.TestCase``, not bare functions: ``unittest discover``
collects classes only, so the function form ran zero tests while the module
still exited 0 — a vacuous pass that pinned nothing.
"""
import re
import unittest
from pathlib import Path

WORKFLOW = Path(__file__).resolve().parents[1] / ".github/workflows/release.yml"
DOWNLOAD = "- uses: actions/download-artifact@"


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


class ReleaseArtifactDownloadTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text = WORKFLOW.read_text(encoding="utf-8")
        cls.release = job_block(cls.text, "release")

    def test_the_release_job_is_present(self):
        self.assertNotEqual(self.release, "", "the release job is missing")

    def test_release_downloads_the_three_named_artifacts(self):
        for name in ("dist", "sbom", "release-assets"):
            self.assertIn(
                f"          name: {name}\n",
                self.release,
                f"the release job does not download {name!r} by name",
            )

    def test_release_never_downloads_every_artifact(self):
        steps = self.release.split(DOWNLOAD)[1:]
        self.assertTrue(steps, "no download steps found")
        for step in steps:
            head = step.split("      - ", 1)[0]
            self.assertIn("name:", head, "a download step has no name:\n" + head)
        self.assertNotIn("path: artifacts/\n", self.release)
