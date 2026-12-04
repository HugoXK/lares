"""The release job downloads only the artifacts it publishes.

`v0.1.0` failed in `Attach artifacts to the release` because a bare
`download-artifact` also fetched buildx's cache and that download flaked.
The job does not need the cache; naming the three artifacts decouples the
release from it.
"""
from pathlib import Path

WORKFLOW = Path(__file__).resolve().parents[1] / ".github/workflows/release.yml"


def test_release_downloads_the_three_named_artifacts() -> None:
    text = WORKFLOW.read_text(encoding="utf-8")
    release = text[text.index("  release:"):]
    assert "          name: dist\n" in release
    assert "          name: sbom\n" in release
    assert "          name: release-assets\n" in release


def test_release_never_downloads_every_artifact() -> None:
    text = WORKFLOW.read_text(encoding="utf-8")
    release = text[text.index("  release:"):]
    steps = release.split("- uses: actions/download-artifact@")[1:]
    assert steps, "no download steps found"
    for step in steps:
        head = step.split("      - ", 1)[0]
        assert "name:" in head, "a download step has no name:\n" + head
    assert "path: artifacts/\n" not in release
