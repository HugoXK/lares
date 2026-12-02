"""Textual lint of the release workflow (#71, P67).

This is a lint, not a proof. It reads the YAML as text and fails when one of
five invariants disappears, because those are the edits that are easy to make
and hard to notice:

1. the semver tag trigger;
2. write access to the OIDC token (trusted publishing and keyless signing);
3. no PyPI password or API token anywhere in the file;
4. both image platforms, ``linux/amd64`` and ``linux/arm64``;
5. ``publish-pypi`` depends on the CI ``gate`` job, so a tag cannot publish
   without the tests;
6. the GHCR write path: ``attest`` and ``sign`` carry ``packages: write`` and
   ``sign`` logs in to ``ghcr.io`` before ``cosign sign``, so the attestation
   and the signature are actually uploaded instead of failing at the registry.

It deliberately uses only the standard library: this repo has no PyYAML and
adding one to lint one file is not worth it. Anything a parser would catch
(indentation, schema, action inputs) is left to GitHub and to review.

    python3 scripts/check_release_workflow.py [path]

Exit 0 when every invariant holds, 1 with one line per failure, 2 when the
file cannot be read.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import List

DEFAULT_PATH = (
    Path(__file__).resolve().parents[1] / ".github" / "workflows" / "release.yml"
)

TAG_TRIGGER = re.compile(
    r"tags:\s*\[\s*'v\[0-9\]\+\.\[0-9\]\+\.\[0-9\]\+\*'\s*\]"
)
# A ``password:`` line is only a PyPI credential when it is not the token that
# logs in to GHCR for the signature upload (F2 of the #274 review).
PYPI_SECRET = re.compile(
    r"(?im)^\s*password\s*:(?!\s*\$\{\{\s*secrets\.GITHUB_TOKEN\s*\}\})|PYPI_TOKEN"
)
PLATFORMS = ("linux/amd64", "linux/arm64")


def job_block(text: str, name: str) -> str:
    """Return one 2-space-indented job block, or an empty string."""

    lines = text.splitlines()
    start = None
    for index, line in enumerate(lines):
        if re.match(rf"^  {re.escape(name)}:\s*$", line):
            start = index
            break
    if start is None:
        return ""
    end = len(lines)
    for index in range(start + 1, len(lines)):
        if re.match(r"^  [A-Za-z0-9_-]+:\s*$", lines[index]):
            end = index
            break
    return "\n".join(lines[start:end])


def failures(text: str) -> List[str]:
    problems: List[str] = []
    if not TAG_TRIGGER.search(text):
        problems.append(
            "the semver tag trigger (tags: ['v[0-9]+.[0-9]+.[0-9]+*']) is missing"
        )
    if "id-token: write" not in text:
        problems.append(
            "id-token: write is missing; trusted publishing and keyless signing need it"
        )
    if PYPI_SECRET.search(text):
        problems.append(
            "a PyPI password or API token appears in the workflow; use OIDC only"
        )
    for platform in PLATFORMS:
        if platform not in text:
            problems.append(f"the image platform {platform} is missing")
    for job, purpose in (
        ("attest", "push its attestation to GHCR"),
        ("sign", "upload the signature to GHCR"),
    ):
        block = job_block(text, job)
        if not block:
            problems.append(f"the {job} job is missing")
        elif not re.search(r"(?m)^\s+packages:\s*write\b", block):
            problems.append(f"the {job} job cannot {purpose}: packages: write is missing")
    sign = job_block(text, "sign")
    if sign and re.search(r"(?m)^\s+packages:\s*write\b", sign) and not re.search(
        r"(?m)^\s+- uses: docker/login-action@|docker login ghcr\.io", sign
    ):
        problems.append(
            "the sign job never logs in to ghcr.io, so cosign cannot upload the signature"
        )
    publish = job_block(text, "publish-pypi")
    if not publish:
        problems.append("the publish-pypi job is missing")
    elif not re.search(r"(?m)^\s+needs:\s*\[[^\]]*\bgate\b", publish):
        problems.append(
            "publish-pypi does not list gate in needs, so it could publish without CI"
        )
    return problems


def main(argv: List[str]) -> int:
    path = Path(argv[1]) if len(argv) > 1 else DEFAULT_PATH
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as error:
        print(f"error: cannot read {path}: {error}", file=sys.stderr)
        return 2
    problems = failures(text)
    if problems:
        for problem in problems:
            print(f"FAIL {problem}", file=sys.stderr)
        return 1
    print(
        f"OK {path}: tag trigger, OIDC, no PyPI secret, both platforms, gate first, "
        "GHCR write path"
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main(sys.argv))
