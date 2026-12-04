"""Textual lint of the release workflow (#71, P67).

This is a lint, not a proof. It reads the YAML as text and fails when one of
ten invariants disappears, because those are the edits that are easy to make
and hard to notice:

1. the semver tag trigger;
2. write access to the OIDC token (trusted publishing and keyless signing);
3. no PyPI password or API token anywhere in the file;
4. both image platforms, ``linux/amd64`` and ``linux/arm64``;
5. ``publish-pypi`` depends on the CI ``gate`` job, so a tag cannot publish
   without the tests;
6. the GHCR write path: ``attest`` and ``sign`` carry ``packages: write`` and
   each logs in to ``ghcr.io`` on its own runner before it pushes —
   ``attest`` before ``push-to-registry``, ``sign`` before ``cosign sign`` —
   so the attestation and the signature are actually uploaded instead of
   failing at the registry;
7. the release boundary: ``release`` needs ``build``/``attest``/``sign`` and
   ``stable`` and never ``publish-pypi``, and its own body carries
   ``if: needs.stable.outputs.stable == 'true'`` (the condition is what stops
   an rc tag or a branch dispatch), and a ``report-pypi`` job needs the upload,
   so a refused PyPI publish is visible without skipping the GitHub Release the
   planner reads;
8. the stable boundary: the ``stable`` job decides from the ref class —
   ``GITHUB_REF_TYPE == 'tag'`` and ``GITHUB_REF`` matching
   ``^refs/tags/vX.Y.Z$`` — and never from ``VERSION`` or ``github.ref_name``.
   ``github.ref_name`` is ``v0.2.0`` for both ``refs/tags/v0.2.0`` and
   ``refs/heads/v0.2.0``, and ``VERSION`` is a dispatch input, so neither can
   decide stability;
9. ``gh release create "${GITHUB_REF_NAME}" --verify-tag``, so a Release is
   named after the ref and cannot invent a tag;
10. ``report-pypi`` carries ``if: always()``, so a failed or skipped upload is
    reported instead of vanishing with the job;
11. ``inputs.version`` is accepted only when it equals ``GITHUB_REF_NAME``; a
    dispatch may retry a tag, not name an arbitrary one.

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
from typing import List, Optional, Set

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


def job_header(text: str, name: str) -> str:
    """Everything in a job up to its ``steps:``, so step keys are not job keys.

    A step-level ``if:`` must not be able to stand in for the job-level one:
    that is how a decoy could satisfy invariant 7 while the job ran anyway.
    """

    block = job_block(text, name)
    lines = block.splitlines()
    for index, line in enumerate(lines):
        if re.match(r"^    steps:\s*$", line):
            return "\n".join(lines[:index])
    return block


def _job_id(raw: str) -> str:
    """Normalise one ``needs:`` entry: quotes, whitespace, trailing commas."""

    return raw.strip().strip("'\"").strip().lower()


def needs_of(text: str, name: str) -> Optional[Set[str]]:
    """Return the set of jobs in one job's ``needs:`` list, or None.

    Both spellings are read, the inline list and the block sequence, because a
    reformat must not be able to hide a dependency from this lint.
    """

    header = job_header(text, name)
    if not header:
        return None
    lines = header.splitlines()
    for index, line in enumerate(lines):
        match = re.match(r"^\s+needs:\s*\[([^\]]*)\]\s*$", line)
        if match:
            return {
                item
                for item in (_job_id(part) for part in match.group(1).split(","))
                if item
            }
        if re.match(r"^\s+needs:\s*$", line):
            items: Set[str] = set()
            for follow in lines[index + 1 :]:
                item = re.match(r"^\s+-\s*(\S+)\s*$", follow)
                if not item:
                    break
                items.add(_job_id(item.group(1)))
            return {value for value in items if value}
    return None


def _normalise_expression(value: str) -> str:
    """Flatten one ``if:`` expression so quoting and spacing cannot hide it."""

    value = value.strip()
    value = re.sub(r"^\$\{\{\s*|\s*\}\}$", "", value)
    return re.sub(r"\s+", "", value.replace('"', "'"))


# ``needs.stable.outputs.stable == 'true'`` in every spelling that means it.
RELEASE_GATE = "needs.stable.outputs.stable=='true'"
# The full tag ref, so a branch named ``v0.2.0`` is not mistaken for a tag.
TAG_REF_PATTERN = r"^refs/tags/v[0-9]+\.[0-9]+\.[0-9]+$"


def _job_level_if(text: str, name: str) -> Optional[str]:
    """The job's own ``if:`` (four-space indent), normalised, or None."""

    for line in job_header(text, name).splitlines():
        match = re.match(r"^    if:\s*(.+?)\s*$", line)
        if match:
            return _normalise_expression(match.group(1))
    return None


def gates_on_stable(text: str, name: str = "release") -> bool:
    """True when that job body carries the stable condition, not just ``stable``.

    Scoped on purpose: ``stable`` also appears in the ``publish-pypi`` job and
    in the ``stable`` job itself, so a file-wide search passes on the very head
    that created the hole (#332). Only the job-level ``if:`` counts.
    """

    return _job_level_if(text, name) == RELEASE_GATE


def _flat(line: str) -> str:
    return re.sub(r"\s+", "", line).replace('"', "").replace("'", "")


def stable_compares_the_tag_ref(text: str) -> bool:
    """True when ``stable`` decides from the tag ref class, not from a name.

    ``github.ref_name`` is ``v0.2.0`` for both ``refs/tags/v0.2.0`` and
    ``refs/heads/v0.2.0``, and ``VERSION`` is ``inputs.version || ref_name``;
    either one as the decision variable reopens the hole #332 closed.
    """

    block = job_block(text, "stable")
    if not block:
        return False
    if "GITHUB_REF_TYPE" not in block or 'tag' not in block:
        return False
    for line in block.splitlines():
        if "=~" not in line:
            continue
        flat = _flat(line)
        if "VERSION" in flat or "GITHUB_REF_NAME" in flat:
            return False
        if "${GITHUB_REF}" not in flat:
            return False
        if TAG_REF_PATTERN in flat:
            return True
    return False


def stable_rejects_a_foreign_version_input(text: str) -> bool:
    """True when a dispatch ``version`` must equal the ref name or fail closed.

    #336 let a dispatch name the tag, which also let it name a tag that does not
    exist and have ``stable`` accept it. The input may retry a tag; it must not
    choose one.
    """

    block = job_block(text, "stable")
    if not block:
        return False
    for line in block.splitlines():
        flat = _flat(line)
        if "REQUESTED_VERSION" not in flat and "inputs.version" not in flat:
            continue
        if "!=" in flat and "${GITHUB_REF_NAME}" in flat:
            return "exit1" in _flat(block) or "exit 1" in block
    return False


def publish_is_guarded(text: str) -> bool:
    """``publish-pypi`` must not publish from a non-stable ref either."""

    return _job_level_if(text, "publish-pypi") == RELEASE_GATE


def report_pypi_always_runs(text: str) -> bool:
    """The reporter exists to make a failed *or skipped* upload visible."""

    return _job_level_if(text, "report-pypi") == "always()"


def release_verifies_the_tag(text: str) -> bool:
    """The Release is named after the ref and ``--verify-tag`` refuses a ghost.

    Naming it after ``VERSION`` would let a dispatch create a Release for a tag
    that does not exist; ``--verify-tag`` is the second line of that defence.
    """

    block = job_block(text, "release")
    match = re.search(r"gh release create[^\n]*", block)
    if match is None:
        return False
    line = match.group(0)
    return "--verify-tag" in line and "${GITHUB_REF_NAME}" in line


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
    # The attestation was unpinned: without a login on its own runner,
    # ``push-to-registry`` dies with 'No credentials found for registry
    # ghcr.io' after a successful build (#342, review of #343).
    attest = job_block(text, "attest")
    if attest and re.search(r"(?m)^\s+packages:\s*write\b", attest):
        login = re.search(
            r"(?m)^\s+- uses: docker/login-action@|docker login ghcr\.io", attest
        )
        push_at = attest.find("push-to-registry:")
        if login is None:
            problems.append(
                "the attest job never logs in to ghcr.io, so push-to-registry "
                "fails with 'No credentials found for registry ghcr.io'"
            )
        elif push_at >= 0 and login.start() > push_at:
            problems.append(
                "the attest job logs in to ghcr.io after it pushes the "
                "attestation, so the push is still unauthenticated"
            )
    publish = job_block(text, "publish-pypi")
    if not publish:
        problems.append("the publish-pypi job is missing")
    elif not re.search(r"(?m)^\s+needs:\s*\[[^\]]*\bgate\b", publish):
        problems.append(
            "publish-pypi does not list gate in needs, so it could publish without CI"
        )
    # 7. PyPI is a report, not a gate. The release planner reads GitHub
    # Releases, so a refused upload must not be able to skip the Release.
    release_needs = needs_of(text, "release")
    if release_needs is None:
        problems.append("the release job is missing or has no needs list")
    elif "publish-pypi" in release_needs:
        problems.append(
            "release needs publish-pypi, so a PyPI refusal skips the GitHub Release"
        )
    else:
        missing = {"build", "attest", "sign", "stable"} - release_needs
        if missing:
            problems.append(
                "release does not need " + ", ".join(sorted(missing))
            )
    if not gates_on_stable(text):
        problems.append(
            "the release job does not gate on stable, so an rc tag or a branch "
            "dispatch creates a Release the planner then treats as published"
        )
    reporter_needs = needs_of(text, "report-pypi")
    if reporter_needs is None:
        problems.append(
            "the report-pypi job is missing, so a failed upload is invisible"
        )
    elif "publish-pypi" not in reporter_needs:
        problems.append("report-pypi does not need publish-pypi")
    if not publish_is_guarded(text):
        problems.append(
            "publish-pypi does not gate on stable, so an rc tag or a branch "
            "dispatch can upload to the index"
        )
    if not stable_compares_the_tag_ref(text):
        problems.append(
            "the stable job does not decide from GITHUB_REF_TYPE == tag and "
            "GITHUB_REF against ^refs/tags/vX.Y.Z$, so a dispatch VERSION (or a "
            "branch named like a version) is treated as a stable tag"
        )
    if not stable_rejects_a_foreign_version_input(text):
        problems.append(
            "the stable job does not reject an inputs.version that differs from "
            "the ref name, so a dispatch can publish an arbitrary tag"
        )
    if not report_pypi_always_runs(text):
        problems.append(
            "report-pypi does not run with if: always(), so a failed or skipped "
            "upload never reaches the run summary"
        )
    if not release_verifies_the_tag(text):
        problems.append(
            "gh release create is not `--verify-tag` on ${GITHUB_REF_NAME}, so a "
            "Release can be named after a tag that does not exist"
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
        "GHCR write path, PyPI reported not gated"
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main(sys.argv))
