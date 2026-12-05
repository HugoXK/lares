#!/usr/bin/env python3
"""The ``audit:required`` evidence gate (#329).

A PR that closes an issue labelled ``audit:required`` must name an evidence
bundle with ``Evidence-Bundle: <dir>`` and that bundle must verify for the
commit under test. Everything that decides the outcome is
``lares.ci_gate.verdict``; this file is the shell that reads the three inputs
the pure function cannot get for itself:

* the PR body - ``PR_BODY``, ``PR_BODY_FILE``, or ``GITHUB_EVENT_PATH``;
* which closed issues carry ``audit:required`` - ``gh issue view --json labels``;
* whether the bundle verifies - ``python -m lares evidence verify --commit``.

It is runnable locally, which is the point:

    PR_BODY="$(cat body.md)" python3 scripts/check_evidence_bundle.py --required 329

Exit status is 1 when the gate fails, 0 otherwise, and each run prints one
``evidence gate: pass|fail (field)`` headline followed by the reason.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Optional, Sequence, Set, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lares.ci_gate import closed_issues, render, verdict  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
LABEL = "audit:required"


def read_body() -> str:
    """The PR body from the environment, a file, or the event payload."""

    if os.environ.get("PR_BODY"):
        return os.environ["PR_BODY"]
    if os.environ.get("PR_BODY_FILE"):
        return Path(os.environ["PR_BODY_FILE"]).read_text(encoding="utf-8")
    event = os.environ.get("GITHUB_EVENT_PATH")
    if event and Path(event).is_file():
        payload = json.loads(Path(event).read_text(encoding="utf-8"))
        pull_request = payload.get("pull_request") or {}
        return (pull_request.get("body") or "") if isinstance(pull_request, dict) else ""
    return ""


def labels_of(number: int, repo: str) -> Optional[Set[str]]:
    """Labels on one issue, or None when GitHub could not be asked."""

    if not repo:
        return None
    try:
        result = subprocess.run(
            ["gh", "issue", "view", str(number), "--repo", repo, "--json", "labels",
             "--jq", '[.labels[].name] | join(",")'],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    names = result.stdout.strip()
    return {name for name in names.split(",") if name} if names else set()


def _git(*arguments: str, cwd: Optional[Path] = None) -> str:
    """One git call, refusing to hide a failure behind empty output."""

    result = subprocess.run(
        ["git", *arguments],
        capture_output=True,
        text=True,
        cwd=str(cwd or REPO_ROOT),
        timeout=30,
        check=False,
    )
    if result.returncode != 0:
        detail = (result.stderr or result.stdout).strip().splitlines()
        raise RuntimeError(detail[-1] if detail else f"git {' '.join(arguments)} failed")
    return result.stdout.strip()


def resolve_parent_commit(
    path: str, head: str, *, cwd: Optional[Path] = None
) -> Tuple[Optional[str], Optional[str]]:
    """The commit a bundle-only head may pin, or the reason it may not.

    A bundle cannot pin the commit that adds it: the file's content would have
    to name the hash the content produces. The contract is that the head is a
    *bundle-only* commit on top of the commit the evidence is about. Anything
    else is refused, because then the signature would cover code the tree no
    longer contains.
    """

    root = Path(_git("rev-parse", "--show-toplevel", cwd=cwd)).resolve()
    try:
        relative = (root / path).resolve().relative_to(root).as_posix()
    except ValueError:
        return None, f"evidence: commit: `{path}` is outside the checkout at {root}"
    try:
        head_sha = _git("rev-parse", "HEAD", cwd=cwd).lower()
        parent = _git("rev-parse", "HEAD^", cwd=cwd).lower()
    except RuntimeError as error:
        return None, f"evidence: commit: {error}"
    expected = (head or "").strip().lower()
    if expected and head_sha != expected:
        return None, (
            f"evidence: commit: the checkout is {head_sha}, but the event head is "
            f"{expected}"
        )
    changed = [
        name
        # `--no-renames` is load-bearing: with default rename detection a file moved
    # out of the code into the bundle directory is reported only under its new
    # name, which is inside the allowed prefix, so the head would be accepted
    # even though the pinned tree lost code. Disabling detection reports the
    # deletion at its old path and the containment check refuses it.
    for name in _git(
        "diff", "--name-only", "--no-renames", parent, head_sha, cwd=cwd
    ).splitlines()
        if name
    ]
    prefix = relative.rstrip("/") + "/"
    outside = [name for name in changed if not name.startswith(prefix)]
    if outside:
        return None, (
            f"evidence: commit: the head also changes `{outside[0]}`, so it is not a "
            f"bundle-only commit on {parent}; commit the code first, then the bundle"
        )
    return parent, None


def verify(path: str, commit: str) -> Tuple[int, str]:
    """Run the real ``lares evidence verify`` and hand its output to the gate."""

    command = [sys.executable, "-m", "lares", "evidence", "verify", path]
    if commit:
        command += ["--commit", commit]
    result = subprocess.run(
        command, capture_output=True, text=True, cwd=str(REPO_ROOT), timeout=120, check=False
    )
    return result.returncode, result.stderr


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--required",
        type=int,
        action="append",
        default=[],
        help="issue number known to carry audit:required (repeatable); skips the API",
    )
    parser.add_argument("--commit", default=os.environ.get("GITHUB_SHA", ""))
    parser.add_argument(
        "--parent-commit",
        action="store_true",
        help=(
            "verify against HEAD's parent and require the head to change only the "
            "named bundle directory; a bundle cannot pin the commit that adds it"
        ),
    )
    parser.add_argument("--body", default=None, help="PR body file (default: environment)")
    args = parser.parse_args(argv)

    body = Path(args.body).read_text(encoding="utf-8") if args.body else read_body()
    closed = closed_issues(body)

    if args.required:
        required: Set[int] = set(args.required)
    else:
        repo = os.environ.get("GITHUB_REPOSITORY", "")
        required = set()
        for number in closed:
            labels = labels_of(number, repo)
            if labels is None:
                print(
                    f"evidence gate: fail (labels)\n"
                    f"cannot read the labels of #{number}: no `gh` or no token "
                    f"(GITHUB_REPOSITORY={repo or '<unset>'}), so the gate cannot tell "
                    f"whether it applies - refusing rather than skipping"
                )
                return 1
            if LABEL in labels:
                required.add(number)

    def verify_for(bundle: str) -> Tuple[int, str]:
        commit = args.commit
        if args.parent_commit:
            commit, error = resolve_parent_commit(bundle, args.commit)
            if error:
                return 1, error
        return verify(bundle, commit)

    result = verdict(body, required, verify_for)
    for line in render(result):
        print(line)
    return result.exit_code


if __name__ == "__main__":
    sys.exit(main())
