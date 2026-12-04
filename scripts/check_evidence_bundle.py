#!/usr/bin/env python3
"""The ``audit:required`` evidence gate (#329).

A PR that closes an issue labelled ``audit:required`` must name an evidence
bundle with ``Evidence-Bundle: <dir>`` and that bundle must verify for the
commit under test. Everything that decides the outcome is
``lares.ci_gate.verdict``; this file is the shell that reads the three inputs
the pure function cannot get for itself:

* the PR body - ``PR_BODY``, ``PR_BODY_FILE``, or ``GITHUB_EVENT_PATH``;
* which closed issues carry ``audit:required`` - ``gh issue view --json labels``;
* whether the bundle verifies - ``python -m lares evidence verify --commit``;
* whether it attests to code the PR actually has - the attested commit must
  be an ancestor of the PR head, and the diff between them must be evidence
  only, because a bundle cannot attest to the commit that contains it.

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

from lares.ci_gate import closed_issues, evidence_only, render, verdict  # noqa: E402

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


def verify(path: str, commit: str) -> Tuple[int, str]:
    """Run the real ``lares evidence verify`` and hand its output to the gate."""

    command = [sys.executable, "-m", "lares", "evidence", "verify", path]
    if commit:
        command += ["--commit", commit]
    result = subprocess.run(
        command, capture_output=True, text=True, cwd=str(REPO_ROOT), timeout=120, check=False
    )
    return result.returncode, result.stderr


def bundle_commit(path: str) -> Optional[str]:
    """The commit the bundle says it was built for, or None if unreadable."""

    try:
        document = json.loads((REPO_ROOT / path / "bundle.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    commit = document.get("commit") if isinstance(document, dict) else None
    return commit if isinstance(commit, str) and commit else None


def git(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", *args], capture_output=True, text=True, cwd=str(REPO_ROOT),
        timeout=60, check=False,
    )


def checked_out_head() -> str:
    """The commit this job actually has, which is the only one git can answer about."""

    return git("rev-parse", "HEAD").stdout.strip()


def ancestry(path: str, head: str) -> Tuple[bool, str, str]:
    """Did this bundle attest to code the PR still has, and only that code?"""

    commit = bundle_commit(path)
    if commit is None:
        return False, "commit", f"`{path}/bundle.json` does not name a commit"
    if not head:
        return (
            False,
            "commit",
            "no PR head commit to compare against (set GITHUB_SHA or --commit)",
        )
    if commit == head:
        # Nothing sits between the attested commit and the head, which is the
        # best a bundle can do; it also keeps the gate usable outside a git
        # checkout, where ancestry cannot be asked at all.
        return True, "", ""
    if git("rev-parse", "--verify", "--quiet", f"{head}^{{commit}}").returncode != 0:
        # The event's sha can name an object this checkout does not have: a
        # `pull_request` run is checked out at whatever the workflow asked for,
        # and the merge ref is a different commit from the head. Comparing
        # against the commit that is actually here is the honest question, and
        # it is strictly narrower - the diff still has to be evidence only.
        checked_out = checked_out_head()
        if not checked_out:
            return (
                False,
                "commit",
                f"neither `{head}` nor the checked-out commit is available to git",
            )
        print(
            f"evidence gate: `{head}` is not in this checkout; comparing against the "
            f"checked-out commit `{checked_out}` instead",
            file=sys.stderr,
        )
        head = checked_out
    if git("rev-parse", "--verify", "--quiet", f"{commit}^{{commit}}").returncode != 0:
        return (
            False,
            "commit",
            f"`{commit}` is not in this checkout, so its ancestry cannot be checked",
        )
    ancestor = git("merge-base", "--is-ancestor", commit, head)
    if ancestor.returncode not in (0, 1):
        # 1 means "no"; anything else means git could not answer, and calling
        # that "not an ancestor" would hide a broken checkout behind a verdict.
        detail = (ancestor.stderr or "").strip().splitlines()
        return (
            False,
            "commit",
            f"git could not compare `{commit}` with `{head}`: "
            f"{detail[-1] if detail else f'exit {ancestor.returncode}'}",
        )
    if ancestor.returncode == 1:
        return False, "commit", f"`{commit}` is not an ancestor of the PR head `{head}`"
    # Rename detection would report a file moved *out* of the code and *into*
    # the bundle by its destination only, so `evidence_only` would see one
    # evidence path and call a deleted module evidence. `--no-renames` reports
    # both sides, which is the question being asked.
    changed = git("diff", "--name-only", "--no-renames", f"{commit}..{head}").stdout.splitlines()
    ok, offenders = evidence_only(changed, path)
    if not ok:
        shown = ", ".join(offenders[:5]) + (" ..." if len(offenders) > 5 else "")
        return (
            False,
            "evidence",
            f"code changed after `{commit}`: {shown} - rebuild the bundle on the code "
            f"under review, or move those changes back before it",
        )
    return True, "", ""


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

    result = verdict(
        body,
        required,
        lambda path: verify(path, bundle_commit(path) or args.commit),
        ancestry=lambda path: ancestry(path, args.commit),
    )
    for line in render(result):
        print(line)
    return result.exit_code


if __name__ == "__main__":
    sys.exit(main())
