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

Exit status is 1 when the gate fails, 0 only for an explicit skip, and each run
prints one ``evidence gate: pass|fail|skip (field)`` headline followed by the
reason. A runner without ``LARES_EVIDENCE_KEY`` fails closed; ``--allow-skip-key``
is the only way to record a skip instead, and CI never passes it.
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

from lares.ci_gate import (  # noqa: E402
    bundle_path,
    closed_issues,
    evidence_only,
    render,
    verdict,
)
from lares.evidence import KEY_ENV, KEY_FILE_ENV  # noqa: E402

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
        # Falling back to the checked-out commit here is how #361's bundle
        # reached `main` naming a commit the squash merge had rewritten: the
        # substitution was silent, and on `main` there is no PR to comment on.
        # A head this checkout cannot resolve means the question cannot be
        # asked, which is a failure, not a pass.
        return (
            False,
            "commit",
            f"the PR head `{head}` is not in this checkout, so the ancestry of "
            f"`{commit}` cannot be checked",
        )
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


def operator_key_present() -> bool:
    """Whether this environment can verify a bundle signature at all.

    Only the two documented variables count. A key passed inline to
    ``lares evidence verify`` cannot be seen from here, and guessing would turn
    "this runner has no secret" into "this bundle is bad".
    """

    return bool(
        (os.environ.get(KEY_ENV) or "").strip()
        or (os.environ.get(KEY_FILE_ENV) or "").strip()
    )


def on_actions() -> bool:
    """Whether this process is a GitHub Actions step (and may emit annotations)."""

    return (os.environ.get("GITHUB_ACTIONS") or "").strip().lower() == "true"


def key_line(body: str, required: Set[int], *, allow_skip: bool) -> str:
    """The no-key outcome: fail closed, or an explicit, warned-about skip."""

    named = ", ".join(f"#{number}" for number in sorted(required))
    path = bundle_path(body)
    where = f"the bundle at `{path}`" if path else "no bundle (the PR body names none)"
    if allow_skip:
        return (
            f"evidence gate: skip (key)\n"
            f"neither {KEY_ENV} nor {KEY_FILE_ENV} is set in this environment, so "
            f"{where} cannot be verified - {named} stay unverified and this run is "
            f"not evidence of verification. Skipped because --allow-skip-key was "
            f"passed; CI never passes it, so a green check there means the bundle "
            f"was actually verified."
        )
    return (
        f"evidence gate: fail (key)\n"
        f"neither {KEY_ENV} nor {KEY_FILE_ENV} is set in this environment, so "
        f"{where} cannot be verified - {named} stay unverified. The gate fails "
        f"closed because a check that verified nothing must not be green; rerun "
        f"where the key is available, or pass --allow-skip-key to record an "
        f"explicit skip instead of a verdict."
    )


def skip_annotation(body: str, required: Set[int]) -> str:
    """A one-line Actions warning, so the skipped run is visible in the PR UI."""

    named = ", ".join(f"#{number}" for number in sorted(required))
    path = bundle_path(body)
    where = f"`{path}`" if path else "no bundle"
    return (
        f"::warning title=evidence gate skipped (key)::"
        f"no {KEY_ENV}/{KEY_FILE_ENV} in this environment, so {where} was not "
        f"verified - {named} stay unverified (explicit --allow-skip-key)"
    )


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
    key_mode = parser.add_mutually_exclusive_group()
    key_mode.add_argument(
        "--require-key",
        action="store_true",
        help="fail when the operator key is absent (the default; kept for "
        "callers that already pass it)",
    )
    key_mode.add_argument(
        "--allow-skip-key",
        action="store_true",
        help="record an explicit skip, not a pass, when the operator key is "
        "absent; CI never passes this",
    )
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

    # The key decides whether a verdict is even possible, so it is asked before
    # `verdict()` rather than inside it: the pure function keeps deciding
    # pass/fail, and "this runner cannot verify anything" stops being reported
    # as a red gate on every PR that closes an audit:required card (#351).
    if required and not operator_key_present():
        print(key_line(body, required, allow_skip=args.allow_skip_key))
        if args.allow_skip_key:
            if on_actions():
                print(skip_annotation(body, required))
            return 0
        return 1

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
