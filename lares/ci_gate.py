"""The ``audit:required`` evidence gate (#329).

A PR that closes an issue labelled ``audit:required`` must point at a bundle
that verifies for the commit under test. Everything that decides *whether* the
gate applies and *what* it says lives here as a pure function: the workflow
shells out for the labels and for ``lares evidence verify``, and hands both in.
That keeps the decision testable over fixtures, with no network, no GitHub
token, and no git checkout.

    GateResult = verdict(body, required_numbers, verify)

``verify`` takes the bundle directory and returns ``(returncode, stderr)``, so
the tests can pass a stub instead of running a subprocess.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Callable, Collection, Iterable, List, Mapping, Optional, Sequence, Tuple

# ``Fixes #12``, ``Closes #12, #13``, ``Resolves #12`` - the forms the repo uses.
_CLOSER = re.compile(
    r"^\s*(?:fix(?:e[sd])?|close[sd]?|resolve[sd]?)\s*:?\s*(.+)$", re.IGNORECASE
)
_ISSUE = re.compile(r"#(\d+)")
_BUNDLE_LINE = re.compile(r"^\s*evidence-bundle\s*:\s*(\S.*?)\s*$", re.IGNORECASE | re.MULTILINE)
# ``evidence: commit: the bundle was built for ...`` - the field verify named.
_FIELD = re.compile(r"evidence\s*:\s*([a-z_]+)\s*:", re.IGNORECASE)

BUNDLE_KEYWORD = "Evidence-Bundle"
DEFAULT_FIELD = "bundle"


@dataclass(frozen=True)
class GateResult:
    """What the gate decided, and why - the message is printed as-is in CI."""

    ok: bool
    message: str
    field: str = ""
    required: bool = False

    @property
    def exit_code(self) -> int:
        return 0 if self.ok else 1


def closed_issues(body: str) -> List[int]:
    """Issue numbers the PR body says it closes, in the order written."""

    seen: List[int] = []
    for line in (body or "").splitlines():
        match = _CLOSER.match(line)
        if not match:
            continue
        for number in _ISSUE.findall(match.group(1)):
            value = int(number)
            if value not in seen:
                seen.append(value)
    return seen


def bundle_path(body: str) -> Optional[str]:
    """The directory named by the ``Evidence-Bundle: <dir>`` line, if any."""

    match = _BUNDLE_LINE.search(body or "")
    if not match:
        return None
    value = match.group(1).strip().strip("`").strip()
    return value or None


def body_from_event(payload: Mapping[str, Any]) -> str:
    """The PR body out of a ``pull_request`` event, tolerant of a bare payload."""

    pull_request = payload.get("pull_request") or {}
    body = pull_request.get("body") if isinstance(pull_request, Mapping) else None
    return body or ""


def field_of(stderr: str) -> str:
    """The field ``lares evidence verify`` named, or ``bundle`` when it named none."""

    match = _FIELD.search(stderr or "")
    return match.group(1).lower() if match else DEFAULT_FIELD


def evidence_only(paths: Iterable[str], directory: str) -> Tuple[bool, List[str]]:
    """True when every changed path lives under ``directory`` (#329).

    A bundle cannot attest to the commit that contains it, so the rule is: the
    bundle names one *code* commit, and everything between that commit and the
    PR head must be the bundle itself. This function is that second half, and
    it is the half that stops a stale bundle from being reused - if the diff
    touches code, it says so.
    """

    root = directory.strip().strip("/")
    if not root:
        return False, sorted(paths)
    prefix = root + "/"
    offenders = sorted(
        path for path in paths if path != root and not path.startswith(prefix)
    )
    return (not offenders), offenders


def verdict(
    body: str,
    required_numbers: Collection[int],
    verify: Callable[[str], Tuple[int, str]],
    ancestry: Optional[Callable[[str], Tuple[bool, str, str]]] = None,
) -> GateResult:
    """Decide whether this PR may merge.

    ``required_numbers`` are the closed issues that carry ``audit:required``;
    the caller resolves that from the API, because the decision must not depend
    on the network. A PR that closes none of them is a no-op: it exits 0
    without looking for a bundle, which is what lets the check be required
    from day one.
    """

    closed = closed_issues(body)
    required = sorted({number for number in closed if number in set(required_numbers)})
    if not required:
        return GateResult(
            ok=True,
            message="no audit:required issue is closed by this PR; evidence gate skipped",
            required=False,
        )

    named = ", ".join(f"#{number}" for number in required)
    path = bundle_path(body)
    if not path:
        return GateResult(
            ok=False,
            required=True,
            field=DEFAULT_FIELD,
            message=(
                f"this PR closes {named}, which requires an evidence bundle, but the body "
                f"has no `{BUNDLE_KEYWORD}: <dir>` line"
            ),
        )

    code, stderr = verify(path)
    if code != 0:
        field = field_of(stderr)
        detail = (stderr or "").strip().splitlines()
        reason = detail[-1] if detail else f"verify exited {code}"
        return GateResult(
            ok=False,
            required=True,
            field=field,
            message=(
                f"this PR closes {named}, which requires an evidence bundle, and "
                f"`{path}` does not verify: {reason}"
            ),
        )
    if ancestry is not None:
        ok, field, reason = ancestry(path)
        if not ok:
            return GateResult(
                ok=False,
                required=True,
                field=field,
                message=(
                    f"`{path}` verifies, but it does not attest to this PR's code: {reason}"
                ),
            )
    return GateResult(
        ok=True,
        required=True,
        message=f"evidence bundle `{path}` verifies for the commit under test ({named})",
    )


def render(result: GateResult) -> Sequence[str]:
    """The lines the job writes; the first is the headline a reviewer greps."""

    headline = "evidence gate: pass" if result.ok else f"evidence gate: fail ({result.field})"
    return (headline, result.message)
