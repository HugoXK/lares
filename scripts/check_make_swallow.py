"""Fail when a gating Makefile recipe swallows failures with a ``||`` fallback.

``make lint`` / ``make coverage`` must fail when the underlying tool fails. A
``||`` fallback turns that failure into exit 0 -- how #95/#126 stayed green for
weeks -- so this guard is the CI-side check that the swallow cannot come back
silently.

Deliberately narrow: only the ``lint`` and ``coverage`` recipes are scanned, and
only the ``||`` form is recognised. ``; true``, ``cmd ; true`` and a
``-``-prefixed recipe line (make's ignore-error prefix) are known blind spots,
documented in CONTRIBUTING.md. Recipe lines whose first non-blank character is
``#`` are comments and are ignored -- a comment that merely mentions ``|| echo``
must not fail the build.
"""

import re
import sys
from pathlib import Path
from typing import Iterable, List

DEFAULT_TARGETS = ("lint", "coverage")
TARGET_RE = re.compile(r"^([A-Za-z0-9_.-]+):")


def swallowed_recipes(
    makefile: str, targets: Iterable[str] = DEFAULT_TARGETS
) -> List[str]:
    """Return ``target:line: recipe`` for gating recipes with a ``||`` fallback."""

    wanted = set(targets)
    current = None
    findings = []
    for number, raw in enumerate(makefile.splitlines(), start=1):
        match = TARGET_RE.match(raw)
        if match:
            current = match.group(1)
            continue
        if current not in wanted or not raw.startswith("\t"):
            continue
        recipe = raw[1:].strip()
        if not recipe or recipe.startswith("#"):
            continue
        if "||" in recipe:
            findings.append(f"{current}:{number}: {recipe}")
    return findings


def main(argv: List[str]) -> int:
    paths = argv or ["Makefile"]
    problems = []
    for path in paths:
        problems.extend(
            swallowed_recipes(Path(path).read_text(encoding="utf-8"))
        )
    if problems:
        print(
            "::error::make lint / make coverage must not swallow failures "
            "with '||'"
        )
        for problem in problems:
            print(problem)
        return 1
    print("lint/coverage recipes have no '||' fallback")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
