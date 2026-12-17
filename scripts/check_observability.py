#!/usr/bin/env python3
"""Fail when a checked-in dashboard or alert references an unknown metric."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ops.observability import check_assets  # noqa: E402


def main() -> int:
    problems = check_assets()
    for problem in problems:
        print(problem, file=sys.stderr)
    if problems:
        print(f"{len(problems)} observability asset problem(s)", file=sys.stderr)
        return 1
    print("observability assets are consistent with the emitted metrics")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
