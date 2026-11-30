"""Fail when the suite is not clean under tracemalloc + -W error::ResourceWarning.

#111 cleaned up the leaked sqlite handles; #113 made the strict run green by hand.
Nothing enforced that property afterwards, so the leak class could come back
silently -- the guard existed as a command in a PR body, not as a gate (#114).

This script is the gate: it runs the unit suite exactly the way #113 verified it
(``-X tracemalloc=5 -W error::ResourceWarning ... -v``), reports how many
``ResourceWarning`` lines and ``unclosed file`` / ``unclosed database`` lines the
run produced, and exits non-zero when the suite fails or either count is not 0.
"""

import re
import subprocess
import sys
import tempfile
from pathlib import Path

COMMAND = [
    sys.executable,
    "-X", "tracemalloc=5",
    "-W", "error::ResourceWarning",
    "-m", "unittest", "discover", "-s", "tests", "-v",
]

# Tightened to "ResourceWarning:" so the gate's own summary line
# ("ResourceWarning count: N") is never counted as a leak.
WARNING_RE = re.compile(r"ResourceWarning:")
UNCLOSED_RE = re.compile(r"unclosed (?:file|database)")
FAILURE_PREFIXES = ("FAILED", "ERROR:")


def run_suite():
    """Run the strict suite and return ``(exit_code, combined_output)``."""

    with tempfile.TemporaryDirectory() as directory:
        log = Path(directory) / "strict-suite.log"
        with log.open("w", encoding="utf-8") as handle:
            code = subprocess.run(COMMAND, stdout=handle, stderr=subprocess.STDOUT).returncode
        return code, log.read_text(encoding="utf-8", errors="replace")


def counts(text):
    """Return how many warning and how many unclosed-handle lines the run made."""

    return len(WARNING_RE.findall(text)), len(UNCLOSED_RE.findall(text))


def main(argv):
    if argv:
        print("usage: check_resource_warnings.py", file=sys.stderr)
        return 2
    code, text = run_suite()
    warnings, unclosed = counts(text)
    lines = [line for line in text.splitlines() if line.strip()]
    for line in lines[-3:]:
        print(line)
    print("ResourceWarning count: %d" % warnings)
    print("unclosed count: %d" % unclosed)
    print("strict suite exit code: %d" % code)
    if code == 0 and warnings == 0 and unclosed == 0:
        return 0
    for line in lines:
        if WARNING_RE.search(line) or UNCLOSED_RE.search(line) or line.startswith(FAILURE_PREFIXES):
            print(line)
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
