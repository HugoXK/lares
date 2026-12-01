"""Fail when the suite is not clean under tracemalloc + -W error::ResourceWarning.

#111 cleaned up the leaked sqlite handles; #113 made the strict run green by hand.
Nothing enforced that property afterwards, so the leak class could come back
silently -- the guard existed as a command in a PR body, not as a gate (#114).

This script is the gate: it runs the unit suite exactly the way #113 verified it
(``-X tracemalloc=5 -W error::ResourceWarning ... -v``), reports how many
``ResourceWarning`` lines and ``unclosed file`` / ``unclosed database`` lines the
run produced, and exits non-zero when the suite fails or either count is not 0.

#171: on Python 3.11/3.12 the ``_sqlite3`` binary emits no ``ResourceWarning`` for
an unclosed ``sqlite3.Connection``, so zero warning lines is not evidence of zero
leaks. The gate states what this interpreter cannot observe -- measured by running
a probe, never read from a version table -- so a green rail on those versions is
honest instead of reassuring. ``--self-test`` runs only that measurement.

Measured matrix for the probe (Lares Test, Docker images, same ``-W`` flags):
3.11/3.12 -> 0 (no warning text at all), 3.13+ -> 1
(``ResourceWarning: unclosed database in <sqlite3.Connection ...>``). ``--self-test``
is deliberately not wired into ``make ci``: on 3.13+ it reports that leak by design.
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
BLOCK_HEADERS = ("FAIL:", "ERROR:")
SEPARATOR_RE = re.compile(r"^=+$")

# The leak class this gate can be blind to: on 3.11/3.12 an unclosed
# ``sqlite3.Connection`` warns on no interpreter, so the probe is silent there.
PROBE = """\
import sqlite3

connection = sqlite3.connect(":memory:")
print("probe: sqlite3.Connection left open")
"""
GAP_SUBJECT = "sqlite3.Connection unclosed"


def failure_blocks(text):
    """Return one report block per failing test, so the log names the test.

    #216 made the gate's own verdict a machine-readable line, but a strict-suite
    failure printed only ``FAIL: suite exited 1``: the failing test's name was
    in the ``-v`` log and never reached the build output, so the next flake was
    undiagnosable from the gate's own report. The caller indents these blocks so
    they cannot be mistaken for that verdict.
    """

    lines = text.splitlines()
    blocks = []
    for index, line in enumerate(lines):
        if not line.startswith(BLOCK_HEADERS):
            continue
        block = [line]
        for follow in lines[index + 1:]:
            if (
                follow.startswith(BLOCK_HEADERS)
                or SEPARATOR_RE.match(follow)
                or follow.startswith("Ran ")
            ):
                break
            block.append(follow)
        while block and set(block[-1].strip()) <= {"-"}:
            block.pop()
        blocks.append(block)
    return blocks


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


def run_probe():
    """Run the leak probe in a child interpreter and return ``(code, output)``."""

    command = [sys.executable, "-W", "error::ResourceWarning", "-c", PROBE]
    completed = subprocess.run(command, capture_output=True, text=True)
    return completed.returncode, completed.stdout + completed.stderr


def gap_report():
    """Return ``(gap_line, leaked)`` for the probe on this interpreter.

    The line is derived from the probe's own output: an interpreter that warns
    about the probe has no gap to declare and counts the probe as a leak.
    """

    _, text = run_probe()
    if counts(text) == (0, 0):
        return (
            "GAPS: %s not observable on %d.%d"
            % (GAP_SUBJECT, sys.version_info.major, sys.version_info.minor),
            False,
        )
    return "GAPS: none", True


def self_test():
    """Report whether this interpreter can observe the probe, and count it."""

    line, leaked = gap_report()
    print(line)
    print("GATE_RC=%d" % (1 if leaked else 0))
    return 1 if leaked else 0


def main(argv):
    if argv == ["--self-test"]:
        return self_test()
    if argv:
        print("usage: check_resource_warnings.py [--self-test]", file=sys.stderr)
        return 2
    code, text = run_suite()
    warnings, unclosed = counts(text)
    lines = [line for line in text.splitlines() if line.strip()]
    for line in lines[-3:]:
        print(line)
    print(gap_report()[0])
    print("ResourceWarning count: %d" % warnings)
    print("unclosed count: %d" % unclosed)
    print("strict suite exit code: %d" % code)
    if code == 0 and warnings == 0 and unclosed == 0:
        return 0
    for line in lines:
        if WARNING_RE.search(line) or UNCLOSED_RE.search(line) or line.startswith(FAILURE_PREFIXES):
            print(line)
    if code != 0:
        for block in failure_blocks(text):
            print("  " + block[0])
            for line in [line for line in block[1:] if line.strip()][-4:]:
                print("    " + line)
    reasons = []
    if code != 0:
        reasons.append("suite exited %d" % code)
    if warnings:
        reasons.append("%d ResourceWarning line(s)" % warnings)
    if unclosed:
        reasons.append(
            "%d unclosed handle%s" % (unclosed, "" if unclosed == 1 else "s")
        )
    print("FAIL: " + "; ".join(reasons))
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
