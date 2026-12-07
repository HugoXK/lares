"""The warning gate (#114) has to be tested itself, or it can rot silently.

`tests/test_make_guard.py` loads `scripts/check_make_swallow.py` the same way: the
gate is a plain module, so its exit contract can be pinned without running the
whole suite (which would recurse into `discover`).

Every `main()` call here captures stdout: the simulated leak lines must not reach
the real gate's log, or this very module would poison `make test-warnings`.
"""

import contextlib
import importlib.util
import io
import re
import sys
import unittest
from pathlib import Path
from unittest import mock

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "check_resource_warnings.py"

_spec = importlib.util.spec_from_file_location("check_resource_warnings_gate", SCRIPT)
gate = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gate)

LEAK = "ResourceWarning: unclosed database in <sqlite3.Connection>\n"


class CountTests(unittest.TestCase):
    def test_counts_a_warning_and_its_unclosed_handle(self):
        self.assertEqual(gate.counts(LEAK), (1, 1))

    def test_counts_zero_on_a_clean_run(self):
        self.assertEqual(gate.counts("Ran 3 tests in 0.1s\n\nOK\n"), (0, 0))

    def test_deprecation_warnings_are_not_leaks(self):
        # Scope decision: this gate is about resource leaks only; a
        # DeprecationWarning belongs to upgrade work, so it must not fail it.
        self.assertEqual(gate.counts("DeprecationWarning: frobnicate() is gone\n"), (0, 0))

    def test_command_pins_tracemalloc_and_the_resource_warning_error(self):
        command = gate.COMMAND
        self.assertIn("-X", command)
        self.assertIn("tracemalloc=5", command)
        self.assertIn("-W", command)
        self.assertIn("error::ResourceWarning", command)
        self.assertIn("discover", command)
        self.assertIn("tests", command)


class ExitCodeTests(unittest.TestCase):
    def _exit(self, result):
        buffer = io.StringIO()
        with mock.patch.object(gate, "run_suite", return_value=result), \
                contextlib.redirect_stdout(buffer):
            code = gate.main([])
        return code, buffer.getvalue()

    def test_a_clean_run_exits_zero(self):
        code, printed = self._exit((0, "Ran 3 tests\n\nOK\n"))
        self.assertEqual(code, 0)
        self.assertIn("ResourceWarning count: 0", printed)
        self.assertIn("unclosed count: 0", printed)

    def test_a_seeded_resource_warning_exits_non_zero(self):
        code, printed = self._exit((0, LEAK))
        self.assertEqual(code, 1)
        self.assertIn("ResourceWarning count: 1", printed)
        self.assertIn("unclosed count: 1", printed)

    def test_it_reports_the_counts_it_found(self):
        code, printed = self._exit((0, LEAK + LEAK))
        self.assertEqual(code, 1)
        self.assertIn("ResourceWarning count: 2", printed)
        self.assertIn("unclosed count: 2", printed)

    def test_an_unclosed_handle_without_the_warning_label_exits_non_zero(self):
        code, _ = self._exit((0, "unclosed database in <sqlite3.Connection>\n"))
        self.assertEqual(code, 1)

    def test_a_red_suite_exits_non_zero(self):
        code, _ = self._exit((1, "ERROR: boom\n"))
        self.assertEqual(code, 1)

    def test_usage_error_is_two(self):
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer), contextlib.redirect_stderr(buffer):
            self.assertEqual(gate.main(["unexpected"]), 2)

    def test_counting_is_an_independent_gate_not_a_byproduct_of_dash_w(self):
        # Reverse case A: drop -W error::ResourceWarning from the command; the
        # verdict must still come from the counts, not from the warning filter.
        without_w = [part for part in gate.COMMAND if part != "error::ResourceWarning"]
        buffer = io.StringIO()
        with mock.patch.object(gate, "COMMAND", without_w), \
                mock.patch.object(gate, "run_suite", return_value=(0, LEAK)), \
                contextlib.redirect_stdout(buffer):
            self.assertEqual(gate.counts(LEAK)[0], 1)
            self.assertEqual(gate.main([]), 1)
        self.assertIn("ResourceWarning count: 1", buffer.getvalue())

    def test_verdict_follows_the_counts_not_the_exit_code(self):
        # Reverse case B: blind both patterns to "never match"; the same leak
        # input must now pass, which proves the assertion reads the counts.
        never = re.compile("$^")
        buffer = io.StringIO()
        with mock.patch.object(gate, "WARNING_RE", never), \
                mock.patch.object(gate, "UNCLOSED_RE", never), \
                mock.patch.object(gate, "run_suite", return_value=(0, LEAK)), \
                contextlib.redirect_stdout(buffer):
            self.assertEqual(gate.counts(LEAK), (0, 0))
            self.assertEqual(gate.main([]), 0)


class GapHonestyTests(unittest.TestCase):
    """#171: the gate must say what this interpreter cannot observe.

    On 3.11/3.12 an unclosed ``sqlite3.Connection`` produces no warning at all, so
    "no warning lines" is not evidence of no leak. The gate states that gap, and
    the statement is produced by measuring the interpreter, not by a version table.
    """

    def test_the_gate_own_summary_lines_are_not_leaks(self):
        # Acceptance 3: the numbers the gate prints must never re-enter the count.
        self.assertEqual(gate.counts("ResourceWarning count: 3\n"), (0, 0))
        self.assertEqual(gate.counts("unclosed count: 2\n"), (0, 0))

    def test_a_fabricated_socket_leak_still_fails_the_gate(self):
        # Acceptance 4: #157's tightening (warning text alone) is not weakened.
        socket_leak = "ResourceWarning: unclosed <socket.socket fd=3, family=2>\n"
        buffer = io.StringIO()
        with mock.patch.object(gate, "run_suite", return_value=(0, socket_leak)), \
                contextlib.redirect_stdout(buffer):
            self.assertEqual(gate.main([]), 1)
        self.assertIn("ResourceWarning count: 1", buffer.getvalue())

    def test_the_normal_run_states_the_gap_too(self):
        # Acceptance 1 + 6: the line is always present, not only under --self-test.
        buffer = io.StringIO()
        with mock.patch.object(gate, "run_suite", return_value=(0, "Ran 3 tests\n\nOK\n")), \
                contextlib.redirect_stdout(buffer):
            self.assertEqual(gate.main([]), 0)
        printed = buffer.getvalue()
        self.assertIn("ResourceWarning count: 0", printed)
        self.assertTrue(
            any(line.startswith("GAPS: ") for line in printed.splitlines()),
            "the normal run must state the gap: %r" % printed,
        )

    def test_the_gap_is_measured_not_hardcoded(self):
        # Acceptance 2: feed the probe a leaking interpreter's output; the same
        # code must flip to GAPS: none and report the probe as a leak.
        warning = "ResourceWarning: unclosed database in <sqlite3.Connection>\n"
        with mock.patch.object(gate, "run_probe", return_value=(0, warning)):
            line, leaked = gate.gap_report()
        self.assertEqual((line, leaked), ("GAPS: none", True))
        with mock.patch.object(gate, "run_probe", return_value=(0, "probe: left open\n")):
            line, leaked = gate.gap_report()
        self.assertFalse(leaked)
        self.assertIn("not observable on", line)

    @unittest.skipUnless(sys.version_info < (3, 13), "3.11/3.12 cannot observe the probe")
    def test_self_test_prints_the_gap_and_exits_zero_on_312(self):
        # Acceptance 1, measured on this interpreter rather than mocked.
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            code = gate.main(["--self-test"])
        printed = buffer.getvalue()
        self.assertEqual(code, 0)
        self.assertIn(
            "GAPS: sqlite3.Connection unclosed not observable on %d.%d"
            % (sys.version_info.major, sys.version_info.minor),
            printed,
        )
        self.assertNotIn("GAPS: none", printed)

    @unittest.skipUnless(sys.version_info >= (3, 13), "3.13+ only")
    def test_self_test_on_313_counts_the_probe_as_a_leak(self):
        # Acceptance 2: where the probe does warn, the gap is closed and the
        # self-test reports the probe leak instead of a clean bill of health.
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            code = gate.main(["--self-test"])
        printed = buffer.getvalue()
        self.assertEqual(code, 1)
        self.assertIn("GAPS: none", printed)
        self.assertIn("GATE_RC=1", printed)


class FailLineContractTests(unittest.TestCase):
    """#216: a failing gate prints exactly one machine-readable ``FAIL:`` line."""

    def _main(self, result, counts=None):
        buffer = io.StringIO()
        with mock.patch.object(gate, "run_suite", return_value=result), \
                mock.patch.object(gate, "gap_report", return_value=("GAPS: none", True)), \
                contextlib.redirect_stdout(buffer):
            if counts is None:
                code = gate.main([])
            else:
                with mock.patch.object(gate, "counts", return_value=counts):
                    code = gate.main([])
        fails = [
            line
            for line in buffer.getvalue().splitlines()
            if line.startswith("FAIL: ")
        ]
        return code, fails

    def test_a_clean_run_prints_no_fail_line(self):
        self.assertEqual(self._main((0, "Ran 3 tests\n\nOK\n")), (0, []))

    def test_a_count_only_failure_still_names_the_count(self):
        # The card's defect: suite rc 0, unclosed count 1, no verdict text.
        self.assertEqual(
            self._main((0, "Ran 3 tests\n\nOK\n"), counts=(0, 1)),
            (1, ["FAIL: 1 unclosed handle"]),
        )

    def test_a_crashed_suite_prints_one_fail_line(self):
        crashed = "Traceback (most recent call last):\nRuntimeError: boom\n"
        self.assertEqual(
            self._main((1, crashed)), (1, ["FAIL: suite exited 1"])
        )

    def test_warnings_only_carry_their_count(self):
        self.assertEqual(
            self._main((0, "ResourceWarning: unclosed <socket.socket fd=3>\n")),
            (1, ["FAIL: 1 ResourceWarning line(s)"]),
        )

    def test_unclosed_only_is_singular_for_one(self):
        self.assertEqual(
            self._main((0, "unclosed database in <sqlite3.Connection>\n")),
            (1, ["FAIL: 1 unclosed handle"]),
        )

    def test_all_three_reasons_are_joined_in_order(self):
        self.assertEqual(
            self._main((1, LEAK)),
            (
                1,
                ["FAIL: suite exited 1; 1 ResourceWarning line(s); 1 unclosed handle"],
            ),
        )

    def test_a_failing_test_is_named_without_breaking_the_single_verdict(self):
        """#216 kept one verdict line; it must not cost the test's name.

        A strict-suite failure printed only ``FAIL: suite exited 1``, so the
        next flake (observed once on main 2a54674d) could not be identified
        from the gate's output. The failing block is echoed indented, so the
        machine-readable verdict stays exactly one ``FAIL: `` line.
        """
        failed = (
            "test_a (test_mod.Cls.test_a) ... ok\n"
            "test_b (test_mod.Cls.test_b) ... FAIL\n"
            "\n"
            "======================================================================\n"
            "FAIL: test_b (test_mod.Cls.test_b)\n"
            "----------------------------------------------------------------------\n"
            "Traceback (most recent call last):\n"
            '  File "tests/test_mod.py", line 7, in test_b\n'
            "    self.assertEqual(1, 2)\n"
            "AssertionError: 1 != 2\n"
            "\n"
            "----------------------------------------------------------------------\n"
            "Ran 2 tests in 0.100s\n"
            "\n"
            "FAILED (failures=1)\n"
        )
        buffer = io.StringIO()
        with mock.patch.object(gate, "run_suite", return_value=(1, failed)), \
                mock.patch.object(gate, "gap_report", return_value=("GAPS: none", True)), \
                contextlib.redirect_stdout(buffer):
            code = gate.main([])
        printed = buffer.getvalue()
        verdicts = [line for line in printed.splitlines() if line.startswith("FAIL: ")]
        self.assertEqual(code, 1)
        self.assertEqual(verdicts, ["FAIL: suite exited 1"], printed)
        self.assertIn("  FAIL: test_b (test_mod.Cls.test_b)", printed)
        self.assertIn("    AssertionError: 1 != 2", printed)

    def test_plural_handles_are_counted(self):
        self.assertEqual(
            self._main((0, "unclosed file\nunclosed database\n")),
            (1, ["FAIL: 2 unclosed handles"]),
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
