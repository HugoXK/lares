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


if __name__ == "__main__":
    unittest.main(verbosity=2)
