"""The warning gate (#114) has to be tested itself, or it can rot silently.

`tests/test_make_guard.py` loads `scripts/check_make_swallow.py` the same way: the
gate is a plain module with pure-ish functions, so the exit contract can be
pinned without running the whole suite (which would recurse into `discover`).
"""

import contextlib
import importlib.util
import io
import unittest
from pathlib import Path
from unittest import mock

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "check_resource_warnings.py"

_spec = importlib.util.spec_from_file_location("check_resource_warnings_gate", SCRIPT)
gate = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gate)


class CountTests(unittest.TestCase):
    def test_counts_a_warning_and_its_unclosed_handle(self):
        text = "ResourceWarning: unclosed database in <sqlite3.Connection>\n"
        self.assertEqual(gate.counts(text), (1, 1))

    def test_counts_zero_on_a_clean_run(self):
        self.assertEqual(gate.counts("Ran 3 tests in 0.1s\n\nOK\n"), (0, 0))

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
        with mock.patch.object(gate, "run_suite", return_value=result):
            return gate.main([])

    def test_a_clean_run_exits_zero(self):
        self.assertEqual(self._exit((0, "Ran 3 tests\n\nOK\n")), 0)

    def test_it_reports_both_counts(self):
        buffer = io.StringIO()
        with mock.patch.object(gate, "run_suite", return_value=(0, "Ran 3 tests\n\nOK\n")), \
                contextlib.redirect_stdout(buffer):
            self.assertEqual(gate.main([]), 0)
        printed = buffer.getvalue()
        self.assertIn("ResourceWarning count: 0", printed)
        self.assertIn("unclosed count: 0", printed)

    def test_a_seeded_resource_warning_exits_non_zero(self):
        self.assertEqual(self._exit((0, "ResourceWarning: unclosed file <_io>\n")), 1)

    def test_an_unclosed_handle_without_the_warning_label_exits_non_zero(self):
        self.assertEqual(self._exit((0, "unclosed database in <sqlite3.Connection>\n")), 1)

    def test_a_red_suite_exits_non_zero(self):
        self.assertEqual(self._exit((1, "ERROR: boom\n")), 1)

    def test_usage_error_is_two(self):
        self.assertEqual(gate.main(["unexpected"]), 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
