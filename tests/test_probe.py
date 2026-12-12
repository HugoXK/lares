"""P58 (#61): the bounded synthetic probe for a served deployment."""

import contextlib
import io
import json
import time
import unittest
from unittest import mock

from lares.cli import main
from lares.probe import run_probe
from lares.service import App

STEPS = [
    "readiness",
    "character",
    "conversation",
    "chat",
    "memory-write",
    "memory-read",
    "proactive",
]


class InProcess:
    def __init__(self, app):
        self.app = app

    def __call__(self, method, path, body=None):
        return self.app.dispatch(method, path, body, {})


class ProbeTests(unittest.TestCase):
    def test_the_script_covers_chat_memory_and_proactive(self):
        report = run_probe("http://probe", request=InProcess(App()))
        self.assertTrue(report["ok"], report)
        self.assertEqual([step["step"] for step in report["steps"]], STEPS)
        self.assertTrue(all(step["ok"] for step in report["steps"]))
        self.assertGreaterEqual(report["duration_ms"], 0)

    def test_a_readiness_failure_stops_at_the_first_step(self):
        report = run_probe(
            "http://probe", request=lambda *args: (503, {"error": {}})
        )
        self.assertFalse(report["ok"])
        self.assertEqual(report["failed_step"], "readiness")
        self.assertEqual(len(report["steps"]), 1)
        self.assertIn("503", report["steps"][0]["detail"])

    def test_a_mid_script_failure_names_the_step(self):
        inner = InProcess(App())

        def flaky(method, path, body=None):
            if method == "POST" and path.endswith("/memories"):
                return 500, {"error": {"code": "internal_error"}}
            return inner(method, path, body)

        report = run_probe("http://probe", request=flaky)
        self.assertFalse(report["ok"])
        self.assertEqual(report["failed_step"], "memory-write")
        self.assertEqual(
            report["steps"][-1]["step"], "memory-write"
        )
        self.assertTrue(all(step["ok"] for step in report["steps"][:-1]))

    def test_a_dead_host_fails_in_bounded_time(self):
        started = time.perf_counter()
        report = run_probe("http://127.0.0.1:1", timeout=0.2)
        self.assertLess(time.perf_counter() - started, 2.0)
        self.assertFalse(report["ok"])
        self.assertEqual(report["failed_step"], "readiness")


class CommandTests(unittest.TestCase):
    def run_cli(self, *argv):
        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = main(list(argv))
        return code, stdout.getvalue(), stderr.getvalue()

    def test_json_probe_exits_zero(self):
        fake = InProcess(App())
        with mock.patch("lares.probe._http_request", return_value=fake):
            code, stdout, _ = self.run_cli("probe", "--json")
        self.assertEqual(code, 0)
        self.assertEqual([step["step"] for step in json.loads(stdout)["steps"]], STEPS)

    def test_a_failed_probe_exits_one_and_names_the_step(self):
        with mock.patch(
            "lares.probe._http_request",
            return_value=lambda *args: (503, {"error": {}}),
        ):
            code, _, stderr = self.run_cli("probe")
        self.assertEqual(code, 1)
        self.assertIn("readiness", stderr)


if __name__ == "__main__":
    unittest.main()
