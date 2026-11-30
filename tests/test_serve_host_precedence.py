"""`LARES_HOST` must reach `serve`: --host wins, then the environment, then loopback."""

import contextlib
import io
import os
import unittest
from unittest import mock

from lares import cli
from lares import server as server_module


class HostPrecedenceTests(unittest.TestCase):
    """Precedence: explicit ``--host`` > ``LARES_HOST`` > ``127.0.0.1``."""

    def setUp(self):
        env = mock.patch.dict(
            os.environ, {"LARES_DATABASE_URL": "memory"}, clear=False
        )
        env.start()
        self.addCleanup(env.stop)
        # The bind decision is what matters here; never serve requests.
        forever = mock.patch.object(
            server_module.LaresServer, "serve_forever", lambda server: None
        )
        forever.start()
        self.addCleanup(forever.stop)

    def _environment(self, env):
        patcher = mock.patch.dict(os.environ, env, clear=False)
        patcher.start()
        self.addCleanup(patcher.stop)
        if "LARES_HOST" not in env:
            os.environ.pop("LARES_HOST", None)

    def _handed_host(self):
        """The host value the CLI passes to ``serve``, not just the exit code."""
        with mock.patch("lares.server.serve", return_value=0) as served:
            code = cli.main(["serve"])
        self.assertEqual(code, 0)
        return served.call_args.kwargs["host"]

    def _run(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli.main(argv)
        return code, out.getvalue(), err.getvalue()

    def test_env_loopback_is_handed_to_serve(self):
        self._environment({"LARES_HOST": "127.0.0.1"})
        self.assertEqual(self._handed_host(), "127.0.0.1")

    def test_env_public_is_handed_to_serve_and_refused(self):
        self._environment({"LARES_HOST": "0.0.0.0"})
        self.assertEqual(self._handed_host(), "0.0.0.0")
        code, out, err = self._run(["serve", "--port", "0"])
        self.assertEqual(code, 2, err)
        self.assertNotIn("Lares listening", out)
        self.assertIn("refus", err.lower())
        self.assertIn("--allow-unauthenticated-public", err)
        self.assertNotIn("Traceback", err)

    def test_explicit_flag_beats_env(self):
        self._environment({"LARES_HOST": "0.0.0.0"})
        with mock.patch("lares.server.serve", return_value=0) as served:
            code = cli.main(["serve", "--host", "127.0.0.1"])
        self.assertEqual(code, 0)
        self.assertEqual(served.call_args.kwargs["host"], "127.0.0.1")

    def test_loopback_default_when_nothing_is_set(self):
        self._environment({})
        self.assertEqual(self._handed_host(), "127.0.0.1")

    def test_empty_env_value_is_not_replaced_by_the_default(self):
        self._environment({"LARES_HOST": ""})
        self.assertEqual(self._handed_host(), "")
        code, out, err = self._run(["serve", "--port", "0"])
        self.assertEqual(code, 2, err)
        self.assertNotIn("Lares listening", out)
        self.assertIn("refus", err.lower())
        self.assertNotIn("Traceback", err)

