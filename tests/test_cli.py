import contextlib
import io
import json
import os
import tempfile
import unittest
from unittest.mock import patch

from lares import cli
from lares.config import Config
from lares.factory import build_repository
from lares.service import App


class CliTests(unittest.TestCase):
    def test_demo_runs(self):
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            code = cli.demo()
        output = buffer.getvalue()
        self.assertEqual(code, 0)
        self.assertIn("Lares reference demo", output)
        self.assertIn("Retrieved memories", output)

    def test_ask_runs(self):
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            code = cli.ask("Do you remember Miso?")
        self.assertEqual(code, 0)
        self.assertIn("Miso", buffer.getvalue())

    def test_bench_passes(self):
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            code = cli.bench()
        self.assertEqual(code, 0, buffer.getvalue())
        self.assertIn("result: PASS", buffer.getvalue())

    def test_db_check(self):
        buffer = io.StringIO()
        with patch.dict(
            os.environ, {"LARES_DATABASE_URL": "memory"}, clear=False
        ), contextlib.redirect_stdout(buffer):
            code = cli.main(["db", "check"])
        self.assertEqual(code, 0)
        self.assertIn("schema_version", buffer.getvalue())
        self.assertIn("'schema_version': 7", buffer.getvalue())


def _explode():
    raise RuntimeError("factory exploded")


_not_a_mapping = 5


class OutboxDispatchCliTests(unittest.TestCase):
    """``lares events dispatch`` must never burn the outbox to find handlers."""

    EVENT = {
        "id": "obx-cli",
        "type": "outbox.test",
        "occurred_at": 100.0,
        "payload": {"user_id": "u1"},
    }

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.env = {
            "LARES_DATABASE_URL": "sqlite:///" + os.path.join(self.tmp.name, "lares.db")
        }

    def _repository(self):
        with patch.dict(os.environ, self.env, clear=False):
            return build_repository(Config.from_env())

    def _seed(self):
        repository = self._repository()
        try:
            repository.append_outbox_event(dict(self.EVENT))
        finally:
            repository.close()

    def _rows(self, *, dead_letter=False):
        repository = self._repository()
        try:
            return repository.list_outbox_events(limit=10, dead_letter=dead_letter)
        finally:
            repository.close()

    def _dispatch(self, *extra):
        out, err = io.StringIO(), io.StringIO()
        with patch.dict(os.environ, self.env, clear=False), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli.main(["events", "dispatch", *extra])
        return code, out.getvalue(), err.getvalue()

    def test_refuses_without_handlers_and_claims_nothing(self):
        self._seed()
        before = self._rows()
        self.assertEqual(len(before), 1)

        code, out, err = self._dispatch()

        self.assertEqual(code, 1, out + err)
        self.assertIn("no handlers registered", err)
        self.assertNotIn("Traceback", err)
        after = self._rows()
        self.assertEqual(
            [json.dumps(row, sort_keys=True) for row in after],
            [json.dumps(row, sort_keys=True) for row in before],
        )
        self.assertEqual(sorted(after[0]), sorted(before[0]))
        self.assertEqual(before[0]["attempts"], 0)
        self.assertIsNone(before[0]["published_at"])
        self.assertEqual(self._rows(dead_letter=True), [])

    def test_invalid_handlers_target_exits_2(self):
        self._seed()

        code, out, err = self._dispatch("--handlers", "no_such_module_xyz:handlers")

        self.assertEqual(code, 2, out + err)
        self.assertIn("--handlers", err)
        self.assertNotIn("Traceback", err)
        self.assertEqual(self._rows()[0]["attempts"], 0)

    def test_handlers_target_that_is_not_a_mapping_exits_2(self):
        self._seed()

        code, out, err = self._dispatch("--handlers", __name__ + ":_not_a_mapping")

        self.assertEqual(code, 2, out + err)
        self.assertIn("invalid --handlers target", err)
        self.assertIn("expected a dict of handlers", err)
        self.assertNotIn("Traceback", err)
        self.assertEqual(self._rows()[0]["attempts"], 0)

    def test_handlers_factory_that_raises_exits_2(self):
        self._seed()

        code, out, err = self._dispatch("--handlers", __name__ + ":_explode")

        self.assertEqual(code, 2, out + err)
        self.assertIn("invalid --handlers target", err)
        self.assertIn("factory exploded", err)
        self.assertNotIn("Traceback", err)
        self.assertEqual(self._rows()[0]["attempts"], 0)

    def test_dispatch_uses_the_app_handler_registry(self):
        self._seed()
        seen = []

        with patch.object(
            App, "outbox_handlers", return_value={"outbox.test": seen.append}
        ):
            code, out, err = self._dispatch()

        self.assertEqual(code, 0, out + err)
        self.assertEqual([row["id"] for row in seen], ["obx-cli"])
        self.assertEqual(self._rows(), [])


if __name__ == "__main__":
    unittest.main()
