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
from lares.repository import SqliteRepository
from lares.service import App
from lares.tracing import turn_key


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
        output = buffer.getvalue()
        self.assertIn("'schema_version': 10", output)
        self.assertIn("'pending_steps': 0", output)
        self.assertIn("'outbox_tables': ['outbox', 'outbox_consumers']", output)


def _explode():
    raise RuntimeError("factory exploded")


_not_a_mapping = 5

_not_callable_handlers = {"outbox.test": "not-callable"}


class TraceCliTests(unittest.TestCase):
    """``lares trace show`` and ``lares audit traces`` read the local store."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = os.path.join(self.tmp.name, "lares.db")
        self.env = {"LARES_DATABASE_URL": "sqlite:///" + self.path}
        repository = SqliteRepository(self.path)
        app = App(repository=repository)
        character = app.create_character(
            {"name": "Aurelia", "system_prompt": "You are Aurelia."}
        )
        conversation = app.create_conversation(
            {"character_id": character["id"]}
        )
        app.post_message(conversation["id"], {"text": "I prefer tea."})
        self.turn_id = turn_key(conversation["id"], 1)
        repository.close()

    def _run(self, argv):
        buffer = io.StringIO()
        errors = io.StringIO()
        with patch.dict(os.environ, self.env, clear=False), contextlib.redirect_stdout(
            buffer
        ), contextlib.redirect_stderr(errors):
            code = cli.main(argv)
        self.errors = errors.getvalue()
        return code, buffer.getvalue()

    def test_trace_show_renders_the_turn(self):
        code, output = self._run(["trace", "show", self.turn_id])
        self.assertEqual(code, 0)
        self.assertIn("chat.turn", output)
        self.assertIn("prompt", output)

    def test_trace_show_json_is_machine_readable(self):
        code, output = self._run(["trace", "show", self.turn_id, "--json"])
        self.assertEqual(code, 0)
        trace = json.loads(output)
        self.assertEqual(trace["turn_id"], self.turn_id)
        self.assertIn("spans", trace)

    def test_trace_show_missing_turn_exits_2(self):
        code, _ = self._run(["trace", "show", "missing:1"])
        self.assertEqual(code, 2)

    def test_audit_traces_reports_coverage(self):
        code, output = self._run(["audit", "traces"])
        self.assertEqual(code, 0)
        self.assertIn("turns", output)
        self.assertIn("complete", output)

    def test_audit_traces_json_names_missing_spans(self):
        code, output = self._run(["audit", "traces", "--json"])
        self.assertEqual(code, 0)
        audit = json.loads(output)
        self.assertEqual(audit["turns"], 1)
        self.assertEqual(audit["coverage"], 1.0)
        self.assertEqual(audit["missing_spans"], {})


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

    def _dispatch(self, *extra):
        out, err = io.StringIO(), io.StringIO()
        with patch.dict(os.environ, self.env, clear=False), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli.main(["events", "dispatch", *extra])
        return code, out.getvalue(), err.getvalue()

    def test_refuses_without_handlers_with_a_named_message(self):
        # Row-state proof lives in tests/test_outbox.py; this module asserts the
        # CLI contract only.
        self._seed()

        code, out, err = self._dispatch()

        self.assertEqual(code, 1, out + err)
        self.assertEqual(out, "")
        self.assertIn("no handlers registered; refusing to claim outbox events", err)
        self.assertNotIn("Traceback", err)

    def test_invalid_handlers_target_exits_2(self):
        self._seed()

        code, out, err = self._dispatch("--handlers", "no_such_module_xyz:handlers")

        self.assertEqual(code, 2, out + err)
        self.assertIn("--handlers", err)
        self.assertNotIn("Traceback", err)

    def test_handlers_target_that_is_not_a_mapping_exits_2(self):
        self._seed()

        code, out, err = self._dispatch("--handlers", __name__ + ":_not_a_mapping")

        self.assertEqual(code, 2, out + err)
        self.assertIn("invalid --handlers target", err)
        self.assertIn("expected a dict of handlers", err)
        self.assertNotIn("Traceback", err)

    def test_handlers_factory_that_raises_exits_2(self):
        self._seed()

        code, out, err = self._dispatch("--handlers", __name__ + ":_explode")

        self.assertEqual(code, 2, out + err)
        self.assertIn("invalid --handlers target", err)
        self.assertIn("factory exploded", err)
        self.assertNotIn("Traceback", err)

    def test_non_callable_handler_exits_2(self):
        self._seed()

        code, out, err = self._dispatch(
            "--handlers", __name__ + ":_not_callable_handlers"
        )

        self.assertEqual(code, 2, out + err)
        self.assertIn("invalid --handlers target", err)
        self.assertIn("non-callable", err)
        self.assertNotIn("Traceback", err)

    def test_dispatch_uses_the_app_handler_registry(self):
        self._seed()
        seen = []

        with patch.object(
            App, "outbox_handlers", return_value={"outbox.test": seen.append}
        ):
            code, out, err = self._dispatch()

        self.assertEqual(code, 0, out + err)
        self.assertEqual([row["id"] for row in seen], ["obx-cli"])


if __name__ == "__main__":
    unittest.main()


class RedactDsnTests(unittest.TestCase):
    """``db check`` must not print a password from the DSN (#237)."""

    def test_helper_redacts_only_the_password(self):
        self.assertEqual(
            cli._redact_dsn("postgresql://alice:s3cr3t@db.internal:5432/lares"),
            "postgresql://alice:***@db.internal:5432/lares",
        )
        self.assertEqual(
            cli._redact_dsn("postgresql://alice@db.internal/lares"),
            "postgresql://alice@db.internal/lares",
        )
        self.assertEqual(cli._redact_dsn("sqlite:///./x.db"), "sqlite:///./x.db")
        self.assertEqual(cli._redact_dsn("memory"), "memory")

    def test_helper_redacts_a_percent_encoded_password_as_written(self):
        self.assertEqual(
            cli._redact_dsn("postgresql://alice:p%40ss@db.internal/lares"),
            "postgresql://alice:***@db.internal/lares",
        )

    def test_helper_redacts_a_password_query_parameter(self):
        self.assertEqual(
            cli._redact_dsn("postgresql:///lares?password=s3cr3t"),
            "postgresql:///lares?password=***",
        )
        self.assertEqual(
            cli._redact_dsn("postgresql:///lares?password=s3cr3t&sslmode=require"),
            "postgresql:///lares?password=***&sslmode=require",
        )
        self.assertEqual(
            cli._redact_dsn("postgresql://alice:pw@db/lares?password=other"),
            "postgresql://alice:***@db/lares?password=***",
        )
        self.assertEqual(
            cli._redact_dsn("postgresql:///lares?sslmode=require"),
            "postgresql:///lares?sslmode=require",
        )

    def _check(self, *argv):
        repository = SqliteRepository(":memory:")
        buffer = io.StringIO()
        env = {"LARES_DATABASE_URL": "postgresql://alice:s3cr3t@db.internal:5432/lares"}
        with patch.dict(os.environ, env, clear=False), patch(
            "lares.factory.build_repository", return_value=repository
        ), contextlib.redirect_stdout(buffer):
            code = cli.main(["db", "check", *argv])
        return code, buffer.getvalue()

    def test_db_check_report_does_not_print_the_password(self):
        code, output = self._check()

        self.assertEqual(code, 0)
        self.assertIn(
            "'database': 'postgresql://alice:***@db.internal:5432/lares'", output
        )
        self.assertNotIn("s3cr3t", output)

    def test_db_check_json_redacts_the_same_field(self):
        code, output = self._check("--json")

        self.assertEqual(code, 0)
        self.assertNotIn("s3cr3t", output)
        self.assertEqual(
            json.loads(output)["database"],
            "postgresql://alice:***@db.internal:5432/lares",
        )
