import contextlib
import io
import json
import os
import re
import tempfile
import unittest
from unittest.mock import patch

from lares import cli
from lares.auth import reset_principal, set_principal
from lares.config import Config
from lares.errors import ApiError
from lares.factory import build_repository
from lares.memory import new_memory
from lares.repository import SCHEMA_VERSION, SqliteRepository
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

    def test_webhook_operator_commands_do_not_crash(self):
        for argv in (
            ["webhooks", "list"],
            ["audit", "webhooks"],
            ["webhooks", "replay", "--since", "2026-01-01T00:00:00Z"],
        ):
            buffer = io.StringIO()
            with self.subTest(argv=argv), patch.dict(
                os.environ, {"LARES_DATABASE_URL": "memory"}, clear=False
            ), contextlib.redirect_stdout(buffer):
                code = cli.main(argv)
            self.assertEqual(code, 0, buffer.getvalue())

    def test_db_check(self):
        buffer = io.StringIO()
        with patch.dict(
            os.environ, {"LARES_DATABASE_URL": "memory"}, clear=False
        ), contextlib.redirect_stdout(buffer):
            code = cli.main(["db", "check"])
        self.assertEqual(code, 0)
        output = buffer.getvalue()
        self.assertIn(f"'schema_version': {SCHEMA_VERSION}", output)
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
        repository.save_turn_retrieval(
            {
                "turn_id": self.turn_id,
                "tenant_id": "default",
                "user_id": conversation["user_id"],
                "conversation_id": conversation["id"],
                "turn": 1,
                "query_hash": "q" * 64,
                "candidate_count": 1,
                "selected_count": 1,
                "truncated": False,
                "dense": False,
                "candidates": [
                    {
                        "memory_id": "mem_cli",
                        "kind": "preference",
                        "text": "I prefer tea.",
                        "text_truncated": False,
                        "branch_id": "main",
                        "source_turn": 0,
                        "source_id": None,
                        "status": "active",
                        "rank": 1,
                        "selected": True,
                        "dropped_reason": None,
                        "score": 0.9,
                        "components": {
                            "jaccard": 0.5,
                            "dense": None,
                            "graph": None,
                            "relevance": 0.5,
                            "importance": 0.5,
                            "recency": 1.0,
                            "trust": 0.8,
                        },
                        "matched_terms": ["tea"],
                        "reason": "matched 1 query term",
                    }
                ],
                "created_at": 1.0,
                "updated_at": 1.0,
            }
        )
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

    def test_audit_retrieval_renders_scores_and_drops(self):
        code, output = self._run(["audit", "retrieval", "--turn", self.turn_id])
        self.assertEqual(code, 0)
        self.assertIn("candidates  1", output)
        self.assertIn("mem_cli", output)
        self.assertIn("trust=0.80", output)
        self.assertIn("matched 1 query term", output)

    def test_audit_retrieval_json_includes_prompt_hash(self):
        code, output = self._run(
            ["audit", "retrieval", "--turn", self.turn_id, "--json"]
        )
        self.assertEqual(code, 0)
        retrieval = json.loads(output)
        self.assertEqual(retrieval["turn_id"], self.turn_id)
        self.assertTrue(retrieval["prompt_hash"])
        self.assertEqual(retrieval["candidates"][0]["memory_id"], "mem_cli")

    def test_audit_retrieval_missing_turn_exits_2(self):
        code, _ = self._run(["audit", "retrieval", "--turn", "missing:1"])
        self.assertEqual(code, 2)

    def test_audit_retrieval_text_output_is_stable(self):
        """Pin the rendered retrieval block byte for byte (#18 P16b).

        ``audit turn`` shares this renderer with ``audit retrieval``; the
        fixture's random turn id and its derived prompt hash are the only
        volatile tokens, so normalising those two proves the refactor does
        not move a single other character.
        """

        code, output = self._run(["audit", "retrieval", "--turn", self.turn_id])
        self.assertEqual(code, 0)
        rendered = output.replace(self.turn_id, "<turn>")
        rendered = re.sub(r"(?m)^prompt hash .+$", "prompt hash <hash>", rendered)
        self.assertEqual(
            rendered,
            "turn        <turn>\n"
            "query hash  " + "q" * 64 + "\n"
            "prompt hash <hash>\n"
            "candidates  1 (selected 1, truncated no)\n"
            "*  1 mem_cli      score=0.9000 jaccard=0.500 dense=n/a "
            "trust=0.80 matched 1 query term\n",
        )

    def _other_tenant_turn(self) -> str:
        """Create a real turn, retrieval snapshot, and memory in tenant other."""

        from lares.auth import reset_principal, set_principal

        token = set_principal({"tenant_id": "other", "user_id": "keeper"})
        try:
            repository = SqliteRepository(self.path)
            app = App(repository=repository)
            character = app.create_character(
                {"name": "Other", "system_prompt": "You are Other."}
            )
            conversation = app.create_conversation(
                {"character_id": character["id"], "user_id": "keeper"}
            )
            app.post_message(
                conversation["id"], {"text": "I prefer OTHER-TENANT-MARKER-77 tea."}
            )
            app.post_message(conversation["id"], {"text": "Do I like tea?"})
            key = turn_key(conversation["id"], 2)
            repository.close()
        finally:
            reset_principal(token)
        return key

    def test_audit_turn_renders_record_and_retrieval(self):
        code, output = self._run(["audit", "turn", self.turn_id])
        self.assertEqual(code, 0)
        self.assertIn(f"turn       {self.turn_id}", output)
        self.assertIn("candidates  1", output)
        self.assertIn("mem_cli", output)
        self.assertIn("matched 1 query term", output)

    def test_audit_turn_json_joins_record_and_snapshot(self):
        code, output = self._run(["audit", "turn", self.turn_id, "--json"])
        self.assertEqual(code, 0)
        payload = json.loads(output)
        self.assertEqual(payload["turn"]["turn_id"], self.turn_id)
        self.assertTrue(payload["turn"]["trace_id"])
        self.assertEqual(payload["retrieval"]["turn_id"], self.turn_id)
        self.assertEqual(
            payload["retrieval"]["prompt_hash"], payload["turn"]["prompt_hash"]
        )
        self.assertEqual(payload["retrieval"]["candidates"][0]["memory_id"], "mem_cli")

    def test_audit_turn_missing_turn_exits_2(self):
        code, output = self._run(["audit", "turn", "missing:1"])
        self.assertEqual(code, 2)
        self.assertIn("turn not found", self.errors)
        self.assertEqual(output, "")

    def test_audit_turn_does_not_serve_a_foreign_tenant(self):
        key = self._other_tenant_turn()
        code, output = self._run(["audit", "turn", key])
        self.assertEqual(code, 2)
        self.assertIn("turn not found", self.errors)
        self.assertNotIn("OTHER-TENANT-MARKER-77", output + self.errors)

    def test_audit_turn_serves_the_named_tenant(self):
        key = self._other_tenant_turn()
        code, output = self._run(
            ["audit", "turn", key, "--tenant", "other", "--json"]
        )
        self.assertEqual(code, 0)
        payload = json.loads(output)
        self.assertEqual(payload["retrieval"]["turn_id"], key)
        texts = [
            candidate["text"]
            for candidate in payload["retrieval"]["candidates"]
            if candidate.get("text")
        ]
        self.assertTrue(any("OTHER-TENANT-MARKER-77" in text for text in texts))

    def test_audit_turn_hides_a_foreign_memory_body_in_a_corrupt_snapshot(self):
        """A snapshot in tenant A cannot surface tenant B's memory body."""

        key = self._other_tenant_turn()
        repository = SqliteRepository(self.path)
        try:
            source = repository.get_turn_retrieval(key, tenant_id="other")
            self.assertIsNotNone(source)
            repository.save_turn_retrieval(
                {
                    **source,
                    "turn_id": "conv_corrupt:1",
                    "tenant_id": "default",
                    "conversation_id": None,
                }
            )
            repository.save_turn_trace(
                {
                    "turn_id": "conv_corrupt:1",
                    "trace_id": "a" * 32,
                    "tenant_id": "default",
                    "conversation_id": None,
                    "turn": 1,
                    "status": "ok",
                    "spans": [],
                    "prompt_hash": "p" * 64,
                    "created_at": 1.0,
                }
            )
        finally:
            repository.close()
        code, output = self._run(["audit", "turn", "conv_corrupt:1", "--json"])
        self.assertEqual(code, 0)
        payload = json.loads(output)
        self.assertNotIn("OTHER-TENANT-MARKER-77", output)
        self.assertTrue(payload["retrieval"]["candidates"])
        self.assertTrue(
            all(
                candidate["text"] is None
                for candidate in payload["retrieval"]["candidates"]
            )
        )

    def test_audit_turn_without_snapshot_still_prints_the_record(self):
        repository = SqliteRepository(self.path)
        try:
            repository.save_turn_trace(
                {
                    "turn_id": "conv_bare:1",
                    "trace_id": "b" * 32,
                    "tenant_id": "default",
                    "conversation_id": None,
                    "turn": 1,
                    "status": "ok",
                    "spans": [],
                    "prompt_hash": "p" * 64,
                    "created_at": 1.0,
                }
            )
        finally:
            repository.close()
        code, output = self._run(["audit", "turn", "conv_bare:1"])
        self.assertEqual(code, 0)
        self.assertIn("conv_bare:1", output)
        self.assertIn("retrieval   none stored", output)
        code, output = self._run(["audit", "turn", "conv_bare:1", "--json"])
        payload = json.loads(output)
        self.assertIsNone(payload["retrieval"])

    def test_audit_turn_does_not_read_a_foreign_tenants_retrieval_row(self):
        """The snapshot read is tenant-filtered on its own (#468 B1).

        The trace lives in ``default``, so a gate that only checks the trace
        passes; the snapshot for the *same* turn id belongs to ``outpost``.
        Dropping ``tenant_id=args.tenant`` from the snapshot read (R1 M5)
        prints that tenant's query hash, memory id and score and exits 0.
        """

        key = "conv_tenant_scope:1"
        foreign_hash = "c0ffee" * 10 + "c0ff"
        repository = SqliteRepository(self.path)
        try:
            repository.save_turn_trace(
                {
                    "turn_id": key,
                    "trace_id": "c" * 32,
                    "tenant_id": "default",
                    "conversation_id": None,
                    "turn": 1,
                    "status": "ok",
                    "spans": [],
                    "prompt_hash": "p" * 64,
                    "created_at": 1.0,
                }
            )
            repository.save_turn_retrieval(
                {
                    "turn_id": key,
                    "tenant_id": "outpost",
                    "user_id": "keeper",
                    "conversation_id": None,
                    "turn": 1,
                    "query_hash": foreign_hash,
                    "candidate_count": 1,
                    "selected_count": 1,
                    "truncated": False,
                    "dense": False,
                    "candidates": [
                        {
                            "memory_id": "mem_acme_foreign",
                            "kind": "fact",
                            "text": "outpost's ledger code",
                            "text_truncated": False,
                            "branch_id": "main",
                            "source_turn": 0,
                            "source_id": None,
                            "status": "active",
                            "rank": 1,
                            "selected": True,
                            "dropped_reason": None,
                            "score": 0.9,
                            "components": {
                                "jaccard": 0.5,
                                "dense": None,
                                "graph": None,
                                "relevance": 0.5,
                                "importance": 0.5,
                                "recency": 1.0,
                                "trust": 0.8,
                            },
                            "matched_terms": ["ledger"],
                            "reason": "matched 1 query term",
                        }
                    ],
                    "created_at": 1.0,
                    "updated_at": 1.0,
                }
            )
        finally:
            repository.close()

        code, output = self._run(["audit", "turn", key])
        self.assertEqual(code, 0)
        self.assertIn("retrieval   none stored", output)
        self.assertNotIn(foreign_hash, output + self.errors)
        self.assertNotIn("mem_acme_foreign", output + self.errors)

        code, output = self._run(["audit", "turn", key, "--json"])
        self.assertEqual(code, 0)
        payload = json.loads(output)
        self.assertIsNone(payload["retrieval"])
        self.assertNotIn(foreign_hash, output + self.errors)
        self.assertNotIn("mem_acme_foreign", output + self.errors)

    def test_audit_memory_lists_the_subjects_activity(self):
        code, output = self._run(
            ["audit", "memory", "--user", "keeper", "--json"]
        )
        self.assertEqual(code, 0)
        events = json.loads(output)
        self.assertTrue(events)
        self.assertTrue(all(event["type"].startswith("memory.") for event in events))
        self.assertIn("memory.written", [event["type"] for event in events])

    def test_audit_memory_text_renders_actor_and_ids(self):
        code, output = self._run(["audit", "memory", "--user", "keeper"])
        self.assertEqual(code, 0)
        self.assertIn("user        keeper", output)
        self.assertIn("memory.written", output)

    def test_bench_controls_passes_the_gate(self):
        code, output = self._run(["bench", "--suite", "controls"])
        self.assertEqual(code, 0)
        self.assertIn("controls", output)
        self.assertIn("result     PASS", output)

    def test_bench_controls_json_reports_metrics(self):
        code, output = self._run(["bench", "--suite", "controls", "--json"])
        self.assertEqual(code, 0)
        report = json.loads(output)
        self.assertTrue(report["passed"])
        self.assertEqual(report["undo_rate"], 1.0)
        self.assertEqual(report["pattern_accuracy"], 1.0)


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

    def _dispatch(self, *extra, tenant="default"):
        out, err = io.StringIO(), io.StringIO()
        argv = ["events", "dispatch", *extra]
        if tenant is not None:
            argv += ["--tenant", tenant]
        with patch.dict(os.environ, self.env, clear=False), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli.main(argv)
        return code, out.getvalue(), err.getvalue()

    def test_refuses_without_handlers_with_a_named_message(self):
        # Row-state proof lives in tests/test_outbox.py; this module asserts the
        # CLI contract only. The app registers a handler by default (P01b-2b),
        # so the empty map is forced here instead of assumed.
        self._seed()

        with patch.object(App, "outbox_handlers", return_value={}):
            code, out, err = self._dispatch()

        self.assertEqual(code, 1, out + err)
        self.assertEqual(out, "")
        self.assertIn("no handlers registered; refusing to claim outbox events", err)
        self.assertNotIn("Traceback", err)

    def test_unscoped_dispatch_is_refused_even_when_handlers_exist(self):
        self._seed()

        with patch.object(
            App, "outbox_handlers", return_value={"outbox.test": lambda _row: None}
        ):
            code, out, err = self._dispatch(tenant=None)

        self.assertEqual(code, 2, out + err)
        self.assertEqual(out, "")
        self.assertIn("tenant_required", err)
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


class MemoryWhyCliTests(unittest.TestCase):
    """``lares memory why`` prints the same provenance document as the route (#512)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = os.path.join(self.tmp.name, "lares.db")
        self.env = {
            "LARES_DATABASE_URL": "sqlite:///" + self.path,
            "LARES_AUTH_SECRET": "cli-secret",
        }
        repository = SqliteRepository(self.path)
        self.addCleanup(repository.close)
        app = App(repository=repository)
        character = app.create_character({"name": "Ada"})
        self.conversation_id = "conv_cli_why"
        repository.save_conversation(
            {
                "id": self.conversation_id,
                "character_id": character["id"],
                "user_id": "u1",
                "branch_id": "main",
                "parent_id": None,
                "turn": 1,
                "created_at": 1.0,
                "tenant_id": "default",
            }
        )
        self.message_id = "msg_cli_why"
        repository.append_message(
            {
                "id": self.message_id,
                "conversation_id": self.conversation_id,
                "role": "user",
                "text": "I take my coffee black",
                "turn": 1,
                "sequence": 2,
                "engine": None,
                "created_at": 1.0,
                "meta": {},
            }
        )
        meta = {"character_id": character["id"], "user_id": "u1"}
        self.relic = new_memory(
            id="mem_cli_why_turn",
            kind="preference",
            text="the user takes coffee black",
            created_at=2.0,
            branch_id="main",
            source_turn=1,
            source_id=self.message_id,
            meta=dict(meta, conversation_id=self.conversation_id),
        )
        repository.save_memory(self.relic)
        self.manual = new_memory(
            id="mem_cli_why_manual",
            kind="fact",
            text="a card the operator wrote by hand",
            created_at=3.0,
            branch_id="main",
            source_turn=0,
            source_id=None,
            meta=meta,
        )
        repository.save_memory(self.manual)

    def _run(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with patch.dict(os.environ, self.env, clear=False), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli.main(argv)
        return code, out.getvalue(), err.getvalue()

    def _document(self, memory_id):
        repository = SqliteRepository(self.path)
        self.addCleanup(repository.close)
        return App(repository=repository).memory_provenance(memory_id)

    def test_a_turn_relic_names_its_turn_and_conversation(self):
        code, output, _ = self._run(["memory", "why", self.relic.id])
        self.assertEqual(code, 0)
        self.assertIn("provenance   turn", output)
        self.assertIn("turn         1", output)
        self.assertIn(self.conversation_id, output)
        self.assertIn("preference", output)
        self.assertNotIn("fixture", output)

    def test_a_manual_relic_reports_manual_instead_of_a_turn(self):
        code, output, _ = self._run(["memory", "why", self.manual.id])
        self.assertEqual(code, 0)
        self.assertIn("provenance   manual", output)
        self.assertIn("conversation -", output)
        self.assertIn("model        -", output)

    def test_json_is_the_document_the_route_returns(self):
        # The card's reason for `--json`: the CLI and the endpoint must not
        # drift, so the comparison is against the service method itself, not
        # against a literal this test would have to keep in sync by hand.
        code, output, _ = self._run(
            ["memory", "why", self.relic.id, "--json"]
        )
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(output), self._document(self.relic.id))

    def test_a_missing_id_exits_2_with_nothing_on_stdout(self):
        code, output, err = self._run(["memory", "why", "mem_absent"])
        self.assertEqual(code, 2)
        self.assertEqual(output, "")
        self.assertIn("not_found", err)


class MemoryShareServiceTests(unittest.TestCase):
    """``App.grant/revoke/list_memory_shares`` contract (#617).

    Covers both the service layer and the ``lares memory shares`` CLI surface
    that this slice adds, so the class carries the small CLI harness too.
    """

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = os.path.join(self.tmp.name, "lares.db")
        self.env = {"LARES_DATABASE_URL": "sqlite:///" + self.path}
        self.repository = SqliteRepository(self.path)
        self.addCleanup(self.repository.close)
        self.app = App(repository=self.repository)
        self.character = self.app.create_character({"name": "Ada"})
        self.relic = new_memory(
            "preference",
            "the user drinks tea",
            meta={"character_id": self.character["id"], "user_id": "u1"},
        )
        self.repository.save_memory(self.relic)

    def _grant(self):
        return self.app.grant_memory_share(
            self.relic.id, self.character["id"]
        )

    def _run(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with patch.dict(os.environ, self.env, clear=False), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli.main(argv)
        return code, out.getvalue(), err.getvalue()

    def test_grant_lists_the_share_for_the_subject(self):
        result = self._grant()
        self.assertEqual(result["share"]["grantee_id"], self.character["id"])
        self.assertEqual(result["share"]["granted_by"], "operator")
        listed = self.app.list_memory_shares("u1")
        self.assertEqual(listed["count"], 1)
        self.assertEqual(listed["shares"][0]["memory_id"], self.relic.id)
        self.assertEqual(self.app.list_memory_shares("u2")["count"], 0)

    def test_an_operator_omitting_the_subject_sees_the_tenant(self):
        # #702 F1: a static/admin principal carries ``sub='service'``; omitting
        # the argument must still mean "the tenant", not "the operator's own".
        self._grant()
        token = set_principal(
            {
                "sub": "service",
                "mode": "static",
                "roles": ["admin"],
                "tenant_id": "default",
            }
        )
        try:
            listed = self.app.list_memory_shares()
            named = self.app.list_memory_shares("u1")
            elsewhere = self.app.list_memory_shares("u2")
        finally:
            reset_principal(token)
        self.assertIsNone(listed["user_id"])
        self.assertEqual(listed["count"], 1)
        self.assertEqual(listed["shares"][0]["memory_id"], self.relic.id)
        self.assertEqual(named["count"], 1)
        self.assertEqual(elsewhere["count"], 0)

    def test_a_member_without_an_argument_lists_only_its_own_subject(self):
        self._grant()
        token = set_principal({"sub": "u2", "mode": "session", "roles": []})
        try:
            listed = self.app.list_memory_shares()
        finally:
            reset_principal(token)
        self.assertEqual(listed["user_id"], "u2")
        self.assertEqual(listed["count"], 0)

    def test_the_tenant_listing_reads_no_relic_one_by_one(self):
        # #702 F4: the subject filter must not be an N+1 over the shares.
        self._grant()
        token = set_principal(
            {
                "sub": "service",
                "mode": "static",
                "roles": ["admin"],
                "tenant_id": "default",
            }
        )
        try:
            with patch.object(
                self.repository,
                "get_memory",
                side_effect=AssertionError("per-share relic read"),
            ):
                listed = self.app.list_memory_shares()
        finally:
            reset_principal(token)
        self.assertEqual(listed["count"], 1)

    def test_revoke_removes_the_share_and_keeps_the_relic(self):
        self._grant()
        result = self.app.revoke_memory_share(
            self.relic.id, self.character["id"]
        )
        self.assertTrue(result["revoked"])
        self.assertEqual(self.app.list_memory_shares("u1")["count"], 0)
        self.assertIsNotNone(
            self.repository.get_memory(self.relic.id, tenant_id="default")
        )
        self.assertFalse(
            self.app.revoke_memory_share(
                self.relic.id, self.character["id"]
            )["revoked"]
        )

    def test_revoking_an_unknown_relic_is_404(self):
        # #702 F3: same answer as grant, instead of a silent ``revoked: False``.
        with self.assertRaises(ApiError) as raised:
            self.app.revoke_memory_share("mem_absent", self.character["id"])
        self.assertEqual(raised.exception.status, 404)

    def test_grant_over_another_subjects_relic_is_403(self):
        token = set_principal({"sub": "u2", "mode": "session", "roles": []})
        try:
            with self.assertRaises(ApiError) as raised:
                self._grant()
        finally:
            reset_principal(token)
        self.assertEqual(raised.exception.status, 403)

    def test_grant_to_a_foreign_character_is_404(self):
        token = set_principal({"tenant_id": "beta"})
        try:
            foreign = self.app.create_character({"name": "Beta"})
        finally:
            reset_principal(token)
        with self.assertRaises(ApiError) as raised:
            self.app.grant_memory_share(self.relic.id, foreign["id"])
        self.assertEqual(raised.exception.status, 404)


    def test_cli_grant_and_revoke_round_trip(self):
        code, output, err = self._run(
            [
                "memory", "shares", "grant",
                "--memory", self.relic.id,
                "--character", self.character["id"],
                "--json",
            ]
        )
        self.assertEqual(code, 0, err)
        self.assertEqual(
            json.loads(output)["share"]["grantee_id"], self.character["id"]
        )
        code, output, err = self._run(
            [
                "memory", "shares", "revoke",
                "--memory", self.relic.id,
                "--character", self.character["id"],
                "--json",
            ]
        )
        self.assertEqual(code, 0, err)
        self.assertTrue(json.loads(output)["revoked"])
        self.assertIsNotNone(
            self.repository.get_memory(self.relic.id, tenant_id="default")
        )

    def test_cli_lists_a_grant_and_the_help_names_three_actions(self):
        self.app.grant_memory_share(self.relic.id, self.character["id"])
        code, output, err = self._run(
            ["memory", "shares", "list", "--user", "u1", "--json"]
        )
        self.assertEqual(code, 0, err)
        self.assertEqual(json.loads(output)["shares"][0]["memory_id"], self.relic.id)
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            with self.assertRaises(SystemExit) as raised:
                cli.main(["memory", "shares", "--help"])
        self.assertEqual(raised.exception.code, 0)
        self.assertIn("{list,grant,revoke}", out.getvalue())


class MemoryBulkCliTests(unittest.TestCase):
    """``lares memory bulk`` previews then applies through the service (#358)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = os.path.join(self.tmp.name, "lares.db")
        self.env = {
            "LARES_DATABASE_URL": "sqlite:///" + self.path,
            "LARES_AUTH_SECRET": "cli-secret",
        }
        repository = SqliteRepository(self.path)
        app = App(repository=repository)
        character = app.create_character(
            {"name": "Aurelia", "system_prompt": "You are Aurelia."}
        )
        conversation = app.create_conversation({"character_id": character["id"]})
        app.post_message(
            conversation["id"], {"text": "I prefer tea over coffee."}
        )
        app.post_message(
            conversation["id"], {"text": "I adopted a cat named Miso."}
        )
        self.ids = [memory["id"] for memory in app.list_memories(character["id"])]
        repository.close()

    def _run(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with patch.dict(os.environ, self.env, clear=False), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli.main(argv)
        return code, out.getvalue(), err.getvalue()

    def _rows(self):
        repository = SqliteRepository(self.path)
        self.addCleanup(repository.close)
        return {
            memory.id: memory
            for memory in repository.list_memories(include_all=True)
        }

    def test_preview_exits_2_and_writes_nothing(self):
        before = {key: row.status for key, row in self._rows().items()}
        code, output, _ = self._run(
            ["memory", "bulk", "--delete", "--ids", ",".join(self.ids)]
        )
        self.assertEqual(code, 2)
        self.assertIn("confirm with: --confirm c1.", output)
        self.assertEqual({key: row.status for key, row in self._rows().items()}, before)

    def test_confirm_applies_the_previewed_delete(self):
        _, output, _ = self._run(
            ["memory", "bulk", "--delete", "--ids", ",".join(self.ids), "--json"]
        )
        token = json.loads(output)["token"]
        code, output, _ = self._run(
            [
                "memory",
                "bulk",
                "--delete",
                "--ids",
                ",".join(self.ids),
                "--confirm",
                token,
                "--json",
            ]
        )
        self.assertEqual(code, 0, output)
        result = json.loads(output)
        self.assertEqual(result["operation"], "delete")
        self.assertEqual(
            [row["status"] for row in result["results"]], ["deleted"] * len(self.ids)
        )
        self.assertTrue(result["undo_token"])
        self.assertTrue(
            all(row.status == "tombstoned" for row in self._rows().values())
        )

    def test_a_stale_preview_exits_3_and_writes_nothing(self):
        _, output, _ = self._run(
            ["memory", "bulk", "--delete", "--ids", ",".join(self.ids), "--json"]
        )
        token = json.loads(output)["token"]
        repository = SqliteRepository(self.path)
        app = App(repository=repository)
        app.correct_memory(self.ids[0], {"text": "I prefer cocoa now."})
        repository.close()

        code, output, _ = self._run(
            [
                "memory",
                "bulk",
                "--delete",
                "--ids",
                ",".join(self.ids),
                "--confirm",
                token,
                "--json",
            ]
        )
        self.assertEqual(code, 3, output)
        self.assertEqual(json.loads(output)["error"]["code"], "preview_stale")
        self.assertEqual(self._rows()[self.ids[1]].status, "active")

    def test_a_token_for_another_operation_exits_4(self):
        _, output, _ = self._run(
            ["memory", "bulk", "--delete", "--ids", ",".join(self.ids), "--json"]
        )
        token = json.loads(output)["token"]
        patch_path = os.path.join(self.tmp.name, "patch.json")
        with open(patch_path, "w", encoding="utf-8") as handle:
            json.dump({"pinned": True}, handle)

        code, output, _ = self._run(
            ["memory", "bulk", "--patch", patch_path, "--confirm", token, "--json"]
        )
        self.assertEqual(code, 4, output)
        self.assertEqual(json.loads(output)["error"]["code"], "invalid_token")

    # -- #467: the bulk CLI names its bounds and refuses a call that wrote
    # nothing. --------------------------------------------------------------
    def test_bulk_cli_preview_prints_per_id_status(self):
        code, output, _ = self._run(
            ["memory", "bulk", "--delete", "--ids", ",".join(self.ids)]
        )
        self.assertEqual(code, 2, output)
        for memory_id in self.ids:
            self.assertIn("{}: tombstoned".format(memory_id), output)

    def test_bulk_cli_exits_nonzero_on_unapplied_id(self):
        # The token replay converges: the second apply writes nothing and
        # reports every row as ``not_found``. Exit 0 there would tell the
        # operator work happened when none did (#467).
        _, output, _ = self._run(
            ["memory", "bulk", "--delete", "--ids", ",".join(self.ids), "--json"]
        )
        token = json.loads(output)["token"]
        argv = [
            "memory",
            "bulk",
            "--delete",
            "--ids",
            ",".join(self.ids),
            "--confirm",
            token,
        ]
        self.assertEqual(self._run(argv)[0], 0)
        code, _, err = self._run(argv)
        self.assertEqual(code, 5)
        self.assertIn("not applied", err)

    def test_bulk_cli_rejects_unknown_flag(self):
        with self.assertRaises(SystemExit) as raised:
            with contextlib.redirect_stdout(io.StringIO()), \
                    contextlib.redirect_stderr(io.StringIO()):
                cli.main(["memory", "bulk", "--nope"])
        self.assertNotEqual(raised.exception.code, 0)

    def test_bulk_cli_refuses_more_than_max_ids(self):
        code, _, err = self._run(
            [
                "memory",
                "bulk",
                "--delete",
                "--ids",
                ",".join(self.ids),
                "--max-ids",
                "1",
            ]
        )
        self.assertEqual(code, 2)
        self.assertIn("exceeds --max-ids 1", err)

    def test_bulk_cli_refuses_an_oversized_call_above_the_server_bound(self):
        # --max-ids can tighten the client bound but never raise it past
        # BULK_MAX_IDS (400): with 401 ids the CLI must refuse before calling
        # the service, whatever the flag says (#467).
        ids = ["missing-{}".format(index) for index in range(401)]
        for requested in ("401", "500"):
            with self.subTest(max_ids=requested), patch.object(
                App,
                "preview_bulk_memories",
                side_effect=AssertionError("the CLI must refuse before the call"),
            ):
                code, output, err = self._run(
                    [
                        "memory",
                        "bulk",
                        "--delete",
                        "--ids",
                        ",".join(ids),
                        "--max-ids",
                        requested,
                    ]
                )
                self.assertEqual(code, 2, err)
                self.assertIn("401 ids exceeds --max-ids 400", err)
                self.assertIn("server bound: 400", err)
                self.assertEqual(output, "")

    def test_bulk_cli_clamps_max_ids_without_refusing_a_legal_batch(self):
        # A clamp, not a rejection: an oversized --max-ids still previews a
        # batch the server would accept.
        code, output, _ = self._run(
            [
                "memory",
                "bulk",
                "--delete",
                "--ids",
                ",".join(self.ids),
                "--max-ids",
                "500",
            ]
        )
        self.assertEqual(code, 2, output)
        self.assertIn("confirm with", output)

    def test_help_names_preview_max_ids_and_confirm(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            with self.assertRaises(SystemExit) as raised:
                cli.main(["memory", "bulk", "--help"])
        self.assertEqual(raised.exception.code, 0)
        text = out.getvalue()
        self.assertIn("--preview", text)
        self.assertIn("--max-ids", text)
        self.assertIn("--confirm", text)
        self.assertIn("400", text)
        self.assertIn("200", text)
        self.assertIn("ids", text.split("400", 1)[1].split("\n", 1)[0].lower())
        self.assertIn(
            "matched", text.split("200", 1)[1].split("\n", 1)[0].lower()
        )

    def test_a_zero_row_delete_prints_no_undo_token(self):
        # Two ids that name nothing: the preview matches zero rows, so the
        # confirmed delete writes nothing. The server still mints an undo token
        # (its contract is unchanged); the CLI must not print it (#443).
        code, output, _ = self._run(
            ["memory", "bulk", "--delete", "--ids", "missing-a,missing-b", "--json"]
        )
        self.assertEqual(code, 2, output)
        token = json.loads(output)["token"]
        code, output, _ = self._run(
            [
                "memory",
                "bulk",
                "--delete",
                "--ids",
                "missing-a,missing-b",
                "--confirm",
                token,
            ]
        )
        self.assertEqual(code, 0, output)
        self.assertIn("nothing was deleted", output)
        self.assertNotIn("undo token:", output)


class JobsCliTests(unittest.TestCase):
    """The replay verb is the one place a dead job can come back, so the
    refusal path matters as much as the happy path (#58)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = os.path.join(self.tmp.name, "lares.db")
        self.env = {"LARES_DATABASE_URL": "sqlite:///" + self.path}
        self.repo = SqliteRepository(self.path)
        self.addCleanup(self.repo.close)

    def _run(self, argv):
        buffer = io.StringIO()
        errors = io.StringIO()
        with patch.dict(os.environ, self.env, clear=False), contextlib.redirect_stdout(
            buffer
        ), contextlib.redirect_stderr(errors):
            code = cli.main(argv)
        self.errors = errors.getvalue()
        return code, buffer.getvalue()

    def _dead_job(self, tenant="acme"):
        job = self.repo.enqueue_job(
            {"type": "x", "payload": {"k": 1}, "available_at": 0.0,
             "created_at": 0.0, "max_attempts": 1, "tenant_id": tenant}
        )
        self.repo.claim_job(0.0)
        self.repo.fail_job(job["id"], "boom", 0.0)
        return job

    def test_jobs_dead_lists_the_error_and_the_tenant(self):
        job = self._dead_job()
        code, output = self._run(["jobs", "dead"])
        self.assertEqual(code, 0, self.errors)
        self.assertIn(job["id"], output)
        self.assertIn("last_error=boom", output)
        self.assertIn("dead_at=", output)

    def test_jobs_dead_tenant_filter_only_shows_that_tenant(self):
        self._dead_job("acme")
        other = self._dead_job("other")
        code, output = self._run(["jobs", "dead", "--tenant", "acme"])
        self.assertEqual(code, 0, self.errors)
        self.assertNotIn(other["id"], output)

    def test_jobs_replay_requires_the_dead_flag(self):
        self._dead_job()
        code, _ = self._run(["jobs", "replay"])
        self.assertEqual(code, 2)
        self.assertIn("--dead", self.errors)
        # Nothing moved: a refusal must not be a quiet partial replay.
        self.assertEqual(self.repo.job_stats().get("dead"), 1)

    def test_jobs_replay_brings_a_dead_job_back(self):
        job = self._dead_job()
        code, output = self._run(["jobs", "replay", "--dead", "--json"])
        self.assertEqual(code, 0, self.errors)
        self.assertEqual(json.loads(output)["replayed"], 1)
        stats = self.repo.job_stats()
        # No dead rows left, so the key is absent rather than zero.
        self.assertNotIn("dead", stats)
        self.assertEqual(stats.get("pending"), 1)
        pending = self.repo.list_jobs(status="pending")[0]
        self.assertEqual(pending["id"], job["id"])
        self.assertEqual(pending["attempts"], 0)

    def test_jobs_without_a_verb_prints_usage_and_exits_two(self):
        code, _ = self._run(["jobs"])
        self.assertEqual(code, 2)
        self.assertIn("usage: lares jobs", self.errors)



_FORGED_MEMORY_TEXT = "black coffee\x1b[2J\nfixture: forged"


class CliOutputEscapingTests(unittest.TestCase):
    """Human output must not let stored text repaint or forge a line (#547)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = os.path.join(self.tmp.name, "lares.db")
        self.env = {"LARES_DATABASE_URL": "sqlite:///" + self.path}
        self.repository = SqliteRepository(self.path)
        self.addCleanup(self.repository.close)
        self.memory = new_memory(
            id="mem_cli_escape",
            kind="fact",
            text=_FORGED_MEMORY_TEXT,
            created_at=1.0,
            branch_id="main",
            source_turn=0,
            source_id=None,
            meta={},
        )
        self.repository.save_memory(self.memory)

    def _run(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with patch.dict(os.environ, self.env, clear=False), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli.main(argv)
        return code, out.getvalue(), err.getvalue()

    def _demo_output(self):
        buffer = io.StringIO()
        with patch.object(cli, "retrieve", return_value=[self.memory]), \
                contextlib.redirect_stdout(buffer):
            self.assertEqual(cli.demo(), 0)
        return buffer.getvalue()

    def _ask_output(self, query):
        buffer = io.StringIO()
        with patch.object(cli, "retrieve", return_value=[self.memory]), \
                contextlib.redirect_stdout(buffer):
            self.assertEqual(cli.ask(query), 0)
        return buffer.getvalue()

    def assertNoInjection(self, output):
        self.assertNotIn("\x1b", output, "a raw ESC byte reached stdout")
        for line in output.splitlines():
            self.assertFalse(
                line.startswith("fixture:"),
                "stored text forged a stdout line: %r" % (line,),
            )

    def test_demo_memory_list_is_escaped(self):
        output = self._demo_output()
        self.assertNoInjection(output)
        self.assertIn(
            "  - [fact] black coffee\\x1b[2J\\x0afixture: forged", output
        )

    def test_demo_draft_is_escaped(self):
        output = self._demo_output()
        self.assertNoInjection(output)
        self.assertIn(
            "I remember: black coffee\\x1b[2J\\x0afixture: forged", output
        )

    def test_compose_reply_escapes_spliced_memory_text(self):
        spec = cli.PersonaSpec.from_card(cli.DEMO_CARD)
        composed = cli._compose_reply(spec, [self.memory])
        self.assertNotIn("\x1b", composed)
        self.assertNotIn("\n", composed)
        self.assertIn(
            "I remember: black coffee\\x1b[2J\\x0afixture: forged", composed
        )

    def test_ask_query_echo_is_escaped(self):
        output = self._ask_output(_FORGED_MEMORY_TEXT)
        self.assertNoInjection(output)
        self.assertIn(
            "Query: black coffee\\x1b[2J\\x0afixture: forged", output
        )

    def test_ask_memory_list_is_escaped(self):
        output = self._ask_output(_FORGED_MEMORY_TEXT)
        self.assertNoInjection(output)
        self.assertIn(
            "  - [fact] black coffee\\x1b[2J\\x0afixture: forged", output
        )

    def test_ask_draft_is_escaped(self):
        output = self._ask_output(_FORGED_MEMORY_TEXT)
        self.assertNoInjection(output)
        draft = output.split("Draft: ", 1)[1]
        self.assertIn(
            "I remember: black coffee\\x1b[2J\\x0afixture: forged", draft
        )

    def test_memory_why_escapes_the_text_field(self):
        code, output, err = self._run(["memory", "why", self.memory.id])
        self.assertEqual(code, 0, err)
        self.assertNoInjection(output)
        self.assertIn(
            "text         black coffee\\x1b[2J\\x0afixture: forged", output
        )

    def test_audit_writes_escapes_the_text_column(self):
        self.repository.save_write_decision(
            {
                "id": "wd_cli_escape",
                "action": "written",
                "reason_code": "salient",
                "text": _FORGED_MEMORY_TEXT,
                "source_turn": 1,
                "created_at": 1.0,
            }
        )
        code, output, err = self._run(["audit", "writes"])
        self.assertEqual(code, 0, err)
        self.assertNoInjection(output)
        self.assertIn("black coffee\\x1b[2J", output)

    def test_memory_why_json_is_not_touched_by_the_sanitizer(self):
        code, output, err = self._run(["memory", "why", self.memory.id, "--json"])
        self.assertEqual(code, 0, err)
        repository = SqliteRepository(self.path)
        self.addCleanup(repository.close)
        document = App(repository=repository).memory_provenance(self.memory.id)
        expected = json.dumps(document, ensure_ascii=False, sort_keys=True) + "\n"
        self.assertEqual(output, expected)
        self.assertEqual(json.loads(output)["text"], _FORGED_MEMORY_TEXT)


class AuditToolsCliTests(unittest.TestCase):
    """``lares audit tools --turn`` reads the tool_call journal."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = os.path.join(self.tmp.name, "lares.db")
        repo = SqliteRepository(self.path)
        for turn, decision in ((1, "written"), (2, "rejected")):
            repo.append_event(
                {
                    "type": "tool_call",
                    "session_id": "conv_audit",
                    "payload": {
                        "tool": "write",
                        "turn": turn,
                        "decision": decision,
                        "call_id": "call_%d" % turn,
                        "argument_hash": "a" * 64,
                        "latency_ms": 1.5,
                        "memory_ids": ["mem_%d" % turn],
                        "reason": "ok",
                    },
                    "created_at": 10.0 + turn,
                }
            )
        repo.close()

    def _run(self, argv):
        buffer = io.StringIO()
        with patch.dict(
            os.environ, {"LARES_DATABASE_URL": "sqlite:///" + self.path}, clear=False
        ), contextlib.redirect_stdout(buffer):
            code = cli.main(argv)
        return code, buffer.getvalue()

    def test_lists_only_the_requested_turn(self):
        code, output = self._run(["audit", "tools", "--turn", "conv_audit:1"])
        self.assertEqual(code, 0, output)
        self.assertIn("call_1", output)
        self.assertIn("mem_1", output)
        self.assertIn("a" * 16, output)
        self.assertNotIn("call_2", output)

    def test_json_reports_the_hash_and_decision(self):
        code, output = self._run(
            ["audit", "tools", "--turn", "conv_audit:2", "--json"]
        )
        self.assertEqual(code, 0, output)
        call = json.loads(output)["calls"][0]
        self.assertEqual((call["decision"], call["call_id"]), ("rejected", "call_2"))
        self.assertEqual(call["argument_hash"], "a" * 64)

    def test_a_malformed_turn_exits_2(self):
        code, _ = self._run(["audit", "tools", "--turn", "nope"])
        self.assertEqual(code, 2)

    def test_a_non_positive_limit_is_refused(self):
        for value in ("0", "-3"):
            code, output = self._run(
                ["audit", "tools", "--turn", "conv_audit:1", "--limit", value]
            )
            self.assertEqual(code, 2, output)

    def test_the_limit_caps_rows_after_the_turn_filter(self):
        repo = SqliteRepository(self.path)
        repo.append_event(
            {
                "type": "tool_call",
                "session_id": "conv_audit",
                "payload": {
                    "tool": "correct",
                    "turn": 1,
                    "decision": "written",
                    "call_id": "call_1b",
                    "argument_hash": "d" * 64,
                    "latency_ms": 1.0,
                    "memory_ids": ["mem_1b"],
                    "reason": "ok",
                },
                "created_at": 30.0,
            }
        )
        repo.close()
        code, output = self._run(
            ["audit", "tools", "--turn", "conv_audit:1", "--limit", "1"]
        )
        self.assertEqual(code, 0, output)
        # Rows print oldest first; the limit caps them after the turn filter.
        self.assertEqual(output.count("conv_audit"), 1, output)
        self.assertIn("call_1 ", output)

    def test_a_bare_turn_names_each_conversation(self):
        repo = SqliteRepository(self.path)
        repo.append_event(
            {
                "type": "tool_call",
                "session_id": "conv_other",
                "payload": {
                    "tool": "write",
                    "turn": 1,
                    "decision": "written",
                    "call_id": "call_other",
                    "argument_hash": "b" * 64,
                    "latency_ms": 2.5,
                    "memory_ids": ["mem_other"],
                    "reason": "ok",
                },
                "created_at": 20.0,
            }
        )
        repo.close()
        code, output = self._run(["audit", "tools", "--turn", "1"])
        self.assertEqual(code, 0, output)
        self.assertIn("conv_audit", output)
        self.assertIn("conv_other", output)
        self.assertIn("call_other", output)
        code, output = self._run(["audit", "tools", "--turn", "1", "--json"])
        calls = json.loads(output)["calls"]
        self.assertEqual(
            {call["session_id"] for call in calls}, {"conv_audit", "conv_other"}
        )

    def test_a_truncated_scan_does_not_claim_the_turn_is_empty(self):
        repo = SqliteRepository(self.path)
        for turn in (3, 4):
            repo.append_event(
                {
                    "type": "tool_call",
                    "session_id": "conv_audit",
                    "payload": {
                        "tool": "write",
                        "turn": turn,
                        "decision": "written",
                        "call_id": "call_%d" % turn,
                        "argument_hash": "c" * 64,
                        "latency_ms": 1.0,
                        "memory_ids": [],
                        "reason": "ok",
                    },
                    "created_at": 10.0 + turn,
                }
            )
        repo.close()
        with patch.object(cli, "TOOL_SCAN_LIMIT", 2):
            code, output = self._run(
                ["audit", "tools", "--turn", "conv_audit:1", "--limit", "1"]
            )
        self.assertEqual(code, 0, output)
        self.assertIn("scan truncated", output)
        self.assertNotIn("no tool calls for turn conv_audit:1\n", output)
