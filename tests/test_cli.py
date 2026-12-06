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

