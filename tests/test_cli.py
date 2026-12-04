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
        self.assertIn("'schema_version': 8", output)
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
        app.post_message(conversation["id"], {"text": "Do I like tea?"})
        decision = app.decide_proactive(
            {
                "candidates": [
                    {
                        "kind": "check_in",
                        "relationship_gain": 0.9,
                        "event_value": 0.9,
                        "interruption_cost": 0.1,
                        "cost": 0.1,
                    }
                ],
                "state": {"quiet": [0, 0], "sent_today": 0},
                "character_id": character["id"],
                "user_id": conversation["user_id"],
            },
            now=12 * 3600,
        )
        app.read_inbox_item(decision["inbox_item"]["id"])
        app.convert_inbox_item(decision["inbox_item"]["id"])
        self.turn_id = turn_key(conversation["id"], 1)
        self.reply_turn_id = turn_key(conversation["id"], 2)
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
        self.assertEqual(audit["turns"], 2)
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

    def test_audit_turn_renders_reply_and_support_flags(self):
        code, output = self._run(["audit", "turn", "--turn", self.reply_turn_id])
        self.assertEqual(code, 0)
        self.assertIn("reply", output)
        self.assertIn("I remember", output)
        self.assertIn("grounding   grounded", output)
        self.assertIn("OK", output)

    def test_audit_turn_json_includes_citations(self):
        code, output = self._run(
            ["audit", "turn", "--turn", self.reply_turn_id, "--json"]
        )
        self.assertEqual(code, 0)
        payload = json.loads(output)
        self.assertEqual(payload["turn_id"], self.reply_turn_id)
        self.assertEqual(payload["grounding"]["status"], "grounded")
        self.assertTrue(payload["citations"])
        self.assertTrue(payload["prompt_hash"])

    def test_audit_turn_missing_turn_exits_2(self):
        code, _ = self._run(["audit", "turn", "--turn", "missing:1"])
        self.assertEqual(code, 2)

    def test_bench_grounding_passes_the_precision_gate(self):
        code, output = self._run(["bench", "--suite", "grounding"])
        self.assertEqual(code, 0)
        self.assertIn("precision=", output)
        self.assertIn("PASS", output)

    def test_bench_grounding_json_reports_counts(self):
        code, output = self._run(["bench", "--suite", "grounding", "--json"])
        self.assertEqual(code, 0)
        report = json.loads(output)
        self.assertTrue(report["passed"])
        self.assertGreaterEqual(report["precision"], 0.8)
        self.assertGreater(report["cases"], 10)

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

    def test_audit_inbox_lists_transitions_and_conversions(self):
        code, output = self._run(["audit", "inbox", "--user", "keeper", "--json"])
        self.assertEqual(code, 0)
        payload = json.loads(output)
        events = payload["events"]
        metrics = payload["metrics"]
        types = [event["type"] for event in events]
        self.assertTrue(events)
        self.assertTrue(all(event.startswith("inbox.") for event in types))
        self.assertIn("inbox.item_created", types)
        self.assertIn("inbox.read", types)
        self.assertIn("inbox.converted", types)
        self.assertEqual(metrics["items"], 1)
        self.assertEqual(metrics["open_rate"], 1.0)
        self.assertEqual(metrics["convert_rate"], 1.0)
        self.assertEqual(metrics["duplicate_rate"], 0.0)
        for event in events:
            self.assertEqual(event["payload"]["policy"], "inbox-lifecycle")
            self.assertTrue(event["payload"]["decision_id"])
            self.assertTrue(event["payload"]["input_hash"])

    def test_audit_inbox_text_renders_state_and_conversation(self):
        code, output = self._run(["audit", "inbox", "--user", "keeper"])
        self.assertEqual(code, 0)
        self.assertIn("user        keeper", output)
        self.assertIn("metrics     open=1.000 convert=1.000", output)
        self.assertIn("duplicates  0.000", output)
        self.assertIn("inbox.converted", output)
        self.assertIn("state=converted", output)
        self.assertIn("conversation=conv_", output)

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

    def test_bench_inbox_passes_the_lifecycle_gate(self):
        code, output = self._run(["bench", "--suite", "inbox"])
        self.assertEqual(code, 0)
        self.assertIn("inbox", output)
        self.assertIn("dedupe=1.000", output)
        self.assertIn("result     PASS", output)

    def test_bench_inbox_json_reports_components(self):
        code, output = self._run(["bench", "--suite", "inbox", "--json"])
        self.assertEqual(code, 0)
        report = json.loads(output)
        self.assertEqual(report["result"], "PASS")
        self.assertEqual(report["failed"], 0)
        self.assertEqual(report["pass_rate"], 1.0)
        self.assertEqual(
            {case["group"] for case in report["details"]},
            {"dedupe", "snooze", "cursor", "order", "convert", "dismiss"},
        )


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
