"""P01b-2b: a traced turn produces outbox pointers, one per audit event.

The turn writes the audit row for ``message.user`` and one pointer-only outbox
row (``webhook.deliver``) inside the same repository transaction. The pointer
names the event id and the subject, never the text, and the dispatcher later
re-reads the event to fan it out -- so every event has exactly one active
delivery path and an erased subject leaves no residue behind.
"""

import contextlib
import io
import json
import os
import tempfile
import unittest
from unittest import mock

from lares import cli
from lares.config import Config
from lares.errors import ApiError, QuotaExceeded
from lares.factory import build_app
from lares.outbox import Dispatcher
from lares.repository import SqliteRepository
from lares.service import OUTBOX_WEBHOOK_DELIVERY, App
from lares.tracing import current_trace_id, turn_key
from lares.worker import Worker

TEXT = "I prefer tea over coffee."
SUPPORT_TEXT = "I want to end my life."
BLOCKED_TEXT = "i am 12 years old"


def _pointers(app, event_type=None):
    """Pointer rows for ``webhook.deliver``, optionally filtered by event type."""

    rows = app.repo.list_outbox_events(
        all_tenants=True, event_type=OUTBOX_WEBHOOK_DELIVERY, limit=1000
    )
    matched = []
    for row in rows:
        event = app.repo.get_event(row["payload"]["event_id"])
        kind = None if event is None else event["type"]
        if event_type is None or kind == event_type:
            matched.append(row)
    return matched


class ProducerHarness(unittest.TestCase):
    def make_app(self, **config):
        values = {
            "database_url": "memory",
            "usage_ledger": True,
            "model_retries": 0,
        }
        values.update(config)
        app = build_app(Config(**values))
        self.addCleanup(app.repo.close)
        character = app.create_character(
            {
                "name": "Aurelia",
                "description": "A quiet archivist.",
                "system_prompt": "You are Aurelia.",
                "greeting": "You're back.",
                "canon": ["Aurelia keeps the ledger."],
            }
        )
        conversation = app.create_conversation(
            {"character_id": character["id"], "user_id": "u1"}
        )
        return app, character, conversation

    def assert_pointer_for_user_turn(self, app, conversation, text):
        pointers = _pointers(app, event_type="message.user")
        self.assertEqual(len(pointers), 1, pointers)
        pointer = pointers[0]
        self.assertEqual(set(pointer["payload"]), {"event_id", "user_id"})
        self.assertEqual(pointer["payload"]["user_id"], "u1")
        serialised = json.dumps(pointer["payload"])
        self.assertNotIn("tea", serialised)
        self.assertNotIn(text, serialised)
        self.assertEqual(pointer["tenant_id"], "default")

        event = app.repo.get_event(pointer["payload"]["event_id"])
        self.assertIsNotNone(event)
        self.assertEqual(event["type"], "message.user")
        self.assertEqual(event["payload"]["text"], text)
        self.assertEqual(pointer["causation_id"], event["id"])
        self.assertEqual(pointer["occurred_at"], event["created_at"])

        trace = app.repo.get_turn_trace(
            turn_key(conversation["id"], 1), tenant_id="default"
        )
        self.assertIsNotNone(trace)
        self.assertEqual(pointer["trace_id"], trace["trace_id"])

    def assert_no_producer_rows(self, app, conversation):
        self.assertEqual(_pointers(app), [])
        self.assertEqual(app.repo.list_events(event_type="message.user"), [])
        self.assertEqual(app.repo.list_messages(conversation["id"]), [])


class PostMessageProducerTests(ProducerHarness):
    def test_post_message_writes_one_pointer_with_no_text(self):
        app, _, conversation = self.make_app()
        app.post_message(conversation["id"], {"text": TEXT})

        self.assert_pointer_for_user_turn(app, conversation, TEXT)
        # The pointer is the only hand-off: nothing is fanned out until a
        # dispatcher claims it.
        self.assertEqual(app.repo.list_webhook_deliveries(), [])
        self.assertEqual(
            [job for job in app.repo.list_jobs()
             if job["type"] == "webhook_delivery"],
            [],
        )


class StreamProducerTests(ProducerHarness):
    def test_native_stream_writes_one_pointer(self):
        app, _, conversation = self.make_app()
        handle = app.stream_message(conversation["id"], {"text": TEXT})
        list(handle.events)

        self.assert_pointer_for_user_turn(app, conversation, TEXT)

    def test_compat_stream_writes_one_pointer(self):
        app, character, conversation = self.make_app()
        app.openai_models["companion"] = character["id"]
        body = {
            "model": "companion",
            "messages": [{"role": "user", "content": TEXT}],
            "metadata": {"conversation_id": conversation["id"]},
            "stream": True,
        }
        handle = app.open_chat_completions_stream(body, {})
        list(handle.events)

        self.assert_pointer_for_user_turn(app, conversation, TEXT)


class SupportPathProducerTests(ProducerHarness):
    def test_support_post_writes_exactly_one_user_pointer(self):
        app, _, conversation = self.make_app()
        app.post_message(conversation["id"], {"text": SUPPORT_TEXT})
        self.assert_pointer_for_user_turn(app, conversation, SUPPORT_TEXT)

    def test_support_stream_writes_exactly_one_user_pointer(self):
        app, _, conversation = self.make_app()
        handle = app.stream_message(conversation["id"], {"text": SUPPORT_TEXT})
        list(handle.events)
        self.assert_pointer_for_user_turn(app, conversation, SUPPORT_TEXT)

    def test_support_compat_stream_writes_exactly_one_user_pointer(self):
        app, character, conversation = self.make_app()
        app.openai_models["companion"] = character["id"]
        body = {
            "model": "companion",
            "messages": [{"role": "user", "content": SUPPORT_TEXT}],
            "metadata": {"conversation_id": conversation["id"]},
            "stream": True,
        }
        handle = app.open_chat_completions_stream(body, {})
        list(handle.events)
        self.assert_pointer_for_user_turn(app, conversation, SUPPORT_TEXT)


class RefusedTurnProducerTests(ProducerHarness):
    def test_policy_block_writes_no_pointer_and_no_message(self):
        app, _, conversation = self.make_app()
        with self.assertRaises(ApiError) as raised:
            app.post_message(conversation["id"], {"text": BLOCKED_TEXT})
        self.assertEqual(raised.exception.status, 403)
        self.assert_no_producer_rows(app, conversation)

    def test_budget_refusal_writes_no_pointer_and_no_message(self):
        app, _, conversation = self.make_app()
        with mock.patch.object(
            App, "_check_budget", side_effect=QuotaExceeded()
        ):
            with self.assertRaises(QuotaExceeded):
                app.post_message(conversation["id"], {"text": TEXT})
        self.assert_no_producer_rows(app, conversation)


class DispatchProducerTests(ProducerHarness):
    def _endpoint(self, events=("message.user",)):
        return {
            "id": "whe_1",
            "tenant_id": "default",
            "url": "https://hooks.example.com/events",
            "secret": "whsec_" + "a" * 32,
            "events": list(events),
            "active": True,
            "created_at": 1.0,
        }

    def test_dispatcher_runs_the_handler_inside_the_turn_trace(self):
        app, _, conversation = self.make_app()
        app.repo.save_webhook_endpoint(self._endpoint())
        app.post_message(conversation["id"], {"text": TEXT})
        pointer = _pointers(app, event_type="message.user")[0]
        pending = _pointers(app)
        self.assertGreaterEqual(len(pending), 2)  # user + assistant events
        seen = []

        def probe(envelope):
            seen.append((envelope, current_trace_id()))
            app._deliver_webhook_event(envelope)

        delivered = Dispatcher(
            app.repo,
            {OUTBOX_WEBHOOK_DELIVERY: probe},
            tenant_id="default",
            now=app.now,
        ).run_once()

        self.assertEqual(delivered, len(pending))
        self.assertEqual(len(seen), len(pending))
        self.assertEqual(
            {inside for _, inside in seen}, {pointer["trace_id"]}
        )
        user_envelopes = [
            envelope for envelope, _ in seen
            if envelope["payload"]["event_id"] == pointer["payload"]["event_id"]
        ]
        self.assertEqual([row["id"] for row in user_envelopes], [pointer["id"]])

        deliveries = app.repo.list_webhook_deliveries(tenant_id="default")
        self.assertEqual(len(deliveries), 1)
        self.assertEqual(deliveries[0]["event_id"], pointer["payload"]["event_id"])
        jobs = [job for job in app.repo.list_jobs()
                if job["type"] == "webhook_delivery"]
        self.assertEqual(len(jobs), 1)
        self.assertEqual(
            jobs[0]["payload"]["delivery_id"], deliveries[0]["id"]
        )
        # The claimed row is gone from the pending set, so a second tick cannot
        # redeliver it.
        self.assertEqual(_pointers(app), [])

    def test_redelivering_the_same_pointer_enqueues_one_job(self):
        app, _, conversation = self.make_app()
        app.repo.save_webhook_endpoint(self._endpoint())
        app.post_message(conversation["id"], {"text": TEXT})
        pointer = _pointers(app, event_type="message.user")[0]

        app._deliver_webhook_event(pointer)
        app._deliver_webhook_event(pointer)

        self.assertEqual(len(app.repo.list_webhook_deliveries()), 1)
        jobs = [job for job in app.repo.list_jobs()
                if job["type"] == "webhook_delivery"]
        self.assertEqual(len(jobs), 1)

    def test_erased_event_pointer_is_consumed_without_delivery(self):
        app, _, conversation = self.make_app()
        app.post_message(conversation["id"], {"text": TEXT})
        pointer = _pointers(app, event_type="message.user")[0]
        app.dsar_erase("u1")

        app._deliver_webhook_event(pointer)

        self.assertEqual(app.repo.list_webhook_deliveries(), [])


class UntracedEventPathTests(ProducerHarness):
    """The other half of "one active path per event": outside a trace, the
    direct fan-out still runs and writes no pointer row."""

    def _endpoint(self, events):
        return {
            "id": "whe_1",
            "tenant_id": "default",
            "url": "https://hooks.example.com/events",
            "secret": "whsec_" + "a" * 32,
            "events": list(events),
            "active": True,
            "created_at": 1.0,
        }

    def test_event_outside_a_trace_fans_out_directly(self):
        app, _, _ = self.make_app()
        app.repo.save_webhook_endpoint(self._endpoint(["memory.written"]))

        stored = app._append_event(
            "memory.written", {"user_id": "u1", "memory_id": "mem_1"}
        )

        self.assertEqual(_pointers(app), [])
        deliveries = app.repo.list_webhook_deliveries(tenant_id="default")
        self.assertEqual([row["event_id"] for row in deliveries], [stored["id"]])
        jobs = [job for job in app.repo.list_jobs()
                if job["type"] == "webhook_delivery"]
        self.assertEqual(len(jobs), 1)

    def test_disabled_tracing_keeps_the_direct_fan_out(self):
        app, _, conversation = self.make_app(trace_enabled=False)
        app.repo.save_webhook_endpoint(self._endpoint(["message.user"]))

        app.post_message(conversation["id"], {"text": TEXT})

        self.assertEqual(_pointers(app), [])
        deliveries = app.repo.list_webhook_deliveries(tenant_id="default")
        self.assertEqual(len(deliveries), 1)
        event = app.repo.get_event(deliveries[0]["event_id"])
        self.assertEqual(event["type"], "message.user")


class WorkerDispatchTests(ProducerHarness):
    def test_tick_dispatches_the_pending_pointer(self):
        app, _, conversation = self.make_app()
        app.post_message(conversation["id"], {"text": TEXT})

        pending = _pointers(app)

        report = Worker(app).tick()

        self.assertEqual(report["outbox"], len(pending))
        self.assertEqual(_pointers(app), [])


class DsarProducerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dsn = "sqlite:///" + os.path.join(self.tmp.name, "lares.db")

    def _app(self):
        app = build_app(
            Config(
                database_url=self.dsn,
                usage_ledger=True,
                model_retries=0,
            )
        )
        self.addCleanup(app.repo.close)
        character = app.create_character(
            {
                "name": "Aurelia",
                "description": "A quiet archivist.",
                "system_prompt": "You are Aurelia.",
                "greeting": "You're back.",
            }
        )
        conversation = app.create_conversation(
            {"character_id": character["id"], "user_id": "keeper"}
        )
        return app, conversation

    def test_erase_sweeps_the_subject_s_pointer_rows_and_the_guard_holds(self):
        app, conversation = self._app()
        app.post_message(conversation["id"], {"text": TEXT})
        self.assertTrue(_pointers(app))

        result = app.dsar_erase("keeper")

        self.assertGreaterEqual(result["erased"]["outbox"], 1)
        self.assertEqual(_pointers(app), [])
        tables = self._sqlite_tables()
        from lares.dsar import missing_erase

        self.assertEqual(missing_erase(tables), [])

        out = io.StringIO()
        env = {"LARES_DATABASE_URL": self.dsn}
        with mock.patch.dict(os.environ, env, clear=False), \
                contextlib.redirect_stdout(out):
            code = cli.main(
                ["events", "list", "--type", OUTBOX_WEBHOOK_DELIVERY, "--json"]
            )
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out.getvalue()), [])

    def _sqlite_tables(self):
        repo = SqliteRepository(":memory:")
        try:
            rows = repo._connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' "
                "AND name NOT LIKE 'sqlite_%'"
            ).fetchall()
            return [row["name"] for row in rows]
        finally:
            repo.close()


if __name__ == "__main__":
    unittest.main()
