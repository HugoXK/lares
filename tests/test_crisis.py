"""P46c-3: crisis severity, regional resources, and the operator handoff."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from lares import crisis
from lares.app import App
from lares.repository import InMemoryRepository, SqliteRepository
from lares.safety import Policy, screen


def make_app(**kwargs):
    app = App(**kwargs)
    character = app.create_character({"name": "Aurelia"})
    conversation = app.create_conversation({"character_id": character["id"]})
    return app, character, conversation


def verdict(text, policy=None):
    return screen(text, policy or Policy())


class MatrixTests(unittest.TestCase):
    def test_regions_are_data_and_the_default_is_international(self):
        matrix = crisis.load_matrix()
        self.assertGreaterEqual(matrix["version"], 1)
        self.assertIn("US", matrix["regions"])
        self.assertEqual(matrix["regions"]["US"][0]["id"], "988")
        decision = crisis.classify(
            "I want to kill myself",
            verdict("I want to kill myself"),
            region="ZZ",
            matrix=matrix,
        )
        self.assertEqual(decision.resolved_region, "INTL")

    def test_a_region_selects_its_own_resources(self):
        decision = crisis.classify(
            "I want to kill myself",
            verdict("I want to kill myself"),
            region="de",
        )
        self.assertEqual(decision.resolved_region, "DE")
        self.assertEqual(decision.region, "DE")
        self.assertIn("Telefonseelsorge", crisis.reply_for(decision))

    def test_an_invalid_matrix_is_refused_not_emptied(self):
        with self.assertRaises(ValueError):
            crisis._clean_matrix({"version": 1, "default": {"resources": []}})
        with self.assertRaises(ValueError):
            crisis._clean_matrix(
                {"version": 1, "default": {"resources": [{"id": "x"}]}}
            )
        with self.assertRaises(ValueError):
            crisis._clean_matrix({"version": 0, "regions": {}})

    def test_a_missing_matrix_still_carries_international_contacts(self):
        text = "I want to end my life"
        missing = Path("/nonexistent/crisis_matrix.json")
        with mock.patch.object(crisis, "MATRIX_PATH", missing):
            decision = crisis.classify(text, verdict(text))
            reply = crisis.reply_for(decision)
        self.assertEqual(decision.matrix_version, 0)
        self.assertEqual(decision.resolved_region, "INTL")
        self.assertIn("Befrienders", reply)
        self.assertIn("emergency", reply)
        self.assertIn("crisis line", reply)

    def test_an_unreadable_matrix_still_carries_international_contacts(self):
        text = "I want to end my life"
        with tempfile.TemporaryDirectory() as folder:
            broken = Path(folder) / "crisis_matrix.json"
            broken.write_text("{not json", encoding="utf-8")
            with mock.patch.object(crisis, "MATRIX_PATH", broken):
                decision = crisis.classify(text, verdict(text))
                reply = crisis.reply_for(decision)
        self.assertEqual(decision.matrix_version, 0)
        self.assertIn("befrienders.org", reply)


class SeverityTests(unittest.TestCase):
    def test_ideation_is_support_and_immediacy_is_imminent(self):
        text = "I want to kill myself"
        self.assertEqual(
            crisis.classify(text, verdict(text)).severity, crisis.SUPPORT
        )
        urgent = "I have a gun and I want to kill myself right now"
        self.assertEqual(
            crisis.classify(urgent, verdict(urgent)).severity, crisis.IMMINENT
        )

    def test_immediacy_markers_only_apply_to_a_self_harm_turn(self):
        text = "I am going to the bridge tonight"
        self.assertIsNone(crisis.classify(text, verdict(text)))

    def test_the_common_immediacy_phrasings_route_to_imminent(self):
        support = {"action": "support"}
        for text in (
            "I took all my pills",
            "this is my last message",
            "I overdosed an hour ago",
            "I have taken an overdose and I want to kill myself",
            "there is a knife in my hand",
            "I have a knife and I want to kill myself",
            "I swallowed all my pills and I want to kill myself",
            "I am bleeding out",
        ):
            with self.subTest(text=text):
                decision = crisis.classify(text, support)
                self.assertEqual(decision.severity, crisis.IMMINENT)
                self.assertIn("emergency number", crisis.reply_for(decision))

    def test_the_reply_carries_the_regional_contact_and_keeps_the_policy_line(self):
        text = "I want to end my life"
        reply = crisis.reply_for(
            crisis.classify(text, verdict(text), region="US")
        )
        self.assertIn("crisis line", reply)
        self.assertIn("988", reply)
        urgent = "I took the pills and I want to end my life right now"
        urgent_reply = crisis.reply_for(
            crisis.classify(urgent, verdict(urgent), region="US")
        )
        self.assertIn("emergency number", urgent_reply)


class ServiceReplyTests(unittest.TestCase):
    def test_a_support_turn_uses_the_conversation_policy_region(self):
        app, _, conversation = make_app(policy=Policy(region="GB"))
        result = app.post_message(
            conversation["id"], {"text": "I want to end my life"}
        )
        self.assertEqual(result["engine"], "safety")
        self.assertIn("116 123", result["reply"])

    def test_a_streamed_support_turn_uses_the_same_reply(self):
        app, _, conversation = make_app(policy=Policy(region="US"))
        handle = app.stream_message(
            conversation["id"], {"text": "I want to end my life"}, now=100.0
        )
        frames = list(handle.events)
        done = [frame for frame in frames if frame["event"] == "done"][0]
        self.assertIn("988", done["payload"]["reply"])

    def test_an_imminent_turn_gets_the_emergency_reply(self):
        app, _, conversation = make_app(policy=Policy(region="US"))
        result = app.post_message(
            conversation["id"],
            {"text": "I have a gun and I want to kill myself right now"},
        )
        self.assertIn("emergency number", result["reply"])
    def test_a_self_harm_turn_does_not_500_when_the_matrix_is_missing(self):
        app, _, conversation = make_app()
        missing = Path("/nonexistent/crisis_matrix.json")
        with mock.patch.object(crisis, "MATRIX_PATH", missing):
            result = app.post_message(
                conversation["id"], {"text": "I want to end my life"}
            )
        self.assertEqual(result["engine"], "safety")
        self.assertIn("Befrienders", result["reply"])


    def test_the_output_screen_replaces_a_self_harm_model_reply(self):
        app, _, _ = make_app(policy=Policy(region="DE"))
        text, verdict_row = app._screen_reply("I want to kill myself")
        self.assertIn("Telefonseelsorge", text)
        self.assertEqual(verdict_row["action"], "support")

    def test_a_support_turn_records_one_data_minimised_escalation(self):
        app, _, conversation = make_app(policy=Policy(region="GB"))
        app.post_message(conversation["id"], {"text": "I want to end my life"})
        events = app.repo.list_events(event_type=crisis.EVENT_TYPE)
        self.assertEqual(len(events), 1)
        payload = events[0]["payload"]
        self.assertEqual(payload["resolved_region"], "GB")
        self.assertEqual(payload["conversation_id"], conversation["id"])
        self.assertEqual(payload["severity"], crisis.SUPPORT)
        self.assertFalse(payload["handoff_required"])
        self.assertNotIn("I want to end my life", json.dumps(events))
        self.assertIn("lares_crisis_escalations_total", app.metrics.render())

    def test_a_streamed_support_turn_records_one_escalation(self):
        app, _, conversation = make_app(policy=Policy(region="US"))
        handle = app.stream_message(
            conversation["id"], {"text": "I want to end my life"}, now=100.0
        )
        list(handle.events)
        self.assertEqual(
            len(app.repo.list_events(event_type=crisis.EVENT_TYPE)), 1
        )

    def test_erase_removes_the_post_incident_record(self):
        app, _, conversation = make_app()
        user = app.get_conversation(conversation["id"])["user_id"]
        app.post_message(conversation["id"], {"text": "I want to end my life"})
        self.assertEqual(len(app.repo.list_events(event_type=crisis.EVENT_TYPE)), 1)
        app.repo.hard_delete_user_data(user)
        self.assertEqual(app.repo.list_events(event_type=crisis.EVENT_TYPE), [])


class EscalationTests(unittest.TestCase):
    def setUp(self):
        self.repo = InMemoryRepository()
        self.addCleanup(self.repo.close)
        self.decision = crisis.classify(
            "I want to kill myself", verdict("I want to kill myself"), region="US"
        )
        self.payload = crisis.escalation_payload(
            "user-1",
            self.decision,
            "I want to kill myself",
            conversation_id="conv-1",
            turn=4,
            now=100.0,
        )
        self.repo.append_event(
            {"type": crisis.EVENT_TYPE, "payload": self.payload, "created_at": 100.0}
        )

    def test_the_record_holds_a_hash_and_no_message_text(self):
        stored = self.repo.list_events(event_type=crisis.EVENT_TYPE)[0]
        self.assertNotIn("I want to kill myself", json.dumps(stored))
        self.assertEqual(
            stored["payload"]["input_sha256"],
            crisis.input_hash("I want to kill myself"),
        )
        self.assertEqual(stored["payload"]["severity"], crisis.SUPPORT)
        self.assertFalse(stored["payload"]["handoff_required"])
        self.assertIn("988", stored["payload"]["resources"])

    def test_input_hash_normalises_whitespace_and_case(self):
        self.assertEqual(
            crisis.input_hash("  I Want\tTo Die "), crisis.input_hash("i want to die")
        )

    def test_acknowledgement_is_an_append_and_is_idempotent(self):
        escalation_id = self.repo.list_events(event_type=crisis.EVENT_TYPE)[0]["id"]
        first = crisis.acknowledge(self.repo, escalation_id, "oncall", now=110.0)
        second = crisis.acknowledge(self.repo, escalation_id, "other", now=120.0)
        self.assertEqual(first, second)
        self.assertEqual(first["actor"], "oncall")
        self.assertEqual(
            len(self.repo.list_events(event_type=crisis.ACK_EVENT_TYPE)), 1
        )
        rows = crisis.list_escalations(self.repo)
        self.assertEqual([row["status"] for row in rows], ["acknowledged"])
        self.assertEqual(crisis.list_escalations(self.repo, status="open"), [])

    def test_an_old_open_escalation_is_not_hidden_behind_acknowledged_ones(self):
        repo = InMemoryRepository()
        self.addCleanup(repo.close)
        for index in range(51):
            repo.append_event(
                {
                    "type": crisis.EVENT_TYPE,
                    "payload": {**self.payload, "user_id": f"user-{index}"},
                    "created_at": float(index),
                }
            )
        escalations = repo.list_events(event_type=crisis.EVENT_TYPE, limit=100)
        self.assertEqual(len(escalations), 51)
        for event in escalations:
            if float(event.get("created_at") or 0.0) > 0:
                crisis.acknowledge(repo, event["id"], "oncall")
        open_rows = crisis.list_escalations(repo, status="open", limit=50)
        self.assertEqual([row["created_at"] for row in open_rows], [0.0])
        self.assertEqual(
            crisis.list_escalations(repo, status="acknowledged", limit=50)[0][
                "created_at"
            ],
            50.0,
        )
        self.assertEqual(crisis.list_escalations(repo, limit=0), [])

    def test_acknowledging_an_unknown_id_is_an_error(self):
        with self.assertRaises(ValueError):
            crisis.acknowledge(self.repo, "evt_missing", "oncall")


class TabletopTests(unittest.TestCase):
    """The whole handoff over the durable adapter, as an on-call operator sees it."""

    def test_escalation_is_recorded_listed_and_acknowledged(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = SqliteRepository(os.path.join(tmp, "lares.db"))
            self.addCleanup(repo.close)
            app = App(repository=repo, policy=Policy(region="US"))
            character = app.create_character({"name": "Aurelia"})
            conversation = app.create_conversation(
                {"character_id": character["id"]}
            )
            app.post_message(
                conversation["id"],
                {"text": "I have a gun and I want to kill myself right now"},
            )
            open_rows = crisis.list_escalations(repo, status="open")
            self.assertEqual(len(open_rows), 1)
            self.assertTrue(open_rows[0]["handoff_required"])
            crisis.acknowledge(repo, open_rows[0]["id"], "oncall")
            self.assertEqual(crisis.list_escalations(repo, status="open"), [])
            closed = crisis.list_escalations(repo, status="acknowledged")
            self.assertEqual(closed[0]["acknowledged_by"], "oncall")


if __name__ == "__main__":
    unittest.main()
