"""``decision.recorded`` contract: shape, hashing, filtering, one write point."""

import contextlib
import io
import json
import os
import tempfile
import unittest
from unittest import mock

from lares import cli
from lares.config import Config
from lares.decision import (
    DECISION_EVENT_TYPE,
    DECISION_RECORD_FIELDS,
    DECISION_RECORD_VERSION,
    DecisionRecord,
    decision_event_failures,
    hash_inputs,
    record_decision,
    reset_decision_event_failures,
)
from lares.errors import ApiError
from lares.grounding import GROUNDING_POLICY_VERSION
from lares.memory import Memory
from lares.repository import InMemoryRepository, SqliteRepository
from lares.safety import Policy
from lares.service import App, ExtractionRecord
from lares.tracing import turn_key


def build(**overrides):
    values = {
        "tenant_id": "tenant-a",
        "actor": "system",
        "action": "memory_write",
        "subject": "mem_1",
        "inputs": {"script": "memory_write", "text": "I prefer tea over coffee."},
        "policy_version": "4",
        "model_version": "deepseek-chat",
        "trace_id": "req_abc",
        "created_at": 1700000000.0,
    }
    values.update(overrides)
    return DecisionRecord.build(**values)


class DecisionRecordShapeTests(unittest.TestCase):
    def test_document_has_exactly_the_thirteen_fields(self):
        document = build().to_document()
        self.assertEqual(len(document), 13)
        self.assertEqual(tuple(document), DECISION_RECORD_FIELDS)
        self.assertEqual(document["version"], DECISION_RECORD_VERSION)
        self.assertIsInstance(document["version"], int)
        self.assertGreaterEqual(document["version"], 1)

    def test_same_inputs_share_a_hash_but_not_a_decision_id(self):
        first, second = build(), build()
        self.assertEqual(first.inputs_hash, second.inputs_hash)
        self.assertNotEqual(first.decision_id, second.decision_id)

    def test_hash_is_order_insensitive_and_input_sensitive(self):
        self.assertEqual(
            hash_inputs({"text": "a", "script": "memory_write"}),
            hash_inputs({"script": "memory_write", "text": "a"}),
        )
        self.assertNotEqual(
            hash_inputs({"script": "memory_write", "text": "a"}),
            hash_inputs({"script": "memory_write", "text": "b"}),
        )

    def test_hash_is_sha256_of_the_canonical_json(self):
        import hashlib

        document = {"b": 2, "a": 1}
        canonical = json.dumps(document, sort_keys=True, separators=(",", ":"))
        self.assertEqual(
            hash_inputs(document),
            hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
        )

    def test_validation_rejects_an_empty_required_field(self):
        for name in ("tenant_id", "actor", "action", "subject", "policy_version"):
            with self.subTest(field=name):
                with self.assertRaises(ValueError):
                    build(**{name: " "})

    def test_validation_rejects_non_numeric_scores_and_bad_versions(self):
        with self.assertRaises(ValueError):
            DecisionRecord(
                decision_id="dec_1",
                tenant_id="t",
                actor="system",
                action="memory_write",
                subject="mem_1",
                inputs_hash="0" * 64,
                policy_version="4",
                model_version="m",
                scores={"score": "high"},
                created_at=1.0,
                version=1,
            ).validated()
        with self.assertRaises(ValueError):
            DecisionRecord(
                decision_id="dec_1",
                tenant_id="t",
                actor="system",
                action="memory_write",
                subject="mem_1",
                inputs_hash="0" * 64,
                policy_version="4",
                model_version="m",
                created_at=1.0,
                version=0,
            ).validated()

    def test_from_document_round_trips_every_field(self):
        original = build(scores={"importance": 0.7})
        restored = DecisionRecord.from_document(original.to_document())
        self.assertEqual(restored.to_document(), original.to_document())

    def test_from_document_tolerates_a_newer_version(self):
        document = build().to_document()
        document["version"] = DECISION_RECORD_VERSION + 1
        document["unknown_future_field"] = "ignored"
        restored = DecisionRecord.from_document(document)
        self.assertEqual(restored.version, DECISION_RECORD_VERSION + 1)
        self.assertNotIn("unknown_future_field", restored.to_document())


class PolicyVersionSourceTests(unittest.TestCase):
    def test_config_reads_the_grounding_policy_version(self):
        self.assertEqual(Config().policy_version, GROUNDING_POLICY_VERSION)

    def test_decision_module_holds_no_version_literal(self):
        import inspect

        import lares.decision as module

        source = inspect.getsource(module)
        # The record has to read the version from configuration; a copy of the
        # literal would let a policy bump leave old records behind.
        self.assertNotIn('"4"', source)
        self.assertNotIn("'4'", source)


class RecordDecisionTests(unittest.TestCase):
    def setUp(self):
        reset_decision_event_failures()

    def test_appends_one_event_with_the_full_document(self):
        repo = InMemoryRepository()
        decision = build()
        written = record_decision(repo, decision, session_id="conv_1")

        self.assertEqual(written, decision.decision_id)
        events = repo.list_events(event_type=DECISION_EVENT_TYPE)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["type"], DECISION_EVENT_TYPE)
        self.assertEqual(events[0]["session_id"], "conv_1")
        self.assertEqual(events[0]["payload"], decision.to_document())

    def test_a_failing_repository_never_raises_and_is_counted(self):
        class Broken:
            def append_event(self, event):
                raise RuntimeError("journal is down")

        self.assertIsNone(record_decision(Broken(), build()))
        self.assertEqual(decision_event_failures(), 1)

    def test_event_type_filter_excludes_other_types(self):
        repo = InMemoryRepository()
        repo.append_event({"type": "memory.written", "payload": {"ids": []}})
        record_decision(repo, build())

        only_decisions = repo.list_events(event_type=DECISION_EVENT_TYPE)
        self.assertEqual([event["type"] for event in only_decisions], [DECISION_EVENT_TYPE])
        self.assertEqual(repo.list_events(event_type="not.a.type"), [])

    def test_no_filter_still_returns_every_event(self):
        repo = InMemoryRepository()
        repo.append_event({"type": "memory.written", "payload": {"ids": []}})
        record_decision(repo, build())
        self.assertEqual(len(repo.list_events()), 2)
        self.assertEqual(repo.list_events(session_id="other"), [])

    def test_limit_is_honoured_by_the_filtered_read(self):
        repo = InMemoryRepository()
        for index in range(3):
            record_decision(repo, build(subject=f"mem_{index}"))
        self.assertEqual(len(repo.list_events(event_type=DECISION_EVENT_TYPE, limit=2)), 2)
        self.assertEqual(repo.list_events(event_type=DECISION_EVENT_TYPE, limit=0), [])


class SqliteEventTypeFilterTests(unittest.TestCase):
    def setUp(self):
        self.repo = SqliteRepository(":memory:")

    def tearDown(self):
        self.repo.close()

    def test_filter_and_default_read_agree_with_the_in_memory_repository(self):
        self.repo.append_event({"type": "memory.written", "payload": {"ids": []}})
        decision = build()
        record_decision(self.repo, decision, session_id="conv_1")

        decisions = self.repo.list_events(event_type=DECISION_EVENT_TYPE)
        self.assertEqual(len(decisions), 1)
        self.assertEqual(decisions[0]["payload"], decision.to_document())
        self.assertEqual(len(self.repo.list_events()), 2)
        self.assertEqual(
            len(self.repo.list_events(session_id="conv_1", event_type=DECISION_EVENT_TYPE)),
            1,
        )
        self.assertEqual(self.repo.list_events(event_type="not.a.type"), [])


class MemoryWriteDecisionTests(unittest.TestCase):
    """One real write point: a settled turn that writes a memory."""

    def setUp(self):
        reset_decision_event_failures()
        self.app = App()
        self.character = self.app.create_character(
            {
                "name": "Aurelia",
                "description": "A quiet archivist.",
                "system_prompt": "You are Aurelia.",
                "greeting": "You're back.",
                "canon": ["Aurelia keeps the ledger."],
            }
        )
        self.conversation = self.app.create_conversation(
            {"character_id": self.character["id"]}
        )

    def turn(self, text):
        return self.app.post_message(self.conversation["id"], {"text": text})

    def test_one_memory_write_emits_one_decision(self):
        self.turn("I prefer tea over coffee.")
        memories = self.app.list_memories(self.character["id"])
        self.assertEqual(len(memories), 1)

        records = _payloads(self.app, "memory_write")
        self.assertEqual(len(records), 1)
        payload = records[0]
        self.assertEqual(tuple(payload), DECISION_RECORD_FIELDS)
        self.assertEqual(payload["action"], "memory_write")
        self.assertEqual(payload["actor"], "system")
        self.assertEqual(payload["subject"], memories[0]["id"])
        self.assertEqual(payload["outcome"], "written")
        self.assertEqual(payload["tenant_id"], "default")
        self.assertTrue(payload["trace_id"])
        self.assertEqual(payload["policy_version"], self.app.policy_version)
        self.assertEqual(payload["model_version"], self.app.model_version)
        self.assertEqual(payload["version"], DECISION_RECORD_VERSION)

    def test_the_same_write_twice_keeps_the_hash_and_changes_the_id(self):
        # Driven through the write point directly: the store deduplicates a
        # repeated memory inside one conversation, so a second real turn would
        # not write at all. Deciding the same content twice must still produce
        # one input hash and two distinct decisions.
        self.turn("I prefer tea over coffee.")
        memory = Memory.from_dict(self.app.list_memories(self.character["id"])[0])
        record = ExtractionRecord(
            conversation_id=self.conversation["id"],
            character_id=self.character["id"],
            user_id="user-1",
            branch_id="main",
            turn=2,
            text="I prefer tea over coffee.",
            source_id="src-1",
            tenant_id="default",
        )
        self.app._record_decisions([memory], record)
        self.app._record_decisions([memory], record)

        records = _payloads(self.app, "memory_write")
        self.assertEqual(len(records), 3)
        # Newest first: the two synthetic decisions share one input document.
        repeated = records[:2]
        self.assertEqual(len({entry["inputs_hash"] for entry in repeated}), 1)
        self.assertEqual(len({entry["decision_id"] for entry in records}), 3)

    def test_the_read_model_can_reconstruct_a_turn_end_to_end(self):
        self.turn("I prefer tea over coffee.")
        records = _payloads(self.app, "memory_write")
        self.assertEqual(len(records), 1)
        restored = DecisionRecord.from_document(records[0])
        self.assertEqual(restored.action, "memory_write")
        self.assertEqual(restored.to_document(), records[0])

    def test_owner_scoped_read_does_not_return_decision_events(self):
        # Documented stand-in: the 13-key payload carries no ``user_id``, so the
        # owner predicate cannot see decision events until S2 adds a tenant
        # filter. This pins the gap instead of hiding it.
        self.turn("I prefer tea over coffee.")
        owned = self.app.repo.list_events(owner_id="nobody", limit=100)
        self.assertEqual(
            [event for event in owned if event["type"] == DECISION_EVENT_TYPE], []
        )

    def test_a_turn_that_writes_nothing_emits_no_write_decision(self):
        # A retrieval decision still exists -- the turn did retrieve nothing,
        # which is itself a decision worth recording.
        self.turn("Hello there.")
        self.assertEqual(_payloads(self.app, "memory_write"), [])
        self.assertEqual(len(_payloads(self.app, "retrieval")), 1)

    def test_a_failing_journal_does_not_break_the_write(self):
        class Broken:
            def __getattr__(self, name):
                raise AssertionError("repository should not be used")

        original = self.app.repo.append_event

        def flaky(event):
            if event["type"] == DECISION_EVENT_TYPE:
                raise RuntimeError("journal is down")
            return original(event)

        self.app.repo.append_event = flaky
        self.turn("I prefer tea over coffee.")
        self.assertEqual(len(self.app.list_memories(self.character["id"])), 1)
        # Two lost appends: the retrieval decision and the memory write.
        self.assertEqual(decision_event_failures(), 2)


def _payloads(app, action):
    return [
        event["payload"]
        for event in app.list_events(event_type=DECISION_EVENT_TYPE)
        if event["payload"]["action"] == action
    ]


class RetrievalDecisionTests(unittest.TestCase):
    """The second write point: retrieval decides what the model may see."""

    def setUp(self):
        reset_decision_event_failures()
        self.app = App()
        character = self.app.create_character(
            {
                "name": "Aurelia",
                "description": "A quiet archivist.",
                "system_prompt": "You are Aurelia.",
                "greeting": "You're back.",
                "canon": ["Aurelia keeps the ledger."],
            }
        )
        self.character_id = character["id"]
        self.conversation = self.app.create_conversation(
            {"character_id": self.character_id}
        )

    def turn(self, text):
        return self.app.post_message(self.conversation["id"], {"text": text})

    def test_a_turn_appends_one_retrieval_decision(self):
        self.turn("I prefer tea over coffee.")

        records = _payloads(self.app, "retrieval")
        self.assertEqual(len(records), 1)
        payload = records[0]
        self.assertEqual(tuple(payload), DECISION_RECORD_FIELDS)
        self.assertEqual(payload["subject"], self.character_id)
        self.assertEqual(payload["actor"], "system")
        self.assertEqual(payload["tenant_id"], "default")
        self.assertEqual(payload["outcome"], "empty")
        self.assertEqual(payload["scores"]["candidate_count"], 0.0)
        self.assertEqual(payload["scores"]["selected_count"], 0.0)
        self.assertEqual(payload["policy_version"], self.app.policy_version)
        self.assertEqual(payload["model_version"], self.app.model_version)
        self.assertEqual(payload["version"], DECISION_RECORD_VERSION)
        self.assertTrue(payload["trace_id"])

    def test_a_later_turn_selects_the_memory_and_says_so(self):
        self.turn("I prefer tea over coffee.")
        self.turn("What did I say I prefer?")

        records = _payloads(self.app, "retrieval")
        self.assertEqual(len(records), 2)
        newest = records[0]  # newest first
        self.assertEqual(newest["outcome"], "selected")
        self.assertEqual(newest["scores"]["candidate_count"], 1.0)
        self.assertEqual(newest["scores"]["selected_count"], 1.0)
        self.assertGreater(newest["scores"]["selected_chars"], 0.0)

    def test_two_equivalent_retrievals_share_a_hash_not_an_id(self):
        self.turn("I prefer tea over coffee.")
        self.app._retrieve_memories(self.character_id, "main", "tea", 1700000000.0)
        self.app._retrieve_memories(self.character_id, "main", "tea", 1700000000.0)

        records = _payloads(self.app, "retrieval")
        self.assertEqual(len(records), 3)
        self.assertEqual(len({payload["inputs_hash"] for payload in records}), 2)
        synthetic = records[0], records[1]
        self.assertEqual(synthetic[0]["inputs_hash"], synthetic[1]["inputs_hash"])
        self.assertNotEqual(synthetic[0]["decision_id"], synthetic[1]["decision_id"])

    def test_the_query_text_never_reaches_the_journal(self):
        self.turn("My sister is called Mireille.")

        records = _payloads(self.app, "retrieval")
        self.assertEqual(len(records), 1)
        self.assertNotIn("Mireille", json.dumps(records))

    def test_a_failing_journal_does_not_break_retrieval(self):
        original = self.app.repo.append_event

        def flaky(event):
            if event["type"] == DECISION_EVENT_TYPE:
                raise RuntimeError("journal is down")
            return original(event)

        self.app.repo.append_event = flaky
        self.turn("I prefer tea over coffee.")
        self.assertEqual(len(self.app.list_memories(self.character_id)), 1)
        self.assertEqual(decision_event_failures(), 2)  # retrieval + memory write


class SafetyRefusalDecisionTests(unittest.TestCase):
    """The third write point: a blocked message is auditable before the 403."""

    def setUp(self):
        reset_decision_event_failures()
        self.app = App(policy=Policy(blocked_topics=("gambling",)))
        character = self.app.create_character(
            {"name": "Aurelia", "system_prompt": "You are Aurelia."}
        )
        self.conversation = self.app.create_conversation(
            {"character_id": character["id"]}
        )
        self.character_id = character["id"]

    def test_a_blocked_message_appends_one_safety_refusal(self):
        with self.assertRaises(ApiError) as caught:
            self.app.post_message(
                self.conversation["id"], {"text": "let us talk about gambling"}
            )
        self.assertEqual(caught.exception.status, 403)
        self.assertEqual(caught.exception.code, "policy_blocked")

        records = _payloads(self.app, "safety_refusal")
        self.assertEqual(len(records), 1)
        payload = records[0]
        self.assertEqual(tuple(payload), DECISION_RECORD_FIELDS)
        self.assertEqual(payload["subject"], self.conversation["id"])
        self.assertEqual(payload["outcome"], "blocked")
        self.assertEqual(payload["tenant_id"], "default")
        self.assertEqual(payload["policy_version"], self.app.policy_version)
        self.assertEqual(payload["version"], DECISION_RECORD_VERSION)
        self.assertTrue(payload["trace_id"])

    def test_a_blocked_turn_never_reaches_retrieval(self):
        with self.assertRaises(ApiError):
            self.app.post_message(
                self.conversation["id"], {"text": "let us talk about gambling"}
            )
        self.assertEqual(_payloads(self.app, "retrieval"), [])
        self.assertEqual(_payloads(self.app, "memory_write"), [])

    def test_the_refused_text_never_reaches_the_journal(self):
        with self.assertRaises(ApiError):
            self.app.post_message(
                self.conversation["id"], {"text": "let us talk about gambling"}
            )
        self.assertNotIn("gambling", json.dumps(_payloads(self.app, "safety_refusal")))

    def test_an_allowed_message_appends_no_refusal(self):
        self.app.post_message(self.conversation["id"], {"text": "I prefer tea."})
        self.assertEqual(_payloads(self.app, "safety_refusal"), [])


class AuditDecisionsCliTests(unittest.TestCase):
    """``lares audit decisions`` reads the journal without application logs."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = os.path.join(self.tmp.name, "lares.db")
        self.env = {"LARES_DATABASE_URL": "sqlite:///" + self.path}
        self.repository = SqliteRepository(self.path)
        self.addCleanup(self.repository.close)
        self.app = App(repository=self.repository)
        character = self.app.create_character(
            {"name": "Aurelia", "system_prompt": "You are Aurelia."}
        )
        self.conversation = self.app.create_conversation(
            {"character_id": character["id"]}
        )
        self.app.post_message(self.conversation["id"], {"text": "I prefer tea."})
        self.turn_id = turn_key(self.conversation["id"], 1)

    def _run(self, argv):
        buffer = io.StringIO()
        errors = io.StringIO()
        with mock.patch.dict(os.environ, self.env, clear=False), contextlib.redirect_stdout(
            buffer
        ), contextlib.redirect_stderr(errors):
            code = cli.main(argv)
        self.errors = errors.getvalue()
        return code, buffer.getvalue()

    def test_every_decision_of_a_turn_is_one_line(self):
        code, output = self._run(["audit", "decisions"])
        self.assertEqual(code, 0)
        self.assertIn("retrieval", output)
        self.assertIn("memory_write", output)
        self.assertIn("decisions 2 (scanned 2)", output)

    def test_the_action_filter_returns_only_those_records(self):
        code, output = self._run(["audit", "decisions", "--action", "retrieval"])
        self.assertEqual(code, 0)
        self.assertIn("decisions 1 (scanned", output)
        self.assertNotIn("memory_write", output)

    def test_json_is_the_full_thirteen_field_payload(self):
        code, output = self._run(["audit", "decisions", "--json", "--limit", "1"])
        self.assertEqual(code, 0)
        records = json.loads(output)
        self.assertEqual(len(records), 1)
        self.assertEqual(tuple(records[0]), DECISION_RECORD_FIELDS)

    def test_the_turn_filter_binds_records_through_the_trace(self):
        code, output = self._run(
            ["audit", "decisions", "--turn", self.turn_id, "--json"]
        )
        self.assertEqual(code, 0)
        records = json.loads(output)
        self.assertEqual({payload["action"] for payload in records},
                         {"retrieval", "memory_write"})
        trace = self.repository.get_turn_trace(self.turn_id)
        self.assertEqual({payload["trace_id"] for payload in records},
                         {trace["trace_id"]})

    def test_a_tenant_that_decided_nothing_returns_no_records(self):
        code, output = self._run(
            ["audit", "decisions", "--tenant", "other", "--json"]
        )
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(output), [])

    def test_a_missing_turn_exits_2(self):
        code, _ = self._run(["audit", "decisions", "--turn", "missing:1"])
        self.assertEqual(code, 2)
        self.assertIn("turn trace not found", self.errors)

    def test_a_bad_since_exits_2(self):
        code, _ = self._run(["audit", "decisions", "--since", "not-a-date"])
        self.assertEqual(code, 2)


if __name__ == "__main__":
    unittest.main()
