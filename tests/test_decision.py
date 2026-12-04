"""``decision.recorded`` contract: shape, hashing, filtering, one write point."""

import json
import unittest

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
from lares.grounding import GROUNDING_POLICY_VERSION
from lares.memory import Memory
from lares.repository import InMemoryRepository, SqliteRepository
from lares.service import App, ExtractionRecord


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

        records = self.app.list_events(
            self.conversation["id"], event_type=DECISION_EVENT_TYPE
        )
        self.assertEqual(len(records), 1)
        payload = records[0]["payload"]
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

        records = self.app.list_events(event_type=DECISION_EVENT_TYPE)
        self.assertEqual(len(records), 3)
        # Newest first: the two synthetic decisions share one input document.
        repeated = records[:2]
        self.assertEqual(len({entry["payload"]["inputs_hash"] for entry in repeated}), 1)
        self.assertEqual(len({entry["payload"]["decision_id"] for entry in records}), 3)

    def test_the_read_model_can_reconstruct_a_turn_end_to_end(self):
        self.turn("I prefer tea over coffee.")
        records = self.app.list_events(event_type=DECISION_EVENT_TYPE)
        self.assertEqual(len(records), 1)
        restored = DecisionRecord.from_document(records[0]["payload"])
        self.assertEqual(restored.action, "memory_write")
        self.assertEqual(restored.to_document(), records[0]["payload"])

    def test_owner_scoped_read_does_not_return_decision_events(self):
        # Documented stand-in: the 13-key payload carries no ``user_id``, so the
        # owner predicate cannot see decision events until S2 adds a tenant
        # filter. This pins the gap instead of hiding it.
        self.turn("I prefer tea over coffee.")
        owned = self.app.repo.list_events(owner_id="nobody", limit=100)
        self.assertEqual(
            [event for event in owned if event["type"] == DECISION_EVENT_TYPE], []
        )

    def test_a_turn_that_writes_nothing_emits_no_decision(self):
        self.turn("Hello there.")
        records = self.app.list_events(event_type=DECISION_EVENT_TYPE)
        self.assertEqual(records, [])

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
        self.assertEqual(decision_event_failures(), 1)


if __name__ == "__main__":
    unittest.main()
