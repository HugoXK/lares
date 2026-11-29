import unittest

from lares.memory import new_memory
from lares.repository import InMemoryRepository, SqliteRepository
from lares.runtime import LarState


class RepositoryContract:
    def make_repo(self):
        raise NotImplementedError

    def setUp(self):
        self.repo = self.make_repo()

    def tearDown(self):
        self.repo.close()

    def test_embedding_roundtrip(self):
        self.repo.save_embedding("mem_1", "test-model", [0.5, 0.25])
        self.assertEqual(
            self.repo.get_embeddings(["mem_1", "missing"]),
            {"mem_1": [0.5, 0.25]},
        )
        self.repo.delete_embeddings(["mem_1"])
        self.assertEqual(self.repo.get_embeddings(["mem_1"]), {})

    def test_character_roundtrip(self):
        character = {
            "id": "lar_1",
            "name": "Aurelia",
            "card": {"name": "Aurelia"},
            "created_at": 1.0,
        }
        self.repo.save_character(character)
        self.assertEqual(self.repo.get_character("lar_1")["name"], "Aurelia")
        self.assertEqual(len(self.repo.list_characters()), 1)
        self.assertIsNone(self.repo.get_character("missing"))

    def test_conversation_and_messages(self):
        self.repo.save_conversation(
            {
                "id": "conv_1",
                "character_id": "lar_1",
                "user_id": "keeper",
                "branch_id": "main",
                "parent_id": None,
                "turn": 0,
                "created_at": 1.0,
            }
        )
        message = {
            "id": "msg_1",
            "conversation_id": "conv_1",
            "role": "user",
            "text": "hello",
            "turn": 1,
            "engine": None,
            "created_at": 2.0,
            "meta": {},
        }
        self.repo.append_message(message)
        self.assertEqual(self.repo.list_messages("conv_1")[0]["text"], "hello")

        self.repo.replace_messages("conv_1", [])
        self.assertEqual(self.repo.list_messages("conv_1"), [])

    def test_memory_filters(self):
        main = new_memory(
            "fact",
            "tea",
            meta={"character_id": "lar_1", "user_id": "u"},
        )
        alt = new_memory(
            "fact",
            "coffee",
            branch_id="alt",
            meta={"character_id": "lar_1", "user_id": "u"},
        )
        other = new_memory(
            "fact",
            "rain",
            meta={"character_id": "lar_2", "user_id": "u"},
        )
        self.repo.save_memory(main)
        self.repo.save_memory(alt)
        self.repo.save_memory(other)

        self.assertEqual(len(self.repo.list_memories("lar_1")), 2)
        self.assertEqual(len(self.repo.list_memories("lar_1", "main")), 1)
        self.assertEqual(self.repo.list_memories("lar_1", "main")[0].text, "tea")
        self.assertEqual(len(self.repo.list_memories()), 3)
        self.assertIsNotNone(self.repo.get_memory(main.id))

    def test_relationship_and_state(self):
        relationship = {
            "character_id": "lar_1",
            "user_id": "u",
            "affinity": 0.5,
            "level": 2,
            "interactions": 3,
            "last_interaction_at": 4.0,
        }
        self.repo.save_relationship(relationship)
        loaded = self.repo.get_relationship("lar_1", "u")
        self.assertEqual(loaded["affinity"], 0.5)

        state = LarState(lar_id="lar_1", affinity=0.4, pending=["event"])
        self.repo.save_state(state)
        restored = self.repo.get_state("lar_1")
        self.assertAlmostEqual(restored.affinity, 0.4)
        self.assertEqual(restored.pending, ["event"])

    def test_events_proactive_and_billing(self):
        self.repo.append_event({"type": "message.user", "session_id": "conv_1", "payload": {}})
        self.repo.append_event({"type": "message.assistant", "session_id": "conv_1", "payload": {}})
        self.assertEqual(len(self.repo.list_events("conv_1", 1)), 1)

        self.repo.append_proactive(
            {
                "character_id": "lar_1",
                "user_id": "u",
                "kind": "decision",
                "payload": {},
                "decision": {},
            }
        )
        self.assertEqual(len(self.repo.list_proactive("lar_1")), 1)

        self.repo.save_subscription(
            {"user_id": "u", "plan": "plus", "status": "active", "expires_at": 9.0}
        )
        self.assertEqual(self.repo.get_subscription("u")["plan"], "plus")
        self.repo.append_transaction(
            {
                "user_id": "u",
                "sku": "plan.plus",
                "amount": 9.99,
                "currency": "USD",
                "provider": "internal",
                "status": "succeeded",
            }
        )
        self.assertEqual(len(self.repo.list_transactions("u")), 1)

    def test_moderation_and_blocks(self):
        self.repo.append_moderation(
            {
                "content_type": "message",
                "content_id": "msg_1",
                "action": "report",
                "labels": ["spam"],
                "reporter_id": "u",
                "reason": "spam",
            }
        )
        self.assertEqual(len(self.repo.list_moderation()), 1)
        self.repo.add_block("u", "target")
        self.assertTrue(self.repo.is_blocked("u", "target"))
        self.assertFalse(self.repo.is_blocked("target", "u"))

    def test_billing_tenant_scope(self):
        self.repo.save_subscription(
            {
                "tenant_id": "a",
                "user_id": "u",
                "plan": "plus",
                "status": "active",
                "expires_at": 1.0,
                "updated_at": 1.0,
            }
        )
        self.repo.save_subscription(
            {
                "tenant_id": "b",
                "user_id": "u",
                "plan": "pro",
                "status": "active",
                "expires_at": 2.0,
                "updated_at": 2.0,
            }
        )
        self.assertEqual(self.repo.get_subscription("u", "a")["plan"], "plus")
        self.assertEqual(self.repo.get_subscription("u", "b")["plan"], "pro")

        self.repo.append_transaction(
            {
                "tenant_id": "a",
                "user_id": "u",
                "sku": "coins.a",
                "amount": 1.0,
                "currency": "USD",
                "provider": "internal",
                "status": "succeeded",
            }
        )
        self.repo.append_transaction(
            {
                "tenant_id": "b",
                "user_id": "u",
                "sku": "coins.b",
                "amount": 2.0,
                "currency": "USD",
                "provider": "internal",
                "status": "succeeded",
            }
        )
        self.assertEqual(len(self.repo.list_transactions("u", "a")), 1)
        self.assertEqual(len(self.repo.list_transactions("u", "b")), 1)

    def test_moderation_and_block_tenant_scope(self):
        self.repo.append_moderation(
            {
                "tenant_id": "a",
                "content_type": "message",
                "action": "report",
                "labels": [],
            }
        )
        self.repo.append_moderation(
            {
                "tenant_id": "b",
                "content_type": "message",
                "action": "report",
                "labels": [],
            }
        )
        self.assertEqual(len(self.repo.list_moderation(tenant_id="a")), 1)
        self.assertEqual(len(self.repo.list_moderation(tenant_id="b")), 1)
        self.repo.add_block("u", "t", tenant_id="a")
        self.assertTrue(self.repo.is_blocked("u", "t", "a"))
        self.assertFalse(self.repo.is_blocked("u", "t", "b"))

    def test_hard_delete_erases_blocks_and_cached_responses(self):
        self.repo.add_block("u1", "enemy")
        self.repo.add_block("u2", "friend")
        self.repo.save_subscription(
            {
                "user_id": "u1",
                "plan": "plus",
                "status": "active",
                "expires_at": 9.0,
            }
        )
        self.repo.save_subscription(
            {
                "user_id": "u2",
                "plan": "free",
                "status": "active",
                "expires_at": 9.0,
            }
        )
        self.repo.save_idempotency(
            "k-u1",
            "POST",
            "/v1/messages",
            200,
            {
                "reply": "hello",
                "memories_used": [{"meta": {"user_id": "u1"}}],
                "relationship": {"user_id": "u1"},
                "memory_written": [
                    {"text": "My card is 4111 1111 1111 1111."}
                ],
            },
        )
        self.repo.save_idempotency(
            "k-u2",
            "POST",
            "/v1/messages",
            200,
            {
                "reply": "u1 mentioned a card",
                "memories_used": [{"meta": {"user_id": "u2"}}],
                "relationship": {"user_id": "u2"},
            },
        )

        erased = self.repo.hard_delete_user_data("u1")

        self.assertEqual(erased["blocks"], 1)
        self.assertEqual(erased["idempotency"], 1)
        self.assertEqual(erased["subscriptions"], 1)
        self.assertFalse(self.repo.is_blocked("u1", "enemy"))
        self.assertTrue(self.repo.is_blocked("u2", "friend"))
        self.assertIsNone(self.repo.get_idempotency("k-u1"))
        self.assertIsNotNone(self.repo.get_idempotency("k-u2"))
        self.assertIsNone(self.repo.get_subscription("u1"))
        self.assertIsNotNone(self.repo.get_subscription("u2"))

    def test_erase_removes_cached_response_by_subject_message_id(self):
        self.repo.save_conversation(
            {
                "id": "conv_u1",
                "character_id": "lar_1",
                "user_id": "u1",
                "branch_id": "main",
                "parent_id": None,
                "turn": 1,
                "created_at": 1.0,
            }
        )
        self.repo.append_message(
            {
                "id": "msg_u1",
                "conversation_id": "conv_u1",
                "role": "user",
                "text": "hello",
                "turn": 1,
                "engine": None,
                "created_at": 2.0,
                "meta": {},
            }
        )
        self.repo.save_idempotency(
            "k-msg",
            "POST",
            "/v1/messages",
            200,
            {"reply": "cached", "source_ids": ["msg_u1"]},
        )
        self.repo.save_idempotency(
            "k-other",
            "POST",
            "/v1/messages",
            200,
            {
                "reply": "conv_u1 is just text, msg_u1 too",
                "source_id": "msg_other",
            },
        )

        erased = self.repo.hard_delete_user_data("u1")

        self.assertEqual(erased["idempotency"], 1)
        self.assertIsNone(self.repo.get_idempotency("k-msg"))
        self.assertIsNotNone(self.repo.get_idempotency("k-other"))

    def test_webhook_event_idempotency(self):
        self.assertTrue(
            self.repo.record_webhook_event(
                "stripe", "evt_1", "tenant-a", "checkout.session.completed", {"id": "evt_1"}
            )
        )
        self.assertFalse(
            self.repo.record_webhook_event(
                "stripe", "evt_1", "tenant-a", "checkout.session.completed", {"id": "evt_1"}
            )
        )
        events = self.repo.list_webhook_events(tenant_id="tenant-a")
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["event_id"], "evt_1")

    def test_job_lifecycle(self):
        job = self.repo.enqueue_job(
            {"type": "x", "payload": {}, "available_at": 0.0, "created_at": 0.0}
        )
        claimed = self.repo.claim_job(0.0)
        self.assertEqual(claimed["id"], job["id"])
        self.repo.complete_job(job["id"])
        self.assertEqual(self.repo.job_stats().get("done"), 1)

    def test_idempotency_and_stats(self):
        self.repo.save_idempotency(
            "key", "POST", "/v1/x", 201, {"ok": True}, body_hash="hash"
        )
        cached = self.repo.get_idempotency("key")
        self.assertEqual(cached["status"], 201)
        self.assertTrue(cached["response"]["ok"])
        self.assertEqual(cached["body_hash"], "hash")
        self.assertGreater(cached["expires_at"], 0)
        self.assertIn("characters", self.repo.stats())

    def test_idempotency_expires(self):
        self.repo.save_idempotency(
            "old", "POST", "/v1/x", 200, {"ok": True}, ttl=-1
        )
        self.assertIsNone(self.repo.get_idempotency("old"))


class InMemoryRepositoryTests(RepositoryContract, unittest.TestCase):
    def make_repo(self):
        return InMemoryRepository()


class SqliteRepositoryTests(RepositoryContract, unittest.TestCase):
    def make_repo(self):
        return SqliteRepository(":memory:")

    def test_schema_version(self):
        self.assertEqual(self.repo.schema_version(), 7)


if __name__ == "__main__":
    unittest.main()
