import threading
import time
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

    def test_list_events_owner_predicate(self):
        """#151: one ownership predicate, and a dual match is selected once.

        Erase attributes an event by ``session_id OR payload.user_id``; the
        export selection asks for the same union in one query, so a row that
        matches both sides still comes back exactly once.
        """

        for conversation_id, user_id in (("conv_1", "u"), ("conv_2", "other")):
            self.repo.save_conversation(
                {
                    "id": conversation_id,
                    "character_id": "lar_1",
                    "user_id": user_id,
                    "branch_id": "main",
                    "parent_id": None,
                    "turn": 0,
                    "created_at": 1.0,
                }
            )
        # In by session only.
        self.repo.append_event(
            {"type": "message.user", "session_id": "conv_1", "payload": {}}
        )
        # In by payload only (session-less, like ``billing.*``).
        self.repo.append_event(
            {
                "type": "billing.coins",
                "session_id": None,
                "payload": {"user_id": "u", "amount": 4.99},
            }
        )
        # Out: another user's billing row.
        self.repo.append_event(
            {
                "type": "billing.coins",
                "session_id": None,
                "payload": {"user_id": "other", "amount": 1.0},
            }
        )
        # In by both sides.
        self.repo.append_event(
            {
                "type": "message.assistant",
                "session_id": "conv_1",
                "payload": {"user_id": "u"},
            }
        )
        # In by payload while sitting in another user's session.
        self.repo.append_event(
            {
                "type": "billing.subscribed",
                "session_id": "conv_2",
                "payload": {"user_id": "u", "plan": "plus"},
            }
        )

        rows = self.repo.list_events(owner_id="u")
        ids = [row["id"] for row in rows]
        self.assertEqual(len(ids), len(set(ids)), "owner selection returned a row twice")
        self.assertEqual(
            sorted(row["type"] for row in rows),
            ["billing.coins", "billing.subscribed", "message.assistant", "message.user"],
        )
        self.assertEqual(
            len(self.repo.list_events(owner_id="u", limit=2)),
            2,
        )
        self.assertEqual(self.repo.list_events(owner_id="nobody"), [])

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
        for user_id in ("u1", "u2"):
            self.repo.save_subscription(
                {"user_id": user_id, "plan": "plus", "status": "active",
                 "expires_at": 9.0}
            )
        # u1's cached response carries its own id; u2's only mentions u1 in prose.
        self.repo.save_idempotency(
            "k-u1", "POST", "/v1/messages", 200,
            {"reply": "hello", "relationship": {"user_id": "u1"},
             "memory_written": [{"text": "My card is 4111 1111 1111 1111."}]},
        )
        self.repo.save_idempotency(
            "k-u2", "POST", "/v1/messages", 200,
            {"reply": "u1 mentioned a card", "relationship": {"user_id": "u2"}},
        )

        erased = self.repo.hard_delete_user_data("u1")

        self.assertEqual(
            (erased["blocks"], erased["idempotency"], erased["subscriptions"]),
            (1, 1, 1),
        )
        self.assertFalse(self.repo.is_blocked("u1", "enemy"))
        self.assertTrue(self.repo.is_blocked("u2", "friend"))
        self.assertIsNone(self.repo.get_idempotency("k-u1"))
        self.assertIsNotNone(self.repo.get_idempotency("k-u2"))
        self.assertIsNone(self.repo.get_subscription("u1"))
        self.assertIsNotNone(self.repo.get_subscription("u2"))

    def test_erase_removes_cached_response_by_subject_message_id(self):
        self.repo.save_conversation(
            {"id": "conv_u1", "character_id": "lar_1", "user_id": "u1",
             "branch_id": "main", "parent_id": None, "turn": 1,
             "created_at": 1.0}
        )
        self.repo.append_message(
            {"id": "msg_u1", "conversation_id": "conv_u1", "role": "user",
             "text": "hello", "turn": 1, "engine": None, "created_at": 2.0,
             "meta": {}}
        )
        self.repo.save_idempotency(
            "k-msg", "POST", "/v1/messages", 200,
            {"reply": "cached", "source_ids": ["msg_u1"]},
        )
        self.repo.save_idempotency(
            "k-other", "POST", "/v1/messages", 200,
            {"reply": "conv_u1 is just text, msg_u1 too",
             "source_id": "msg_other"},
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


    # Fault-injection hooks: adapters with a real connection override these.
    def faulty_connection(self, real, fail_on):
        return None

    def count_rows(self, table):
        raise NotImplementedError

    def _erase_marker(self, user_id):
        return {"type": "dsar.erased", "payload": {"user_id": user_id},
                "session_id": None, "created_at": 1.0}

    def test_erase_rolls_back_when_blocks_or_sweep_fails(self):
        """A failure at blocks or the cache sweep must undo the whole erase."""

        if self.faulty_connection(None, "x") is None:
            self.skipTest("adapter cannot inject connection failures")
        tables = ("blocks", "idempotency_keys", "conversations", "messages",
                  "memories", "events")
        for user_id in ("u1", "u2"):
            self.repo.add_block(user_id, "enemy-" + user_id)
            self.repo.save_idempotency("k-" + user_id, "POST", "/v1/messages",
                                       200, {"relationship": {"user_id": user_id}})
        before = {table: self.count_rows(table) for table in tables}

        real = self.repo._connection
        try:
            for fail_on in ("DELETE FROM blocks", "DELETE FROM idempotency_keys"):
                self.repo._connection = self.faulty_connection(real, fail_on)
                with self.assertRaises(RuntimeError):
                    self.repo.hard_delete_user_data(
                        "u2", marker=self._erase_marker("u2"))
                self.repo._connection = real
                self.assertEqual({t: self.count_rows(t) for t in tables}, before,
                                 "partial erase after " + fail_on)
                self.assertFalse([e for e in self.repo.list_events(limit=100)
                                  if e["type"] == "dsar.erased"])
                self.assertTrue(self.repo.is_blocked("u2", "enemy-u2"))
                self.assertIsNotNone(self.repo.get_idempotency("k-u2"))
        finally:
            self.repo._connection = real

        erased = self.repo.hard_delete_user_data(
            "u2", marker=self._erase_marker("u2"))
        self.assertGreaterEqual(erased["blocks"], 1)
        self.assertGreaterEqual(erased["idempotency"], 1)
        self.assertFalse(self.repo.is_blocked("u2", "enemy-u2"))
        self.assertTrue(self.repo.is_blocked("u1", "enemy-u1"))
        self.assertIsNone(self.repo.get_idempotency("k-u2"))
        self.assertIsNotNone(self.repo.get_idempotency("k-u1"))


class InMemoryRepositoryTests(RepositoryContract, unittest.TestCase):
    def make_repo(self):
        return InMemoryRepository()


class InMemoryListMemoriesRaceTests(unittest.TestCase):
    """#150: ``list_memories`` must not iterate the live ``memories`` dict."""

    def test_list_memories_survives_a_concurrent_writer(self):
        repo = InMemoryRepository()
        for index in range(200):
            repo.save_memory(
                new_memory("fact", f"seed {index}", meta={"character_id": "lar_1"})
            )

        stop = threading.Event()

        def writer():
            index = 0
            while not stop.is_set():
                repo.save_memory(
                    new_memory("fact", f"live {index}", meta={"character_id": "lar_1"})
                )
                index += 1

        thread = threading.Thread(target=writer, daemon=True)
        thread.start()
        deadline = time.monotonic() + 2.0
        calls = 0
        try:
            while calls < 2000 and time.monotonic() < deadline:
                memories = repo.list_memories("lar_1", "main")
                calls += 1
                # A swallowed exception must not pass: the rows must still be there.
                self.assertGreaterEqual(len(memories), 200)
                self.assertTrue(
                    all(item.meta.get("character_id") == "lar_1" for item in memories)
                )
        finally:
            stop.set()
            thread.join(timeout=5.0)
        self.assertFalse(thread.is_alive())
        self.assertGreater(calls, 0)

        texts = {memory.text for memory in repo.list_memories("lar_1", "main")}
        self.assertIn("seed 0", texts)
        self.assertTrue(any(text.startswith("live ") for text in texts))


class SqliteRepositoryTests(RepositoryContract, unittest.TestCase):
    def make_repo(self):
        return SqliteRepository(":memory:")

    def faulty_connection(self, real, fail_on):
        class Faulty:
            def __init__(self, connection, failing_sql):
                self._real, self._fail_on = connection, failing_sql

            def execute(self, sql, *args, **kwargs):
                if isinstance(sql, str) and sql.startswith(self._fail_on):
                    raise RuntimeError("injected failure at " + self._fail_on)
                return self._real.execute(sql, *args, **kwargs)

            def __getattr__(self, name):
                return getattr(self._real, name)

        return Faulty(real, fail_on)

    def count_rows(self, table):
        row = self.repo._connection.execute(
            f"SELECT COUNT(*) AS n FROM {table}").fetchone()
        return int(row[0])

    def test_schema_version(self):
        self.assertEqual(self.repo.schema_version(), 7)

    def test_erase_succeeds_without_outbox_tables(self):
        # A database upgraded from before the outbox slice has schema v7 but
        # no outbox tables. Erase must not fail just because it cannot sweep
        # a journal that does not exist.
        self.repo._execute("DROP TABLE outbox_consumers")
        self.repo._execute("DROP TABLE outbox")
        self.repo.save_idempotency(
            "cached",
            "POST",
            "/v1/messages",
            200,
            {"relationship": {"user_id": "u1"}},
        )

        erased = self.repo.hard_delete_user_data("u1")

        self.assertEqual(erased["outbox"], 0)
        self.assertEqual(erased["idempotency"], 1)


if __name__ == "__main__":
    unittest.main()
