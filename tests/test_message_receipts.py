"""#626 P18b: a reload keeps the memory receipt behind each reply.

The message list used to drop the turn's retrieval snapshot, so the console
could only cite from the live POST response. These cases pin the safe join: one
bounded batch per page, tenant-scoped, and body text resolved from the live relic
so an erased memory is marked rather than resurrected.
"""

from __future__ import annotations

import os
import tempfile
import unittest

from lares.app import App
from lares.auth import reset_principal, set_principal
from lares.errors import ApiError
from lares.memory import tombstone
from lares.repository import InMemoryRepository, SqliteRepository


def boot(repo=None):
    app = App(repository=repo)
    character = app.create_character({"name": "Aurelia"})
    conversation = app.create_conversation({"character_id": character["id"]})
    app.post_message(conversation["id"], {"text": "I prefer tea over coffee."})
    reply = app.post_message(conversation["id"], {"text": "What do I like?"})
    return app, conversation, reply


def messages(app, conversation, receipts=False):
    suffix = "?receipts=1" if receipts else ""
    status, payload = app.dispatch(
        "GET", f"/v1/conversations/{conversation['id']}/messages{suffix}", None, {}
    )
    if status != 200:
        raise AssertionError(payload)
    return payload["items"]


class MessageReceiptTests(unittest.TestCase):
    def setUp(self):
        self.app, self.conversation, self.reply = boot()
        self.receipt = messages(self.app, self.conversation, True)[-1]["receipt"]

    def test_reload_shows_the_same_citations_as_the_live_reply(self):
        live = self.reply["citations"][0]
        candidate = self.receipt["candidates"][0]
        self.assertEqual(self.receipt["turn_id"], f"{self.conversation['id']}:2")
        self.assertFalse(self.receipt["erased"])
        for field in ("memory_id", "text", "score", "matched_terms"):
            self.assertEqual(candidate[field], live[field])
        self.assertIsNotNone(self.receipt["trace_id"])
        self.assertIsNotNone(self.receipt["prompt_hash"])

    def test_receipts_are_opt_in_and_a_bad_flag_is_a_400(self):
        self.assertTrue(
            all("receipt" not in m for m in messages(self.app, self.conversation))
        )
        status, _ = self.app.dispatch(
            "GET",
            f"/v1/conversations/{self.conversation['id']}/messages?receipts=maybe",
            None,
            {},
        )
        self.assertEqual(status, 400)

    def test_erased_memory_is_marked_and_not_resurrected(self):
        memory_id = self.receipt["candidates"][0]["memory_id"]
        self.assertTrue(self.app.repo.delete_memory(memory_id))
        receipt = messages(self.app, self.conversation, True)[-1]["receipt"]
        self.assertTrue(receipt["erased"])
        self.assertTrue(receipt["candidates"][0]["erased"])
        self.assertIsNone(receipt["candidates"][0]["text"])
        self.assertNotIn("tea", repr(receipt).lower())

    def test_tombstoned_memory_is_marked_erased(self):
        memory = self.app.repo.get_memory(
            self.receipt["candidates"][0]["memory_id"], tenant_id=None
        )
        self.app.repo.save_memory(tombstone(memory))
        receipt = messages(self.app, self.conversation, True)[-1]["receipt"]
        self.assertTrue(receipt["erased"])
        self.assertTrue(receipt["candidates"][0]["erased"])

    def test_corrected_memory_points_at_its_successor_instead_of_vanishing(self):
        # ``correct_memory`` supersedes the cited row, so a reload used to show
        # the chip as "erased" -- a deletion that never happened -- and gave the
        # reader nowhere to look. The receipt now carries the successor id.
        memory_id = self.receipt["candidates"][0]["memory_id"]
        status, payload = self.app.dispatch(
            "PATCH", f"/v1/memories/{memory_id}", {"text": "I prefer tea."}, {}
        )
        self.assertEqual(status, 200, payload)
        successor = payload["memory"]["id"]
        receipt = messages(self.app, self.conversation, True)[-1]["receipt"]
        candidate = receipt["candidates"][0]
        self.assertEqual(candidate["corrected_to"], successor)
        self.assertFalse(candidate["erased"])
        self.assertFalse(receipt["erased"])
        self.assertIsNone(candidate["text"])
        self.assertNotIn("tea over coffee", repr(receipt).lower())

    def test_other_tenant_cannot_read_the_conversation(self):
        token = set_principal(
            {"sub": "intruder", "tenant_id": "tenant-b", "roles": ("member",)}
        )
        try:
            calls = (
                lambda: self.app.list_messages(self.conversation["id"]),
                lambda: self.app.attach_receipts(
                    self.conversation["id"],
                    self.app.repo.list_messages(self.conversation["id"]),
                ),
            )
            for call in calls:
                with self.assertRaises(ApiError) as caught:
                    call()
                self.assertEqual(caught.exception.status, 404)
        finally:
            reset_principal(token)


class ReceiptBatchTests(unittest.TestCase):
    def assert_batch_parity(self, repo):
        _, conversation, _ = boot(repo)
        key = f"{conversation['id']}:2"
        for many, one in (
            (repo.get_turn_retrievals, repo.get_turn_retrieval),
            (repo.get_turn_traces, repo.get_turn_trace),
        ):
            self.assertEqual(many([key], "default"), {key: one(key, "default")})
            self.assertEqual(many([key], "other"), {})
            self.assertEqual(many([]), {})
        memory_id = repo.list_memories(tenant_id="default")[0].id
        self.assertEqual(
            repo.get_memories([memory_id], tenant_id="default"),
            {memory_id: repo.get_memory(memory_id, tenant_id="default")},
        )
        self.assertEqual(repo.get_memories([memory_id], tenant_id="other"), {})

    def test_batch_reads_match_the_single_row_reads_and_scope_tenant(self):
        self.assert_batch_parity(InMemoryRepository())

    def test_sqlite_batch_reads_match_the_single_row_reads(self):
        repo = SqliteRepository(
            os.path.join(tempfile.mkdtemp(prefix="lares-receipt-"), "lares.db")
        )
        self.addCleanup(repo.close)
        self.assert_batch_parity(repo)

    def test_a_page_reads_the_snapshot_and_traces_once_each(self):
        # #626 review F2: the snapshot, the trace and the cited relic bodies are
        # one batch each. This test pins all three costs, so a regression to a
        # per-row lookup fails here instead of hiding behind two wrapped calls.
        class Counting(InMemoryRepository):
            calls = {"retrieval": 0, "trace": 0, "memory": 0}

            def get_turn_retrievals(self, turn_ids, tenant_id=None):
                self.calls["retrieval"] += 1
                return super().get_turn_retrievals(turn_ids, tenant_id)

            def get_turn_traces(self, turn_ids, tenant_id=None):
                self.calls["trace"] += 1
                return super().get_turn_traces(turn_ids, tenant_id)

            def get_memories(self, memory_ids, *, tenant_id=None):
                self.calls["memory"] += 1
                return super().get_memories(memory_ids, tenant_id=tenant_id)

        repo = Counting()
        app, conversation, _ = boot(repo)
        status, payload = app.dispatch(
            "GET",
            f"/v1/conversations/{conversation['id']}/messages?receipts=1",
            None,
            {},
        )
        self.assertEqual(status, 200, payload)
        self.assertGreaterEqual(len(payload["items"]), 3)
        self.assertEqual(repo.calls, {"retrieval": 1, "trace": 1, "memory": 1})


if __name__ == "__main__":
    unittest.main()
