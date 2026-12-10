"""Tests for the forward-only at-rest backfill (P46b-2e)."""

import hashlib
import json
import os
import tempfile
import unittest

from lares.atrest import AtRest, SealedMemories, SealedMessages, SealedTraces
from lares.backfill import backfill
from lares.crypto import CryptoError
from lares.repository import SqliteRepository


class FakeCipher:
    def seal(self, tenant_id, plaintext):
        body = bytes(plaintext)
        tag = hashlib.sha256(body).hexdigest().encode("ascii")
        return b"F|" + tenant_id.encode("utf-8") + b"|" + tag + b"|" + body

    def open(self, tenant_id, blob):
        prefix = b"F|" + tenant_id.encode("utf-8") + b"|"
        if not bytes(blob).startswith(prefix):
            raise CryptoError("blob belongs to another tenant")
        rest = bytes(blob)[len(prefix) :]
        tag, _, body = rest.partition(b"|")
        if hashlib.sha256(body).hexdigest().encode("ascii") != tag:
            raise CryptoError("blob was edited")
        return body


class BackfillTests(unittest.TestCase):
    def setUp(self):
        self.path = tempfile.mktemp(suffix=".db")
        self.addCleanup(lambda: os.path.exists(self.path) and os.unlink(self.path))
        self.raw = SqliteRepository(self.path)
        self.addCleanup(self.raw.close)
        self.raw.save_character(
            {
                "id": "char_1",
                "name": "Aurelia",
                "card": {},
                "created_at": 1.0,
                "tenant_id": "acme",
            }
        )
        self.raw.save_conversation(
            {
                "id": "conv_1",
                "character_id": "char_1",
                "user_id": "u1",
                "branch_id": "main",
                "parent_id": None,
                "turn": 1,
                "created_at": 1.0,
                "tenant_id": "acme",
            }
        )
        self.seam = AtRest(FakeCipher())
        sealed_repo = SqliteRepository(self.path, at_rest=self.seam)
        self.addCleanup(sealed_repo.close)
        self.sealed = SealedTraces(
            SealedMemories(SealedMessages(sealed_repo, self.seam), self.seam),
            self.seam,
        )

    def add_legacy(self, tenant="acme", message_id="msg_1", conv="conv_1"):
        self.raw._execute(
            "INSERT OR IGNORE INTO conversations "
            "(id, character_id, user_id, branch_id, parent_id, turn, created_at, "
            "tenant_id) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (conv, "char_1", "u1", "main", None, 1, 1.0, tenant),
        )
        self.raw._execute(
            "INSERT INTO messages "
            "(id, conversation_id, role, text, turn, engine, created_at, meta) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (message_id, conv, "user", "plain message", 1, None, 1.0, "{}"),
        )
        self.raw._execute(
            "INSERT INTO memories "
            "(id, kind, text, importance, confidence, created_at, "
            "last_accessed_at, last_decayed_at, branch_id, source_turn, status, "
            "keywords, parent_id, meta, character_id, user_id) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                "mem_" + message_id,
                "fact",
                "plain memory",
                0.5,
                0.8,
                1.0,
                0.0,
                0.0,
                "main",
                0,
                "active",
                "[]",
                None,
                json.dumps({"character_id": "char_1"}),
                "char_1",
                "u1",
            ),
        )
        self.raw._execute(
            "INSERT INTO turn_traces "
            "(turn_id, tenant_id, user_id, conversation_id, turn, trace_id, "
            "spans_json, prompt_hash, prompt_preview, status, created_at, "
            "updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                "turn_" + message_id,
                tenant,
                "u1",
                conv,
                1,
                "a" * 32,
                json.dumps([{"name": "chat", "span_id": "s1", "attributes": {}}]),
                None,
                "plain preview",
                "ok",
                1.0,
                1.0,
            ),
        )

    def texts(self, message_id="msg_1"):
        message = self.raw._fetchone(
            "SELECT text FROM messages WHERE id = ?", (message_id,)
        )
        memory = self.raw._fetchone(
            "SELECT text FROM memories WHERE id = ?", ("mem_" + message_id,)
        )
        trace = self.raw._fetchone(
            "SELECT spans_json, prompt_preview FROM turn_traces WHERE turn_id = ?",
            ("turn_" + message_id,),
        )
        return message["text"], memory["text"], trace["spans_json"], trace["prompt_preview"]

    def test_every_payload_is_rewritten_and_opens_again(self):
        self.add_legacy()
        report = backfill(self.raw, self.sealed, tenant_id="acme")
        self.assertEqual(
            {key: report[key] for key in ("messages", "memories", "traces")},
            {"messages": 1, "memories": 1, "traces": 1},
        )
        message, memory, spans, preview = self.texts()
        for value in (message, memory, spans, preview):
            self.assertTrue(value.startswith("LAR1:"))
        self.assertEqual(
            self.sealed.list_messages("conv_1")[0]["text"], "plain message"
        )
        self.assertEqual(
            self.sealed.get_memory("mem_msg_1", tenant_id="acme").text,
            "plain memory",
        )
        trace = self.sealed.get_turn_trace("turn_msg_1")
        self.assertEqual(trace["prompt_preview"], "plain preview")
        self.assertEqual(trace["spans"][0]["name"], "chat")

    def test_a_second_run_rewrites_nothing(self):
        self.add_legacy()
        backfill(self.raw, self.sealed, tenant_id="acme")
        report = backfill(self.raw, self.sealed, tenant_id="acme")
        self.assertEqual(report["messages"], 0)
        self.assertEqual(report["memories"], 0)
        self.assertEqual(report["traces"], 0)

    def test_a_dry_run_counts_without_writing(self):
        self.add_legacy()
        report = backfill(self.raw, self.sealed, tenant_id="acme", dry_run=True)
        self.assertEqual(report["messages"], 1)
        self.assertEqual(report["memories"], 1)
        self.assertEqual(report["traces"], 1)
        message, memory, spans, preview = self.texts()
        self.assertFalse(message.startswith("LAR1:"))
        self.assertFalse(memory.startswith("LAR1:"))
        self.assertFalse(spans.startswith("LAR1:"))
        self.assertFalse(preview.startswith("LAR1:"))

    def test_a_tenant_filter_leaves_another_tenant_alone(self):
        self.add_legacy(tenant="acme")
        self.raw.save_conversation(
            {
                "id": "conv_2",
                "character_id": "char_1",
                "user_id": "u2",
                "branch_id": "main",
                "parent_id": None,
                "turn": 1,
                "created_at": 1.0,
                "tenant_id": "globex",
            }
        )
        self.raw._execute(
            "INSERT INTO messages "
            "(id, conversation_id, role, text, turn, engine, created_at, meta) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            ("msg_2", "conv_2", "user", "globex plain", 1, None, 1.0, "{}"),
        )
        report = backfill(self.raw, self.sealed, tenant_id="acme")
        self.assertEqual(report["messages"], 1)
        other = self.raw._fetchone(
            "SELECT text FROM messages WHERE id = ?", ("msg_2",)
        )
        self.assertEqual(other["text"], "globex plain")

    def test_an_erased_conversation_is_not_resurrected(self):
        self.add_legacy()
        self.raw.hard_delete_user_data("u1")
        report = backfill(self.raw, self.sealed, tenant_id="acme")
        self.assertEqual(report["messages"], 0)
        self.assertEqual(report["traces"], 0)
        self.assertEqual(self.raw.list_messages("conv_1"), [])

    def test_a_small_batch_still_drains_the_table(self):
        for index in range(3):
            self.raw._execute(
                "INSERT INTO messages "
                "(id, conversation_id, role, text, turn, engine, created_at, meta) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    "msg_b%d" % index,
                    "conv_1",
                    "user",
                    "plain %d" % index,
                    index,
                    None,
                    1.0,
                    "{}",
                ),
            )
        report = backfill(self.raw, self.sealed, tenant_id="acme", batch=1)
        self.assertEqual(report["messages"], 3)
        for index in range(3):
            row = self.raw._fetchone(
                "SELECT text FROM messages WHERE id = ?", ("msg_b%d" % index,)
            )
            self.assertTrue(row["text"].startswith("LAR1:"))


if __name__ == "__main__":
    unittest.main()
