"""Tests for the forward-only at-rest backfill (P46b-2e)."""

import hashlib
import json
import os
import shutil
import tempfile
import unittest
from unittest import mock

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
        directory = tempfile.mkdtemp(prefix="lares-backfill-")
        self.addCleanup(shutil.rmtree, directory, True)
        self.path = os.path.join(directory, "backfill.db")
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

    def test_a_refused_row_cannot_starve_the_rows_behind_it(self):
        # Two messages whose conversation is gone (the schema has no foreign
        # key, so these exist in the wild) sort ahead of a writable row: with a
        # LIMIT and an ``attempted`` set the refused pair was re-fetched and
        # filtered out of every page, so ``live`` was never sealed and the run
        # still reported success (CR at 43bef8c7, Blocker 2).
        for message_id in ("orphan_1", "orphan_2"):
            self.raw._execute(
                "INSERT INTO messages "
                "(id, conversation_id, role, text, turn, engine, created_at, meta) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (message_id, "conv_gone", "user", "orphan plain", 0, None, 1.0, "{}"),
            )
        self.raw._execute(
            "INSERT INTO messages "
            "(id, conversation_id, role, text, turn, engine, created_at, meta) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            ("live", "conv_1", "user", "live plain", 1, None, 1.0, "{}"),
        )
        # No tenant filter: a whole-store pass is the shape that sees rows
        # whose conversation (and therefore tenant) is already gone.
        report = backfill(self.raw, self.sealed, batch=2)
        self.assertEqual(report["messages"], 1)
        self.assertEqual(report["skipped"]["messages"], 2)
        live = self.raw._fetchone("SELECT text FROM messages WHERE id = ?", ("live",))
        self.assertTrue(live["text"].startswith("LAR1:"))
        again = backfill(self.raw, self.sealed, batch=2)
        self.assertEqual(again["messages"], 0)
        self.assertEqual(again["skipped"]["messages"], 2)


if __name__ == "__main__":
    unittest.main()


class CliTests(unittest.TestCase):
    def test_the_operator_command_reports_a_dry_run(self):
        # The acceptance command in the PR body did not exist and the snippet
        # called ``backfill(r)`` with one repository (CR at 43bef8c7, Blocker 3).
        from lares.cli import main

        directory = tempfile.mkdtemp(prefix="lares-backfill-cli-")
        self.addCleanup(shutil.rmtree, directory, True)
        path = os.path.join(directory, "cli.db")
        repo = SqliteRepository(path)
        repo.save_conversation(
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
        repo._execute(
            "INSERT INTO messages "
            "(id, conversation_id, role, text, turn, engine, created_at, meta) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            ("msg_1", "conv_1", "user", "plain", 1, None, 1.0, "{}"),
        )
        repo.close()
        env = {"LARES_DATABASE_URL": "sqlite:///" + path, "LARES_AT_REST": "off"}
        with mock.patch.dict(os.environ, env, clear=False):
            self.assertEqual(main(["crypto", "backfill", "--dry-run", "--json"]), 0)
        # The dry run itself prints; the assertion above is that the command
        # resolves and reaches both repositories instead of raising TypeError.
        check = SqliteRepository(path)
        self.addCleanup(check.close)
        row = check._fetchone("SELECT text FROM messages WHERE id = ?", ("msg_1",))
        self.assertEqual(row["text"], "plain")
