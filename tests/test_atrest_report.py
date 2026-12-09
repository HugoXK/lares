"""Tests for the raw at-rest coverage report (P46b-4a)."""

import hashlib
import json
import os
import shutil
import tempfile
import unittest
from unittest import mock

from lares.atrest import AtRest, SealedMemories, SealedMessages, SealedTraces
from lares.atrest_report import coverage, readable_after_shred
from lares.crypto import CryptoError
from lares.memory import Memory
from lares.repository import SqliteRepository


class FakeCipher:
    """Reversible and tenant-bound, like the real adapter for these tests."""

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


class FakeKeyring:
    def __init__(self, tenants=()):
        self.tenants = list(tenants)

    def list_tenants(self):
        return list(self.tenants)


class CoverageTests(unittest.TestCase):
    def setUp(self):
        # A private directory, not ``mktemp``: the name is reserved by creating
        # it, so nothing can win the race and plant a file the test would open
        # (CodeQL py/tempfile-mktemp, CR at 949bd2be).
        self.directory = tempfile.mkdtemp(prefix="lares-atrest-")
        self.addCleanup(shutil.rmtree, self.directory, True)
        self.path = os.path.join(self.directory, "atrest.db")
        self.seam = AtRest(FakeCipher())
        self.repo = SqliteRepository(self.path, at_rest=self.seam)
        self.addCleanup(self.repo.close)
        self.repo.save_character(
            {
                "id": "char_1",
                "name": "Aurelia",
                "card": {},
                "created_at": 1.0,
                "tenant_id": "acme",
            }
        )
        self.repo.save_conversation(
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
        messages = SealedMessages(self.repo, self.seam)
        messages.append_message(
            {
                "id": "msg_sealed",
                "conversation_id": "conv_1",
                "role": "user",
                "text": "sealed words",
                "turn": 1,
                "engine": None,
                "created_at": 2.0,
                "meta": {},
            }
        )
        self.repo._execute(
            "INSERT INTO messages "
            "(id, conversation_id, role, text, turn, engine, created_at, meta) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            ("msg_legacy", "conv_1", "user", "plain words", 2, None, 3.0, "{}"),
        )
        memories = SealedMemories(self.repo, self.seam)
        memories.save_memory(
            Memory(
                id="mem_sealed",
                kind="fact",
                text="sealed memory",
                meta={"character_id": "char_1"},
            )
        )
        self.repo._execute(
            "INSERT INTO memories "
            "(id, kind, text, importance, confidence, created_at, "
            "last_accessed_at, last_decayed_at, branch_id, source_turn, status, "
            "keywords, parent_id, meta, character_id, user_id) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                "mem_legacy",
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
        traces = SealedTraces(self.repo, self.seam)
        traces.save_turn_trace(
            {
                "turn_id": "turn_sealed",
                "tenant_id": "acme",
                "user_id": "u1",
                "conversation_id": "conv_1",
                "turn": 1,
                "trace_id": "a" * 32,
                "spans": [{"name": "chat", "span_id": "s1", "attributes": {}}],
                "prompt_preview": "sealed preview",
                "status": "ok",
                "created_at": 1.0,
                "updated_at": 1.0,
            }
        )
        self.repo._execute(
            "INSERT INTO turn_traces "
            "(turn_id, tenant_id, user_id, conversation_id, turn, trace_id, "
            "spans_json, prompt_hash, prompt_preview, status, created_at, "
            "updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                "turn_legacy",
                "acme",
                "u1",
                "conv_1",
                2,
                "b" * 32,
                json.dumps([{"name": "chat", "span_id": "s2", "attributes": {}}]),
                None,
                "plain preview",
                "ok",
                2.0,
                2.0,
            ),
        )

    def test_a_single_tenant_counts_every_payload_column(self):
        report = coverage(self.repo, tenant_id="acme")
        tables = report["tables"]
        for name in ("messages", "memories", "trace_spans", "trace_previews"):
            self.assertEqual(tables[name]["sealed"], 1, name)
            self.assertEqual(tables[name]["legacy"], 1, name)
        self.assertEqual(report["sealed"], 4)
        self.assertEqual(report["legacy"], 4)
        self.assertEqual(report["total"], 8)

    def test_all_tenants_are_grouped_and_attributed(self):
        self.repo.save_conversation(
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
        self.repo._execute(
            "INSERT INTO messages "
            "(id, conversation_id, role, text, turn, engine, created_at, meta) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            ("msg_globex", "conv_2", "user", "another tenant", 1, None, 4.0, "{}"),
        )
        report = coverage(self.repo)
        by_tenant = {row["tenant_id"]: row for row in report["tenants"]}
        self.assertEqual(by_tenant["acme"]["legacy"], 4)
        self.assertEqual(by_tenant["globex"]["legacy"], 1)
        self.assertEqual(report["legacy"], 5)

    def test_key_presence_comes_from_the_keyring(self):
        present = coverage(self.repo, tenant_id="acme", keyring=FakeKeyring(["acme"]))
        self.assertTrue(present["key_present"])
        absent = coverage(self.repo, tenant_id="acme", keyring=FakeKeyring())
        self.assertFalse(absent["key_present"])

    def test_the_grouped_report_asks_the_keyring_once_per_tenant(self):
        # #622 review: the all-tenants branch accepted `keyring` and never
        # called it, so the mode a `crypto check` most wants dropped the
        # sealed-with-key versus sealed-without-key distinction silently.
        # Messages are attributed through their conversation, so a second
        # tenant needs its own conversation row.
        self.repo.save_conversation(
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
        self.repo._execute(
            "INSERT INTO messages "
            "(id, conversation_id, role, text, turn, engine, created_at, meta) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            ("msg_globex", "conv_2", "user", "another tenant", 1, None, 4.0, "{}"),
        )
        report = coverage(self.repo, keyring=FakeKeyring(["acme"]))
        by_tenant = {row["tenant_id"]: row for row in report["tenants"]}
        self.assertTrue(by_tenant["acme"]["key_present"])
        self.assertFalse(by_tenant["globex"]["key_present"])

    def test_an_unknown_key_state_does_not_prove_a_shred(self):
        # #622 review: ``None`` used to fall through both branches, so an
        # unresolvable key state reported a proven shred.
        self.assertEqual(
            readable_after_shred({"legacy": 0}, key_present=None),
            ["the tenant key state is unknown"],
        )

    def test_a_shred_is_not_proven_while_a_key_or_plaintext_remains(self):
        report = coverage(self.repo, tenant_id="acme")
        self.assertIn(
            "the tenant key is still present",
            readable_after_shred(report, key_present=True),
        )
        self.assertIn(
            "the tenant key state is unknown",
            readable_after_shred(report, key_present=None),
        )
        self.assertEqual(
            readable_after_shred(
                {"legacy": 0}, key_present=False
            ),
            [],
        )

    def test_a_sealed_row_does_not_need_the_key_to_be_counted(self):
        # A raw adapter carries no seam and would fail to open; the report
        # never opens, so it works after a shred.
        raw = SqliteRepository(self.path)
        self.addCleanup(raw.close)
        report = coverage(raw, tenant_id="acme")
        self.assertEqual(report["tables"]["messages"]["sealed"], 1)


class CliTests(unittest.TestCase):
    def test_check_reports_json_and_fails_on_plaintext(self):
        from lares.cli import main

        # Same rule as ``CoverageTests``: reserve the name by creating the
        # private directory, never with ``mktemp`` (CodeQL py/tempfile-mktemp).
        directory = tempfile.mkdtemp(prefix="lares-atrest-cli-")
        self.addCleanup(shutil.rmtree, directory, True)
        path = os.path.join(directory, "atrest.db")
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
            self.assertEqual(main(["crypto", "check", "--json"]), 0)
            self.assertEqual(
                main(["crypto", "check", "--require-sealed", "--json"]), 1
            )
            self.assertEqual(
                main(
                    [
                        "crypto",
                        "check",
                        "--tenant",
                        "acme",
                        "--require-shredded",
                        "--json",
                    ]
                ),
                1,
            )


if __name__ == "__main__":
    unittest.main()
