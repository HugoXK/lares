"""``lares voice promote`` (#27): an approved turn becomes a consented exemplar."""

import contextlib
import io
import json
import os
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from lares import cli
from lares.repository import SqliteRepository, compute_style_vector
from lares.service import App

CARD = {
    "name": "Aurelia",
    "description": "An archivist who keeps the ledger.",
    "personality": "Warm and precise.",
    "system_prompt": "You are Aurelia.",
    "greeting": "You're back.",
}
REPLY = "Keep your voice down, friend. We are not alone."


class VoicePromoteTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = os.path.join(tmp.name, "lares.db")
        self.env = {"LARES_DATABASE_URL": "sqlite:///" + self.path}
        app = App(repository=SqliteRepository(self.path))
        self.character = app.create_character(dict(CARD))
        self.other = app.create_character(dict(CARD, name="Bram"))
        self.conversation = app.create_conversation({"character_id": self.character["id"]})
        app.post_message(self.conversation["id"], {"text": "What do you hear?"})
        # Turn 2 is the reply an operator reviewed; turn 1 stays the real one.
        app.repo.save_turn_record({
            "conversation_id": self.conversation["id"], "turn": 2,
            "character_id": self.character["id"], "output_text": REPLY,
            "prompt_text": "[]", "created_at": 5.0,
        })
        self.record = app.repo.get_turn_record(self.conversation["id"], 2)
        self.live = app.repo.get_turn_record(self.conversation["id"], 1)
        app.repo.close()

    def run_cli(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with patch.dict(os.environ, self.env, clear=False), \
                contextlib.redirect_stdout(out), \
                contextlib.redirect_stderr(err):
            code = cli.main(["voice", *argv])
        return code, out.getvalue(), err.getvalue()

    def promote(self, *extra, character=None, turn="2"):
        return self.run_cli(
            "promote", "--character", character or self.character["id"],
            "--conversation", self.conversation["id"], "--turn", str(turn), *extra,
        )

    def bank(self, character_id=None):
        repo = SqliteRepository(self.path)
        try:
            return repo.list_exemplars(
                character_id or self.character["id"], include_unconsented=True
            )
        finally:
            repo.close()

    def error(self, out):
        return json.loads(out)["error"]["code"]

    def test_a_promoted_turn_becomes_a_selectable_approved_exemplar(self):
        code, out, err = self.promote(
            "--consent", "--scene", "market", "--scene", "gate", "--json"
        )
        self.assertEqual(code, 0, err)
        payload = json.loads(out)
        saved = payload["exemplar"]
        self.assertEqual(saved["id"], "ex_%s_2" % self.conversation["id"])
        self.assertEqual(
            (saved["source"], saved["consent"], saved["text"]),
            ("approved", True, REPLY),
        )
        self.assertEqual(saved["scene_tags"], ["gate", "market"])
        self.assertEqual(saved["style_json"], compute_style_vector(REPLY))
        self.assertEqual(saved["created_at"], self.record["created_at"])
        self.assertTrue(payload["decision_id"])
        repo = SqliteRepository(self.path)
        try:
            picks = repo.select_exemplars(self.character["id"], "market")
            self.assertEqual([pick["id"] for pick in picks], [saved["id"]])
        finally:
            repo.close()

    def test_a_live_turn_of_the_service_promotes_the_same_way(self):
        code, out, err = self.promote("--consent", "--scene", "market", "--json", turn="1")
        self.assertEqual(code, 0, err)
        saved = json.loads(out)["exemplar"]
        self.assertEqual(saved["text"], self.live["output_text"].strip())
        self.assertEqual(saved["created_at"], self.live["created_at"])

    def test_the_promotion_is_retrievable_through_lares_audit(self):
        code, _, err = self.promote("--consent", "--scene", "market")
        self.assertEqual(code, 0, err)
        out = io.StringIO()
        with patch.dict(os.environ, self.env, clear=False), \
                contextlib.redirect_stdout(out):
            code = cli.main(
                ["audit", "decisions", "--action", "voice_exemplar_promoted", "--json"]
            )
        self.assertEqual(code, 0)
        rows = json.loads(out.getvalue())
        self.assertEqual([row["action"] for row in rows], ["voice_exemplar_promoted"])
        row = rows[0]
        self.assertEqual(row["subject"], self.character["id"])
        self.assertEqual(row["outcome"], "promoted")
        self.assertEqual(row["scores"]["characters"], float(len(REPLY)))
        self.assertTrue(row["inputs_hash"] and row["decision_id"])

    def test_promotion_requires_consent_and_a_scene(self):
        code, out, _ = self.promote("--scene", "market", "--json")
        self.assertEqual((code, self.error(out)), (2, "consent_required"))
        code, out, _ = self.promote("--consent", "--json")
        self.assertEqual((code, self.error(out)), (2, "scene_required"))
        self.assertEqual(self.bank(), [])

    def test_a_turn_of_another_character_is_refused(self):
        code, out, _ = self.promote(
            "--consent", "--scene", "market", "--json", character=self.other["id"]
        )
        self.assertEqual((code, self.error(out)), (2, "character_mismatch"))
        self.assertEqual(self.bank(self.other["id"]), [])

    def test_an_empty_canary_or_tampered_reply_is_refused(self):
        repo = SqliteRepository(self.path)
        try:
            for turn, text in ((3, "   "), (4, "CANARY-" + "ab" * 16)):
                repo.save_turn_record({
                    "conversation_id": self.conversation["id"], "turn": turn,
                    "character_id": self.character["id"], "output_text": text,
                    "prompt_text": "[]", "created_at": 5.0,
                })
        finally:
            repo.close()
        # A reply edited behind the repository's back no longer matches its hash.
        connection = sqlite3.connect(self.path)
        connection.execute(
            "INSERT INTO turn_records (id, tenant_id, conversation_id, turn, "
            "character_id, prompt_text, prompt_hash, output_text, output_hash, "
            "created_at) VALUES (?, 'default', ?, 5, ?, '[]', 'x', 'Forged.', "
            "'not-the-hash-of-the-text', 5.0)",
            (
                "default:%s:5" % self.conversation["id"],
                self.conversation["id"],
                self.character["id"],
            ),
        )
        connection.commit()
        connection.close()
        for turn, code_name in ((3, "empty_reply"), (4, "canary_leak"), (5, "output_tampered")):
            code, out, _ = self.promote(
                "--consent", "--scene", "market", "--json", turn=turn
            )
            self.assertEqual((code, self.error(out)), (2, code_name))
        self.assertEqual(self.bank(), [])

    def test_a_colliding_id_never_overwrites_another_character(self):
        repo = SqliteRepository(self.path)
        try:
            repo.save_exemplar({
                "id": "ex_shared", "character_id": self.other["id"],
                "scene_tags": ["market"], "text": "Bram's voice.", "source": "approved",
                "consent": True, "style_json": compute_style_vector("Bram's voice."),
                "created_at": 1.0,
            })
        finally:
            repo.close()
        code, out, _ = self.promote(
            "--consent", "--scene", "market", "--id", "ex_shared", "--json"
        )
        self.assertEqual((code, self.error(out)), (2, "exemplar_id_conflict"))
        self.assertEqual(
            [row["text"] for row in self.bank(self.other["id"])], ["Bram's voice."]
        )
        self.assertEqual(self.bank(), [])

    def test_a_racing_writer_cannot_claim_a_colliding_id(self):
        # Interleave the other character's write immediately before this
        # command's save: the repository already holds B's row when A's call
        # lands. The atomic conditional upsert must refuse A, not overwrite B.
        original_save = SqliteRepository.save_exemplar
        injected = []

        def racing_save(repo, exemplar):
            if not injected:
                injected.append(True)
                other = SqliteRepository(self.path)
                try:
                    original_save(other, {
                        "id": "ex_shared", "character_id": self.other["id"],
                        "scene_tags": ["market"], "text": "Bram's voice.",
                        "source": "approved", "consent": True,
                        "style_json": compute_style_vector("Bram's voice."),
                        "created_at": 1.0,
                    })
                finally:
                    other.close()
            return original_save(repo, exemplar)

        with patch.object(SqliteRepository, "save_exemplar", racing_save):
            code, out, _ = self.promote(
                "--consent", "--scene", "market", "--id", "ex_shared", "--json"
            )
        self.assertEqual((code, self.error(out)), (2, "exemplar_id_conflict"))
        self.assertEqual(
            [row["text"] for row in self.bank(self.other["id"])], ["Bram's voice."]
        )
        self.assertEqual(self.bank(), [])

    def test_repromoting_the_same_turn_is_idempotent(self):
        for _ in range(2):
            code, _, err = self.promote("--consent", "--scene", "market")
            self.assertEqual(code, 0, err)
        self.assertEqual(len(self.bank()), 1)

    def test_another_tenant_cannot_reach_the_turn(self):
        code, out, _ = self.promote(
            "--consent", "--scene", "market", "--tenant", "t_other", "--json"
        )
        self.assertEqual((code, self.error(out)), (2, "character_not_found"))
        self.assertEqual(self.bank(), [])


if __name__ == "__main__":
    unittest.main()
