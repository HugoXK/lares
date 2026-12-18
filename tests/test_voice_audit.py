"""``lares voice audit`` (#27): the voice bank, profile and decisions of a Lar."""

import contextlib
import io
import json
import os
import tempfile
import unittest
from unittest.mock import patch

from lares import cli
from lares.decision import DecisionRecord, record_decision
from lares.repository import SqliteRepository, compute_style_vector

CARD = {
    "name": "Aurelia\x1b[2J",
    "description": "An archivist who keeps the ledger.",
    "personality": "Warm and precise.",
    "system_prompt": "You are Aurelia.",
}


class VoiceAuditTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = os.path.join(tmp.name, "lares.db")
        self.env = {"LARES_DATABASE_URL": "sqlite:///" + self.path}
        repo = SqliteRepository(self.path)
        try:
            repo.save_character({
                "id": "chr_voice", "name": "Aurelia", "created_at": 1.0,
                "tenant_id": "t1", "card": dict(CARD),
            })
            repo.save_character({
                "id": "chr_other", "name": "Bram", "created_at": 1.0,
                "tenant_id": "t1", "card": dict(CARD),
            })
            for ident, text, consent in (
                ("ex_yes", "Keep your voice down.", True),
                ("ex_no", "Never said.", False),
            ):
                repo.save_exemplar({
                    "id": ident, "character_id": "chr_voice",
                    "scene_tags": ["market"], "text": text, "source": "approved",
                    "consent": consent, "style_json": compute_style_vector(text),
                    "created_at": 1.0,
                })
            self.decide(repo, "voice_exemplars", "chr_voice", "t1", "selected")
            self.decide(repo, "voice_exemplar_promoted", "chr_voice", "t1", "promoted")
            # Same action, wrong subject and wrong tenant: both stay out.
            self.decide(repo, "voice_exemplars", "chr_other", "t1", "selected")
            self.decide(repo, "voice_exemplars", "chr_voice", "t2", "selected")
            # A decision of another kind on the same character stays out too.
            self.decide(repo, "memory_write", "chr_voice", "t1", "written")
        finally:
            repo.close()

    def decide(self, repo, action, subject, tenant, outcome):
        record_decision(repo, DecisionRecord.build(
            tenant_id=tenant, actor="system", action=action, subject=subject,
            inputs={"character_id": subject}, policy_version="p1", model_version="m1",
            scores={"selected_count": 1.0}, outcome=outcome, trace_id="tr_1",
        ))

    def run_cli(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with patch.dict(os.environ, self.env, clear=False), \
                contextlib.redirect_stdout(out), \
                contextlib.redirect_stderr(err):
            code = cli.main(["voice", *argv])
        return code, out.getvalue(), err.getvalue()

    def test_the_report_joins_the_bank_profile_and_voice_decisions(self):
        code, out, err = self.run_cli("audit", "--character", "chr_voice", "--json")
        self.assertEqual(code, 0, err)
        payload = json.loads(out)
        self.assertEqual(payload["tenant_id"], "t1")
        self.assertEqual(payload["bank"], {
            "consented": 1, "unconsented": 1, "scenes": ["market"],
        })
        self.assertEqual(payload["style_source"], "exemplars")
        self.assertEqual(payload["style"], compute_style_vector("Keep your voice down."))
        self.assertEqual(
            sorted(row["action"] for row in payload["decisions"]),
            ["voice_exemplar_promoted", "voice_exemplars"],
        )
        self.assertNotIn("Never said.", out)
        self.assertNotIn("memory_write", out)

    def test_the_card_profile_is_used_when_no_exemplar_is_consented(self):
        repo = SqliteRepository(self.path)
        try:
            repo.save_exemplar({
                "id": "ex_no2", "character_id": "chr_other", "scene_tags": ["gate"],
                "text": "Bram.", "source": "approved", "consent": False,
                "style_json": compute_style_vector("Bram."), "created_at": 1.0,
            })
        finally:
            repo.close()
        code, out, err = self.run_cli("audit", "--character", "chr_other", "--json")
        self.assertEqual(code, 0, err)
        payload = json.loads(out)
        self.assertEqual(payload["style_source"], "card")
        self.assertEqual((payload["bank"]["consented"], payload["bank"]["scenes"]),
                         (0, ["gate"]))
        self.assertEqual([row["action"] for row in payload["decisions"]],
                         ["voice_exemplars"])

    def test_the_limit_caps_the_decisions_and_human_output_escapes(self):
        code, out, err = self.run_cli("audit", "--character", "chr_voice", "--limit", "1")
        self.assertEqual(code, 0, err)
        self.assertIn("bank: consented=1 unconsented=1 scenes=market", out)
        self.assertIn("decisions: 1", out)
        self.assertNotIn("\x1b[2J", out)
        self.assertIn("\\x1b", out)

    def test_the_scan_is_bounded_to_the_character_before_the_limit(self):
        repo = SqliteRepository(self.path)
        try:
            for _ in range(10):
                self.decide(repo, "voice_exemplars", "chr_other", "t1", "newer")
            # Same-character decisions of another action must not crowd out
            # the voice actions either.
            for _ in range(10):
                self.decide(repo, "retrieval", "chr_voice", "t1", "retrieved")
        finally:
            repo.close()
        with patch.object(cli, "DECISION_SCAN_LIMIT", 5):
            code, out, err = self.run_cli(
                "audit", "--character", "chr_voice", "--limit", "1", "--json"
            )
        self.assertEqual(code, 0, err)
        payload = json.loads(out)
        self.assertEqual(len(payload["decisions"]), 1)
        self.assertEqual(payload["decisions"][0]["subject"], "chr_voice")
        self.assertEqual(payload["scanned"], 3)
        self.assertFalse(payload["truncated"])

    def test_a_zero_or_negative_limit_returns_no_decisions(self):
        for limit in ("0", "-3"):
            code, out, err = self.run_cli(
                "audit", "--character", "chr_voice", "--limit", limit, "--json"
            )
            self.assertEqual(code, 0, err)
            self.assertEqual(json.loads(out)["decisions"], [])
        code, out, _ = self.run_cli(
            "audit", "--character", "chr_voice", "--limit", "0"
        )
        self.assertEqual(code, 0)
        self.assertIn("decisions: 0", out)

    def test_a_reached_scan_cap_is_reported_as_truncated(self):
        with patch.object(cli, "DECISION_SCAN_LIMIT", 3):
            code, out, err = self.run_cli(
                "audit", "--character", "chr_voice", "--limit", "1", "--json"
            )
            self.assertEqual(code, 0, err)
            payload = json.loads(out)
            self.assertEqual(len(payload["decisions"]), 1)
            self.assertTrue(payload["truncated"])
            code, out, err = self.run_cli(
                "audit", "--character", "chr_voice", "--limit", "1"
            )
            self.assertEqual(code, 0)
            self.assertIn("scan cap reached", err)

    def test_a_missing_character_or_tenant_is_refused(self):
        code, out, _ = self.run_cli("audit", "--character", "chr_missing", "--json")
        self.assertEqual(code, 2)
        self.assertEqual(json.loads(out)["error"]["code"], "character_not_found")
        code, out, _ = self.run_cli(
            "audit", "--character", "chr_voice", "--tenant", "t2", "--json"
        )
        self.assertEqual(code, 2)
        self.assertEqual(json.loads(out)["error"]["code"], "character_not_found")


if __name__ == "__main__":
    unittest.main()
