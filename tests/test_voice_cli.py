"""``lares voice profile|exemplars`` (#27): style profile, scoring and picks."""

import contextlib
import io
import json
import os
import tempfile
import unittest
from unittest.mock import patch

from lares import cli
from lares.repository import SqliteRepository, compute_style_vector

CARD = {"name": "Aurelia", "description": "dry", "personality": "Warm.", "system_prompt": "You are Aurelia."}


class VoiceCliTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = os.path.join(tmp.name, "lares.db")
        self.env = {"LARES_DATABASE_URL": "sqlite:///" + self.path}
        repo = SqliteRepository(self.path)
        repo.save_character({"id": "chr_voice", "name": "Aurelia", "created_at": 1.0, "tenant_id": "t1", "card": dict(CARD)})
        repo.close()

    def exemplar(self, exemplar_id, text, tags=("market",), consent=True):
        repo = SqliteRepository(self.path)
        try:
            return repo.save_exemplar({
                "id": exemplar_id, "character_id": "chr_voice",
                "scene_tags": list(tags), "text": text, "source": "approved",
                "consent": consent, "style_json": compute_style_vector(text),
                "created_at": 1.0,
            })
        finally:
            repo.close()

    def run_cli(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with patch.dict(os.environ, self.env, clear=False), \
                contextlib.redirect_stdout(out), \
                contextlib.redirect_stderr(err):
            code = cli.main(["voice", *argv])
        return code, out.getvalue(), err.getvalue()

    def test_profile_falls_back_to_the_card_then_uses_consented_exemplars(self):
        code, out, err = self.run_cli(
            "profile", "--character", "chr_voice", "--json")
        self.assertEqual(code, 0, err)
        payload = json.loads(out)
        self.assertEqual((payload["source"], payload["exemplar_count"],
                          payload["scenes"]), ("card", 0, []))
        self.assertEqual(payload["name"], "Aurelia")
        self.assertEqual(payload["style"], compute_style_vector("dry\nWarm.\nYou are Aurelia."))
        self.exemplar("ex_yes", "Keep your voice down.")
        self.exemplar("ex_no", "No consent here.", ("gate",), consent=False)
        code, out, err = self.run_cli(
            "profile", "--character", "chr_voice", "--json")
        self.assertEqual(code, 0, err)
        payload = json.loads(out)
        self.assertEqual((payload["source"], payload["exemplar_count"],
                          payload["scenes"]), ("exemplars", 1, ["market"]))
        self.assertEqual(payload["style"], compute_style_vector("Keep your voice down."))
        code, out, err = self.run_cli("profile", "--character", "chr_voice")
        self.assertEqual(code, 0, err)
        self.assertIn("source: exemplars", out)
        self.assertIn("lexical_diversity:", out)

    def test_profile_scores_an_optional_reply_against_the_profile(self):
        self.exemplar("ex_yes", "Keep your voice down.")
        code, out, err = self.run_cli(
            "profile", "--character", "chr_voice",
            "--reply", "Keep your voice down.", "--json")
        self.assertEqual(code, 0, err)
        score = json.loads(out)["score"]
        self.assertEqual((score["similarity"], score["mismatches"]), (1.0, []))
        code, out, err = self.run_cli(
            "profile", "--character", "chr_voice", "--reply",
            "However, therefore, regarding the matter, I sincerely agree.",
            "--json")
        self.assertEqual(code, 0, err)
        score = json.loads(out)["score"]
        self.assertLess(score["similarity"], 1.0)
        self.assertTrue(score["mismatches"])
        code, out, err = self.run_cli(
            "profile", "--character", "chr_voice", "--reply", "Fine.")
        self.assertEqual(code, 0, err)
        self.assertIn("similarity:", out)

    def test_exemplars_rank_for_the_scene_and_escape_terminal_text(self):
        self.exemplar("ex_match", "Keep your voice down.")
        self.exemplar("ex_off", "A gate sample.", ("gate",))
        self.exemplar("ex_no", "No consent here.", consent=False)
        code, out, err = self.run_cli(
            "exemplars", "--character", "chr_voice", "--scene", "market",
            "--json")
        self.assertEqual(code, 0, err)
        payload = json.loads(out)
        self.assertEqual(payload["scene"], "market")
        picks = payload["exemplars"]
        self.assertEqual(picks[0]["id"], "ex_match")
        self.assertNotIn("ex_no", [pick["id"] for pick in picks])
        self.assertTrue(all(pick["reason"] for pick in picks))
        code, out, err = self.run_cli(
            "exemplars", "--character", "chr_voice", "--scene", "market",
            "--k", "0")
        self.assertEqual((code, out.strip()), (0, "no exemplars"))
        self.exemplar("ex_ctl", "Hi\n\x1b[31m", ("control",))
        code, out, err = self.run_cli(
            "exemplars", "--character", "chr_voice", "--scene", "control",
            "--token-budget", "1")
        self.assertEqual((code, out.strip()), (0, "no exemplars"))
        code, out, err = self.run_cli(
            "exemplars", "--character", "chr_voice", "--scene", "control")
        self.assertEqual(code, 0, err)
        self.assertIn("Hi", out)
        self.assertNotIn("\x1b", out)
        self.assertIn("\\x1b", out)

    def test_missing_and_foreign_tenant_characters_are_refused(self):
        code, out, err = self.run_cli(
            "profile", "--character", "chr_missing", "--json")
        self.assertEqual(code, 2)
        self.assertEqual(json.loads(out)["error"]["code"], "character_not_found")
        for extra, env_extra in ((("--tenant", "other"), {}),
                                 ((), {"LARES_TENANT_ID": "other"})):
            with patch.dict(os.environ, env_extra, clear=False):
                code, out, err = self.run_cli(
                    "profile", "--character", "chr_voice", "--json", *extra)
            self.assertEqual(code, 2)
            self.assertEqual(json.loads(out)["error"]["code"], "character_not_found")
        code, out, err = self.run_cli(
            "profile", "--character", "chr_voice", "--tenant", "t1")
        self.assertEqual(code, 0, err)
        code, out, err = self.run_cli()
        self.assertEqual(code, 2)
