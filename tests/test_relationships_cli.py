"""``lares relationships show`` (#29): state, decayed view, readable history."""

import contextlib
import io
import json
import os
import tempfile
import unittest
from unittest.mock import patch

from lares import cli
from lares.repository import SqliteRepository

HALF_LIFE = 604800.0


class RelationshipsCliTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = os.path.join(tmp.name, "lares.db")
        self.env = {"LARES_DATABASE_URL": "sqlite:///" + self.path}
        self.repo = SqliteRepository(self.path)
        self.addCleanup(self.repo.close)
        self.repo.save_character(
            {
                "id": "chr_cli",
                "name": "Aurelia",
                "created_at": 1.0,
                "tenant_id": "t1",
                "card": {"name": "Aurelia", "system_prompt": "You are Aurelia."},
            }
        )
        self.repo.save_relationship(
            {
                "character_id": "chr_cli",
                "user_id": "keeper",
                "trust": 0.8,
                "intimacy": 0.2,
                "tension": 0.4,
                "updated_at": 1000.0,
            }
        )
        state = self.repo.apply_event(
            "chr_cli", "keeper", "repair",
            {"trust": 0.1, "tension": -0.2},
            source_turn=5, conversation_id="conv_cli",
        )
        self.repo.save_relationship({**state, "updated_at": 1000.0})

    def run_cli(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with patch.dict(os.environ, self.env, clear=False), \
                contextlib.redirect_stdout(out), \
                contextlib.redirect_stderr(err):
            code = cli.main(["relationships", *argv])
        return code, out.getvalue(), err.getvalue()

    def test_show_json_and_text_include_decay_and_history(self):
        now = 1000.0 + HALF_LIFE
        code, out, err = self.run_cli(
            "show", "--character", "chr_cli", "--user", "keeper",
            "--now", str(now), "--json",
        )
        self.assertEqual(code, 0, err)
        payload = json.loads(out)
        self.assertEqual(payload["user_id"], "keeper")
        self.assertAlmostEqual(payload["trust"], 0.9)
        self.assertAlmostEqual(payload["tension"], 0.2)
        self.assertAlmostEqual(payload["decayed"]["trust"], 0.45)
        self.assertAlmostEqual(payload["decayed"]["intimacy"], 0.1)
        self.assertAlmostEqual(payload["decayed"]["tension"], 0.1)
        self.assertEqual(payload["events_total"], 1)
        self.assertEqual(
            payload["events"][0]["delta"], {"tension": -0.2, "trust": 0.1}
        )
        self.assertEqual(payload["events"][0]["conversation_id"], "conv_cli")

        code, out, err = self.run_cli(
            "show", "--character", "chr_cli", "--now", str(now)
        )
        self.assertEqual(code, 0, err)
        self.assertIn("character: chr_cli", out)
        self.assertIn("user: keeper", out)
        self.assertIn("state: trust=0.900 intimacy=0.200 tension=0.200", out)
        self.assertIn("decayed: trust=0.450 intimacy=0.100 tension=0.100", out)
        self.assertIn("events: 1 shown of 1 (limit 20)", out)
        self.assertIn("repair  turn=5  conversation=conv_cli", out)
        self.assertIn("tension=-0.200 trust=+0.100", out)

    def test_show_rejects_missing_character_bad_limit_and_wrong_tenant(self):
        code, out, _err = self.run_cli(
            "show", "--character", "chr_missing", "--json"
        )
        self.assertEqual(code, 2)
        self.assertEqual(json.loads(out)["error"]["code"], "not_found")
        code, out, _err = self.run_cli(
            "show", "--character", "chr_cli", "--tenant", "other", "--json"
        )
        self.assertEqual(code, 2)
        self.assertEqual(json.loads(out)["error"]["message"], "character not found")
        code, out, _err = self.run_cli(
            "show", "--character", "chr_cli", "--limit", "201", "--json"
        )
        self.assertEqual(code, 2)
        self.assertEqual(json.loads(out)["error"]["code"], "bad_request")
        code, out, _err = self.run_cli(
            "show", "--character", "chr_cli", "--tenant", "t1", "--json"
        )
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)["character_id"], "chr_cli")

    def test_limit_zero_and_unknown_action(self):
        code, out, err = self.run_cli(
            "show", "--character", "chr_cli", "--limit", "0", "--json"
        )
        self.assertEqual(code, 0, err)
        self.assertEqual(json.loads(out)["events"], [])
        self.assertEqual(json.loads(out)["events_total"], 1)
        code, out, _err = self.run_cli()
        self.assertEqual(code, 2)
        self.assertIn("usage: lares relationships", out)


if __name__ == "__main__":
    unittest.main()
