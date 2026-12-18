"""``lares world show`` (#30 P27c): what a world says and who may know it.

The prompt guard (P27b) decides what a character is told; an operator had no
way to see the same decision from the outside. These tests pin the read side:
the facts in timeline order, the visibility, and -- for one character at one
moment -- the ``can_know`` verdict beside the knowledge edge that produced it.
"""

import contextlib
import io
import json
import os
import tempfile
import unittest
from unittest.mock import patch

from lares import cli
from lares.repository import SqliteRepository

TENANT = "t1"
CHARACTER = "chr_cli"


def _fact(repo, world_id, fact_id, text, visibility="public",
          valid_from=0.0, valid_to=None):
    return repo.save_world_fact(
        {"id": fact_id, "world_id": world_id, "fact": text,
         "visibility": visibility, "valid_from": valid_from, "valid_to": valid_to},
        tenant_id=TENANT,
    )


class WorldShowTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = os.path.join(tmp.name, "lares.db")
        self.env = {"LARES_DATABASE_URL": "sqlite:///" + self.path}
        repo = SqliteRepository(self.path)
        repo.save_character({
            "id": CHARACTER, "name": "Aurelia", "created_at": 1.0,
            "tenant_id": TENANT,
            "card": {"name": "Aurelia", "description": "dry",
                     "system_prompt": "You are Aurelia."},
        })
        self.world = repo.save_world({"id": "wld_cli", "tenant_id": TENANT,
                                      "name": "Ashfall"})
        _fact(repo, self.world["id"], "wfact_open", "The river is frozen.")
        _fact(repo, self.world["id"], "wfact_secret", "The duke is dead.",
              visibility="secret")
        _fact(repo, self.world["id"], "wfact_later", "The siege begins.",
              valid_from=2_000_000.0)
        repo.save_character_knowledge({
            "character_id": CHARACTER, "fact_id": "wfact_secret",
            "knows": True, "source": "turn:12",
        })
        repo.close()

    def run_cli(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with patch.dict(os.environ, self.env, clear=False), \
                contextlib.redirect_stdout(out), \
                contextlib.redirect_stderr(err):
            code = cli.main(["world", *argv])
        return code, out.getvalue(), err.getvalue()

    def _reseed(self, **knowledge):
        repo = SqliteRepository(self.path)
        try:
            repo.save_character_knowledge({
                "character_id": CHARACTER, "fact_id": knowledge["fact_id"],
                "knows": knowledge["knows"], "source": knowledge["source"],
            })
        finally:
            repo.close()

    def test_the_text_form_prints_the_world_and_every_fact(self):
        code, out, err = self.run_cli("show", "--world", "wld_cli",
                                      "--tenant", TENANT)
        self.assertEqual(code, 0, err)
        self.assertIn("world wld_cli  tenant=t1  name=Ashfall", out)
        self.assertIn("facts: 3", out)
        self.assertIn("The river is frozen.", out)
        self.assertIn("The duke is dead.", out)
        # No character was named, so no knowledge verdict is invented.
        self.assertNotIn("may_know", out)

    def test_the_json_form_keeps_visibility_and_the_timeline(self):
        code, out, err = self.run_cli("show", "--world", "wld_cli",
                                      "--tenant", TENANT, "--json")
        self.assertEqual(code, 0, err)
        payload = json.loads(out)
        self.assertEqual(payload["world"]["name"], "Ashfall")
        self.assertEqual(payload["tenant_id"], TENANT)
        self.assertEqual([fact["id"] for fact in payload["facts"]],
                         ["wfact_open", "wfact_secret", "wfact_later"])
        self.assertEqual(
            [fact["visibility"] for fact in payload["facts"]],
            ["public", "secret", "public"])
        self.assertIsNone(payload["character_id"])

    def test_a_character_sees_the_verdict_and_the_edge_behind_it(self):
        code, out, err = self.run_cli("show", "--world", "wld_cli",
                                      "--tenant", TENANT, "--character", CHARACTER,
                                      "--as-of", "1000000", "--json")
        self.assertEqual(code, 0, err)
        facts = {fact["id"]: fact for fact in json.loads(out)["facts"]}
        self.assertTrue(facts["wfact_open"]["may_know"])
        self.assertIsNone(facts["wfact_open"]["edge"])
        self.assertTrue(facts["wfact_secret"]["may_know"])
        self.assertEqual(facts["wfact_secret"]["edge"],
                         {"knows": True, "source": "turn:12"})
        # The timeline still wins: a fact that is not valid yet stays unknown.
        self.assertFalse(facts["wfact_later"]["may_know"])

    def test_a_later_moment_makes_the_future_fact_known(self):
        code, out, _err = self.run_cli("show", "--world", "wld_cli",
                                       "--tenant", TENANT, "--character", CHARACTER,
                                       "--as-of", "2100000", "--json")
        self.assertEqual(code, 0)
        facts = {fact["id"]: fact for fact in json.loads(out)["facts"]}
        self.assertTrue(facts["wfact_later"]["may_know"])

    def test_a_revoked_edge_is_reported_as_revoked(self):
        self._reseed(fact_id="wfact_secret", knows=False, source="turn:40")
        code, out, _err = self.run_cli("show", "--world", "wld_cli",
                                       "--tenant", TENANT, "--character", CHARACTER,
                                       "--as-of", "1000000", "--json")
        self.assertEqual(code, 0)
        facts = {fact["id"]: fact for fact in json.loads(out)["facts"]}
        self.assertFalse(facts["wfact_secret"]["may_know"])
        self.assertEqual(facts["wfact_secret"]["edge"],
                         {"knows": False, "source": "turn:40"})

    def test_another_tenants_world_is_not_found(self):
        code, out, err = self.run_cli("show", "--world", "wld_cli",
                                      "--tenant", "other", "--json")
        self.assertEqual(code, 2)
        self.assertEqual(json.loads(out)["error"]["code"], "world_not_found")
        code, out, err = self.run_cli("show", "--world", "wld_cli",
                                      "--tenant", "other")
        self.assertEqual(code, 2)
        self.assertIn("world not found", err)

    def test_an_unknown_character_is_refused_rather_than_read_as_unknowing(self):
        code, out, _err = self.run_cli("show", "--world", "wld_cli",
                                       "--tenant", TENANT,
                                       "--character", "chr_missing", "--json")
        self.assertEqual(code, 2)
        self.assertEqual(json.loads(out)["error"]["code"], "character_not_found")

    def test_a_non_finite_moment_is_refused_rather_than_read_as_omniscient(self):
        code, out, _err = self.run_cli("show", "--world", "wld_cli",
                                       "--tenant", TENANT, "--character", CHARACTER,
                                       "--as-of", "nan", "--json")
        self.assertEqual(code, 2)
        self.assertEqual(json.loads(out)["error"]["code"], "bad_as_of")

    def test_no_action_prints_the_group_help(self):
        code, out, _err = self.run_cli()
        self.assertEqual(code, 2)
        self.assertIn("show", out)


if __name__ == "__main__":
    unittest.main()
