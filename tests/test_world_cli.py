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


class WorldExportImportTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.paths = {name: os.path.join(tmp.name, name + ".db")
                      for name in ("a", "b")}
        repo = SqliteRepository(self.paths["a"])
        repo.save_world({"id": "wld_exp", "tenant_id": TENANT, "name": "Ashfall"})
        for fid, vis, start in (("wfact_b", "public", 0.0),
                                ("wfact_a", "secret", 1.0),
                                ("wfact_c", "faction", None)):
            _fact(repo, "wld_exp", fid, "Fact " + fid, visibility=vis,
                  valid_from=start)
        for fid, knows in (("wfact_a", True), ("wfact_b", False)):
            repo.save_character_knowledge({
                "character_id": CHARACTER, "fact_id": fid,
                "knows": knows, "source": "turn:12"})
        repo.close()

    def run_cli(self, db, *argv):
        out, err = io.StringIO(), io.StringIO()
        env = {"LARES_DATABASE_URL": "sqlite:///" + self.paths[db]}
        with patch.dict(os.environ, env, clear=False), \
                contextlib.redirect_stdout(out), \
                contextlib.redirect_stderr(err):
            code = cli.main(["world", *argv])
        return code, out.getvalue(), err.getvalue()

    def export(self, db, world="wld_exp", tenant=TENANT):
        return self.run_cli(db, "export", "--world", world, "--tenant", tenant)

    def import_file(self, db, payload, *mode):
        path = os.path.join(os.path.dirname(self.paths[db]), "payload.json")
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle)
        return self.run_cli(db, "import", "--file", path,
                            "--tenant", TENANT, *mode)

    def test_round_trip_dry_run_and_idempotent_apply(self):
        code, exported, err = self.export("a")
        self.assertEqual(code, 0, err)
        payload = json.loads(exported)
        self.assertEqual(payload["version"], 1)
        self.assertEqual([f["id"] for f in payload["facts"]],
                         ["wfact_a", "wfact_b", "wfact_c"])
        self.assertEqual([k["fact_id"] for k in payload["knowledge"]],
                         ["wfact_a", "wfact_b"])
        code, out, err = self.import_file("b", payload)
        self.assertEqual((code, out.strip()),
                         (0, "world=1 facts=3 knowledge=2"), err)
        self.assertEqual(self.export("b")[:2], (2, ""))
        for expected in ("new world=1 facts=3 knowledge=2",
                         "new world=0 facts=0 knowledge=0"):
            code, out, err = self.import_file("b", payload, "--apply")
            self.assertEqual(code, 0, err)
            self.assertIn(expected, out)
            self.assertEqual(self.export("b")[1], exported)

    def test_invalid_payloads_exit_2_and_leave_the_target_unchanged(self):
        payload = json.loads(self.export("a")[1])
        repo = SqliteRepository(self.paths["b"])
        repo.save_world({"id": "wld_keep", "tenant_id": TENANT, "name": "Keep"})
        _fact(repo, "wld_keep", "wfact_keep", "Unchanged.")
        repo.close()
        before = self.export("b", "wld_keep")[1]
        cases = {
            "version": lambda p: p.update(version=2),
            "visibility": lambda p: p["facts"][0].update(visibility="cosmic"),
            "window": lambda p: p["facts"][0].update(
                valid_from=9.0, valid_to=1.0),
            "missing": lambda p: p["knowledge"].append({
                "character_id": CHARACTER, "fact_id": "wfact_gone",
                "knows": True, "source": "turn:x"}),
            "tenant": lambda p: p["world"].update(tenant_id="other"),
        }
        for name, mutate in cases.items():
            variant = json.loads(json.dumps(payload))
            mutate(variant)
            code, out, _err = self.import_file("b", variant, "--apply")
            self.assertEqual((code, out), (2, ""), name)
            self.assertEqual(self.export("b", "wld_keep")[1], before, name)
            self.assertEqual(self.export("b")[:2], (2, ""), name)

    def test_cross_tenant_export_and_id_collisions_are_refused(self):
        for world, tenant in (("wld_exp", "other"), ("wld_none", TENANT)):
            code, out, err = self.export("a", world, tenant)
            self.assertEqual((code, out), (2, ""))
            self.assertIn("world not found", err)
        payload = json.loads(self.export("a")[1])
        repo = SqliteRepository(self.paths["b"])
        repo.save_world({"id": "wld_exp", "tenant_id": "other", "name": "Other"})
        repo.close()
        code, out, _err = self.import_file("b", payload, "--apply")
        self.assertEqual((code, out), (2, ""))
        os.remove(self.paths["b"])
        repo = SqliteRepository(self.paths["b"])
        repo.save_world({"id": "wld_other", "tenant_id": "other",
                         "name": "Other"})
        repo.save_world_fact({
            "id": "wfact_a", "world_id": "wld_other", "fact": "Other.",
            "visibility": "public", "valid_from": None, "valid_to": None,
        }, tenant_id="other")
        repo.close()
        code, out, _err = self.import_file("b", payload, "--apply")
        self.assertEqual((code, out), (2, ""))
        repo = SqliteRepository(self.paths["b"])
        self.assertIsNone(repo.get_world("wld_exp"))
        self.assertEqual(
            [f["fact"] for f in repo.list_world_facts(
                "wld_other", tenant_id="other")], ["Other."])
        repo.close()

    def test_knowledge_can_reference_an_existing_target_fact(self):
        payload = json.loads(self.export("a")[1])
        payload["facts"] = [f for f in payload["facts"] if f["id"] != "wfact_c"]
        payload["knowledge"] = [{"character_id": CHARACTER, "fact_id": "wfact_c",
                                 "knows": True, "source": "turn:9"}]
        repo = SqliteRepository(self.paths["b"])
        repo.save_world({"id": "wld_target", "tenant_id": TENANT,
                         "name": "Target"})
        _fact(repo, "wld_target", "wfact_c", "Existing.", visibility="secret")
        repo.close()
        code, out, err = self.import_file("b", payload, "--apply")
        self.assertEqual(code, 0, err)
        repo = SqliteRepository(self.paths["b"])
        self.assertTrue(repo.can_know(CHARACTER, "wfact_c", 2.0,
                                      tenant_id=TENANT))
        repo.close()


if __name__ == "__main__":
    unittest.main()
