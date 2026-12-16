"""``lares persona diff|rollback`` (#28): version diff and audited rollback."""

import contextlib
import io
import json
import os
import tempfile
import unittest
from unittest.mock import patch

from lares import cli
from lares.repository import SqliteRepository


class PersonaCliTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = os.path.join(tmp.name, "lares.db")
        self.env = {"LARES_DATABASE_URL": "sqlite:///" + self.path}
        repo = SqliteRepository(self.path)
        repo.save_character({
            "id": "chr_cli", "name": "Aurelia", "created_at": 1.0,
            "tenant_id": "t1",
            "card": {"name": "Aurelia", "description": "dry",
                     "system_prompt": "You are Aurelia. V1."},
        })
        self.v1 = repo.list_persona_versions("chr_cli")[-1]
        character = repo.get_character("chr_cli")
        character["card"]["description"] = "warm"
        character["card"]["system_prompt"] = "You are Aurelia. V2."
        repo.save_character(character)
        self.v2 = repo.list_persona_versions("chr_cli")[-1]
        repo.close()

    def run_raw(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with patch.dict(os.environ, self.env, clear=False), \
                contextlib.redirect_stdout(out), \
                contextlib.redirect_stderr(err):
            code = cli.main(list(argv))
        return code, out.getvalue(), err.getvalue()

    def run_cli(self, *argv):
        return self.run_raw("persona", *argv)

    def _versions(self):
        repo = SqliteRepository(self.path)
        try:
            return repo.list_persona_versions("chr_cli")
        finally:
            repo.close()

    def test_diff_reports_changed_fields_and_equal_versions(self):
        code, out, err = self.run_cli(
            "diff", "--from", self.v1["id"], "--to", self.v2["id"], "--json")
        self.assertEqual(code, 0, err)
        payload = json.loads(out)
        self.assertEqual((payload["from"], payload["to"]),
                         (self.v1["id"], self.v2["id"]))
        changes = {item["field"]: item for item in payload["changes"]}
        self.assertEqual(changes["description"],
                         {"field": "description", "from": "dry", "to": "warm"})
        self.assertEqual(changes["system_prompt"]["to"],
                         "You are Aurelia. V2.")
        code, out, err = self.run_cli(
            "diff", "--from", self.v1["id"], "--to", self.v1["id"], "--json")
        self.assertEqual((code, json.loads(out)["changes"]), (0, []), err)
        code, out, err = self.run_cli(
            "diff", "--from", self.v1["id"], "--to", "pv_missing", "--json")
        self.assertEqual(code, 2)
        self.assertEqual(json.loads(out)["error"]["code"],
                         "persona_version_not_found")

    def test_rollback_appends_a_version_and_emits_audit(self):
        code, out, err = self.run_cli(
            "rollback", "--character", "chr_cli", "--to", self.v1["id"],
            "--actor", "cli-operator", "--notes", "hotfix", "--json")
        self.assertEqual(code, 0, err)
        payload = json.loads(out)
        rolled = payload["version"]
        self.assertNotEqual(rolled["id"], self.v1["id"])
        self.assertEqual(rolled["spec"], self.v1["spec"])
        self.assertEqual(rolled["semver"], "1.0.2")
        self.assertEqual(rolled["created_by"], "cli-operator")
        self.assertEqual(rolled["notes"], "rollback:" + self.v1["id"] + ":hotfix")
        self.assertEqual(payload["previous_persona_version_id"], self.v2["id"])
        self.assertTrue(payload["decision_id"].startswith("dec_"))
        versions = self._versions()
        self.assertEqual(len(versions), 3)
        self.assertEqual(self._versions()[0]["spec"], self.v1["spec"])
        self.assertEqual(self._versions()[1]["spec"], self.v2["spec"])
        code, out, err = self.run_cli(
            "diff", "--from", self.v1["id"], "--to", rolled["id"], "--json")
        self.assertEqual((code, json.loads(out)["changes"]), (0, []), err)
        code, out, err = self.run_raw(
            "audit", "decisions", "--action", "persona_rollback", "--json")
        self.assertEqual(code, 0, err)
        records = json.loads(out)
        self.assertEqual(len(records), 1)
        record = records[0]
        self.assertEqual((record["actor"], record["subject"], record["outcome"]),
                         ("cli-operator", "chr_cli", "rolled_back"))
        self.assertEqual(record["tenant_id"], "t1")
        self.assertEqual(record["decision_id"], payload["decision_id"])
        self.assertTrue(record["inputs_hash"])

    def test_rollback_refuses_missing_foreign_and_wrong_tenant(self):
        code, out, err = self.run_cli(
            "rollback", "--character", "chr_cli", "--to", "pv_missing")
        self.assertEqual(code, 2)
        self.assertIn("persona version not found", err)
        repo = SqliteRepository(self.path)
        try:
            foreign = repo.save_persona_version(
                character_id="chr_other", spec={"name": "Marek"})
        finally:
            repo.close()
        code, out, err = self.run_cli(
            "rollback", "--character", "chr_cli", "--to", foreign["id"])
        self.assertEqual(code, 2)
        self.assertIn("persona version not found", err)
        code, out, err = self.run_cli(
            "rollback", "--character", "chr_cli", "--to", self.v1["id"],
            "--tenant", "other-tenant", "--json")
        self.assertEqual(code, 2)
        self.assertEqual(json.loads(out)["error"]["code"], "character_not_found")
        self.assertEqual(json.loads(out)["error"]["message"],
                         "character not found")
        with patch.dict(os.environ, {"LARES_TENANT_ID": "other-tenant"}):
            code, out, err = self.run_cli(
                "rollback", "--character", "chr_cli", "--to", self.v1["id"],
                "--json")
        self.assertEqual(code, 2)
        self.assertEqual(json.loads(out)["error"]["code"], "character_not_found")
        self.assertEqual(len(self._versions()), 2)
        code, out, err = self.run_cli(
            "rollback", "--character", "chr_cli", "--to", self.v1["id"],
            "--tenant", "t1")
        self.assertEqual(code, 0, err)
        self.assertIn("rolled back chr_cli:", out)
        self.assertEqual(len(self._versions()), 3)
        code, out, err = self.run_raw(
            "audit", "decisions", "--action", "persona_rollback", "--json")
        self.assertEqual(code, 0, err)
        self.assertEqual([record["tenant_id"] for record in json.loads(out)],
                         ["t1"])


if __name__ == "__main__":
    unittest.main()
