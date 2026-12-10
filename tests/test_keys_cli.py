"""#49: `lares keys check` and `lares keys shred`."""

import base64
import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest import mock

from lares.cli import main
from lares.keyring import KEY_BYTES, Keyring
from lares.repository import InMemoryRepository, SqliteRepository
from lares.tenant_keys import keys_report


def write_key(directory, tenant, *, key_id="kid-1", mode=0o600):
    key = os.urandom(KEY_BYTES)
    path = os.path.join(directory, tenant + ".key")
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(
            {
                "key_id": key_id,
                "key": base64.b64encode(key).decode("ascii"),
                "created_at": 1.0,
            },
            handle,
        )
    os.chmod(path, mode)
    return path


class KeyCheckReportTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = tmp.name
        os.chmod(self.dir, 0o700)

    def test_a_data_tenant_without_a_key_is_reported_missing(self):
        repo = InMemoryRepository()
        repo.save_character(
            {
                "id": "lar_1",
                "name": "Aurelia",
                "card": {},
                "created_at": 1.0,
                "tenant_id": "t1",
            }
        )
        report = keys_report(Keyring(self.dir), repo)
        self.assertEqual(report["data_tenants"], ["t1"])
        self.assertEqual(report["missing_keys"], ["t1"])
        self.assertEqual(len(report["problems"]), 1)

    def test_a_clean_key_directory_has_no_problems(self):
        write_key(self.dir, "t1")
        report = keys_report(Keyring(self.dir), None)
        self.assertEqual(report["problems"], [])
        self.assertEqual(report["tenants"][0]["key_id"], "kid-1")

    def test_a_group_readable_key_and_a_staged_shred_are_problems(self):
        write_key(self.dir, "bad", mode=0o644)
        write_key(self.dir, "t1")
        with open(os.path.join(self.dir, "t1.key.shredding"), "w") as handle:
            handle.write("staged")
        report = keys_report(Keyring(self.dir), None)
        self.assertEqual(report["staged"], ["t1"])
        self.assertEqual(len(report["problems"]), 2)


class KeyCliTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = tmp.name
        os.chmod(self.dir, 0o700)
        self.db = os.path.join(self.dir, "lares.db")
        self.env = {
            "LARES_DATABASE_URL": "sqlite:///" + self.db,
            "LARES_KEY_DIR": self.dir,
        }

    def run_cli(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.dict(os.environ, self.env, clear=False):
            with redirect_stdout(out), redirect_stderr(err):
                code = main(argv)
        return code, out.getvalue(), err.getvalue()

    def test_check_exits_zero_on_a_clean_directory(self):
        write_key(self.dir, "t1")
        code, out, _ = self.run_cli(["keys", "check", "--no-database"])
        self.assertEqual(code, 0)
        self.assertIn("ok tenant=t1 key_id=kid-1", out)

    def test_check_exits_one_for_a_bad_mode(self):
        write_key(self.dir, "t1", mode=0o644)
        code, out, _ = self.run_cli(["keys", "check", "--no-database"])
        self.assertEqual(code, 1)
        self.assertIn("bad tenant=t1", out)

    def test_check_accepts_an_empty_database(self):
        write_key(self.dir, "t1")
        code, out, _ = self.run_cli(["keys", "check"])
        self.assertEqual(code, 0)
        self.assertIn("key dir:", out)

    def test_check_exits_one_when_a_data_tenant_has_no_key(self):
        write_key(self.dir, "t1")
        repo = SqliteRepository(self.db)
        try:
            repo.save_character(
                {
                    "id": "lar_t2",
                    "name": "Another",
                    "card": {},
                    "created_at": 1.0,
                    "tenant_id": "t2",
                }
            )
        finally:
            repo.close()
        code, out, _ = self.run_cli(["keys", "check"])
        self.assertEqual(code, 1)
        self.assertIn("missing tenant=t2", out)

    def test_shred_requires_the_tenant_id_twice(self):
        path = write_key(self.dir, "t1")
        code, _, err = self.run_cli(
            ["keys", "shred", "--tenant", "t1", "--confirm", "t2"]
        )
        self.assertEqual(code, 2)
        self.assertIn("repeat the tenant id", err)
        self.assertTrue(os.path.exists(path))

    def test_shred_deletes_the_key_and_writes_the_event(self):
        path = write_key(self.dir, "t1", key_id="kid-7")
        code, out, _ = self.run_cli(
            ["keys", "shred", "--tenant", "t1", "--confirm", "t1"]
        )
        self.assertEqual(code, 0)
        self.assertIn("key_id=kid-7", out)
        self.assertFalse(os.path.exists(path))
        repo = SqliteRepository(self.db)
        try:
            events = repo.list_events(event_type="tenant.key_shredded")
        finally:
            repo.close()
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["payload"]["key_id"], "kid-7")


if __name__ == "__main__":
    unittest.main(verbosity=2)
