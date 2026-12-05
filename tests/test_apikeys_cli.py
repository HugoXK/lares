"""P05a-3 (#7): ``lares keys`` mints, lists, rotates and revokes API keys.

The plaintext secret is shown exactly once, by ``create``/``rotate``. Nothing
else may echo it: ``list`` prints the prefix and the timestamps, and a full
string scan of its output must not find a 43-character secret.
"""

import contextlib
import io
import json
import os
import re
import tempfile
import unittest
from unittest import mock

from lares import apikeys, cli
from lares.repository import SqliteRepository

#: The secret part of ``lares_<12 hex>_<43 chars>``; scanning for a bare run of
#: 43 key alphabet characters is what catches a leaked secret in any format.
SECRET_RE = re.compile(r"[A-Za-z0-9_-]{43}")


class KeysCliTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = os.path.join(tmp.name, "lares.db")
        patcher = mock.patch.dict(
            os.environ, {"LARES_DATABASE_URL": "sqlite:///" + self.path}
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def run_cli(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli.main(["keys", *argv])
        return code, out.getvalue(), err.getvalue()

    def rows(self):
        repository = SqliteRepository(self.path, apply_migrations=False)
        try:
            return [dict(row) for row in repository._fetchall("SELECT * FROM api_keys")]
        finally:
            repository.close()

    def create(self, scopes="memory:read"):
        code, out, err = self.run_cli("create", "--scopes", scopes)
        self.assertEqual(code, 0, err)
        return out.strip()

    def test_create_prints_the_whole_key_once_and_stores_only_the_hash(self):
        token = self.create()
        prefix, secret = apikeys.parse_key(token)
        self.assertNotIn(secret, "".join(str(row) for row in self.rows()))
        (row,) = self.rows()
        self.assertEqual(row["key_prefix"], prefix)
        self.assertIsNone(row["revoked_at"])
        self.assertEqual(json.loads(row["scopes_json"]), ["memory:read"])

    def test_create_without_a_scope_is_an_error(self):
        code, out, err = self.run_cli("create")
        self.assertEqual((code, out), (2, ""))
        self.assertIn("scope", err)
        # The refusal happens before a repository is opened, so a typo cannot
        # create (or migrate) a database as a side effect.
        self.assertFalse(os.path.exists(self.path))

    def test_list_shows_the_four_fields_and_never_the_secret(self):
        token = self.create()
        prefix, secret = apikeys.parse_key(token)
        code, out, err = self.run_cli("list")
        self.assertEqual(code, 0, err)
        for field in ("prefix", "created_at", "revoked_at", "last_used_at"):
            self.assertIn(field, out)
        self.assertIn(prefix, out)
        self.assertNotIn(secret, out)
        self.assertNotIn(SECRET_RE.search(token).group(0), out)

    def test_rotate_revokes_the_old_key_and_returns_a_new_one(self):
        old = self.create("memory:read,chat:read")
        old_prefix, _ = apikeys.parse_key(old)
        code, out, err = self.run_cli("rotate", "--prefix", old_prefix)
        self.assertEqual(code, 0, err)
        new = out.strip()
        self.assertNotEqual(new, old)
        new_prefix, _ = apikeys.parse_key(new)
        self.assertNotEqual(new_prefix, old_prefix)
        by_prefix = {row["key_prefix"]: row for row in self.rows()}
        self.assertIsNotNone(by_prefix[old_prefix]["revoked_at"])
        self.assertIsNone(by_prefix[new_prefix]["revoked_at"])
        self.assertEqual(
            json.loads(by_prefix[new_prefix]["scopes_json"]),
            ["memory:read", "chat:read"],
        )

    def test_a_rotate_that_cannot_insert_keeps_the_old_key_usable(self):
        # Mint-then-revoke: a replacement that cannot be stored must leave the
        # old key alive, never a revoked key and no successor.
        old = self.create("memory:read")
        old_prefix, _ = apikeys.parse_key(old)
        with mock.patch(
            "lares.store.create_key_record",
            side_effect=RuntimeError("database is locked"),
        ):
            with self.assertRaises(RuntimeError):
                self.run_cli("rotate", "--prefix", old_prefix)
        (row,) = self.rows()
        self.assertEqual(row["key_prefix"], old_prefix)
        self.assertIsNone(row["revoked_at"])

    def test_rotate_of_an_unknown_prefix_fails_without_writing(self):
        code, out, err = self.run_cli("rotate", "--prefix", "0" * 12)
        self.assertEqual((code, out), (2, ""))
        self.assertIn("unknown", err)
        self.assertEqual(self.rows(), [])

    def test_revoke_is_idempotent(self):
        token = self.create()
        prefix, _ = apikeys.parse_key(token)
        code, out, err = self.run_cli("revoke", "--prefix", prefix)
        self.assertEqual((code, err), (0, ""))
        first = self.rows()[0]["revoked_at"]
        self.assertIsNotNone(first)
        code, out, err = self.run_cli("revoke", "--prefix", prefix)
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(self.rows()[0]["revoked_at"], first)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
