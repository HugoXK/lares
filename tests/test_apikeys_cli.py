"""P05a-3 (#7): ``lares keys`` mints, lists, rotates and revokes API keys.

The plaintext secret is delivered exactly once, by ``create``/``rotate``, and
only into the ``--key-file`` (mode 0600). Nothing may echo it on stdout or
stderr: those print the prefix, the timestamps and a digest fingerprint, and a
full string scan of every output must not find a 43-character secret.
"""

import contextlib
import hashlib
import io
import json
import os
import re
import tempfile
import unittest
from unittest import mock

from lares import apikeys, cli
from lares.errors import Unauthorized
from lares.repository import SqliteRepository

#: The secret part of ``lares_<12 hex>_<43 chars>``; scanning for a bare run of
#: 43 key alphabet characters is what catches a leaked secret in any format.
SECRET_RE = re.compile(r"[A-Za-z0-9_-]{43}")


class KeysCliTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = tmp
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

    def events(self):
        repository = SqliteRepository(self.path, apply_migrations=False)
        try:
            return [
                dict(row)
                for row in repository._fetchall(
                    "SELECT type, payload FROM events "
                    "WHERE type LIKE 'api_key.%' ORDER BY rowid"
                )
            ]
        finally:
            repository.close()

    def key_file(self, name="key.txt"):
        return os.path.join(self.tmp.name, name)

    def read_key(self, path):
        with open(path, "r", encoding="ascii") as handle:
            return handle.read().strip()

    def create(self, scopes="memory:read", name="created.txt"):
        path = self.key_file(name)
        code, out, err = self.run_cli(
            "create", "--scopes", scopes, "--key-file", path
        )
        self.assertEqual(code, 0, err)
        return self.read_key(path)

    def rotate(self, prefix, *extra, name="rotated.txt"):
        path = self.key_file(name)
        code, out, err = self.run_cli(
            "rotate", "--prefix", prefix, "--key-file", path, *extra
        )
        return path, code, out, err

    def test_create_writes_the_whole_key_once_and_stores_only_the_hash(self):
        path = self.key_file()
        code, out, err = self.run_cli(
            "create", "--scopes", "memory:read", "--key-file", path
        )
        self.assertEqual(code, 0, err)
        token = self.read_key(path)
        prefix, secret = apikeys.parse_key(token)
        self.assertNotIn(secret, "".join(str(row) for row in self.rows()))
        self.assertNotIn(secret, out + err)
        self.assertNotIn(SECRET_RE.search(token).group(0), out + err)
        (row,) = self.rows()
        self.assertEqual(row["key_prefix"], prefix)
        self.assertIsNone(row["revoked_at"])
        self.assertEqual(json.loads(row["scopes_json"]), ["memory:read"])
        if os.name != "nt":
            self.assertEqual(os.stat(path).st_mode & 0o777, 0o600)

    def test_create_prints_a_fingerprint_but_not_the_secret(self):
        path = self.key_file()
        code, out, err = self.run_cli(
            "create", "--scopes", "memory:read", "--key-file", path, "--json"
        )
        self.assertEqual(code, 0, err)
        token = self.read_key(path)
        _, secret = apikeys.parse_key(token)
        payload = json.loads(out)
        self.assertNotIn("key", payload)
        self.assertEqual(payload["key_file"], path)
        self.assertEqual(
            payload["fingerprint"],
            hashlib.sha256(token.encode("utf-8")).hexdigest()[:12],
        )
        self.assertNotIn(secret, out + err)

    def test_create_without_a_key_file_refuses_before_writing(self):
        code, out, err = self.run_cli("create", "--scopes", "memory:read")
        self.assertEqual((code, out), (2, ""))
        self.assertIn("--key-file", err)
        # The refusal happens before a repository is opened, so a forgotten
        # delivery path cannot create (or migrate) a database as a side effect.
        self.assertFalse(os.path.exists(self.path))

    def test_create_refuses_to_overwrite_an_existing_key_file(self):
        path = self.key_file("existing.txt")
        with open(path, "w", encoding="ascii") as handle:
            handle.write("keep me\n")
        code, out, err = self.run_cli(
            "create", "--scopes", "memory:read", "--key-file", path
        )
        self.assertEqual((code, out), (2, ""))
        self.assertIn("already exists", err)
        self.assertEqual(self.read_key(path), "keep me")
        self.assertFalse(os.path.exists(self.path))

    def test_create_without_a_scope_is_an_error(self):
        code, out, err = self.run_cli("create")
        self.assertEqual((code, out), (2, ""))
        self.assertIn("scope", err)
        # The refusal happens before a repository is opened, so a typo cannot
        # create (or migrate) a database as a side effect.
        self.assertFalse(os.path.exists(self.path))

    def test_list_shows_the_five_fields_and_never_the_secret(self):
        token = self.create()
        prefix, secret = apikeys.parse_key(token)
        code, out, err = self.run_cli("list")
        self.assertEqual(code, 0, err)
        for field in (
            "prefix",
            "created_at",
            "revoked_at",
            "last_used_at",
            "expires_at",
        ):
            self.assertIn(field, out)
        self.assertIn(prefix, out)
        self.assertNotIn(secret, out)
        self.assertNotIn(SECRET_RE.search(token).group(0), out)

    def test_rotate_revokes_the_old_key_and_returns_a_new_one(self):
        old = self.create("memory:read,chat:read")
        old_prefix, _ = apikeys.parse_key(old)
        path, code, out, err = self.rotate(old_prefix)
        self.assertEqual(code, 0, err)
        new = self.read_key(path)
        self.assertNotEqual(new, old)
        self.assertNotIn(apikeys.parse_key(new)[1], out + err)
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
                self.rotate(old_prefix)
        (row,) = self.rows()
        self.assertEqual(row["key_prefix"], old_prefix)
        self.assertIsNone(row["revoked_at"])
        self.assertFalse(os.path.exists(self.key_file("rotated.txt")))

    def test_rotate_of_an_unknown_prefix_fails_without_writing(self):
        path, code, out, err = self.rotate("0" * 12)
        self.assertEqual((code, out), (2, ""))
        self.assertIn("unknown", err)
        self.assertEqual(self.rows(), [])
        self.assertFalse(os.path.exists(path))

    def test_create_with_ttl_stores_an_expiry(self):
        path = self.key_file("ttl.txt")
        code, out, err = self.run_cli(
            "create",
            "--scopes",
            "memory:read",
            "--ttl",
            "120",
            "--json",
            "--key-file",
            path,
        )
        self.assertEqual(code, 0, err)
        payload = json.loads(out)
        (row,) = self.rows()
        self.assertAlmostEqual(row["expires_at"], row["created_at"] + 120.0, places=3)
        self.assertEqual(payload["expires_at"], row["expires_at"])
        prefix, secret = apikeys.parse_key(self.read_key(path))
        self.assertEqual(payload["prefix"], prefix)
        self.assertNotIn(secret, out + err)

    def test_rotate_with_overlap_keeps_the_old_key_until_its_deadline(self):
        old = self.create("memory:read")
        old_prefix, _ = apikeys.parse_key(old)
        path, code, out, err = self.rotate(
            old_prefix, "--overlap", "3600", "--json"
        )
        self.assertEqual(code, 0, err)
        payload = json.loads(out)
        self.assertIn("old_retires_at", payload)
        by_prefix = {row["key_prefix"]: row for row in self.rows()}
        old_row = by_prefix[old_prefix]
        self.assertIsNone(old_row["revoked_at"])
        self.assertAlmostEqual(
            old_row["expires_at"], payload["old_retires_at"], places=3
        )
        self.assertGreater(old_row["expires_at"], old_row["created_at"])
        # The replacement is usable immediately; the predecessor until its
        # deadline and not one second after it.
        new_token = self.read_key(path)
        self.assertNotIn(apikeys.parse_key(new_token)[1], out + err)
        new_prefix, _ = apikeys.parse_key(new_token)
        self.assertIsNone(by_prefix[new_prefix]["expires_at"])
        from lares.store import lookup_by_prefix

        repository = SqliteRepository(self.path, apply_migrations=False)
        self.addCleanup(repository.close)
        found = lookup_by_prefix(
            repository, tenant_id="default", key_prefix=old_prefix
        )
        self.assertEqual(
            apikeys.principal_for(found, now=old_row["expires_at"] - 1)["key_id"],
            old_row["id"],
        )
        with self.assertRaises(Unauthorized) as caught:
            apikeys.principal_for(found, now=old_row["expires_at"] + 1)
        self.assertEqual(caught.exception.code, "key_expired")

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

    def test_lifecycle_events_never_carry_the_secret(self):
        old = self.create()
        old_prefix, old_secret = apikeys.parse_key(old)
        self.assertEqual(
            [event["type"] for event in self.events()], ["api_key.created"]
        )
        self.assertIn(old_prefix, self.events()[0]["payload"])

        path, code, out, err = self.rotate(old_prefix)
        self.assertEqual(code, 0, err)
        new_prefix, new_secret = apikeys.parse_key(self.read_key(path))
        code, out, err = self.run_cli("revoke", "--prefix", new_prefix)
        self.assertEqual(code, 0, err)

        events = self.events()
        self.assertEqual(
            [event["type"] for event in events],
            ["api_key.created", "api_key.rotated", "api_key.revoked"],
        )
        dumped = json.dumps(events)
        for secret in (old_secret, new_secret):
            self.assertNotIn(secret, dumped)
        # A second revoke is a no-op and must not write a second event.
        self.run_cli("revoke", "--prefix", new_prefix)
        self.assertEqual(len(self.events()), 3)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
