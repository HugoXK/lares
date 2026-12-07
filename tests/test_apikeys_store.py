"""P05a-2 (#7): ``api_keys`` persists through v13 and its store accessors.

The key material core (#280) already mints ``lares_<prefix>_<secret>`` and
verifies it, but nothing outlives the process. This module pins the v13 table,
the four tenant-scoped accessors in ``lares/store.py``, and the two invariants
the auth path depends on: a revoked row is invisible to a fresh connection, and
``last_used_at`` only moves after the secret verified.
"""

import json
import os
import sqlite3
import tempfile
import unittest

from lares import apikeys
from lares.errors import Unauthorized
from lares.repository import SCHEMA_VERSION, SqliteRepository
from lares.store import (
    ApiKeyPrefixConflict,
    create_key_record,
    lookup_by_prefix,
    retire_key,
    revoke_key,
    touch_last_used,
)

COLUMNS = [
    "id",
    "tenant_id",
    "key_prefix",
    "key_hash",
    "scopes_json",
    "created_at",
    "revoked_at",
    "last_used_at",
    "expires_at",
]


def make_record(repository, tenant_id, scopes, *, now=1000.0):
    """Mint a key and persist it; ``(plaintext, stored)`` like ``mint_key``."""

    plaintext, minted = apikeys.mint_key(tenant_id, "ci", scopes, now=now)
    stored = create_key_record(
        repository,
        tenant_id=minted["tenant_id"],
        key_prefix=minted["key_prefix"],
        key_hash=minted["key_hash"],
        scopes=minted["scopes"],
        key_id=minted["id"],
        now=minted["created_at"],
    )
    return plaintext, stored


class ApiKeySchemaTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = os.path.join(self.tmp.name, "lares.db")
        self.repo = SqliteRepository(self.path)
        self.addCleanup(self.repo.close)

    def test_the_migrated_table_has_the_pinned_shape(self):
        self.assertGreaterEqual(SCHEMA_VERSION, 21)
        columns = [
            row["name"]
            for row in self.repo._fetchall("PRAGMA table_info(api_keys)")
        ]
        self.assertEqual(columns, COLUMNS)
        indexes = {
            row["name"]
            for row in self.repo._fetchall("PRAGMA index_list(api_keys)")
        }
        self.assertIn("idx_api_keys_tenant", indexes)
        recorded = {
            int(row["version"]): row["checksum"]
            for row in self.repo._fetchall(
                "SELECT version, checksum FROM schema_migrations"
            )
        }
        self.assertEqual(sorted(recorded), list(range(1, SCHEMA_VERSION + 1)))
        self.assertEqual(len(recorded[13]), 64)
        self.assertEqual(self.repo.schema_version(), SCHEMA_VERSION)

    def test_a_duplicate_prefix_raises_the_adapter_neutral_conflict(self):
        _, first = make_record(self.repo, "acme", ["memory:read"])
        minted = apikeys.mint_key("other", "ci", ["memory:read"], now=1000)[1]
        with self.assertRaises(ApiKeyPrefixConflict) as caught:
            create_key_record(
                self.repo,
                tenant_id="other",
                key_prefix=first["key_prefix"],
                key_hash=minted["key_hash"],
                scopes=minted["scopes"],
                key_id=minted["id"],
            )
        self.assertIsInstance(caught.exception.__cause__, sqlite3.IntegrityError)
        # The driver text names the constraint, sometimes the values; the
        # normalised message names the public prefix and nothing else.
        self.assertIn(first["key_prefix"], str(caught.exception))
        self.assertNotIn("UNIQUE", str(caught.exception))
        self.assertNotIn(first["key_hash"], str(caught.exception))

    def test_a_postgres_unique_violation_is_normalised_without_psycopg(self):
        """Fake the driver shape: ``sqlstate == "23505"`` must be enough."""

        class FakeUniqueViolation(Exception):
            sqlstate = "23505"

        class _Repository:
            def _execute(self, sql, values):
                raise FakeUniqueViolation(
                    'duplicate key value violates unique constraint "api_keys_key_prefix_key"'
                )

        with self.assertRaises(ApiKeyPrefixConflict) as caught:
            create_key_record(
                _Repository(),
                tenant_id="acme",
                key_prefix="0f1e2d3c4b5a",
                key_hash="scrypt$4096$8$1$c2FsdA==$ZGlnZXN0",
                scopes=["memory:read"],
            )
        self.assertIsInstance(caught.exception.__cause__, FakeUniqueViolation)

    def test_drop_then_reapply_rebuilds_the_table(self):
        plaintext, stored = make_record(self.repo, "acme", ["memory:read"])
        self.repo._execute("DROP TABLE api_keys")
        self.repo._execute("DELETE FROM schema_migrations WHERE version >= 13")
        self.repo.close()

        reopened = SqliteRepository(self.path)
        self.addCleanup(reopened.close)
        self.assertEqual(reopened.schema_version(), SCHEMA_VERSION)
        self.assertEqual(
            [row["name"] for row in reopened._fetchall("PRAGMA table_info(api_keys)")],
            COLUMNS,
        )
        # The drop discarded the rows; the re-applied step is usable again.
        self.assertIsNone(
            lookup_by_prefix(
                reopened,
                tenant_id=stored["tenant_id"],
                key_prefix=apikeys.parse_key(plaintext)[0],
            )
        )
        plaintext, stored = make_record(reopened, "acme", ["memory:read"])
        self.assertEqual(
            lookup_by_prefix(
                reopened,
                tenant_id="acme",
                key_prefix=apikeys.parse_key(plaintext)[0],
            )["id"],
            stored["id"],
        )


class ApiKeyStoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = os.path.join(self.tmp.name, "lares.db")
        self.repo = SqliteRepository(self.path)
        self.addCleanup(self.repo.close)

    def _authenticate(self, repository, token, now):
        """The documented caller order: verify first, touch only on success."""

        prefix, secret = apikeys.parse_key(token)
        record = lookup_by_prefix(
            repository, tenant_id="acme", key_prefix=prefix
        )
        if record is None or not apikeys.verify_secret(secret, record["key_hash"]):
            return None
        principal = apikeys.principal_for(record, now=now)
        touch_last_used(
            repository, tenant_id="acme", key_id=record["id"], now=now
        )
        return principal

    def test_create_and_lookup_round_trip_without_the_secret(self):
        plaintext, stored = make_record(self.repo, "acme", ["memory:read"])
        prefix, secret = apikeys.parse_key(plaintext)
        found = lookup_by_prefix(self.repo, tenant_id="acme", key_prefix=prefix)

        self.assertEqual(found["id"], stored["id"])
        self.assertEqual(found["key_prefix"], prefix)
        self.assertEqual(found["scopes"], ["memory:read"])
        self.assertIsNone(found["revoked_at"])
        self.assertIsNone(found["last_used_at"])
        self.assertTrue(apikeys.verify_secret(secret, found["key_hash"]))

        row = self.repo._fetchone("SELECT * FROM api_keys")
        dumped = json.dumps(dict(row))
        self.assertNotIn(secret, dumped)
        self.assertNotIn(plaintext, dumped)

    def test_lookup_and_revoke_are_tenant_scoped(self):
        plaintext, stored = make_record(self.repo, "acme", ["memory:read"])
        prefix = apikeys.parse_key(plaintext)[0]

        self.assertIsNone(
            lookup_by_prefix(self.repo, tenant_id="other", key_prefix=prefix)
        )
        self.assertFalse(
            revoke_key(self.repo, tenant_id="other", key_id=stored["id"])
        )
        self.assertIsNotNone(
            lookup_by_prefix(self.repo, tenant_id="acme", key_prefix=prefix)
        )
        self.assertFalse(
            revoke_key(self.repo, tenant_id="acme", key_id="key_absent")
        )

    def test_lookup_without_a_tenant_cannot_read_another_tenants_row(self):
        """A prefix alone is not a read handle; the tenant predicate is required.

        ``_tenant()`` maps ``None``/``""`` to the shared ``default`` tenant, so
        both calls must miss ``acme``'s row instead of degrading to a
        prefix-only lookup (ADR 0004 section 3).
        """

        plaintext, _stored = make_record(self.repo, "acme", ["memory:read"])
        prefix = apikeys.parse_key(plaintext)[0]

        for tenant in (None, ""):
            with self.subTest(tenant=tenant):
                self.assertIsNone(
                    lookup_by_prefix(self.repo, tenant_id=tenant, key_prefix=prefix)
                )
        self.assertIsNotNone(
            lookup_by_prefix(self.repo, tenant_id="acme", key_prefix=prefix)
        )

    def test_principal_and_audit_event_carry_no_key_material(self):
        """The outward projections return identity, never the verifier digest."""

        plaintext, stored = make_record(self.repo, "acme", ["memory:read"])
        self.assertIn("key_hash", stored)

        principal = apikeys.principal_for(stored, now=1001.0)
        event = apikeys.audit_event("created", stored)

        self.assertNotIn("key_hash", principal)
        self.assertNotIn("key_hash", event["payload"])
        self.assertNotIn(stored["key_hash"], json.dumps(principal))
        self.assertNotIn(stored["key_hash"], json.dumps(event))

    def test_revocation_is_visible_to_a_second_connection(self):
        plaintext, stored = make_record(self.repo, "acme", ["memory:read"])
        self.assertTrue(
            revoke_key(self.repo, tenant_id="acme", key_id=stored["id"], now=2000.0)
        )
        # Same process, new connection: no cache in front of the row.
        self.repo.close()
        reopened = SqliteRepository(self.path)
        self.addCleanup(reopened.close)
        prefix = apikeys.parse_key(plaintext)[0]
        found = lookup_by_prefix(reopened, tenant_id="acme", key_prefix=prefix)

        self.assertEqual(found["revoked_at"], 2000.0)
        with self.assertRaises(Unauthorized) as caught:
            apikeys.principal_for(found, now=2001.0)
        self.assertEqual(caught.exception.code, "key_revoked")
        # A second revoke leaves the original timestamp alone.
        self.assertFalse(
            revoke_key(reopened, tenant_id="acme", key_id=stored["id"], now=3000.0)
        )
        self.assertEqual(
            lookup_by_prefix(
                reopened, tenant_id="acme", key_prefix=prefix
            )["revoked_at"],
            2000.0,
        )

    def test_last_used_moves_only_after_a_successful_verification(self):
        plaintext, stored = make_record(self.repo, "acme", ["memory:read"])
        prefix = apikeys.parse_key(plaintext)[0]
        wrong = plaintext[:-1] + ("A" if plaintext[-1] != "A" else "B")

        self.assertIsNone(self._authenticate(self.repo, wrong, 1234.5))
        self.assertIsNone(
            lookup_by_prefix(
                self.repo, tenant_id="acme", key_prefix=prefix
            )["last_used_at"]
        )

        principal = self._authenticate(self.repo, plaintext, 1234.5)
        self.assertEqual(principal["key_id"], stored["id"])
        self.assertEqual(
            lookup_by_prefix(
                self.repo, tenant_id="acme", key_prefix=prefix
            )["last_used_at"],
            1234.5,
        )

    def test_a_revoked_key_is_not_touched(self):
        plaintext, stored = make_record(self.repo, "acme", ["memory:read"])
        prefix = apikeys.parse_key(plaintext)[0]
        revoke_key(self.repo, tenant_id="acme", key_id=stored["id"], now=2000.0)

        self.assertFalse(
            touch_last_used(self.repo, tenant_id="acme", key_id=stored["id"], now=3000.0)
        )
        self.assertIsNone(
            lookup_by_prefix(
                self.repo, tenant_id="acme", key_prefix=prefix
            )["last_used_at"]
        )

    def test_expiry_is_stored_and_rejects_the_key_after_it(self):
        plaintext, minted = apikeys.mint_key(
            "acme", "ci", ["memory:read"], ttl=500, now=1000.0
        )
        stored = create_key_record(
            self.repo,
            tenant_id="acme",
            key_prefix=minted["key_prefix"],
            key_hash=minted["key_hash"],
            scopes=minted["scopes"],
            now=1000.0,
            expires_at=minted["expires_at"],
        )
        self.assertEqual(stored["expires_at"], 1500.0)
        prefix = apikeys.parse_key(plaintext)[0]
        found = lookup_by_prefix(self.repo, tenant_id="acme", key_prefix=prefix)

        self.assertEqual(
            apikeys.principal_for(found, now=1499.0)["key_id"], stored["id"]
        )
        with self.assertRaises(Unauthorized) as caught:
            apikeys.principal_for(found, now=1501.0)
        self.assertEqual(caught.exception.code, "key_expired")

    def test_retire_key_keeps_the_earlier_deadline_and_never_revives(self):
        _plaintext, stored = make_record(self.repo, "acme", ["memory:read"])
        self.assertTrue(
            retire_key(
                self.repo,
                tenant_id="acme",
                key_id=stored["id"],
                at=2000.0,
            )
        )
        found = lookup_by_prefix(
            self.repo, tenant_id="acme", key_prefix=stored["key_prefix"]
        )
        self.assertEqual(found["expires_at"], 2000.0)
        self.assertIsNone(found["revoked_at"])
        # A later retirement cannot extend the predecessor's life.
        self.assertFalse(
            retire_key(
                self.repo,
                tenant_id="acme",
                key_id=stored["id"],
                at=3000.0,
            )
        )
        found = lookup_by_prefix(
            self.repo, tenant_id="acme", key_prefix=stored["key_prefix"]
        )
        self.assertEqual(found["expires_at"], 2000.0)
        self.assertEqual(
            apikeys.principal_for(found, now=1999.0)["key_id"], stored["id"]
        )
        with self.assertRaises(Unauthorized) as caught:
            apikeys.principal_for(found, now=2001.0)
        self.assertEqual(caught.exception.code, "key_expired")

        # Revocation is final: a later retire must not touch a dead row.
        _other, second = make_record(self.repo, "acme", ["memory:read"])
        revoke_key(self.repo, tenant_id="acme", key_id=second["id"], now=1000.0)
        self.assertFalse(
            retire_key(
                self.repo,
                tenant_id="acme",
                key_id=second["id"],
                at=2000.0,
            )
        )
        self.assertIsNone(
            lookup_by_prefix(
                self.repo, tenant_id="acme", key_prefix=second["key_prefix"]
            )["expires_at"]
        )


if __name__ == "__main__":
    unittest.main()
