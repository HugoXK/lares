"""P43 (#46): the media asset store contract on all three adapters."""

import os
import sqlite3
import tempfile
import unittest

from lares.migrations import SCHEMA_VERSION
from lares.repository import InMemoryRepository, SqliteRepository

DSN = os.environ.get("LARES_TEST_POSTGRES_DSN")


def asset(**overrides):
    data = b"pretend-jpeg-bytes"
    row = {
        "id": "asset-1",
        "tenant_id": "default",
        "user_id": "u-1",
        "sha256": "a" * 64,
        "mime": "image/jpeg",
        "size": len(data),
        "state": "quarantined",
        "scan_labels": ["unknown"],
        "decision": "unknown",
        "decision_reason": "no scanner",
        "content": data,
        "created_at": 10.0,
        "decided_at": None,
        "retention_until": 10.0 + 30 * 86400,
    }
    row.update(overrides)
    return row


class MediaStoreContract:
    def make(self):
        raise NotImplementedError

    def setUp(self):
        self.repo = self.make()
        self.addCleanup(self.repo.close)
        # Postgres keeps rows between tests and between runs of this file, so
        # each test owns its tenant, users and ids instead of assuming an empty
        # store; the assertions below stay absolute.
        scope = self.id().rsplit(".", 1)[-1]
        self.tenant = "t-" + scope
        self.other_tenant = "t-" + scope + "-other"
        self.user = "u-" + scope
        self.other_user = "u-" + scope + "-other"
        self.asset_id = "a-" + scope

    def build(self, **overrides):
        defaults = {
            "id": self.asset_id,
            "tenant_id": self.tenant,
            "user_id": self.user,
        }
        defaults.update(overrides)
        return asset(**defaults)

    def test_round_trip_keeps_bytes_labels_and_tenant_scope(self):
        self.repo.save_media_asset(self.build())
        row = self.repo.get_media_asset(self.asset_id, tenant_id=self.tenant)
        self.assertEqual(row["content"], b"pretend-jpeg-bytes")
        self.assertEqual(row["scan_labels"], ["unknown"])
        self.assertEqual((row["state"], row["decision"]), ("quarantined", "unknown"))
        self.assertIsNone(self.repo.get_media_asset(self.asset_id, tenant_id=self.other_tenant))
        self.assertIsNone(self.repo.find_media_asset(self.other_tenant, "a" * 64))
        self.assertEqual(
            self.repo.find_media_asset(self.tenant, "a" * 64)["id"], self.asset_id
        )
        self.assertIsNone(self.repo.find_media_asset(self.tenant, "b" * 64))

    def test_re_saving_updates_the_decision_and_a_digest_is_per_tenant(self):
        self.repo.save_media_asset(self.build())
        self.repo.save_media_asset(
            self.build(state="approved", decision="approved", decided_at=20.0)
        )
        row = self.repo.get_media_asset(self.asset_id)
        self.assertEqual((row["state"], row["decision"]), ("approved", "approved"))
        with self.assertRaises(ValueError):
            self.repo.save_media_asset(self.build(id=self.asset_id + "-2"))
        self.repo.save_media_asset(
            self.build(id=self.asset_id + "-3", tenant_id=self.other_tenant)
        )

    def test_a_cross_tenant_id_reuse_is_refused_and_leaves_the_row_alone(self):
        # The digest is unique per tenant, the id is unique per store: re-using
        # another tenant's id must not move their bytes or their scan evidence.
        self.repo.save_media_asset(self.build())
        with self.assertRaises(ValueError):
            self.repo.save_media_asset(
                self.build(
                    tenant_id=self.other_tenant,
                    sha256="c" * 64,
                    state="approved",
                    decision="approved",
                    decided_at=99.0,
                )
            )
        kept = self.repo.get_media_asset(self.asset_id)
        self.assertEqual(kept["tenant_id"], self.tenant)
        self.assertEqual(kept["state"], "quarantined")
        self.assertIsNone(self.repo.find_media_asset(self.other_tenant, "c" * 64))

    def test_erase_removes_only_the_uploaders_assets(self):
        self.repo.save_media_asset(self.build())
        self.repo.save_media_asset(
            self.build(id=self.asset_id + "-2", user_id=self.other_user, sha256="b" * 64)
        )
        erased = self.repo.hard_delete_user_data(self.user)
        self.assertEqual(erased["media_assets"], 1)
        self.assertIsNone(self.repo.get_media_asset(self.asset_id))
        self.assertEqual(
            self.repo.get_media_asset(self.asset_id + "-2")["user_id"], self.other_user
        )


class InMemoryMediaStoreTests(MediaStoreContract, unittest.TestCase):
    def make(self):
        return InMemoryRepository()


class SqliteMediaStoreTests(MediaStoreContract, unittest.TestCase):
    def make(self):
        return SqliteRepository(":memory:")

    def test_a_non_uniqueness_constraint_failure_keeps_the_driver_error(self):
        # Only UNIQUE means "this digest is taken": a NOT NULL failure is a
        # caller bug about another column, and reporting it as a digest
        # conflict is what the shared helper in lares/store.py exists to avoid.
        self.repo.save_media_asset(asset())
        with self.assertRaises(sqlite3.IntegrityError):
            self.repo.save_media_asset(asset(id="asset-2", sha256="b" * 64, mime=None))

    def test_the_asset_table_has_the_quarantine_columns(self):
        columns = {
            row["name"]
            for row in self.repo._connection.execute("PRAGMA table_info(media_assets)")
        }
        self.assertLessEqual(
            {
                "tenant_id", "user_id", "sha256", "mime", "size", "state",
                "scan_labels", "decision", "decision_reason", "content",
                "created_at", "decided_at", "retention_until",
            },
            columns,
        )

    def test_the_previous_schema_gains_the_table_in_place(self):
        # v26 went to the delivery ledger on main while this slice waited, so
        # the store is the newest step; replay it onto a database that has the
        # rest of the ladder and the table must come back.
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "lares.db")
            SqliteRepository(path).close()
            connection = sqlite3.connect(path)
            connection.execute("DROP TABLE media_assets")
            connection.execute(
                "DELETE FROM schema_migrations WHERE version = ?",
                (SCHEMA_VERSION,),
            )
            connection.commit()
            connection.close()
            repo = SqliteRepository(path)
            self.addCleanup(repo.close)
            self.assertEqual(repo.schema_version(), SCHEMA_VERSION)
            repo.save_media_asset(asset())
            self.assertEqual(repo.get_media_asset("asset-1")["mime"], "image/jpeg")


@unittest.skipUnless(DSN, "requires LARES_TEST_POSTGRES_DSN")
class PostgresMediaStoreTests(MediaStoreContract, unittest.TestCase):
    def make(self):
        from lares.postgres import PostgresRepository

        return PostgresRepository(DSN)


if __name__ == "__main__":
    unittest.main()
