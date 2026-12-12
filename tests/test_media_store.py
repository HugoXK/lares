"""P43 (#46): the media asset store contract on all three adapters."""

import os
import sqlite3
import tempfile
import unittest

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


def review(**overrides):
    row = {
        "id": "review-1",
        "tenant_id": "default",
        "asset_id": "asset-1",
        "queue": "media",
        "state": "approved",
        "reviewer": "moderator-1",
        "decision": "approved",
        "note": "looks fine",
        "decision_id": "decision-1",
        "created_at": 30.0,
        "decided_at": 30.0,
    }
    row.update(overrides)
    return row


class MediaStoreContract:
    def make(self):
        raise NotImplementedError

    def setUp(self):
        self.repo = self.make()
        self.addCleanup(self.repo.close)

    def test_round_trip_keeps_bytes_labels_and_tenant_scope(self):
        self.repo.save_media_asset(asset())
        row = self.repo.get_media_asset("asset-1", tenant_id="default")
        self.assertEqual(row["content"], b"pretend-jpeg-bytes")
        self.assertEqual(row["scan_labels"], ["unknown"])
        self.assertEqual((row["state"], row["decision"]), ("quarantined", "unknown"))
        self.assertIsNone(self.repo.get_media_asset("asset-1", tenant_id="other"))
        self.assertIsNone(self.repo.find_media_asset("other", "a" * 64))
        self.assertEqual(self.repo.find_media_asset("default", "a" * 64)["id"], "asset-1")
        self.assertIsNone(self.repo.find_media_asset("default", "b" * 64))

    def test_re_saving_updates_the_decision_and_a_digest_is_per_tenant(self):
        self.repo.save_media_asset(asset())
        self.repo.save_media_asset(
            asset(state="approved", decision="approved", decided_at=20.0)
        )
        row = self.repo.get_media_asset("asset-1")
        self.assertEqual((row["state"], row["decision"]), ("approved", "approved"))
        with self.assertRaises(Exception):
            self.repo.save_media_asset(asset(id="asset-2"))
        self.repo.save_media_asset(asset(id="asset-3", tenant_id="other"))

    def test_review_chain_is_append_only_and_tenant_scoped(self):
        self.repo.save_media_asset(asset())
        self.repo.save_media_review(review())
        self.repo.save_media_review(
            review(id="review-2", state="rejected", decision="rejected", created_at=40.0)
        )
        self.repo.save_media_review(review(id="review-3", tenant_id="other"))
        chain = self.repo.list_media_reviews("default", asset_id="asset-1")
        self.assertEqual([row["id"] for row in chain], ["review-2", "review-1"])
        self.assertEqual(
            [row["id"] for row in self.repo.list_media_reviews("default", queue="media")],
            ["review-2", "review-1"],
        )
        self.assertEqual(
            [row["id"] for row in self.repo.list_media_reviews("default", state="approved")],
            ["review-1"],
        )
        self.assertEqual(self.repo.list_media_reviews("other")[0]["id"], "review-3")
        self.assertIsNone(self.repo.get_media_review("review-1", tenant_id="other"))
        self.assertIsNone(self.repo.get_media_review("missing"))

    def test_a_review_is_immutable_evidence_except_for_resolution_fields(self):
        self.repo.save_media_review(review())
        self.repo.save_media_review(
            review(state="rejected", decision="rejected", note="second look")
        )
        row = self.repo.get_media_review("review-1")
        self.assertEqual((row["state"], row["decision"]), ("rejected", "rejected"))
        self.assertEqual(row["reviewer"], "moderator-1")

    def test_erase_removes_reviews_for_the_uploaders_assets(self):
        self.repo.save_media_asset(asset())
        self.repo.save_media_asset(asset(id="asset-2", user_id="u-2", sha256="b" * 64))
        self.repo.save_media_review(review())
        self.repo.save_media_review(review(id="review-2", asset_id="asset-2"))
        erased = self.repo.hard_delete_user_data("u-1")
        self.assertEqual(erased["media_reviews"], 1)
        self.assertIsNone(self.repo.get_media_review("review-1"))
        self.assertEqual(self.repo.get_media_review("review-2")["asset_id"], "asset-2")

    def test_erase_removes_only_the_uploaders_assets(self):
        self.repo.save_media_asset(asset())
        self.repo.save_media_asset(
            asset(id="asset-2", user_id="u-2", sha256="b" * 64)
        )
        erased = self.repo.hard_delete_user_data("u-1")
        self.assertEqual(erased["media_assets"], 1)
        self.assertIsNone(self.repo.get_media_asset("asset-1"))
        self.assertEqual(self.repo.get_media_asset("asset-2")["user_id"], "u-2")


class InMemoryMediaStoreTests(MediaStoreContract, unittest.TestCase):
    def make(self):
        return InMemoryRepository()


class SqliteMediaStoreTests(MediaStoreContract, unittest.TestCase):
    def make(self):
        return SqliteRepository(":memory:")

    def test_the_review_table_has_the_decision_columns(self):
        columns = {
            row["name"]
            for row in self.repo._connection.execute("PRAGMA table_info(media_reviews)")
        }
        self.assertLessEqual(
            {
                "tenant_id", "asset_id", "queue", "state", "reviewer",
                "decision", "note", "decision_id", "created_at", "decided_at",
            },
            columns,
        )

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

    def test_a_v25_database_gains_the_media_tables_in_place(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "lares.db")
            SqliteRepository(path).close()
            connection = sqlite3.connect(path)
            connection.execute("DROP TABLE media_reviews")
            connection.execute("DROP TABLE media_assets")
            connection.execute("DELETE FROM schema_migrations WHERE version >= 26")
            connection.commit()
            connection.close()
            repo = SqliteRepository(path)
            self.addCleanup(repo.close)
            self.assertEqual(repo.schema_version(), 27)
            repo.save_media_asset(asset())
            repo.save_media_review(review())
            self.assertEqual(repo.get_media_asset("asset-1")["mime"], "image/jpeg")
            self.assertEqual(repo.get_media_review("review-1")["queue"], "media")


@unittest.skipUnless(DSN, "requires LARES_TEST_POSTGRES_DSN")
class PostgresMediaStoreTests(MediaStoreContract, unittest.TestCase):
    def make(self):
        from lares.postgres import PostgresRepository

        return PostgresRepository(DSN)


if __name__ == "__main__":
    unittest.main()
