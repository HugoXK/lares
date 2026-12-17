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

    def build_review(self, **overrides):
        defaults = {
            "id": "r-" + self.id().rsplit(".", 1)[-1],
            "tenant_id": self.tenant,
            "asset_id": self.asset_id,
        }
        defaults.update(overrides)
        return review(**defaults)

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

    def test_the_store_lists_a_tenants_assets_newest_first(self):
        # The review queue reads this with state="quarantined"; with no state it
        # is the tenant's whole inventory, both newest first. Also proves the
        # filter never leaks across tenants.
        self.repo.save_media_asset(self.build(created_at=10.0))
        self.repo.save_media_asset(
            self.build(id=self.asset_id + "-2", sha256="b" * 64, created_at=20.0)
        )
        self.repo.save_media_asset(
            self.build(
                id=self.asset_id + "-3",
                sha256="c" * 64,
                created_at=30.0,
                state="approved",
                decision="approved",
                decided_at=30.0,
            )
        )
        self.assertEqual(
            [row["id"] for row in self.repo.list_media_assets(self.tenant, "quarantined")],
            [self.asset_id + "-2", self.asset_id],
        )
        self.assertEqual(
            [row["id"] for row in self.repo.list_media_assets(self.tenant)],
            [self.asset_id + "-3", self.asset_id + "-2", self.asset_id],
        )
        self.assertEqual(self.repo.list_media_assets(self.other_tenant), [])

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

    def test_a_claim_moves_the_row_once_and_the_loser_gets_none(self):
        # The conditional transition is what makes two interleaved decisions
        # safe: both read a quarantined row, exactly one UPDATE matches it.
        self.repo.save_media_asset(self.build())
        claim = dict(
            from_states=("quarantined", "rejected"),
            to_state="approved",
            decision="approved",
            decision_reason="looks fine",
            decided_at=50.0,
        )
        won = self.repo.claim_media_asset(self.asset_id, self.tenant, **claim)
        self.assertIsNotNone(won)
        self.assertEqual((won["state"], won["decision"]), ("approved", "approved"))
        self.assertEqual(won["decided_at"], 50.0)
        self.assertIsNone(self.repo.claim_media_asset(self.asset_id, self.tenant, **claim))
        self.assertIsNone(
            self.repo.claim_media_asset(self.asset_id, self.other_tenant, **claim)
        )
        self.assertIsNone(
            self.repo.claim_media_asset("asset-missing", self.tenant, **claim)
        )
        kept = self.repo.get_media_asset(self.asset_id, self.tenant)
        self.assertEqual(kept["state"], "approved")
        self.assertEqual(kept["decision_reason"], "looks fine")

    def test_the_review_chain_is_append_only_and_tenant_scoped(self):
        self.repo.save_media_asset(self.build())
        first = self.build_review()
        self.repo.save_media_review(first)
        self.repo.save_media_review(
            self.build_review(id=first["id"] + "-2", state="rejected",
                              decision="rejected", created_at=40.0)
        )
        self.repo.save_media_review(
            self.build_review(id=first["id"] + "-3", tenant_id=self.other_tenant)
        )
        chain = self.repo.list_media_reviews(self.tenant, asset_id=self.asset_id)
        self.assertEqual([row["id"] for row in chain], [first["id"] + "-2", first["id"]])
        self.assertEqual(
            [row["id"] for row in self.repo.list_media_reviews(self.tenant, queue="media")],
            [first["id"] + "-2", first["id"]],
        )
        self.assertEqual(
            [row["id"] for row in self.repo.list_media_reviews(self.tenant, state="approved")],
            [first["id"]],
        )
        self.assertEqual(
            self.repo.list_media_reviews(self.other_tenant)[0]["id"], first["id"] + "-3"
        )
        self.assertIsNone(self.repo.get_media_review(first["id"], tenant_id=self.other_tenant))
        self.assertIsNone(self.repo.get_media_review(first["id"] + "-missing"))

    def test_a_review_is_immutable_evidence_except_for_resolution_fields(self):
        # Re-saving the same decision id records a new outcome (state, decision,
        # note) but never a new reviewer, asset, queue or audit handle: who
        # looked at which evidence, and when it was opened, is part of the
        # evidence. Both adapters share one column whitelist.
        review_id = "r-" + self.id().rsplit(".", 1)[-1]
        self.repo.save_media_review(self.build_review())
        self.repo.save_media_review(
            self.build_review(
                state="rejected",
                decision="rejected",
                note="second look",
                reviewer="moderator-9",
                asset_id=self.asset_id + "-other",
                queue="other",
                created_at=99.0,
                decision_id="decision-9",
                tenant_id=self.other_tenant,
            )
        )
        row = self.repo.get_media_review(review_id, tenant_id=self.tenant)
        self.assertEqual(
            (row["state"], row["decision"], row["note"]),
            ("rejected", "rejected", "second look"),
        )
        self.assertEqual(row["reviewer"], "moderator-1")
        self.assertEqual(row["asset_id"], self.asset_id)
        self.assertEqual(row["queue"], "media")
        self.assertEqual(row["decision_id"], "decision-1")
        self.assertEqual(row["created_at"], 30.0)
        self.assertEqual(row["tenant_id"], self.tenant)
        self.assertIsNone(self.repo.get_media_review(review_id, tenant_id=self.other_tenant))

    def test_a_re_save_without_a_decision_time_keeps_the_recorded_one(self):
        # ``decided_at`` records when the decision was taken; a later save that
        # carries only a note must not erase it. SQL uses COALESCE, the memory
        # adapter keeps the stored value, so both agree on the timestamp.
        self.repo.save_media_review(self.build_review(decided_at=42.0))
        self.repo.save_media_review(
            self.build_review(decided_at=None, note="resolved without a clock")
        )
        row = self.repo.get_media_review("r-" + self.id().rsplit(".", 1)[-1])
        self.assertEqual(row["decided_at"], 42.0)
        self.assertEqual(row["note"], "resolved without a clock")

    def test_erase_removes_reviews_for_the_uploaders_assets(self):
        self.repo.save_media_asset(self.build())
        self.repo.save_media_asset(
            self.build(id=self.asset_id + "-2", user_id=self.other_user, sha256="b" * 64)
        )
        first = self.build_review()
        self.repo.save_media_review(first)
        self.repo.save_media_review(
            self.build_review(id=first["id"] + "-2", asset_id=self.asset_id + "-2")
        )
        erased = self.repo.hard_delete_user_data(self.user)
        self.assertEqual(erased["media_reviews"], 1)
        self.assertIsNone(self.repo.get_media_review(first["id"]))
        self.assertEqual(
            self.repo.get_media_review(first["id"] + "-2")["asset_id"], self.asset_id + "-2"
        )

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

    def test_the_previous_schema_gains_the_media_tables_in_place(self):
        # Both media steps are the newest two on main (v37 store, v38 review
        # chain), so replaying them onto a database that has the rest of the
        # ladder must bring both tables back.
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "lares.db")
            SqliteRepository(path).close()
            connection = sqlite3.connect(path)
            connection.execute("DROP TABLE media_reviews")
            connection.execute("DROP TABLE media_assets")
            connection.execute(
                "DELETE FROM schema_migrations WHERE version >= ?",
                (SCHEMA_VERSION - 1,),
            )
            connection.commit()
            connection.close()
            repo = SqliteRepository(path)
            self.addCleanup(repo.close)
            self.assertEqual(repo.schema_version(), SCHEMA_VERSION)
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
