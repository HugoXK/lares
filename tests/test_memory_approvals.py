"""P52 (#55) slice 1: a pending tool decision is a durable row, not a promise.

The table is the contract the later slices build on: an approval is written
before anybody is asked, its payload is bounded and opaque, and only a pending
row that has not expired can resolve — a second decision or a late one returns
``None`` instead of rewriting history. The store methods are exercised against
both local adapters here; Postgres runs the same file when a DSN is set.
"""

import os
import unittest

from lares.errors import BadRequest
from lares.repository import (
    MAX_APPROVAL_PAYLOAD_BYTES,
    InMemoryRepository,
    SqliteRepository,
)

DSN = os.getenv("LARES_TEST_POSTGRES_DSN")


def record(**overrides):
    value = {
        "id": "appr-1",
        "tenant_id": "default",
        "user_id": "u1",
        "character_id": "chr-1",
        "tool": "write",
        "payload": {"text": "I prefer tea."},
        "created_at": 10.0,
        "expires_at": 100.0,
    }
    value.update(overrides)
    return value


class ApprovalStoreTests:
    """Shared contract; mixin so every adapter runs the same assertions."""

    def make_repo(self):  # pragma: no cover - overridden
        raise NotImplementedError

    def setUp(self):
        self.repo = self.make_repo()
        self.addCleanup(self.repo.close)

    def test_a_row_round_trips_and_create_cannot_forge_a_decision(self):
        saved = self.repo.save_memory_approval(record(status="approved"))
        self.assertEqual(saved["status"], "pending")
        self.assertIsNone(saved["resolved_at"])
        fetched = self.repo.get_memory_approval("appr-1", tenant_id="default")
        self.assertEqual(fetched["payload"], {"text": "I prefer tea."})
        again = self.repo.save_memory_approval(record(payload={"text": "other"}))
        self.assertEqual(again["payload"], {"text": "I prefer tea."})
        self.assertIsNone(self.repo.get_memory_approval("appr-1", tenant_id="t2"))
        self.assertIsNone(self.repo.get_memory_approval("missing"))

    def test_list_filters_and_orders(self):
        self.repo.save_memory_approval(record(id="b", created_at=20.0))
        self.repo.save_memory_approval(record(id="a", created_at=10.0))
        self.repo.save_memory_approval(record(id="c", user_id="u2", created_at=30.0))
        rows = self.repo.list_memory_approvals(tenant_id="default", user_id="u1")
        self.assertEqual([row["id"] for row in rows], ["a", "b"])
        self.assertEqual(len(self.repo.list_memory_approvals(status="pending")), 3)
        self.assertEqual(
            self.repo.list_memory_approvals(user_id="u1", limit=1)[0]["id"], "a"
        )
        self.assertEqual(
            self.repo.list_memory_approvals(character_id="chr-1", limit=0), []
        )

    def test_bad_records_are_refused(self):
        cases = (
            ("tool", "delete"),
            ("payload", {"text": "x" * (MAX_APPROVAL_PAYLOAD_BYTES + 1)}),
            ("expires_at", 5.0),
        )
        for field, value in cases:
            with self.subTest(field=field), self.assertRaises(BadRequest):
                self.repo.save_memory_approval(record(**{field: value}))

    def test_a_subject_erase_removes_only_its_rows(self):
        self.repo.save_memory_approval(record())
        self.repo.save_memory_approval(record(id="keep", user_id="u2"))
        erased = self.repo.hard_delete_user_data("u1")
        self.assertEqual(erased["approvals"], 1)
        self.assertIsNone(self.repo.get_memory_approval("appr-1"))
        self.assertIsNotNone(self.repo.get_memory_approval("keep"))


class InMemoryApprovalTests(ApprovalStoreTests, unittest.TestCase):
    def make_repo(self):
        return InMemoryRepository()


class SqliteApprovalTests(ApprovalStoreTests, unittest.TestCase):
    def make_repo(self):
        return SqliteRepository(":memory:")


@unittest.skipUnless(DSN, "set LARES_TEST_POSTGRES_DSN to run Postgres tests")
class PostgresApprovalTests(ApprovalStoreTests, unittest.TestCase):
    def make_repo(self):
        from lares.postgres import PostgresRepository

        repo = PostgresRepository(DSN)
        repo._execute("DELETE FROM memory_approvals")
        return repo
