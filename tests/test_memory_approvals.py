"""P52 (#55): a tool decision is a durable row, and only a pending one resolves.

An approval is written before anybody is asked, its payload is bounded and
opaque, and a second decision or a late one returns ``None`` instead of
rewriting history. The store methods are exercised against both local adapters
here; Postgres runs the same file when a DSN is set.
"""

import os
import unittest

from lares.atrest import AtRest, SealedApprovals
from lares.crypto import CryptoError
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

    def test_a_resolution_is_pending_only_once(self):
        self.repo.save_memory_approval(record())
        first = self.repo.resolve_memory_approval("appr-1", "default", "approved", 20.0)
        self.assertEqual(first["status"], "approved")
        self.assertEqual(first["resolved_at"], 20.0)
        self.assertIsNone(
            self.repo.resolve_memory_approval("appr-1", "default", "denied", 21.0)
        )
        self.assertIsNone(
            self.repo.resolve_memory_approval("appr-1", "t2", "denied", 21.0)
        )
        self.assertIsNone(
            self.repo.resolve_memory_approval("missing", "default", "denied", 21.0)
        )
        self.assertEqual(
            self.repo.get_memory_approval("appr-1")["status"], "approved"
        )

    def test_a_late_resolution_expires_instead_of_succeeding(self):
        self.repo.save_memory_approval(record())
        self.assertIsNone(
            self.repo.resolve_memory_approval("appr-1", "default", "approved", 101.0)
        )
        row = self.repo.get_memory_approval("appr-1")
        self.assertEqual(row["status"], "expired")
        self.assertEqual(row["resolved_at"], 100.0)

    def test_a_decision_after_the_sweep_lapsed_the_row_still_returns_none(self):
        # The sweep can land first; the decision that follows must not rewrite
        # the row it already lapsed, and must not move ``resolved_at``.
        self.repo.save_memory_approval(record())
        self.assertEqual(self.repo.expire_memory_approvals(150.0), 1)
        self.assertEqual(
            self.repo.get_memory_approval("appr-1")["status"], "expired"
        )
        self.assertIsNone(
            self.repo.resolve_memory_approval("appr-1", "default", "approved", 160.0)
        )
        row = self.repo.get_memory_approval("appr-1")
        self.assertEqual(row["status"], "expired")
        self.assertEqual(row["resolved_at"], 100.0)

    def test_a_decision_exactly_at_the_expiry_is_refused(self):
        self.repo.save_memory_approval(record())
        self.assertIsNone(
            self.repo.resolve_memory_approval("appr-1", "default", "approved", 100.0)
        )
        self.assertEqual(
            self.repo.get_memory_approval("appr-1")["status"], "expired"
        )

    def test_expiry_sweeps_only_pending_rows(self):
        self.repo.save_memory_approval(record(id="old", expires_at=50.0))
        self.repo.save_memory_approval(record(id="new", expires_at=500.0))
        self.repo.save_memory_approval(record(id="done", expires_at=50.0))
        self.repo.resolve_memory_approval("done", "default", "denied", 20.0)
        self.assertEqual(self.repo.expire_memory_approvals(60.0), 1)
        self.assertEqual(
            self.repo.get_memory_approval("old")["status"], "expired"
        )
        self.assertEqual(
            self.repo.get_memory_approval("new")["status"], "pending"
        )

    def test_only_a_decision_resolves(self):
        self.repo.save_memory_approval(record())
        with self.assertRaises(BadRequest):
            self.repo.resolve_memory_approval("appr-1", "default", "pending", 20.0)

    def test_a_subject_erase_removes_only_its_rows(self):
        self.repo.save_memory_approval(record())
        self.repo.save_memory_approval(record(id="keep", user_id="u2"))
        erased = self.repo.hard_delete_user_data("u1")
        self.assertEqual(erased["approvals"], 1)
        self.assertIsNone(self.repo.get_memory_approval("appr-1"))
        self.assertIsNotNone(self.repo.get_memory_approval("keep"))


class FakeCipher:
    """Reversible and tenant-bound, like the real adapter for these tests."""

    def seal(self, tenant_id, plaintext):
        return b"F|" + tenant_id.encode("utf-8") + b"|" + bytes(plaintext)

    def open(self, tenant_id, blob):
        prefix = b"F|" + tenant_id.encode("utf-8") + b"|"
        if not bytes(blob).startswith(prefix):
            raise CryptoError("blob belongs to another tenant")
        return bytes(blob)[len(prefix) :]


class SealedApprovalTests(unittest.TestCase):
    """The pending payload holds the PII the write refused, so it is sealed too."""

    def make_repo(self):
        self.inner = SqliteRepository(":memory:")
        self.addCleanup(self.inner.close)
        return SealedApprovals(self.inner, AtRest(FakeCipher()))

    def test_the_raw_row_carries_a_frame_and_no_text(self):
        repo = self.make_repo()
        saved = repo.save_memory_approval(record())
        self.assertEqual(saved["payload"], {"text": "I prefer tea."})
        raw = self.inner._fetchone(
            "SELECT payload_json FROM memory_approvals WHERE id = ?", ("appr-1",)
        )["payload_json"]
        self.assertIn("LAR1:", raw)
        self.assertNotIn("tea", raw)
        self.assertEqual(repo.get_memory_approval("appr-1")["payload"],
                         {"text": "I prefer tea."})
        listed = repo.list_memory_approvals()
        self.assertEqual([row["payload"] for row in listed], [{"text": "I prefer tea."}])
        resolved = repo.resolve_memory_approval("appr-1", "default", "approved", 20.0)
        self.assertEqual(resolved["status"], "approved")
        self.assertEqual(resolved["payload"], {"text": "I prefer tea."})

    def test_a_row_written_before_sealing_still_opens(self):
        repo = self.make_repo()
        self.inner.save_memory_approval(record(id="legacy", payload={"text": "old"}))
        self.assertEqual(repo.get_memory_approval("legacy")["payload"], {"text": "old"})

    def test_a_frame_that_cannot_be_opened_raises(self):
        repo = self.make_repo()
        repo.save_memory_approval(record())
        self.inner._execute(
            "UPDATE memory_approvals SET payload_json = ? WHERE id = ?",
            ('{"sealed": "LAR1:not-a-frame"}', "appr-1"),
        )
        with self.assertRaises(CryptoError):
            repo.get_memory_approval("appr-1")

    def test_sealing_off_is_a_passthrough(self):
        inner = SqliteRepository(":memory:")
        self.addCleanup(inner.close)
        repo = SealedApprovals(inner, AtRest(None))
        saved = repo.save_memory_approval(record())
        self.assertEqual(saved["payload"], {"text": "I prefer tea."})
        self.assertEqual(repo.get_memory_approval("appr-1")["payload"],
                         {"text": "I prefer tea."})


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
