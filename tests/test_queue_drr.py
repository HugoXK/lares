"""#58 slice 4b: persisted tenant deficits, and the switch back to rotation."""

import unittest
from unittest import mock

from lares import repository
from lares.jobs import JobQueue
from lares.observability import Metrics
from lares.repository import InMemoryRepository, SqliteRepository


def _enqueue(repo, tenants, created=0.0):
    for index, tenant in enumerate(tenants):
        repo.enqueue_job(
            {
                "type": "noop",
                "payload": {"n": index},
                "available_at": 0.0,
                "created_at": created + float(index) / 1000.0,
                "tenant_id": tenant,
            }
        )


class DeficitClaimTests(unittest.TestCase):
    """The balance, not the rotation, is what keeps a bulk tenant in check."""

    def _claims(self, repo, count, now=10.0):
        claimed = []
        for _ in range(count):
            job = repo.claim_job(now)
            claimed.append(None if job is None else str(job["tenant_id"]))
        return claimed

    def test_a_claim_spends_a_credit_and_the_next_tenant_wins_without_a_skip(self):
        repo = SqliteRepository(":memory:")
        self.addCleanup(repo.close)
        with mock.patch.object(repository, "QUEUE_AGING_SECONDS", 0.0):
            _enqueue(repo, ["bulk", "bulk", "bulk", "chat"])
            self.assertEqual(self._claims(repo, 2), ["bulk", "chat"])

    def test_the_in_memory_adapter_orders_the_same_fixture_the_same_way(self):
        repo = InMemoryRepository()
        with mock.patch.object(repository, "QUEUE_AGING_SECONDS", 0.0):
            _enqueue(repo, ["bulk", "bulk", "bulk", "chat"])
            self.assertEqual(self._claims(repo, 2), ["bulk", "chat"])

    def test_the_switch_restores_the_plain_fifo_order(self):
        repo = SqliteRepository(":memory:")
        self.addCleanup(repo.close)
        with mock.patch.object(repository, "QUEUE_AGING_SECONDS", 0.0), \
                mock.patch.object(repository, "QUEUE_DRR", False):
            _enqueue(repo, ["bulk", "bulk", "bulk", "chat"])
            self.assertEqual(self._claims(repo, 2), ["bulk", "bulk"])

    def test_a_credit_brings_a_spent_tenant_back_to_zero_and_no_further(self):
        repo = SqliteRepository(":memory:")
        self.addCleanup(repo.close)
        _enqueue(repo, ["bulk", "bulk"])
        repo.claim_job(10.0)
        self.assertEqual(repo.credit_queue_tenants(now=11.0), 1)
        row = repo._fetchone(
            "SELECT deficit FROM queue_tenants WHERE tenant_id = ?", ("bulk",)
        )
        self.assertEqual(row["deficit"], 0.0)
        self.assertEqual(repo.credit_queue_tenants(now=12.0), 1)
        row = repo._fetchone(
            "SELECT deficit FROM queue_tenants WHERE tenant_id = ?", ("bulk",)
        )
        self.assertEqual(row["deficit"], 0.0, "credits never bank past zero")

    def test_credit_creates_a_row_for_a_tenant_that_never_claimed(self):
        repo = SqliteRepository(":memory:")
        self.addCleanup(repo.close)
        _enqueue(repo, ["fresh"])
        self.assertEqual(repo.credit_queue_tenants(now=5.0), 1)
        row = repo._fetchone(
            "SELECT deficit, updated_at FROM queue_tenants WHERE tenant_id = ?",
            ("fresh",),
        )
        self.assertEqual((row["deficit"], row["updated_at"]), (0.0, 5.0))

    def test_a_database_without_the_v17_table_claims_as_before(self):
        repo = SqliteRepository(":memory:")
        self.addCleanup(repo.close)
        repo._drr_ready = False
        with mock.patch.object(repository, "QUEUE_AGING_SECONDS", 0.0):
            _enqueue(repo, ["bulk", "bulk", "bulk", "chat"])
            self.assertEqual(self._claims(repo, 2), ["bulk", "bulk"])
        self.assertEqual(repo.credit_queue_tenants(now=1.0), 0)


class WorkerCreditTests(unittest.TestCase):
    def test_each_rotation_credits_the_tenants_that_still_have_work(self):
        app = type("App", (), {})()
        app.repo = SqliteRepository(":memory:")
        self.addCleanup(app.repo.close)
        app.queue = JobQueue(app.repo)
        app.metrics = Metrics()
        _enqueue(app.repo, ["bulk", "bulk", "chat"])
        from lares.worker import Worker

        worker = Worker(app, handlers={"noop": lambda job: None})
        with mock.patch("lares.worker.QUEUE_BATCH", 1):
            worker.tick(max_jobs=3, now=10.0)
        rows = app.repo._fetchall(
            "SELECT tenant_id, deficit FROM queue_tenants ORDER BY tenant_id"
        )
        # Debt never outlives the backlog: once every job is done the table is
        # empty, so a tenant that queued work last week is not charged for it
        # next week. A row may only exist while that tenant has pending work.
        self.assertEqual(rows, [])

    def test_a_balance_stays_within_one_claim_while_work_remains(self):
        app = type("App", (), {})()
        app.repo = SqliteRepository(":memory:")
        self.addCleanup(app.repo.close)
        app.queue = JobQueue(app.repo)
        app.metrics = Metrics()
        _enqueue(app.repo, ["bulk", "bulk", "bulk", "chat"])
        from lares.worker import Worker

        worker = Worker(app, handlers={"noop": lambda job: None})
        with mock.patch("lares.worker.QUEUE_BATCH", 1):
            worker.tick(max_jobs=2, now=10.0)
        rows = app.repo._fetchall(
            "SELECT tenant_id, deficit FROM queue_tenants ORDER BY tenant_id"
        )
        # Bounded debt, not a fixed number: every rotation credits the tenants
        # that still have work and every claim spends one, so a tenant never
        # falls more than one claim behind. Without the credits the bulk
        # tenant's deficit would grow with every claim and never recover.
        self.assertEqual([row["tenant_id"] for row in rows], ["bulk", "chat"])
        for row in rows:
            self.assertGreaterEqual(row["deficit"], -1.0)
            self.assertLessEqual(row["deficit"], 0.0)


if __name__ == "__main__":
    unittest.main()
