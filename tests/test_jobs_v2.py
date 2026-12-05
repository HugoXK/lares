"""Queue v2 contract (#58 / P55).

Four behaviours the old queue did not have, each with the counterexample that
makes it meaningful: a low-priority job must not starve, a small tenant must not
be blocked by a large one, an exhausted job must become an inspectable dead
letter that replays exactly once, and the two local adapters must agree on the
claim order.
"""

from __future__ import annotations

import os
import sqlite3
import tempfile
import time
import unittest
from typing import Any, Dict, List

from lares.jobs import JobQueue
from lares.migrations import (
    MIGRATION_STEPS,
    SqliteMigrationConnection,
    migration_checksum,
    steps,
)
from lares.repository import (
    InMemoryRepository,
    SqliteRepository,
    fair_claim_order,
    job_urgency,
)


class QueueContract:
    def make_repo(self) -> Any:
        raise NotImplementedError

    def setUp(self) -> None:
        self.repo = self.make_repo()
        self.queue = JobQueue(self.repo)

    def tearDown(self) -> None:
        self.repo.close()

    def test_priority_wins_when_nobody_has_waited(self) -> None:
        self.queue.enqueue("bulk", {}, priority="bulk", now=100)
        self.queue.enqueue("normal", {}, now=100)
        self.queue.enqueue("interactive", {}, priority="interactive", now=100)

        claimed = self.queue.claim_batch(batch=3, now=100, aging=0)
        self.assertEqual([job["type"] for job in claimed], ["interactive", "normal", "bulk"])

    def test_a_low_priority_job_does_not_starve(self) -> None:
        # A steady high-priority stream arrives every ten seconds; one bulk job
        # waited from the start. Without aging the bulk job would never be
        # claimed, and the assertion below would run out of stream first.
        self.queue.enqueue("bulk", {}, priority="bulk", now=0)
        claimed_at = None
        for step in range(20):
            now = 10.0 * step
            self.queue.enqueue("urgent", {}, priority="high", now=now)
            claimed = self.queue.claim_batch(batch=1, now=now, aging=1.0)
            if claimed and claimed[0]["type"] == "bulk":
                claimed_at = now
                break
        self.assertIsNotNone(claimed_at, "the bulk job was never claimed")
        self.assertLessEqual(claimed_at, 130.0)

    def test_a_small_tenant_is_not_blocked_by_a_large_one(self) -> None:
        for index in range(100):
            self.queue.enqueue("backfill", {}, tenant_id="tenant-a", now=100)
        self.queue.enqueue("interactive", {}, tenant_id="tenant-b", now=100)

        first_batch = self.queue.claim_batch(batch=10, now=100, aging=0)
        tenants = [job["tenant_id"] for job in first_batch]
        self.assertIn("tenant-b", tenants)
        # Round-robin takes one per tenant per round, so B is second, not tenth.
        self.assertEqual(tenants.index("tenant-b"), 1)

    def test_exhausted_job_is_a_dead_letter_and_replays_once(self) -> None:
        job = self.queue.enqueue("poison", {}, max_attempts=1, now=100)
        claimed = self.queue.claim(now=100)
        self.queue.fail(claimed, "boom", retry_delay=10, now=100)

        stats = self.queue.stats()
        self.assertEqual(stats.get("dead"), 1)
        self.assertEqual(stats.get("failed", 0), 0)

        dead = self.queue.list(limit=10, status="dead")[0]
        self.assertEqual(dead["id"], job["id"])
        self.assertEqual(dead["last_error"], "boom")
        self.assertEqual(len(dead["attempt_errors"]), 1)
        self.assertEqual(dead["attempt_errors"][0]["attempt"], 1)
        self.assertIsNotNone(dead["dead_at"])

        self.assertEqual(self.queue.replay_dead(limit=10, now=200), 1)
        self.assertEqual(self.queue.replay_dead(limit=10, now=200), 0)

        replayed = self.queue.list(limit=10, status="pending")[0]
        self.assertEqual(replayed["id"], job["id"])
        self.assertEqual(replayed["attempts"], 0)
        # The error history survives the replay; only the terminal state clears.
        self.assertEqual(len(replayed["attempt_errors"]), 1)

        claimed_again = self.queue.claim(now=200)
        self.assertEqual(claimed_again["id"], job["id"])

    def test_replay_respects_the_tenant_filter(self) -> None:
        self.queue.enqueue("poison-a", {}, tenant_id="tenant-a", max_attempts=1, now=100)
        self.queue.enqueue("poison-b", {}, tenant_id="tenant-b", max_attempts=1, now=100)
        for tenant in ("tenant-a", "tenant-b"):
            claimed = self.queue.claim(now=100)
            self.queue.fail(claimed, "boom", retry_delay=10, now=100)

        self.assertEqual(self.queue.replay_dead(tenant_id="tenant-a", now=200), 1)
        self.assertEqual(self.queue.stats().get("dead"), 1)

    def test_oldest_pending_age_tracks_the_queue(self) -> None:
        self.assertEqual(self.queue.oldest_pending_age(now=100), 0.0)
        self.queue.enqueue("x", {}, now=100)
        self.queue.enqueue("y", {}, now=130)
        self.assertEqual(self.queue.oldest_pending_age(now=160), 60.0)


class InMemoryQueueV2Tests(QueueContract, unittest.TestCase):
    def make_repo(self) -> Any:
        return InMemoryRepository()


class SqliteQueueV2Tests(QueueContract, unittest.TestCase):
    def make_repo(self) -> Any:
        return SqliteRepository(":memory:")


class FairnessOrderTests(unittest.TestCase):
    def test_aging_raises_the_effective_priority(self) -> None:
        old = {"priority": 0, "created_at": 0.0, "tenant_id": "a", "id": "old"}
        fresh = {"priority": 2, "created_at": 130.0, "tenant_id": "b", "id": "fresh"}
        self.assertGreater(job_urgency(old, now=130.0, aging=1.0), job_urgency(fresh, now=130.0, aging=1.0))
        self.assertLess(job_urgency(old, now=130.0, aging=0.0), job_urgency(fresh, now=130.0, aging=0.0))

    def test_round_robin_is_stable_for_equal_urgency(self) -> None:
        jobs: List[Dict[str, Any]] = [
            {"id": "a1", "tenant_id": "a", "priority": 1, "created_at": 0.0},
            {"id": "a2", "tenant_id": "a", "priority": 1, "created_at": 0.0},
            {"id": "b1", "tenant_id": "b", "priority": 1, "created_at": 0.0},
        ]
        order = [job["id"] for job in fair_claim_order(jobs, now=0.0, aging=0.0)]
        self.assertEqual(order, ["a1", "b1", "a2"])


class MigrationUpgradeTests(unittest.TestCase):
    def test_a_v15_database_keeps_its_jobs_and_gains_the_columns(self) -> None:
        directory = tempfile.mkdtemp(dir="/tmp")
        path = os.path.join(directory, "v15.db")
        connection = sqlite3.connect(path)
        connection.execute(
            "CREATE TABLE schema_migrations ("
            "version INTEGER PRIMARY KEY, applied_at REAL NOT NULL, checksum TEXT)"
        )
        adapter = SqliteMigrationConnection(
            connection.execute, lambda script: connection.executescript(script)
        )
        for step in steps():
            if step.version > 15:
                break
            step.up(adapter)
            connection.execute(
                "INSERT INTO schema_migrations (version, applied_at, checksum) "
                "VALUES (?, ?, ?)",
                (
                    step.version,
                    time.time(),
                    migration_checksum(MIGRATION_STEPS[step.version]),
                ),
            )
        connection.execute(
            "INSERT INTO jobs (id, tenant_id, type, payload, status, attempts, "
            "max_attempts, available_at, locked_at, error, created_at, updated_at) "
            "VALUES ('legacy', 'default', 'proactive.tick', '{}', 'pending', 0, 3, "
            "100.0, NULL, NULL, 100.0, 100.0)"
        )
        connection.commit()
        connection.close()

        repository = SqliteRepository(path)
        try:
            self.assertEqual(repository.schema_version(), 16)
            job = repository.list_jobs(limit=10)[0]
            self.assertEqual(job["id"], "legacy")
            self.assertEqual(job["priority"], 0)
            self.assertEqual(job["attempt_errors"], [])
            claimed = repository.claim_job(200.0)
            self.assertEqual(claimed["id"], "legacy")
        finally:
            repository.close()


class QueueMetricsTests(unittest.TestCase):
    def test_metrics_render_queue_depth_and_age(self) -> None:
        from tests.test_cache import make_app

        app, _, _ = make_app()
        self.addCleanup(app.repo.close)
        queue = JobQueue(app.repo)
        queue.enqueue("pending-job", {}, priority="bulk", now=app.now())
        queue.enqueue("poison", {}, priority="high", max_attempts=1, now=app.now())
        claimed = queue.claim(now=app.now())
        self.assertEqual(claimed["type"], "poison")
        queue.fail(claimed, "boom", retry_delay=10, now=app.now())

        app.refresh_queue_metrics()
        rendered = app.metrics.render()
        self.assertIn('lares_jobs{status="pending"} 1', rendered)
        self.assertIn('lares_jobs{status="dead"} 1', rendered)
        self.assertIn("lares_jobs_oldest_pending_age_seconds", rendered)


if __name__ == "__main__":
    unittest.main()
