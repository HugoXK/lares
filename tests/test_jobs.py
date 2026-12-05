import unittest

from lares.jobs import JobQueue
from lares.repository import InMemoryRepository, SqliteRepository


class JobQueueContract:
    def make_repo(self):
        raise NotImplementedError

    def setUp(self):
        self.repo = self.make_repo()
        self.queue = JobQueue(self.repo)

    def tearDown(self):
        self.repo.close()

    def test_enqueue_claim_complete(self):
        job = self.queue.enqueue("proactive.tick", {"x": 1}, now=100)
        self.assertEqual(job["status"], "pending")
        self.assertEqual(job["payload"], {"x": 1})

        claimed = self.queue.claim(now=100)
        self.assertEqual(claimed["id"], job["id"])
        self.assertEqual(claimed["status"], "running")
        self.assertEqual(claimed["attempts"], 1)

        self.queue.complete(claimed)
        self.assertEqual(self.queue.stats().get("done"), 1)

    def test_fail_retries_then_goes_dead(self):
        self.queue.enqueue("x", {}, max_attempts=2, now=100)

        claimed = self.queue.claim(now=100)
        self.queue.fail(claimed, "boom", retry_delay=10, now=100)
        self.assertEqual(self.queue.stats().get("pending"), 1)

        claimed = self.queue.claim(now=111)
        self.queue.fail(claimed, "boom", retry_delay=10, now=111)
        stats = self.queue.stats()
        self.assertEqual(stats.get("dead"), 1)
        self.assertNotIn("failed", stats)
        dead = self.queue.list(status="dead")[0]
        self.assertEqual(dead["last_error"], "boom")
        self.assertEqual([item["error"] for item in dead["attempt_errors"]],
                         ["boom", "boom"])

    def test_recover_stale_job(self):
        self.queue.enqueue("x", {}, now=100)
        self.queue.claim(now=100, lease=5)
        self.assertEqual(self.queue.recover(lease=5, now=200), 1)
        self.assertEqual(self.queue.stats().get("pending"), 1)

    def test_list_filter_and_tenant_payload(self):
        self.queue.enqueue("a", {}, tenant_id="tenant-a", now=100)
        self.queue.enqueue("b", {}, tenant_id="tenant-b", now=101)
        jobs = self.queue.list(limit=10)
        self.assertEqual(len(jobs), 2)
        self.assertEqual({job["tenant_id"] for job in jobs}, {"tenant-a", "tenant-b"})

    def test_the_tenant_filter_is_applied_before_the_limit(self):
        # #369: filtering after LIMIT let another tenant's older dead letters
        # fill the page, so `jobs dead --tenant acme --limit 1` silently
        # printed nothing and exited 0.
        acme = self.queue.enqueue(
            "acme.job", {}, max_attempts=1, tenant_id="acme", now=100
        )
        other = self.queue.enqueue(
            "other.job", {}, max_attempts=1, tenant_id="other", now=200
        )
        for _ in range(2):
            claimed = self.queue.claim(now=300)
            self.queue.fail(claimed, "boom", retry_delay=10, now=300)
        newer = self.repo.list_jobs(limit=1, status="dead")
        self.assertEqual([row["id"] for row in newer], [other["id"]])
        rows = self.repo.list_jobs(limit=1, status="dead", tenant_id="acme")
        self.assertEqual([row["id"] for row in rows], [acme["id"]])
        via_queue = self.queue.list(limit=1, status="dead", tenant_id="acme")
        self.assertEqual([row["id"] for row in via_queue], [acme["id"]])

    def test_priority_beats_fifo_order(self):
        low = self.queue.enqueue("low", now=100)
        high = self.queue.enqueue("high", priority=5, now=100)
        claimed = self.queue.claim(now=100)
        self.assertEqual(claimed["id"], high["id"])
        self.assertEqual(claimed["priority"], 5)
        self.assertEqual(self.queue.claim(now=100)["id"], low["id"])

    def test_equal_priority_keeps_fifo(self):
        first = self.queue.enqueue("first", now=100)
        self.queue.enqueue("second", now=100)
        self.assertEqual(self.queue.claim(now=100)["id"], first["id"])

    def test_aging_lets_a_waiter_overtake_a_fresh_high_priority_job(self):
        # Three aging intervals of waiting is worth three points: enough to
        # beat a fresh job declared at 2, not enough to beat one at 5.
        old = self.queue.enqueue("old", now=100)
        fresh = self.queue.enqueue("fresh", priority=2, now=100 + 3 * 300)
        claimed = self.queue.claim(now=100 + 3 * 300)
        self.assertEqual(claimed["id"], old["id"])
        self.assertEqual(self.queue.claim(now=100 + 3 * 300)["id"], fresh["id"])

    def test_aging_does_not_erase_a_declared_priority_difference(self):
        # The same waiter loses to a job declared above its aged score: the
        # bonus is bounded, so "everything eventually goes first" is false.
        old = self.queue.enqueue("old", now=100)
        top = self.queue.enqueue("top", priority=5, now=100)
        self.assertEqual(self.queue.claim(now=100 + 3 * 300)["id"], top["id"])
        self.assertEqual(self.queue.claim(now=100 + 3 * 300)["id"], old["id"])

    def test_a_job_that_waited_longest_wins_between_equal_priorities(self):
        self.queue.enqueue("new", now=200)
        old = self.queue.enqueue("old", now=100)
        self.assertEqual(self.queue.claim(now=900)["id"], old["id"])

    def test_the_cap_stops_aging_from_erasing_priority(self):
        # With the cap at 10, a priority-20 job never loses to an aged
        # priority-0 one, however long it has waited.
        old = self.queue.enqueue("old", now=0)
        top = self.queue.enqueue("top", priority=20, now=0)
        claimed = self.queue.claim(now=100 * 300)
        self.assertEqual(claimed["id"], top["id"])
        self.assertEqual(self.queue.claim(now=100 * 300)["id"], old["id"])

    def test_jobs_enqueued_before_v16_report_a_default_priority(self):
        # A row written by the previous schema has no ``priority`` column
        # value; it must still claim, with the FIFO behaviour it had.
        job = self.repo.enqueue_job(
            {"type": "legacy", "payload": {}, "created_at": 100,
             "available_at": 100}
        )
        self.assertEqual(job["priority"], 0)
        self.assertIsNone(job["dead_at"])
        self.assertEqual(job["attempt_errors"], [])

    def test_stats_report_pending_depth_by_priority_and_tenant(self):
        self.queue.enqueue("a", priority=3, tenant_id="acme", now=100)
        self.queue.enqueue("b", priority=3, tenant_id="other", now=100)
        done = self.queue.enqueue("c", priority=1, now=100)
        self.queue.complete(done)
        stats = self.queue.stats()
        self.assertEqual(stats["pending"], 2)
        self.assertEqual(stats["done"], 1)
        self.assertEqual(stats["priority:3"], 2)
        self.assertEqual(stats["tenant:acme"], 1)
        self.assertEqual(stats["tenant:other"], 1)
        # A done job is not backlog: its priority and tenant are not counted.
        self.assertNotIn("priority:1", stats)


class InMemoryJobTests(JobQueueContract, unittest.TestCase):
    def make_repo(self):
        return InMemoryRepository()


class SqliteJobTests(JobQueueContract, unittest.TestCase):
    def make_repo(self):
        return SqliteRepository(":memory:")


if __name__ == "__main__":
    unittest.main()
