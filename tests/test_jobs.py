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

    def test_fail_retries_then_dead_letters(self):
        self.queue.enqueue("x", {}, max_attempts=2, now=100)

        claimed = self.queue.claim(now=100)
        self.queue.fail(claimed, "boom", retry_delay=10, now=100)
        self.assertEqual(self.queue.stats().get("pending"), 1)

        claimed = self.queue.claim(now=111)
        self.queue.fail(claimed, "boom", retry_delay=10, now=111)
        # #58: an exhausted job is a dead letter an operator can replay, not a
        # terminal 'failed' row that only a database client can find.
        self.assertEqual(self.queue.stats().get("dead"), 1)
        self.assertEqual(self.queue.stats().get("failed", 0), 0)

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


class InMemoryJobTests(JobQueueContract, unittest.TestCase):
    def make_repo(self):
        return InMemoryRepository()


class SqliteJobTests(JobQueueContract, unittest.TestCase):
    def make_repo(self):
        return SqliteRepository(":memory:")


if __name__ == "__main__":
    unittest.main()
