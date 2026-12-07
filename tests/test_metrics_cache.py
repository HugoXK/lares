"""`/metrics` reads the queue once per second, not once per scrape (#380).

`/metrics` is answered before `_dispatch`, so it needs no credential, and the
only expensive work a scrape does is the queue aggregate read. Unbounded, a
`curl` loop is unbounded SQLite work on an unauthenticated endpoint. These tests
count the reads on the real repository, because a cache that is not observable
from outside is a cache nobody can prove is working.
"""

from __future__ import annotations

import http.client
import threading
import time
import unittest
from typing import Any

from lares.app import App
from lares.server import QUEUE_METRICS_TTL, LaresServer


class CountingRepository:
    """Delegates everything, counts the two reads a scrape performs."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self.job_stats_calls = 0
        self.job_aging_calls = 0

    def job_stats(self):
        self.job_stats_calls += 1
        return self._inner.job_stats()

    def job_aging(self):
        self.job_aging_calls += 1
        return self._inner.job_aging()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


class MetricsCacheTests(unittest.TestCase):
    def setUp(self):
        self.app = App()
        self.counting = CountingRepository(self.app.repo)
        self.app.repo = self.counting
        self.server = LaresServer(self.app, port=0)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.port = self.server.server_address[1]

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()

    def scrape(self):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        connection.request("GET", "/metrics")
        response = connection.getresponse()
        body = response.read().decode("utf-8")
        connection.close()
        return response.status, body

    def test_two_scrapes_inside_the_window_read_the_queue_once(self):
        self.app.repo.enqueue_job({"type": "a", "payload": {}, "priority": 3})
        status, first = self.scrape()
        self.assertEqual(status, 200)
        self.assertIn('lares_queue_depth{priority="3",state="pending"} 1', first)
        time.sleep(0.1)
        status, second = self.scrape()
        self.assertEqual(status, 200)
        # Same numbers, and the repository was asked one time, not twice.
        self.assertIn('lares_queue_depth{priority="3",state="pending"} 1', second)
        self.assertEqual(self.counting.job_stats_calls, 1)
        self.assertEqual(self.counting.job_aging_calls, 1)

    def test_a_scrape_after_the_window_reads_the_queue_again(self):
        self.scrape()
        self.assertEqual(self.counting.job_stats_calls, 1)
        time.sleep(QUEUE_METRICS_TTL + 0.1)
        self.app.repo.enqueue_job({"type": "b", "payload": {}, "priority": 4})
        status, body = self.scrape()
        self.assertEqual(status, 200)
        # The second window is a fresh read, so the new job is visible.
        self.assertIn('lares_queue_depth{priority="4",state="pending"} 1', body)
        self.assertEqual(self.counting.job_stats_calls, 2)

    def test_a_concurrent_miss_is_one_aggregate_read(self):
        # The cache protects a sequential loop; the lock must also protect a
        # burst, or N requests make N aggregate reads in the same second.
        entered, release, calls = threading.Event(), threading.Event(), []

        class Slow(CountingRepository):
            def job_stats(self):
                calls.append(1)
                entered.set()
                release.wait(2)
                return super().job_stats()

        reads = self.server.queue_reads(Slow(self.counting._inner))
        first = threading.Thread(target=reads.job_stats)
        first.start()
        self.assertTrue(entered.wait(2))
        second = threading.Thread(target=reads.job_stats)
        second.start()
        time.sleep(0.1)
        self.assertEqual(len(calls), 1)
        release.set()
        first.join(2)
        second.join(2)
        self.assertEqual(len(calls), 1)

    def test_a_failing_repository_still_answers_200_and_counts_the_miss(self):
        # The cache must not turn the failure path into a stale 200 that looks
        # fresh: the counter is what makes the miss visible.
        class Broken(CountingRepository):
            def job_stats(self):
                self.job_stats_calls += 1
                raise RuntimeError("database is gone")

        broken = Broken(self.counting._inner)
        self.app.repo = broken
        status, body = self.scrape()
        self.assertEqual(status, 200)
        self.assertIn("lares_queue_metrics_failed_total", body)


if __name__ == "__main__":
    unittest.main()
