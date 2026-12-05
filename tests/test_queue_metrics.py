import http.client
import threading
import time
import unittest
from unittest import mock

from lares.jobs import QUEUE_DEPTH, emit_queue_metrics, queue_depth_series
from lares.observability import Metrics
from lares.repository import InMemoryRepository
from lares.server import QUEUE_METRICS_TTL, LaresServer
from lares.service import App
from lares.worker import Worker


class QueueDepthSeriesTests(unittest.TestCase):
    """The rename from ``job_stats()`` keys to exposition series, alone."""

    def test_states_and_priorities_become_series(self):
        members = queue_depth_series(
            {
                "pending": 2,
                "running": 1,
                "done": 3,
                "priority:3": 2,
                "priority:0": 0,
            }
        )
        self.assertEqual(
            members,
            {
                'lares_queue_depth{state="pending"}': 2.0,
                'lares_queue_depth{state="running"}': 1.0,
                'lares_queue_depth{state="done"}': 3.0,
                'lares_queue_depth{priority="3",state="pending"}': 2.0,
                'lares_queue_depth{priority="0",state="pending"}': 0.0,
            },
        )

    def test_a_tenant_key_never_becomes_a_series(self):
        # Cardinality is caller-controlled here: `tenant_id` comes from the job
        # payload, so one series per tenant would let any client mint metrics.
        members = queue_depth_series({"pending": 1, "tenant:acme": 1})
        self.assertNotIn('tenant="acme"', "".join(members))
        self.assertEqual(len(members), 1)

    def test_replacing_a_family_drops_a_member_that_drained(self):
        metrics = Metrics()
        metrics.replace_family(
            QUEUE_DEPTH, {f'{QUEUE_DEPTH}{{priority="3",state="pending"}}': 4.0}
        )
        metrics.replace_family(
            QUEUE_DEPTH, {f'{QUEUE_DEPTH}{{state="pending"}}': 0.0}
        )
        rendered = metrics.render()
        self.assertNotIn('priority="3"', rendered)
        self.assertIn('lares_queue_depth{state="pending"} 0', rendered)


class InMemoryQueueMetricsTests(unittest.TestCase):
    def test_depth_counts_pending_only_and_is_read_at_call_time(self):
        repo = InMemoryRepository()
        first = repo.enqueue_job({"type": "a", "payload": {}, "priority": 5})
        repo.enqueue_job({"type": "b", "payload": {}, "priority": 5})
        metrics = Metrics()
        self.assertEqual(repo.job_stats().get("priority:5"), 2)

        emit_queue_metrics(metrics, repo)
        self.assertIn(
            'lares_queue_depth{priority="5",state="pending"} 2',
            metrics.render(),
        )

        # A claimed job is running, not backlog, so the depth must fall on the
        # next call rather than being carried by the counter that enqueued it.
        repo.claim_job(time.time() + 1)
        emit_queue_metrics(metrics, repo)
        rendered = metrics.render()
        self.assertIn(
            'lares_queue_depth{priority="5",state="pending"} 1', rendered
        )
        self.assertIn('lares_queue_depth{state="running"} 1', rendered)
        self.assertIsNotNone(first["id"])


class QueueMetricsEndpointTests(unittest.TestCase):
    def setUp(self):
        self.app = App()
        self.server = LaresServer(self.app, port=0)
        self.thread = threading.Thread(
            target=self.server.serve_forever, daemon=True
        )
        self.thread.start()
        self.port = self.server.server_address[1]

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()

    def _scrape(self):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        connection.request("GET", "/metrics")
        response = connection.getresponse()
        body = response.read().decode("utf-8")
        connection.close()
        return response.status, body

    def _scrape_after_the_window(self):
        """A scrape that must see a change made since the previous one.

        `/metrics` reads the queue through a one-second snapshot (#380), so a
        second scrape inside that window answers from the previous read by
        design. A test that asserts new depth waits it out rather than pinning
        the old behaviour.
        """

        time.sleep(QUEUE_METRICS_TTL + 0.05)
        return self._scrape()

    def test_a_scrape_reports_the_queue_as_it_is_now(self):
        self.app.repo.enqueue_job({"type": "a", "payload": {}, "priority": 2})
        self.app.repo.enqueue_job({"type": "b", "payload": {}, "priority": 2})
        status, body = self._scrape()
        self.assertEqual(status, 200)
        self.assertIn('lares_queue_depth{priority="2",state="pending"} 2', body)

        self.app.repo.claim_job(time.time() + 1)
        _, body = self._scrape_after_the_window()
        self.assertIn('lares_queue_depth{priority="2",state="pending"} 1', body)

    def test_a_drained_queue_leaves_no_series_instead_of_a_stale_one(self):
        self.app.repo.enqueue_job({"type": "a", "payload": {}, "priority": 7})
        _, body = self._scrape()
        self.assertIn('priority="7"', body)

        job = self.app.repo.list_jobs(status="pending")[0]
        self.app.repo.complete_job(job["id"])
        _, body = self._scrape_after_the_window()
        self.assertNotIn('priority="7"', body)
        # The done counter is still there; only the pending depth went away.
        self.assertIn('lares_queue_depth{state="done"} 1', body)

    def test_a_broken_repository_does_not_take_the_scrape_down(self):
        class Broken:
            def job_stats(self):
                raise RuntimeError("database went away")

        self.app.repo = Broken()
        status, body = self._scrape()
        self.assertEqual(status, 200)
        self.assertIn("lares_queue_metrics_failed_total 1", body)
        # And it stays contained: a second scrape is still a 200, with the
        # counter telling the collector that both reads were blind.
        status, body = self._scrape()
        self.assertEqual(status, 200)
        self.assertIn("lares_queue_metrics_failed_total 2", body)


if __name__ == "__main__":
    unittest.main()


class ClaimWaitHistogramTests(unittest.TestCase):
    def test_a_claim_records_how_long_the_job_waited(self):
        app = App()
        app.repo.enqueue_job(
            {"type": "noop", "payload": {}, "available_at": 0.0,
             "created_at": 0.0, "priority": 0}
        )
        worker = Worker(app, handlers={"noop": lambda job: None})
        report = worker.tick(now=42.0)
        self.assertEqual(report["processed"], 1)
        rendered = app.metrics.render()
        self.assertIn("lares_claim_latency_seconds_count 1", rendered)
        self.assertIn("lares_claim_latency_seconds_sum 42", rendered)


class QueueGaugeTests(unittest.TestCase):
    def test_a_scrape_reports_the_age_of_the_head_and_the_dead_letters(self):
        app = App()
        doomed = app.repo.enqueue_job(
            {"type": "noop", "payload": {}, "available_at": 0.0,
             "created_at": 0.0, "tenant_id": "acme", "max_attempts": 1}
        )
        app.repo.enqueue_job(
            {"type": "noop", "payload": {}, "available_at": 0.0,
             "created_at": 10.0, "tenant_id": "acme"}
        )
        # A job only becomes dead after it was claimed and then failed; failing
        # a pending job would just reschedule it.
        app.repo.claim_job(1000.0)
        app.repo.fail_job(doomed["id"], "boom", retry_at=0.0)
        self.assertEqual(app.repo.job_stats()["dead"], 1)

        metrics = Metrics()
        with mock.patch("lares.jobs.time.time", return_value=90.0):
            emit_queue_metrics(metrics, app.repo)
        rendered = metrics.render()
        # The head of the queue is the surviving job, created at 10.0, so the
        # age at the patched clock is 80 — not 90, which is what the claimed
        # (and now dead) job's timestamp would have produced.
        self.assertIn("lares_oldest_job_age_seconds 80", rendered)
        self.assertIn("lares_dead_letter_depth 1", rendered)

    def test_an_empty_queue_reports_zero_age_rather_than_a_missing_series(self):
        # Zero, not absent: "nothing waiting" is a fact an alert can read, and
        # a missing series would read as "metrics broken" instead.
        metrics = Metrics()
        emit_queue_metrics(metrics, App().repo)
        rendered = metrics.render()
        self.assertIn("lares_oldest_job_age_seconds 0", rendered)
        self.assertIn("lares_dead_letter_depth 0", rendered)
