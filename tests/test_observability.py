import json
import logging
import unittest

from lares.observability import (
    JsonFormatter,
    Metrics,
    Timer,
    new_request_id,
    request_id_var,
)


class ObservabilityTests(unittest.TestCase):
    def test_metrics_render(self):
        metrics = Metrics()
        metrics.inc("lares_requests_total", labels={"status": "200"})
        metrics.gauge("lares_active", 3)
        metrics.observe("lares_latency_seconds", 0.25)
        text = metrics.render()
        self.assertIn("# TYPE lares_requests_total counter", text)
        self.assertIn('lares_requests_total{status="200"} 1', text)
        self.assertIn("# TYPE lares_active gauge", text)
        self.assertIn("lares_latency_seconds_sum 0.25", text)
        self.assertIn("lares_latency_seconds_count 1", text)

    def test_a_summary_without_buckets_renders_exactly_as_before(self):
        metrics = Metrics()
        metrics.inc("lares_requests_total", labels={"status": "200"})
        metrics.gauge("lares_active", 3)
        metrics.observe("lares_latency_seconds", 0.25)
        self.assertEqual(
            metrics.render(),
            "# TYPE lares_requests_total counter\n"
            'lares_requests_total{status="200"} 1\n'
            "# TYPE lares_active gauge\n"
            "lares_active 3\n"
            "# TYPE lares_latency_seconds summary\n"
            "lares_latency_seconds_sum 0.25\n"
            "lares_latency_seconds_count 1\n",
        )

    def test_a_labeled_summary_keeps_the_label_block_before_the_suffix(self):
        metrics = Metrics()
        metrics.observe(
            "lares_request_duration_seconds", 0.25, labels={"path": "/health"}
        )
        text = metrics.render()
        self.assertIn(
            'lares_request_duration_seconds_sum{path="/health"} 0.25', text
        )
        self.assertIn(
            'lares_request_duration_seconds_count{path="/health"} 1', text
        )

    def test_a_histogram_renders_cumulative_buckets_and_infinity(self):
        metrics = Metrics()
        for value in (0.01, 0.2, 5.0):
            metrics.histogram("work_seconds", value, (0.05, 0.5, 2.0))
        text = metrics.render()
        self.assertIn("# TYPE work_seconds histogram", text)
        self.assertIn('work_seconds_bucket{le="0.05"} 1', text)
        self.assertIn('work_seconds_bucket{le="0.5"} 2', text)
        self.assertIn('work_seconds_bucket{le="2"} 2', text)
        self.assertIn('work_seconds_bucket{le="+Inf"} 3', text)
        self.assertIn("work_seconds_sum 5.21", text)
        self.assertIn("work_seconds_count 3", text)

    def test_a_histogram_merges_its_own_labels_with_the_bucket(self):
        metrics = Metrics()
        metrics.histogram(
            "work_seconds", 0.1, (0.5,), labels={"route": "/health"}
        )
        self.assertIn(
            'work_seconds_bucket{route="/health",le="0.5"} 1',
            metrics.render(),
        )

    def test_changing_the_bucket_set_is_refused(self):
        metrics = Metrics()
        metrics.histogram("work_seconds", 0.1, (0.5,))
        with self.assertRaises(ValueError):
            metrics.histogram("work_seconds", 0.1, (1.0,))

    def test_timer_records(self):
        metrics = Metrics()
        with Timer(metrics, "work_seconds"):
            pass
        self.assertIn("work_seconds_count 1", metrics.render())

    def test_request_id(self):
        request_id = new_request_id()
        self.assertTrue(request_id.startswith("req_"))
        self.assertEqual(len(request_id), 20)

    def test_json_formatter_includes_request_id(self):
        request_id_var.set("req_test")
        record = logging.LogRecord(
            "lares", logging.INFO, __file__, 1, "hello %s", ("world",), None
        )
        record.fields = {"turn": 1}
        payload = json.loads(JsonFormatter().format(record))
        self.assertEqual(payload["message"], "hello world")
        self.assertEqual(payload["request_id"], "req_test")
        self.assertEqual(payload["turn"], 1)


if __name__ == "__main__":
    unittest.main()
