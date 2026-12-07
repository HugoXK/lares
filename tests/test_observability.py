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
