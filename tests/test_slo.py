"""P58 (#61): the executable SLI/SLO report and its spec."""

import contextlib
import io
import json
import math
import tempfile
import unittest
from pathlib import Path

from lares.cli import main
from lares.observability import Metrics
from lares.slo import (
    SloSpecError,
    burn_alerts,
    evaluate,
    histogram_quantile,
    load_spec,
    parse_exposition,
)


def metrics(*lines):
    return parse_exposition("\n".join(lines) + "\n")


class SpecTests(unittest.TestCase):
    def test_the_checked_in_spec_loads_with_both_tiers(self):
        spec = load_spec()
        self.assertEqual(spec["window_days"], 30)
        self.assertEqual(spec["tiers"], ["standard", "enterprise"])
        names = [sli["name"] for sli in spec["slis"]]
        self.assertIn("availability", names)
        self.assertIn("ttft_p95", names)

    def test_a_bad_objective_names_the_sli(self):
        spec = {
            "version": 1,
            "window_days": 30,
            "tiers": ["standard"],
            "slis": [
                {
                    "name": "availability",
                    "kind": "ratio",
                    "numerator": {"metric": "a"},
                    "denominator": {"metric": "b"},
                    "objectives": {"standard": 1.0},
                }
            ],
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "slo.json"
            path.write_text(json.dumps(spec), encoding="utf-8")
            with self.assertRaises(SloSpecError) as caught:
                load_spec(path)
        self.assertIn("availability", str(caught.exception))

    def test_an_unknown_tier_is_refused(self):
        with self.assertRaises(SloSpecError) as caught:
            evaluate(load_spec(), [], "platinum")
        self.assertIn("platinum", str(caught.exception))


class ExpositionTests(unittest.TestCase):
    def test_labels_escapes_and_non_finite_values(self):
        samples = metrics(
            "# HELP ignored",
            'lares_requests_total{route="/v1/a", note="a\\"b"} 3',
            'lares_requests_total{route="/v1/b"} NaN',
            'lares_requests_total{route="/v1/c"} +Inf',
            'lares_requests_total 7 1700000000',
        )
        self.assertEqual(len(samples), 2)
        self.assertEqual(samples[0].name, "lares_requests_total")
        self.assertEqual(samples[0].labels["route"], "/v1/a")
        self.assertEqual(samples[0].labels["note"], 'a"b')
        self.assertEqual(samples[0].value, 3.0)
        self.assertEqual(samples[1].labels, {})
        self.assertEqual(samples[1].value, 7.0)


class QuantileTests(unittest.TestCase):
    def test_p95_matches_a_reference_interpolation(self):
        buckets = [(0.1, 10), (0.5, 50), (1.0, 90), (2.0, 99), (math.inf, 100)]
        # rank = 95, in (1.0, 2.0]: 1.0 + 1.0 * (95 - 90) / (99 - 90)
        self.assertAlmostEqual(histogram_quantile(0.95, buckets), 1.0 + 5.0 / 9.0)

    def test_an_empty_or_unbounded_histogram_has_no_quantile(self):
        self.assertIsNone(histogram_quantile(0.95, []))
        self.assertIsNone(histogram_quantile(0.95, [(math.inf, 0)]))
        self.assertIsNone(histogram_quantile(0.95, [(math.inf, 10)]))

    def test_rendered_buckets_feed_a_reference_p95(self):
        metrics = Metrics()
        for value in [0.4] * 80 + [1.0] * 15 + [1.4] * 4 + [2.0]:
            metrics.histogram(
                "lares_stream_ttft_seconds", value, (0.5, 1.0, 1.5, 2.0)
            )
        text = metrics.render()
        self.assertIn('lares_stream_ttft_seconds_bucket{le="1.5"} 99', text)
        report = evaluate(load_spec(), parse_exposition(text))
        row = next(item for item in report["slis"] if item["name"] == "ttft_p95")
        # rank 95 lands exactly on the le=1.0 boundary.
        self.assertAlmostEqual(row["detail"]["p95_seconds"], 1.0)
        self.assertEqual(row["good_ratio"], 0.99)
        self.assertEqual(row["status"], "ok")

    def test_bucket_bounds_are_respected(self):
        text = """
lares_stream_ttft_seconds_bucket{le="0.1"} 50
lares_stream_ttft_seconds_bucket{le="0.5"} 80
lares_stream_ttft_seconds_bucket{le="1.0"} 95
lares_stream_ttft_seconds_bucket{le="1.5"} 99
lares_stream_ttft_seconds_bucket{le="+Inf"} 100
"""
        report = evaluate(load_spec(), parse_exposition(text))
        row = next(item for item in report["slis"] if item["name"] == "ttft_p95")
        self.assertEqual(row["detail"]["threshold_seconds"], 1.5)
        self.assertEqual(row["good_ratio"], 0.99)
        self.assertEqual(row["status"], "ok")
        self.assertAlmostEqual(row["detail"]["p95_seconds"], 1.0)


class RatioTests(unittest.TestCase):
    def test_availability_is_non_5xx_over_every_response(self):
        text = """
lares_requests_total{status="200"} 1000
lares_request_errors_total{status_class="5xx"} 2
lares_request_errors_total{status_class="4xx"} 10
"""
        report = evaluate(load_spec(), parse_exposition(text))
        row = next(item for item in report["slis"] if item["name"] == "availability")
        self.assertEqual(row["status"], "burning")
        self.assertAlmostEqual(row["good_ratio"], 0.998)
        self.assertAlmostEqual(row["budget_consumed"], 2.0)
        self.assertFalse(report["ok"])

    def test_a_healthy_snapshot_is_ok(self):
        text = """
lares_requests_total 1000
lares_stream_ttft_seconds_bucket{le="0.5"} 990
lares_stream_ttft_seconds_bucket{le="+Inf"} 1000
lares_retrieval_latency_seconds_bucket{le="0.2"} 990
lares_retrieval_latency_seconds_bucket{le="+Inf"} 1000
lares_extraction_lag_seconds_bucket{le="5"} 990
lares_extraction_lag_seconds_bucket{le="+Inf"} 1000
lares_proactive_delivery_total{result="delivered"} 99
lares_proactive_delivery_total{result="suppressed"} 1
"""
        report = evaluate(load_spec(), parse_exposition(text))
        self.assertTrue(report["ok"], report)

    def test_an_empty_denominator_is_no_data_never_100_percent(self):
        report = evaluate(load_spec(), [])
        self.assertFalse(report["ok"])
        for row in report["slis"]:
            self.assertEqual(row["status"], "no_data")
            self.assertIsNone(row["good_ratio"])
            self.assertIsNone(row["burn_rate"])

    def test_delivery_uses_the_delivered_result_over_all_attempts(self):
        text = """
lares_proactive_delivery_total{result="delivered"} 98
lares_proactive_delivery_total{result="suppressed"} 2
"""
        report = evaluate(load_spec(), parse_exposition(text))
        row = next(
            item for item in report["slis"] if item["name"] == "proactive_delivery"
        )
        self.assertAlmostEqual(row["good_ratio"], 0.98)
        self.assertEqual(row["status"], "ok")


class BurnTests(unittest.TestCase):
    def test_a_fast_burn_supersedes_the_slow_window(self):
        alerts = burn_alerts(0.10, 0.0001, 0.999)
        self.assertTrue(alerts["fast"])
        self.assertFalse(alerts["slow"])

    def test_a_slow_burn_fires_only_when_the_short_window_is_quiet(self):
        alerts = burn_alerts(0.001, 0.10, 0.999)
        self.assertFalse(alerts["fast"])
        self.assertTrue(alerts["slow"])

    def test_quiet_windows_fire_nothing(self):
        alerts = burn_alerts(0.001, 0.001, 0.999)
        self.assertFalse(alerts["fast"])
        self.assertFalse(alerts["slow"])

    def test_the_checked_in_rules_use_the_same_thresholds(self):
        root = Path(__file__).resolve().parents[1]
        text = (root / "ops/prometheus/slo.rules.yml").read_text(encoding="utf-8")
        alerts = burn_alerts(0.0, 0.0, 0.999)
        self.assertIn("LaresSloFastBurn", text)
        self.assertIn("LaresSloSlowBurn", text)
        self.assertIn(f"{alerts['fast_threshold']:.4f}", text)
        self.assertIn(f"{alerts['slow_threshold']:.4f}", text)
        self.assertIn("[6h]", text)


class CommandTests(unittest.TestCase):
    def setUp(self):
        self._directory = tempfile.TemporaryDirectory()
        self.addCleanup(self._directory.cleanup)
        self.path = Path(self._directory.name) / "metrics.txt"

    def write(self, text):
        self.path.write_text(text, encoding="utf-8")
        return str(self.path)

    def run_cli(self, *argv):
        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = main(list(argv))
        return code, stdout.getvalue(), stderr.getvalue()

    def test_report_reads_a_saved_scrape_and_emits_json(self):
        path = self.write("lares_requests_total 1000\n")
        code, stdout, _ = self.run_cli(
            "slo", "report", "--metrics-file", path, "--json"
        )
        self.assertEqual(code, 0)
        payload = json.loads(stdout)
        self.assertEqual(payload["tier"], "standard")
        self.assertEqual(payload["window_days"], 30)
        self.assertEqual(payload["slis"][0]["name"], "availability")

    def test_a_non_spec_window_is_refused(self):
        path = self.write("lares_requests_total 1\n")
        code, _, stderr = self.run_cli(
            "slo", "report", "--metrics-file", path, "--window", "7d"
        )
        self.assertEqual(code, 2)
        self.assertIn("30d", stderr)

    def test_check_fails_on_a_burn_only_when_asked(self):
        path = self.write(
            "lares_requests_total 1000\n"
            'lares_request_errors_total{status_class="5xx"} 5\n'
        )
        code, _, _ = self.run_cli(
            "slo", "check", "--metrics-file", path, "--fail-on-burn"
        )
        self.assertEqual(code, 1)
        code, _, _ = self.run_cli("slo", "check", "--metrics-file", path)
        self.assertEqual(code, 0)

    def test_a_missing_scrape_is_an_explicit_error(self):
        code, _, stderr = self.run_cli(
            "slo", "report", "--metrics-file", "/nonexistent/metrics.txt"
        )
        self.assertEqual(code, 2)
        self.assertIn("/nonexistent/metrics.txt", stderr)

    def test_no_action_prints_usage(self):
        code, _, stderr = self.run_cli("slo")
        self.assertEqual(code, 2)
        self.assertIn("usage: lares slo", stderr)


if __name__ == "__main__":
    unittest.main()
