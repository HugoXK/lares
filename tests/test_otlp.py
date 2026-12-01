"""P03 slice 2: OTLP/HTTP payloads, sampling, and export failure handling."""

import json
import threading
import unittest
import urllib.error

from lares.observability import Metrics
from lares.otlp import (
    DEFAULT_ATTRIBUTE_ALLOWLIST,
    OtlpExporter,
    build_otlp_payload,
    normalize_endpoint,
    record_has_failure,
    should_export,
    should_sample,
)

TRACE = "0123456789abcdef0123456789abcdef"
SPAN = "0123456789abcdef"


def trace_record(*, status="ok", span_status="ok", tenant="default"):
    return {
        "turn_id": "conv:1",
        "tenant_id": tenant,
        "user_id": "keeper",
        "conversation_id": "conv",
        "turn": 1,
        "trace_id": TRACE,
        "prompt_hash": "digest",
        "status": status,
        "created_at": 10.0,
        "updated_at": 10.0,
        "spans": [
            {
                "name": "memory.retrieve",
                "span_id": "1" * 16,
                "parent_span_id": SPAN,
                "trace_id": TRACE,
                "started_at": 10.0,
                "ended_at": 10.1,
                "duration_ms": 100.0,
                "status": "ok",
                "attributes": {
                    "relic_ids": ["mem_1"],
                    "prompt_tokens": 7,
                    "cache_hit": True,
                    "secret_note": "should not leave",
                },
            },
            {
                "name": "chat.turn",
                "span_id": SPAN,
                "parent_span_id": None,
                "trace_id": TRACE,
                "started_at": 10.0,
                "ended_at": 10.2,
                "duration_ms": 200.0,
                "status": span_status,
                "attributes": {"tenant_id": tenant, "turn": 1},
            },
        ],
    }


class EndpointTests(unittest.TestCase):
    def test_base_and_signal_urls_normalise_to_v1_traces(self):
        self.assertEqual(
            normalize_endpoint("http://collector:4318"),
            "http://collector:4318/v1/traces",
        )
        self.assertEqual(
            normalize_endpoint("http://collector:4318/v1/traces/"),
            "http://collector:4318/v1/traces",
        )
        self.assertIsNone(normalize_endpoint(""))
        self.assertIsNone(normalize_endpoint(None))


class SamplingTests(unittest.TestCase):
    def test_rate_is_clamped_and_deterministic_with_an_rng(self):
        self.assertFalse(should_sample(0.0, rng=lambda: 0.0))
        self.assertTrue(should_sample(1.0, rng=lambda: 1.0))
        self.assertTrue(should_sample(0.5, rng=lambda: 0.49))
        self.assertFalse(should_sample(0.5, rng=lambda: 0.5))
        self.assertFalse(should_sample("bad"))

    def test_errors_and_slow_turns_bypass_head_sampling(self):
        self.assertFalse(record_has_failure(trace_record()))
        self.assertTrue(record_has_failure(trace_record(status="error")))
        self.assertTrue(record_has_failure(trace_record(span_status="slow")))
        self.assertFalse(should_export(trace_record(), sampled=False))
        self.assertTrue(
            should_export(trace_record(status="error"), sampled=False)
        )
        self.assertTrue(
            should_export(trace_record(span_status="slow"), sampled=False)
        )
        self.assertTrue(should_export(trace_record(), sampled=True))


class PayloadTests(unittest.TestCase):
    def test_payload_is_otlp_json_with_bounded_allowlisted_attributes(self):
        payload = build_otlp_payload(trace_record(), service_name="lares-test")
        resource = payload["resourceSpans"][0]["resource"]["attributes"]
        self.assertIn(
            {"key": "service.name", "value": {"stringValue": "lares-test"}},
            resource,
        )
        spans = payload["resourceSpans"][0]["scopeSpans"][0]["spans"]
        self.assertEqual(len(spans), 2)
        retrieve = spans[0]
        self.assertEqual(retrieve["traceId"], TRACE)
        self.assertEqual(retrieve["spanId"], "1" * 16)
        self.assertEqual(retrieve["parentSpanId"], SPAN)
        self.assertEqual(retrieve["startTimeUnixNano"], "10000000000")
        self.assertEqual(retrieve["endTimeUnixNano"], "10100000000")
        attributes = {item["key"]: item["value"] for item in retrieve["attributes"]}
        self.assertNotIn("secret_note", attributes)
        self.assertEqual(attributes["prompt_tokens"], {"intValue": "7"})
        self.assertEqual(attributes["cache_hit"], {"boolValue": True})
        self.assertEqual(
            attributes["relic_ids"],
            {"arrayValue": {"values": [{"stringValue": "mem_1"}]}},
        )
        root = spans[1]
        root_attributes = {
            item["key"]: item["value"] for item in root["attributes"]
        }
        self.assertEqual(root_attributes["prompt_hash"], {"stringValue": "digest"})
        self.assertEqual(root["status"]["code"], 0)

    def test_tenant_allowlist_overrides_the_global_default(self):
        payload = build_otlp_payload(
            trace_record(tenant="acme"),
            attribute_allowlist=("tenant_id",),
            tenant_allowlists={"acme": ("tenant_id", "cache_hit")},
        )
        spans = payload["resourceSpans"][0]["scopeSpans"][0]["spans"]
        attributes = {item["key"] for item in spans[0]["attributes"]}
        self.assertEqual(attributes, {"cache_hit"})

    def test_empty_tenant_allowlist_spellings_all_deny(self):
        # A present tenant key always wins. ``[]``, ``()``, ``""`` and ``None``
        # mean "export no attributes for this tenant"; only a missing key falls
        # back to the global list, so an empty override cannot leak it.
        for override in ([], (), "", None):
            with self.subTest(override=override):
                payload = build_otlp_payload(
                    trace_record(tenant="acme"),
                    attribute_allowlist=("tenant_id", "turn"),
                    tenant_allowlists={"acme": override},
                )
                spans = payload["resourceSpans"][0]["scopeSpans"][0]["spans"]
                self.assertEqual(spans[0]["attributes"], [])
                self.assertEqual(spans[1]["attributes"], [])

    def test_tenant_override_other_spellings_and_missing_key(self):
        # ``"*"`` is the wildcard, any other string is one key, ``{}`` and a
        # missing key both fall back to the global list.
        wildcard = build_otlp_payload(
            trace_record(tenant="acme"),
            attribute_allowlist=(),
            tenant_allowlists={"acme": "*"},
        )
        wildcard_spans = wildcard["resourceSpans"][0]["scopeSpans"][0]["spans"]
        wildcard_keys = {item["key"] for item in wildcard_spans[0]["attributes"]}
        self.assertIn("secret_note", wildcard_keys)
        self.assertTrue(wildcard_spans[1]["attributes"])

        single = build_otlp_payload(
            trace_record(tenant="acme"),
            attribute_allowlist=("tenant_id",),
            tenant_allowlists={"acme": "cache_hit"},
        )
        single_spans = single["resourceSpans"][0]["scopeSpans"][0]["spans"]
        self.assertEqual(
            {item["key"] for item in single_spans[0]["attributes"]},
            {"cache_hit"},
        )

        for overrides in ({}, {"globex": ("cache_hit",)}):
            with self.subTest(overrides=overrides):
                payload = build_otlp_payload(
                    trace_record(tenant="acme"),
                    attribute_allowlist=("tenant_id",),
                    tenant_allowlists=overrides,
                )
                spans = payload["resourceSpans"][0]["scopeSpans"][0]["spans"]
                self.assertIn(
                    "tenant_id",
                    {item["key"] for item in spans[1]["attributes"]},
                )

    def test_global_empty_allowlist_keeps_the_built_in_default(self):
        # The other side of the ``or``: an empty/absent global list means the
        # shipped DEFAULT_ATTRIBUTE_ALLOWLIST, never "export everything".
        for allowlist in ((), None):
            with self.subTest(allowlist=allowlist):
                payload = build_otlp_payload(
                    trace_record(tenant="default"), attribute_allowlist=allowlist
                )
                spans = payload["resourceSpans"][0]["scopeSpans"][0]["spans"]
                keys = {item["key"] for item in spans[0]["attributes"]}
                self.assertIn("prompt_tokens", keys)
                self.assertNotIn("secret_note", keys)

    def test_error_and_http_5xx_mark_the_span_error(self):
        record = trace_record(status="error")
        record["spans"][0]["attributes"]["http.status_code"] = 503
        payload = build_otlp_payload(
            record,
            attribute_allowlist=DEFAULT_ATTRIBUTE_ALLOWLIST + ("http.status_code",),
        )
        spans = payload["resourceSpans"][0]["scopeSpans"][0]["spans"]
        self.assertEqual(spans[0]["status"]["code"], 2)
        self.assertEqual(spans[1]["status"]["code"], 2)


class FakeTransport:
    def __init__(self, statuses=None):
        self.statuses = list(statuses or [])
        self.calls = []

    def __call__(self, url, data, headers, timeout):
        self.calls.append(json.loads(data.decode("utf-8")))
        status = self.statuses.pop(0) if self.statuses else 204
        if isinstance(status, BaseException):
            raise status
        return status


class ExporterTests(unittest.TestCase):
    def _exporter(self, transport, **kwargs):
        exporter = OtlpExporter(
            "http://collector:4318",
            transport=transport,
            sleeper=lambda _: None,
            **kwargs,
        )
        self.addCleanup(exporter.close, 1.0)
        return exporter

    def test_transient_failures_are_retried(self):
        transport = FakeTransport([500, 503, 204])
        exporter = self._exporter(transport, retries=2, backoff=0.01)
        self.assertTrue(exporter.export_now(trace_record()))
        self.assertEqual(len(transport.calls), 3)
        self.assertEqual(exporter.sent, 1)
        self.assertEqual(exporter.failed, 0)

    def test_permanent_client_error_is_not_retried_and_is_counted(self):
        metrics = Metrics()
        transport = FakeTransport([400])
        exporter = self._exporter(transport, retries=3, metrics=metrics)
        self.assertFalse(exporter.export_now(trace_record()))
        self.assertEqual(len(transport.calls), 1)
        self.assertEqual(exporter.failed, 1)
        self.assertIn('reason="http_400"', metrics.render())

    def test_network_failures_are_counted_after_the_last_attempt(self):
        metrics = Metrics()
        transport = FakeTransport([URLErrorStub()] * 3)
        exporter = self._exporter(transport, retries=2, metrics=metrics)
        self.assertFalse(exporter.export_now(trace_record()))
        self.assertEqual(len(transport.calls), 3)
        self.assertIn('reason="network"', metrics.render())

    def test_background_submit_flushes_and_preserves_order(self):
        transport = FakeTransport([204, 204])
        exporter = self._exporter(transport)
        self.assertTrue(exporter.submit(trace_record(tenant="one")))
        self.assertTrue(exporter.submit(trace_record(tenant="two")))
        self.assertTrue(exporter.flush(2.0))
        self.assertEqual(len(transport.calls), 2)
        self.assertEqual(exporter.sent, 2)

    def test_bounded_queue_drops_oldest_without_blocking(self):
        gate = threading.Event()
        metrics = Metrics()

        def blocked(url, data, headers, timeout):
            gate.wait(2.0)
            return 204

        exporter = self._exporter(
            blocked, max_queue=1, metrics=metrics
        )
        for _ in range(5):
            exporter.submit(trace_record())
        gate.set()
        self.assertTrue(exporter.flush(2.0))
        self.assertGreaterEqual(exporter.dropped, 1)
        self.assertIn('reason="export_queue"', metrics.render())

    def test_disabled_exporter_does_nothing(self):
        exporter = OtlpExporter(None)
        self.assertFalse(exporter.enabled)
        self.assertFalse(exporter.submit(trace_record()))
        self.assertTrue(exporter.flush(0.0))
        self.assertTrue(exporter.close(0.0))


class URLErrorStub(urllib.error.URLError):
    def __init__(self):
        super().__init__("offline")


if __name__ == "__main__":
    unittest.main()
