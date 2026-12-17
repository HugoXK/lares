"""P58 (#61): the checked-in SLO spec and parser are executable."""

import http.client
import json
import tempfile
import threading
import unittest
from pathlib import Path

from lares.app import App
from lares.server import LaresServer
from lares.slo import (
    SloSpecError,
    evaluate,
    histogram_quantile,
    load_spec,
    parse_exposition,
)

PACKAGE = Path(__file__).resolve().parent.parent / "lares"


def _spec_with(slis):
    spec = json.loads((PACKAGE / "policies" / "slo.json").read_text(encoding="utf-8"))
    spec["slis"] = slis
    return spec


class SpecSmokeTests(unittest.TestCase):
    def test_spec_and_quantile(self):
        spec = load_spec()
        self.assertEqual((spec["window_days"], len(spec["slis"])), (30, 3))
        samples = parse_exposition('m_bucket{le="1"} 9\nm_bucket{le="+Inf"} 10\n')
        self.assertEqual(len(samples), 2)
        self.assertAlmostEqual(histogram_quantile(0.95, [(1.0, 9), (float("inf"), 10)]), 1.0)


class EmptyPolicyTests(unittest.TestCase):
    """F1 at 6a2d2424: a policy that asserts nothing must not report green."""

    def _load(self, spec):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "slo.json"
            path.write_text(json.dumps(spec), encoding="utf-8")
            return load_spec(path)

    def test_a_policy_with_no_slis_is_refused(self):
        for slis in ([], None):
            with self.subTest(slis=slis):
                with self.assertRaises(SloSpecError):
                    self._load(_spec_with(slis))

    def test_a_policy_without_the_slis_key_is_refused(self):
        spec = _spec_with([])
        del spec["slis"]
        with self.assertRaises(SloSpecError):
            self._load(spec)

    def test_an_empty_report_is_not_ok(self):
        # ``all([])`` is True, so this returned ``ok: true`` at 6a2d2424 even
        # though nothing had been measured.
        report = evaluate(_spec_with([]), [])
        self.assertEqual(report["slis"], [])
        self.assertFalse(report["ok"])

    def test_a_scrape_with_no_samples_is_not_ok(self):
        report = evaluate(load_spec(), [])
        self.assertTrue(report["slis"])
        self.assertEqual({row["status"] for row in report["slis"]}, {"no_data"})
        self.assertFalse(report["ok"])


class _SpyGateway:
    """A gateway that streams a fixed reply and records the calls."""

    name = "spy"
    reply_text = "You're back. The ledger is safe."

    def reply(self, spec, memories, user_text, history=()):
        return self.reply_text

    def stream_reply(self, spec, memories, user_text, history=()):
        for word in self.reply_text.split(" "):
            yield word + " "


class HealthyTrafficTests(unittest.TestCase):
    """F2 at c577ab62: the policy must describe the series the app emits.

    The previous version of this test grepped the package for the metric
    names, which a comment or a wrongly shaped call also satisfies. This one
    drives real traffic: one HTTP request for the availability denominator and
    one streamed turn for TTFT and retrieval, then evaluates the rendered
    exposition.
    """

    def setUp(self):
        self.app = App(gateway=_SpyGateway())
        character = self.app.create_character(
            {
                "name": "Aurelia",
                "description": "A quiet archivist.",
                "system_prompt": "You are Aurelia.",
                "greeting": "You're back.",
            }
        )
        self.conversation = self.app.create_conversation(
            {"character_id": character["id"]}
        )
        self.server = LaresServer(self.app, port=0)
        self.thread = threading.Thread(
            target=self.server.serve_forever, daemon=True
        )
        self.thread.start()
        self.port = self.server.server_address[1]

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()

    def _get(self, path):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        try:
            connection.request("GET", path)
            response = connection.getresponse()
            response.read()
            return response.status
        finally:
            connection.close()

    def test_every_sli_reports_data_on_healthy_traffic(self):
        # /metrics is deliberately not counted (a scrape is not traffic), so
        # the availability denominator needs one real API request.
        self.assertEqual(self._get("/v1/characters"), 200)
        handle = self.app.stream_message(
            self.conversation["id"], {"text": "I prefer tea."}
        )
        list(handle.events)

        report = evaluate(load_spec(), parse_exposition(self.app.metrics.render()))
        statuses = {row["name"]: row["status"] for row in report["slis"]}
        self.assertEqual(
            [name for name, status in statuses.items() if status == "no_data"],
            [],
            statuses,
        )
        self.assertTrue(report["ok"], statuses)
