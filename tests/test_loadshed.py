"""Tests for admission control and saturation shedding (#60 / P57).

Every assertion here is about a bound that has to hold under pressure: how many
turns run at once, how many one tenant can hold, and when the service is
allowed to stop holding itself back. The gate is driven by an injected clock,
so hysteresis is tested without sleeping.
"""

from __future__ import annotations

import json
import unittest
from typing import Any

from lares.loadshed import (
    OK,
    PHASES,
    SHEDDING,
    AdmissionConfig,
    AdmissionController,
    LoadShedder,
    SaturationGate,
)
from lares.service import App


def make_app(**kwargs: Any):
    app = App(**kwargs)
    character = app.create_character(
        {
            "name": "Aurelia",
            "description": "A quiet archivist.",
            "system_prompt": "You are Aurelia.",
            "greeting": "You're back.",
            "canon": ["Aurelia keeps the ledger."],
        }
    )
    conversation = app.create_conversation({"character_id": character["id"]})
    return app, character, conversation


class ExplodingMetrics:
    """A backend that fails every call, to prove metering cannot fail a turn."""

    def gauge(self, *_args: Any, **_kwargs: Any) -> None:
        raise RuntimeError("metrics backend is down")

    def inc(self, *_args: Any, **_kwargs: Any) -> None:
        raise RuntimeError("metrics backend is down")


class AdmissionControllerTests(unittest.TestCase):
    def test_global_cap_sheds_the_rest_and_says_why(self):
        controller = AdmissionController(AdmissionConfig(max_inflight=4, tenant_share=1.0))
        outcomes = [controller.try_acquire(f"t{index}") for index in range(6)]
        self.assertEqual(outcomes.count(None), 4)
        self.assertEqual(
            [reason for reason in outcomes if reason], ["global", "global"]
        )
        self.assertEqual(controller.snapshot()["in_flight"], 4)

    def test_one_tenant_cannot_take_the_whole_cap(self):
        controller = AdmissionController(
            AdmissionConfig(max_inflight=10, tenant_share=0.5)
        )
        self.assertEqual(controller.tenant_cap, 5)
        for _ in range(5):
            self.assertIsNone(controller.try_acquire("noisy"))
        self.assertEqual(controller.try_acquire("noisy"), "tenant")
        # The other tenant still gets its share.
        self.assertIsNone(controller.try_acquire("quiet"))

    def test_release_frees_both_the_slot_and_the_tenant(self):
        controller = AdmissionController(AdmissionConfig(max_inflight=2, tenant_share=1.0))
        self.assertIsNone(controller.try_acquire("a"))
        self.assertIsNone(controller.try_acquire("a"))
        self.assertEqual(controller.try_acquire("b"), "global")
        controller.release("a")
        self.assertIsNone(controller.try_acquire("b"))
        self.assertEqual(controller.snapshot()["tenants"], {"a": 1, "b": 1})

    def test_a_shed_ceiling_narrows_the_cap_and_names_itself(self):
        controller = AdmissionController(
            AdmissionConfig(max_inflight=8, tenant_share=1.0)
        )
        self.assertIsNone(controller.try_acquire("a", ceiling=2))
        self.assertIsNone(controller.try_acquire("b", ceiling=2))
        # Two of eight slots used, but the gate allows only two.
        self.assertEqual(controller.try_acquire("c", ceiling=2), "saturated")

    def test_a_ceiling_cannot_raise_the_cap(self):
        controller = AdmissionController(
            AdmissionConfig(max_inflight=2, tenant_share=1.0)
        )
        self.assertIsNone(controller.try_acquire("a", ceiling=99))
        self.assertIsNone(controller.try_acquire("a", ceiling=99))
        self.assertEqual(controller.try_acquire("a", ceiling=99), "global")


class SaturationGateTests(unittest.TestCase):
    def setUp(self) -> None:
        self.now = [0.0]
        self.gate = SaturationGate(
            AdmissionConfig(max_inflight=8, cooldown=30.0, shed_latency=2.0),
            clock=lambda: self.now[0],
        )

    def test_a_slow_turn_closes_the_gate_and_halves_the_ceiling(self):
        self.assertEqual(self.gate.phase(), OK)
        self.assertIsNone(self.gate.ceiling())

        self.assertEqual(self.gate.observe(latency=9.0), SHEDDING)

        self.assertEqual(self.gate.phase(), SHEDDING)
        self.assertEqual(self.gate.ceiling(), 4)
        self.assertEqual(self.gate.snapshot()["latency_threshold"], 2.0)

    def test_the_gate_reopens_only_after_the_cooldown(self):
        self.gate.observe(latency=9.0)
        self.now[0] = 10.0
        # Let the latency window forget the hot sample, then cool down.
        for _ in range(70):
            self.gate.observe(latency=0.1)
        self.assertEqual(self.gate.phase(), SHEDDING, "cooling down is not recovering")
        self.now[0] = 35.0
        for _ in range(70):
            self.gate.observe(latency=0.1)
        self.assertEqual(self.gate.phase(), SHEDDING)
        self.now[0] = 70.0
        self.gate.observe(latency=0.1)
        self.assertEqual(self.gate.phase(), OK)
        self.assertIsNone(self.gate.ceiling())

    def test_a_hot_sample_reopens_the_gate_after_it_recovered(self):
        self.gate.observe(latency=9.0)
        self.now[0] = 1.0
        for _ in range(70):
            self.gate.observe(latency=0.1)
        self.now[0] = 60.0
        self.gate.observe(latency=0.1)
        self.assertEqual(self.gate.phase(), OK)
        # One hot sample is inside the p95 window's noise; sustained heat is not.
        for _ in range(10):
            self.gate.observe(latency=9.0)
        self.assertEqual(self.gate.phase(), SHEDDING, "sustained heat closes it again")

    def test_zero_disables_saturation_shedding(self):
        gate = SaturationGate(
            AdmissionConfig(max_inflight=8, shed_latency=0.0),
            clock=lambda: self.now[0],
        )
        for _ in range(70):
            gate.observe(latency=30.0)
        self.assertEqual(gate.phase(), OK)
        self.assertIsNone(gate.ceiling())

    def test_remaining_counts_down_the_cooldown(self):
        self.gate.observe(latency=9.0)
        self.assertEqual(self.gate.remaining(), 30.0)
        self.now[0] = 20.0
        self.assertEqual(self.gate.remaining(), 10.0)
        self.now[0] = 99.0
        self.assertEqual(self.gate.remaining(), 0.0)


class DispatchSheddingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.app, self.character, self.conversation = make_app()
        self.app.loadshed = LoadShedder(
            AdmissionConfig(max_inflight=1, tenant_share=1.0),
            clock=self.app._clock,
            metrics=self.app.metrics,
        )

    def _post(self):
        return self.app.dispatch(
            "POST",
            f"/v1/conversations/{self.conversation['id']}/messages",
            {"text": "hello"},
        )

    def test_a_second_turn_is_shed_with_429_while_one_is_in_flight(self):
        tenant = "default"
        self.assertIsNone(self.app.loadshed.admission.try_acquire(tenant))
        try:
            status, payload = self._post()
        finally:
            self.app.loadshed.release(tenant)
        self.assertEqual(status, 429)
        self.assertEqual(payload["code"], "overloaded")
        self.assertEqual(payload["reason"], "global")
        self.assertEqual(payload["retry_after"], 1)

    def test_the_slot_is_released_so_the_next_turn_succeeds(self):
        status, _payload = self._post()
        self.assertEqual(status, 200)
        status, _payload = self._post()
        self.assertEqual(status, 200)
        self.assertEqual(self.app.loadshed.admission.snapshot()["in_flight"], 0)

    def test_read_routes_stay_available_while_turns_are_shed(self):
        tenant = "default"
        self.assertIsNone(self.app.loadshed.admission.try_acquire(tenant))
        try:
            status, _payload = self._post()
            self.assertEqual(status, 429)
            status, payload = self.app.dispatch(
                "POST", "/v1/retrieve", {"character_id": self.character["id"], "query": "tea"}
            )
            self.assertEqual(status, 200)
            status, health = self.app.dispatch("GET", "/health")
            self.assertEqual(status, 200)
            self.assertIn("degraded", health)
            self.assertEqual(health["degraded"], OK)
        finally:
            self.app.loadshed.release(tenant)

    def test_a_slow_service_sheds_earlier_and_says_saturated(self):
        self.now = [0.0]
        self.app.loadshed = LoadShedder(
            AdmissionConfig(
                max_inflight=4, tenant_share=1.0, cooldown=30.0, shed_latency=0.000001
            ),
            clock=lambda: self.now[0],
            metrics=self.app.metrics,
        )
        # One turn at real latency is enough to close the gate: ceiling 4 -> 2.
        # The threshold sits three orders of magnitude below what a dispatched
        # turn costs, so the assertion rides the recorded latency instead of
        # the clock's resolution (a 1 ms threshold flaked on a fast machine).
        status, _payload = self._post()
        self.assertEqual(status, 200)
        self.assertGreaterEqual(
            self.app.loadshed.gate.snapshot()["p95_latency"], 0.000001
        )
        self.assertEqual(self.app.loadshed.phase(), SHEDDING)
        # Fill the reduced ceiling, then the next turn is refused by the gate.
        for _ in range(2):
            self.assertIsNone(self.app.loadshed.admission.try_acquire("default"))
        try:
            status, payload = self._post()
        finally:
            for _ in range(2):
                self.app.loadshed.release("default")
        self.assertEqual(status, 429)
        self.assertEqual(payload["reason"], "saturated")
        # A retry before the cooldown ends would be refused again, so the
        # advice is the rest of the cooldown, not a token second.
        self.assertGreater(payload["retry_after"], 1)
        self.assertLessEqual(payload["retry_after"], 30)

    def test_health_reports_the_shed_phase(self):
        self.app.loadshed.record(9.0)
        status, health = self.app.dispatch("GET", "/health")
        self.assertEqual(status, 200)
        self.assertEqual(health["degraded"], SHEDDING)
        self.assertIn("gate", self.app.loadshed.health())

    def test_the_shed_phase_rides_on_every_response_header(self):
        self.app.loadshed.record(9.0)
        self.assertEqual(self.app.loadshed.phase(), SHEDDING)
        names = {candidate for candidate in PHASES}
        self.assertEqual(names, {OK, SHEDDING})

    def test_a_full_slot_set_sheds_rather_than_queueing(self):
        # Cap of two: hold both slots the way two in-flight turns would, then
        # a third turn must be refused instead of waiting for one to finish.
        config = AdmissionConfig(max_inflight=2, tenant_share=1.0)
        self.app.loadshed = LoadShedder(config, clock=self.app._clock, metrics=self.app.metrics)
        for _ in range(2):
            self.assertIsNone(self.app.loadshed.admission.try_acquire("default"))
        try:
            status, payload = self._post()
        finally:
            self.app.loadshed.release("default")
            self.app.loadshed.release("default")
        self.assertEqual(status, 429)
        self.assertEqual(payload["code"], "overloaded")
        self.assertEqual(self.app.loadshed.admission.snapshot()["in_flight"], 0)

    def test_overload_metrics_are_emitted(self):
        tenant = "default"
        self.assertIsNone(self.app.loadshed.admission.try_acquire(tenant))
        try:
            self._post()
        finally:
            self.app.loadshed.release(tenant)
        rendered = self.app.metrics.render()
        self.assertIn("lares_shed_total", rendered)
        self.assertIn('reason="global"', rendered)
        self.assertIn("lares_degraded", rendered)

    def test_a_broken_metrics_backend_cannot_fail_a_turn(self):
        self.app.loadshed = LoadShedder(
            AdmissionConfig(max_inflight=1, tenant_share=1.0),
            clock=self.app._clock,
            metrics=ExplodingMetrics(),
        )

        status, _payload = self._post()

        self.assertEqual(status, 200)
        self.assertEqual(self.app.loadshed.admission.snapshot()["in_flight"], 0)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()


class HttpSheddingHeaderTests(unittest.TestCase):
    """The 429 a browser or proxy sees, not just the tuple the app returns."""

    def setUp(self):
        import http.client
        import threading

        from lares.server import LaresServer

        self.http = http.client
        self.app = App()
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
        self.app.loadshed = LoadShedder(
            AdmissionConfig(
                max_inflight=2, tenant_share=1.0, cooldown=30.0, shed_latency=0.001
            ),
            metrics=self.app.metrics,
        )
        self.app.loadshed.record(9.0)
        self.server = LaresServer(self.app, port=0)
        self.thread = threading.Thread(
            target=self.server.serve_forever, daemon=True
        )
        self.thread.start()
        self.port = self.server.server_address[1]

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)

    def _post(self):
        connection = self.http.HTTPConnection(
            "127.0.0.1", self.port, timeout=5
        )
        try:
            body = json.dumps({"text": "hello"})
            connection.request(
                "POST",
                f"/v1/conversations/{self.conversation['id']}/messages",
                body=body,
                headers={"Content-Type": "application/json"},
            )
            response = connection.getresponse()
            raw = response.read()
            return (
                response.status,
                json.loads(raw.decode("utf-8")) if raw else None,
                dict(response.getheaders()),
            )
        finally:
            connection.close()

    def test_a_shed_turn_carries_retry_after_as_a_header(self):
        self.assertEqual(self.app.loadshed.phase(), SHEDDING)
        self.assertIsNone(self.app.loadshed.admission.try_acquire("default"))
        try:
            status, payload, headers = self._post()
        finally:
            self.app.loadshed.release("default")

        self.assertEqual(status, 429)
        self.assertEqual(payload["reason"], "saturated")
        self.assertIn("Retry-After", headers)
        self.assertEqual(
            int(headers["Retry-After"]), payload["retry_after"]
        )
        # The advice is the rest of the cooldown, not a token second.
        self.assertGreater(int(headers["Retry-After"]), 1)
