"""Tests for admission control and saturation shedding (#60 / P57).

Every assertion here is about a bound that has to hold under pressure: how many
turns run at once, how many one tenant can hold, and when the service is
allowed to stop holding itself back. The gate is driven by an injected clock,
so hysteresis is tested without sleeping.
"""

from __future__ import annotations

import json
import os
import unittest
from typing import Any
from unittest import mock

from lares.errors import LaresError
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

        for _ in range(3):
            self.assertEqual(self.gate.observe(latency=9.0), SHEDDING if _ == 2 else OK)

        self.assertEqual(self.gate.phase(), SHEDDING)
        self.assertEqual(self.gate.ceiling(), 4)
        self.assertEqual(self.gate.snapshot()["latency_threshold"], 2.0)

    def test_the_gate_reopens_only_after_the_cooldown(self):
        for _ in range(3):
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
        for _ in range(3):
            self.gate.observe(latency=9.0)
        self.now[0] = 1.0
        for _ in range(70):
            self.gate.observe(latency=0.1)
        self.now[0] = 60.0
        self.gate.observe(latency=0.1)
        self.assertEqual(self.gate.phase(), OK)
        # One hot sample is an outlier; three consecutive are sustained heat.
        for _ in range(2):
            self.assertEqual(self.gate.observe(latency=9.0), OK)
        self.assertEqual(self.gate.observe(latency=9.0), SHEDDING)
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
        for _ in range(3):
            self.gate.observe(latency=9.0)
        self.assertEqual(self.gate.remaining(), 30.0)
        # While the window is still hot no cooling streak is running, so the
        # advice stays a full cooldown instead of counting down a clock the
        # gate will not honour.
        self.now[0] = 20.0
        self.assertEqual(self.gate.remaining(), 30.0)
        for _ in range(64):
            self.gate.observe(latency=0.1)
        self.now[0] = 30.0
        self.assertEqual(self.gate.remaining(), 20.0)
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
        self.assertEqual(payload["error"]["code"], "overloaded")
        self.assertEqual(payload["error"]["reason"], "global")
        self.assertEqual(payload["error"]["retry_after"], 1)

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
        # Three turns at real latency are the sustained heat that closes the
        # gate: ceiling 4 -> 2. The threshold sits three orders of magnitude
        # below what a dispatched turn costs, so the assertion rides the
        # recorded latency instead of the clock's resolution (a 1 ms threshold
        # flaked on a fast machine).
        for _ in range(3):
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
        self.assertEqual(payload["error"]["reason"], "saturated")
        # A retry before the cooldown ends would be refused again, so the
        # advice is the rest of the cooldown, not a token second.
        self.assertGreater(payload["error"]["retry_after"], 1)
        self.assertLessEqual(payload["error"]["retry_after"], 30)

    def test_health_reports_the_shed_phase(self):
        for _ in range(3):
            self.app.loadshed.record(9.0)
        status, health = self.app.dispatch("GET", "/health")
        self.assertEqual(status, 200)
        self.assertEqual(health["degraded"], SHEDDING)
        self.assertIn("gate", self.app.loadshed.health())

    def test_the_two_phase_names_are_the_supported_states(self):
        # The header itself is asserted in HttpSheddingHeaderTests, where there
        # is a real response to read; this one only pins the vocabulary the
        # header and /health use.
        for _ in range(3):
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
        self.assertEqual(payload["error"]["code"], "overloaded")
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
        self.app.openai_models["companion"] = character["id"]
        self.app.loadshed = LoadShedder(
            AdmissionConfig(
                max_inflight=2, tenant_share=1.0, cooldown=30.0, shed_latency=0.001
            ),
            metrics=self.app.metrics,
        )
        for _ in range(3):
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

    def _post(self, path=None, payload=None):
        connection = self.http.HTTPConnection(
            "127.0.0.1", self.port, timeout=5
        )
        try:
            body = json.dumps(payload or {"text": "hello"})
            connection.request(
                "POST",
                path or f"/v1/conversations/{self.conversation['id']}/messages",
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
        self.assertEqual(payload["error"]["reason"], "saturated")
        self.assertIn("Retry-After", headers)
        self.assertEqual(
            int(headers["Retry-After"]), payload["error"]["retry_after"]
        )
        # The advice is the rest of the cooldown, not a token second.
        self.assertGreater(int(headers["Retry-After"]), 1)

    def test_the_429_body_over_http_is_the_documented_envelope(self):
        self.assertIsNone(self.app.loadshed.admission.try_acquire("default"))
        try:
            status, payload, _headers = self._post()
        finally:
            self.app.loadshed.release("default")

        self.assertEqual(status, 429)
        self.assertEqual(set(payload), {"error"})
        self.assertEqual(payload["error"]["code"], "overloaded")
        self.assertIsInstance(payload["error"]["message"], str)

    def test_the_streaming_routes_are_refused_over_http_too(self):
        # The seat probe: the cap must bound both streaming transports, not
        # only the buffered native route. Both refuse before any SSE header.
        self.assertIsNone(self.app.loadshed.admission.try_acquire("default"))
        try:
            native = self._post(
                f"/v1/conversations/{self.conversation['id']}/messages?stream=1"
            )
            compat = self._post(
                "/v1/chat/completions",
                {
                    "model": "companion",
                    "messages": [{"role": "user", "content": "hello"}],
                    "metadata": {"conversation_id": self.conversation["id"]},
                    "stream": True,
                },
            )
        finally:
            self.app.loadshed.release("default")

        self.assertEqual(native[0], 429)
        self.assertEqual(native[1]["error"]["code"], "overloaded")
        self.assertEqual(compat[0], 429)
        self.assertEqual(compat[1]["error"]["code"], "overloaded")
        self.assertEqual(compat[1]["error"]["type"], "rate_limit_error")

    def test_the_compat_429_is_an_openai_error_envelope(self):
        self.assertIsNone(self.app.loadshed.admission.try_acquire("default"))
        try:
            status, payload, headers = self._post(
                "/v1/chat/completions",
                {
                    "model": "companion",
                    "messages": [{"role": "user", "content": "hello"}],
                    "metadata": {"conversation_id": self.conversation["id"]},
                },
            )
        finally:
            self.app.loadshed.release("default")

        self.assertEqual(status, 429)
        self.assertEqual(payload["error"]["code"], "overloaded")
        self.assertEqual(payload["error"]["type"], "rate_limit_error")
        self.assertEqual(
            int(headers["Retry-After"]), payload["error"]["retry_after"]
        )


class ModelPathSheddingTests(unittest.TestCase):
    """The cap bounds every route that spends a model turn (#377 F1).

    Before this, only the two native message routes were wrapped; the OpenAI
    route, the native stream and the compat stream reached ``post_message`` /
    ``stream_message`` without ever touching the admission controller, so the
    service answered 200 for traffic it had no room for and the p95 gate never
    saw that traffic at all. Each test below holds the only slot and asserts
    the route is refused; the two release tests assert the slot comes back.
    """

    def setUp(self) -> None:
        self.app, self.character, self.conversation = make_app()
        self.app.openai_models["companion"] = self.character["id"]
        self.app.loadshed = LoadShedder(
            AdmissionConfig(max_inflight=1, tenant_share=1.0),
            clock=self.app._clock,
            metrics=self.app.metrics,
        )

    def tearDown(self) -> None:
        # A failed assertion must not leave a slot held for the next test.
        while self.app.loadshed.admission.snapshot()["in_flight"]:
            self.app.loadshed.release("default")

    def _hold_the_only_slot(self) -> None:
        self.assertIsNone(self.app.loadshed.admission.try_acquire("default"))

    def _compat_body(self, **overrides: Any) -> dict:
        body = {
            "model": "companion",
            "messages": [{"role": "user", "content": "hello"}],
            "metadata": {"conversation_id": self.conversation["id"]},
        }
        body.update(overrides)
        return body

    def test_the_openai_route_cannot_bypass_the_cap(self):
        self._hold_the_only_slot()
        status, payload = self.app.dispatch(
            "POST", "/v1/chat/completions", self._compat_body()
        )
        self.assertEqual(status, 429)
        self.assertEqual(payload["error"]["code"], "overloaded")

    def test_the_native_stream_cannot_bypass_the_cap(self):
        self._hold_the_only_slot()
        with self.assertRaises(LaresError) as raised:
            self.app.open_stream(self.conversation["id"], {"text": "hello"})
        self.assertEqual(raised.exception.status, 429)
        self.assertEqual(raised.exception.code, "overloaded")
        # Refused before the prelude ran, so nothing was written for a turn
        # the service never started.
        self.assertEqual(self.app.repo.list_messages(self.conversation["id"]), [])

    def test_the_compat_stream_cannot_bypass_the_cap(self):
        self._hold_the_only_slot()
        with self.assertRaises(LaresError) as raised:
            self.app.open_chat_completions_stream(
                self._compat_body(stream=True), {}
            )
        self.assertEqual(raised.exception.status, 429)
        self.assertEqual(raised.exception.code, "overloaded")
        # An OpenAI SDK client reads this route, so the error must be the
        # compat shape, not the native one.
        self.assertEqual(raised.exception.extra.get("type"), "rate_limit_error")
        self.assertEqual(self.app.repo.list_messages(self.conversation["id"]), [])

    def test_a_native_stream_holds_its_slot_until_the_last_frame(self):
        handle = self.app.open_stream(self.conversation["id"], {"text": "hello"})
        self.assertEqual(self.app.loadshed.admission.snapshot()["in_flight"], 1)

        status, payload = self.app.dispatch(
            "POST",
            f"/v1/conversations/{self.conversation['id']}/messages",
            {"text": "again"},
        )
        self.assertEqual(status, 429)
        self.assertEqual(payload["error"]["code"], "overloaded")

        frames = list(handle.events)
        self.assertEqual(frames[-1]["event"], "done")
        self.assertEqual(self.app.loadshed.admission.snapshot()["in_flight"], 0)
        self.assertIsNotNone(
            self.app.loadshed.gate.snapshot()["p95_latency"],
            "a streamed turn must feed the p95 gate, not just the counter",
        )

    def test_a_compat_stream_releases_its_slot_when_it_finishes(self):
        handle = self.app.open_chat_completions_stream(
            self._compat_body(stream=True), {}
        )
        self.assertEqual(self.app.loadshed.admission.snapshot()["in_flight"], 1)
        frames = list(handle.events)
        self.assertIn("[DONE]", frames[-1])
        self.assertEqual(self.app.loadshed.admission.snapshot()["in_flight"], 0)

    def test_a_failed_turn_still_releases_its_slot_and_records_latency(self):
        with mock.patch.object(
            self.app, "post_message", side_effect=RuntimeError("boom")
        ):
            status, payload = self.app.dispatch(
                "POST",
                f"/v1/conversations/{self.conversation['id']}/messages",
                {"text": "hello"},
            )
        self.assertEqual(status, 500)
        self.assertEqual(payload["error"]["code"], "internal_error")
        self.assertEqual(self.app.loadshed.admission.snapshot()["in_flight"], 0)
        self.assertIsNotNone(self.app.loadshed.gate.snapshot()["p95_latency"])


class SaturationGateHysteresisTests(unittest.TestCase):
    """A hot observation restarts the cooldown (#377 F2).

    The gate used to keep a cooling streak that started before the last hot
    sample, so it reopened on a stale clock; and ``remaining()`` counted from
    the phase change while the reopen counted from the streak, so
    ``Retry-After`` could promise a retry the gate then refused.
    """

    def _gate(self, cooldown: float) -> SaturationGate:
        self.now = [0.0]
        return SaturationGate(
            AdmissionConfig(max_inflight=8, cooldown=cooldown, shed_latency=2.0),
            clock=lambda: self.now[0],
        )

    def _close_the_gate(self, gate) -> None:
        # Four hot samples in a 64-sample window make the p95 hot; one would
        # not, which is exactly why a single slow turn must not flap the gate.
        for _ in range(64):
            gate.observe(9.0)
        self.assertEqual(gate.phase(), SHEDDING)

    def _flush_the_window_cool(self, gate) -> None:
        for _ in range(64):
            gate.observe(0.1)

    def _make_it_hot_again(self, gate) -> None:
        for _ in range(4):
            gate.observe(9.0)
        self.assertEqual(gate.phase(), SHEDDING)

    def test_renewed_heat_restarts_a_ten_second_cooldown(self):
        gate = self._gate(10.0)
        self._close_the_gate(gate)          # t=0
        self._flush_the_window_cool(gate)   # cooling streak starts at 0
        self.now[0] = 5.0
        self._make_it_hot_again(gate)       # renewed heat at 5
        self._flush_the_window_cool(gate)   # cooling again, from 5

        self.now[0] = 10.0
        self.assertEqual(gate.observe(0.1), SHEDDING, "5 s is not the cooldown")
        self.now[0] = 15.0
        self.assertEqual(gate.observe(0.1), OK)

    def test_renewed_heat_restarts_a_thirty_second_cooldown(self):
        gate = self._gate(30.0)
        self._close_the_gate(gate)          # t=0
        self._flush_the_window_cool(gate)   # streak at 0
        self.now[0] = 10.0
        self._make_it_hot_again(gate)       # heat at 10
        self._flush_the_window_cool(gate)   # cooling again, from 10

        self.now[0] = 30.0
        self.assertEqual(gate.observe(0.1), SHEDDING, "20 s is not the cooldown")
        self.now[0] = 40.0
        self.assertEqual(gate.observe(0.1), OK)

    def test_retry_after_and_the_reopen_read_the_same_clock(self):
        gate = self._gate(10.0)
        self._close_the_gate(gate)          # t=0: shedding
        self._flush_the_window_cool(gate)   # streak starts at 0
        self.now[0] = 5.0
        self._make_it_hot_again(gate)       # heat at 5: no streak is running
        self._flush_the_window_cool(gate)   # cooling again, from 5

        self.assertEqual(gate.remaining(), 10.0)
        self.now[0] = 10.0
        self.assertAlmostEqual(gate.remaining(), 5.0)
        self.assertEqual(gate.observe(0.1), SHEDDING)
        self.now[0] = 15.0
        self.assertEqual(gate.observe(0.1), OK)


class SaturationGateCooldownTests(unittest.TestCase):
    """Recovery is governed by the clock, not by the latency window (#377 B1).

    The old gate reset its cooling streak whenever the p95 over a 64-sample
    window was still hot, so a single spike kept it shedding until 24 fast
    samples aged the spike out of the p95 band — on a quiet tenant, minutes of
    shed capacity and a ``Retry-After`` that was not the real recovery time.
    These drive the newest observation and the injected clock directly.
    """

    COOLDOWN = 5.0
    SHED_LATENCY = 100.0

    def setUp(self) -> None:
        self.now = [0.0]
        self.gate = SaturationGate(
            AdmissionConfig(
                max_inflight=8,
                cooldown=self.COOLDOWN,
                shed_latency=self.SHED_LATENCY,
            ),
            clock=lambda: self.now[0],
        )

    def _spike_then_cool(self) -> None:
        # Entry needs three consecutive hot samples; the first two are the
        # outlier guard, the third closes the gate.
        self.assertEqual(self.gate.observe(200.0), OK)
        self.assertEqual(self.gate.observe(200.0), OK)
        self.assertEqual(self.gate.observe(200.0), SHEDDING)
        # The first sub-threshold sample starts the cooling streak at t=0.
        self.assertEqual(self.gate.observe(1.0), SHEDDING)

    def test_two_hot_samples_among_fast_turns_do_not_close_the_gate(self):
        for _ in range(200):
            self.assertEqual(self.gate.observe(0.05), OK)
        self.assertEqual(self.gate.observe(200.0), OK)
        self.assertEqual(self.gate.observe(0.05), OK)
        self.assertEqual(self.gate.observe(200.0), OK)
        self.assertIsNone(self.gate.ceiling(), "a single cold start must not shed the service")
        # Two more consecutive samples complete the three-sample streak.
        self.assertEqual(self.gate.observe(200.0), OK)
        self.assertEqual(self.gate.observe(200.0), SHEDDING)

    def test_one_spike_reopens_after_cooldown_not_after_n_samples(self):
        self._spike_then_cool()
        self.now[0] = self.COOLDOWN - 0.001
        self.assertEqual(
            self.gate.observe(1.0),
            SHEDDING,
            "+cooldown-epsilon is not a full cooldown",
        )
        self.now[0] = self.COOLDOWN
        self.assertEqual(
            self.gate.observe(1.0),
            OK,
            "a full cooldown of sub-threshold latency reopens the gate",
        )
        self.assertIsNone(self.gate.ceiling())

    def test_a_hot_sample_at_the_boundary_restarts_the_cooldown(self):
        self._spike_then_cool()
        self.now[0] = self.COOLDOWN
        self.assertEqual(
            self.gate.observe(200.0),
            SHEDDING,
            "the newest sample is over threshold, so the gate stays shut",
        )
        # The cooling streak restarts at the slow sample's timestamp.
        self.assertEqual(self.gate.observe(1.0), SHEDDING)
        self.now[0] = 2 * self.COOLDOWN - 0.001
        self.assertEqual(self.gate.observe(1.0), SHEDDING)
        self.now[0] = 2 * self.COOLDOWN
        self.assertEqual(self.gate.observe(1.0), OK)

    def test_a_burst_of_fast_samples_inside_the_cooldown_does_not_reopen_early(self):
        self._spike_then_cool()
        self.now[0] = self.COOLDOWN - 0.1
        for _ in range(1000):
            self.assertEqual(self.gate.observe(1.0), SHEDDING)
        self.now[0] = self.COOLDOWN
        self.assertEqual(self.gate.observe(1.0), OK)

    def test_a_quiet_tenant_reopens_on_wall_clock_not_sample_count(self):
        self._spike_then_cool()
        # One turn a minute: the spike is still the only slow sample, and no
        # number of extra samples is needed to age it out of the window.
        self.now[0] = 60.0
        self.assertEqual(
            self.gate.observe(1.0),
            OK,
            "a sparse tenant must reopen once the cooldown has elapsed",
        )

    def test_remaining_is_the_real_cooldown_and_counts_down(self):
        self._spike_then_cool()
        self.assertEqual(self.gate.remaining(), self.COOLDOWN)
        self.now[0] = self.COOLDOWN / 2
        self.assertAlmostEqual(self.gate.remaining(), self.COOLDOWN / 2)
        self.now[0] = self.COOLDOWN
        self.assertEqual(self.gate.remaining(), 0.0)


class AdmissionConfigTests(unittest.TestCase):
    def test_non_finite_numbers_are_a_config_error(self):
        with mock.patch.dict(os.environ, {"LARES_MAX_INFLIGHT": "inf"}):
            with self.assertRaises(ValueError) as raised:
                AdmissionConfig.from_env()
        self.assertIn("LARES_MAX_INFLIGHT", str(raised.exception))

        with mock.patch.dict(os.environ, {"LARES_SHED_LATENCY": "nan"}):
            with self.assertRaises(ValueError) as raised:
                AdmissionConfig.from_env()
        self.assertIn("LARES_SHED_LATENCY", str(raised.exception))


class TenantCapReportingTests(unittest.TestCase):
    def test_the_reported_tenant_cap_follows_the_shed_ceiling(self):
        controller = AdmissionController(
            AdmissionConfig(max_inflight=8, tenant_share=0.5)
        )
        self.assertEqual(controller.snapshot()["tenant_cap"], 4)
        self.assertEqual(controller.snapshot(ceiling=2)["tenant_cap"], 1)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
