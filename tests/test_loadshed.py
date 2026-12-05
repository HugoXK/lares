"""Tests for admission control and the degradation ladder (#60 / P57).

Every assertion here is about a bound that has to hold under pressure: how many
turns run at once, how many one tenant can hold, and where the ladder is
allowed to go. The ladder is driven by an injected clock, so hysteresis is
tested without sleeping.
"""

from __future__ import annotations

import unittest
from typing import Any

from lares.loadshed import (
    PHASES,
    AdmissionConfig,
    AdmissionController,
    DegradationLadder,
    LoadShedder,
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


class AdmissionControllerTests(unittest.TestCase):
    def test_global_cap_sheds_the_rest(self):
        controller = AdmissionController(AdmissionConfig(max_inflight=4, tenant_share=1.0))
        admitted = [controller.try_acquire(f"t{index}") for index in range(6)]
        self.assertEqual(admitted.count(True), 4)
        self.assertEqual(admitted.count(False), 2)
        self.assertEqual(controller.snapshot()["in_flight"], 4)

    def test_one_tenant_cannot_take_the_whole_cap(self):
        controller = AdmissionController(
            AdmissionConfig(max_inflight=10, tenant_share=0.5)
        )
        self.assertEqual(controller.tenant_cap, 5)
        for _ in range(5):
            self.assertTrue(controller.try_acquire("noisy"))
        self.assertFalse(controller.try_acquire("noisy"))
        # The other tenant still gets its share.
        self.assertTrue(controller.try_acquire("quiet"))

    def test_release_frees_both_the_slot_and_the_tenant(self):
        controller = AdmissionController(AdmissionConfig(max_inflight=2, tenant_share=1.0))
        self.assertTrue(controller.try_acquire("a"))
        self.assertTrue(controller.try_acquire("a"))
        self.assertFalse(controller.try_acquire("b"))
        controller.release("a")
        self.assertTrue(controller.try_acquire("b"))
        self.assertEqual(controller.snapshot()["tenants"], {"a": 1, "b": 1})


class LadderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.now = [0.0]
        self.ladder = DegradationLadder(
            AdmissionConfig(cooldown=30.0, latency_threshold=2.0, queue_age_threshold=60.0),
            clock=lambda: self.now[0],
        )

    def test_escalates_in_order_and_never_below_the_floor(self):
        self.ladder.observe(latency=9.0)
        self.assertEqual(self.ladder.phase(), "no_rerank")
        self.ladder.observe(latency=9.0)
        self.assertEqual(self.ladder.phase(), "no_graph")
        self.ladder.observe(latency=9.0)
        self.assertEqual(self.ladder.phase(), "no_graph", "the ladder cannot go past its last rung")
        self.assertEqual(PHASES[-1], "no_graph")

    def test_recovers_only_after_the_cooldown(self):
        self.ladder.observe(latency=9.0)
        self.ladder.observe(latency=9.0)
        self.assertEqual(self.ladder.phase(), "no_graph")
        self.now[0] = 10.0
        # Let the latency window forget the hot samples, then cool down.
        for _ in range(70):
            self.ladder.observe(latency=0.1)
        self.assertEqual(self.ladder.phase(), "no_graph", "cooling down is not recovering")
        self.now[0] = 40.0
        self.ladder.observe(latency=0.1)
        self.assertEqual(self.ladder.phase(), "no_rerank")
        self.now[0] = 75.0
        self.ladder.observe(latency=0.1)
        self.now[0] = 110.0
        self.ladder.observe(latency=0.1)
        self.assertEqual(self.ladder.phase(), "full")

    def test_a_hot_queue_escalates_even_when_latency_is_fine(self):
        self.ladder.observe(latency=0.1, oldest_pending=120.0)
        self.assertEqual(self.ladder.phase(), "no_rerank")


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
        self.assertTrue(self.app.loadshed.admission.try_acquire(tenant))
        try:
            status, payload = self._post()
        finally:
            self.app.loadshed.release(tenant)
        self.assertEqual(status, 429)
        self.assertEqual(payload["code"], "overloaded")
        self.assertEqual(payload["retry_after"], 1)

    def test_the_slot_is_released_so_the_next_turn_succeeds(self):
        status, _payload = self._post()
        self.assertEqual(status, 200)
        status, _payload = self._post()
        self.assertEqual(status, 200)
        self.assertEqual(self.app.loadshed.admission.snapshot()["in_flight"], 0)

    def test_read_routes_stay_available_while_turns_are_shed(self):
        tenant = "default"
        self.assertTrue(self.app.loadshed.admission.try_acquire(tenant))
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
            self.assertEqual(health["degraded"], "full")
        finally:
            self.app.loadshed.release(tenant)

    def test_a_full_slot_set_sheds_rather_than_queueing(self):
        # Cap of two: hold both slots the way two in-flight turns would, then
        # a third turn must be refused instead of waiting for one to finish.
        config = AdmissionConfig(max_inflight=2, tenant_share=1.0)
        self.app.loadshed = LoadShedder(config, clock=self.app._clock, metrics=self.app.metrics)
        for _ in range(2):
            self.assertTrue(self.app.loadshed.admission.try_acquire("default"))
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
        self.assertTrue(self.app.loadshed.admission.try_acquire(tenant))
        try:
            self._post()
        finally:
            self.app.loadshed.release(tenant)
        rendered = self.app.metrics.render()
        self.assertIn("lares_shed_total", rendered)
        self.assertIn("lares_degraded", rendered)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
