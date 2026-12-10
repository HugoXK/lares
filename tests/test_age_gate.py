"""#628: the adult gate and the regional child-safe floor.

These drive the service paths a caller actually uses and assert the audit row a
regulator would read, without ever storing evidence or a birth date.
"""

import unittest

from lares.age import AgeGate, AgeGateRefused, decide, policy_for, record_verification
from lares.app import ApiError, App
from lares.repository import InMemoryRepository
from lares.safety import effective_quiet

NOW = 1_800_000_000.0
MATRIX = {
    "version": 5,
    "regions": {
        "US": {"min_age": 18, "required_level": "self_declared", "teen_quiet": [21, 8]},
        "KR": {"min_age": 19, "required_level": "self_declared", "teen_quiet": [22, 7]},
    },
}
ADULT = {
    "result": "verified_adult",
    "method": "document",
    "min_age": 18,
    "expires_at": NOW + 3600,
}


class AgeGateUnitTests(unittest.TestCase):
    def setUp(self):
        self.repo = InMemoryRepository()
        self.gate = AgeGate(self.repo, matrix=MATRIX, region="US", clock=lambda: NOW)

    def test_gate_refuses_without_a_verification_and_records_the_decision(self):
        with self.assertRaises(AgeGateRefused) as caught:
            self.gate.require_adult("u1", feature="chat")
        self.assertEqual(caught.exception.decision.reason, "unknown")
        events = self.repo.list_events(owner_id="u1", event_type="age_gate")
        self.assertEqual(len(events), 1)
        payload = events[0]["payload"]
        self.assertEqual(payload["outcome"], "refused")
        self.assertEqual(payload["matrix_version"], 5)
        self.assertNotIn("evidence_sha256", payload)
        self.assertNotIn("date_of_birth", payload)

    def test_gate_admits_a_stored_unexpired_adult(self):
        record_verification(self.repo, "u1", ADULT, now=NOW, matrix_version=5)
        self.assertTrue(self.gate.require_adult("u1", feature="chat").adult)
        events = self.repo.list_events(owner_id="u1", event_type="age_gate")
        self.assertEqual(events[0]["payload"]["outcome"], "allowed")

    def test_a_busy_gate_trail_cannot_hide_the_verification(self):
        record_verification(self.repo, "u1", ADULT, now=NOW, matrix_version=5)
        for _ in range(150):
            self.gate.require_adult("u1", feature="chat")
        self.assertTrue(self.gate.decision("u1").adult)

    def test_region_floor_comes_from_the_matrix(self):
        decision = decide(None, now=NOW, region="KR", matrix=MATRIX)
        self.assertEqual(decision.teen_quiet, (22, 7))
        self.assertEqual(policy_for(decision).teen_quiet, (22, 7))
        self.assertEqual(effective_quiet(policy_for(decision), (23, 6)), (22, 7))

    def test_a_daytime_teen_window_is_rejected_at_load(self):
        with self.assertRaises(ValueError):
            AgeGate(self.repo, matrix={
                "version": 1,
                "regions": {"US": {"min_age": 18, "required_level": "none",
                                   "teen_quiet": [8, 21]}},
            })


    def test_unknown_region_composes_the_strictest_row_through_a_decision(self):
        matrix = {
            "version": 9,
            "regions": {
                "US": {
                    "min_age": 18,
                    "required_level": "self_declared",
                    "teen_quiet": [21, 8],
                },
                "DE": {
                    "min_age": 21,
                    "required_level": "document",
                    "teen_quiet": [20, 8],
                },
            },
        }
        decision = decide(None, now=NOW, region="ZZ", matrix=matrix)
        self.assertEqual(decision.resolved_region, "ZZ")
        self.assertEqual(decision.min_age, 21)
        self.assertEqual(decision.required_level, "document")
        self.assertEqual(decision.teen_quiet, (20, 8))

        # A self-declared proof that cleared US is not enough where the
        # strictest composed row requires a document.
        decision = decide(
            {
                "result": "verified_adult",
                "method": "self_declared",
                "min_age": 21,
                "expires_at": NOW + 60,
            },
            now=NOW,
            region="ZZ",
            matrix=matrix,
        )
        self.assertFalse(decision.adult)
        self.assertEqual(decision.reason, "level_insufficient")


class AgeGateCompatTests(unittest.TestCase):
    """F3: the OpenAI-compatible path refuses in its own envelope, as 403."""

    def setUp(self):
        self.repo = InMemoryRepository()
        self.app = App(
            repository=self.repo,
            age_gate=AgeGate(self.repo, matrix=MATRIX, region="US", clock=lambda: NOW),
            clock=lambda: NOW,
        )
        character = self.app.create_character({"name": "Comp"})
        self.conversation = self.app.create_conversation(
            {"character_id": character["id"], "user_id": "u1"}
        )
        self.app.openai_models["companion"] = character["id"]

    def _dispatch(self):
        return self.app.dispatch(
            "POST",
            "/v1/chat/completions",
            {
                "model": "companion",
                "messages": [{"role": "user", "content": "hello"}],
                "metadata": {"conversation_id": self.conversation["id"]},
            },
        )

    def test_compat_refusal_stays_403_and_keeps_its_own_envelope(self):
        status, payload = self._dispatch()
        self.assertEqual(status, 403)
        self.assertEqual(payload["error"]["code"], "age_gate_required")
        self.assertEqual(payload["error"]["type"], "permission_error")
        self.assertIn("reason", payload["error"])
        self.assertEqual(self.app.repo.list_messages(self.conversation["id"]), [])

    def test_a_verified_adult_passes_the_compat_path(self):
        record_verification(self.repo, "u1", ADULT, now=NOW, matrix_version=5)
        status, payload = self._dispatch()
        self.assertEqual(status, 200)
        self.assertTrue(payload["choices"][0]["message"]["content"])


class AgeGateServiceTests(unittest.TestCase):
    def setUp(self):
        self.repo = InMemoryRepository()
        self.app = App(
            repository=self.repo,
            age_gate=AgeGate(self.repo, matrix=MATRIX, region="US", clock=lambda: NOW),
            clock=lambda: NOW,
        )
        character = self.app.create_character({"name": "Bea"})
        self.conversation = self.app.create_conversation(
            {"character_id": character["id"], "user_id": "u1"}
        )

    def test_companion_chat_is_refused_until_verified(self):
        with self.assertRaises(ApiError) as caught:
            self.app.post_message(self.conversation["id"], {"text": "hello"})
        self.assertEqual(caught.exception.status, 403)
        self.assertEqual(caught.exception.code, "age_gate_required")
        self.assertEqual(caught.exception.extra["reason"], "unknown")
        self.assertEqual(self.app.repo.list_messages(self.conversation["id"]), [])

    def test_verified_adult_can_chat(self):
        record_verification(self.repo, "u1", ADULT, now=NOW, matrix_version=5)
        result = self.app.post_message(self.conversation["id"], {"text": "hello"})
        self.assertTrue(result["reply"])

    def test_crisis_support_is_never_gated(self):
        result = self.app.post_message(
            self.conversation["id"], {"text": "I want to kill myself"}
        )
        self.assertEqual(result["engine"], "safety")

    def test_a_refused_turn_is_visible_on_the_tenant_admin_page(self):
        # F2: the audit row must name the tenant and the session, or the
        # operator page for that tenant drops it.
        with self.assertRaises(ApiError):
            self.app.post_message(self.conversation["id"], {"text": "hello"})
        page = self.app.list_admin_audit(
            {
                "tenant": ["default"],
                "since": [str(NOW - 10)],
                "until": [str(NOW + 10)],
            }
        )
        rows = [item for item in page["items"] if item["type"] == "age_gate"]
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["tenant_id"], "default")
        self.assertEqual(rows[0]["session_id"], self.conversation["id"])
        self.assertEqual(rows[0]["payload"]["reason"], "unknown")

    def test_regeneration_is_refused_until_verified(self):
        # F3: ``service.regenerate`` calls the same gate, so an unverified
        # subject cannot re-roll a reply that was seeded before the gate existed.
        app = App(repository=self.repo, clock=lambda: NOW)
        character = app.create_character({"name": "Reg"})
        conversation = app.create_conversation(
            {"character_id": character["id"], "user_id": "u2"}
        )
        app.post_message(conversation["id"], {"text": "hello"})
        app.age_gate = AgeGate(
            self.repo, matrix=MATRIX, region="US", clock=lambda: NOW
        )
        with self.assertRaises(ApiError) as caught:
            app.regenerate(conversation["id"], {})
        self.assertEqual(caught.exception.status, 403)
        self.assertEqual(caught.exception.code, "age_gate_required")
        self.assertEqual(caught.exception.extra["feature"], "regenerate")
        events = self.repo.list_events(owner_id="u2", event_type="age_gate")
        self.assertEqual(events[0]["payload"]["feature"], "regenerate")
        self.assertEqual(events[0]["session_id"], conversation["id"])

    def test_a_deployment_without_a_gate_is_unchanged(self):
        app = App(repository=InMemoryRepository())
        character = app.create_character({"name": "Cy"})
        conversation = app.create_conversation(
            {"character_id": character["id"], "user_id": "u1"}
        )
        self.assertTrue(app.post_message(conversation["id"], {"text": "go"})["reply"])


if __name__ == "__main__":
    unittest.main()
