import unittest

from lares.auth import reset_principal, set_principal
from lares.errors import ApiError
from lares.proactive import (
    RELATIONSHIP_THRESHOLD_TENSION_PREMIUM,
    RELATIONSHIP_THRESHOLD_TRUST_DISCOUNT,
    Candidate,
    relationship_threshold,
    relationship_utility,
    utility,
)
from lares.repository import InMemoryRepository
from lares.service import App


class ProactiveRelationshipTests(unittest.TestCase):
    def setUp(self):
        self.app = App(repository=InMemoryRepository(), clock=lambda: 10000.0)
        self.character = self.app.create_character(
            {"name": "Aurelia", "description": "An archivist.", "greeting": "Hi."}
        )
        self.payload = {
            "candidates": [{
                "kind": "check_in",
                "relationship_gain": 0.4,
                "event_value": 0.2,
                "interruption_cost": 0.2,
                "cost": 0.1,
            }],
            "state": {"quiet": [0, 0], "sent_today": 0},
            "character_id": self.character["id"],
            "user_id": "keeper",
        }

    def test_utility_adds_bounded_trust_and_subtracts_tension(self):
        base = Candidate("check_in", 0.4, 0.2, 0.2, 0.1, scheduled_at=0.0)
        trusted = Candidate("check_in", 0.4, 0.2, 0.2, 0.1, scheduled_at=0.0,
                            trust=0.8, tension=0.2)
        self.assertAlmostEqual(utility(base), 0.25)
        self.assertAlmostEqual(relationship_utility(trusted), 0.2)
        self.assertAlmostEqual(utility(trusted), 0.45)
        cloned = Candidate("check_in", 0.4, 0.2, 0.2, 0.1, scheduled_at=0.0,
                           trust=5.0, tension=-1.0)
        self.assertAlmostEqual(relationship_utility(cloned), 0.5)

    def test_decision_reads_decayed_state_and_ignores_request_spoofing(self):
        self.app.repo.save_relationship({
            "character_id": self.character["id"], "user_id": "keeper",
            "trust": 0.8, "intimacy": 0.2, "tension": 0.6,
            "updated_at": 10000.0 - 604800.0,
        })
        self.payload["candidates"][0].update({"trust": 1.0, "tension": 0.0})
        result = self.app.decide_proactive(self.payload, now=10000.0)
        self.assertEqual(result["relationship"],
                         {"trust": 0.4, "tension": 0.3})
        self.assertAlmostEqual(result["utilities"][0]["relationship"], -0.1)
        self.assertAlmostEqual(result["utilities"][0]["utility"], 0.15)
        self.assertEqual(result["selected"][0]["kind"], "check_in")
        root = self.app.repo.list_turn_traces()[-1]["spans"][-1]
        self.assertEqual(
            (root["attributes"]["relationship_trust"],
             root["attributes"]["relationship_tension"]),
            (0.4, 0.3),
        )

    def test_relationship_threshold_is_neutral_bounded_and_deterministic(self):
        self.assertEqual(relationship_threshold(0.1), 0.1)
        self.assertAlmostEqual(
            relationship_threshold(0.1, trust=1.0),
            0.1 - RELATIONSHIP_THRESHOLD_TRUST_DISCOUNT,
        )
        self.assertAlmostEqual(
            relationship_threshold(0.1, tension=1.0),
            0.1 + RELATIONSHIP_THRESHOLD_TENSION_PREMIUM,
        )
        self.assertAlmostEqual(
            relationship_threshold(0.1, trust=0.8, tension=0.4), 0.12
        )
        self.assertEqual(
            relationship_threshold(0.1, trust=9.0, tension=-3.0),
            relationship_threshold(0.1, trust=1.0, tension=0.0),
        )
        first = relationship_threshold(0.2, trust=0.3, tension=0.7)
        self.assertEqual(
            first, relationship_threshold(0.2, trust=0.3, tension=0.7)
        )
        self.assertGreater(first, 0.2)

    def test_effective_threshold_changes_with_relationship_and_is_audited(self):
        payload = {
            **self.payload,
            "state": {"quiet": [0, 0], "sent_today": 0, "threshold": 0.1},
            "candidates": [{
                "kind": "check_in", "relationship_gain": 0.0,
                "event_value": 0.0, "interruption_cost": 0.1, "cost": 0.2,
            }],
        }
        self.app.repo.save_relationship({
            "character_id": self.character["id"], "user_id": "keeper",
            "trust": 0.8, "intimacy": 0.0, "tension": 0.0,
            "updated_at": 10000.0,
        })
        trusted = self.app.decide_proactive(payload, now=10000.0)
        self.assertAlmostEqual(trusted["threshold"], 0.06)
        self.assertEqual(trusted["selected"][0]["kind"], "check_in")
        self.assertAlmostEqual(trusted["utilities"][0]["utility"], 0.15)
        root = next(
            span for trace in self.app.repo.list_turn_traces()
            for span in trace["spans"]
            if span["attributes"].get("relationship_trust") == 0.8
        )
        self.assertEqual(root["attributes"]["threshold"], 0.06)

        self.app.repo.save_relationship({
            "character_id": self.character["id"], "user_id": "keeper",
            "trust": 0.0, "intimacy": 0.0, "tension": 0.8,
            "updated_at": 10000.0,
        })
        payload["candidates"][0]["relationship_gain"] = 1.0
        tense = self.app.decide_proactive(payload, now=10000.0)
        self.assertAlmostEqual(tense["threshold"], 0.22)
        self.assertEqual(tense["selected"], [])
        self.assertEqual(tense["restraint"][0]["reason"],
                         "utility_below_floor")
        root = next(
            span for trace in self.app.repo.list_turn_traces()
            for span in trace["spans"]
            if span["attributes"].get("relationship_tension") == 0.8
        )
        self.assertEqual(root["attributes"]["threshold"], 0.22)

    def test_high_tension_suppresses_and_trust_can_pass_the_floor(self):
        self.app.repo.save_relationship({
            "character_id": self.character["id"], "user_id": "keeper",
            "trust": 0.0, "intimacy": 0.0, "tension": 0.8,
            "updated_at": 10000.0,
        })
        suppressed = self.app.decide_proactive(self.payload, now=10000.0)
        self.assertEqual(suppressed["selected"], [])
        self.assertEqual(suppressed["restraint"][0]["reason"],
                         "utility_below_floor")
        self.app.repo.save_relationship({
            "character_id": self.character["id"], "user_id": "keeper",
            "trust": 0.8, "intimacy": 0.0, "tension": 0.0,
            "updated_at": 10000.0,
        })
        self.payload["state"]["threshold"] = 0.1
        self.payload["candidates"][0].update({
            "relationship_gain": 0.0, "event_value": 0.0,
            "interruption_cost": 0.1, "cost": 0.1,
        })
        lifted = self.app.decide_proactive(self.payload, now=10000.0)
        self.assertEqual(lifted["selected"][0]["kind"], "check_in")
        self.assertAlmostEqual(lifted["utilities"][0]["utility"], 0.2)


    def test_other_users_relationship_is_refused(self):
        token = set_principal({
            "sub": "alice", "tenant_id": "default",
            "roles": ["member"], "mode": "session",
        })
        self.addCleanup(reset_principal, token)
        self.app.repo.save_relationship({
            "character_id": self.character["id"], "user_id": "keeper",
            "trust": 0.8, "intimacy": 0.0, "tension": 0.1,
            "updated_at": 10000.0,
        })
        with self.assertRaises(ApiError) as caught:
            self.app.decide_proactive(self.payload, now=10000.0)
        self.assertEqual(
            (caught.exception.status, caught.exception.code),
            (403, "subject_mismatch"))

    def test_admin_may_read_other_users_relationship(self):
        token = set_principal({
            "sub": "operator", "tenant_id": "default",
            "roles": ["admin"], "mode": "static",
        })
        self.addCleanup(reset_principal, token)
        self.app.repo.save_relationship({
            "character_id": self.character["id"], "user_id": "keeper",
            "trust": 0.8, "intimacy": 0.0, "tension": 0.1,
            "updated_at": 10000.0,
        })
        result = self.app.decide_proactive(self.payload, now=10000.0)
        self.assertEqual(result["relationship"],
                         {"trust": 0.8, "tension": 0.1})


if __name__ == "__main__":
    unittest.main()
