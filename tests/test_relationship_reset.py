"""#29: explicit relationship reset, confirmation, tenant scope, and audit."""

import unittest
from unittest import mock

from lares.auth import reset_principal, set_principal
from lares.errors import ApiError
from lares.relationship_reset import MAX_RESET_REASON_CHARS, RELATIONSHIP_RESET_CONFIRMATION
from lares.service import App


class RelationshipResetTests(unittest.TestCase):
    def setUp(self):
        self.app = App(clock=lambda: 2000.0)
        self.addCleanup(self.app.repo.close)
        self.cid = self.app.create_character(
            {"card": {"name": "Aurelia", "system_prompt": "You are Aurelia."}}
        )["id"]
        self.app.repo.save_relationship({
            "character_id": self.cid, "user_id": "keeper", "affinity": 0.8,
            "level": 4, "interactions": 9, "last_interaction_at": 900.0,
            "trust": 0.7, "intimacy": 0.4, "tension": 0.3, "updated_at": 1000.0})

    def reset(self, **overrides):
        values = {"confirm": RELATIONSHIP_RESET_CONFIRMATION,
                  "reason": "user asked to start over", "actor": "u-keeper",
                  "now": 2000.0}
        values.update(overrides)
        return self.app.reset_relationship(self.cid, "keeper", **values)

    def decisions(self):
        return [row["payload"] for row in
                self.app.list_events(event_type="decision.recorded")
                if row["payload"].get("action") == "relationship_reset"]

    def test_reset_clears_state_appends_event_and_audit_record(self):
        result = self.reset()
        state = result["state"]
        keys = ("trust", "intimacy", "tension", "affinity",
                "level", "interactions", "updated_at")
        self.assertEqual([state[key] for key in keys],
                         [0.0, 0.0, 0.0, 0.0, 0, 0, 2000.0])
        self.assertEqual(result["previous"]["trust"], 0.7)
        self.assertEqual(result["delta"],
                         {"trust": -0.7, "intimacy": -0.4, "tension": -0.3})
        stored = self.app.repo.get_relationship(self.cid, "keeper")
        self.assertEqual((stored["trust"], stored["last_interaction_at"]),
                         (0.0, None))
        events = self.app.repo.list_relationship_events(self.cid, "keeper")
        self.assertEqual([(e["id"], e["type"], e["created_at"]) for e in events],
                         [(result["event_id"], "reset", 2000.0)])
        records = self.decisions()
        self.assertEqual(len(records), 1)
        record = records[0]
        self.assertEqual(
            [record[key] for key in ("decision_id", "action", "subject", "actor",
                                     "outcome", "tenant_id", "policy_version",
                                     "model_version", "created_at")],
            [result["decision_id"], "relationship_reset", self.cid, "u-keeper",
             "reset", "default", self.app.policy_version,
             self.app.model_version, 2000.0])
        self.assertEqual(len(record["inputs_hash"]), 64)
        self.assertEqual((record["scores"]["trust_before"],
                          record["scores"]["tension_after"]), (0.7, 0.0))
        self.assertTrue(record["trace_id"])

    def test_unconfirmed_or_malformed_reset_leaves_state_untouched(self):
        bad = ({"confirm": ""}, {"confirm": "reset"}, {"confirm": " RESET "},
               {"confirm": True}, {"confirm": None}, {"reason": ""},
               {"reason": "   "}, {"reason": "x" * (MAX_RESET_REASON_CHARS + 1)},
               {"actor": ""}, {"actor": "a" * 121}, {"now": float("nan")},
               {"now": "later"}, {"now": True})
        for overrides in bad:
            with self.subTest(overrides=overrides):
                with self.assertRaises(ApiError) as caught:
                    self.reset(**overrides)
                self.assertEqual((caught.exception.status, caught.exception.code),
                                 (400, "bad_request"))
        with self.assertRaises(ApiError) as caught:
            self.app.reset_relationship(self.cid, " ", confirm="RESET", reason="why")
        self.assertEqual(caught.exception.status, 400)
        self.assertEqual(self.app.repo.get_relationship(
            self.cid, "keeper")["trust"], 0.7)
        self.assertEqual(self.app.repo.list_relationship_events(self.cid, "keeper"), [])
        self.assertEqual(self.decisions(), [])

    def test_missing_relationship_is_typed_not_found(self):
        with self.assertRaises(ApiError) as caught:
            self.app.reset_relationship(
                self.cid, "stranger", confirm="RESET", reason="no history")
        self.assertEqual((caught.exception.status, caught.exception.code),
                         (404, "not_found"))
        self.assertEqual(self.decisions(), [])
        self.assertIsNone(self.app.repo.get_relationship(self.cid, "stranger"))

    def test_tenant_scope_blocks_foreign_reset_and_audits_owner_tenant(self):
        token = set_principal({"tenant_id": "tenant-a"})
        try:
            cid = self.app.create_character(
                {"card": {"name": "Marek", "system_prompt": "You are Marek."}})["id"]
            self.app.repo.save_relationship({"character_id": cid, "user_id": "keeper",
                                             "trust": 0.6, "updated_at": 1000.0})
        finally:
            reset_principal(token)
        foreign = set_principal({"tenant_id": "tenant-b"})
        try:
            with self.assertRaises(ApiError) as caught:
                self.app.reset_relationship(
                    cid, "keeper", confirm="RESET", reason="not mine")
        finally:
            reset_principal(foreign)
        self.assertEqual(caught.exception.status, 404)
        self.assertEqual(self.app.repo.get_relationship(cid, "keeper")["trust"], 0.6)
        owner = set_principal({"tenant_id": "tenant-a"})
        try:
            result = self.app.reset_relationship(
                cid, "keeper", confirm="RESET", reason="owner correction")
        finally:
            reset_principal(owner)
        self.assertEqual(result["state"]["trust"], 0.0)
        records = self.decisions()
        self.assertEqual((records[-1]["tenant_id"], records[-1]["subject"]),
                         ("tenant-a", cid))

    def test_audit_failure_is_reported_not_faked(self):
        before = self.app.repo.get_relationship(self.cid, "keeper")
        with mock.patch("lares.relationship_reset.record_decision", return_value=None):
            with self.assertRaises(ApiError) as caught:
                self.reset()
        self.assertEqual((caught.exception.status, caught.exception.code),
                         (503, "audit_unavailable"))
        self.assertEqual(self.app.repo.get_relationship(self.cid, "keeper"), before)
        self.assertEqual(self.app.repo.list_relationship_events(self.cid, "keeper"), [])
        self.assertEqual(self.decisions(), [])


if __name__ == "__main__":
    unittest.main()
