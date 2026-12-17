"""Per-character drift thresholds persist, validate and stay audited (#26)."""

from __future__ import annotations

import unittest

from lares.auth import sign_session
from lares.errors import LaresError
from lares.persona import load_drift, record_drift_reply, set_drift_threshold
from lares.repository import SqliteRepository
from lares.service import App

TERSE = "Yes. Fine. Okay."


class DriftThresholdTests(unittest.TestCase):
    def setUp(self):
        self.app = App()
        self.addCleanup(self.app.repo.close)

    def _seed(self, app, character_id, replies=6):
        stored = app.repo.get_character(character_id)
        for _ in range(replies):
            self.assertTrue(record_drift_reply(stored["card"], TERSE))
        app.repo.save_character(stored)
        return app.get_character(character_id)["drift"]

    def test_set_drift_threshold_validates_and_preserves_history(self):
        card = {}
        for _ in range(6):
            record_drift_reply(card, TERSE)
        before = load_drift(card).to_dict()
        self.assertEqual(set_drift_threshold(card, 1.5), 1.5)
        after = load_drift(card)
        self.assertEqual(after.threshold, 1.5)
        for key in ("baseline_count", "mean", "m2", "std", "samples", "ewma", "alarm", "last_z"):
            self.assertEqual(after.to_dict()[key], before[key], key)
        for bad in (0, 20.1, True, "2", float("nan"), None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                set_drift_threshold(card, bad)
        self.assertEqual(load_drift(card).threshold, 1.5)
        # The persisted threshold participates in the next alarm decision.
        tracker = load_drift(card)
        for _ in range(5):
            tracker.observe("Furthermore, I believe the proposal requires careful consideration.")
        self.assertTrue(tracker.alarm)

    def test_patch_threshold_keeps_baseline_and_audits(self):
        character = self.app.create_character({"name": "Aurelia"})
        before = self._seed(self.app, character["id"])
        self.assertEqual((before["baseline_count"], before["samples"]), (5, 1))
        updated = self.app.update_character(character["id"], {"drift_threshold": 1.25})
        self.assertEqual(updated["drift"]["threshold"], 1.25)
        for key in ("baseline_count", "baseline", "samples", "ewma", "alarm", "features", "z"):
            self.assertEqual(updated["drift"][key], before[key], key)
        payload = self.app.repo.list_events(
            event_type="decision.recorded", limit=5)[0]["payload"]
        self.assertEqual(payload["action"], "character_updated")
        self.assertEqual(payload["subject"], character["id"])
        self.assertEqual(payload["policy_version"], "character-edit/1")
        self.assertEqual(payload["outcome"], "updated")

    def test_patch_rejects_invalid_threshold_without_writing(self):
        character = self.app.create_character({"name": "Aurelia"})
        for bad in (0, 0.09, 20.1, "2", True, None):
            with self.subTest(bad=bad), self.assertRaises(LaresError) as caught:
                self.app.update_character(character["id"], {"drift_threshold": bad})
            self.assertEqual((caught.exception.status, caught.exception.code),
                             (400, "bad_request"))
        self.assertEqual(self.app.get_character(character["id"])["drift"]["threshold"], 2.0)

    def test_patch_threshold_is_tenant_scoped(self):
        app = App(auth_secret="secret")
        self.addCleanup(app.repo.close)
        token_a, _ = sign_session("alice", "secret", tenant_id="tenant-a", roles=("member",))
        token_b, _ = sign_session("bob", "secret", tenant_id="tenant-b", roles=("member",))
        headers_a = {"Authorization": f"Bearer {token_a}"}
        headers_b = {"Authorization": f"Bearer {token_b}"}
        status, character = app.dispatch("POST", "/v1/characters", {"name": "Aurelia"}, headers_a)
        self.assertEqual(status, 201)
        path = f"/v1/characters/{character['id']}"
        status, _ = app.dispatch("PATCH", path, {"drift_threshold": 1.5}, headers_b)
        self.assertEqual(status, 404)
        status, body = app.dispatch("PATCH", path, {"drift_threshold": 1.5}, headers_a)
        self.assertEqual(status, 200)
        self.assertEqual(body["drift"]["threshold"], 1.5)

    def test_sqlite_persists_threshold_with_baseline(self):
        repo = SqliteRepository(":memory:")
        self.addCleanup(repo.close)
        app = App(repository=repo)
        character = app.create_character({"name": "Aurelia"})
        before = self._seed(app, character["id"])
        app.update_character(character["id"], {"drift_threshold": 1.25})
        after = app.get_character(character["id"])["drift"]
        self.assertEqual(after["threshold"], 1.25)
        for key in ("baseline_count", "baseline", "samples", "ewma", "alarm"):
            self.assertEqual(after[key], before[key], key)


if __name__ == "__main__":
    unittest.main()
