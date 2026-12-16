"""Contradictory canon is refused with rule ids and can be resolved (#25)."""

from __future__ import annotations

import unittest

from lares.errors import ApiError, LaresError
from lares.repository import SqliteRepository
from lares.service import App


class CanonConflictTests(unittest.TestCase):
    def setUp(self):
        self.app = App()
        self.addCleanup(self.app.repo.close)

    def test_create_refuses_contradictory_native_canon(self):
        status, payload = self.app.dispatch("POST", "/v1/characters", {
            "name": "Aurelia",
            "canon": ["must_mention: Aurelia", "must_not_contain: aurelia"],
        })
        self.assertEqual(status, 422)
        self.assertEqual(payload["error"]["code"], "canon_conflict")
        self.assertEqual(payload["error"]["rule_ids"],
                         ["must_mention:Aurelia", "must_not_contain:aurelia"])
        self.assertEqual(self.app.repo.list_characters(), [])

    def test_patch_conflict_and_body_errors_leave_character_unchanged(self):
        character = self.app.create_character({"name": "Aurelia", "canon": ["must_mention: Aurelia"]})
        with self.assertRaises(ApiError) as caught:
            self.app.update_character(character["id"], {
                "canon": ["must_mention: Aurelia", "must_not_contain: aurelia"]})
        error = caught.exception
        self.assertEqual((error.status, error.code), (422, "canon_conflict"))
        self.assertEqual(error.extra["rule_ids"],
                         ["must_mention:Aurelia", "must_not_contain:aurelia"])
        self.assertEqual(self.app.get_character(character["id"])["persona"]["canon"],
                         ["must_mention: Aurelia"])
        for body in ({}, {"card": {}}, {"name": " "}):
            with self.subTest(body=body), self.assertRaises(LaresError) as caught:
                self.app.update_character(character["id"], body)
            self.assertEqual((caught.exception.status, caught.exception.code),
                             (400, "bad_request"))
        with self.assertRaises(ApiError) as caught:
            self.app.update_character("lar_missing", {"canon": []})
        self.assertEqual(caught.exception.status, 404)

    def test_sqlite_patch_resolves_conflict_audits_and_persists(self):
        repo = SqliteRepository(":memory:")
        self.addCleanup(repo.close)
        app = App(repository=repo)
        character = app.create_character(
            {"name": "Aurelia", "canon": ["must_mention: Aurelia", "must_not_contain: AI"]})
        updated = app.update_character(character["id"], {
            "canon": ["must_mention: Aurelia"], "greeting": "Back again."})
        self.assertEqual(updated["persona"]["canon"], ["must_mention: Aurelia"])
        self.assertEqual(updated["persona"]["greeting"], "Back again.")
        self.assertEqual(
            app.get_character(character["id"])["persona"]["canon"],
            ["must_mention: Aurelia"])
        payload = repo.list_events(
            event_type="decision.recorded", limit=5)[0]["payload"]
        self.assertEqual(payload["action"], "character_updated")
        self.assertEqual(payload["policy_version"], "character-edit/1")
        self.assertEqual(payload["outcome"], "updated")
