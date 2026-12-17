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

    def test_empty_console_save_preserves_structured_canon(self):
        rules = {"must_mention": ["Aurelia"], "must_not_contain": ["AI"]}
        repo = SqliteRepository(":memory:")
        self.addCleanup(repo.close)
        app = App(repository=repo)
        character = app.create_character({"card": {
            "name": "Aurelia", "system_prompt": "You are Aurelia.",
            "canon": rules,
        }})
        before = app.get_character(character["id"])
        self.assertEqual(before["persona"]["canon"], [])
        self.assertEqual(before["persona"]["canon_rules"], rules)
        versions_before = len(repo.list_persona_versions(character["id"]))

        # The console edit form renders an empty textarea for structured canon
        # and PATCHes exactly {"canon": []}; that must be a no-op.
        unchanged = app.update_character(character["id"], {"canon": []})
        self.assertEqual(unchanged["persona"]["canon"], [])
        self.assertEqual(unchanged["persona"]["canon_rules"], rules)
        stored = repo.get_character(character["id"])["card"]
        self.assertEqual(stored["canon"], rules)
        self.assertEqual(len(repo.list_persona_versions(character["id"])),
                         versions_before)

        # An unrelated edit alongside the empty canon still preserves rules
        # and counts structured items in the audit record.
        updated = app.update_character(character["id"], {
            "canon": [], "greeting": "Back again.",
        })
        self.assertEqual(updated["persona"]["canon"], [])
        self.assertEqual(updated["persona"]["canon_rules"], rules)
        self.assertEqual(updated["persona"]["greeting"], "Back again.")
        payload = repo.list_events(
            event_type="decision.recorded", limit=1)[0]["payload"]
        self.assertEqual(payload["scores"]["canon_items"], 2.0)

    def test_non_empty_canon_replaces_structured_canon(self):
        rules = {"must_mention": ["Aurelia"]}
        character = self.app.create_character({"card": {
            "name": "Aurelia", "system_prompt": "You are Aurelia.",
            "canon": rules,
        }})
        updated = self.app.update_character(character["id"], {
            "canon": ["must_mention: Aurelia"],
        })
        self.assertEqual(updated["persona"]["canon"], ["must_mention: Aurelia"])
        self.assertEqual(updated["persona"]["canon_rules"], {})
        stored = self.app.repo.get_character(character["id"])["card"]
        self.assertEqual(stored["canon"], ["must_mention: Aurelia"])
        self.assertNotIn("canon_rules", stored)
