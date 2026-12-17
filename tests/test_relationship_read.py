"""#29 follow-up: relationship read model and HTTP route."""

import unittest

from lares.relationships import (
    MAX_EVENT_LIMIT,
    RelationshipQueryError,
    check_event_limit,
    event_view,
)
from lares.service import App

HALF_LIFE = 604800.0


class RelationshipReadUnitTests(unittest.TestCase):
    def test_event_view_decodes_delta_and_tolerates_bad_json(self):
        view = event_view(
            {
                "id": "rev_1",
                "type": "repair",
                "delta_json": '{"trust": 0.1, "tension": -0.2}',
                "source_turn": 5,
                "conversation_id": "conv_a",
                "created_at": 1000.0,
            }
        )
        self.assertEqual(view["delta"], {"trust": 0.1, "tension": -0.2})
        self.assertNotIn("delta_json", view)
        self.assertEqual(
            event_view({"delta_json": "not-json", "type": "conflict"})["delta"], {}
        )
        self.assertEqual(
            event_view({"delta_json": "[1, 2]", "type": "conflict"})["delta"], {}
        )

    def test_event_limit_is_bounded(self):
        self.assertEqual(check_event_limit(0), 0)
        self.assertEqual(check_event_limit(MAX_EVENT_LIMIT), MAX_EVENT_LIMIT)
        for bad in (-1, MAX_EVENT_LIMIT + 1, "nope"):
            with self.subTest(bad=bad):
                with self.assertRaises(RelationshipQueryError):
                    check_event_limit(bad)


class RelationshipReadServiceTests(unittest.TestCase):
    def _app(self, now=1000.0):
        clock = {"now": now}
        app = App(gateway=None, clock=lambda: clock["now"])
        self.addCleanup(app.repo.close)
        character = app.create_character(
            {"card": {"name": "Aurelia", "system_prompt": "You are Aurelia."}}
        )
        return app, character, clock

    def _seed(self, app, character_id):
        app.repo.save_relationship(
            {
                "character_id": character_id,
                "user_id": "keeper",
                "trust": 0.5,
                "intimacy": 0.4,
                "tension": 0.0,
                "updated_at": 1000.0,
            }
        )
        app.repo.apply_event(
            character_id, "keeper", "conflict",
            {"trust": -0.2, "tension": 0.4},
            source_turn=1, conversation_id="conv_a",
        )
        state = app.repo.apply_event(
            character_id, "keeper", "repair",
            {"trust": 0.1, "tension": -0.2},
            source_turn=2, conversation_id="conv_a",
        )
        app.repo.save_relationship({**state, "updated_at": 1000.0})

    def test_get_returns_state_decayed_view_and_decoded_events(self):
        app, character, clock = self._app()
        self._seed(app, character["id"])
        clock["now"] = 1000.0 + HALF_LIFE
        status, payload = app.dispatch(
            "GET", f"/v1/relationships/{character['id']}?user_id=keeper"
        )
        self.assertEqual(status, 200)
        self.assertEqual(payload["character_id"], character["id"])
        self.assertEqual(payload["user_id"], "keeper")
        self.assertAlmostEqual(payload["trust"], 0.4)
        self.assertAlmostEqual(payload["intimacy"], 0.4)
        self.assertAlmostEqual(payload["tension"], 0.2)
        self.assertEqual(payload["as_of"], 1000.0 + HALF_LIFE)
        self.assertAlmostEqual(payload["decayed"]["trust"], 0.2)
        self.assertAlmostEqual(payload["decayed"]["intimacy"], 0.2)
        self.assertAlmostEqual(payload["decayed"]["tension"], 0.1)
        self.assertEqual(payload["events_total"], 2)
        self.assertEqual(payload["event_limit"], 20)
        self.assertEqual(
            [event["type"] for event in payload["events"]],
            ["conflict", "repair"],
        )
        self.assertEqual(
            payload["events"][1]["delta"], {"trust": 0.1, "tension": -0.2}
        )
        for event in payload["events"]:
            self.assertNotIn("delta_json", event)

    def test_limit_caps_recent_events_and_rejects_bad_values(self):
        app, character, _clock = self._app()
        self._seed(app, character["id"])
        status, payload = app.dispatch(
            "GET", f"/v1/relationships/{character['id']}?limit=1"
        )
        self.assertEqual(status, 200)
        self.assertEqual(payload["events_total"], 2)
        self.assertEqual(payload["event_limit"], 1)
        self.assertEqual([event["type"] for event in payload["events"]], ["repair"])
        status, payload = app.dispatch(
            "GET", f"/v1/relationships/{character['id']}?limit=0"
        )
        self.assertEqual(payload["events"], [])
        status, payload = app.dispatch(
            "GET", f"/v1/relationships/{character['id']}?limit={MAX_EVENT_LIMIT + 1}"
        )
        self.assertEqual(status, 400)
        self.assertEqual(payload["error"]["code"], "bad_request")
        status, _payload = app.dispatch(
            "GET", f"/v1/relationships/{character['id']}?limit=nope"
        )
        self.assertEqual(status, 400)

    def test_missing_relationship_is_neutral_and_missing_character_is_404(self):
        app, character, _clock = self._app()
        status, payload = app.dispatch(
            "GET", f"/v1/relationships/{character['id']}?user_id=newcomer"
        )
        self.assertEqual(status, 200)
        self.assertEqual(payload["trust"], 0.0)
        self.assertEqual(payload["intimacy"], 0.0)
        self.assertEqual(payload["tension"], 0.0)
        self.assertEqual(payload["events"], [])
        self.assertEqual(payload["events_total"], 0)
        self.assertIsNone(app.repo.get_relationship(character["id"], "newcomer"))
        self.assertEqual(
            app.repo.list_relationship_events(character["id"], "newcomer"), []
        )
        status, payload = app.dispatch("GET", "/v1/relationships/chr_missing")
        self.assertEqual(status, 404)
        self.assertEqual(payload["error"]["code"], "not_found")



if __name__ == "__main__":
    unittest.main()
