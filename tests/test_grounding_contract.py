"""A scorer that returns garbage must not cost the turn (#291 follow-up).

``ground_reply`` raises on some failures and returns a malformed structure on
others; the #291 guard only covered the first kind, so a record without
``citations`` blew up after the row was stored (HTTP 500, no reply). The
boundary now degrades it the same way a raising scorer is degraded.
"""

import json
import unittest

from test_app import make_app

GROUNDING = {
    "decision_id": None, "input_hash": None, "policy": "token-coverage",
    "policy_version": "4", "model": "none", "threshold": 0.6,
    "ambiguous_floor": 0.3, "status": "grounded", "claims": 0, "supported": 0,
    "unsupported": 0, "support_rate": 0.0, "sentences": [],
}


class MalformedGroundingTests(unittest.TestCase):
    def setUp(self):
        self.app, _, self.conversation = make_app()
        self.app.post_message(self.conversation["id"], {"text": "I prefer tea."})

    def _with_scorer_returning(self, record, call):
        from lares import service as service_module

        real = service_module.ground_reply
        service_module.ground_reply = lambda *args, **kwargs: record
        try:
            return call()
        finally:
            service_module.ground_reply = real

    def _post(self, record):
        path = f"/v1/conversations/{self.conversation['id']}/messages"
        return self._with_scorer_returning(
            record, lambda: self.app.dispatch("POST", path, {"text": "Do I like tea?"})
        )

    def _assert_degraded(self, status, reply, before):
        self.assertEqual(status, 200)
        self.assertEqual(reply["grounding"]["status"], "unavailable")
        self.assertEqual(reply["citations"], [])
        self.assertEqual(
            (reply["grounding"]["threshold"], reply["grounding"]["ambiguous_floor"]),
            (0.6, 0.3),
        )
        after = len(self.app.list_messages(self.conversation["id"]))
        self.assertEqual(after - before, 2, "one user row and one delivered row")

    def test_a_record_without_citations_still_delivers_the_turn(self):
        before = len(self.app.list_messages(self.conversation["id"]))
        self._assert_degraded(*self._post({"grounding": dict(GROUNDING)}), before)

    def test_a_non_dict_citation_still_delivers_the_turn(self):
        before = len(self.app.list_messages(self.conversation["id"]))
        record = {"citations": ["not-a-citation"], "grounding": dict(GROUNDING)}
        self._assert_degraded(*self._post(record), before)

    def test_a_non_object_grounding_matches_the_served_schema(self):
        _, spec = self.app.dispatch("GET", "/openapi.json")
        served = set(spec["components"]["schemas"]["Grounding"]["properties"])
        before = len(self.app.list_messages(self.conversation["id"]))
        status, reply = self._post({"citations": [], "grounding": "boom"})
        self._assert_degraded(status, reply, before)
        self.assertEqual(set(reply["grounding"]), served)
        self.assertNotIn("boom", json.dumps(reply))

    def test_a_malformed_record_does_not_break_the_stream(self):
        before = len(self.app.list_messages(self.conversation["id"]))
        events = self._with_scorer_returning(
            {"grounding": dict(GROUNDING)},
            lambda: list(self.app.stream_message(
                self.conversation["id"], {"text": "Do I like tea?"}
            ).events),
        )
        done = [event for event in events if event["event"] == "done"][-1]
        self.assertEqual(done["payload"]["grounding"]["status"], "unavailable")
        self.assertEqual(done["payload"]["citations"], [])
        after = len(self.app.list_messages(self.conversation["id"]))
        self.assertEqual(after - before, 2, "one user row and one done row")

