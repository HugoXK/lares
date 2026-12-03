"""A scorer that returns garbage must not cost the turn (#291 follow-up).

``ground_reply`` raises on some failures and returns a malformed structure on
others; the #291 guard only covered the first kind, so a record without
``citations`` blew up after the row was stored (HTTP 500, no reply). The
boundary now degrades it the same way a raising scorer is degraded.
"""

import json
import unittest

from test_app import make_app

from lares.service import GROUNDING_RECORD_FIELDS, _servable_grounding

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

    def _with_scorer_raising(self, call):
        from lares import service as service_module

        real = service_module.ground_reply

        def explode(*args, **kwargs):
            raise RuntimeError("scorer exploded")

        service_module.ground_reply = explode
        try:
            return call()
        finally:
            service_module.ground_reply = real

    def _failed_total(self):
        return sum(
            float(line.rsplit(" ", 1)[1])
            for line in self.app.metrics.render().splitlines()
            if line.startswith("lares_grounding_failed_total")
            and not line.startswith("#")
        )

    def _post(self, record):
        path = f"/v1/conversations/{self.conversation['id']}/messages"
        return self._with_scorer_returning(
            record, lambda: self.app.dispatch("POST", path, {"text": "Do I like tea?"})
        )

    def _assert_degraded(self, status, reply, before, failures_before):
        self.assertEqual(status, 200)
        self.assertEqual(reply["grounding"]["status"], "unavailable")
        self.assertEqual(reply["citations"], [])
        self.assertEqual(
            (
                reply["grounding"]["claims"],
                reply["grounding"]["supported"],
                reply["grounding"]["unsupported"],
                reply["grounding"]["support_rate"],
                reply["grounding"]["sentences"],
            ),
            (0, 0, 0, 0.0, []),
        )
        self.assertEqual(
            (reply["grounding"]["threshold"], reply["grounding"]["ambiguous_floor"]),
            (0.6, 0.3),
        )
        self.assertEqual(
            self._failed_total() - failures_before,
            1,
            "one failed-scorer increment per degraded turn",
        )
        after = len(self.app.list_messages(self.conversation["id"]))
        self.assertEqual(after - before, 2, "one user row and one delivered row")

    def test_a_record_without_citations_still_delivers_the_turn(self):
        failures_before = self._failed_total()
        before = len(self.app.list_messages(self.conversation["id"]))
        status, reply = self._post({"grounding": dict(GROUNDING)})
        self._assert_degraded(status, reply, before, failures_before)

    def test_a_non_dict_citation_still_delivers_the_turn(self):
        failures_before = self._failed_total()
        before = len(self.app.list_messages(self.conversation["id"]))
        record = {"citations": ["not-a-citation"], "grounding": dict(GROUNDING)}
        status, reply = self._post(record)
        self._assert_degraded(status, reply, before, failures_before)

    def test_a_non_object_grounding_matches_the_served_schema(self):
        _, spec = self.app.dispatch("GET", "/openapi.json")
        served = set(spec["components"]["schemas"]["Grounding"]["properties"])
        failures_before = self._failed_total()
        before = len(self.app.list_messages(self.conversation["id"]))
        status, reply = self._post({"citations": [], "grounding": "boom"})
        self._assert_degraded(status, reply, before, failures_before)
        self.assertEqual(set(reply["grounding"]), served)
        self.assertNotIn("boom", json.dumps(reply))

    def test_a_raising_scorer_counts_one_failure_like_a_malformed_one(self):
        failures_before = self._failed_total()
        before = len(self.app.list_messages(self.conversation["id"]))
        status, reply = self._with_scorer_raising(
            lambda: self.app.dispatch(
                "POST",
                f"/v1/conversations/{self.conversation['id']}/messages",
                {"text": "Do I like tea?"},
            )
        )
        self._assert_degraded(status, reply, before, failures_before)

    def test_a_malformed_record_does_not_break_the_stream(self):
        failures_before = self._failed_total()
        before = len(self.app.list_messages(self.conversation["id"]))
        events = self._with_scorer_returning(
            {"grounding": dict(GROUNDING)},
            lambda: list(
                self.app.stream_message(
                    self.conversation["id"], {"text": "Do I like tea?"}
                ).events
            ),
        )
        done = [event for event in events if event["event"] == "done"][-1]
        self._assert_degraded(200, done["payload"], before, failures_before)

    def test_a_valid_empty_citation_record_keeps_its_status(self):
        failures_before = self._failed_total()
        record = {"citations": [], "grounding": dict(GROUNDING, status="no_claims")}
        status, reply = self._post(record)
        self.assertEqual(status, 200)
        self.assertEqual(reply["grounding"]["status"], "no_claims")
        self.assertEqual(reply["citations"], [])
        self.assertEqual(reply["grounding"]["sentences"], [])
        self.assertEqual(self._failed_total(), failures_before)

    def test_a_valid_empty_citation_stream_keeps_its_status(self):
        failures_before = self._failed_total()
        record = {"citations": [], "grounding": dict(GROUNDING, status="no_claims")}
        events = self._with_scorer_returning(
            record,
            lambda: list(
                self.app.stream_message(
                    self.conversation["id"], {"text": "Do I like tea?"}
                ).events
            ),
        )
        done = [event for event in events if event["event"] == "done"][-1]
        self.assertEqual(done["payload"]["grounding"]["status"], "no_claims")
        self.assertEqual(done["payload"]["citations"], [])
        self.assertEqual(done["payload"]["grounding"]["sentences"], [])
        self.assertEqual(self._failed_total(), failures_before)

    def test_servable_grounding_truth_table(self):
        base = {"citations": [], "grounding": dict(GROUNDING)}
        self.assertTrue(_servable_grounding(base))
        for field in sorted(GROUNDING_RECORD_FIELDS):
            grounding = {
                key: value for key, value in GROUNDING.items() if key != field
            }
            with self.subTest(missing=field):
                self.assertFalse(
                    _servable_grounding({"citations": [], "grounding": grounding})
                )
        for status in ("scored", "", None):
            with self.subTest(status=status):
                self.assertFalse(
                    _servable_grounding(
                        {"citations": [], "grounding": dict(GROUNDING, status=status)}
                    )
                )
        self.assertFalse(
            _servable_grounding(
                {"citations": [], "grounding": dict(GROUNDING, sentences="not-a-list")}
            )
        )
