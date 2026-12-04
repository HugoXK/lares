"""A scorer that returns garbage must not cost the turn (#291 follow-up).

``ground_reply`` raises on some failures and returns a malformed structure on
others; the #291 guard only covered the first kind, so a record without
``citations`` blew up after the row was stored (HTTP 500, no reply). The
boundary now degrades it the same way a raising scorer is degraded.
"""

import http.client
import json
import threading
import unittest
from unittest import mock

from test_app import make_app

from lares.app import App
from lares.server import LaresServer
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


class NonJsonGroundingTests(unittest.TestCase):
    """#294 F3: a value JSON cannot encode must degrade, never drop the socket.

    The #291 guard checked the record's shape only, so a set, bytes, NaN or a
    custom object reached ``json.dumps`` inside the HTTP writer and the client
    saw ``RemoteDisconnected`` after the reply row was already stored.
    """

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
        self.assertEqual(self._failed_total() - failures_before, 1)
        self.assertEqual(len(self.app.list_messages(self.conversation["id"])) - before, 2)
        # The guard degraded the record: the encoder projection must never be
        # the thing that saved this response.
        self.assertNotIn("unserializable", json.dumps(reply))

    def test_a_set_threshold_degrades_instead_of_reaching_the_encoder(self):
        failures_before = self._failed_total()
        before = len(self.app.list_messages(self.conversation["id"]))
        record = {"citations": [], "grounding": dict(GROUNDING, threshold={1, 2})}
        status, reply = self._post(record)
        self._assert_degraded(status, reply, before, failures_before)

    def test_a_nan_threshold_is_not_servable_strict_json(self):
        failures_before = self._failed_total()
        before = len(self.app.list_messages(self.conversation["id"]))
        record = {
            "citations": [],
            "grounding": dict(GROUNDING, threshold=float("nan")),
        }
        status, reply = self._post(record)
        self._assert_degraded(status, reply, before, failures_before)

    def test_a_non_json_citation_value_degrades(self):
        failures_before = self._failed_total()
        before = len(self.app.list_messages(self.conversation["id"]))
        record = {
            "citations": [{"memory_id": "m1", "score": {0.1, 0.2}}],
            "grounding": dict(GROUNDING),
        }
        status, reply = self._post(record)
        self._assert_degraded(status, reply, before, failures_before)

    def test_servable_grounding_rejects_values_json_cannot_encode(self):
        for value in ({1, 2}, b"bytes", float("nan"), object()):
            with self.subTest(value=type(value).__name__):
                self.assertFalse(
                    _servable_grounding(
                        {
                            "citations": [],
                            "grounding": dict(GROUNDING, threshold=value),
                        }
                    )
                )
        self.assertFalse(
            _servable_grounding(
                {
                    "citations": [{"score": {0.1}}],
                    "grounding": dict(GROUNDING),
                }
            )
        )


class NonJsonGroundingServerTests(unittest.TestCase):
    """The real HTTP path for #294 F3: a non-JSON record must not cost a turn.

    The in-process guard test cannot prove this: ``dispatch`` returns a dict and
    never reaches ``json.dumps``, which is where the client lost its connection.
    """

    def setUp(self):
        self.server = LaresServer(App(), port=0)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.port = self.server.server_address[1]
        status, character = self._request(
            "POST",
            "/v1/characters",
            {
                "name": "Aurelia",
                "description": "A quiet archivist.",
                "personality": "Warm.",
                "system_prompt": "You are Aurelia.",
                "greeting": "You're back.",
            },
        )
        self.assertEqual(status, 201)
        status, conversation = self._request(
            "POST", "/v1/conversations", {"character_id": character["id"]}
        )
        self.assertEqual(status, 201)
        self.character = character
        self.conversation = conversation

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)

    def _request(self, method, path, body=None, headers=None):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        request_headers = dict(headers or {})
        payload = None
        if body is not None:
            request_headers.setdefault("Content-Type", "application/json")
            payload = json.dumps(body)
        connection.request(method, path, body=payload, headers=request_headers)
        response = connection.getresponse()
        raw = response.read()
        status = response.status
        connection.close()
        parsed = json.loads(raw.decode("utf-8")) if raw and raw[:1] in b"{[" else raw.decode("utf-8")
        return status, parsed

    def _post_message(self, record):
        from lares import service as service_module

        real = service_module.ground_reply
        service_module.ground_reply = lambda *args, **kwargs: record
        try:
            return self._request(
                "POST",
                f"/v1/conversations/{self.conversation['id']}/messages",
                {"text": "Do I like tea?"},
            )
        finally:
            service_module.ground_reply = real

    def test_a_set_threshold_answers_instead_of_dropping_the_connection(self):
        record = {"citations": [], "grounding": dict(GROUNDING, threshold={1, 2})}
        status, reply = self._post_message(record)
        self.assertEqual(status, 200)
        self.assertEqual(reply["grounding"]["status"], "unavailable")
        self.assertEqual(reply["citations"], [])

    def test_a_servable_record_still_answers_over_http(self):
        record = {
            "citations": [{"memory_id": "m1", "text": "tea", "score": 0.9}],
            "grounding": dict(GROUNDING),
        }
        status, reply = self._post_message(record)
        self.assertEqual(status, 200)
        # m1 is not one of the prompt's memories, so the citation is filtered,
        # but the record itself stays servable: no degradation.
        self.assertEqual(reply["grounding"]["status"], "grounded")
        self.assertEqual(reply["citations"], [])

    def test_the_encoder_projects_a_value_the_guard_never_saw(self):
        with mock.patch.object(
            self.server.app, "dispatch", return_value=(200, {"value": {1, 2}})
        ):
            status, body = self._request("GET", "/v1/characters")
        self.assertEqual(status, 200)
        self.assertTrue(body["value"].startswith("<unserializable:set:"), body)

    def test_the_projection_carries_type_and_length_only(self):
        from lares.server import _project_unserializable

        self.assertEqual(_project_unserializable({1, 2}), "<unserializable:set:len=2>")
        self.assertEqual(
            _project_unserializable(b"xy"), "<unserializable:bytes:len=2>"
        )
        # Nothing to measure, so the marker stops at the type.
        self.assertEqual(_project_unserializable(object()), "<unserializable:object>")

    def test_the_projection_never_echoes_the_value(self):
        class Secret:
            def __len__(self):
                return len("SECRET-ADDRESS-12")

            def __str__(self):
                return "SECRET-ADDRESS-12"

        with mock.patch.object(
            self.server.app, "dispatch", return_value=(200, {"value": Secret()})
        ):
            status, body = self._request("GET", "/v1/characters")
        self.assertEqual(status, 200)
        rendered = json.dumps(body)
        # Only the number survives: the text never reaches the response.
        self.assertIn("<unserializable:Secret:len=17>", rendered)
        self.assertNotIn("SECRET-ADDRESS-12", rendered)

    def test_a_value_with_no_usable_length_still_answers_over_http(self):
        class BrokenLength:
            def __len__(self):
                raise RuntimeError("no length for you")

            def __str__(self):
                raise RuntimeError("no text either")

        with mock.patch.object(
            self.server.app, "dispatch", return_value=(200, {"value": BrokenLength()})
        ):
            status, body = self._request("GET", "/v1/characters")
        self.assertEqual(status, 200)
        self.assertEqual(body["value"], "<unserializable:BrokenLength>")

    def test_the_stream_projects_a_value_the_guard_never_saw(self):
        class Handle:
            meta = {"value": {1, 2}}
            events = [{"event": "done", "payload": {"ok": True}}]

        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        with mock.patch.object(self.server.app, "open_stream", return_value=Handle()):
            connection.request(
                "POST",
                f"/v1/conversations/{self.conversation['id']}/messages?stream=1",
                body=json.dumps({"text": "Do I like tea?"}),
                headers={"Content-Type": "application/json"},
            )
            response = connection.getresponse()
            body = response.read().decode("utf-8")
            status = response.status
        connection.close()
        self.assertEqual(status, 200)
        self.assertIn("<unserializable:set:", body)
        self.assertIn("event: done", body)
