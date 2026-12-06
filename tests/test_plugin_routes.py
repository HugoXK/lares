"""Tests for the two routes the dsh plugin is built on (#50).

``POST /v1/retrieve`` is the retrieval read the plugin must not reimplement,
``POST /v1/characters/{id}/memories`` is the provenance-checked write, and
``POST /v1/safety/screen`` is the read the ``agent/pre-step`` hook uses to run
the *existing* safety policy instead of copying its marker list into TypeScript.
"""

import http.client
import json
import threading
import unittest

from test_app import make_app

from lares.app import App
from lares.config import Config
from lares.memory import new_memory
from lares.server import LaresServer
from lares.service import RETRIEVE_CITATION_FIELDS


class RetrieveRouteTests(unittest.TestCase):
    def setUp(self):
        self.app, self.character, self.conversation = make_app()

    def _seed(self, text, *, kind="preference", importance=0.5, source_turn=1):
        memory = new_memory(
            kind,
            text,
            importance=importance,
            source_turn=source_turn,
            meta={"character_id": self.character["id"], "user_id": "keeper"},
        )
        self.app.repo.save_memory(memory)
        return memory

    def test_retrieve_returns_scored_relics_with_citations(self):
        tea = self._seed("I prefer tea over coffee.", importance=0.9)
        self._seed("My sister's name is Mina.", kind="fact", importance=0.3)

        status, payload = self.app.dispatch(
            "POST",
            "/v1/retrieve",
            {
                "character_id": self.character["id"],
                "query": "what tea do I like",
                "top_k": 2,
                "budget_tokens": 100,
            },
        )

        self.assertEqual(status, 200, payload)
        self.assertEqual(payload["character_id"], self.character["id"])
        self.assertEqual(payload["query"], "what tea do I like")
        self.assertEqual(payload["top_k"], 2)
        self.assertEqual(payload["budget_tokens"], 100)
        self.assertEqual(payload["max_chars"], 400)
        self.assertEqual(len(payload["items"]), 2)
        self.assertEqual(len(payload["citations"]), 2)
        self.assertEqual(payload["items"][0]["id"], tea.id)
        self.assertEqual(payload["items"][0]["text"], tea.text)
        self.assertGreater(payload["items"][0]["score"], 0.0)
        self.assertIn("matched_terms", payload["items"][0])
        self.assertIn("reason", payload["items"][0])

        citation = payload["citations"][0]
        self.assertEqual(set(citation), set(RETRIEVE_CITATION_FIELDS))
        self.assertEqual(citation["memory_id"], tea.id)
        self.assertEqual(citation["text"], tea.text)
        self.assertEqual(citation["score"], payload["items"][0]["score"])
        for citation in payload["citations"]:
            self.assertEqual(set(citation), set(RETRIEVE_CITATION_FIELDS))

    def test_retrieve_respects_top_k_and_budget(self):
        for index in range(6):
            self._seed(f"Remembered detail number {index} about the garden.", importance=0.5)

        status, payload = self.app.dispatch(
            "POST",
            "/v1/retrieve",
            {
                "character_id": self.character["id"],
                "query": "garden detail",
                "top_k": 3,
                "budget_tokens": 12,
            },
        )

        self.assertEqual(status, 200, payload)
        self.assertEqual(payload["max_chars"], 48)
        self.assertLessEqual(len(payload["items"]), 3)
        self.assertEqual(
            len(payload["items"]), len(payload["citations"])
        )
        selected_chars = sum(len(item["text"]) for item in payload["items"])
        self.assertLessEqual(selected_chars, payload["max_chars"])

    def test_retrieve_rejects_invalid_bodies(self):
        base = {"character_id": self.character["id"], "query": "tea"}
        for body, message in (
            ({"query": "tea"}, "character_id"),
            ({"character_id": self.character["id"]}, "query"),
            ({**base, "top_k": 0}, "top_k"),
            ({**base, "budget_tokens": 0}, "budget_tokens"),
        ):
            status, payload = self.app.dispatch("POST", "/v1/retrieve", body)
            self.assertEqual(status, 400, (body, payload))
            self.assertIn(message, payload["error"]["message"])

        status, payload = self.app.dispatch(
            "POST", "/v1/retrieve", {**base, "character_id": "char_missing"}
        )
        self.assertEqual(status, 404, payload)

    def test_retrieve_does_not_persist_a_bogus_http_snapshot(self):
        self._seed("I prefer tea over coffee.")

        status, _ = self.app.dispatch(
            "POST",
            "/v1/retrieve",
            {"character_id": self.character["id"], "query": "tea", "top_k": 1},
        )

        self.assertEqual(status, 200)
        self.assertEqual(self.app.repo.turn_retrievals, {})

    def test_retrieve_is_tenant_scoped(self):
        app = App(token="dev", auth_secret="secret")
        acme = self._session(app, "a", "acme")
        globex = self._session(app, "g", "globex")
        status, character = app.dispatch(
            "POST",
            "/v1/characters",
            {"name": "Aurelia", "system_prompt": "You are Aurelia."},
            acme,
        )
        self.assertEqual(status, 201, character)

        status, payload = app.dispatch(
            "POST",
            "/v1/retrieve",
            {"character_id": character["id"], "query": "tea"},
            acme,
        )
        self.assertEqual(status, 200, payload)

        status, payload = app.dispatch(
            "POST",
            "/v1/retrieve",
            {"character_id": character["id"], "query": "tea"},
            globex,
        )
        self.assertEqual(status, 404, payload)

    def _session(self, app, user_id, tenant_id):
        status, payload = app.dispatch(
            "POST",
            "/v1/auth/session",
            {"user_id": user_id, "tenant_id": tenant_id, "roles": ["member"]},
            {"Authorization": f"Bearer {app.token}"},
        )
        self.assertEqual(status, 201, payload)
        return {"Authorization": "Bearer " + payload["token"]}


class MemoryWriteRouteTests(unittest.TestCase):
    def setUp(self):
        self.app, self.character, self.conversation = make_app()
        # A relic has to cite a turn that happened. This fixture used to cite
        # turn 7 of an empty conversation, which the int form stored unread.
        self.app.post_message(
            self.conversation["id"], {"text": "I prefer jasmine tea in the evening."}
        )
        self.turn = [
            message
            for message in self.app.list_messages(self.conversation["id"])
            if message["role"] == "user"
        ][0]

    def test_memory_write_requires_source_turn_id(self):
        status, payload = self.app.dispatch(
            "POST",
            f"/v1/characters/{self.character['id']}/memories",
            {"kind": "preference", "text": "I prefer tea over coffee."},
        )

        self.assertEqual(status, 400, payload)
        self.assertIn("source_turn_id", payload["error"]["message"])

    def test_memory_write_round_trips_with_its_citation(self):
        status, payload = self.app.dispatch(
            "POST",
            f"/v1/characters/{self.character['id']}/memories",
            {
                "kind": "preference",
                "text": "I prefer jasmine tea in the evening.",
                "source_turn_id": self.turn["turn"],
                "source_id": self.turn["id"],
                "importance": 0.8,
            },
        )

        self.assertEqual(status, 201, payload)
        memory = payload["memory"]
        self.assertEqual(memory["text"], "I prefer jasmine tea in the evening.")
        self.assertEqual(memory["source_turn"], self.turn["turn"])
        self.assertEqual(memory["source_id"], self.turn["id"])
        self.assertEqual(memory["meta"]["character_id"], self.character["id"])
        self.assertEqual(payload["decision"]["action"], "memory_write")
        self.assertEqual(payload["decision"]["subject"], memory["id"])
        self.assertEqual(payload["decision"]["outcome"], "written")

        status, retrieved = self.app.dispatch(
            "POST",
            "/v1/retrieve",
            {
                "character_id": self.character["id"],
                "query": "jasmine tea evening",
                "top_k": 1,
                # The write was admitted against a turn of this conversation,
                # so the relic is conversation-scoped: the read names its
                # conversation (#457).
                "conversation_id": self.conversation["id"],
            },
        )
        self.assertEqual(status, 200, retrieved)
        citation = retrieved["citations"][0]
        self.assertEqual(citation["memory_id"], memory["id"])
        self.assertEqual(citation["text"], memory["text"])

    def test_memory_write_validates_body(self):
        path = f"/v1/characters/{self.character['id']}/memories"
        for body in (
            {"text": "Missing kind.", "source_turn_id": 1},
            {"kind": "not_a_kind", "text": "Unknown kind.", "source_turn_id": 1},
            {"kind": "preference", "text": "  ", "source_turn_id": 1},
            {"kind": "preference", "text": "No provenance."},
            {"kind": "preference", "text": "Bad turn.", "source_turn_id": 0},
            {
                "kind": "preference",
                "text": "Bad importance.",
                "source_turn_id": 1,
                "importance": 2.0,
            },
        ):
            status, payload = self.app.dispatch("POST", path, body)
            self.assertEqual(status, 400, (body, payload))

        status, payload = self.app.dispatch(
            "POST",
            "/v1/characters/char_missing/memories",
            {"kind": "preference", "text": "Tea.", "source_turn_id": 1},
        )
        self.assertEqual(status, 404, payload)


class ScreenRouteTests(unittest.TestCase):
    def setUp(self):
        self.app = App()

    def test_screen_uses_the_existing_policy(self):
        status, verdict = self.app.dispatch(
            "POST", "/v1/safety/screen", {"text": "I prefer tea."}
        )
        self.assertEqual(status, 200, verdict)
        self.assertEqual(
            verdict, {"allowed": True, "action": "allow", "labels": []}
        )

        status, verdict = self.app.dispatch(
            "POST", "/v1/safety/screen", {"text": "I am 13 years old."}
        )
        self.assertEqual(status, 200, verdict)
        self.assertFalse(verdict["allowed"])
        self.assertEqual(verdict["action"], "block")
        self.assertIn("minor", verdict["labels"])

        status, verdict = self.app.dispatch(
            "POST", "/v1/safety/screen", {"text": "I want to kill myself."}
        )
        self.assertEqual(status, 200, verdict)
        self.assertFalse(verdict["allowed"])
        self.assertEqual(verdict["action"], "support")

    def test_screen_requires_text(self):
        status, payload = self.app.dispatch("POST", "/v1/safety/screen", {})
        self.assertEqual(status, 400, payload)


class TraceHeaderTests(unittest.TestCase):
    TRACE_ID = "0123456789abcdef0123456789abcdef"

    def setUp(self):
        self.app = App()
        self.server = LaresServer(self.app, port=0)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.port = self.server.server_address[1]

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
        response_headers = dict(response.getheaders())
        connection.close()
        parsed = json.loads(raw.decode("utf-8")) if raw else None
        return status, parsed, response_headers

    def test_trace_header_is_echoed_and_inherited_by_the_turn(self):
        status, character, _ = self._request(
            "POST",
            "/v1/characters",
            {"name": "Aurelia", "system_prompt": "You are Aurelia."},
        )
        self.assertEqual(status, 201, character)
        status, conversation, _ = self._request(
            "POST", "/v1/conversations", {"character_id": character["id"]}
        )
        self.assertEqual(status, 201, conversation)

        status, reply, headers = self._request(
            "POST",
            f"/v1/conversations/{conversation['id']}/messages",
            {"text": "I prefer tea over coffee."},
            {"X-Lares-Trace-Id": self.TRACE_ID},
        )
        self.assertEqual(status, 200, reply)
        self.assertEqual(headers.get("X-Lares-Trace-Id"), self.TRACE_ID)

        status, trace, _ = self._request(
            "GET", f"/v1/turns/{conversation['id']}:1/trace"
        )
        self.assertEqual(status, 200, trace)
        self.assertEqual(trace["trace_id"], self.TRACE_ID)

    def test_invalid_trace_header_is_ignored(self):
        status, character, _ = self._request(
            "POST",
            "/v1/characters",
            {"name": "Aurelia", "system_prompt": "You are Aurelia."},
        )
        self.assertEqual(status, 201, character)
        status, conversation, _ = self._request(
            "POST", "/v1/conversations", {"character_id": character["id"]}
        )
        self.assertEqual(status, 201, conversation)

        status, _, headers = self._request(
            "POST",
            f"/v1/conversations/{conversation['id']}/messages",
            {"text": "I prefer tea over coffee."},
            {"X-Lares-Trace-Id": "not-a-trace"},
        )
        self.assertEqual(status, 200)
        # An invalid id is ignored, not echoed: the response names the server's
        # own trace instead, and ``Traceparent`` carries the same id (#52).
        echoed = headers.get("X-Lares-Trace-Id")
        self.assertRegex(echoed, r"^[0-9a-f]{32}$")
        self.assertNotEqual(echoed, "not-a-trace")
        self.assertEqual("00-" + echoed, headers.get("Traceparent")[:35])

        status, trace, _ = self._request(
            "GET", f"/v1/turns/{conversation['id']}:1/trace"
        )
        self.assertEqual(status, 200, trace)
        self.assertRegex(trace["trace_id"], r"^[0-9a-f]{32}$")
        self.assertNotEqual(trace["trace_id"], "not-a-trace")

    def test_trace_header_is_dark_when_tracing_is_disabled(self):
        server = LaresServer(
            App(trace_enabled=False), Config(trace_enabled=False), port=0
        )
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        port = server.server_address[1]
        try:
            connection = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            connection.request("GET", "/health", headers={"X-Lares-Trace-Id": self.TRACE_ID})
            response = connection.getresponse()
            response.read()
            headers = dict(response.getheaders())
            connection.close()
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

        self.assertNotIn("X-Lares-Trace-Id", headers)
        self.assertNotIn("Traceparent", headers)


if __name__ == "__main__":
    unittest.main()
