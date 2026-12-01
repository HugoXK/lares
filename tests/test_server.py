import hashlib
import hmac
import http.client
import json
import re
import threading
import time
import unittest

from lares.app import App
from lares.config import Config
from lares.server import LaresServer


class ServerTests(unittest.TestCase):
    def setUp(self):
        self.server = LaresServer(App(), port=0)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.port = self.server.server_address[1]
        self.character = self._request(
            "POST",
            "/v1/characters",
            {
                "name": "Aurelia",
                "description": "A quiet archivist.",
                "personality": "Warm.",
                "system_prompt": "You are Aurelia.",
                "greeting": "You're back.",
            },
        )[1]

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)

    def _request(self, method, path, body=None):
        status, payload, _ = self._request_full(method, path, body)
        return status, payload

    def _request_full(self, method, path, body=None, headers=None):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        request_headers = dict(headers or {})
        if body is not None:
            request_headers.setdefault("Content-Type", "application/json")
            payload = json.dumps(body)
        else:
            payload = None
        connection.request(method, path, body=payload, headers=request_headers)
        response = connection.getresponse()
        raw = response.read()
        response_headers = dict(response.getheaders())
        status = response.status
        connection.close()
        try:
            parsed = json.loads(raw.decode("utf-8")) if raw else None
        except json.JSONDecodeError:
            parsed = raw.decode("utf-8")
        return status, parsed, response_headers

    def test_health(self):
        status, payload = self._request("GET", "/health")
        self.assertEqual(status, 200)
        self.assertEqual(payload["status"], "ok")

    def test_message_roundtrip(self):
        status, conversation = self._request(
            "POST", "/v1/conversations", {"character_id": self.character["id"]}
        )
        self.assertEqual(status, 201)

        status, reply = self._request(
            "POST",
            f"/v1/conversations/{conversation['id']}/messages",
            {"text": "I prefer tea over coffee."},
        )
        self.assertEqual(status, 200)
        self.assertIn("reply", reply)
        self.assertTrue(reply["memory_written"])

    def test_retrieval_endpoint_returns_the_turn_snapshot(self):
        status, conversation = self._request(
            "POST", "/v1/conversations", {"character_id": self.character["id"]}
        )
        self.assertEqual(status, 201)
        status, reply = self._request(
            "POST",
            f"/v1/conversations/{conversation['id']}/messages",
            {"text": "I prefer tea over coffee."},
        )
        self.assertEqual(status, 200)

        status, reply = self._request(
            "POST",
            f"/v1/conversations/{conversation['id']}/messages",
            {"text": "What drink do I like?"},
        )
        self.assertEqual(status, 200)

        self.assertEqual(reply["grounding"]["status"], "grounded")
        self.assertEqual(reply["citations"][0]["memory_id"],
                         reply["memories_used"][0]["id"])

        key = f"{conversation['id']}:{reply['turn']}"
        status, retrieval = self._request(
            "GET", f"/v1/turns/{key}/retrieval"
        )
        self.assertEqual(status, 200)
        self.assertEqual(retrieval["turn_id"], key)
        self.assertTrue(retrieval["candidates"])
        self.assertTrue(retrieval["prompt_hash"])
        self.assertTrue(retrieval["reply"])
        self.assertEqual(retrieval["grounding"]["status"], "grounded")
        self.assertEqual(
            retrieval["citations"][0]["memory_id"],
            retrieval["candidates"][0]["memory_id"],
        )
        status, missing = self._request(
            "GET", "/v1/turns/conv_missing:1/retrieval"
        )
        self.assertEqual(status, 404)
        self.assertEqual(missing["error"]["code"], "not_found")

    def test_invalid_json_returns_400(self):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        connection.request(
            "POST",
            "/v1/characters",
            body="{not-json",
            headers={"Content-Type": "application/json"},
        )
        response = connection.getresponse()
        self.assertEqual(response.status, 400)
        response.read()
        connection.close()

    def test_streaming_message(self):
        status, conversation = self._request(
            "POST", "/v1/conversations", {"character_id": self.character["id"]}
        )
        self.assertEqual(status, 201)

        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        connection.request(
            "POST",
            f"/v1/conversations/{conversation['id']}/messages?stream=1",
            body=json.dumps({"text": "I prefer tea."}),
            headers={"Content-Type": "application/json"},
        )
        response = connection.getresponse()
        self.assertEqual(response.status, 200)
        body = response.read().decode("utf-8")
        connection.close()

        self.assertIn("event: meta", body)
        self.assertIn("event: chunk", body)
        self.assertIn("event: done", body)

    def test_metrics_endpoint(self):
        self._request("GET", "/health")
        status, body, _ = self._request_full("GET", "/metrics")
        self.assertEqual(status, 200)
        self.assertIn("lares_requests_total", body)

    def test_traceparent_is_generated_when_absent(self):
        status, _, headers = self._request_full("GET", "/health")
        self.assertEqual(status, 200)
        traceparent = headers.get("Traceparent")
        self.assertRegex(
            traceparent,
            r"^00-[0-9a-f]{32}-[0-9a-f]{16}-0[01]$",
        )

    def test_inbound_traceparent_is_continued(self):
        trace_id = "4bf92f3577b34da6a3ce929d0e0e4736"
        span_id = "00f067aa0ba902b7"
        status, _, headers = self._request_full(
            "GET",
            "/health",
            headers={"Traceparent": f"00-{trace_id}-{span_id}-01"},
        )
        self.assertEqual(status, 200)
        returned = headers.get("Traceparent")
        self.assertTrue(returned.startswith(f"00-{trace_id}-"))
        self.assertTrue(returned.endswith("-01"))
        self.assertNotEqual(returned.split("-")[2], span_id)

    def test_invalid_traceparent_is_replaced_not_propagated(self):
        status, _, headers = self._request_full(
            "GET", "/health", headers={"Traceparent": "not-a-trace"}
        )
        self.assertEqual(status, 200)
        trace_id = headers.get("Traceparent").split("-")[1]
        self.assertRegex(trace_id, r"^[0-9a-f]{32}$")
        self.assertNotEqual(trace_id, "not-a-trace")

    def test_turn_trace_endpoint_reads_the_local_store(self):
        trace_id = "4bf92f3577b34da6a3ce929d0e0e4736"
        status, conversation = self._request(
            "POST", "/v1/conversations", {"character_id": self.character["id"]}
        )
        self.assertEqual(status, 201)
        status, _, _ = self._request_full(
            "POST",
            f"/v1/conversations/{conversation['id']}/messages",
            {"text": "I prefer tea."},
            {"Traceparent": f"00-{trace_id}-00f067aa0ba902b7-01"},
        )
        self.assertEqual(status, 200)

        status, trace, _ = self._request_full(
            "GET", f"/v1/turns/{conversation['id']}:1/trace"
        )
        self.assertEqual(status, 200)
        self.assertEqual(trace["trace_id"], trace_id)
        self.assertEqual(trace["turn_id"], f"{conversation['id']}:1")
        self.assertIn("chat.turn", [span["name"] for span in trace["spans"]])

        status, _, _ = self._request_full(
            "GET", f"/v1/turns/{conversation['id']}:99/trace"
        )
        self.assertEqual(status, 404)

    def test_request_id_header(self):
        status, _, headers = self._request_full("GET", "/health")
        self.assertEqual(status, 200)
        self.assertTrue(headers.get("X-Request-Id"))

    def test_idempotency_replay(self):
        body = {"user_id": "u1", "amount": 4.99, "sku": "coins.small"}
        headers = {"Idempotency-Key": "test-key"}
        status, _, response_headers = self._request_full(
            "POST", "/v1/billing/coins", body, headers
        )
        self.assertEqual(status, 201)
        self.assertNotIn("Idempotent-Replayed", response_headers)

        status, _, response_headers = self._request_full(
            "POST", "/v1/billing/coins", body, headers
        )
        self.assertEqual(status, 201)
        self.assertEqual(response_headers.get("Idempotent-Replayed"), "true")

    def test_idempotency_conflict(self):
        headers = {"Idempotency-Key": "conflict-key"}
        status, _, _ = self._request_full(
            "POST",
            "/v1/billing/coins",
            {"user_id": "u1", "amount": 4.99},
            headers,
        )
        self.assertEqual(status, 201)

        status, payload, _ = self._request_full(
            "POST",
            "/v1/billing/coins",
            {"user_id": "u1", "amount": 5.99},
            headers,
        )
        self.assertEqual(status, 409)
        self.assertEqual(payload["error"]["code"], "idempotency_conflict")

    def test_ready_endpoint(self):
        status, payload, _ = self._request_full("GET", "/ready")
        self.assertEqual(status, 200)
        self.assertEqual(payload["status"], "ready")


    def test_inbox_routes_round_trip(self):
        status, decision = self._request(
            "POST",
            "/v1/proactive/decide",
            {
                "candidates": [
                    {
                        "kind": "check_in",
                        "relationship_gain": 0.9,
                        "event_value": 0.8,
                        "interruption_cost": 0.2,
                        "cost": 0.1,
                    }
                ],
                "state": {"quiet": [0, 0], "sent_today": 0},
                "character_id": self.character["id"],
                "user_id": "keeper",
            },
        )
        self.assertEqual(status, 200)
        item_id = decision["inbox_item"]["id"]

        status, listing = self._request("GET", "/v1/inbox")
        self.assertEqual(status, 200)
        self.assertEqual(listing["count"], 1)
        self.assertEqual(listing["unread"], 1)

        status, read = self._request("POST", f"/v1/inbox/{item_id}/read")
        self.assertEqual(status, 200)
        self.assertEqual(read["item"]["state"], "read")

        status, snoozed = self._request(
            "POST", f"/v1/inbox/{item_id}/snooze", {"seconds": 60}
        )
        self.assertEqual(status, 200)
        self.assertEqual(snoozed["item"]["state"], "snoozed")
        status, listing = self._request("GET", "/v1/inbox?state=snoozed")
        self.assertEqual(status, 200)
        self.assertEqual(listing["count"], 1)

        status, converted = self._request(
            "POST", f"/v1/inbox/{item_id}/convert"
        )
        self.assertEqual(status, 200)
        self.assertTrue(converted["created"])
        status, again = self._request(
            "POST", f"/v1/inbox/{item_id}/convert"
        )
        self.assertEqual(status, 200)
        self.assertFalse(again["created"])
        self.assertEqual(
            again["conversation"]["id"], converted["conversation"]["id"]
        )

        status, fetched = self._request("GET", f"/v1/inbox/{item_id}")
        self.assertEqual(status, 200)
        self.assertEqual(fetched["item"]["state"], "converted")

    def test_memory_control_routes_round_trip(self):
        conversation = self._request(
            "POST",
            "/v1/conversations",
            {"character_id": self.character["id"]},
        )[1]
        self._request(
            "POST",
            f"/v1/conversations/{conversation['id']}/messages",
            {"text": "I prefer tea over coffee."},
        )
        patterns = self._request("GET", "/v1/memories/do-not-remember")
        self.assertEqual(patterns[0], 200)
        self.assertEqual(patterns[1]["count"], 0)

        created = self._request(
            "POST",
            "/v1/memories/do-not-remember",
            {"pattern": "salary"},
        )
        self.assertEqual(created[0], 201)
        self.assertEqual(created[1]["pattern"]["pattern"], "salary")

        preview = self._request(
            "POST",
            "/v1/memories/bulk/preview",
            {
                "operation": "patch",
                "selector": {
                    "character_id": self.character["id"],
                    "text_contains": "tea",
                },
                "patch": {"importance": 0.9},
            },
        )
        self.assertEqual(preview[0], 200)
        self.assertEqual(preview[1]["matched"], 1)

        applied = self._request(
            "PATCH",
            "/v1/memories/bulk",
            {
                "operation": "patch",
                "selector": {
                    "character_id": self.character["id"],
                    "text_contains": "tea",
                },
                "patch": {"importance": 0.9},
                "confirmation_token": preview[1]["confirmation_token"],
            },
        )
        self.assertEqual(applied[0], 200, applied[1])
        self.assertEqual(applied[1]["applied"], 1)

        deleted = self._request(
            "DELETE", f"/v1/memories/{preview[1]['samples'][0]['id']}"
        )
        self.assertEqual(deleted[0], 200)
        stopped = self._request(
            "POST",
            "/v1/memories/undo",
            {"undo_token": deleted[1]["undo_token"]},
        )
        self.assertEqual(stopped[0], 200)
        self.assertEqual(stopped[1]["restored"], 1)

        removed = self._request(
            "DELETE",
            f"/v1/memories/do-not-remember/{created[1]['pattern']['id']}",
        )
        self.assertEqual(removed[0], 200)
        self.assertEqual(
            self._request("GET", "/v1/memories/do-not-remember")[1]["count"], 0
        )


class SessionCachingTests(unittest.TestCase):
    """Session responses carry bearer tokens; they must never be cached."""

    _request_full = ServerTests._request_full

    def setUp(self):
        self.server = LaresServer(App(auth_secret="test-secret", token="static-secret"), port=0)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.port = self.server.server_address[1]

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()

    def test_session_responses_are_not_cached(self):
        body = {"user_id": "u1", "roles": ["member"]}
        status, first, _ = self._request_full(
            "POST", "/v1/auth/session", body,
            {"Idempotency-Key": "session-0", "Authorization": "Bearer static-secret"},
        )
        self.assertEqual(status, 201)
        token = "Bearer " + first["token"]

        for index, path in enumerate(
            ("/v1/auth/session", "/v1/auth/session/", "/v1//auth/session"), start=1
        ):
            key = "session-key-" + str(index)
            headers = {"Idempotency-Key": key, "Authorization": token}
            status, issued, _ = self._request_full("POST", path, body, headers)
            self.assertEqual(status, 201, path)
            status, _, response_headers = self._request_full(
                "POST", path, body, headers
            )
            self.assertEqual(status, 201, path)
            # A replay would return the cached token with this header, and that
            # token row would outlive a DSAR erase.
            self.assertNotIn("Idempotent-Replayed", response_headers, path)
            self.assertIsNone(self.server.app.repo.get_idempotency(key), path)
            self.assertEqual(issued["user_id"], "u1")

        # A 4xx has no user_id, so the sweep could never attribute it: never cache it.
        for path in ("/v1/auth/session/", "/v1//auth/session"):
            status, _, _ = self._request_full(
                "POST", path, body, {"Idempotency-Key": "unauth"}
            )
            self.assertEqual(status, 401, path)
            self.assertIsNone(self.server.app.repo.get_idempotency("unauth"), path)


class WebhookServerTests(unittest.TestCase):
    def setUp(self):
        self.secret = "whsec"
        self.server = LaresServer(App(stripe_webhook_secret=self.secret), port=0)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.port = self.server.server_address[1]

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()

    def _post(self, body, header):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        connection.request(
            "POST",
            "/v1/webhooks/stripe",
            body=body,
            headers={
                "Content-Type": "application/json",
                "Stripe-Signature": header,
            },
        )
        response = connection.getresponse()
        raw = response.read()
        status = response.status
        connection.close()
        return status, json.loads(raw.decode("utf-8")) if raw else {}

    def _event(self):
        return {
            "id": "evt_webhook_1",
            "type": "checkout.session.completed",
            "data": {
                "object": {
                    "metadata": {
                        "tenant_id": "tenant-a",
                        "user_id": "u1",
                        "plan": "plus",
                    },
                    "amount_total": 1999,
                    "currency": "usd",
                    "current_period_end": int(time.time()) + 3600,
                }
            },
        }

    def test_webhook_accepts_and_dedupes(self):
        body = json.dumps(self._event()).encode("utf-8")
        stamp = int(time.time())
        signature = hmac.new(
            self.secret.encode("utf-8"),
            f"{stamp}.".encode("ascii") + body,
            hashlib.sha256,
        ).hexdigest()
        header = f"t={stamp},v1={signature}"

        status, payload = self._post(body, header)
        self.assertEqual(status, 200)
        self.assertFalse(payload["duplicate"])

        status, payload = self._post(body, header)
        self.assertEqual(status, 200)
        self.assertTrue(payload["duplicate"])

    def test_webhook_rejects_bad_signature(self):
        status, _ = self._post(b"{}", "t=1,v1=deadbeef")
        self.assertEqual(status, 401)


class HardenedServerTests(unittest.TestCase):
    def setUp(self):
        config = Config(
            rate_limit_per_minute=1,
            rate_limit_burst=1,
            max_body_bytes=20,
            allowed_origins=("*",),
        )
        self.server = LaresServer(App(), config, port=0)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.port = self.server.server_address[1]

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()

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
        response_headers = dict(response.getheaders())
        status = response.status
        connection.close()
        try:
            parsed = json.loads(raw.decode("utf-8")) if raw else None
        except json.JSONDecodeError:
            parsed = raw.decode("utf-8")
        return status, parsed, response_headers

    def test_payload_too_large(self):
        status, _, _ = self._request(
            "POST", "/v1/characters", {"name": "x" * 100}
        )
        self.assertEqual(status, 413)

    def test_rate_limit(self):
        first, _, _ = self._request("GET", "/health")
        second, _, headers = self._request("GET", "/health")
        self.assertEqual(first, 200)
        self.assertEqual(second, 429)
        self.assertTrue(headers.get("Retry-After"))

    def test_cors(self):
        status, _, headers = self._request(
            "OPTIONS", "/health", headers={"Origin": "https://example.test"}
        )
        self.assertEqual(status, 204)
        self.assertEqual(headers.get("Access-Control-Allow-Origin"), "*")


class MetricsLabelTests(unittest.TestCase):
    """`/metrics` labels are route templates, never raw ids (#152)."""

    def setUp(self):
        self.server = LaresServer(App(), port=0)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.port = self.server.server_address[1]

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)

    def _request(self, method, path, body=None):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        headers = {}
        if body is not None:
            headers["Content-Type"] = "application/json"
            payload = json.dumps(body)
        else:
            payload = None
        connection.request(method, path, body=payload, headers=headers)
        response = connection.getresponse()
        raw = response.read()
        status = response.status
        connection.close()
        try:
            parsed = json.loads(raw.decode("utf-8")) if raw else None
        except json.JSONDecodeError:
            parsed = raw.decode("utf-8")
        return status, parsed

    def _metrics(self):
        status, body = self._request("GET", "/metrics")
        self.assertEqual(status, 200)
        self.assertIsInstance(body, str)
        return body

    def _duration_path_labels(self, body):
        values = []
        for line in body.splitlines():
            if not line.startswith("lares_request_duration_seconds{"):
                continue
            match = re.search(r'path="([^"]*)"', line)
            self.assertIsNotNone(match, line)
            values.append(match.group(1))
        return values

    def test_route_series_uses_template_and_body_has_no_ids(self):
        character = self._request(
            "POST",
            "/v1/characters",
            {
                "name": "Aurelia",
                "description": "A quiet archivist.",
                "personality": "Warm.",
                "system_prompt": "You are Aurelia.",
                "greeting": "You're back.",
            },
        )[1]
        status, _ = self._request("GET", "/v1/dsar/u1/export")
        self.assertEqual(status, 200)
        # 404 is fine: the timer still records the attempted route.
        self._request("GET", "/v1/relationships/t1")
        status, _ = self._request("GET", f"/v1/characters/{character['id']}")
        self.assertEqual(status, 200)
        conversation = self._request(
            "POST", "/v1/conversations", {"character_id": character["id"]}
        )[1]
        status, _ = self._request(
            "GET", f"/v1/conversations/{conversation['id']}"
        )
        self.assertEqual(status, 200)

        body = self._metrics()
        labels = self._duration_path_labels(body)
        # Positive control: the series must still exist, under a template label.
        self.assertIn("/v1/dsar/{user_id}/export", labels)
        self.assertRegex(
            body,
            r'lares_request_duration_seconds\{[^}]*'
            r'path="/v1/dsar/\{user_id\}/export"[^}]*\}_count 1\b',
        )
        self.assertIn("/v1/relationships/{user_id}", labels)
        self.assertIn("/v1/characters/{character_id}", labels)
        self.assertIn("/v1/conversations/{conversation_id}", labels)
        # No seeded user/tenant id may appear in any label value. Generated ids
        # are random uuids, so they can be asserted over the whole exposition.
        for label in labels:
            self.assertNotIn("u1", label)
            self.assertNotIn("t1", label)
        self.assertNotIn(character["id"], body)
        self.assertNotIn(conversation["id"], body)

    def test_path_label_cardinality_does_not_grow_with_ids(self):
        for user_id in ("u1", "u2", "u3"):
            status, _ = self._request("GET", f"/v1/dsar/{user_id}/export")
            self.assertEqual(status, 200)

        body = self._metrics()
        labels = self._duration_path_labels(body)
        dsar = {label for label in labels if label.startswith("/v1/dsar/")}
        self.assertEqual({"/v1/dsar/{user_id}/export"}, dsar)
        for user_id in ("u1", "u2", "u3"):
            for label in labels:
                self.assertNotIn(user_id, label)

    def test_unknown_path_renders_as_bounded_unmatched(self):
        self.assertEqual(self._request("GET", "/nope/u9")[0], 404)
        self.assertEqual(self._request("GET", "/v1/dsar/u9/export/extra")[0], 404)

        body = self._metrics()
        labels = self._duration_path_labels(body)
        # Two structurally different unknown paths must collapse to the same
        # bounded label value: a path shape chosen by the attacker cannot add
        # series to /metrics. The exact-set form is the invariant; the no-leak
        # filter keeps the failure message explicit.
        self.assertEqual({"unmatched"}, set(labels))
        leaked = [label for label in labels if "nope" in label or "u9" in label]
        self.assertFalse(leaked, leaked)

    def test_anonymous_probes_and_metrics_stay_available(self):
        for path in ("/health", "/ready"):
            self.assertEqual(self._request("GET", path)[0], 200, path)
        # There is no /healthz; it must not become a probe by accident.
        self.assertEqual(self._request("GET", "/healthz")[0], 404)

        body = self._metrics()
        labels = self._duration_path_labels(body)
        self.assertIn("/health", labels)
        self.assertIn("/ready", labels)
        self.assertIn("unmatched", labels)


if __name__ == "__main__":
    unittest.main()
