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


class ReferenceConsoleTests(unittest.TestCase):
    """The static console is public; every API route keeps its bearer guard."""

    TOKEN = "console-token"

    def setUp(self):
        self.server = LaresServer(App(token=self.TOKEN), port=0)
        self.thread = threading.Thread(
            target=self.server.serve_forever, daemon=True
        )
        self.thread.start()
        self.port = self.server.server_address[1]

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)

    def _request(self, method, path, headers=None):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        connection.request(method, path, headers=dict(headers or {}))
        response = connection.getresponse()
        raw = response.read()
        response_headers = {key.lower(): value for key, value in response.getheaders()}
        status = response.status
        connection.close()
        return status, raw.decode("utf-8"), response_headers

    def _call(self, method, path, payload=None, authenticated=True):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        body = None if payload is None else json.dumps(payload)
        headers = {}
        if authenticated:
            headers["Authorization"] = f"Bearer {self.TOKEN}"
        if body is not None:
            headers["Content-Type"] = "application/json"
        connection.request(method, path, body=body, headers=headers)
        response = connection.getresponse()
        raw = response.read().decode("utf-8")
        status = response.status
        connection.close()
        return status, json.loads(raw) if raw else None

    def test_console_and_assets_are_public(self):
        status, body, headers = self._request("GET", "/")
        self.assertEqual(status, 200)
        self.assertIn("text/html", headers["content-type"])
        self.assertIn("No Lares yet", body)
        self.assertIn('id="gate-form"', body)
        self.assertIn("Bearer token", body)
        self.assertIn("default-src 'self'", headers["content-security-policy"])
        self.assertEqual(headers["x-frame-options"], "DENY")
        self.assertEqual(headers["cache-control"], "no-store")
        self.assertNotIn(self.TOKEN, body)

        status, script, headers = self._request("GET", "/assets/app.js")
        self.assertEqual(status, 200)
        self.assertIn("javascript", headers["content-type"])
        self.assertIn("Authorization", script)

        status, styles, headers = self._request("GET", "/assets/styles.css")
        self.assertEqual(status, 200)
        self.assertIn("text/css", headers["content-type"])
        self.assertTrue(styles)

    def test_api_still_requires_the_bearer_token(self):
        status, body, _ = self._request("GET", "/v1/characters")
        self.assertEqual(status, 401)
        self.assertIn("missing bearer token", body)

        status, body, _ = self._request(
            "GET",
            "/v1/characters",
            headers={"Authorization": f"Bearer {self.TOKEN}"},
        )
        self.assertEqual(status, 200)
        self.assertIn("items", json.loads(body))

    def test_asset_allowlist_rejects_traversal_and_unknown_paths(self):
        for path in (
            "/assets/../server.py",
            "/assets/%2e%2e/server.py",
            "/assets/",
            "/server.py",
        ):
            status, body, _ = self._request("GET", path)
            # Anonymous callers hit the bearer guard before routing; the point
            # is that no path can escape the allowlist and return source text.
            self.assertIn(status, (401, 404), path)
            self.assertNotIn("WEB_ROOT", body)
            self.assertNotIn("def _serve_web", body)

            status, _, _ = self._request(
                "GET", path, headers={"Authorization": f"Bearer {self.TOKEN}"}
            )
            self.assertEqual(status, 404, path)

    def test_console_round_trip_fills_the_ribbon(self):
        def call(method, path, payload=None):
            return self._call(method, path, payload)

        status, who = call("GET", "/v1/auth/me")
        self.assertEqual(status, 200)
        self.assertIn("sub", who)

        status, character = call(
            "POST",
            "/v1/characters",
            {"name": "Aurelia", "greeting": "You're back."},
        )
        self.assertEqual(status, 201, character)

        status, conversation = call(
            "POST", "/v1/conversations", {"character_id": character["id"]}
        )
        self.assertEqual(status, 201, conversation)
        status, reply = call(
            "POST",
            f"/v1/conversations/{conversation['id']}/messages",
            {"text": "I prefer tea over coffee."},
        )
        self.assertEqual(status, 200, reply)
        self.assertIn("reply", reply)

        status, messages = call(
            "GET", f"/v1/conversations/{conversation['id']}/messages?limit=100"
        )
        self.assertEqual(status, 200)
        roles = {message["role"] for message in messages["items"]}
        self.assertEqual(roles, {"user", "assistant"})
        for message in messages["items"]:
            for field in ("text", "turn", "created_at"):
                self.assertIn(field, message)

        status, memories = call(
            "GET",
            f"/v1/characters/{character['id']}/memories?status=all&limit=100",
        )
        self.assertEqual(status, 200)
        written = [
            memory
            for memory in memories["items"]
            if memory["source_turn"] == reply["turn"]
        ]
        self.assertTrue(written)
        relic = written[0]
        for field in (
            "id",
            "kind",
            "text",
            "importance",
            "confidence",
            "status",
            "branch_id",
            "source_turn",
        ):
            self.assertIn(field, relic)
        self.assertEqual(relic["status"], "active")

        status, body = call("DELETE", f"/v1/memories/{relic['id']}")
        self.assertEqual(status, 200, body)
        self.assertEqual(body["memory"]["status"], "tombstoned")
        self.assertIn("deleted_at", body["memory"]["meta"])

        status, memories = call(
            "GET",
            f"/v1/characters/{character['id']}/memories?status=all&limit=100",
        )
        self.assertEqual(status, 200)
        tombstone = next(
            memory for memory in memories["items"] if memory["id"] == relic["id"]
        )
        self.assertEqual(tombstone["status"], "tombstoned")
        self.assertIn("deleted_at", tombstone["meta"])

    def test_console_memory_controls_contract(self):
        status, character = self._call(
            "POST", "/v1/characters", {"name": "Aurelia"}
        )
        self.assertEqual(status, 201, character)
        status, conversation = self._call(
            "POST", "/v1/conversations", {"character_id": character["id"]}
        )
        self.assertEqual(status, 201, conversation)
        status, reply = self._call(
            "POST",
            f"/v1/conversations/{conversation['id']}/messages",
            {"text": "I prefer tea over coffee."},
        )
        self.assertEqual(status, 200, reply)
        status, memories = self._call(
            "GET",
            f"/v1/characters/{character['id']}/memories?status=all&limit=100",
        )
        self.assertEqual(status, 200)
        relic = next(
            memory
            for memory in memories["items"]
            if memory["source_turn"] == reply["turn"]
            and memory["status"] == "active"
        )

        status, corrected = self._call(
            "PATCH",
            f"/v1/memories/{relic['id']}",
            {"text": "I prefer tea, never coffee."},
        )
        self.assertEqual(status, 200, corrected)
        self.assertEqual(corrected["superseded"]["status"], "superseded")
        self.assertEqual(corrected["memory"]["status"], "active")
        self.assertEqual(
            corrected["memory"]["meta"]["corrected_from"], relic["id"]
        )
        self.assertEqual(corrected["memory"]["source_turn"], reply["turn"])
        self.assertEqual(corrected["memory"]["branch_id"], relic["branch_id"])
        new_id = corrected["memory"]["id"]

        status, pinned = self._call(
            "POST", f"/v1/memories/{new_id}/pin"
        )
        self.assertEqual(status, 200, pinned)
        self.assertTrue(pinned["memory"]["meta"]["pinned"])

        status, unpinned = self._call(
            "POST", f"/v1/memories/{new_id}/unpin"
        )
        self.assertEqual(status, 200, unpinned)
        self.assertNotIn("pinned", unpinned["memory"]["meta"])

        status, forgotten = self._call("DELETE", f"/v1/memories/{new_id}")
        self.assertEqual(status, 200, forgotten)
        self.assertEqual(forgotten["memory"]["status"], "tombstoned")
        token = forgotten["undo_token"]
        self.assertEqual(forgotten["memory"]["meta"]["undo_token"], token)
        self.assertGreater(
            forgotten["undo_expires_at"],
            forgotten["memory"]["meta"]["deleted_at"],
        )

        status, memories = self._call(
            "GET",
            f"/v1/characters/{character['id']}/memories?status=all&limit=100",
        )
        self.assertEqual(status, 200)
        tombstone = next(
            memory for memory in memories["items"] if memory["id"] == new_id
        )
        self.assertEqual(tombstone["status"], "tombstoned")
        self.assertIn("deleted_at", tombstone["meta"])

        status, undone = self._call(
            "POST", "/v1/memories/undo", {"undo_token": token}
        )
        self.assertEqual(status, 200, undone)
        self.assertEqual(undone["restored"], 1)
        self.assertEqual(undone["restored_ids"], [new_id])

        status, memories = self._call(
            "GET",
            f"/v1/characters/{character['id']}/memories?status=all&limit=100",
        )
        self.assertEqual(status, 200)
        restored = next(
            memory for memory in memories["items"] if memory["id"] == new_id
        )
        self.assertEqual(restored["status"], "active")
        self.assertNotIn("deleted_at", restored["meta"])

    def test_console_branch_and_rollback_contract(self):
        status, character = self._call(
            "POST", "/v1/characters", {"name": "Aurelia"}
        )
        self.assertEqual(status, 201, character)
        status, parent = self._call(
            "POST", "/v1/conversations", {"character_id": character["id"]}
        )
        self.assertEqual(status, 201, parent)
        for text in (
            "I prefer tea over coffee.",
            "I prefer jazz over silence.",
        ):
            status, reply = self._call(
                "POST",
                f"/v1/conversations/{parent['id']}/messages",
                {"text": text},
            )
            self.assertEqual(status, 200, reply)
        self.assertEqual(reply["turn"], 2)

        status, parent_memories = self._call(
            "GET",
            f"/v1/characters/{character['id']}/memories"
            f"?branch={parent['branch_id']}&status=all&limit=100",
        )
        self.assertEqual(status, 200)
        after_one = [
            memory
            for memory in parent_memories["items"]
            if memory["status"] == "active" and memory["source_turn"] > 1
        ]
        self.assertTrue(after_one)

        status, child = self._call(
            "POST", f"/v1/conversations/{parent['id']}/branch", {}
        )
        self.assertEqual(status, 201, child)
        self.assertNotEqual(child["id"], parent["id"])
        self.assertEqual(child["parent_id"], parent["id"])
        self.assertNotEqual(child["branch_id"], parent["branch_id"])
        self.assertEqual(child["turn"], reply["turn"])

        status, parent_messages = self._call(
            "GET", f"/v1/conversations/{parent['id']}/messages?limit=100"
        )
        self.assertEqual(status, 200)
        status, child_messages = self._call(
            "GET", f"/v1/conversations/{child['id']}/messages?limit=100"
        )
        self.assertEqual(status, 200)
        self.assertEqual(len(child_messages["items"]), len(parent_messages["items"]))
        self.assertEqual(
            [message["role"] for message in child_messages["items"]],
            [message["role"] for message in parent_messages["items"]],
        )
        for message in child_messages["items"]:
            self.assertIn("copied_from", message["meta"])

        status, child_memories = self._call(
            "GET",
            f"/v1/characters/{character['id']}/memories"
            f"?branch={child['branch_id']}&status=all&limit=100",
        )
        self.assertEqual(status, 200)
        clones = [
            memory
            for memory in child_memories["items"]
            if memory["status"] == "active"
        ]
        self.assertEqual(len(clones), len(parent_memories["items"]))
        self.assertTrue(all(memory["branch_id"] == child["branch_id"] for memory in clones))

        status, rolled = self._call(
            "POST",
            f"/v1/conversations/{parent['id']}/rollback",
            {"to_turn": 1},
        )
        self.assertEqual(status, 200, rolled)
        self.assertEqual(rolled["conversation"]["turn"], 1)
        self.assertEqual(len(rolled["rolled_back"]), len(after_one))
        for memory in rolled["rolled_back"]:
            self.assertEqual(memory["status"], "tombstoned")
            self.assertEqual(memory["meta"]["tombstone_reason"], "branch rollback")

        status, parent_messages = self._call(
            "GET", f"/v1/conversations/{parent['id']}/messages?limit=100"
        )
        self.assertEqual(status, 200)
        self.assertTrue(parent_messages["items"])
        self.assertTrue(
            all(message["turn"] <= 1 for message in parent_messages["items"])
        )

        status, parent_memories = self._call(
            "GET",
            f"/v1/characters/{character['id']}/memories"
            f"?branch={parent['branch_id']}&status=all&limit=100",
        )
        self.assertEqual(status, 200)
        for memory in after_one:
            row = next(
                item for item in parent_memories["items"] if item["id"] == memory["id"]
            )
            self.assertEqual(row["status"], "tombstoned")

        status, child_memories = self._call(
            "GET",
            f"/v1/characters/{character['id']}/memories"
            f"?branch={child['branch_id']}&status=all&limit=100",
        )
        self.assertEqual(status, 200)
        self.assertTrue(
            all(memory["status"] == "active" for memory in child_memories["items"])
        )

    def test_console_makes_no_external_request(self):
        for path in ("/", "/assets/app.js", "/assets/styles.css"):
            status, body, _ = self._request("GET", path)
            self.assertEqual(status, 200, path)
            self.assertNotIn("http://", body, path)
            self.assertNotIn("https://", body, path)
            self.assertNotIn("//cdn", body, path)

    def test_console_uses_the_public_api_and_escapes_text(self):
        _, script, _ = self._request("GET", "/assets/app.js")
        for endpoint in (
            "/v1/auth/me",
            "/v1/characters",
            "/v1/conversations",
            "/messages",
            "/memories?status=all",
            "/v1/memories/",
            'pinned ? "unpin" : "pin"',
            "/v1/memories/undo",
            "/branch",
            "/rollback",
        ):
            self.assertIn(endpoint, script)
        for action in ("Edit", "Pin", "Forget", "Undo", "Keep", "Cancel", "Fork", "Roll back"):
            self.assertIn(f'"{action}"', script)
        self.assertIn("Authorization", script)
        self.assertIn("textContent", script)
        for unsafe in ("innerHTML", "outerHTML", "document.write", "eval(", "localStorage"):
            self.assertNotIn(unsafe, script)

    def test_forgotten_relics_render_as_tombstones(self):
        _, body, _ = self._request("GET", "/")
        self.assertIn("dated tombstones", body)
        _, script, _ = self._request("GET", "/assets/app.js")
        self.assertIn("tombstoned", script)
        self.assertIn("dataset.memoryId", script)


if __name__ == "__main__":
    unittest.main()
