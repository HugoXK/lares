import base64
import hashlib
import hmac
import http.client
import json
import os
import pathlib
import re
import shutil
import subprocess
import threading
import time
import unittest
from unittest import mock

from lares.app import App
from lares.auth import sign_session
from lares.config import Config
from lares.observability import Metrics
from lares.repository import INBOX_STATES
from lares.server import LaresServer
from lares.service import PUBLIC_CITATION_FIELDS

APP_JS = pathlib.Path(__file__).resolve().parents[1] / "lares" / "web" / "app.js"


def extract_js_function(source: str, signature: str) -> str:
    """Return one balanced JavaScript function from the console source."""

    start = source.index(signature)
    depth = 0
    for index in range(start, len(source)):
        if source[index] == "{":
            depth += 1
        elif source[index] == "}":
            depth -= 1
            if depth == 0:
                return source[start : index + 1]
    raise AssertionError(f"unbalanced JavaScript function at {signature!r}")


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

    def _request(self, method, path, body=None, headers=None):
        status, payload, _ = self._request_full(method, path, body, headers)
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
        self.assertEqual(
            reply["citations"][0]["memory_id"], reply["memories_used"][0]["id"]
        )
        self.assertEqual(set(reply["citations"][0]), set(PUBLIC_CITATION_FIELDS))

        key = f"{conversation['id']}:{reply['turn']}"
        status, retrieval = self._request(
            "GET", f"/v1/turns/{key}/retrieval"
        )
        self.assertEqual(status, 200)
        self.assertEqual(retrieval["turn_id"], key)
        self.assertTrue(retrieval["candidates"])
        self.assertTrue(retrieval["prompt_hash"])
        status, missing = self._request(
            "GET", "/v1/turns/conv_missing:1/retrieval"
        )
        self.assertEqual(status, 404)
        self.assertEqual(missing["error"]["code"], "not_found")

    def test_deleted_memory_body_is_not_served_from_a_stored_snapshot(self):
        marker = "SECRET-MARKER-ZX81"
        status, conversation = self._request(
            "POST", "/v1/conversations", {"character_id": self.character["id"]}
        )
        self.assertEqual(status, 201)
        status, reply = self._request(
            "POST",
            f"/v1/conversations/{conversation['id']}/messages",
            {"text": f"I prefer {marker} tea."},
        )
        self.assertEqual(status, 200)
        memory_id = reply["memory_written"][0]["id"]
        status, second = self._request(
            "POST",
            f"/v1/conversations/{conversation['id']}/messages",
            {"text": "What drink do I like?"},
        )
        self.assertEqual(status, 200)
        key = f"{conversation['id']}:{second['turn']}"
        status, retrieval = self._request("GET", f"/v1/turns/{key}/retrieval")
        self.assertEqual(status, 200)
        self.assertIn(marker, json.dumps(retrieval))
        status, _ = self._request("DELETE", f"/v1/memories/{memory_id}")
        self.assertEqual(status, 200)
        status, retrieval = self._request("GET", f"/v1/turns/{key}/retrieval")
        self.assertEqual(status, 200)
        candidate = [
            item for item in retrieval["candidates"]
            if item["memory_id"] == memory_id
        ][0]
        self.assertIsNone(candidate["text"])
        self.assertNotIn(marker, json.dumps(retrieval))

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
        # Switch-level: tolerant status set + empty citations, not scope.
        done = [
            json.loads(line[len("data: "):])
            for line in body.splitlines()
            if line.startswith("data: ")
        ][-1]
        self.assertEqual(done["citations"], [])
        self.assertIn(done["grounding"]["status"], {"no_claims", "unsupported"})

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
        # #625 P07c-3: a replay is measured separately from a conflict.
        self.assertIn(
            "lares_idempotency_replays_total 1", self.server.metrics.render()
        )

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
        self.assertIn(
            "lares_idempotency_conflicts_total 1", self.server.metrics.render()
        )

    def test_idempotency_in_progress_is_a_conflict_not_a_replay(self):
        body = {"user_id": "u1", "amount": 4.99, "sku": "coins.small"}
        raw = json.dumps(body).encode("utf-8")
        self.server.app.repo.begin_idempotency(
            "busy-key",
            "POST",
            "/v1/billing/coins",
            hashlib.sha256(raw).hexdigest(),
            ttl=60,
            lease=60,
            owner="other-replica",
        )
        status, payload, _ = self._request_full(
            "POST", "/v1/billing/coins", body, {"Idempotency-Key": "busy-key"}
        )
        self.assertEqual(status, 409)
        self.assertEqual(payload["error"]["code"], "idempotency_in_progress")
        metrics = self.server.metrics.render()
        self.assertIn("lares_idempotency_conflicts_total 1", metrics)
        self.assertNotIn("lares_idempotency_replays_total", metrics)

    def test_ready_endpoint(self):
        status, payload, _ = self._request_full("GET", "/ready")
        self.assertEqual(status, 200)
        self.assertEqual(payload["status"], "ready")


    def test_memory_control_routes_round_trip(self):
        # Bulk controls refuse to sign without a secret, so this test turns
        # session auth on for its own requests and carries a signed bearer.
        self.server.app.auth_secret = "bulk-secret"
        token, _ = sign_session("operator", "bulk-secret", roles=("admin",))
        headers = {"Authorization": "Bearer " + token}
        conversation = self._request(
            "POST",
            "/v1/conversations",
            {"character_id": self.character["id"]},
            headers,
        )[1]
        self._request(
            "POST",
            f"/v1/conversations/{conversation['id']}/messages",
            {"text": "I prefer tea over coffee."},
            headers,
        )
        patterns = self._request(
            "GET", "/v1/memories/do-not-remember", headers=headers
        )
        self.assertEqual(patterns[0], 200)
        self.assertEqual(patterns[1]["count"], 0)

        created = self._request(
            "POST",
            "/v1/memories/do-not-remember",
            {"pattern": "salary"},
            headers,
        )
        self.assertEqual(created[0], 201)
        self.assertEqual(created[1]["pattern"]["pattern"], "salary")

        memories = self._request(
            "GET", f"/v1/characters/{self.character['id']}/memories", headers=headers
        )[1]["items"]
        tea_id = next(
            memory["id"] for memory in memories if "tea" in memory["text"]
        )
        preview = self._request(
            "POST",
            "/v1/memories/bulk/preview",
            {
                "operation": "patch",
                "ids": [tea_id],
                "patch": {"importance": 0.9},
            },
            headers,
        )
        self.assertEqual(preview[0], 200, preview[1])
        self.assertEqual(preview[1]["matched"], 1)

        applied = self._request(
            "PATCH",
            "/v1/memories/bulk",
            {"token": preview[1]["token"]},
            headers,
        )
        self.assertEqual(applied[0], 200, applied[1])
        self.assertEqual(
            applied[1]["results"], [{"id": tea_id, "status": "updated"}]
        )

        deleted = self._request(
            "DELETE", f"/v1/memories/{tea_id}", headers=headers
        )
        self.assertEqual(deleted[0], 200)
        stopped = self._request(
            "POST",
            "/v1/memories/undo",
            {"undo_token": deleted[1]["undo_token"]},
            headers,
        )
        self.assertEqual(stopped[0], 200)
        self.assertEqual(stopped[1]["restored"], 1)

        removed = self._request(
            "DELETE",
            f"/v1/memories/do-not-remember/{created[1]['pattern']['id']}",
            headers=headers,
        )
        self.assertEqual(removed[0], 200)
        self.assertEqual(
            self._request(
                "GET", "/v1/memories/do-not-remember", headers=headers
            )[1]["count"],
            0,
        )


    # ------------------------------------------------------------------ inbox
    def _seed_inbox_item(self, decision_id, **fields):
        item = {
            "decision_id": decision_id,
            "tenant_id": "default",
            "user_id": "local",
            "character_id": self.character["id"],
        }
        item.update(fields)
        return self.server.app.repo.save_inbox_item(item)

    def test_inbox_list_hides_state_filters_and_paginates(self):
        live_snooze = time.time() + 3600
        self._seed_inbox_item(
            "dec_1", id="inb_1", created_at=1001.0
        )
        self._seed_inbox_item(
            "dec_2",
            id="inb_2",
            created_at=1002.0,
            state="read",
            read_at=1002.5,
        )
        self._seed_inbox_item(
            "dec_3",
            id="inb_3",
            created_at=1003.0,
            state="snoozed",
            snoozed_until=live_snooze,
        )
        self._seed_inbox_item(
            "dec_4",
            id="inb_4",
            created_at=1004.0,
            state="snoozed",
            snoozed_until=1.0,
        )
        self._seed_inbox_item(
            "dec_5",
            id="inb_5",
            created_at=1005.0,
            state="dismissed",
            dismissed_at=1005.0,
        )
        self._seed_inbox_item("dec_6", id="inb_6", created_at=1006.0)
        self._seed_inbox_item(
            "dec_other_user",
            id="inb_ou",
            user_id="other",
            created_at=2001.0,
        )
        self._seed_inbox_item(
            "dec_other_tenant",
            id="inb_ot",
            tenant_id="other",
            created_at=2002.0,
        )

        status, payload = self._request("GET", "/v1/inbox")
        self.assertEqual(status, 200)
        self.assertEqual(
            [item["id"] for item in payload["items"]],
            ["inb_6", "inb_4", "inb_2", "inb_1"],
        )
        self.assertIsNone(payload["next_cursor"])
        self.assertEqual(
            set(payload["items"][0]),
            {
                "id",
                "decision_id",
                "tenant_id",
                "user_id",
                "character_id",
                "created_at",
                "read_at",
                "dismissed_at",
                "snoozed_until",
                "state",
            },
        )

        status, snoozed = self._request("GET", "/v1/inbox?state=snoozed")
        self.assertEqual(status, 200)
        self.assertEqual(
            [item["id"] for item in snoozed["items"]], ["inb_4", "inb_3"]
        )
        status, dismissed = self._request("GET", "/v1/inbox?state=dismissed")
        self.assertEqual(status, 200)
        self.assertEqual([item["id"] for item in dismissed["items"]], ["inb_5"])
        status, read = self._request("GET", "/v1/inbox?state=read")
        self.assertEqual(status, 200)
        self.assertEqual([item["id"] for item in read["items"]], ["inb_2"])

        status, bad = self._request("GET", "/v1/inbox?state=archived")
        self.assertEqual(status, 400)
        self.assertEqual(bad["error"]["code"], "bad_request")

        seen = []
        cursor = None
        for _ in range(10):
            path = "/v1/inbox?limit=1"
            if cursor is not None:
                path += "&cursor=" + cursor
            status, page = self._request("GET", path)
            self.assertEqual(status, 200)
            self.assertLessEqual(len(page["items"]), 1)
            seen.extend(item["id"] for item in page["items"])
            cursor = page["next_cursor"]
            if cursor is None:
                break
        self.assertEqual(seen, ["inb_6", "inb_4", "inb_2", "inb_1"])

    def test_inbox_transitions_are_scoped_idempotent_and_state_checked(self):
        unread = self._seed_inbox_item("dec_u", id="inb_u", created_at=1001.0)
        snoozed = self._seed_inbox_item(
            "dec_z", id="inb_z", created_at=1002.0
        )
        dismissed = self._seed_inbox_item(
            "dec_d",
            id="inb_d",
            created_at=1003.0,
            state="dismissed",
            dismissed_at=1003.0,
        )
        started = self._seed_inbox_item(
            "dec_s", id="inb_s", created_at=1004.0, state="started"
        )
        foreign_user = self._seed_inbox_item(
            "dec_fu", id="inb_fu", user_id="other", created_at=1005.0
        )
        foreign_tenant = self._seed_inbox_item(
            "dec_ft", id="inb_ft", tenant_id="other", created_at=1006.0
        )

        status, item = self._request(
            "POST", f"/v1/inbox/{unread['id']}/read"
        )
        self.assertEqual(status, 200)
        self.assertEqual(item["state"], "read")
        self.assertIsInstance(item["read_at"], (int, float))
        first_read_at = item["read_at"]
        status, again = self._request(
            "POST", f"/v1/inbox/{unread['id']}/read"
        )
        self.assertEqual(status, 200)
        self.assertEqual(again["read_at"], first_read_at)

        for item in (dismissed, started):
            status, payload = self._request(
                "POST", f"/v1/inbox/{item['id']}/read"
            )
            self.assertEqual(status, 409)
            self.assertEqual(payload["error"]["code"], "invalid_state")

        status, item = self._request(
            "POST", f"/v1/inbox/{unread['id']}/dismiss"
        )
        self.assertEqual(status, 200)
        self.assertEqual(item["state"], "dismissed")
        self.assertIsInstance(item["dismissed_at"], (int, float))
        first_dismissed_at = item["dismissed_at"]
        status, again = self._request(
            "POST", f"/v1/inbox/{unread['id']}/dismiss"
        )
        self.assertEqual(status, 200)
        self.assertEqual(again["dismissed_at"], first_dismissed_at)
        status, default_list = self._request("GET", "/v1/inbox")
        self.assertNotIn(
            unread["id"], [row["id"] for row in default_list["items"]]
        )
        status, dismissed_list = self._request(
            "GET", "/v1/inbox?state=dismissed"
        )
        self.assertIn(
            unread["id"], [row["id"] for row in dismissed_list["items"]]
        )
        status, payload = self._request(
            "POST", f"/v1/inbox/{started['id']}/dismiss"
        )
        self.assertEqual(status, 409)
        self.assertEqual(payload["error"]["code"], "invalid_state")

        until = time.time() + 3600
        status, item = self._request(
            "POST", f"/v1/inbox/{snoozed['id']}/snooze", {"until": until}
        )
        self.assertEqual(status, 200)
        self.assertEqual(item["state"], "snoozed")
        self.assertAlmostEqual(item["snoozed_until"], until, places=3)
        status, default_list = self._request("GET", "/v1/inbox")
        self.assertNotIn(
            snoozed["id"], [row["id"] for row in default_list["items"]]
        )
        status, snoozed_list = self._request("GET", "/v1/inbox?state=snoozed")
        self.assertIn(
            snoozed["id"], [row["id"] for row in snoozed_list["items"]]
        )
        for item in (dismissed, started):
            status, payload = self._request(
                "POST",
                f"/v1/inbox/{item['id']}/snooze",
                {"until": until},
            )
            self.assertEqual(status, 409)
            self.assertEqual(payload["error"]["code"], "invalid_state")

        for item in (foreign_user, foreign_tenant):
            for action, body in (
                ("read", None),
                ("dismiss", None),
                ("snooze", {"until": until}),
            ):
                status, payload = self._request(
                    "POST", f"/v1/inbox/{item['id']}/{action}", body
                )
                self.assertEqual(status, 404)
                self.assertEqual(payload["error"]["code"], "not_found")
                self.assertEqual(
                    payload["error"]["message"], "inbox item not found"
                )
            self.assertEqual(
                self.server.app.repo.get_inbox_item(item["id"])["state"],
                "unread",
            )

        for action, body in (
            ("read", None),
            ("dismiss", None),
            ("snooze", {"until": until}),
        ):
            status, payload = self._request(
                "POST", f"/v1/inbox/inb_missing/{action}", body
            )
            self.assertEqual(status, 404)
            self.assertEqual(payload["error"]["code"], "not_found")

    def test_inbox_snooze_validates_until_after_scope(self):
        item = self._seed_inbox_item("dec_v", id="inb_v", created_at=1001.0)
        malformed = [
            None,
            {},
            {"until": "123"},
            {"until": True},
            {"until": [123]},
            [1],
        ]
        for body in malformed:
            status, payload = self._request(
                "POST", f"/v1/inbox/{item['id']}/snooze", body
            )
            self.assertEqual(status, 400)
            self.assertEqual(payload["error"]["code"], "bad_request")
            self.assertEqual(
                payload["error"]["message"],
                "until must be a finite number of epoch seconds",
            )
        status, payload = self._request(
            "POST", f"/v1/inbox/{item['id']}/snooze", {"until": 1}
        )
        self.assertEqual(status, 400)
        self.assertEqual(payload["error"]["code"], "bad_request")
        self.assertEqual(payload["error"]["message"], "until must be after now")

        status, payload = self._request(
            "POST", "/v1/inbox/inb_missing/snooze", {"until": "bad"}
        )
        self.assertEqual(status, 404)
        self.assertEqual(payload["error"]["code"], "not_found")
        self.assertEqual(
            self.server.app.repo.get_inbox_item(item["id"])["state"], "unread"
        )

    def test_inbox_routes_require_a_principal_subject(self):
        principal = {
            "sub": "",
            "mode": "static",
            "tenant_id": "default",
            "roles": ["admin"],
        }
        with mock.patch.object(
            self.server.app, "_authenticate", return_value=principal
        ):
            for method, path, body in (
                ("GET", "/v1/inbox", None),
                ("POST", "/v1/inbox/inb_x/read", None),
                ("POST", "/v1/inbox/inb_x/dismiss", None),
                ("POST", "/v1/inbox/inb_x/snooze", {"until": 1}),
            ):
                status, payload = self.server.app.dispatch(
                    method, path, body=body
                )
                self.assertEqual(status, 401)
                self.assertEqual(payload["error"]["code"], "unauthorized")

    def test_openapi_documents_inbox_routes_and_item_schema(self):
        status, spec = self._request("GET", "/openapi.json")
        self.assertEqual(status, 200)
        paths = spec["paths"]
        self.assertIn("get", paths["/v1/inbox"])
        for action in ("read", "dismiss", "snooze"):
            path = f"/v1/inbox/{{id}}/{action}"
            self.assertIn(path, paths)
            self.assertIn("post", paths[path])
            parameters = paths[path]["post"]["parameters"]
            self.assertEqual(
                [(p["name"], p["in"], p["required"]) for p in parameters],
                [("id", "path", True)],
            )
        params = {
            p["name"]: p for p in paths["/v1/inbox"]["get"]["parameters"]
        }
        self.assertEqual(
            params["state"]["schema"]["enum"], list(INBOX_STATES)
        )
        self.assertEqual(params["limit"]["schema"]["type"], "integer")
        self.assertEqual(params["cursor"]["schema"]["type"], "string")
        snooze_body = paths["/v1/inbox/{id}/snooze"]["post"]["requestBody"]
        snooze_schema = snooze_body["content"]["application/json"]["schema"]
        self.assertEqual(snooze_schema["required"], ["until"])
        self.assertEqual(snooze_schema["properties"]["until"]["type"], "number")
        schema = spec["components"]["schemas"]["InboxItem"]
        self.assertEqual(
            set(schema["properties"]),
            {
                "id",
                "decision_id",
                "tenant_id",
                "user_id",
                "character_id",
                "created_at",
                "read_at",
                "dismissed_at",
                "snoozed_until",
                "state",
            },
        )
        self.assertEqual(
            schema["properties"]["state"]["enum"], list(INBOX_STATES)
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


class SessionIssuanceServerTests(unittest.TestCase):
    def setUp(self):
        self.server = LaresServer(
            App(token="operator-secret", auth_secret="secret"), port=0
        )
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.port = self.server.server_address[1]

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)

    def _request(self, body, headers=None):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        request_headers = dict(headers or {})
        request_headers.setdefault("Content-Type", "application/json")
        connection.request(
            "POST",
            "/v1/auth/session",
            body=json.dumps(body),
            headers=request_headers,
        )
        response = connection.getresponse()
        raw = response.read()
        status = response.status
        connection.close()
        return status, json.loads(raw.decode("utf-8"))

    def test_anonymous_http_session_request_is_rejected(self):
        status, payload = self._request({"user_id": "victim"})
        self.assertEqual(status, 401)
        self.assertEqual(payload["error"]["code"], "authentication_required")

    def test_operator_http_session_request_is_issued(self):
        status, payload = self._request(
            {"user_id": "u1", "tenant_id": "tenant-a"},
            {"Authorization": "Bearer operator-secret"},
        )
        self.assertEqual(status, 201)
        self.assertEqual(payload["tenant_id"], "tenant-a")
        self.assertTrue(payload["token"])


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

    def _metrics_with_unmatched(self, timeout=2.0):
        """Poll ``/metrics`` until ``unmatched`` lands; a scrape is eventually
        consistent with the request that just returned, so a single read is a
        race, not an invariant (#172)."""
        deadline = time.monotonic() + timeout
        while True:
            body = self._metrics()
            if "unmatched" in self._duration_path_labels(body):
                return body
            if time.monotonic() >= deadline:
                return body
            time.sleep(0.02)

    def _duration_path_labels(self, body):
        values = []
        for line in body.splitlines():
            if not line.startswith("lares_request_duration_seconds_sum{"):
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
            r'lares_request_duration_seconds_count\{[^}]*'
            r'path="/v1/dsar/\{user_id\}/export"[^}]*\} 1\b',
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

    def test_metrics_scrape_sees_the_last_duration_row_on_a_retry(self):
        # Deterministic witness for the duration-row race (#172): hold the
        # `unmatched` observation, prove one scrape cannot see it, then release
        # on a timer *after* the first attempt and let the bounded retry
        # collect it.  The order is load-bearing: releasing first lets a
        # single-scrape body pass ~98/100 times.
        release = threading.Event()
        entered = threading.Event()
        original_observe = Metrics.observe

        def held_observe(metrics, name, value, labels=None):
            if labels is not None and labels.get("path") == "unmatched":
                entered.set()
                release.wait(timeout=5)
            original_observe(metrics, name, value, labels)

        try:
            with mock.patch.object(Metrics, "observe", held_observe):
                for path in ("/health", "/ready"):
                    self.assertEqual(self._request("GET", path)[0], 200, path)
                self.assertEqual(self._request("GET", "/healthz")[0], 404)
                self.assertTrue(entered.wait(timeout=2))
                body = self._metrics()
                self.assertNotIn("unmatched", self._duration_path_labels(body))

                threading.Timer(0.2, release.set).start()
                body = self._metrics_with_unmatched()
                self.assertIn("unmatched", self._duration_path_labels(body))
        finally:
            release.set()

    def test_latency_slis_are_histograms_with_bounded_labels(self):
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
        conversation = self._request(
            "POST", "/v1/conversations", {"character_id": character["id"]}
        )[1]
        self.assertEqual(
            self._request(
                "POST",
                f"/v1/conversations/{conversation['id']}/messages",
                {"text": "hello"},
            )[0],
            200,
        )
        self.assertEqual(
            self._request(
                "GET", "/v1/admin/audit?since=0&until=9999999999"
            )[0],
            200,
        )

        body = self._metrics()
        self._request("GET", "/nope")
        body = self._metrics()
        self.assertIn("# TYPE lares_request_latency_seconds histogram", body)
        self.assertIn("# TYPE lares_retrieval_latency_seconds histogram", body)
        self.assertIn("# TYPE lares_audit_query_latency_seconds histogram", body)
        self.assertIn('route="unmatched"', body)
        self.assertIn(
            'route="/v1/conversations/{conversation_id}/messages"', body
        )

    def test_anonymous_probes_and_metrics_stay_available(self):
        for path in ("/health", "/ready"):
            self.assertEqual(self._request("GET", path)[0], 200, path)
        # There is no /healthz; it must not become a probe by accident.
        self.assertEqual(self._request("GET", "/healthz")[0], 404)

        body = self._metrics_with_unmatched()
        labels = self._duration_path_labels(body)
        self.assertIn("/health", labels)
        self.assertIn("/ready", labels)
        self.assertIn("unmatched", labels)


class StaticConsoleTests(unittest.TestCase):
    """The no-build Lararium console is served before the API gate."""

    def setUp(self):
        self.server = LaresServer(App(), port=0)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.port = self.server.server_address[1]

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)

    def _get(self, path, method="GET"):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        connection.request(method, path)
        response = connection.getresponse()
        body = response.read()
        headers = dict(response.getheaders())
        status = response.status
        connection.close()
        return status, body, headers

    def test_root_and_aliases_serve_the_console(self):
        for path in ("/", "/index.html", "/ui", "/ui/"):
            status, body, headers = self._get(path)
            self.assertEqual(status, 200, path)
            self.assertTrue(headers["Content-Type"].startswith("text/html"), path)
            self.assertIn(b"Lararium", body)
            self.assertIn(b"/assets/app.js", body)
            self.assertIn("Content-Security-Policy", headers)
            self.assertIn("default-src 'self'", headers["Content-Security-Policy"])
            self.assertNotIn(b"LARES_TOKEN", body)
            self.assertNotIn(b"secret", body)

    def test_assets_have_types_and_cache_is_private(self):
        types = {
            "/assets/app.js": "text/javascript",
            "/assets/i18n.js": "text/javascript",
            "/assets/locale.js": "text/javascript",
            "/assets/theme.js": "text/javascript",
            "/assets/style.css": "text/css",
            "/assets/hearth.webp": "image/webp",
            "/assets/favicon.svg": "image/svg+xml",
        }
        for path, expected in types.items():
            status, body, headers = self._get(path)
            self.assertEqual(status, 200, path)
            self.assertTrue(headers["Content-Type"].startswith(expected), path)
            self.assertTrue(body, path)
            self.assertEqual(headers.get("Cache-Control"), "no-cache")

    def test_missing_asset_is_a_real_404(self):
        status, body, headers = self._get("/assets/nope.js")
        self.assertEqual(status, 404)
        self.assertTrue(headers["Content-Type"].startswith("application/json"))
        self.assertEqual(json.loads(body)["error"]["code"], "not_found")

    def test_traversal_paths_never_escape_the_web_directory(self):
        # Regression for the CodeQL py/path-injection report on the console
        # asset handler: no route spelling may read a file outside lares/web.
        # The first two point at a file that really exists (lares/web is the
        # root, so ".." escapes to lares/server.py and "../../" to the repo
        # copy); on a naive handler they return that file. The encoded pair
        # documents that dot segments are never decoded on this route.
        attempts = (
            "/assets/../server.py",
            "/assets/../../lares/server.py",
            "/assets/%2e%2e/server.py",
            "/assets/..%2fserver.py",
        )
        for path in attempts:
            status, body, headers = self._get(path)
            self.assertEqual(status, 404, path)
            self.assertTrue(
                headers["Content-Type"].startswith("application/json"), path
            )
            self.assertEqual(json.loads(body)["error"]["code"], "not_found", path)
            # Nothing from source files may leak into the response body.
            self.assertNotIn(b"STATIC_ROUTES", body, path)
            self.assertNotIn(b"def _send_static", body, path)
            self.assertNotIn(b"import socket", body, path)

    def test_head_serves_headers_without_a_body(self):
        status, body, headers = self._get("/", method="HEAD")
        self.assertEqual(status, 200)
        self.assertEqual(body, b"")
        self.assertGreater(int(headers["Content-Length"]), 0)

    def test_unknown_route_still_404s(self):
        status, body, _ = self._get("/nope")
        self.assertEqual(status, 404)
        self.assertEqual(json.loads(body)["error"]["code"], "not_found")

    def test_every_console_string_resolves_in_both_locales(self):
        """Both locales must carry every key the shipped shell asks for.

        The keys are derived from what actually ships - each t("...") and
        plural(..., "...") literal plus every data-i18n* attribute - so a
        removed or half-written entry fails here instead of degrading to the
        key at runtime.
        """

        status, body, headers = self._get("/assets/locale.js")
        self.assertEqual(status, 200)
        self.assertTrue(headers["Content-Type"].startswith("text/javascript"))
        boot = body.decode("utf-8")
        entries = {}
        pattern = re.compile(
            r'^\s*"([a-z0-9._]+)"\s*:\s*(\[.*\]),?\s*$', re.MULTILINE
        )
        for match in pattern.finditer(boot):
            key, raw = match.group(1), match.group(2)
            values = json.loads(raw)
            self.assertEqual(len(values), 2, key)
            self.assertTrue(all(isinstance(value, str) for value in values), key)
            entries[key] = values
        self.assertGreater(len(entries), 50)

        used = set()
        for path in ("/assets/app.js", "/assets/i18n.js"):
            status, body, _ = self._get(path)
            self.assertEqual(status, 200, path)
            script = body.decode("utf-8")
            self.assertNotIn("Intl.DateTimeFormat(undefined", script, path)
            used.update(re.findall(r'\bt\(\s*"([^"]+)"', script))
            used.update(re.findall(r'\bplural\(\s*[^,]+,\s*"([^"]+)"', script))

        status, body, _ = self._get("/")
        self.assertEqual(status, 200)
        page = body.decode("utf-8")
        # The page carries an explicit switch and a fallback string per node.
        self.assertIn('data-locale="zh"', page)
        self.assertIn('data-i18n="motto"', page)
        self.assertIn('data-i18n-placeholder="composer.placeholder"', page)
        used.update(re.findall(r'data-i18n(?:-[a-z]+)?="([^"]+)"', page))

        self.assertGreater(len(used), 50)
        self.assertEqual(
            sorted(key for key in used if key not in entries),
            [],
            "the served shell asks for keys the dictionary does not carry",
        )
        # Both locales must render real text, never the key itself.
        for key in sorted(used):
            english, chinese = entries[key]
            self.assertTrue(english.strip(), key)
            self.assertTrue(chinese.strip(), key)
            self.assertNotEqual(english, key, key)
            self.assertNotEqual(chinese, key, key)

    def test_locale_boot_blocks_before_the_stylesheet(self):
        status, body, _ = self._get("/")
        self.assertEqual(status, 200)
        page = body.decode("utf-8")
        boot = page.find('<script src="/assets/locale.js"></script>')
        self.assertGreaterEqual(boot, 0, "the pre-paint locale boot is missing")
        stylesheet = page.find('<link rel="stylesheet"')
        self.assertGreaterEqual(stylesheet, 0)
        self.assertLess(boot, stylesheet, "the boot must block before the stylesheet")
        tag = re.search(r'<script[^>]*src="/assets/locale.js"[^>]*>', page)
        self.assertIsNotNone(tag)
        for attribute in ("async", "defer", "module"):
            self.assertNotIn(
                attribute, tag.group(0), "the boot must run before the page paints"
            )
        # The console policy is script-src/style-src 'self', so an inline boot
        # or an inline no-flash rule would be dropped; both ship as files.
        self.assertNotIn("<style", page)
        self.assertEqual(re.findall(r"<script(?![^>]*\bsrc=)", page), [])
        _, css, _ = self._get("/assets/style.css")
        self.assertIn(b"html[data-booting] body", css)

        _, body, headers = self._get("/assets/locale.js")
        self.assertTrue(headers["Content-Type"].startswith("text/javascript"))
        source = body.decode("utf-8")
        self.assertIn('var STORE = "lares.locale"', source)
        self.assertIn("localStorage.getItem(STORE)", source)
        self.assertIn("document.documentElement", source)
        self.assertIn("[data-i18n]", source)
        self.assertIn("root.dataset.booting", source)
        # The stored choice wins over the browser's ambient language.
        self.assertLess(
            source.index("localStorage.getItem(STORE)"),
            source.index("navigator.language"),
        )
        # One dictionary, owned by the blocking boot instead of the module.
        _, module, _ = self._get("/assets/i18n.js")
        module = module.decode("utf-8")
        self.assertIn("LaresI18nData", module)
        self.assertNotIn('"motto":', module)

    def test_console_discloses_that_the_companion_is_ai(self):
        status, body, _ = self._get("/")
        self.assertEqual(status, 200)
        page = body.decode("utf-8")
        self.assertIn('id="ai-notice"', page)
        self.assertIn('data-i18n="ai.notice"', page)
        self.assertIn('id="ai-notice-ack"', page)
        self.assertIn('data-i18n="ai.badge"', page)
        _, body, _ = self._get("/assets/app.js")
        script = body.decode("utf-8")
        self.assertIn("lares.aiNotice", script)
        # #628: the stored acknowledgement has to actually hide the notice, so
        # the JS keeps toggling the attribute and the served stylesheet must
        # carry a rule that beats its own author `display: flex`. The comment
        # on the rule is not enough - a UA `[hidden]` loses to any author
        # declaration, which is what the review caught.
        self.assertIn("aiNotice.hidden = aiNoticeAcknowledged()", script)
        self.assertIn("aiNotice.hidden = true", script)
        _, body, _ = self._get("/assets/style.css")
        sheet = body.decode("utf-8")
        start = sheet.index(".ai-notice[hidden]")
        self.assertIn("display: none", sheet[start:start + 60])
        # The guard must be a later rule than the base one, so a reader sees
        # the fix at the place the bug was introduced.
        self.assertLess(sheet.index(".ai-notice {"), start)

    @unittest.skipUnless(shutil.which("node"), "node is needed to run the boot")
    def test_locale_boot_honours_the_stored_locale(self):
        _, body, _ = self._get("/assets/locale.js")
        harness = r"""
const fs = require("fs");
const store = { "lares.locale": "zh" };
const nodes = [{ dataset: { i18n: "motto" }, textContent: "English" }];
const listeners = {};
global.localStorage = { getItem: (key) => (key in store ? store[key] : null) };
global.navigator = { language: "en-US" };
const root = { lang: "en", dataset: {} };
global.document = {
  readyState: "loading",
  title: "",
  documentElement: root,
  querySelectorAll: (selector) => (selector === "[data-i18n]" ? nodes : []),
  addEventListener: (name, fn) => { listeners[name] = fn; },
};
eval(fs.readFileSync(0, "utf8"));
const before = {
  lang: root.lang,
  locale: root.dataset.locale,
  booting: root.dataset.booting,
};
document.readyState = "interactive";
listeners.readystatechange();
console.log(JSON.stringify({
  before,
  lang: root.lang,
  locale: root.dataset.locale,
  booting: root.dataset.booting,
  title: document.title,
  motto: nodes[0].textContent,
}));
"""
        result = subprocess.run(
            ["node", "-e", harness], input=body, capture_output=True, check=False
        )
        self.assertEqual(result.returncode, 0, result.stderr.decode("utf-8"))
        painted = json.loads(result.stdout.decode("utf-8"))
        # lang is set while the blocking script runs; the text follows with the
        # parsed DOM, and the no-flash attribute is gone once it has.
        self.assertEqual(painted["before"]["lang"], "zh-CN")
        self.assertEqual(painted["before"]["booting"], "true")
        self.assertEqual(painted["lang"], "zh-CN")
        self.assertEqual(painted["locale"], "zh")
        self.assertNotIn("booting", painted)
        self.assertEqual(painted["title"], "Lares — 家灵")
        self.assertEqual(painted["motto"], "陪伴，是一间你会一再回来的房间。")

    @unittest.skipUnless(shutil.which("node"), "node is needed to run the module")
    def test_missing_translation_falls_back_to_english(self):
        _, body, _ = self._get("/assets/i18n.js")
        encoded = base64.b64encode(body).decode("ascii")
        harness = r"""
globalThis.localStorage = { getItem: () => null, setItem: () => {} };
Object.defineProperty(globalThis, "navigator", {
  value: { language: "en-US" },
  configurable: true,
});
globalThis.LaresI18nData = {
  STORE: "lares.locale",
  LOCALES: ["en", "zh"],
  TAG: { en: "en", zh: "zh-CN" },
  DICT: { "half.written": ["English side", ""] },
};
const mod = await import("data:text/javascript;base64," + process.argv[1]);
const en = mod.t("half.written");
mod.setLocale("zh");
console.log(JSON.stringify({
  en,
  zh: mod.t("half.written"),
  plural: mod.plural(2, "half.written"),
  locale: mod.getLocale(),
}));
"""
        result = subprocess.run(
            ["node", "--input-type=module", "-e", harness, encoded],
            capture_output=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr.decode("utf-8"))
        rendered = json.loads(result.stdout.decode("utf-8"))
        self.assertEqual(rendered["en"], "English side")
        self.assertEqual(
            rendered["zh"], "English side", "an empty translation falls back to English"
        )
        self.assertEqual(rendered["plural"], "2 English side")
        self.assertEqual(rendered["locale"], "zh")

    @unittest.skipUnless(shutil.which("node"), "node is needed to run the module")
    def test_dates_follow_the_chosen_locale(self):
        _, body, _ = self._get("/assets/i18n.js")
        encoded = base64.b64encode(body).decode("ascii")
        harness = r"""
Object.defineProperty(globalThis, "navigator", {
  value: { language: "en-US" },
  configurable: true,
});
globalThis.localStorage = { getItem: () => null, setItem: () => {} };
globalThis.LaresI18nData = {
  STORE: "lares.locale",
  LOCALES: ["en", "zh"],
  TAG: { en: "en", zh: "zh-CN" },
  DICT: {},
};
const mod = await import("data:text/javascript;base64," + process.argv[1]);
const stamp = "2026-12-07T12:00:00Z";
const en = mod.formatDate(stamp);
mod.setLocale("zh");
console.log(JSON.stringify({ en, zh: mod.formatDate(stamp) }));
"""
        result = subprocess.run(
            ["node", "--input-type=module", "-e", harness, encoded],
            capture_output=True,
            check=False,
            env={**os.environ, "TZ": "UTC"},
        )
        self.assertEqual(result.returncode, 0, result.stderr.decode("utf-8"))
        dates = json.loads(result.stdout.decode("utf-8"))
        self.assertEqual(dates["en"], "Dec 7, 2026")
        self.assertNotIn("年", dates["en"])
        self.assertIn("年", dates["zh"])
        self.assertIn("2026", dates["zh"])

    def test_console_streams_and_cites_the_turn(self):
        status, body, headers = self._get("/assets/app.js")
        self.assertEqual(status, 200)
        self.assertTrue(headers["Content-Type"].startswith("text/javascript"))
        script = body.decode("utf-8")
        # A first page is the oldest rows, so the client must follow the cursor;
        # replies arrive over SSE with the evidence behind them; a bad reply can
        # be re-run; and a late frame must not write into another room.
        for needle in (
            "next_cursor", "cursor=", "stream=1", 'event === "chunk"',
            'event === "done"', "TextDecoder", "citations", "grounding",
            "memories_used", "memory_written", "/regenerate", "AbortController",
            "matched_terms", "ReadableStream",
        ):
            self.assertIn(needle, script)

    @unittest.skipUnless(shutil.which("node"), "node is required to drive the console pager")
    def test_console_paging_helper_walks_every_message_and_stops_on_a_stuck_cursor(self):
        helper = extract_js_function(
            APP_JS.read_text(encoding="utf-8"), "async function apiAll(path) {"
        )
        harness = """
const PAGE_LIMIT = 100;
const MAX_PAGES = 50;
class ApiError extends Error {
  constructor(message, status) {
    super(message);
    this.status = status;
  }
}
const transcript = Array.from({ length: 120 }, (_, index) => ({
  id: `msg_${String(index).padStart(3, "0")}`,
}));
let calls = 0;
let mode = "walk";

async function api(url) {
  calls += 1;
  const params = new URL(url, "http://localhost").searchParams;
  const size = Math.min(Number(params.get("limit")) || 0, 50);
  const raw = params.get("cursor");
  if (mode === "stuck") {
    return { items: transcript.slice(0, size), next_cursor: "stuck" };
  }
  if (mode === "endless") {
    return { items: transcript.slice(0, size), next_cursor: `cursor-${calls}` };
  }
  const offset = raw ? Number(raw.slice("cursor-".length)) : 0;
  return {
    items: transcript.slice(offset, offset + size),
    next_cursor: offset + size < transcript.length ? `cursor-${offset + size}` : null,
  };
}

__APIALL__

async function main() {
  const walked = await apiAll("/v1/conversations/conv_1/messages");
  const walkedCalls = calls;

  calls = 0;
  mode = "stuck";
  let stuck = null;
  try {
    await apiAll("/v1/conversations/conv_1/messages");
  } catch (error) {
    stuck = { message: error.message, calls };
  }

  calls = 0;
  mode = "endless";
  let capped = null;
  try {
    await apiAll("/v1/conversations/conv_1/messages");
  } catch (error) {
    capped = { message: error.message, calls };
  }

  console.log(JSON.stringify({
    ids: walked.map((item) => item.id),
    walkedCalls,
    stuck,
    capped,
  }));
}

main().catch((error) => {
  console.error(error);
  process.exit(1);
});
"""
        completed = subprocess.run(
            ["node", "-e", harness.replace("__APIALL__", helper)],
            capture_output=True,
            text=True,
            timeout=20,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        result = json.loads(completed.stdout)
        expected = [f"msg_{index:03d}" for index in range(120)]
        self.assertEqual(len(result["ids"]), 120)
        self.assertEqual(len(set(result["ids"])), 120)
        self.assertEqual(result["ids"], expected)
        self.assertEqual(result["ids"], sorted(result["ids"]))
        self.assertEqual(result["walkedCalls"], 3)
        self.assertIsNotNone(result["stuck"], "a repeated cursor must stop the walk")
        self.assertIn("could not page further", result["stuck"]["message"].lower())
        self.assertEqual(result["stuck"]["calls"], 2)
        self.assertIsNotNone(result["capped"], "the page cap must not truncate silently")
        self.assertIn("could not page further", result["capped"]["message"].lower())
        self.assertEqual(result["capped"]["calls"], 50)

    def test_console_forget_asks_then_offers_an_undo(self):
        status, body, headers = self._get("/assets/app.js")
        self.assertEqual(status, 200)
        self.assertTrue(headers["Content-Type"].startswith("text/javascript"))
        script = body.decode("utf-8")
        # The ribbon lists tombstones so the 24-hour undo stays reachable.
        self.assertIn("status=all", script)
        self.assertIn('!== "superseded"', script)
        # A first click only opens a confirmation; DELETE is sent from the
        # confirmation button. The copy lives in the dictionary because the
        # receipt uses the same two-click row now (#626).
        self.assertIn('t("relic.forget.confirm")', script)
        self.assertIn("function confirmRow(", script)
        self.assertIn('method: "DELETE"', script)
        # The tombstone shows when and why it was forgotten and can be undone
        # until the service's window closes.
        self.assertIn("deleted_at", script)
        self.assertIn("tombstone_reason", script)
        self.assertIn("/v1/memories/undo", script)
        self.assertIn("undo_token", script)
        self.assertIn("undo_expires_at", script)
        self.assertIn('t("memory.expired")', script)

    def test_console_tombstone_row_omits_the_forgotten_body(self):
        status, body, _ = self._get("/assets/app.js")
        self.assertEqual(status, 200)
        script = body.decode("utf-8")

        # The row asks a helper whether the body is visible; a tombstoned
        # memory gets no text node at all, not a styled/hidden copy.
        helper = re.search(
            r"function visibleRelicText\(memory\) \{(.*?)\n\}", script, re.S
        )
        self.assertIsNotNone(helper, "the row body guard is served")
        guard = helper.group(1)
        self.assertIn('memory.status === "tombstoned"', guard)
        self.assertIn("return null", guard)
        self.assertIn("return memory.text", guard)

        render = re.search(r"function renderMemories\(\) \{.*?\n\}", script, re.S)
        self.assertIsNotNone(render)
        self.assertIn("visibleRelicText(memory)", render.group(0))
        self.assertNotIn("text: memory.text", render.group(0))

        tombstone = re.search(r"function tombstoneLine\(memory\) \{.*?\n\}", script, re.S)
        self.assertIsNotNone(tombstone)
        self.assertNotIn("memory.text", tombstone.group(0))

    def test_console_translates_the_room_it_renders(self):
        status, body, _ = self._get("/assets/locale.js")
        self.assertEqual(status, 200)
        module = body.decode("utf-8")
        status, body, _ = self._get("/assets/app.js")
        self.assertEqual(status, 200)
        script = body.decode("utf-8")

        for key in (
            "note.used",
            "note.written",
            "note.room.ready",
            "relic.pin",
            "relic.importance",
            "hearth.meter",
            "status.tombstoned",
            "memory.preference",
            "note.forgetting",
            "note.forgotten",
            "note.restoring",
            "note.restored",
        ):
            self.assertIn(f'"{key}"', module)

        # Static t()/plural() keys and data-i18n* attributes are derived by
        # test_every_console_string_resolves_in_both_locales; this test covers
        # the token families a helper builds at runtime, so renaming
        # "status.active" reds here instead of leaking English into the room.
        block = re.search(r"const LABEL_TOKENS = \{(.*?)\n\};", script, re.DOTALL)
        self.assertIsNotNone(block, "app.js must declare LABEL_TOKENS")
        families = {
            family: json.loads(tokens)
            for family, tokens in re.findall(
                r'"?([a-z.]+)"?\s*:\s*(\[[^\]]*\])', block.group(1)
            )
        }
        self.assertEqual(
            sorted(families),
            ["hearth.kind", "memory", "screen", "status"],
        )
        for family, tokens in families.items():
            self.assertIn(f'tokenLabel("{family}"', script)
            self.assertTrue(tokens, family)
            for token in tokens:
                self.assertIn(f'"{family}.{token}"', module, f"{family}.{token}")
        for needle in (
            't("note.replying")',
            't("note.room.open")',
            't("note.room.ready")',
            'say(roomNote, t("note.lar.opened"',
            'plural(used, "relic")',
            "kindLabel(memory.kind)",
            'screenLabel(message.meta.screen_action)',
            't("hearth.line"',
            't("lar.code"',
            't("note.forgetting")',
            't("note.forgotten")',
            't("note.restoring")',
            't("note.restored")',
        ):
            self.assertIn(needle, script)
        # The rendered room must not build an English sentence inline.
        self.assertNotIn("The Lar is listening", script)
        self.assertNotIn('relic${used === 1', script)
        for phrase in (
            "Forgetting the relic",
            "Relic forgotten.",
            "Restoring the relic",
            "Relic restored.",
        ):
            self.assertNotIn(phrase, script)

    def test_console_offers_a_persisted_hearth_theme(self):
        status, body, headers = self._get("/assets/theme.js")
        self.assertEqual(status, 200)
        self.assertTrue(headers["Content-Type"].startswith("text/javascript"))
        boot = body.decode("utf-8")
        for needle in (
            "prefers-color-scheme: dark",
            "localStorage.getItem(KEY)",
            "root.dataset.theme",
        ):
            self.assertIn(needle, boot)
        status, body, headers = self._get("/assets/app.js")
        self.assertEqual(status, 200)
        app = body.decode("utf-8")
        for needle in (
            '"lares.theme"',
            "applyTheme",
            'themeToggle.setAttribute("aria-pressed"',
            'meta[name="theme-color"]',
        ):
            self.assertIn(needle, app)
        status, body, headers = self._get("/assets/style.css")
        self.assertEqual(status, 200)
        css = body.decode("utf-8")
        self.assertIn(':root[data-theme="dark"]', css)
        self.assertIn("--plaster: #14100c", css)
        status, body, _ = self._get("/")
        page = body.decode("utf-8")
        self.assertIn('id="theme-toggle"', page)
        self.assertIn('name="theme-color"', page)

    def test_console_has_a_lararium_identity(self):
        status, body, _ = self._get("/")
        self.assertEqual(status, 200)
        page = body.decode("utf-8")
        for needle in (
            'class="mast-seal"',
            'id="lar-monogram"',
            'class="room-art"',
        ):
            self.assertIn(needle, page)

        status, body, _ = self._get("/assets/app.js")
        self.assertEqual(status, 200)
        app = body.decode("utf-8")
        for needle in (
            '$("#lar-monogram").textContent',
            'class: "chip"',
            "status: memory.status",
        ):
            self.assertIn(needle, app)

        status, body, _ = self._get("/assets/style.css")
        self.assertEqual(status, 200)
        css = body.decode("utf-8")
        for needle in (
            ".lar-seal",
            ".room-meta .chip",
            ".turn::before",
            '.relic[data-status="tombstoned"]',
            "@keyframes ember-breathe",
            "position: sticky",
        ):
            self.assertIn(needle, css)


class TraceParentServerTests(unittest.TestCase):
    """HTTP server spans and OTLP export at the edge."""

    class Recorder:
        def __init__(self):
            self.records = []
            self.lock = threading.Lock()

        def submit(self, record):
            with self.lock:
                self.records.append(record)
            return True

        def close(self, timeout=1.0):
            return True

    def setUp(self):
        self.recorder = self.Recorder()
        self.server = LaresServer(
            App(trace_exporter=self.recorder, trace_sample_rate=1.0), port=0
        )
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.port = self.server.server_address[1]

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)

    def _request_full(self, method, path, headers=None):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        connection.request(method, path, headers=dict(headers or {}))
        response = connection.getresponse()
        raw = response.read()
        result = (response.status, dict(response.getheaders()), raw)
        connection.close()
        return result

    def _wait_for_records(self, predicate, timeout=5.0):
        """Return the exported records once ``predicate`` holds.

        The handler submits its ``http.request`` span from the ``finally``
        block that runs *after* the response body has been written, so a client
        that has read the response can reach an assertion before the span
        reaches the exporter. Waiting for the expected records keeps the
        assertion about content, not about scheduling: the span is either
        exported (and then it must match) or it is genuinely missing and the
        wait times out into the same failure.
        """

        deadline = time.monotonic() + timeout
        while True:
            with self.recorder.lock:
                records = list(self.recorder.records)
            if predicate(records) or time.monotonic() >= deadline:
                return records
            time.sleep(0.01)

    def test_http_request_span_is_exported_and_continues_the_trace(self):
        status, headers, _ = self._request_full("GET", "/health")
        self.assertEqual(status, 200)
        trace_id = headers["Traceparent"].split("-")[1]
        exported = self._wait_for_records(
            lambda records: any(
                span.get("name") == "http.request"
                for record in records
                for span in record.get("spans") or []
            )
        )
        records = [
            record
            for record in exported
            if any(
                span.get("name") == "http.request"
                for span in record.get("spans") or []
            )
        ]
        self.assertEqual(len(records), 1)
        span = records[0]["spans"][-1]
        self.assertEqual(span["trace_id"], trace_id)
        self.assertEqual(span["attributes"]["http.status_code"], 200)
        self.assertEqual(span["attributes"]["http.path"], "/health")

    def test_chat_turn_is_parented_to_the_server_span(self):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        connection.request(
            "POST",
            "/v1/characters",
            body=json.dumps({"name": "Aurelia", "system_prompt": "You are Aurelia."}),
            headers={"Content-Type": "application/json"},
        )
        response = connection.getresponse()
        character = json.loads(response.read().decode("utf-8"))
        connection.close()
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        connection.request(
            "POST",
            "/v1/conversations",
            body=json.dumps({"character_id": character["id"]}),
            headers={"Content-Type": "application/json"},
        )
        response = connection.getresponse()
        conversation = json.loads(response.read().decode("utf-8"))
        connection.close()
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        connection.request(
            "POST",
            f"/v1/conversations/{conversation['id']}/messages",
            body=json.dumps({"text": "I prefer tea."}),
            headers={"Content-Type": "application/json"},
        )
        response = connection.getresponse()
        response.read()
        connection.close()

        exported = self._wait_for_records(
            lambda records: (
                len(
                    [
                        span
                        for record in records
                        for span in record.get("spans") or []
                        if span.get("name") == "http.request"
                    ]
                )
                >= 3
                and any(
                    span.get("name") == "chat.turn"
                    for record in records
                    for span in record.get("spans") or []
                )
            )
        )
        http_spans = [
            span
            for record in exported
            for span in record.get("spans") or []
            if span.get("name") == "http.request"
        ]
        chat_spans = [
            span
            for record in exported
            for span in record.get("spans") or []
            if span.get("name") == "chat.turn"
        ]
        self.assertEqual(len(http_spans), 3)
        self.assertEqual(len(chat_spans), 1)
        server_span_ids = {span["span_id"] for span in http_spans}
        self.assertIn(chat_spans[0]["parent_span_id"], server_span_ids)

    def test_disabled_tracing_exports_nothing_for_http_requests(self):
        disabled = LaresServer(
            App(trace_exporter=self.recorder, trace_enabled=False), port=0
        )
        thread = threading.Thread(
            target=disabled.serve_forever, daemon=True
        )
        thread.start()
        try:
            connection = http.client.HTTPConnection(
                "127.0.0.1", disabled.server_address[1], timeout=5
            )
            connection.request(
                "GET",
                "/health",
                headers={
                    "Traceparent": "00-4bf92f3577b34da6a3ce929d0e0e4736-"
                    "00f067aa0ba902b7-01"
                },
            )
            response = connection.getresponse()
            headers = dict(response.getheaders())
            body = response.read()
            connection.close()
        finally:
            disabled.shutdown()
            disabled.server_close()
            thread.join(timeout=2)

        self.assertEqual(response.status, 200)
        self.assertIn(b"ok", body)
        self.assertEqual(self.recorder.records, [])
        self.assertNotIn("Traceparent", headers)

    def test_zero_sample_rate_returns_unsampled_but_still_serves(self):
        self.server.app.trace_sample_rate = 0.0
        status, headers, _ = self._request_full("GET", "/health")
        self.assertEqual(status, 200)
        self.assertTrue(headers["Traceparent"].endswith("-00"))
        self.assertEqual(self.recorder.records, [])

    def test_inbound_sampled_flag_is_continued(self):
        self.server.app.trace_sample_rate = 0.0
        trace_id = "4bf92f3577b34da6a3ce929d0e0e4736"
        span_id = "00f067aa0ba902b7"
        status, headers, _ = self._request_full(
            "GET",
            "/health",
            headers={"Traceparent": f"00-{trace_id}-{span_id}-01"},
        )
        self.assertEqual(status, 200)
        self.assertTrue(headers["Traceparent"].startswith(f"00-{trace_id}-"))
        self.assertTrue(headers["Traceparent"].endswith("-01"))
        exported = self._wait_for_records(lambda records: len(records) >= 1)
        self.assertEqual(len(exported), 1)
        span = exported[0]["spans"][-1]
        self.assertEqual(span["parent_span_id"], span_id)


if __name__ == "__main__":
    unittest.main()