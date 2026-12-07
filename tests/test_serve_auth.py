"""P05a-3 (#7): bearer ``lares_`` keys over HTTP, with scopes and last-used.

The card's acceptance is the #7 line: a ``memory:read``-only key reads memory
(200) and is refused on chat (403). The three 401 codes are distinct, a
revoked key wins over an expired one, and only an authorised request moves
``last_used_at`` or appends ``api_key.used``.
"""

import http.client
import json
import os
import re
import threading
import unittest
from unittest import mock

from lares import apikeys
from lares.app import App
from lares.memory import new_memory
from lares.repository import SqliteRepository
from lares.server import LaresServer
from lares.service import api_keys_required
from lares.store import create_key_record, revoke_key

SECRET_RE = re.compile(r"[A-Za-z0-9_-]{43}")

CHARACTER = {
    "name": "Aurelia",
    "description": "A quiet archivist.",
    "personality": "Warm.",
    "system_prompt": "You are Aurelia.",
    "greeting": "You're back.",
}


class ServeAuthTests(unittest.TestCase):
    def setUp(self):
        self.repo = SqliteRepository(":memory:")
        self.addCleanup(self.repo.close)
        self.app = App(repository=self.repo)
        self.character = self.app.create_character(dict(CHARACTER))
        self.server = LaresServer(self.app, port=0)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.addCleanup(self._stop)
        self.port = self.server.server_address[1]

    def _stop(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)

    # ------------------------------------------------------------- helpers
    def mint(self, *scopes, **overrides):
        plaintext, minted = apikeys.mint_key("default", "ci", scopes or ("memory:read",))
        record = create_key_record(
            self.repo,
            tenant_id=minted["tenant_id"],
            key_prefix=minted["key_prefix"],
            key_hash=minted["key_hash"],
            scopes=minted["scopes"],
            key_id=minted["id"],
            now=minted["created_at"],
        )
        record.update(overrides)
        return plaintext, record

    def request(self, method, path, body=None, token=None):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        headers = {}
        payload = None
        if body is not None:
            headers["Content-Type"] = "application/json"
            payload = json.dumps(body)
        if token is not None:
            headers["Authorization"] = "Bearer " + token
        connection.request(method, path, body=payload, headers=headers)
        response = connection.getresponse()
        raw = response.read()
        connection.close()
        return response.status, json.loads(raw or b"{}")

    def memories(self, token=None):
        path = "/v1/characters/%s/memories" % self.character["id"]
        return self.request("GET", path, token=token)

    def chat(self, token=None):
        body = {"model": "companion", "messages": [{"role": "user", "content": "hi"}]}
        return self.request("POST", "/v1/chat/completions", body, token=token)

    def stored(self, prefix):
        return self.repo._fetchone(
            "SELECT * FROM api_keys WHERE key_prefix = ?", (prefix,)
        )

    def used_events(self):
        return self.repo.list_events(event_type="api_key.used", limit=50)

    # --------------------------------------------------------------- tests
    def test_memory_read_only_key_reads_memory_and_is_refused_on_chat(self):
        token, record = self.mint("memory:read")
        status, payload = self.memories(token)
        self.assertEqual(status, 200, payload)
        status, payload = self.chat(token)
        self.assertEqual(status, 403, payload)
        self.assertEqual(payload["error"]["code"], "forbidden")
        self.assertEqual(payload["error"]["required_scope"], "chat:write")

    def _seed_relic(self, memory_id):
        memory = new_memory(
            "preference",
            "the user takes coffee black",
            id=memory_id,
            created_at=1.0,
            branch_id="main",
            source_turn=0,
            meta={"character_id": self.character["id"], "user_id": "u1"},
        )
        self.repo.save_memory(memory)
        return memory

    def test_a_memory_read_key_reads_provenance(self):
        # #536: the route that exists to serve memory provenance was missing
        # from API_KEY_ROUTE_SCOPES, so the key holding the read scope was
        # refused on it. A `memory:read` key must get 200 for its own tenant's
        # relic and the ordinary 404 for an id that does not resolve.
        token, _ = self.mint("memory:read")
        memory = self._seed_relic("mem_serve_provenance")

        status, payload = self.request(
            "GET", "/v1/memories/%s/provenance" % memory.id, token=token
        )
        self.assertEqual(status, 200, payload)
        self.assertEqual(payload["memory_id"], memory.id)
        self.assertEqual(payload["provenance"], "manual")

        status, payload = self.request(
            "GET", "/v1/memories/mem_serve_missing/provenance", token=token
        )
        self.assertEqual(status, 404, payload)
        self.assertEqual(payload["error"]["code"], "not_found")

    def test_a_key_without_memory_read_is_refused_on_provenance(self):
        # Adding the route must not make it reachable by every key: a key that
        # only holds `memory:write` is still refused, and the refusal names the
        # scope it lacks rather than the allowlist.
        token, _ = self.mint("memory:write")
        memory = self._seed_relic("mem_serve_provenance_write")

        status, payload = self.request(
            "GET", "/v1/memories/%s/provenance" % memory.id, token=token
        )
        self.assertEqual(status, 403, payload)
        self.assertEqual(payload["error"]["code"], "forbidden")
        self.assertEqual(payload["error"]["required_scope"], "memory:read")

    def test_a_route_outside_the_allowlist_is_refused_by_the_allowlist(self):
        # `GET /v1/characters` is neither in `API_KEY_ROUTE_SCOPES` nor behind
        # a role check, so this 403 can only be the allowlist's default-deny
        # branch — not a route-level `require_role` refusing the key.
        token, _ = self.mint("memory:read")
        status, payload = self.request("GET", "/v1/characters", token=token)
        self.assertEqual(status, 403, payload)
        self.assertEqual(payload["error"]["code"], "forbidden")
        self.assertEqual(
            payload["error"]["message"], "this route is not available to API keys"
        )

    def test_a_character_of_another_tenant_is_a_404_not_a_403(self):
        # A key only ever sees its own tenant: a character that exists under
        # another tenant must look absent (404), never "forbidden" (403),
        # which would leak that the id exists.
        token, _ = self.mint("memory:read")
        foreign = dict(
            self.repo.get_character(self.character["id"], tenant_id="default")
        )
        foreign["id"] = "lar_foreign0001"
        foreign["tenant_id"] = "other"
        self.repo.save_character(foreign)
        status, payload = self.request(
            "GET", "/v1/characters/%s/memories" % foreign["id"], token=token
        )
        self.assertEqual(status, 404, payload)
        self.assertEqual(payload["error"]["code"], "not_found")

    def test_a_key_may_read_its_own_principal(self):
        token, record = self.mint("memory:read")
        status, payload = self.request("GET", "/v1/auth/me", token=token)
        self.assertEqual(status, 200, payload)
        self.assertEqual(payload["mode"], "api_key")
        self.assertEqual(payload["key_prefix"], record["key_prefix"])
        self.assertEqual(payload["scopes"], ["memory:read"])

    def test_a_presented_key_never_trusts_the_empty_table_cache(self):
        # The first unauthenticated request primes the 5s negative cache; a key
        # minted a moment later must still authenticate on its first use.
        self.assertEqual(self.memories()[0], 200)
        token, record = self.mint("memory:read")
        status, payload = self.memories(token)
        self.assertEqual(status, 200, payload)
        self.assertIsNotNone(self.stored(record["key_prefix"])["last_used_at"])
        self.assertEqual(len(self.used_events()), 1)

    def test_a_key_minted_inside_the_window_never_gets_the_local_admin(self):
        # Cold start with an empty table: a request that presents a key is still
        # served as the local admin (the documented local-compat mode). The
        # moment the first key exists the same kind of request must be decided
        # against the table, so a low-scope key never inherits admin.
        self.assertEqual(self.memories()[0], 200)  # primes the negative cache
        token, _ = self.mint("memory:read")
        status, payload = self.request("GET", "/v1/admin/stats", token=token)
        self.assertEqual(status, 403, payload)
        self.assertEqual(payload["error"]["code"], "forbidden")

    def test_deleting_every_key_at_runtime_refuses_a_presented_key(self):
        token, _ = self.mint("memory:read")
        self.assertEqual(self.memories(token)[0], 200)
        self.repo._execute("DELETE FROM api_keys")
        status, payload = self.memories(token)
        self.assertEqual(status, 401, payload)
        self.assertEqual(payload["error"]["code"], "invalid_key")

    def test_a_key_presented_to_a_deployment_without_a_key_store_is_refused(self):
        # The silent downgrade was worse than not implementing keys: showing a
        # credential bought *less* identity than showing nothing, because a
        # `lares_` token to an in-memory deployment fell through to anonymous
        # local admin. `lares-local` (which `test_openai_compat`'s SDK sends) is
        # not a key, so the SDK roundtrip is untouched.
        app = App()
        character = app.create_character(dict(CHARACTER))
        status, payload = app.dispatch(
            "GET",
            "/v1/characters/%s/memories" % character["id"],
            headers={"Authorization": "Bearer lares_abc_def"},
        )
        self.assertEqual(status, 401, payload)
        self.assertIn("cannot authenticate lares_ keys", payload["error"]["message"])

        status, payload = app.dispatch(
            "GET",
            "/v1/characters/%s/memories" % character["id"],
            headers={"Authorization": "Bearer lares-local"},
        )
        self.assertEqual(status, 200, payload)

    def test_an_empty_key_table_is_announced_once(self):
        with self.assertLogs("lares.service", level="WARNING") as captured:
            self.assertEqual(self.memories()[0], 200)
            self.assertEqual(self.memories()[0], 200)
        messages = [record.getMessage() for record in captured.records]
        self.assertEqual(len(messages), 1, messages)
        self.assertIn("local admin", messages[0])

    def test_unknown_key_is_invalid_key(self):
        # One real key turns authentication on, so the ghost below is rejected
        # rather than falling into the local-admin default.
        self.mint("memory:read")
        token = "lares_%s_%s" % ("f" * 12, "A" * 43)
        status, payload = self.memories(token)
        self.assertEqual(status, 401, payload)
        self.assertEqual(payload["error"]["code"], "invalid_key")

    def test_revoked_key_is_key_revoked(self):
        token, record = self.mint("memory:read")
        revoke_key(self.repo, tenant_id="default", key_id=record["id"])
        status, payload = self.memories(token)
        self.assertEqual(status, 401, payload)
        self.assertEqual(payload["error"]["code"], "key_revoked")

    def test_expired_key_is_key_expired(self):
        token, record = self.mint("memory:read")
        self.app.api_key_store = {
            record["key_prefix"]: dict(record, expires_at=1.0)
        }
        self.addCleanup(setattr, self.app, "api_key_store", None)
        status, payload = self.memories(token)
        self.assertEqual(status, 401, payload)
        self.assertEqual(payload["error"]["code"], "key_expired")

    def test_revoked_wins_over_expired(self):
        token, record = self.mint("memory:read")
        revoke_key(self.repo, tenant_id="default", key_id=record["id"])
        stored = dict(self.stored(record["key_prefix"]))
        self.app.api_key_store = {record["key_prefix"]: dict(stored, expires_at=1.0)}
        self.addCleanup(setattr, self.app, "api_key_store", None)
        status, payload = self.memories(token)
        self.assertEqual((status, payload["error"]["code"]), (401, "key_revoked"))

    def test_last_used_moves_only_after_an_authorised_request(self):
        token, record = self.mint("memory:read")
        self.assertIsNone(self.stored(record["key_prefix"])["last_used_at"])
        self.assertEqual(self.chat(token)[0], 403)
        self.assertIsNone(self.stored(record["key_prefix"])["last_used_at"])
        self.assertEqual(self.memories(token)[0], 200)
        self.assertIsNotNone(self.stored(record["key_prefix"])["last_used_at"])

    def test_last_used_is_written_once_per_minute_per_key(self):
        token, record = self.mint("memory:read")
        now = [1000.0]
        with mock.patch("lares.service.time.monotonic", side_effect=lambda: now[0]):
            with mock.patch("lares.service.touch_last_used") as stamp:
                self.assertEqual(self.memories(token)[0], 200)
                now[0] = 1030.0
                self.assertEqual(self.memories(token)[0], 200)
                self.assertEqual(stamp.call_count, 1)

                now[0] = 1061.0
                self.assertEqual(self.memories(token)[0], 200)
                self.assertEqual(stamp.call_count, 2)

            # The real writer runs inside the same mocked clock: mixing a mocked
            # stamp with the process clock is what made this assertion depend on
            # the host's uptime instead of on the throttle.
            now[0] = 1122.0
            self.assertEqual(self.memories(token)[0], 200)
            self.assertIsNotNone(self.stored(record["key_prefix"])["last_used_at"])

    def test_a_backwards_clock_step_writes_instead_of_suppressing(self):
        token, _record = self.mint("memory:read")
        now = [5000.0]
        with mock.patch("lares.service.time.monotonic", side_effect=lambda: now[0]):
            with mock.patch("lares.service.touch_last_used") as stamp:
                self.assertEqual(self.memories(token)[0], 200)
                now[0] = 10.0  # a different clock domain, not 4990s of silence
                self.assertEqual(self.memories(token)[0], 200)
                self.assertEqual(stamp.call_count, 2)

    def test_a_key_in_the_query_string_is_a_named_400(self):
        token, _record = self.mint("memory:read")
        path = "/v1/characters/%s/memories" % self.character["id"]
        status, payload = self.request("GET", path + "?token=" + token)
        self.assertEqual(status, 400, payload)
        self.assertIn("key_in_query_string", payload["error"]["message"])

        for name in ("api_key", "key"):
            status, payload = self.request("GET", path + "?%s=%s" % (name, token))
            self.assertEqual(status, 400, payload)

        self.assertEqual(self.request("GET", path + "?token=" + token, token=token)[0], 200)

    def test_the_http_surface_has_no_key_management_route(self):
        """A management route without its own auth is a hole in the future.

        `#7` ruling 2: keys are minted, rotated and revoked by the CLI, which
        already holds the database. The HTTP surface has none of that, and this
        guard fails the day someone adds one before deciding who may call it.
        """

        with open(
            os.path.join(os.path.dirname(__file__), "..", "lares", "openapi.json"),
            encoding="utf-8",
        ) as handle:
            spec = json.load(handle)
        offenders = [
            path
            for path in spec["paths"]
            if "key" in path.lower() or "apikey" in path.lower()
        ]
        self.assertEqual(offenders, [], offenders)
        for path, operations in spec["paths"].items():
            for method, operation in operations.items():
                text = json.dumps(operation).lower()
                self.assertNotIn("api key management", text, path)
                self.assertNotIn("mint an api key", text, path)

    def test_the_audit_event_names_the_key_and_never_the_secret(self):
        token, record = self.mint("memory:read")
        secret = SECRET_RE.search(token).group(0)
        self.assertEqual(self.memories(token)[0], 200)
        events = self.used_events()
        self.assertEqual(len(events), 1, events)
        payload = events[0]["payload"]
        self.assertEqual(payload["key_id"], record["id"])
        self.assertEqual(payload["prefix"], record["key_prefix"])
        self.assertEqual(payload["scopes"], ["memory:read"])
        self.assertNotIn(secret, json.dumps(events))
        self.assertEqual(self.used_events_after_refusal(token), 1)

    def used_events_after_refusal(self, token):
        self.assertEqual(self.chat(token)[0], 403)
        return len(self.used_events())

    # ------------------------------------------------- require-api-keys (#392)
    def test_require_switch_refuses_an_empty_table_on_the_request_path(self):
        self.app.require_api_keys = True
        status, payload = self.request("GET", "/v1/admin/stats")
        self.assertEqual(status, 401, payload)
        self.assertEqual(payload["error"]["code"], "unauthorized")
        self.assertIn("LARES_REQUIRE_API_KEYS", payload["error"]["message"])

    def test_require_switch_keeps_a_valid_presented_key_working(self):
        self.app.require_api_keys = True
        token, _ = self.mint("memory:read")
        status, payload = self.memories(token)
        self.assertEqual(status, 200, payload)

    def test_the_default_off_values_keep_local_admin(self):
        for value in (None, "", "0", "false", "no", "off"):
            with self.subTest(value=value), mock.patch.dict(
                os.environ, {}, clear=False
            ):
                os.environ.pop("LARES_REQUIRE_API_KEYS", None)
                if value is not None:
                    os.environ["LARES_REQUIRE_API_KEYS"] = value
                self.assertFalse(api_keys_required())
        self.app.require_api_keys = False
        self.assertEqual(self.memories()[0], 200)

    def test_the_switch_parser_fails_closed_for_on_and_garbage(self):
        for value in ("1", "true", "yes", "on", "garbage", "2", " "):
            with self.subTest(value=value):
                self.assertTrue(api_keys_required(value))
        self.app.require_api_keys = api_keys_required("garbage")
        status, payload = self.request("GET", "/v1/admin/stats")
        self.assertEqual(status, 401, payload)

    def test_the_unrecognised_switch_value_never_reaches_the_log(self):
        # The switch fails closed, but the value that failed is not echoed: a
        # typo can be a credential pasted into the wrong variable, and CodeQL
        # flagged the old line as clear-text logging of sensitive data (#415).
        with self.assertLogs("lares.service", level="WARNING") as captured:
            self.assertTrue(api_keys_required("garbage-credential-shaped-value"))
        messages = [record.getMessage() for record in captured.records]
        self.assertTrue(any("unrecognised boolean" in message for message in messages))
        self.assertFalse(
            any("garbage-credential-shaped-value" in message for message in messages)
        )

    def test_the_closed_posture_is_announced_once_not_per_request(self):
        # Every refused request reaches `_announce_required_api_keys`; without
        # the guard the ERROR would repeat for the life of the process. One
        # announcement per app is the contract, and it is what makes the log a
        # startup signal rather than noise.
        repo = SqliteRepository(":memory:")
        self.addCleanup(repo.close)
        app = App(repository=repo)
        app.require_api_keys = True
        with self.assertLogs("lares.service", level="ERROR") as captured:
            for _ in range(3):
                status, _payload = app.dispatch("GET", "/v1/admin/stats")
                self.assertEqual(status, 401)
        messages = [
            record.getMessage()
            for record in captured.records
            if "api_keys is empty" in record.getMessage()
        ]
        self.assertEqual(len(messages), 1, messages)

    def test_startup_announces_that_the_empty_table_is_closed(self):
        repo = SqliteRepository(":memory:")
        self.addCleanup(repo.close)
        app = App(repository=repo)
        app.require_api_keys = True
        with self.assertLogs("lares.service", level="ERROR") as captured:
            status, payload = app.dispatch("GET", "/v1/admin/stats")
        self.assertEqual(status, 401, payload)
        self.assertEqual(payload["error"]["code"], "unauthorized")
        messages = [record.getMessage() for record in captured.records]
        self.assertTrue(any("api_keys is empty" in message for message in messages))


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
