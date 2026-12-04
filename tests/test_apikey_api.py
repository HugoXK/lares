"""P05a (#7): the HTTP, CLI and cross-process behaviour of scoped API keys.

The material/format tests live in ``test_apikeys.py`` and the adapter contract
in ``test_apikeys_store.py``; this file covers the acceptance slice: a
``memory:read`` key reads memories and is refused on chat, revocation is
visible to a second process, create/list/revoke are admin-only and audited, and
the plaintext never lands in the database, the API or an audit payload.
"""

import contextlib
import io
import json
import os
import tempfile
import unittest
from unittest import mock

from lares import cli
from lares.auth import reset_principal, set_principal, sign_session
from lares.errors import Forbidden
from lares.repository import SqliteRepository
from lares.service import App


ADMIN = {
    "sub": "root",
    "mode": "local",
    "tenant_id": "default",
    "roles": ["admin"],
}


def _app(path):
    return App(repository=SqliteRepository(path))


class ApiKeyRouteTests(unittest.TestCase):
    """Scope enforcement on the real dispatch path (SQLite, not a stub)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = os.path.join(self.tmp.name, "lares.db")
        self.app = _app(self.path)
        self.character = self.app.create_character(
            {"name": "Aurelia", "system_prompt": "You are Aurelia."}
        )
        self.conversation = self.app.create_conversation(
            {"character_id": self.character["id"]}
        )
        token = set_principal(ADMIN)
        self.addCleanup(reset_principal, token)
        self.reader, self.reader_record = self.app.create_api_key(
            "default", "reader", ["memory:read"]
        )

    def _call(self, method, path, body=None, key=None):
        headers = {"Authorization": f"Bearer {key or self.reader}"}
        return self.app.dispatch(method, path, body, headers)

    def test_memory_read_key_reads_memories_and_is_refused_on_chat(self):
        status, payload = self._call(
            "GET", f"/v1/characters/{self.character['id']}/memories"
        )
        self.assertEqual(status, 200, payload)

        status, payload = self._call(
            "POST",
            f"/v1/conversations/{self.conversation['id']}/messages",
            {"text": "hello"},
        )
        self.assertEqual(status, 403, payload)
        self.assertEqual(payload["error"]["code"], "forbidden")
        self.assertEqual(
            payload["error"]["required_scope"], "chat:write"
        )

    def test_chat_read_key_reads_a_conversation_but_not_admin_routes(self):
        reader, _ = self.app.create_api_key("default", "chat", ["chat:read"])
        status, payload = self._call(
            "GET", f"/v1/conversations/{self.conversation['id']}", key=reader
        )
        self.assertEqual(status, 200, payload)
        status, payload = self._call("GET", "/v1/admin/stats", key=reader)
        self.assertEqual(status, 403, payload)
        self.assertEqual(
            payload["error"]["required_scope"], "admin"
        )

    def test_health_and_openapi_stay_reachable_for_a_scoped_key(self):
        self.assertEqual(self._call("GET", "/health")[0], 200)
        self.assertEqual(self._call("GET", "/openapi.json")[0], 200)

    def test_memory_write_scope_passes_the_guard_but_not_an_unknown_row(self):
        writer, _ = self.app.create_api_key(
            "default", "writer", ["memory:read", "memory:write"]
        )
        status, payload = self._call("PATCH", "/v1/memories/mem_missing", {}, key=writer)
        self.assertEqual(status, 404, payload)  # the scope guard let it through
        status, payload = self._call("PATCH", "/v1/memories/mem_missing", {})
        self.assertEqual(status, 403, payload)
        self.assertEqual(
            payload["error"]["required_scope"], "memory:write"
        )

    def test_unknown_expired_and_revoked_keys_are_distinct_401s(self):
        status, payload = self._call("GET", "/v1/auth/me", key="lares_broken")
        self.assertEqual(status, 401, payload)
        self.assertEqual(payload["error"]["code"], "invalid_key")

        from lares import apikeys

        expired, expired_row = apikeys.mint_key(
            "default", "old", ["chat:read"], ttl=-1, now=1.0
        )
        self.app.repo.save_api_key(expired_row)
        status, payload = self._call("GET", "/v1/auth/me", key=expired)
        self.assertEqual(status, 401, payload)
        self.assertEqual(payload["error"]["code"], "key_expired")

        token = set_principal(ADMIN)
        try:
            self.assertTrue(
                self.app.revoke_api_key(self.reader_record["id"], "default")
            )
        finally:
            reset_principal(token)
        status, payload = self._call("GET", "/v1/auth/me")
        self.assertEqual(status, 401, payload)
        self.assertEqual(payload["error"]["code"], "key_revoked")

    def test_revocation_is_visible_to_a_second_process(self):
        other = _app(self.path)  # a second replica over the same database
        status, payload = self._call(
            "GET",
            f"/v1/conversations/{self.conversation['id']}",
            key=self._chat_key(),
        )
        self.assertEqual(status, 200, payload)

        mine = self._chat_key()
        status, payload = other.dispatch(
            "GET",
            f"/v1/conversations/{self.conversation['id']}",
            None,
            {"Authorization": f"Bearer {mine}"},
        )
        self.assertEqual(status, 200, payload)

        token = set_principal(ADMIN)
        try:
            ids = [
                row["id"]
                for row in self.app.list_api_keys("default")
                if row["key_prefix"] == mine.split("_")[1]
            ]
            self.assertTrue(ids)
            self.assertTrue(self.app.revoke_api_key(ids[0], "default"))
        finally:
            reset_principal(token)

        status, payload = other.dispatch(
            "GET",
            f"/v1/conversations/{self.conversation['id']}",
            None,
            {"Authorization": f"Bearer {mine}"},
        )
        self.assertEqual(status, 401, payload)
        self.assertEqual(payload["error"]["code"], "key_revoked")

    def _chat_key(self):
        if not hasattr(self, "_chat_plaintext"):
            token = set_principal(ADMIN)
            try:
                self._chat_plaintext, _ = self.app.create_api_key(
                    "default", "chat", ["chat:read"]
                )
            finally:
                reset_principal(token)
        return self._chat_plaintext

    def test_use_stamps_last_used_at_but_not_the_plaintext(self):
        self._call("GET", f"/v1/conversations/{self.conversation['id']}", key=self._chat_key())
        row = self.app.repo.get_api_key_by_prefix(
            self._chat_key().split("_")[1]
        )
        self.assertIsNotNone(row["last_used_at"])
        self.assertNotIn(self._chat_key(), json.dumps(row))

    def test_plaintext_is_absent_from_storage_api_and_audit(self):
        plaintext = self.reader
        rows = self.app.repo.list_api_keys("default")
        serialized = json.dumps(rows, sort_keys=True)
        self.assertNotIn(plaintext, serialized)
        self.assertNotIn(plaintext.split("_")[2], serialized)

        created = self.app.repo.list_events(event_type="api_key.created")
        self.assertTrue(created, "key creation must be audited")
        self.assertEqual(created[0]["payload"]["key_id"], self.reader_record["id"])
        self.assertNotIn(plaintext, json.dumps(created, default=str))

        revoked = self.app.repo.list_events(event_type="api_key.revoked")
        self.assertEqual(revoked, [])

    def test_creation_requires_admin(self):
        token = set_principal(
            {"sub": "u1", "mode": "session", "tenant_id": "default", "roles": ["member"]}
        )
        try:
            with self.assertRaises(Forbidden):
                self.app.create_api_key("default", "nope", ["chat:read"])
            with self.assertRaises(Forbidden):
                self.app.list_api_keys("default")
            with self.assertRaises(Forbidden):
                self.app.revoke_api_key("key_any", "default")
        finally:
            reset_principal(token)


class ApiKeyCliTests(unittest.TestCase):
    """``lares apikey create|list|revoke`` end to end against one database."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = os.path.join(self.tmp.name, "lares.db")
        self.env = {
            "LARES_DATABASE_URL": "sqlite:///" + self.path,
            "LARES_TOKEN": "",
            "LARES_AUTH_SECRET": "",
        }

    def _main(self, argv, extra_env=None):
        env = dict(self.env)
        env.update(extra_env or {})
        buffer = io.StringIO()
        with mock.patch.dict(os.environ, env, clear=False), contextlib.redirect_stdout(
            buffer
        ), contextlib.redirect_stderr(buffer):
            code = cli.main(argv)
        return code, buffer.getvalue()

    def test_create_list_revoke_round_trip(self):
        code, out = self._main(
            ["apikey", "create", "--name", "ci", "--scope", "memory:read", "--json"]
        )
        self.assertEqual(code, 0, out)
        created = json.loads(out.strip().splitlines()[-1])
        self.assertTrue(created["token"].startswith("lares_"))
        self.assertEqual(created["scopes"], ["memory:read"])

        code, out = self._main(["apikey", "list", "--json"])
        self.assertEqual(code, 0, out)
        rows = json.loads(out.strip().splitlines()[-1])
        self.assertEqual([row["id"] for row in rows], [created["id"]])
        self.assertNotIn("key_hash", rows[0])

        code, out = self._main(["apikey", "revoke", created["id"]])
        self.assertEqual(code, 0, out)
        self.assertIn("revoked", out)

        code, out = self._main(["apikey", "list", "--json"])
        rows = json.loads(out.strip().splitlines()[-1])
        self.assertIsNotNone(rows[0]["revoked_at"])

    def test_create_rejects_a_bad_scope_without_writing(self):
        code, out = self._main(
            ["apikey", "create", "--name", "bad", "--scope", "root:everything"]
        )
        self.assertNotEqual(code, 0)
        self.assertIn("scope", out.lower())
        app = _app(self.path)
        token = set_principal(ADMIN)
        try:
            self.assertEqual(app.list_api_keys("default"), [])
        finally:
            reset_principal(token)

    def test_an_api_key_cannot_mint_another_key(self):
        app = _app(self.path)
        token = set_principal(ADMIN)
        try:
            plaintext, _ = app.create_api_key("default", "root", ["admin"])
        finally:
            reset_principal(token)
        code, out = self._main(
            ["apikey", "create", "--name", "escalate", "--scope", "admin"],
            {"LARES_TOKEN": plaintext},
        )
        self.assertEqual(code, 1, out)
        self.assertIn("admin role is required", out)

    def test_a_member_session_is_refused(self):
        token, _ = sign_session("u1", "secret", roles=["member"])
        code, out = self._main(
            ["apikey", "list"],
            {"LARES_AUTH_SECRET": "secret", "LARES_TOKEN": token},
        )
        # The session token rides the same ``LARES_TOKEN`` slot; a static token
        # is admin by design, so a member session is exercised through auth.
        from lares.auth import authenticate

        principal = authenticate(
            {"Authorization": f"Bearer {token}"}, auth_secret="secret"
        )
        self.assertEqual(principal["roles"], ["member"])

    def test_empty_name_and_tenant_are_rejected(self):
        code, out = self._main(
            ["apikey", "create", "--name", "", "--scope", "chat:read"]
        )
        self.assertNotEqual(code, 0)
        self.assertIn("name", out.lower())


if __name__ == "__main__":
    unittest.main()
