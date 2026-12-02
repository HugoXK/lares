import hmac
import json
import time
import unittest
from unittest import mock

from lares import apikeys
from lares.auth import authenticate, require_scope, reset_principal, set_principal
from lares.errors import Forbidden, Unauthorized


class Store:
    """Minimal KeyStore; the durable adapter lands in the card's next slice."""

    def __init__(self, *records):
        self.rows = {record["key_prefix"]: dict(record) for record in records}

    def get(self, prefix):
        row = self.rows.get(prefix)
        return dict(row) if row is not None else None

    def revoke(self, key_id):
        for row in self.rows.values():
            if row["id"] == key_id:
                row["revoked_at"] = 2.0
                return True
        return False


class KeyMaterialTests(unittest.TestCase):
    def test_plaintext_is_shown_once_and_only_the_hash_is_stored(self):
        plaintext, record = apikeys.mint_key("acme", "ci", ["memory:read"], now=1000)
        prefix, secret = apikeys.parse_key(plaintext)
        self.assertEqual(plaintext, f"{apikeys.KEY_PREFIX}{prefix}_{secret}")
        self.assertEqual(prefix, record["key_prefix"])
        self.assertEqual(record["scopes"], ["memory:read"])
        self.assertNotIn(secret, json.dumps(record))
        self.assertTrue(apikeys.verify_secret(secret, record["key_hash"]))
        self.assertFalse(apikeys.verify_secret(secret + "x", record["key_hash"]))

    def test_salts_differ_ttl_is_applied_and_scopes_are_validated(self):
        first = apikeys.mint_key("t", "n", ["chat:read", "chat:read"], now=1)
        second = apikeys.mint_key("t", "n", ["chat:read"], now=1)
        self.assertNotEqual(first[1]["key_hash"], second[1]["key_hash"])
        self.assertEqual(first[1]["scopes"], ["chat:read"])
        minted = apikeys.mint_key("t", "n", ["chat:read"], ttl=60, now=1000)
        self.assertEqual(minted[1]["expires_at"], 1060.0)
        for bad in (["chat:everything"], []):
            with self.assertRaises(ValueError):
                apikeys.mint_key("t", "n", bad)

    def test_hashing_stays_under_the_cost_ceiling(self):
        started = time.perf_counter()
        stored = apikeys.hash_secret("a" * 43)
        self.assertLess(time.perf_counter() - started, 0.5)
        self.assertNotIn("a" * 43, stored)


class ParseAndVerifyTests(unittest.TestCase):
    def test_compare_is_constant_time(self):
        plaintext, record = apikeys.mint_key("t", "n", ["chat:read"], now=1)
        with mock.patch(
            "lares.apikeys.hmac.compare_digest", wraps=hmac.compare_digest
        ) as compare:
            apikeys.verify_secret(apikeys.parse_key(plaintext)[1], record["key_hash"])
        self.assertTrue(compare.called)

    def test_malformed_hashes_and_keys_are_refused(self):
        for stored in (
            "plaintext",
            "scrypt$notanint$8$1$AAAA$AAAA",
            "scrypt$999999999$8$1$AAAAAAAAAAAAAA$AAAA",
            "pbkdf2$4096$8$1$AAAAAAAAAAAAAA$AAAA",
            "",
        ):
            self.assertFalse(apikeys.verify_secret("secret", stored))
        for token in (
            "token",
            "lares_short_secret",
            "lares_" + "f" * 12 + "_tooshort",
            "lares_" + "F" * 12 + "_" + "a" * 43,
            "lares_" + "f" * 12 + "_" + "a" * 43 + "?x=1",
            "lares_" + "f" * 12 + "_" + "a" * 43 + "&x=1",
        ):
            with self.assertRaises(ValueError):
                apikeys.parse_key(token)


class ScopeTests(unittest.TestCase):
    def tearDown(self):
        set_principal({})

    def test_memory_read_only_principal_is_forbidden_on_chat(self):
        token = set_principal({"scopes": ["memory:read"], "roles": ["api_key"]})
        try:
            require_scope("memory:read")
            with self.assertRaises(Forbidden) as caught:
                require_scope("chat:write")
            self.assertEqual(caught.exception.extra["required_scope"], "chat:write")
        finally:
            reset_principal(token)

    def test_admin_scope_and_static_principals_pass(self):
        token = set_principal({"scopes": ["admin"], "roles": ["api_key"]})
        try:
            require_scope("billing:read")
        finally:
            reset_principal(token)
        set_principal({"roles": ["admin"], "mode": "static"})
        require_scope("admin")


class KeyAuthTests(unittest.TestCase):
    def setUp(self):
        self.plaintext, self.record = apikeys.mint_key(
            "acme", "ci", ["memory:read"], now=1000
        )
        self.store = Store(self.record)

    def test_key_authenticates_with_its_tenant_and_scopes(self):
        principal = authenticate(
            {"Authorization": f"Bearer {self.plaintext}"}, api_key_store=self.store
        )
        self.assertEqual(principal["mode"], "api_key")
        self.assertEqual(principal["tenant_id"], "acme")
        self.assertEqual(principal["scopes"], ["memory:read"])
        self.assertEqual(principal["key_id"], self.record["id"])

    def test_bad_keys_are_invalid_key(self):
        for token in (
            "lares_" + self.record["key_prefix"] + "_" + "a" * 43,
            "lares_000000000000_" + "a" * 43,
            "lares_broken",
        ):
            with self.assertRaises(Unauthorized) as caught:
                authenticate(
                    {"Authorization": f"Bearer {token}"}, api_key_store=self.store
                )
            self.assertEqual(caught.exception.code, "invalid_key")

    def test_expiry_and_revocation_are_distinct_401s(self):
        plaintext, record = apikeys.mint_key("t", "n", ["chat:read"], ttl=0, now=1000)
        with self.assertRaises(Unauthorized) as caught:
            authenticate(
                {"Authorization": f"Bearer {plaintext}"},
                api_key_store=Store(record),
            )
        self.assertEqual(caught.exception.code, "key_expired")
        self.assertTrue(self.store.revoke(self.record["id"]))
        with self.assertRaises(Unauthorized) as caught:
            authenticate(
                {"Authorization": f"Bearer {self.plaintext}"},
                api_key_store=self.store,
            )
        self.assertEqual(caught.exception.code, "key_revoked")


class AuditTests(unittest.TestCase):
    def test_lifecycle_events_name_the_key_but_never_its_material(self):
        plaintext, record = apikeys.mint_key("acme", "ci", ["chat:read", "admin"])
        for action in ("created", "rotated", "revoked", "used"):
            event = apikeys.audit_event(action, record)
            self.assertEqual(event["type"], f"api_key.{action}")
            self.assertEqual(
                set(event["payload"]),
                {"key_id", "prefix", "tenant_id", "scopes", "name"},
            )
            text = json.dumps(event)
            self.assertNotIn(apikeys.parse_key(plaintext)[1], text)
            self.assertNotIn(record["key_hash"], text)
        with self.assertRaises(ValueError):
            apikeys.audit_event("deleted", record)


if __name__ == "__main__":
    unittest.main()
