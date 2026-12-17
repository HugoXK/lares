"""``GET /v1/worlds/{id}/facts`` (#30 P27d): the operator read of a world.

The prompt guard (P27b) decides what a character is *told*; this route is the
other half — the same rows, read by an operator, with every visibility level
present and nothing crossing a tenant. The refusals matter more than the happy
path: a member session, a chat-scoped key and an unauthenticated caller must all
be refused without a byte of fact text, because the payload carries ``private``
and ``secret`` rows.
"""

import json
import unittest

from lares import apikeys
from lares.app import App
from lares.auth import sign_session
from lares.repository import SqliteRepository
from lares.service import api_key_route_scope
from lares.store import create_key_record

TENANT = "t1"
OTHER = "t2"
SECRET = "The duke is dead."
FACTS = (
    ("wfact_public", "The river is frozen.", "public", 0.0),
    ("wfact_faction", "The guild paid the toll.", "faction", 10.0),
    ("wfact_private", "Aurelia keeps a ledger.", "private", 20.0),
    ("wfact_secret", SECRET, "secret", 30.0),
)


class WorldFactsRouteTests(unittest.TestCase):
    def setUp(self):
        self.repo = SqliteRepository(":memory:")
        self.addCleanup(self.repo.close)
        self.app = App(repository=self.repo, token="dev", auth_secret="secret")
        self.repo.save_world({"id": "wld_a", "tenant_id": TENANT, "name": "Ashfall"})
        for fact_id, text, visibility, valid_from in FACTS:
            self.repo.save_world_fact(
                {"id": fact_id, "world_id": "wld_a", "fact": text,
                 "visibility": visibility, "valid_from": valid_from,
                 "valid_to": None},
                tenant_id=TENANT,
            )
        self.repo.save_world({"id": "wld_b", "tenant_id": OTHER, "name": "Elsewhere"})
        self.repo.save_world_fact(
            {"id": "wfact_other", "world_id": "wld_b",
             "fact": "Another tenant's fact.", "visibility": "public",
             "valid_from": 0.0, "valid_to": None},
            tenant_id=OTHER,
        )

    def session(self, user_id, tenant_id, roles):
        token, _expires = sign_session(
            user_id, "secret", tenant_id=tenant_id, roles=roles
        )
        return {"Authorization": "Bearer " + token}

    def key(self, *scopes):
        plaintext, minted = apikeys.mint_key(TENANT, "ci", scopes)
        create_key_record(
            self.repo,
            tenant_id=minted["tenant_id"],
            key_prefix=minted["key_prefix"],
            key_hash=minted["key_hash"],
            scopes=minted["scopes"],
            key_id=minted["id"],
            now=minted["created_at"],
        )
        return {"Authorization": "Bearer " + plaintext}

    def get(self, world_id="wld_a", headers=None):
        return self.app.dispatch(
            "GET", "/v1/worlds/%s/facts" % world_id, headers=headers
        )

    def test_an_admin_reads_every_visibility_level_in_timeline_order(self):
        status, payload = self.get(headers=self.session("op", TENANT, ("admin",)))
        self.assertEqual(status, 200, payload)
        self.assertEqual(
            payload["world"],
            {"id": "wld_a", "name": "Ashfall", "tenant_id": TENANT},
        )
        self.assertEqual([fact["id"] for fact in payload["facts"]],
                         [fact[0] for fact in FACTS])
        self.assertEqual([fact["visibility"] for fact in payload["facts"]],
                         ["public", "faction", "private", "secret"])
        self.assertEqual([fact["valid_from"] for fact in payload["facts"]],
                         [0.0, 10.0, 20.0, 30.0])
        self.assertEqual(payload["facts"][3]["fact"], SECRET)
        self.assertIsNone(payload["facts"][3]["valid_to"])

    def test_a_member_session_is_refused_without_fact_text(self):
        status, payload = self.get(headers=self.session("mem", TENANT, ("member",)))
        self.assertEqual(status, 403, payload)
        self.assertNotIn(SECRET, json.dumps(payload))

    def test_another_tenants_world_is_not_found(self):
        status, payload = self.get(headers=self.session("op", OTHER, ("admin",)))
        self.assertEqual(status, 404, payload)
        self.assertEqual(payload["error"]["code"], "world_not_found")
        self.assertNotIn(SECRET, json.dumps(payload))
        status, payload = self.get(
            "wld_missing", headers=self.session("op", TENANT, ("admin",))
        )
        self.assertEqual(status, 404, payload)
        self.assertEqual(payload["error"]["code"], "world_not_found")

    def test_an_unauthenticated_request_is_refused(self):
        status, payload = self.get()
        self.assertEqual(status, 401, payload)
        self.assertNotIn(SECRET, json.dumps(payload))

    def test_a_chat_key_cannot_read_a_world(self):
        status, payload = self.get(headers=self.key("chat:read"))
        self.assertEqual(status, 403, payload)
        self.assertEqual(payload["error"]["required_scope"], "world:read")
        self.assertNotIn(SECRET, json.dumps(payload))

    def test_a_world_read_key_reads_the_world(self):
        status, payload = self.get(headers=self.key("world:read"))
        self.assertEqual(status, 200, payload)
        self.assertEqual(len(payload["facts"]), len(FACTS))
        status, payload = self.get(headers=self.key("admin"))
        self.assertEqual(status, 200, payload)

    def test_the_route_carries_its_own_scope(self):
        self.assertIn("world:read", apikeys.SCOPES)
        self.assertEqual(
            api_key_route_scope("GET", ["v1", "worlds", "wld_a", "facts"]),
            (True, "world:read"),
        )
        self.assertEqual(
            api_key_route_scope("POST", ["v1", "worlds", "wld_a", "facts"]),
            (False, None),
        )

    def test_the_route_is_read_only(self):
        status, payload = self.app.dispatch(
            "POST", "/v1/worlds/wld_a/facts", {"fact": "A new fact."},
            self.session("op", TENANT, ("admin",)),
        )
        self.assertEqual(status, 404, payload)
        self.assertEqual(
            len(self.repo.list_world_facts("wld_a", tenant_id=TENANT)), len(FACTS)
        )


if __name__ == "__main__":
    unittest.main()
