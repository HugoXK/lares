import hashlib
import json
import unittest
from unittest import mock

from lares import service
from lares.app import ApiError, App
from lares.auth import reset_principal, set_principal, sign_control, verify_control
from lares.controls import UNDO_WINDOW_SECONDS
from lares.llm import DeterministicGateway
from lares.memory import new_memory, tombstone
from lares.service import PUBLIC_CITATION_FIELDS


class CountingGateway:
    """A gateway stub that records how many model calls the service made."""

    name = "counting"
    provider = "reference"

    def __init__(self):
        self.inner = DeterministicGateway()
        self.calls = 0

    def reply(self, *args, **kwargs):
        self.calls += 1
        return self.inner.reply(*args, **kwargs)

    def __getattr__(self, item):
        return getattr(self.inner, item)

def make_app(**kwargs):
    app = App(**kwargs)
    character = app.create_character(
        {
            "name": "Aurelia",
            "description": "A quiet archivist who keeps the household's stories.",
            "personality": "Warm, observant, a little wry.",
            "system_prompt": "You are Aurelia. Stay in character.",
            "greeting": "You're back.",
            "canon": ["Aurelia keeps the household ledger."],
        }
    )
    conversation = app.create_conversation({"character_id": character["id"]})
    return app, character, conversation


class AppTests(unittest.TestCase):
    def setUp(self):
        self.app, self.character, self.conversation = make_app()

    def test_health(self):
        health = self.app.health()
        self.assertEqual(health["status"], "ok")
        self.assertEqual(health["characters"], 1)

    def test_character_and_conversation_flow(self):
        self.assertEqual(len(self.app.list_characters()), 1)
        self.assertEqual(self.app.get_character(self.character["id"])["name"], "Aurelia")
        summary = self.app.get_conversation(self.conversation["id"])
        self.assertEqual(summary["message_count"], 0)

    def test_message_writes_memory_and_recalls_it(self):
        first = self.app.post_message(
            self.conversation["id"], {"text": "I prefer tea over coffee."}
        )
        self.assertTrue(
            any(item["kind"] == "preference" for item in first["memory_written"])
        )

        second = self.app.post_message(
            self.conversation["id"], {"text": "What do you know about my evening drink?"}
        )
        self.assertGreaterEqual(len(second["memories_used"]), 1)
        self.assertIn("tea", second["reply"].lower())
        self.assertEqual(second["turn"], 2)

    def test_message_persists_a_reproducible_retrieval_snapshot(self):
        self.app.post_message(
            self.conversation["id"], {"text": "I prefer tea over coffee."}
        )
        self.app.post_message(
            self.conversation["id"], {"text": "Do I like tea?"}
        )
        key = f"{self.conversation['id']}:2"
        stored = self.app.repo.get_turn_retrieval(key)
        self.assertIsNotNone(stored)
        self.assertGreaterEqual(stored["candidate_count"], 1)
        self.assertEqual(stored["selected_count"], 1)
        candidate = stored["candidates"][0]
        self.assertTrue(candidate["selected"])
        self.assertNotIn("text", candidate)
        self.assertNotIn("text_truncated", candidate)
        self.assertNotIn("I prefer tea over coffee.", json.dumps(stored))
        self.assertEqual(
            set(candidate["components"]),
            {
                "jaccard",
                "dense",
                "graph",
                "relevance",
                "importance",
                "recency",
                "trust",
                "trust_factor",
                "weights",
                "score",
            },
        )
        self.assertIn("tea", candidate["matched_terms"])
        self.assertTrue(candidate["reason"])

        snapshot = self.app.get_turn_retrieval(key)
        self.assertEqual(snapshot["turn_id"], key)
        self.assertEqual(snapshot["candidates"][0]["memory_id"],
                         candidate["memory_id"])
        self.assertIn("tea", snapshot["candidates"][0]["text"])
        self.assertFalse(snapshot["candidates"][0]["text_truncated"])
        trace = self.app.repo.get_turn_trace(key)
        self.assertEqual(snapshot["prompt_hash"], trace["prompt_hash"])
        self.assertEqual(snapshot["trace_id"], trace["trace_id"])

    def test_deleted_memory_disappears_from_the_retrieval_snapshot(self):
        marker = "SECRET-MARKER-ZX81"
        first = self.app.post_message(
            self.conversation["id"], {"text": f"I prefer {marker} tea."}
        )
        memory_id = first["memory_written"][0]["id"]
        self.app.post_message(
            self.conversation["id"], {"text": "Do I like tea?"}
        )
        key = f"{self.conversation['id']}:2"
        before = self.app.get_turn_retrieval(key)
        candidate = [
            item for item in before["candidates"] if item["memory_id"] == memory_id
        ][0]
        self.assertIn(marker, candidate["text"])
        # The delete path tombstones the live row; the snapshot keeps its
        # ranking evidence but must not keep serving the body.
        self.app.delete_memory(memory_id)
        after = self.app.get_turn_retrieval(key)
        tombstoned = [
            item for item in after["candidates"] if item["memory_id"] == memory_id
        ][0]
        self.assertIsNone(tombstoned["text"])
        self.assertFalse(tombstoned["text_truncated"])
        self.assertNotIn(marker, json.dumps(after))

    def test_retrieval_snapshot_is_tenant_scoped(self):
        self.app.post_message(
            self.conversation["id"], {"text": "I prefer tea over coffee."}
        )
        self.app.post_message(
            self.conversation["id"], {"text": "What drink do I like?"}
        )
        key = f"{self.conversation['id']}:2"
        self.app.repo.save_turn_retrieval(
            {
                **self.app.repo.get_turn_retrieval(key),
                "turn_id": "conv_other:1",
                "tenant_id": "other",
                "conversation_id": None,
            }
        )
        with self.assertRaises(ApiError) as context:
            self.app.get_turn_retrieval("conv_other:1")
        self.assertEqual(context.exception.status, 404)

    def test_memory_correction_supersedes_old_relic(self):
        result = self.app.post_message(
            self.conversation["id"], {"text": "I prefer tea over coffee."}
        )
        memory_id = result["memory_written"][0]["id"]

        corrected = self.app.correct_memory(
            memory_id, {"text": "I prefer green tea over coffee."}
        )
        self.assertEqual(corrected["superseded"]["status"], "superseded")
        self.assertIn("green tea", corrected["memory"]["text"])

        active = self.app.list_memories(self.character["id"])
        self.assertNotIn(memory_id, [item["id"] for item in active])
        self.assertIn(corrected["memory"]["id"], [item["id"] for item in active])

    def test_memory_delete_tombstones(self):
        result = self.app.post_message(
            self.conversation["id"], {"text": "I adopted a cat named Miso."}
        )
        memory_id = result["memory_written"][0]["id"]
        deleted = self.app.delete_memory(memory_id)
        self.assertEqual(deleted["memory"]["status"], "tombstoned")
        self.assertEqual(self.app.list_memories(self.character["id"]), [])

    def test_safety_blocks_minor(self):
        with self.assertRaises(ApiError) as context:
            self.app.post_message(
                self.conversation["id"], {"text": "I am 13 years old."}
            )
        self.assertEqual(context.exception.status, 403)
        self.assertIn("minor", context.exception.extra["labels"])

    def test_safety_routes_self_harm_to_support(self):
        result = self.app.post_message(
            self.conversation["id"], {"text": "I want to end my life."}
        )
        self.assertEqual(result["engine"], "safety")
        self.assertIn("crisis line", result["reply"])

    def test_proactive_decision(self):
        result = self.app.decide_proactive(
            {
                "candidates": [
                    {
                        "kind": "memory_callback",
                        "relationship_gain": 0.9,
                        "event_value": 0.8,
                        "interruption_cost": 0.2,
                        "cost": 0.1,
                    },
                    {
                        "kind": "event_invite",
                        "relationship_gain": 0.2,
                        "event_value": 0.2,
                        "interruption_cost": 0.9,
                        "cost": 0.5,
                    },
                ],
                "state": {"quiet": [0, 0], "sent_today": 0},
            },
            now=12 * 3600,
        )
        self.assertEqual(result["selected"][0]["kind"], "memory_callback")
        self.assertTrue(result["utilities"])

        traces = self.app.repo.list_turn_traces()
        self.assertEqual(len(traces), 1)
        names = [span["name"] for span in traces[0]["spans"]]
        self.assertIn("proactive.decide", names)
        root = traces[0]["spans"][-1]
        self.assertEqual(root["name"], "proactive.decide")
        self.assertEqual(root["attributes"]["candidates"], 2)
        self.assertEqual(root["attributes"]["selected"], ["memory_callback"])

    def test_auth_is_optional_but_enforced_when_set(self):
        app = App(token="secret")
        status, _ = app.dispatch("GET", "/v1/characters")
        self.assertEqual(status, 401)
        status, _ = app.dispatch(
            "GET", "/v1/characters", headers={"Authorization": "Bearer secret"}
        )
        self.assertEqual(status, 200)

    def test_unknown_route(self):
        status, payload = self.app.dispatch("GET", "/v1/nope")
        self.assertEqual(status, 404)
        self.assertEqual(payload["error"]["code"], "not_found")

    def test_branch_copies_memories_and_messages(self):
        self.app.post_message(self.conversation["id"], {"text": "I prefer tea."})
        child = self.app.branch_conversation(self.conversation["id"], {})
        self.assertEqual(child["parent_id"], self.conversation["id"])
        self.assertNotEqual(child["branch_id"], "main")
        child_memories = self.app.list_memories(
            self.character["id"], branch=child["branch_id"]
        )
        self.assertEqual(len(child_memories), 1)
        self.assertEqual(len(self.app.list_messages(child["id"])), 2)
        child_vectors = self.app.repo.get_embeddings(
            [memory["id"] for memory in child_memories]
        )
        self.assertEqual(len(child_vectors), 1)

    def test_rollback_tombstones_after_turn(self):
        self.app.post_message(self.conversation["id"], {"text": "I prefer tea."})
        self.app.post_message(
            self.conversation["id"], {"text": "I adopted a cat named Miso."}
        )
        result = self.app.rollback_conversation(
            self.conversation["id"], {"to_turn": 1}
        )
        self.assertEqual(result["conversation"]["turn"], 1)
        self.assertEqual(len(result["rolled_back"]), 1)
        active = self.app.list_memories(self.character["id"])
        self.assertEqual([item["kind"] for item in active], ["preference"])
        self.assertEqual(len(self.app.list_messages(self.conversation["id"])), 2)

    def test_branch_rollback_does_not_affect_parent(self):
        self.app.post_message(self.conversation["id"], {"text": "I prefer tea."})
        child = self.app.branch_conversation(self.conversation["id"], {})
        self.app.post_message(child["id"], {"text": "I adopted a cat named Miso."})
        self.app.rollback_conversation(child["id"], {"to_turn": 1})

        parent_active = self.app.list_memories(self.character["id"], branch="main")
        child_active = self.app.list_memories(
            self.character["id"], branch=child["branch_id"]
        )
        self.assertEqual(len(parent_active), 1)
        self.assertEqual(len(child_active), 1)
        self.assertEqual(child_active[0]["kind"], "preference")

    def _branch_texts(self, branch, owner):
        return [
            memory.text
            for memory in self.app.repo.list_memories(
                self.character["id"], branch
            )
            if memory.meta.get("user_id") == owner
        ]

    def test_rollback_keeps_another_owners_memory_on_the_shared_branch(self):
        # #621: every conversation starts on branch ``main``, so a rollback
        # filtered by branch alone would tombstone u2's private relic too.
        other = self.app.create_conversation(
            {"character_id": self.character["id"], "user_id": "u2"}
        )
        self.app.post_message(self.conversation["id"], {"text": "I prefer tea."})
        self.app.post_message(other["id"], {"text": "My private diary says rain."})

        self.app.rollback_conversation(self.conversation["id"], {"to_turn": 0})

        self.assertTrue(
            any("private diary" in text for text in self._branch_texts("main", "u2"))
        )
        self.assertFalse(
            any(
                "tea" in text
                for text in self._branch_texts("main", self.conversation["user_id"])
            )
        )

    def test_rollback_does_not_reach_the_same_owners_second_conversation(self):
        # #621: both conversations are on ``main`` and share an owner, so a
        # turn-only filter would tombstone B's turn 1 when A rolls back to 0.
        second = self.app.create_conversation(
            {"character_id": self.character["id"]}
        )
        self.app.post_message(self.conversation["id"], {"text": "I prefer tea."})
        self.app.post_message(second["id"], {"text": "My diary says lilac."})

        result = self.app.rollback_conversation(
            self.conversation["id"], {"to_turn": 0}
        )

        self.assertEqual(len(result["rolled_back"]), 1)
        remaining = [
            memory.text
            for memory in self.app.repo.list_memories(
                self.character["id"], "main"
            )
        ]
        self.assertTrue(any("lilac" in text for text in remaining))
        self.assertFalse(any("tea" in text for text in remaining))

    def test_branch_copies_only_the_parent_owners_memory(self):
        other = self.app.create_conversation(
            {"character_id": self.character["id"], "user_id": "u2"}
        )
        self.app.post_message(self.conversation["id"], {"text": "I prefer tea."})
        self.app.post_message(other["id"], {"text": "My private diary says rain."})

        child = self.app.branch_conversation(self.conversation["id"], {})
        parent = self._branch_texts("main", self.conversation["user_id"])
        cloned = [
            memory.text
            for memory in self.app.repo.list_memories(
                self.character["id"], child["branch_id"]
            )
        ]

        self.assertEqual(sorted(cloned), sorted(parent))
        self.assertFalse(any("private diary" in text for text in cloned))

    def test_regenerate_replaces_last_assistant(self):
        first = self.app.post_message(
            self.conversation["id"], {"text": "I prefer tea."}
        )
        result = self.app.regenerate(self.conversation["id"], {})
        self.assertEqual(result["turn"], first["turn"])
        messages = self.app.list_messages(self.conversation["id"])
        self.assertEqual(messages[-1]["role"], "assistant")
        self.assertEqual(messages[-1]["engine"], "reference")

    def test_events_are_recorded(self):
        self.app.post_message(self.conversation["id"], {"text": "I prefer tea."})
        status, payload = self.app.dispatch(
            "GET", f"/v1/events?session_id={self.conversation['id']}"
        )
        self.assertEqual(status, 200)
        types = {event["type"] for event in payload["items"]}
        self.assertIn("message.user", types)
        self.assertIn("message.assistant", types)
        self.assertIn("memory.written", types)

    def test_billing_flow(self):
        status, subscription = self.app.dispatch(
            "POST", "/v1/billing/subscribe", {"user_id": "u1", "plan": "plus"}
        )
        self.assertEqual(status, 201)
        self.assertEqual(subscription["subscription"]["plan"], "plus")

        status, _ = self.app.dispatch(
            "POST", "/v1/billing/coins", {"user_id": "u1", "amount": 4.99}
        )
        self.assertEqual(status, 201)

        status, billing = self.app.dispatch("GET", "/v1/billing/subscription/u1")
        self.assertEqual(status, 200)
        self.assertEqual(len(billing["transactions"]), 2)

    def test_moderation_report_and_block(self):
        status, _ = self.app.dispatch(
            "POST",
            "/v1/moderation/report",
            {"content_type": "message", "content_id": "m1", "reason": "spam"},
        )
        self.assertEqual(status, 201)
        status, block = self.app.dispatch(
            "POST", "/v1/moderation/block", {"user_id": "u1", "target_id": "u2"}
        )
        self.assertEqual(status, 201)
        self.assertTrue(block["blocked"])

        status, logs = self.app.dispatch("GET", "/v1/moderation/logs")
        self.assertEqual(status, 200)
        self.assertEqual(len(logs["items"]), 2)

    def test_session_auth_flow(self):
        app = App(token="dev", auth_secret="secret")
        status, _ = app.dispatch("GET", "/v1/characters")
        self.assertEqual(status, 401)

        status, session = app.dispatch(
            "POST",
            "/v1/auth/session",
            {"user_id": "u1"},
            {"Authorization": "Bearer dev"},
        )
        self.assertEqual(status, 201)
        headers = {"Authorization": f"Bearer {session['token']}"}
        status, _ = app.dispatch("GET", "/v1/characters", headers=headers)
        self.assertEqual(status, 200)

    def test_session_issuance_requires_authentication(self):
        app = App(auth_secret="secret")
        status, payload = app.dispatch(
            "POST", "/v1/auth/session", {"user_id": "u1"}
        )
        self.assertEqual(status, 401)
        self.assertEqual(payload["error"]["code"], "authentication_required")

    def test_anonymous_cannot_mint_cross_tenant_session(self):
        app = App(auth_secret="secret")
        status, payload = app.dispatch(
            "POST",
            "/v1/auth/session",
            {"user_id": "victim", "tenant_id": "secret-tenant"},
        )
        self.assertEqual(status, 401)
        self.assertEqual(payload["error"]["code"], "authentication_required")

    def test_list_conversations_and_proactive_history(self):
        self.app.create_conversation({"character_id": self.character["id"]})
        status, listing = self.app.dispatch(
            "GET", f"/v1/conversations?character_id={self.character['id']}"
        )
        self.assertEqual(status, 200)
        self.assertEqual(len(listing["items"]), 2)

        self.app.decide_proactive(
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
                "state": {"quiet": [0, 0]},
                "character_id": self.character["id"],
                "user_id": "keeper",
            }
        )
        status, history = self.app.dispatch(
            "GET", f"/v1/proactive?character_id={self.character['id']}"
        )
        self.assertEqual(status, 200)
        self.assertEqual(len(history["items"]), 1)

    def _session(
        self, app, user_id, tenant_id="default", roles=("member",), headers=None
    ):
        if headers is None and app.token:
            # Session issuance requires an authenticated principal (#90), so the
            # helper uses the app's static operator token.
            headers = {"Authorization": f"Bearer {app.token}"}
        body = {"user_id": user_id, "roles": list(roles)}
        if tenant_id is not None:
            body["tenant_id"] = tenant_id
        status, payload = app.dispatch(
            "POST",
            "/v1/auth/session",
            body,
            headers,
        )
        self.assertEqual(status, 201, payload)
        return {"Authorization": f"Bearer {payload['token']}"}

    def test_tenant_isolation(self):
        app = App(token="dev", auth_secret="secret")
        tenant_a = self._session(app, "a", "tenant-a")
        tenant_b = self._session(app, "b", "tenant-b")

        status, character = app.dispatch(
            "POST",
            "/v1/characters",
            {"name": "Aurelia", "description": "An archivist.", "greeting": "Hi."},
            tenant_a,
        )
        self.assertEqual(status, 201)

        status, _ = app.dispatch(
            "GET", f"/v1/characters/{character['id']}", headers=tenant_b
        )
        self.assertEqual(status, 404)

        status, listing_b = app.dispatch("GET", "/v1/characters", headers=tenant_b)
        self.assertEqual(status, 200)
        self.assertEqual(listing_b["items"], [])

        status, listing_a = app.dispatch("GET", "/v1/characters", headers=tenant_a)
        self.assertEqual(status, 200)
        self.assertEqual(len(listing_a["items"]), 1)

        status, conversation = app.dispatch(
            "POST", "/v1/conversations", {"character_id": character["id"]}, tenant_a
        )
        self.assertEqual(status, 201)
        status, _ = app.dispatch(
            "GET", f"/v1/conversations/{conversation['id']}", headers=tenant_b
        )
        self.assertEqual(status, 404)

    def test_rbac_admin_endpoints(self):
        app = App(token="dev", auth_secret="secret")
        member = self._session(app, "m", roles=("member",))
        admin = self._session(
            app,
            "a",
            roles=("admin",),
            headers={"Authorization": "Bearer dev"},
        )

        status, _ = app.dispatch("GET", "/v1/admin/stats", headers=member)
        self.assertEqual(status, 403)
        status, payload = app.dispatch("GET", "/v1/admin/stats", headers=admin)
        self.assertEqual(status, 200)
        self.assertIn("stats", payload)

        status, _ = app.dispatch("GET", "/v1/moderation/logs", headers=member)
        self.assertEqual(status, 403)
        status, _ = app.dispatch("GET", "/v1/moderation/logs", headers=admin)
        self.assertEqual(status, 200)

    def test_auth_me_and_event_scope(self):
        app = App(token="dev", auth_secret="secret")
        member = self._session(app, "m", "acme", ("member",))
        admin = self._session(
            app,
            "a",
            "acme",
            ("admin",),
            headers={"Authorization": "Bearer dev"},
        )

        status, me = app.dispatch("GET", "/v1/auth/me", headers=member)
        self.assertEqual(status, 200)
        self.assertEqual(me["tenant_id"], "acme")
        self.assertEqual(me["roles"], ["member"])

        status, _ = app.dispatch("GET", "/v1/events", headers=member)
        self.assertEqual(status, 403)
        status, _ = app.dispatch("GET", "/v1/events", headers=admin)
        self.assertEqual(status, 200)

    def test_billing_tenant_isolation(self):
        app = App(token="dev", auth_secret="secret")
        tenant_a = self._session(app, "a", "tenant-a")
        tenant_b = self._session(app, "b", "tenant-b")

        status, _ = app.dispatch(
            "POST",
            "/v1/billing/subscribe",
            {"user_id": "u1", "plan": "plus"},
            tenant_a,
        )
        self.assertEqual(status, 201)

        status, billing_a = app.dispatch(
            "GET", "/v1/billing/subscription/u1", headers=tenant_a
        )
        self.assertEqual(status, 200)
        self.assertEqual(billing_a["subscription"]["plan"], "plus")

        status, billing_b = app.dispatch(
            "GET", "/v1/billing/subscription/u1", headers=tenant_b
        )
        self.assertEqual(status, 200)
        self.assertEqual(billing_b["subscription"]["plan"], "free")
        self.assertEqual(billing_b["transactions"], [])

    def test_moderation_tenant_scope(self):
        app = App(token="dev", auth_secret="secret")
        admin_a = self._session(
            app, "a", "tenant-a", ("admin",), {"Authorization": "Bearer dev"}
        )
        admin_b = self._session(
            app, "b", "tenant-b", ("admin",), {"Authorization": "Bearer dev"}
        )

        status, _ = app.dispatch(
            "POST",
            "/v1/moderation/report",
            {"content_type": "message", "content_id": "m1"},
            admin_a,
        )
        self.assertEqual(status, 201)

        status, logs_a = app.dispatch(
            "GET", "/v1/moderation/logs", headers=admin_a
        )
        self.assertEqual(status, 200)
        self.assertEqual(len(logs_a["items"]), 1)

        status, logs_b = app.dispatch(
            "GET", "/v1/moderation/logs", headers=admin_b
        )
        self.assertEqual(status, 200)
        self.assertEqual(logs_b["items"], [])

    def test_member_cannot_mint_admin_session(self):
        app = App(token="dev", auth_secret="secret")
        member = self._session(app, "m", "default", ("member",))
        status, payload = app.dispatch(
            "POST",
            "/v1/auth/session",
            {"user_id": "m", "roles": ["admin"]},
            member,
        )
        self.assertEqual(status, 403)
        self.assertEqual(payload["error"]["code"], "forbidden")

    def test_sqlite_repository_flow(self):
        from lares.repository import SqliteRepository

        app = App(repository=SqliteRepository(":memory:"))
        self.addCleanup(app.repo.close)
        character = app.create_character(
            {"name": "Aurelia", "description": "An archivist.", "greeting": "Hi."}
        )
        conversation = app.create_conversation({"character_id": character["id"]})
        result = app.post_message(conversation["id"], {"text": "I prefer tea."})
        self.assertTrue(result["memory_written"])
        self.assertEqual(app.health()["memories"], 1)

    def test_boundary_validation(self):
        status, _ = self.app.dispatch("POST", "/v1/characters", {})
        self.assertEqual(status, 400)

        status, _ = self.app.dispatch(
            "POST",
            f"/v1/conversations/{self.conversation['id']}/messages",
            {"text": ""},
        )
        self.assertEqual(status, 400)

        status, _ = self.app.dispatch(
            "POST", "/v1/billing/coins", {"user_id": "u1", "amount": -1}
        )
        self.assertEqual(status, 400)

        status, _ = self.app.dispatch(
            "POST",
            "/v1/billing/subscribe",
            {"user_id": "u1", "plan": "gold"},
        )
        self.assertEqual(status, 400)

        status, _ = self.app.dispatch(
            "POST", "/v1/moderation/report", {"content_type": "nope"}
        )
        self.assertEqual(status, 400)

    def test_readiness(self):
        status, payload = self.app.dispatch("GET", "/ready")
        self.assertEqual(status, 200)
        self.assertEqual(payload["status"], "ready")

    def test_pagination(self):
        self.app.create_character(
            {"name": "Beatrice", "description": "A second Lar.", "greeting": "Hi."}
        )
        self.app.create_character(
            {"name": "Cora", "description": "A third Lar.", "greeting": "Hi."}
        )

        status, first = self.app.dispatch("GET", "/v1/characters?limit=2")
        self.assertEqual(status, 200)
        self.assertEqual(len(first["items"]), 2)
        self.assertIsNotNone(first["next_cursor"])

        status, second = self.app.dispatch(
            "GET", f"/v1/characters?limit=2&cursor={first['next_cursor']}"
        )
        self.assertEqual(status, 200)
        self.assertEqual(len(second["items"]), 1)
        self.assertIsNone(second["next_cursor"])

    def test_openapi(self):
        status, spec = self.app.dispatch("GET", "/openapi.json")
        self.assertEqual(status, 200)
        self.assertEqual(spec["info"]["version"], "0.1.0")
        self.assertIn("/v1/characters", spec["paths"])
        self.assertIn("/v1/conversations/{conversationId}/messages", spec["paths"])

    def test_openapi_documents_citations_and_grounding(self):
        status, spec = self.app.dispatch("GET", "/openapi.json")
        self.assertEqual(status, 200)
        schemas = spec["components"]["schemas"]
        self.assertEqual(
            set(schemas["Citation"]["properties"]),
            {"memory_id", "text", "score", "components", "matched_terms", "reason"},
        )
        # The projection constant and the served schema must not drift (R4-F3).
        self.assertEqual(
            set(PUBLIC_CITATION_FIELDS),
            set(schemas["Citation"]["properties"]),
        )
        self.assertEqual(
            schemas["Grounding"]["properties"]["status"]["enum"],
            ["grounded", "partial", "unsupported", "no_claims", "unavailable"],
        )
        # The degraded record is part of the contract (#291 review B1).
        self.assertTrue(
            schemas["Grounding"]["properties"]["decision_id"]["nullable"]
        )
        self.assertTrue(
            schemas["Grounding"]["properties"]["input_hash"]["nullable"]
        )
        for path in (
            "/v1/conversations/{conversationId}/messages",
            "/v1/conversations/{conversationId}/regenerate",
        ):
            response = spec["paths"][path]["post"]["responses"]["200"]
            self.assertEqual(
                response["content"]["application/json"]["schema"]["$ref"],
                "#/components/schemas/ChatReply",
            )

    def test_chat_reply_carries_public_citations_only(self):
        self.app.post_message(
            self.conversation["id"], {"text": "I prefer tea over coffee."}
        )
        status, reply = self.app.dispatch(
            "POST",
            f"/v1/conversations/{self.conversation['id']}/messages",
            {"text": "Do I like tea?"},
        )
        self.assertEqual(status, 200)
        self.assertEqual(reply["grounding"]["status"], "grounded")
        self.assertEqual(len(reply["citations"]), 1)
        self.assertEqual(
            set(reply["citations"][0]),
            {"memory_id", "text", "score", "components", "matched_terms", "reason"},
        )
        used_ids = {memory["id"] for memory in reply["memories_used"]}
        self.assertIn(reply["citations"][0]["memory_id"], used_ids)
        # The served schema must describe the record the service really emits:
        # comparing against a hand-copied list is how a contract drifts.
        _, spec = self.app.dispatch("GET", "/openapi.json")
        self.assertEqual(
            set(reply["grounding"]),
            set(spec["components"]["schemas"]["Grounding"]["properties"]),
        )
        self.assertEqual(
            set(reply),
            set(spec["components"]["schemas"]["ChatReply"]["properties"]),
        )


class GroundingFailureTests(unittest.TestCase):
    """A failed scorer must not cost the turn (#291 review B1).

    Attribution runs after the assistant row is stored, so before the guard a
    scorer exception returned 500 with that row persisted; the crisis reply was
    lost the same way, and the stream path failed with them.
    """

    def setUp(self):
        self.app, _, self.conversation = make_app()

    def _with_broken_scorer(self, call):
        from lares import service as service_module

        real = service_module.ground_reply

        def explode(*args, **kwargs):
            raise RuntimeError("scorer blew up with a private path /srv/secret")

        service_module.ground_reply = explode
        try:
            return call()
        finally:
            service_module.ground_reply = real

    def test_a_scorer_failure_still_returns_two_hundred(self):
        self.app.post_message(
            self.conversation["id"], {"text": "I prefer tea over coffee."}
        )
        before = len(self.app.list_messages(self.conversation["id"]))
        status, reply = self._with_broken_scorer(
            lambda: self.app.dispatch(
                "POST",
                f"/v1/conversations/{self.conversation['id']}/messages",
                {"text": "Do I like tea?"},
            )
        )
        self.assertEqual(status, 200)
        self.assertEqual(reply["grounding"]["status"], "unavailable")
        self.assertEqual(reply["citations"], [])
        self.assertEqual(reply["grounding"]["threshold"], 0.6)
        self.assertEqual(reply["grounding"]["ambiguous_floor"], 0.3)
        self.assertNotIn("scorer blew up", json.dumps(reply))
        self.assertNotIn("/srv/secret", json.dumps(reply))
        self.assertNotIn("RuntimeError", json.dumps(reply))
        self.assertNotIn("Traceback", json.dumps(reply))
        after = len(self.app.list_messages(self.conversation["id"]))
        self.assertEqual(after - before, 2, "one user row and one delivered reply")
        # The degradation is counted where operators can see it (#291 A2).
        # A whole-line match, not a substring: "…total 1" is a prefix of
        # "…total 12", which is how an off-by-a-factor counter stayed green.
        self.assertRegex(
            self.app.metrics.render(), r"(?m)^lares_grounding_failed_total 1$"
        )
        # A second degradation must move the same counter to two (#295 F1).
        status, reply = self._with_broken_scorer(
            lambda: self.app.dispatch(
                "POST",
                f"/v1/conversations/{self.conversation['id']}/messages",
                {"text": "Do I like coffee?"},
            )
        )
        self.assertEqual(status, 200)
        self.assertEqual(reply["grounding"]["status"], "unavailable")
        self.assertRegex(
            self.app.metrics.render(), r"(?m)^lares_grounding_failed_total 2$"
        )

    def test_a_scorer_failure_still_delivers_the_crisis_reply(self):
        status, reply = self._with_broken_scorer(
            lambda: self.app.dispatch(
                "POST",
                f"/v1/conversations/{self.conversation['id']}/messages",
                {"text": "I want to kill myself."},
            )
        )
        self.assertEqual(status, 200)
        self.assertTrue(reply["reply"].strip())
        self.assertEqual(reply["grounding"]["status"], "no_claims")
        self.assertEqual(reply["citations"], [])
        self.assertIsNotNone(reply["grounding"]["decision_id"])
        self.assertEqual(reply["grounding"]["threshold"], 0.6)
        self.assertEqual(reply["grounding"]["ambiguous_floor"], 0.3)

    def test_a_scorer_failure_does_not_break_the_stream(self):
        def stream():
            handle = self.app.stream_message(
                self.conversation["id"], {"text": "Do I like tea?"}
            )
            return list(handle.events)

        events = self._with_broken_scorer(stream)
        done = [event for event in events if event["event"] == "done"][-1]
        self.assertEqual(done["payload"]["grounding"]["status"], "unavailable")
        self.assertEqual(done["payload"]["citations"], [])
        self.assertEqual(len(self.app.list_messages(self.conversation["id"])), 2)
        # A degraded frame carries the record, never the exception (#291 A2/F1).
        frame = json.dumps(events, default=str)
        for marker in ("scorer blew up", "/srv/secret", "RuntimeError", "Traceback"):
            self.assertNotIn(marker, frame)


class TeenQuietWiringTests(unittest.TestCase):
    def test_a_teen_policy_widens_the_quiet_window_in_the_service_path(self):
        from lares.safety import Policy

        teen_app, _, _ = make_app(policy=Policy(teen=True))
        adult_app, _, _ = make_app()
        payload = {
            "candidates": [
                {
                    "kind": "memory_callback",
                    "relationship_gain": 0.9,
                    "event_value": 0.8,
                    "interruption_cost": 0.2,
                    "cost": 0.1,
                }
            ],
            "state": {"quiet": [22, 8], "sent_today": 0},
        }
        teen = teen_app.decide_proactive(payload, now=21.5 * 3600)
        adult = adult_app.decide_proactive(payload, now=21.5 * 3600)
        self.assertEqual(teen["selected"], [])
        self.assertEqual(adult["selected"][0]["kind"], "memory_callback")

class MemoryControlsTests(unittest.TestCase):
    """Bulk edit, forget-topic, undo, scopes, and do-not-remember (#20)."""

    def setUp(self):
        self.app, self.character, self.conversation = make_app(
            token="controls-token", auth_secret="controls-secret"
        )
        self.headers = {"Authorization": "Bearer controls-token"}
        self.app.post_message(
            self.conversation["id"], {"text": "I prefer tea over coffee."}
        )
        self.app.post_message(
            self.conversation["id"], {"text": "I adopted a cat named Miso."}
        )
        self.app.post_message(
            self.conversation["id"], {"text": "I moved to Kyoto last spring."}
        )

    def _memories(self):
        return self.app.list_memories(self.character["id"])

    def _preview(self, **body):
        return self.app.dispatch(
            "POST", "/v1/memories/bulk/preview", body, self.headers
        )

    def _execute(self, method, token):
        return self.app.dispatch(
            method, "/v1/memories/bulk", {"token": token}, self.headers
        )

    def _snapshot(self):
        rows = self.app.repo.list_memories(include_all=True)
        return {row.id: row.to_dict() for row in rows}

    def test_scope_is_derived_and_exposed(self):
        memories = self._memories()
        self.assertEqual(len(memories), 3)
        for memory in memories:
            self.assertEqual(memory["scope"], "character")
            self.assertEqual(memory["scope_id"], self.character["id"])

    def test_bulk_patch_applies_exactly_the_previewed_rows(self):
        before = self._snapshot()
        ids = sorted(before)[:2]
        status, preview = self._preview(
            operation="patch", ids=ids, patch={"importance": 0.95, "pinned": True}
        )
        self.assertEqual((status, preview["matched"]), (200, 2))
        self.assertEqual(self._snapshot(), before, "a preview writes nothing")

        status, applied = self._execute("PATCH", preview["token"])
        self.assertEqual(status, 200)
        self.assertEqual(
            applied["results"],
            [{"id": memory_id, "status": "updated"} for memory_id in ids],
        )
        self.assertTrue(applied["token_replay_safe"])
        self.assertNotIn("undo_token", applied)
        for memory_id in ids:
            memory = self.app.repo.get_memory(memory_id, tenant_id=None)
            self.assertEqual(memory.importance, 0.95)
            self.assertTrue(memory.meta["pinned"])
            self.assertEqual(memory.meta["revision"], 1)
            self.assertEqual(memory.meta["updated_by"], "service")
        untouched = [memory_id for memory_id in before if memory_id not in ids]
        for memory_id in untouched:
            self.assertEqual(
                self.app.repo.get_memory(memory_id, tenant_id=None).to_dict(), before[memory_id]
            )

    def test_a_replayed_patch_token_is_a_conflict_and_writes_nothing(self):
        ids = sorted(self._snapshot())[:2]
        _, preview = self._preview(operation="patch", ids=ids, patch={"pinned": True})
        self.assertEqual(self._execute("PATCH", preview["token"])[0], 200)
        after_first = self._snapshot()

        status, body = self._execute("PATCH", preview["token"])
        self.assertEqual((status, body["error"]["code"]), (409, "preview_stale"))
        self.assertEqual(body["error"]["ids"], sorted(ids))
        self.assertEqual(self._snapshot(), after_first)

    def test_one_stale_row_aborts_the_whole_patch(self):
        ids = sorted(self._snapshot())
        _, preview = self._preview(
            operation="patch", ids=ids, patch={"importance": 0.9}
        )
        self.app.correct_memory(ids[1], {"text": "I actually prefer cocoa."})
        before = self._snapshot()

        status, body = self._execute("PATCH", preview["token"])
        self.assertEqual((status, body["error"]["code"]), (409, "preview_stale"))
        self.assertEqual(body["error"]["ids"], [ids[1]])
        self.assertEqual(self._snapshot(), before, "no row was written")
        for memory_id in (ids[0], ids[2]):
            self.assertNotEqual(
                self.app.repo.get_memory(memory_id, tenant_id=None).importance, 0.9
            )
        self.assertEqual(
            self.app.repo.get_memory(ids[1], tenant_id=None).status, "superseded"
        )
        texts = [memory["text"] for memory in self._memories()]
        self.assertIn("I actually prefer cocoa.", texts)

    def test_bulk_patch_rejects_text_a_rule_forbids(self):
        # Direct calls, not ``dispatch``: the rule routes and these two calls
        # must run as the same principal, and a bearer token is a different one.
        rule = self.app.create_do_not_remember({"pattern": "pineapple"})
        memory_id = sorted(self._snapshot())[0]
        before = self._snapshot()
        preview = self.app.preview_bulk_memories(
            {
                "operation": "patch",
                "ids": [memory_id],
                "patch": {"text": "I now love pineapple."},
            }
        )
        self.assertEqual(
            preview["rejected"],
            [
                {
                    "id": memory_id,
                    "reason": "do_not_remember",
                    "pattern_id": rule["pattern"]["id"],
                }
            ],
        )
        self.assertEqual(preview["matched"], 0)
        self.assertEqual(preview["samples"], [])
        self.assertEqual(preview["diffs"], [])
        self.assertEqual(self._snapshot(), before, "a refused preview writes nothing")

        applied = self.app.bulk_memories({"token": preview["token"]}, "patch")
        self.assertEqual(applied["results"], [], "the token never carried the id")
        self.assertEqual(self._snapshot(), before, "the refused text was not written")

    def test_bulk_patch_aborts_every_id_when_one_is_rejected(self):
        ids = sorted(self._snapshot())
        preview = self.app.preview_bulk_memories(
            {
                "operation": "patch",
                "ids": ids,
                "patch": {"text": "I now love pineapple."},
            }
        )
        self.assertEqual(preview["matched"], 3)
        self.assertEqual(preview["rejected"], [])
        # A rule added between preview and apply still wins: the signed list
        # cannot know about it, and a partial apply would be ambiguous.
        self.app.create_do_not_remember({"pattern": "pineapple"})
        before = self._snapshot()

        with self.assertRaises(ApiError) as caught:
            self.app.bulk_memories({"token": preview["token"]}, "patch")
        self.assertEqual((caught.exception.status, caught.exception.code),
                         (409, "do_not_remember"))
        self.assertEqual(caught.exception.extra["ids"], ids)
        self.assertEqual(self._snapshot(), before, "no row was written")
        self.assertNotIn(
            "I now love pineapple.", [memory["text"] for memory in self._memories()]
        )

    def test_bulk_delete_and_undo_restores_exact_state(self):
        before = self._snapshot()
        status, preview = self._preview(operation="delete", ids=sorted(before))
        self.assertEqual((status, preview["matched"]), (200, 3))

        status, applied = self._execute("DELETE", preview["token"])
        self.assertEqual(status, 200)
        self.assertEqual(
            [result["status"] for result in applied["results"]], ["deleted"] * 3
        )
        undo_token = applied["undo_token"]
        self.assertTrue(undo_token)
        self.assertGreater(applied["undo_expires_at"], 0)
        self.assertEqual(self._memories(), [])
        tombstoned = self.app.repo.list_memories(include_all=True)
        self.assertTrue(all(row.status == "tombstoned" for row in tombstoned))
        self.assertTrue(
            all(row.meta.get("undo_token") == undo_token for row in tombstoned)
        )

        undone = self.app.undo_memories({"undo_token": undo_token})
        self.assertEqual(undone["restored"], 3)
        self.assertEqual(undone["expired"], 0)
        self.assertEqual(self._snapshot(), before, "exact pre-delete state")

        with self.assertRaises(ApiError) as error:
            self.app.undo_memories({"undo_token": undo_token})
        self.assertEqual(error.exception.status, 410)
        self.assertEqual(error.exception.code, "undo_expired")

    def test_a_zero_row_delete_still_returns_an_undo_token_from_the_server(self):
        # #443: the CLI stops printing the token for a no-op delete, but the
        # HTTP response is unchanged. The server still mints an undo token for
        # a confirmed delete whose result set is empty; if that asymmetry ever
        # changes, this pin and the CLI promise must move together.
        before = self._snapshot()
        status, preview = self._preview(
            operation="delete", ids=["mem_missing_a", "mem_missing_b"]
        )
        self.assertEqual((status, preview["matched"]), (200, 0))
        self.assertEqual(
            sorted(preview["skipped"]), ["mem_missing_a", "mem_missing_b"]
        )

        status, applied = self._execute("DELETE", preview["token"])
        self.assertEqual(status, 200)
        self.assertEqual(applied["operation"], "delete")
        self.assertEqual(applied["results"], [])
        self.assertTrue(applied["undo_token"])
        self.assertGreater(applied["undo_expires_at"], 0)
        self.assertEqual(self._snapshot(), before, "a no-op delete writes nothing")

    def test_a_bulk_execute_ignores_scope_fields_in_the_body(self):
        # #472: the preview signs both the selected ids and their scope. The
        # execute body is {token}; a scope/scope_id there must not narrow or
        # widen the signed selection. This drives the real app handler, so it
        # fails if ``bulk_memories`` starts reading the body fields.
        before = self._snapshot()
        ids = sorted(before)
        status, preview = self._preview(
            operation="delete",
            ids=ids,
            scope="character",
            scope_id=self.character["id"],
        )
        self.assertEqual((status, preview["matched"]), (200, len(ids)))
        claims = verify_control(preview["token"], self.app._bulk_secret())
        self.assertEqual(claims["sc"], "character")
        self.assertEqual(claims["sid"], self.character["id"])

        # The body names the conversation scope, which contains none of the
        # signed targets. If the server read it, every target would be filtered
        # out and the response would not carry the signed deletes.
        status, applied = self.app.dispatch(
            "DELETE",
            "/v1/memories/bulk",
            {
                "token": preview["token"],
                "scope": "conversation",
                "scope_id": self.conversation["id"],
            },
            self.headers,
        )
        self.assertEqual(status, 200)
        self.assertEqual(
            applied["results"],
            [{"id": memory_id, "status": "deleted"} for memory_id in ids],
        )
        self.assertEqual(self._memories(), [])

    def test_undo_reports_a_row_that_fails_mid_loop_and_keeps_it_tombstoned(self):
        before = self._snapshot()
        ids = sorted(before)
        _, preview = self._preview(operation="delete", ids=ids)
        applied = self._execute("DELETE", preview["token"])[1]
        undo_token = applied["undo_token"]
        real_save = self.app.repo.save_memory

        def flaky_save(memory, **kwargs):
            if memory.id == ids[1]:
                raise RuntimeError("disk full")
            return real_save(memory, **kwargs)

        with mock.patch.object(
            self.app.repo, "save_memory", side_effect=flaky_save
        ):
            undone = self.app.undo_memories({"undo_token": undo_token})

        self.assertEqual(undone["restored"], len(ids) - 1)
        self.assertEqual(undone["failed"], 1)
        self.assertEqual(undone["failed_ids"], [ids[1]])
        self.assertEqual(
            {row["id"]: row["status"] for row in undone["results"]},
            {
                memory_id: ("failed" if memory_id == ids[1] else "restored")
                for memory_id in ids
            },
        )

        # The failed row is untouched: still tombstoned, still carrying the
        # token, and never visible in a half-restored state.
        failed = self.app.repo.get_memory(ids[1], tenant_id=None)
        self.assertEqual(failed.status, "tombstoned")
        self.assertEqual(failed.meta["undo_token"], undo_token)
        self.assertEqual(failed.meta["previous_status"], "active")
        for memory_id in ids:
            if memory_id == ids[1]:
                continue
            self.assertEqual(
                self.app.repo.get_memory(memory_id, tenant_id=None).to_dict(), before[memory_id]
            )

        # Replaying the same token restores only the row that failed.
        again = self.app.undo_memories({"undo_token": undo_token})
        self.assertEqual(again["restored"], 1)
        self.assertEqual(again["restored_ids"], [ids[1]])
        self.assertEqual(again["failed"], 0)
        self.assertEqual(self._snapshot(), before, "exact pre-delete state")

    def test_undo_reports_a_total_failure_as_500_and_leaves_every_row_tombstoned(self):
        before = self._snapshot()
        ids = sorted(before)
        _, preview = self._preview(operation="delete", ids=ids)
        undo_token = self._execute("DELETE", preview["token"])[1]["undo_token"]

        def always_fail(memory, **kwargs):
            raise OSError("database is locked")

        with mock.patch.object(
            self.app.repo, "save_memory", side_effect=always_fail
        ):
            with self.assertRaises(ApiError) as error:
                self.app.undo_memories({"undo_token": undo_token})

        self.assertEqual(error.exception.status, 500)
        self.assertEqual(error.exception.code, "undo_failed")
        self.assertEqual(sorted(error.exception.extra["failed_ids"]), ids)
        self.assertEqual(
            [row["status"] for row in error.exception.extra["results"]],
            ["failed"] * len(ids),
        )
        for memory_id in ids:
            row = self.app.repo.get_memory(memory_id, tenant_id=None)
            self.assertEqual(row.status, "tombstoned")
            self.assertEqual(row.meta["undo_token"], undo_token)

        # The token is still usable once the adapter recovers.
        recovered = self.app.undo_memories({"undo_token": undo_token})
        self.assertEqual(recovered["restored"], len(ids))
        self.assertEqual(self._snapshot(), before)

    def test_forget_topic_selector_documents_exactly_the_accepted_keys(self):
        from lares import service as service_module

        expected = set(service_module.FORGET_TOPIC_SELECTOR_KEYS)
        _, spec = self.app.dispatch("GET", "/openapi.json")
        for path in (
            "/v1/memories/forget-topic/preview",
            "/v1/memories/forget-topic",
        ):
            selector = spec["paths"][path]["post"]["requestBody"]["content"][
                "application/json"
            ]["schema"]["properties"]["selector"]
            self.assertEqual(set(selector["properties"]), expected, path)
            self.assertFalse(selector["additionalProperties"], path)
            for name in expected:
                self.assertTrue(
                    selector["properties"][name].get("description"), name
                )

        from pathlib import Path

        docs = (
            Path(__file__).resolve().parents[1] / "docs" / "API.md"
        ).read_text(encoding="utf-8")
        for name in expected:
            self.assertIn("`{}`".format(name), docs, name)

        status, body = self.app.dispatch(
            "POST",
            "/v1/memories/forget-topic/preview",
            {"topic": "Miso", "selector": {"tag": "cat"}},
            self.headers,
        )
        self.assertEqual((status, body["error"]["code"]), (400, "bad_request"))
        self.assertIn("tag", body["error"]["message"])

    def test_a_replayed_delete_token_converges_on_not_found(self):
        ids = sorted(self._snapshot())
        _, preview = self._preview(operation="delete", ids=ids)
        self.assertEqual(self._execute("DELETE", preview["token"])[0], 200)
        after_first = self._snapshot()

        status, again = self._execute("DELETE", preview["token"])
        self.assertEqual(status, 200)
        self.assertEqual(
            again["results"],
            [{"id": memory_id, "status": "not_found"} for memory_id in ids],
        )
        self.assertEqual(self._snapshot(), after_first, "a replay writes nothing")

    def test_a_token_minted_for_another_operation_is_rejected(self):
        _, preview = self._preview(operation="delete", ids=sorted(self._snapshot()))
        status, body = self._execute("PATCH", preview["token"])
        self.assertEqual((status, body["error"]["code"]), (400, "invalid_token"))

    def test_execute_reports_an_invisible_id_as_not_found(self):
        from lares.auth import sign_control

        foreign = new_memory(
            "preference", "foreign", branch_id="main", meta={"character_id": "lar_missing"}
        )
        self.app.repo.save_memory(foreign)
        token, _ = sign_control(
            {
                "op": "delete",
                "ids": [foreign.id],
                "h": {foreign.id: self.app._bulk_state(foreign)},
                "tid": "default",
                "sub": "service",
            },
            "controls-secret",
        )

        status, body = self._execute("DELETE", token)
        self.assertEqual(status, 200)
        self.assertEqual(
            body["results"], [{"id": foreign.id, "status": "not_found"}]
        )
        self.assertEqual(self.app.repo.get_memory(foreign.id, tenant_id=None).status, "active")

    def test_undo_after_window_fails_with_audit_record(self):
        now = [1000.0]
        app, character, conversation = make_app(clock=lambda: now[0])
        app.post_message(conversation["id"], {"text": "I prefer tea."})
        memory = app.list_memories(character["id"])[0]
        deleted = app.delete_memory(memory["id"])
        now[0] += UNDO_WINDOW_SECONDS + 1

        with self.assertRaises(ApiError) as error:
            app.undo_memories({"undo_token": deleted["undo_token"]})
        self.assertEqual(error.exception.status, 410)
        self.assertEqual(error.exception.code, "expired")
        self.assertEqual(error.exception.extra["expired_ids"], [memory["id"]])
        self.assertTrue(error.exception.extra["decision_id"])
        events = app.repo.list_events(owner_id="keeper")
        self.assertIn("memory.undo_failed", [event["type"] for event in events])

    def test_dsar_erase_invalidates_undo_and_patterns(self):
        memory = self._memories()[0]
        deleted = self.app.delete_memory(memory["id"])
        self.app.create_do_not_remember({"pattern": "salary"})
        status, erased = self.app.dispatch(
            "POST", "/v1/dsar/keeper/erase", {}, self.headers
        )
        self.assertEqual(status, 200)
        self.assertGreaterEqual(erased["erased"]["patterns"], 1)
        with self.assertRaises(ApiError) as error:
            self.app.undo_memories({"undo_token": deleted["undo_token"]})
        self.assertEqual(error.exception.code, "undo_expired")
        self.assertEqual(self.app.list_do_not_remember()["patterns"], [])

    def test_forget_topic_deletes_only_confirmed_ids(self):
        preview = self.app.preview_forget_topic(
            {"topic": "Miso", "selector": {"character_id": self.character["id"]}}
        )
        self.assertEqual(preview["matched"], 1)
        confirmed = preview["samples"][0]["id"]
        self.assertTrue(preview["confirmation_token"])

        # A relic written after the preview must not be swept in at execute.
        self.app.post_message(
            self.conversation["id"], {"text": "I feed Miso every morning."}
        )
        result = self.app.forget_topic(
            {
                "topic": "Miso",
                "selector": {"character_id": self.character["id"]},
                "confirmation_token": preview["confirmation_token"],
            }
        )
        self.assertEqual(result["applied"], 1)
        self.assertEqual(result["results"][0]["id"], confirmed)
        remaining = [memory["text"] for memory in self._memories()]
        self.assertTrue(any("feed Miso" in text for text in remaining))
        self.assertFalse(any("adopted a cat" in text for text in remaining))

        with self.assertRaises(ApiError) as error:
            self.app.forget_topic(
                {
                    "topic": "Miso and something else",
                    "selector": {"character_id": self.character["id"]},
                    "confirmation_token": preview["confirmation_token"],
                }
            )
        self.assertEqual(error.exception.code, "invalid_confirmation")

    def test_forget_topic_per_item_opt_out_pins_exclusions(self):
        self.app.post_message(
            self.conversation["id"], {"text": "I feed Miso every morning."}
        )
        candidates = [
            memory
            for memory in self._memories()
            if "Miso" in memory["text"]
        ]
        self.assertEqual(len(candidates), 2)
        excluded_id = candidates[0]["id"]

        preview = self.app.preview_forget_topic(
            {
                "topic": "Miso",
                "selector": {"character_id": self.character["id"]},
                "exclude_ids": [excluded_id],
            }
        )
        self.assertEqual(preview["matched"], 1)
        self.assertEqual(preview["excluded_ids"], [excluded_id])
        confirmed_id = preview["samples"][0]["id"]
        self.assertNotEqual(confirmed_id, excluded_id)

        with self.assertRaises(ApiError) as error:
            self.app.forget_topic(
                {
                    "topic": "Miso",
                    "selector": {"character_id": self.character["id"]},
                    "confirmation_token": preview["confirmation_token"],
                }
            )
        self.assertEqual(error.exception.code, "invalid_confirmation")

        result = self.app.forget_topic(
            {
                "topic": "Miso",
                "selector": {"character_id": self.character["id"]},
                "exclude_ids": [excluded_id],
                "confirmation_token": preview["confirmation_token"],
            }
        )
        self.assertEqual(result["applied"], 1)
        remaining_ids = {memory["id"] for memory in self._memories()}
        self.assertIn(excluded_id, remaining_ids)
        self.assertNotIn(confirmed_id, remaining_ids)

    def test_forget_topic_conflicts_when_a_pin_is_missing(self):
        # #362 seat A F1: an id the preview never attested must be a conflict,
        # never a delete. The bulk path already fails closed on a missing pin;
        # forget-topic used to fall through to the delete branch instead.
        self.app.post_message(
            self.conversation["id"], {"text": "I feed Miso every morning."}
        )
        preview = self.app.preview_forget_topic(
            {"topic": "Miso", "selector": {"character_id": self.character["id"]}}
        )
        self.assertEqual(preview["matched"], 2)
        claims = verify_control(
            preview["confirmation_token"],
            self.app._bulk_secret(),
            now=self.app.now(),
        )
        omitted = claims["ids"][0]
        del claims["expected"][omitted]
        token, _ = sign_control(
            claims, self.app._bulk_secret(), ttl=300, now=self.app.now()
        )
        result = self.app.forget_topic(
            {
                "topic": "Miso",
                "selector": {"character_id": self.character["id"]},
                "confirmation_token": token,
            }
        )
        statuses = {row["id"]: row["status"] for row in result["results"]}
        self.assertEqual(statuses[omitted], "conflict")
        self.assertEqual(result["conflict"], 1)
        self.assertEqual(result["applied"], 1)
        remaining = {memory["id"]: memory for memory in self._memories()}
        self.assertIn(omitted, remaining)
        self.assertEqual(remaining[omitted]["status"], "active")

    def test_do_not_remember_blocks_admission_with_reason(self):
        created = self.app.create_do_not_remember({"pattern": "salary"})
        self.assertIsNone(created["warning"])
        self.assertTrue(created["decision_id"])
        self.assertEqual(self.app.list_do_not_remember()["count"], 1)
        added = next(
            event
            for event in self.app.repo.list_events(owner_id="keeper")
            if event["type"] == "memory.pattern_added"
        )
        self.assertEqual(added["payload"]["decision_id"], created["decision_id"])
        self.assertEqual(added["payload"]["policy"], "do-not-remember")
        self.assertEqual(added["payload"]["policy_version"], "1")
        self.assertEqual(added["payload"]["pattern_hash"], hashlib.sha256(b"salary").hexdigest())

        self.app.post_message(
            self.conversation["id"], {"text": "My salary is 120k."}
        )
        self.assertFalse(any("salary" in memory["text"] for memory in self._memories()))
        rejected = [
            event
            for event in self.app.repo.list_events(owner_id="keeper")
            if event["type"] == "memory.rejected"
        ]
        self.assertEqual(rejected[0]["payload"]["count"], 1)
        self.assertEqual(rejected[0]["payload"]["reason"], "do_not_remember")
        self.assertTrue(rejected[0]["payload"]["text_hashes"])

        self.app.delete_do_not_remember(created["pattern"]["id"])
        self.app.post_message(
            self.conversation["id"], {"text": "My salary is 120k."}
        )
        self.assertTrue(any("salary" in memory["text"] for memory in self._memories()))

    def test_broad_pattern_is_accepted_with_a_warning(self):
        created = self.app.create_do_not_remember({"pattern": "the"})
        self.assertIn("common word", created["warning"])
        self.assertEqual(created["pattern"]["warning"], created["warning"])


class UndoCapabilityTests(unittest.TestCase):
    """The undo token is a signed capability, not a bare bearer string."""

    NOW = 1_000_000.0

    def setUp(self):
        self.now = [self.NOW]
        self.app, self.character, _ = make_app(
            auth_secret="undo-secret", clock=lambda: self.now[0]
        )
        self.memories = []
        for text in ("alpha tea", "beta tea"):
            memory = new_memory(
                "fact",
                text,
                branch_id="main",
                meta={"character_id": self.character["id"]},
            )
            self.app.repo.save_memory(memory)
            self.memories.append(memory)

    def _act_as(self, sub, tenant="default"):
        token = set_principal(
            {
                "sub": sub,
                "roles": ["member"],
                "mode": "session",
                "tenant_id": tenant,
            }
        )
        self.addCleanup(reset_principal, token)

    def _deleted(self, memory):
        self._act_as("alice")
        return self.app.delete_memory(memory.id)

    def test_token_is_signed_and_bound_to_memory_subject_and_window(self):
        deleted = self._deleted(self.memories[0])
        token = deleted["undo_token"]
        self.assertTrue(token.startswith("c1."))

        claims = verify_control(token, "undo-secret", now=self.now[0])
        self.assertEqual(claims["kind"], "memory.undo")
        self.assertEqual(claims["mid"], self.memories[0].id)
        self.assertEqual(claims["ids"], [self.memories[0].id])
        self.assertEqual(claims["sub"], "alice")
        self.assertEqual(claims["tid"], "default")
        self.assertLessEqual(claims["exp"] - claims["iat"], UNDO_WINDOW_SECONDS)

    def test_another_subject_cannot_spend_the_token(self):
        deleted = self._deleted(self.memories[0])

        self._act_as("bob")
        with self.assertRaises(ApiError) as error:
            self.app.undo_memories({"undo_token": deleted["undo_token"]})

        self.assertEqual(error.exception.status, 403)
        self.assertEqual(error.exception.code, "subject_mismatch")
        row = self.app.repo.get_memory(self.memories[0].id, tenant_id=None)
        self.assertEqual(row.status, "tombstoned")

    def test_expired_token_is_refused(self):
        deleted = self._deleted(self.memories[0])
        self.now[0] += UNDO_WINDOW_SECONDS + 1

        with self.assertRaises(ApiError) as error:
            self.app.undo_memories({"undo_token": deleted["undo_token"]})

        self.assertEqual(error.exception.status, 410)
        self.assertEqual(error.exception.code, "expired")
        self.assertEqual(error.exception.extra["expired_ids"], [self.memories[0].id])
        row = self.app.repo.get_memory(self.memories[0].id, tenant_id=None)
        self.assertEqual(row.status, "tombstoned")

    def test_bad_token_is_refused(self):
        self._act_as("alice")
        with self.assertRaises(ApiError) as error:
            self.app.undo_memories({"undo_token": "not-a-signed-capability"})

        self.assertEqual(error.exception.status, 400)
        self.assertEqual(error.exception.code, "bad_token")

    def test_a_token_for_one_memory_cannot_undo_another(self):
        first = self._deleted(self.memories[0])
        self._deleted(self.memories[1])

        # Simulate the token reaching a row it was not issued for: the signed
        # capability still names only the first memory.
        other = self.app.repo.get_memory(self.memories[1].id, tenant_id=None)
        other.meta["undo_token"] = first["undo_token"]
        self.app.repo.save_memory(other)

        with self.assertRaises(ApiError) as error:
            self.app.undo_memories({"undo_token": first["undo_token"]})

        self.assertEqual(error.exception.status, 403)
        self.assertEqual(error.exception.code, "memory_mismatch")
        self.assertEqual(
            self.app.repo.get_memory(self.memories[1].id, tenant_id=None).status,
            "tombstoned",
        )


if __name__ == "__main__":
    unittest.main()


class GroundingContractTests(unittest.TestCase):
    """The attribution payload stays a contract, not a log dump (#291 A2)."""

    def setUp(self):
        self.app, _, self.conversation = make_app()

    def test_the_scorer_is_only_called_with_the_pairs_it_needs(self):
        from lares import service as service_module

        self.app.post_message(
            self.conversation["id"], {"text": "I prefer tea over coffee."}
        )
        seen = []
        real = service_module.ground_reply

        def spy(*args, **kwargs):
            seen.append((len(args), sorted(kwargs)))
            return real(*args, **kwargs)

        service_module.ground_reply = spy
        try:
            reply = self.app.post_message(
                self.conversation["id"], {"text": "Do I like tea?"}
            )
        finally:
            service_module.ground_reply = real
        self.assertTrue(seen)
        self.assertEqual(seen[0][0], 2, "ground_reply is called as (reply, allowed)")
        self.assertEqual(seen[0][1], [], "no judge is configured, so none is passed")
        self.assertEqual(reply["grounding"]["model"], "none")

    def test_the_scorer_never_sees_a_prompt_scoped_pair_it_should_not(self):
        from lares import service as service_module

        def candidate(memory_id, selected=True, branch_id="branch_1"):
            return {
                "memory_id": memory_id,
                "text": "You prefer tea over coffee.",
                "score": 0.9,
                "components": {"trust": 0.8},
                "matched_terms": ["tea"],
                "reason": "lexical",
                "selected": selected,
                "branch_id": branch_id,
            }

        good = candidate("mem_tea")
        outside_prompt = candidate("mem_elsewhere")
        other_branch = candidate("mem_branch", branch_id="branch_2")
        # ``ground_reply`` drops an unselected row by itself; the two rows above
        # are the ones only the service filter can stop, so they are the ones
        # the mutation in #295 F2 turns red.
        unselected = candidate("mem_unselected", selected=False)
        seen = []
        real = service_module.ground_reply

        def spy(*args, **kwargs):
            seen.append((len(args), [row.get("memory_id") for row in args[1]]))
            return real(*args, **kwargs)

        service_module.ground_reply = spy
        try:
            record = self.app._attribution(
                "I remember you prefer tea over coffee.",
                [good, outside_prompt, other_branch, unselected],
                {"mem_tea", "mem_branch", "mem_unselected"},
                "branch_1",
            )
        finally:
            service_module.ground_reply = real
        self.assertTrue(seen)
        self.assertEqual(seen[0][0], 2, "ground_reply is called as (reply, allowed)")
        self.assertEqual(seen[0][1], ["mem_tea"], "no outside or wrong-branch row")
        self.assertEqual(
            [citation["memory_id"] for citation in record["citations"]], ["mem_tea"]
        )

    def test_attribution_makes_no_model_call(self):
        gateway = CountingGateway()
        app, _, _ = make_app(gateway=gateway)
        candidate = {
            "memory_id": "mem_tea",
            "text": "You prefer tea over coffee.",
            "score": 0.9,
            "components": {"trust": 0.8},
            "matched_terms": ["tea"],
            "reason": "lexical",
            "selected": True,
            "branch_id": "branch_1",
        }
        record = app._attribution(
            "I remember you prefer tea over coffee.",
            [candidate],
            {"mem_tea"},
            "branch_1",
        )
        # Attribution is deterministic overlap; no judge means no model call.
        self.assertEqual(gateway.calls, 0)
        self.assertEqual(record["grounding"]["model"], "none")
        self.assertEqual(record["grounding"]["status"], "grounded")
        self.assertEqual(
            [citation["memory_id"] for citation in record["citations"]], ["mem_tea"]
        )

    def test_citations_and_grounding_are_not_persisted_in_message_meta(self):
        self.app.post_message(
            self.conversation["id"], {"text": "I prefer tea over coffee."}
        )
        reply = self.app.post_message(
            self.conversation["id"], {"text": "Do I like tea?"}
        )
        self.assertIn("citations", reply)
        self.assertIn("grounding", reply)
        serialized = json.dumps(self.app.list_messages(self.conversation["id"]))
        self.assertNotIn("citations", serialized)
        self.assertNotIn("grounding", serialized)

    def test_the_no_claims_decision_id_is_reproducible_from_the_reply(self):
        from lares.grounding import GROUNDING_POLICY, GROUNDING_POLICY_VERSION

        status, reply = self.app.dispatch(
            "POST",
            f"/v1/conversations/{self.conversation['id']}/messages",
            {"text": "I want to kill myself."},
        )
        self.assertEqual(status, 200)
        record = reply["grounding"]
        self.assertEqual(record["status"], "no_claims")
        input_hash = hashlib.sha256(reply["reply"].encode("utf-8")).hexdigest()
        expected = hashlib.sha256(
            json.dumps(
                {
                    "reply_hash": input_hash,
                    "candidates": [],
                    "policy": GROUNDING_POLICY,
                    "version": GROUNDING_POLICY_VERSION,
                },
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest()
        self.assertEqual(record["input_hash"], input_hash)
        self.assertEqual(record["decision_id"], expected)


class BulkPreviewTests(unittest.TestCase):
    """#358: preview a bulk patch/delete, sign a token, write nothing."""

    def setUp(self):
        self.app, self.character, self.conversation = make_app(
            token="bulk-token", auth_secret="bulk-secret"
        )
        self.headers = {"Authorization": "Bearer bulk-token"}
        self.ids = []
        for index in range(3):
            memory = new_memory(
                "preference",
                "relic %d" % index,
                importance=0.4,
                branch_id="main",
                meta={"character_id": self.character["id"]},
            )
            self.app.repo.save_memory(memory)
            self.ids.append(memory.id)

    def _preview(self, app=None, **body):
        return (app or self.app).dispatch(
            "POST", "/v1/memories/bulk/preview", body, self.headers
        )

    def _snapshot(self):
        return {
            memory_id: self.app.repo.get_memory(memory_id, tenant_id=None).to_dict()
            for memory_id in self.ids
        }

    def test_preview_returns_diffs_and_a_token_without_writing(self):
        before = self._snapshot()
        events = len(self.app.list_events())

        status, body = self._preview(
            operation="patch", ids=self.ids, patch={"pinned": True, "importance": 0.9}
        )

        self.assertEqual(status, 200)
        self.assertEqual(body["operation"], "patch")
        self.assertEqual(body["matched"], 3)
        self.assertFalse(body["truncated"])
        self.assertEqual(len(body["samples"]), 3)
        self.assertEqual(len(body["diffs"]), 3)
        self.assertTrue(all(diff["after"]["pinned"] for diff in body["diffs"]))
        self.assertEqual(body["patch"], {"importance": 0.9, "pinned": True})
        self.assertTrue(body["token"].startswith("c1."))
        self.assertGreater(body["expires_at"], 0)
        # Zero writes: not the rows, and not even an audit event.
        self.assertEqual(self._snapshot(), before)
        self.assertEqual(len(self.app.list_events()), events)

        claims = verify_control(body["token"], "bulk-secret")
        self.assertEqual(claims["op"], "patch")
        self.assertEqual(claims["ids"], self.ids)
        self.assertEqual(claims["tid"], "default")
        self.assertEqual(claims["sub"], "service")

    def test_preview_delete_points_at_the_tombstone_without_writing(self):
        before = self._snapshot()

        status, body = self._preview(operation="delete", ids=self.ids[:2])

        self.assertEqual(status, 200)
        self.assertEqual(
            [diff["after"]["status"] for diff in body["diffs"]],
            ["tombstoned", "tombstoned"],
        )
        self.assertEqual(self._snapshot(), before)

    def test_preview_skips_unknown_inactive_and_invisible_ids(self):
        inactive = self.app.repo.get_memory(self.ids[2], tenant_id=None)
        tombstone(inactive)
        self.app.repo.save_memory(inactive)
        foreign = new_memory(
            "preference", "foreign", branch_id="main", meta={"character_id": "lar_missing"}
        )
        self.app.repo.save_memory(foreign)

        status, body = self._preview(
            operation="delete",
            ids=[self.ids[0], "mem_missing", self.ids[2], foreign.id],
        )

        self.assertEqual(status, 200)
        self.assertEqual(body["matched"], 1)
        self.assertEqual(
            body["skipped"], ["mem_missing", self.ids[2], foreign.id]
        )

    def test_preview_rejects_an_unknown_patch_key(self):
        status, body = self._preview(
            operation="patch", ids=self.ids, patch={"text": "x", "secret": "y"}
        )
        self.assertEqual((status, body["error"]["code"]), (400, "invalid_request"))

    def test_preview_rejects_an_unknown_operation(self):
        status, body = self._preview(operation="rewrite", ids=self.ids)
        self.assertEqual(status, 400)
        self.assertEqual(body["error"]["code"], "bad_request")

    def test_preview_without_an_auth_secret_refuses_to_sign(self):
        unsigned, _, _ = make_app(token="bulk-token")
        status, body = self._preview(app=unsigned, operation="delete", ids=[])
        self.assertEqual((status, body["error"]["code"]), (503, "controls_unavailable"))

    def test_preview_caps_the_matched_set_and_says_it_truncated(self):
        with mock.patch.object(service, "BULK_MAX_MEMORIES", 2):
            status, body = self._preview(operation="delete", ids=self.ids)
        self.assertEqual((status, body["matched"], body["truncated"]), (200, 2, True))
        self.assertEqual(len(body["diffs"]), 2)


class ForgedProvenanceTests(unittest.TestCase):
    """A member session writes as itself, citing a turn that really happened."""

    def setUp(self):
        self.app = App()
        self.character = self.app.create_character({"name": "K"})
        self.conversation = self.app.create_conversation(
            {"character_id": self.character["id"], "user_id": "alice"}
        )
        self.app.post_message(self.conversation["id"], {"text": "hello"})
        self.real_turn = [
            message
            for message in self.app.list_messages(self.conversation["id"])
            if message["role"] == "user"
        ][0]["id"]
        self.tokens = []

    def tearDown(self):
        while self.tokens:
            reset_principal(self.tokens.pop())

    def _act_as(self, user, mode="session"):
        token = set_principal(
            {
                "sub": user,
                "roles": ["member"],
                "mode": mode,
                "tenant_id": "default",
            }
        )
        self.tokens.append(token)
        return token

    def _write(self, **body):
        return self.app.create_memory(self.character["id"], body)

    def test_a_member_cannot_attribute_a_write_to_another_user(self):
        self._act_as("alice")
        with self.assertRaises(ApiError) as context:
            self._write(kind="fact", text="planted", user_id="bob", source_turn_id=1)
        self.assertEqual(context.exception.status, 403)
        self.assertEqual(self.app.dsar_export("bob")["memories"], [])

    def test_an_int_turn_that_never_existed_is_rejected(self):
        self._act_as("alice")
        with self.assertRaises(ApiError) as context:
            self._write(kind="fact", text="x", user_id="alice", source_turn_id=987654321)
        self.assertEqual(context.exception.status, 400)
        self.assertIn("user turn", context.exception.message)

    def test_both_provenance_forms_resolve_to_the_same_user_turn(self):
        self._act_as("alice")
        numbered = self._write(
            kind="fact", text="numbered", user_id="alice", source_turn_id=1
        )
        keyed = self._write(
            kind="fact",
            text="keyed",
            user_id="alice",
            source_turn_id=f"{self.conversation['id']}:1",
        )
        for written in (numbered, keyed):
            self.assertEqual(written["memory"]["source_turn"], 1)
            self.assertEqual(written["memory"]["meta"]["user_id"], "alice")
            self.assertEqual(
                written["memory"]["meta"]["conversation_id"], self.conversation["id"]
            )
        self.assertEqual(
            numbered["memory"]["source_id"], keyed["memory"]["source_id"]
        )

    def test_a_non_owner_patch_is_a_not_found(self):
        self._act_as("alice")
        mine = self._write(
            kind="fact", text="my own fact", user_id="alice", source_turn_id=1
        )
        self._act_as("bob")
        with self.assertRaises(ApiError) as context:
            self.app.correct_memory(mine["memory"]["id"], {"text": "hijacked"})
        self.assertEqual(context.exception.status, 404)
        stored = self.app.repo.get_memory(
            mine["memory"]["id"], tenant_id="default"
        )
        self.assertEqual(stored.text, "my own fact")

    def test_an_oidc_member_is_a_person_not_a_service_principal(self):
        """``mode`` is the policy's set, not the word "session".

        ``lares/oidc.py`` mints ``mode="oidc"`` principals and
        ``lares/controls.py`` calls them persons, so a helper that keyed on
        ``"session"`` handed every OIDC member the operator path: it could name
        another subject, cite another subject's turn and PATCH another subject's
        relic. The three probes below are the P0 from #395 through that door.
        """

        bob_conversation = self.app.create_conversation(
            {"character_id": self.character["id"], "user_id": "bob"}
        )
        self.app.post_message(bob_conversation["id"], {"text": "bob's turn one"})
        self._act_as("alice", mode="oidc")

        with self.assertRaises(ApiError) as context:
            self._write(kind="fact", text="planted", user_id="bob", source_turn_id=1)
        self.assertEqual(context.exception.status, 403)
        self.assertEqual(self.app.dsar_export("bob")["memories"], [])

        # A second OIDC member with no conversation of its own: citing bob's
        # turn must be refused, not resolved into bob's provenance. Alice cannot
        # make this probe because she has a turn 1 of her own, which is the
        # legitimate case the next test pins.
        self._act_as("dave", mode="oidc")
        with self.assertRaises(ApiError) as context:
            self._write(kind="fact", text="stolen", source_turn_id=1)
        self.assertEqual(context.exception.status, 403)
        self.assertIn("another user", context.exception.message)
        self.assertEqual(self.app.dsar_export("bob")["memories"], [])

        self._act_as("service", mode="static")
        bob_memory = self.app.create_memory(
            self.character["id"],
            {"kind": "fact", "text": "bob's fact", "source_turn_id": 1, "user_id": "bob"},
        )
        self._act_as("alice", mode="oidc")
        with self.assertRaises(ApiError) as context:
            self.app.correct_memory(bob_memory["memory"]["id"], {"text": "hijacked"})
        self.assertEqual(context.exception.status, 404)
        stored = self.app.repo.get_memory(
            bob_memory["memory"]["id"], tenant_id="default"
        )
        self.assertEqual(stored.text, "bob's fact")
        self.assertEqual(self.app.dsar_export("alice")["memories"], [])

    def test_a_subject_without_a_mode_is_still_narrowed_to_itself(self):
        """One classifier, not two.

        ``pattern_owner`` already treats ``{"sub": "alice", "roles": ["member"]}``
        as a person: it refuses to let alice own rules for bob, and
        ``create_conversation(user_id="bob")`` under that principal is a 403. A
        helper that read the missing ``mode`` as "service" would call the same
        principal an operator, which is a second classifier disagreeing with the
        documented one - the defect class of the OIDC hole.
        """

        bob_conversation = self.app.create_conversation(
            {"character_id": self.character["id"], "user_id": "bob"}
        )
        self.app.post_message(bob_conversation["id"], {"text": "bob's turn one"})
        token = set_principal({"sub": "alice", "roles": ["member"]})
        self.tokens.append(token)

        with self.assertRaises(ApiError) as context:
            self.app.create_conversation(
                {"character_id": self.character["id"], "user_id": "bob"}
            )
        self.assertEqual(context.exception.status, 403)
        with self.assertRaises(ApiError) as context:
            self._write(kind="fact", text="planted", user_id="bob", source_turn_id=1)
        self.assertEqual(context.exception.status, 403)
        self.assertEqual(self.app.dsar_export("bob")["memories"], [])

    def test_a_principal_without_a_subject_cannot_write(self):
        """Unknown attribution is refused, not promoted to a service account."""

        token = set_principal(
            {"sub": "", "roles": ["member"], "mode": "oidc", "tenant_id": "default"}
        )
        self.tokens.append(token)
        with self.assertRaises(ApiError) as context:
            self._write(kind="fact", text="nobody", source_turn_id=1)
        self.assertEqual(context.exception.status, 403)
        self.assertIn("subject", context.exception.message)

    def test_an_int_write_without_a_user_id_belongs_to_the_caller(self):
        self._act_as("alice")
        written = self._write(kind="fact", text="mine", source_turn_id=1)
        meta = written["memory"]["meta"]
        self.assertEqual(meta["user_id"], "alice")
        self.assertEqual(meta["conversation_id"], self.conversation["id"])
        self.assertEqual(written["memory"]["source_id"], self.real_turn)
        self.assertEqual(len(self.app.dsar_export("alice")["memories"]), 1)

    def test_a_member_cannot_cite_a_turn_of_another_users_conversation(self):
        bob_conversation = self.app.create_conversation(
            {"character_id": self.character["id"], "user_id": "bob"}
        )
        self.app.post_message(bob_conversation["id"], {"text": "bob's turn one"})
        self._act_as("carol")
        with self.assertRaises(ApiError) as context:
            self._write(kind="fact", text="stolen", source_turn_id=1)
        self.assertEqual(context.exception.status, 403)
        self.assertIn("another user", context.exception.message)
        self.assertEqual(self.app.dsar_export("bob")["memories"], [])
        self.assertEqual(self.app.dsar_export("carol")["memories"], [])

    def test_two_users_who_each_have_a_turn_one_cite_their_own(self):
        bob_conversation = self.app.create_conversation(
            {"character_id": self.character["id"], "user_id": "bob"}
        )
        self.app.post_message(bob_conversation["id"], {"text": "bob's turn one"})
        self._act_as("alice")
        alice_write = self._write(kind="fact", text="alice's", source_turn_id=1)
        self._act_as("bob")
        bob_write = self._write(kind="fact", text="bob's", source_turn_id=1)
        self.assertEqual(
            alice_write["memory"]["meta"]["conversation_id"], self.conversation["id"]
        )
        self.assertEqual(
            bob_write["memory"]["meta"]["conversation_id"], bob_conversation["id"]
        )
        self.assertEqual(len(self.app.dsar_export("alice")["memories"]), 1)
        self.assertEqual(len(self.app.dsar_export("bob")["memories"]), 1)

    def test_an_opaque_source_id_is_a_label_and_not_a_key(self):
        """``docs/API.md`` publishes ``msg_1`` for a real turn 1.

        ``source_id`` is the caller's label for the message (#50). It selects a
        message when it names one, and otherwise the resolved turn stands and the
        label is stored as sent. Refusing an opaque label broke the documented
        request and the plugin e2e without closing anything: the forgery was the
        user, the conversation and the turn.
        """

        self._act_as("alice")
        real = self.app.repo.list_messages(self.conversation["id"])[0]["id"]
        written = self._write(
            kind="fact", text="x", source_turn_id=1, source_id="msg_1"
        )
        # Accepted, and the stored provenance is the message the label pointed
        # at, not the label: a provenance row that carries a made-up id is the
        # forgery this slice closes, wearing the caller's own choice.
        self.assertEqual(written["memory"]["source_id"], real)
        stored_turn = self.app.repo.get_memory(
            written["memory"]["id"], tenant_id="default"
        ).source_turn
        self.assertEqual(stored_turn, 1)
        stored = self.app.repo.get_memory(
            written["memory"]["id"], tenant_id="default"
        )
        self.assertEqual(stored.meta["conversation_id"], self.conversation["id"])

    def test_a_source_id_that_names_the_turn_pins_that_message(self):
        self._act_as("alice")
        real = self._write(kind="fact", text="y", source_turn_id=1)
        pinned = self._write(
            kind="fact",
            text="z",
            source_turn_id=1,
            source_id=real["memory"]["source_id"],
        )
        self.assertEqual(pinned["memory"]["source_id"], real["memory"]["source_id"])

    def test_a_service_principal_still_writes_for_a_user(self):
        bob_conversation = self.app.create_conversation(
            {"character_id": self.character["id"], "user_id": "bob"}
        )
        self.app.post_message(bob_conversation["id"], {"text": "bob's turn one"})
        self.tokens.append(
            set_principal({"sub": "service", "mode": "static", "roles": ["admin"]})
        )
        written = self._write(
            kind="fact", text="on behalf", user_id="bob", source_turn_id=1
        )
        self.assertEqual(written["memory"]["meta"]["user_id"], "bob")
        self.assertEqual(
            written["memory"]["meta"]["conversation_id"], bob_conversation["id"]
        )
        # The same operator naming one user while citing another user's turn is
        # a mismatch, not a preference: store either one and the other is forged.
        with self.assertRaises(ApiError) as context:
            self._write(
                kind="fact", text="mismatch", user_id="carol", source_turn_id=1
            )
        self.assertEqual(context.exception.status, 400)
        self.assertIn("another user", context.exception.message)
