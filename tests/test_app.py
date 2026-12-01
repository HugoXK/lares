import hashlib
import unittest

from lares.app import ApiError, App
from lares.controls import UNDO_WINDOW_SECONDS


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
        trace = self.app.repo.get_turn_trace(key)
        self.assertEqual(snapshot["prompt_hash"], trace["prompt_hash"])
        self.assertEqual(snapshot["trace_id"], trace["trace_id"])
        self.assertTrue(snapshot["reply"])
        self.assertEqual(snapshot["grounding"]["status"], "grounded")
        self.assertEqual(
            snapshot["citations"][0]["memory_id"], candidate["memory_id"]
        )

    def test_reply_carries_citations_and_grounding(self):
        self.app.post_message(
            self.conversation["id"], {"text": "I prefer tea over coffee."}
        )
        result = self.app.post_message(
            self.conversation["id"], {"text": "Do I like tea?"}
        )
        self.assertEqual(result["grounding"]["status"], "grounded")
        self.assertEqual(result["grounding"]["claims"], 1)
        self.assertEqual(result["grounding"]["supported"], 1)
        self.assertEqual(len(result["citations"]), 1)
        citation = result["citations"][0]
        used_ids = {memory["id"] for memory in result["memories_used"]}
        self.assertIn(citation["memory_id"], used_ids)
        self.assertEqual(citation["components"]["trust"], 0.8)
        sentence = result["grounding"]["sentences"][1]
        self.assertTrue(sentence["supported"])
        self.assertEqual(
            sentence["citations"][0]["memory_id"], citation["memory_id"]
        )

        assistant = self.app.list_messages(self.conversation["id"])[-1]
        self.assertEqual(
            assistant["meta"]["citations"][0]["memory_id"],
            citation["memory_id"],
        )
        self.assertEqual(
            assistant["meta"]["grounding"]["status"], "grounded"
        )

    def test_unsupported_reply_is_flagged_and_cites_nothing(self):
        result = self.app.post_message(
            self.conversation["id"],
            {"text": "Tell me about the weather in Reykjavik."},
        )
        self.assertEqual(result["citations"], [])
        self.assertIn(
            result["grounding"]["status"], {"no_claims", "unsupported"}
        )
        self.assertTrue(
            all(item["supported"] is not True
                for item in result["grounding"]["sentences"])
        )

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
            # Multi-tenant setup needs an operator-equivalent static token;
            # anonymous issuance is limited to the default tenant (#19).
            headers = {"Authorization": f"Bearer {app.token}"}
        status, payload = app.dispatch(
            "POST",
            "/v1/auth/session",
            {"user_id": user_id, "tenant_id": tenant_id, "roles": list(roles)},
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
        app = App(auth_secret="secret")
        status, payload = app.dispatch(
            "POST",
            "/v1/auth/session",
            {"user_id": "m", "roles": ["admin"]},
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
        self.assertIn("/v1/inbox/{itemId}/convert", spec["paths"])


class MemoryControlsTests(unittest.TestCase):
    """Bulk edit, forget-topic, undo, scopes, and do-not-remember (#20)."""

    def setUp(self):
        self.app, self.character, self.conversation = make_app()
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

    def test_scope_is_derived_and_exposed(self):
        memories = self._memories()
        self.assertEqual(len(memories), 3)
        for memory in memories:
            self.assertEqual(memory["scope"], "character")
            self.assertEqual(memory["scope_id"], self.character["id"])
        preview = self.app.preview_bulk_memories(
            {
                "operation": "delete",
                "selector": {
                    "scope": "character",
                    "scope_id": self.character["id"],
                    "status": "active",
                },
            }
        )
        self.assertEqual(preview["matched"], 3)
        other = self.app.preview_bulk_memories(
            {
                "operation": "delete",
                "selector": {
                    "scope": "character",
                    "scope_id": "lar_someone_else",
                },
            }
        )
        self.assertEqual(other["matched"], 0)

    def test_bulk_patch_preview_and_apply(self):
        preview = self.app.preview_bulk_memories(
            {
                "operation": "patch",
                "selector": {
                    "character_id": self.character["id"],
                    "scope": "character",
                    "text_contains": "tea",
                },
                "patch": {"importance": 0.95, "pinned": True},
            }
        )
        self.assertEqual(preview["matched"], 1)
        self.assertTrue(preview["confirmation_token"])
        self.assertEqual(preview["diffs"][0]["after"]["importance"], 0.95)
        self.assertTrue(preview["diffs"][0]["after"]["pinned"])

        applied = self.app.bulk_memories(
            {
                "operation": "patch",
                "selector": {
                    "character_id": self.character["id"],
                    "scope": "character",
                    "text_contains": "tea",
                },
                "patch": {"importance": 0.95, "pinned": True},
                "confirmation_token": preview["confirmation_token"],
            }
        )
        self.assertEqual(applied["applied"], 1)
        tea = next(m for m in self._memories() if "tea" in m["text"])
        self.assertEqual(tea["importance"], 0.95)
        self.assertTrue(tea["meta"]["pinned"])
        self.assertEqual(tea["meta"]["revision"], 1)

        # The same token against the changed row is a per-id conflict, not a
        # second write.
        again = self.app.bulk_memories(
            {
                "operation": "patch",
                "selector": {
                    "character_id": self.character["id"],
                    "scope": "character",
                    "text_contains": "tea",
                },
                "patch": {"importance": 0.95, "pinned": True},
                "confirmation_token": preview["confirmation_token"],
            }
        )
        self.assertEqual(again["conflict"], 1)
        self.assertEqual(again["applied"], 0)

    def test_bulk_preview_reports_missing_ids(self):
        preview = self.app.preview_bulk_memories(
            {"operation": "delete", "ids": ["mem_missing"]}
        )
        self.assertEqual(preview["matched"], 0)
        self.assertEqual(preview["missing_ids"], ["mem_missing"])

    def test_bulk_delete_and_undo_restores_exact_state(self):
        before = {memory["id"]: memory for memory in self._memories()}
        preview = self.app.preview_bulk_memories(
            {"operation": "delete", "ids": sorted(before)}
        )
        self.assertEqual(preview["matched"], 3)
        applied = self.app.bulk_memories(
            {
                "operation": "delete",
                "ids": sorted(before),
                "confirmation_token": preview["confirmation_token"],
            }
        )
        self.assertEqual(applied["applied"], 3)
        self.assertTrue(applied["undo_token"])
        self.assertEqual(self._memories(), [])
        tombstoned = self.app.repo.list_memories(include_all=True)
        self.assertTrue(all(row.status == "tombstoned" for row in tombstoned))
        self.assertTrue(
            all(row.meta.get("undo_token") == applied["undo_token"] for row in tombstoned)
        )

        undone = self.app.undo_memories({"undo_token": applied["undo_token"]})
        self.assertEqual(undone["restored"], 3)
        self.assertEqual(undone["expired"], 0)
        self.assertTrue(undone["decision_id"])
        undo_event = next(
            event
            for event in self.app.repo.list_events(owner_id="keeper")
            if event["type"] == "memory.undo"
        )
        self.assertEqual(undo_event["payload"]["decision_id"], undone["decision_id"])
        self.assertEqual(undo_event["payload"]["policy"], "tombstone-undo")
        after = {memory["id"]: memory for memory in self._memories()}
        self.assertEqual(after, before)

        with self.assertRaises(ApiError) as error:
            self.app.undo_memories({"undo_token": applied["undo_token"]})
        self.assertEqual(error.exception.status, 410)
        self.assertEqual(error.exception.code, "undo_expired")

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
        self.assertEqual(error.exception.code, "undo_expired")
        self.assertEqual(error.exception.extra["expired_ids"], [memory["id"]])
        self.assertTrue(error.exception.extra["decision_id"])
        events = app.repo.list_events(owner_id="keeper")
        self.assertIn("memory.undo_failed", [event["type"] for event in events])

    def test_dsar_erase_invalidates_undo_and_patterns(self):
        memory = self._memories()[0]
        deleted = self.app.delete_memory(memory["id"])
        self.app.create_do_not_remember({"pattern": "salary"})
        erased = self.app.dsar_erase("keeper")
        self.assertGreaterEqual(erased["erased"]["patterns"], 1)
        with self.assertRaises(ApiError) as error:
            self.app.undo_memories({"undo_token": deleted["undo_token"]})
        self.assertEqual(error.exception.code, "undo_expired")
        self.assertEqual(self.app.list_do_not_remember()["patterns"], [])

    def test_hard_delete_is_explicit_and_has_no_undo(self):
        memory = self._memories()[0]
        preview = self.app.preview_bulk_memories(
            {"operation": "delete", "ids": [memory["id"]], "hard": True}
        )
        self.assertTrue(preview["hard"])
        applied = self.app.bulk_memories(
            {
                "operation": "delete",
                "ids": [memory["id"]],
                "hard": True,
                "confirmation_token": preview["confirmation_token"],
            }
        )
        self.assertEqual(applied["applied"], 1)
        self.assertNotIn("undo_token", applied)
        self.assertIsNone(self.app.repo.get_memory(memory["id"]))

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


if __name__ == "__main__":
    unittest.main()
