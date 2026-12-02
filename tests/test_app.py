import json
import unittest

from lares.app import ApiError, App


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
        # The reply is the delivered transcript: the user already has it and
        # DSAR erase is what removes it. What a snapshot may never serve again
        # is the memory body -- neither through the candidates nor through the
        # citation copy frozen into the assistant message's meta.
        citation = [
            item for item in after["citations"] if item["memory_id"] == memory_id
        ][0]
        self.assertIsNone(citation["text"])
        self.assertFalse(citation["text_truncated"])
        self.assertNotIn(marker, json.dumps(after["candidates"]))
        self.assertNotIn(marker, json.dumps(after["citations"]))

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


if __name__ == "__main__":
    unittest.main()
