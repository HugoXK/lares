"""#22 P19a: scope resolution, the cross-character boundary, and DSAR coverage.

The slice under test is deliberately the one the card claims: every relic has
one scope plus a scope id, retrieval resolves conversation -> character ->
user_profile -> world with a weight per scope, a scope conflict is surfaced
instead of merged, one character never retrieves another character's private
fact while the same user's profile fact is shared, and export/erase cover every
scope.
"""

import json
import sqlite3
import sys
import unittest
from pathlib import Path

from lares.app import App
from lares.memory import (
    SCOPE_ORDER,
    SCOPE_WEIGHTS,
    SCOPES,
    memory_scope,
    memory_scope_id,
    new_memory,
    rank_candidates,
    scope_conflicts,
)
from lares.migrations import SqliteMigrationConnection, _sqlite_up_v17
from lares.validation import MAX_USER_ID

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "sdks" / "python"))


def persona_card():
    return {
        "name": "Aurelia",
        "description": "A quiet archivist.",
        "personality": "Warm.",
        "system_prompt": "You are Aurelia. Never invent a memory.",
        "greeting": "You're back.",
        "canon": ["Aurelia keeps the household ledger."],
    }


def scoped(scope, text, *, scope_id, **kwargs):
    meta = {"scope": scope, "scope_id": scope_id}
    meta.update(kwargs.pop("meta", {}))
    return new_memory("fact", text, meta=meta, **kwargs)


class ScopeResolutionTests(unittest.TestCase):
    def test_the_four_scopes_and_the_default_weights(self):
        self.assertEqual(SCOPES, ("user_profile", "character", "conversation", "world"))
        self.assertEqual(
            SCOPE_ORDER, ("conversation", "character", "user_profile", "world")
        )
        weights = [SCOPE_WEIGHTS[scope] for scope in SCOPE_ORDER]
        self.assertEqual(weights, sorted(weights, reverse=True))

    def test_scope_and_scope_id_resolve_from_the_meta(self):
        memory = scoped("conversation", "we talked about the gallery", scope_id="conv-1")
        self.assertEqual(memory_scope(memory), "conversation")
        self.assertEqual(memory_scope_id(memory), "conv-1")
        profile = scoped("user_profile", "the keeper lives in Berlin", scope_id="user-1")
        self.assertEqual(memory_scope(profile), "user_profile")
        self.assertEqual(memory_scope_id(profile), "user-1")

    def test_resolution_order_is_visible_in_the_ranking(self):
        now = 1_700_000_000.0
        text = "the keeper likes tea"
        pool = [
            scoped("world", text, scope_id="world", created_at=now),
            scoped("user_profile", text, scope_id="user-1", created_at=now),
            scoped("character", text, scope_id="char-1", created_at=now),
            scoped("conversation", text, scope_id="conv-1", created_at=now),
        ]
        rows = rank_candidates(pool, "tea", now, k=4)
        order = [row["scope"] for row in rows]
        self.assertEqual(order, list(SCOPE_ORDER))
        for row in rows:
            self.assertEqual(
                row["components"]["scope_weight"], SCOPE_WEIGHTS[row["scope"]]
            )
            self.assertAlmostEqual(
                row["components"]["rank_score"],
                row["components"]["score"] * row["components"]["scope_weight"]
                * row["components"]["trust_weight"],
                places=5,
            )

    def test_a_relic_is_deduped_by_id_across_scopes(self):
        now = 1_700_000_000.0
        memory = scoped(
            "character", "the keeper likes tea", scope_id="char-1", created_at=now
        )
        rows = rank_candidates([memory, memory], "tea", now, k=4)
        self.assertEqual([row["memory_id"] for row in rows].count(memory.id), 1)

    def test_a_conflict_between_scopes_is_a_note_not_a_merge(self):
        profile = scoped(
            "user_profile", "the keeper lives in Berlin", scope_id="user-1"
        )
        character = scoped(
            "character", "the keeper lives in Paris", scope_id="char-1"
        )
        notes = scope_conflicts([profile, character])
        self.assertIn(profile.id, notes)
        self.assertEqual(
            set(notes[profile.id]["scopes"]), {"user_profile", "character"}
        )
        self.assertEqual(notes[profile.id]["overlap"], 0.5)
        # Both rows stay: the conflict is reported, nothing is rewritten.
        self.assertNotEqual(profile.text, character.text)

    def test_the_retrieval_payload_carries_the_conflict_note(self):
        now = 1_700_000_000.0
        profile = scoped(
            "user_profile",
            "the keeper lives in Berlin",
            scope_id="user-1",
            created_at=now,
        )
        character = scoped(
            "character",
            "the keeper lives in Paris",
            scope_id="char-1",
            created_at=now,
        )
        payload = rank_candidates([profile, character], "where do I live", now, k=2)
        by_id = {row["memory_id"]: row for row in payload}
        self.assertIsNotNone(by_id[profile.id]["scope_conflict"])
        self.assertEqual(by_id[profile.id]["scope_id"], "user-1")
        self.assertEqual(by_id[profile.id]["scope"], "user_profile")


class CrossCharacterTests(unittest.TestCase):
    def setUp(self):
        self.app = App()
        self.character_a = self.app.create_character(persona_card())
        self.character_b = self.app.create_character(
            dict(persona_card(), name="Bram")
        )
        self.user_id = "keeper-1"
        self.now = 1_700_000_000.0

    def save(self, character_id, scope, text, **kwargs):
        memory = scoped(
            scope, text, scope_id=character_id, created_at=self.now, **kwargs
        )
        memory.meta["character_id"] = character_id
        memory.meta["user_id"] = self.user_id
        memory.branch_id = "main"
        self.app.repo.save_memory(memory)
        return memory

    def test_a_private_character_fact_does_not_surface_for_another_character(self):
        private = self.save(
            self.character_a["id"], "character", "the keeper keeps a diary under the bed"
        )
        used = self.app._retrieve_memories(
            self.character_b["id"],
            "main",
            "diary under the bed",
            self.now,
            user_id=self.user_id,
            record=False,
        )
        self.assertNotIn(private.id, [memory.id for memory in used])

    def test_a_relic_written_from_a_conversation_turn_is_character_knowledge(self):
        conversation = self.app.create_conversation(
            {"character_id": self.character_a["id"]}
        )
        self.app.post_message(
            conversation["id"], {"text": "I prefer tea over coffee."}
        )
        written = self.app.create_memory(
            self.character_a["id"],
            {
                "kind": "fact",
                "text": "I prefer tea over coffee.",
                "source_turn_id": "{}:1".format(conversation["id"]),
            },
        )
        memory_id = written["memory"]["id"]
        stored = self.app.repo.get_memory(memory_id)
        # Provenance names the source turn; it does not declare a boundary.
        self.assertEqual(stored.meta.get("conversation_id"), conversation["id"])
        self.assertEqual(memory_scope(stored), "character")
        # ...so the relic is not pinned to the conversation it was learned in.
        later = self.app.post_message(
            conversation["id"], {"text": "what do I drink?"}
        )
        self.assertIn(
            memory_id, [memory["id"] for memory in later["memories_used"]]
        )

    def test_a_conversation_fact_stays_in_its_own_conversation(self):
        conversation_a = self.app.create_conversation(
            {"character_id": self.character_a["id"]}
        )
        conversation_b = self.app.create_conversation(
            {"character_id": self.character_a["id"]}
        )
        secret = scoped(
            "conversation",
            "the vault code is 4321",
            scope_id=conversation_a["id"],
            created_at=self.now,
        )
        # The store checks the column against ``meta``; the declaration has to
        # reach both or ``save_memory`` refuses the row as drift.
        secret.scope = "conversation"
        secret.scope_id = conversation_a["id"]
        secret.meta["character_id"] = self.character_a["id"]
        secret.meta["user_id"] = self.user_id
        secret.branch_id = "main"
        self.app.repo.save_memory(secret)

        elsewhere = self.app.post_message(conversation_b["id"], {"text": "the vault code"})
        self.assertNotIn(secret.id, [memory["id"] for memory in elsewhere["memories_used"]])

        here = self.app.post_message(conversation_a["id"], {"text": "the vault code"})
        self.assertIn(secret.id, [memory["id"] for memory in here["memories_used"]])

    def test_the_same_users_profile_fact_does_surface_for_another_character(self):
        profile = self.save(
            self.character_a["id"], "user_profile", "the keeper lives in Lisbon"
        )
        used = self.app._retrieve_memories(
            self.character_b["id"],
            "main",
            "Lisbon",
            self.now,
            user_id=self.user_id,
            record=False,
        )
        self.assertIn(profile.id, [memory.id for memory in used])

    def test_the_world_scope_is_shared_between_characters(self):
        world = self.save(
            self.character_a["id"], "world", "the harbour festival is in June"
        )
        used = self.app._retrieve_memories(
            self.character_b["id"],
            "main",
            "harbour festival June",
            self.now,
            user_id=self.user_id,
            record=False,
        )
        self.assertIn(world.id, [memory.id for memory in used])

    def test_a_relic_of_another_user_is_not_shared(self):
        profile = self.save(
            self.character_a["id"], "user_profile", "the keeper lives in Lisbon"
        )
        used = self.app._retrieve_memories(
            self.character_b["id"],
            "main",
            "Lisbon",
            self.now,
            user_id="somebody-else",
            record=False,
        )
        self.assertNotIn(profile.id, [memory.id for memory in used])


class DsarScopeTests(unittest.TestCase):
    def setUp(self):
        self.app = App()
        self.character = self.app.create_character(persona_card())
        self.user_id = "keeper-dsar"
        self.now = 1_700_000_000.0
        self.memories = {}
        for scope in SCOPES:
            memory = scoped(
                scope,
                f"a {scope} fact that belongs to the keeper",
                scope_id=f"{scope}-1",
                created_at=self.now,
            )
            memory.meta["character_id"] = self.character["id"]
            memory.meta["user_id"] = self.user_id
            self.app.repo.save_memory(memory)
            self.memories[scope] = memory

    def test_export_labels_every_scope(self):
        exported = self.app.dsar_export(self.user_id)
        rows = exported["memories"]
        self.assertEqual({row["scope"] for row in rows}, set(SCOPES))
        for row in rows:
            self.assertIn("scope_id", row)
            self.assertIsNotNone(row["scope_id"])

    def test_erase_removes_every_scope(self):
        erased = self.app.dsar_erase(self.user_id)
        self.assertGreaterEqual(erased["erased"]["memories"], 4)
        remaining = self.app.repo.list_memories(include_all=True)
        self.assertEqual(remaining, [])


class RetrieveSpecTests(unittest.TestCase):
    """The shared-scope read has to be declared, not just implemented.

    `/v1/retrieve` reads `user_id` to reach the sharing rule (#22), and
    `RetrieveRequest` sets `additionalProperties: false`, so an undeclared
    field is a field no generated client can send. The spec, the generated
    model and the route are one surface: this asserts all three together.
    """

    def setUp(self):
        self.spec = json.loads((REPO_ROOT / "lares" / "openapi.json").read_text("utf-8"))

    def test_retrieve_request_declares_the_shared_scope_user(self):
        schema = self.spec["components"]["schemas"]["RetrieveRequest"]
        self.assertFalse(schema["additionalProperties"])
        field = schema["properties"]["user_id"]
        self.assertEqual(field["type"], "string")
        self.assertEqual(field["maxLength"], MAX_USER_ID)
        self.assertNotIn("user_id", schema["required"])

    def test_the_generated_sdk_model_has_the_field(self):
        from lares_sdk import RetrieveRequest

        request = RetrieveRequest.from_dict(
            {"character_id": "aurelia", "query": "Lisbon", "user_id": "keeper-1"}
        )
        self.assertEqual(request.user_id, "keeper-1")
        self.assertIsNone(
            RetrieveRequest.from_dict({"character_id": "aurelia", "query": "x"}).user_id
        )

    def test_the_route_honours_the_declared_field(self):
        app = App()
        character = app.create_character(persona_card())
        other = app.create_character(dict(persona_card(), name="Bram"))
        profile = scoped(
            "user_profile",
            "the keeper lives in Lisbon",
            scope_id="keeper-1",
            created_at=1_700_000_000.0,
        )
        # Written while talking to `other`: the fact belongs to the user, not to
        # that character, which is exactly what `user_id` on the route unlocks.
        profile.meta["character_id"] = other["id"]
        profile.meta["user_id"] = "keeper-1"
        app.repo.save_memory(profile)
        with_profile = app.retrieve(
            {
                "character_id": character["id"],
                "query": "Lisbon",
                "user_id": "keeper-1",
            }
        )
        self.assertIn(profile.id, [item["id"] for item in with_profile["items"]])
        without = app.retrieve({"character_id": character["id"], "query": "Lisbon"})
        self.assertNotIn(profile.id, [item["id"] for item in without["items"]])


class ScopeBackfillTests(unittest.TestCase):
    """#372: the v17 backfill must not invent a privacy scope from provenance."""

    def test_a_provenance_conversation_id_is_not_backfilled_as_scope(self):
        connection = sqlite3.connect(":memory:")
        connection.row_factory = sqlite3.Row
        connection.execute(
            "CREATE TABLE memories ("
            " id TEXT PRIMARY KEY, character_id TEXT, user_id TEXT,"
            " meta TEXT NOT NULL)"
        )
        connection.execute("CREATE TABLE memory_embeddings (memory_id TEXT)")
        rows = (
            ("legacy-provenance", "char-1", '{"conversation_id": "conv-1"}'),
            (
                "legacy-declared",
                "char-1",
                '{"scope": "conversation", "scope_id": "conv-2"}',
            ),
        )
        for memory_id, character_id, meta in rows:
            connection.execute(
                "INSERT INTO memories (id, character_id, meta) VALUES (?, ?, ?)",
                (memory_id, character_id, meta),
            )
        _sqlite_up_v17(
            SqliteMigrationConnection(
                lambda sql: connection.execute(sql), connection.executescript
            )
        )
        provenance = connection.execute(
            "SELECT scope, scope_id FROM memories WHERE id = 'legacy-provenance'"
        ).fetchone()
        # A fact learned in a conversation stays character knowledge.
        self.assertEqual(provenance["scope"], "character")
        self.assertEqual(provenance["scope_id"], "char-1")
        declared = connection.execute(
            "SELECT scope, scope_id FROM memories WHERE id = 'legacy-declared'"
        ).fetchone()
        # An explicit declaration keeps its scope and owner.
        self.assertEqual(declared["scope"], "conversation")
        self.assertEqual(declared["scope_id"], "conv-2")


if __name__ == "__main__":
    unittest.main()
