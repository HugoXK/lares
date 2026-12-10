"""#22 P19a: scopes resolve in a fixed order, and one scope cannot leak into another.

The properties pinned here:

* the four scopes and their weights are a product decision, resolved in one
  order, so two replicas rank the same store identically;
* the order is visible in the ranking - a conversation fact outranks a character
  fact that outranks a profile fact that outranks world knowledge at equal
  relevance;
* a relic is visible to exactly the reader its scope names: a conversation's
  secret does not surface in another conversation, another character's private
  fact does not surface at all, a profile fact follows its person, and world
  knowledge is shared. An unnamed id means "unknown", never "all".
"""

import os
import unittest
from unittest import mock

from lares.memory import (
    SCOPE_ORDER,
    SCOPE_WEIGHTS,
    SCOPE_WEIGHTS_ENV,
    SCOPES,
    Memory,
    admit_write,
    filter_visible,
    memory_scope,
    new_memory,
    rank_candidates,
    resolve_scopes,
    retrieve_with_candidates,
    visible_in_scope,
)
from lares.service import App

NOW = 1_700_000_000.0
KEEPER = "keeper-1"


def scoped(scope, text, *, scope_id=None, character_id="aurelia", **kwargs):
    meta = dict(kwargs.pop("meta", {}), scope=scope)
    if scope_id is not None:
        meta["scope_id"] = scope_id
    meta["character_id"] = character_id
    meta.setdefault("user_id", KEEPER)
    return new_memory(
        "fact", text, created_at=kwargs.pop("created_at", NOW), meta=meta, **kwargs
    )


class ScopeOrderTests(unittest.TestCase):
    def test_the_four_scopes_and_their_default_weights(self):
        self.assertEqual(set(SCOPE_ORDER), set(SCOPES))
        self.assertEqual(len(SCOPE_ORDER), 4)
        scores = [SCOPE_WEIGHTS[scope] for scope in SCOPE_ORDER]
        self.assertEqual(scores, sorted(scores, reverse=True))
        self.assertEqual(SCOPE_WEIGHTS["conversation"], 1.0)

    def test_resolution_puts_requested_scopes_into_one_order(self):
        self.assertEqual(
            resolve_scopes(["world", "conversation"]),
            ("conversation", "world"),
        )
        self.assertEqual(
            resolve_scopes(["character", "conversation", "character"]),
            ("conversation", "character"),
        )
        self.assertEqual(resolve_scopes([]), ())
        self.assertEqual(resolve_scopes(["character"]), ("character",))

    def test_an_unknown_scope_is_a_caller_bug(self):
        with self.assertRaises(ValueError) as caught:
            resolve_scopes(["conversatoin"])
        self.assertIn("unknown_scope:conversatoin", str(caught.exception))

    def test_the_order_is_visible_in_the_ranking(self):
        relics = [
            scoped("world", "the harbour festival is in June"),
            scoped("user_profile", "the harbour festival is in June"),
            scoped("character", "the harbour festival is in June"),
            scoped("conversation", "the harbour festival is in June",
                   scope_id="conv-1"),
        ]
        rows = rank_candidates(relics, "harbour festival June", NOW, k=4)
        self.assertEqual(
            [row["scope"] for row in rows],
            ["conversation", "character", "user_profile", "world"],
        )
        self.assertEqual(
            [row["scope_weight"] for row in rows],
            [SCOPE_WEIGHTS[scope] for scope in SCOPE_ORDER],
        )
        # The weights only re-order: the recorded score is still the
        # unscaled one, so a citation cannot be read as two different numbers.
        self.assertEqual(rows[0]["score"], rows[0]["components"]["score"])

    def test_the_order_holds_for_the_meta_the_service_writes(self):
        # Production relics carry no ``meta["scope"]``: the scope is derived from
        # ``conversation_id`` / ``world`` (memory_scope), so a tie-break that
        # reads the meta key sees None for every row and is a no-op.
        def written(conversation_id=None):
            meta = {"character_id": "char-1", "user_id": "u1", "source": "chat"}
            if conversation_id is not None:
                meta["conversation_id"] = conversation_id
            return Memory(
                id="m_conv" if conversation_id else "m_char",
                kind="fact",
                text="the harbour festival is in June",
                created_at=NOW,
                meta=meta,
            )

        for order in (("conversation", "character"), ("character", "conversation")):
            with self.subTest(order=order):
                relics = [written(conversation_id="conv-1"), written()]
                if order[0] == "character":
                    relics.reverse()
                rows = rank_candidates(relics, "harbour festival June", NOW, k=2)
                self.assertEqual(
                    [row["memory_id"] for row in rows], ["m_conv", "m_char"]
                )

    def test_a_pool_of_one_scope_ranks_as_it_did(self):
        relics = [scoped("character", f"tea note {index}") for index in range(3)]
        plain = rank_candidates(relics, "tea", NOW, k=3, scope_weights={})
        weighted = rank_candidates(relics, "tea", NOW, k=3)
        self.assertEqual([row["memory_id"] for row in plain],
                         [row["memory_id"] for row in weighted])
        for row in weighted:
            self.assertEqual(row["scope_weight"],
                             SCOPE_WEIGHTS["character"])

    def test_a_shared_relic_ranks_once(self):
        relic = scoped("conversation", "the vault code is 4321", scope_id="conv-1")
        rows = rank_candidates([relic, relic, relic], "vault code", NOW, k=5)
        self.assertEqual([row["memory_id"] for row in rows], [relic.id])


class LeakTests(unittest.TestCase):
    def test_a_conversation_only_recall_gets_no_world_content(self):
        shared = scoped("world", "the harbour festival is on the pier")
        secret = scoped(
            "conversation", "the harbour festival is on the pier",
            scope_id="conv-1",
        )
        everything = filter_visible(
            [shared, secret], character_id="aurelia", conversation_id="conv-1",
            user_id=KEEPER,
        )
        self.assertEqual({memory.id for memory in everything}, {shared.id, secret.id})
        only_here = filter_visible(
            [shared, secret], character_id="aurelia", conversation_id="conv-1",
            user_id=KEEPER, scopes=("conversation",),
        )
        self.assertEqual([memory.id for memory in only_here], [secret.id])
        self.assertNotIn(shared.id, [memory.id for memory in only_here])

    def test_world_content_is_absent_from_a_conversation_recall(self):
        secret = scoped(
            "conversation", "the harbour festival is on the pier",
            scope_id="conv-1", character_id="aurelia",
        )
        shared = scoped(
            "world", "the harbour festival is on the pier",
            character_id="bram",
        )
        visible = filter_visible(
            [secret, shared], character_id="aurelia", conversation_id="conv-2",
            user_id=KEEPER,
        )
        # The world relic is everyone's; the other conversation's secret is not.
        self.assertEqual([memory.id for memory in visible], [shared.id])

    def test_a_conversation_fact_stays_in_its_own_conversation(self):
        secret = scoped(
            "conversation", "the vault code is 4321", scope_id="conv-1",
        )
        self.assertTrue(
            visible_in_scope(secret, character_id="aurelia", conversation_id="conv-1")
        )
        self.assertFalse(
            visible_in_scope(secret, character_id="aurelia", conversation_id="conv-2")
        )
        self.assertFalse(visible_in_scope(secret, character_id="aurelia"))

    def test_a_private_character_fact_does_not_surface_for_another_character(self):
        private = scoped("character", "the keeper keeps a diary under the bed")
        self.assertTrue(visible_in_scope(private, character_id="aurelia"))
        self.assertFalse(visible_in_scope(private, character_id="bram"))
        self.assertFalse(visible_in_scope(private))

    def test_a_profile_fact_follows_its_person_across_characters(self):
        profile = scoped("user_profile", "the keeper lives in Lisbon")
        for character in ("aurelia", "bram"):
            self.assertTrue(
                visible_in_scope(profile, character_id=character, user_id=KEEPER)
            )
        self.assertFalse(
            visible_in_scope(profile, character_id="bram", user_id="somebody-else")
        )

    def test_world_is_shared_and_an_absent_id_is_not_a_wildcard(self):
        world = scoped("world", "the harbour festival is in June")
        self.assertTrue(visible_in_scope(world, character_id="bram"))
        self.assertTrue(visible_in_scope(world))
        self.assertFalse(visible_in_scope(scoped("character", "x")))
        self.assertFalse(visible_in_scope(scoped("user_profile", "x")))
        self.assertFalse(visible_in_scope(scoped("conversation", "x")))

    def test_the_scope_comes_from_the_declaration_not_the_provenance(self):
        relic = scoped("conversation", "the vault code is 4321", scope_id="conv-1")
        # Provenance names the turn; it must not move the relic to a new scope.
        relic.meta["conversation_id"] = "conv-9"
        self.assertEqual(memory_scope(relic), "conversation")
        self.assertFalse(visible_in_scope(relic, conversation_id="conv-9"))

    def test_a_quarantined_relic_never_reaches_the_scope_filter(self):
        hidden = admit_write(
            new_memory("fact", "x", meta={"source_trust": "external"}), source_turn=3
        )
        self.assertEqual(hidden.status, "quarantined")
        rows = rank_candidates([hidden], "x", NOW)
        self.assertEqual(rows, [])



class ReaderIsolationTests(unittest.TestCase):
    """The predicate must be asked by the reader, not just available to it.

    Round 1 of the review found the helpers had no production caller: the pool
    went into ranking unfiltered, so a second conversation's secret came back in
    this conversation's read. These tests go through ``retrieve_with_candidates``
    - the function the service actually calls - and one of them through the
    historical path, which had no scope test at all.
    """

    NOW = 1000.0

    def setUp(self):
        self.here = new_memory(
            "fact", "the ledger password is hunter2",
            meta={"conversation_id": "conv-1"}, created_at=900.0,
        )
        self.there = new_memory(
            "fact", "the ledger password is hunter2",
            meta={"conversation_id": "conv-2"}, created_at=900.0,
        )

    def test_a_second_conversations_relic_never_reaches_this_read(self):
        selected, candidates = retrieve_with_candidates(
            [self.here, self.there],
            "ledger password",
            self.NOW,
            scopes=("conversation",),
            conversation_id="conv-1",
        )
        self.assertEqual([memory.id for memory in selected], [self.here.id])
        self.assertNotIn(
            "conv-2", [row.get("scope_id") for row in candidates]
        )

    def test_the_historical_read_is_isolated_too(self):
        selected, _ = retrieve_with_candidates(
            [self.here, self.there],
            "ledger password",
            self.NOW,
            scopes=("conversation",),
            conversation_id="conv-1",
            as_of=950.0,
        )
        self.assertEqual([memory.id for memory in selected], [self.here.id])

    def test_a_read_without_scopes_is_unchanged(self):
        # Compatibility is part of the design: no caller that passes no scope
        # identity may start losing rows because this slice landed.
        selected, _ = retrieve_with_candidates(
            [self.here, self.there], "ledger password", self.NOW
        )
        self.assertEqual(
            sorted(memory.id for memory in selected),
            sorted([self.here.id, self.there.id]),
        )


if __name__ == "__main__":
    unittest.main()


class OperatorScopeWeightsTests(unittest.TestCase):
    """#618: the card's own probe, run through ``App`` rather than a bare ranker."""

    def _seeded(self, **kwargs):
        app = App(token="dev", auth_secret="secret", **kwargs)
        character = app.create_character({"name": "Aurelia"})
        for memory_id, scope in (("m_char", "character"), ("m_world", "world")):
            app.repo.save_memory(
                Memory(
                    id=memory_id,
                    kind="fact",
                    text="Lives in Paris",
                    created_at=1000.0,
                    meta={
                        "character_id": character["id"],
                        "user_id": "u1",
                        "scope": scope,
                        "scope_id": scope if scope == "world" else character["id"],
                        "world": scope == "world",
                        "tenant_id": "default",
                    },
                )
            )
        return app, character

    def _order(self, app, character):
        out = app.retrieve(
            {"character_id": character["id"], "query": "Lives in Paris", "top_k": 5}
        )
        return [row["id"] for row in out["items"]]

    def test_the_probe_from_the_card_inverts_the_order_on_one_app(self):
        # The card's acceptance probe sets the variable *between two reads of
        # the same app*; a second App would prove a different thing.
        with mock.patch.dict(os.environ, {SCOPE_WEIGHTS_ENV: ""}):
            app, character = self._seeded()
            self.assertEqual(self._order(app, character), ["m_char", "m_world"])
        with mock.patch.dict(
            os.environ, {SCOPE_WEIGHTS_ENV: '{"character": 0.1, "world": 1.0}'}
        ):
            self.assertEqual(
                self._order(app, character), ["m_world", "m_char"]
            )

    def test_a_pinned_constructor_mapping_ignores_the_variable(self):
        with mock.patch.dict(os.environ, {SCOPE_WEIGHTS_ENV: ""}):
            app, character = self._seeded(scope_weights={"character": 1.0})
            self.assertEqual(self._order(app, character), ["m_char", "m_world"])
        with mock.patch.dict(
            os.environ, {SCOPE_WEIGHTS_ENV: '{"character": 0.1, "world": 1.0}'}
        ):
            # Pinned at construction: the variable must not move this reader.
            self.assertEqual(self._order(app, character), ["m_char", "m_world"])

    def test_a_bad_variable_after_startup_refuses_the_read(self):
        with mock.patch.dict(os.environ, {SCOPE_WEIGHTS_ENV: ""}):
            app, character = self._seeded()
        with mock.patch.dict(os.environ, {SCOPE_WEIGHTS_ENV: '{"typo": 0.5}'}):
            with self.assertRaises(ValueError) as caught:
                self._order(app, character)
        self.assertIn("unknown scope 'typo'", str(caught.exception))

    def test_the_fused_path_also_keeps_the_declared_order(self):
        # #22: the prompt path is fused, and its final keys used to be recency
        # then memory id -- so two identical relics were ordered by an id that
        # carries no meaning. The declared order has to decide first.
        for insertion in (
            (("m_conv", "conversation"), ("m_char", "character")),
            (("m_char", "character"), ("m_conv", "conversation")),
        ):
            with self.subTest(first=insertion[0][0]):
                app = App(token="dev", auth_secret="secret")
                for memory_id, scope in insertion:
                    app.repo.save_memory(
                        Memory(
                            id=memory_id,
                            kind="fact",
                            text="the harbour festival is in June",
                            created_at=1000.0,
                            meta={
                                "character_id": "char-1",
                                "user_id": "u1",
                                "conversation_id": "conv-1",
                                "scope": scope,
                                "tenant_id": "default",
                            },
                        )
                    )
                _items, rows = retrieve_with_candidates(
                    app.repo.list_memories(include_all=True),
                    "harbour festival June",
                    1000.0,
                    k=2,
                    fusion=True,
                )
                self.assertEqual(
                    [row["memory_id"] for row in rows], ["m_conv", "m_char"]
                )

    def test_the_constructor_wins_and_a_bad_variable_breaks_construction(self):
        with mock.patch.dict(os.environ, {SCOPE_WEIGHTS_ENV: '{"world": 1.0}'}):
            app = App(token="dev", auth_secret="secret", scope_weights={"world": 0.1})
            self.assertEqual(app.scope_weights["world"], 0.1)
        with mock.patch.dict(os.environ, {SCOPE_WEIGHTS_ENV: '{"typo": 0.5}'}):
            with self.assertRaises(ValueError) as caught:
                App(token="dev", auth_secret="secret")
        self.assertIn("unknown scope", str(caught.exception))
