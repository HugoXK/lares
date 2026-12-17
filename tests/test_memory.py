import os
import unittest
from unittest import mock

from lares.embeddings import DeterministicEmbedder
from lares.memory import (
    SCOPE_ORDER,
    SCOPE_WEIGHTS,
    SCOPE_WEIGHTS_ENV,
    Memory,
    admit_write,
    decay,
    fork,
    new_memory,
    plan_writes,
    rank_candidates,
    recency,
    relevance,
    resolve_scope_weights,
    retrieve,
    retrieve_with_candidates,
    rollback,
    score,
    score_components,
    tokens,
    trust,
    trust_factor,
)

NOW = 1_800_000_000.0


class MemoryTests(unittest.TestCase):
    def test_tokenizer_stems_common_suffixes(self):
        self.assertIn("sleep", tokens("sleeping"))
        self.assertIn("night", tokens("nights"))

    def test_tokenizer_handles_cjk_bigrams(self):
        cjk = tokens("我收养了一只名叫味增的猫")
        self.assertIn("味增", cjk)
        self.assertIn("收养", cjk)
        self.assertTrue(all(len(token) <= 2 for token in cjk))
        self.assertEqual(tokens("味"), ["味"])
        self.assertIn("tea", tokens("I like tea over 味增"))

    def test_cjk_relevance_ranks_matching_memory_first(self):
        cat = new_memory(
            "event",
            "主人收养了一只名叫味增的猫。",
            created_at=NOW,
            importance=0.85,
        )
        tea = new_memory(
            "preference",
            "The keeper prefers tea over coffee.",
            created_at=NOW,
            importance=0.9,
        )
        selected = retrieve([cat, tea], "味增是谁呀", NOW, k=2, max_chars=400)
        self.assertEqual(selected[0].id, cat.id)

    def test_relevance_prefers_overlap(self):
        sleeping = new_memory(
            "fact",
            "The keeper has trouble sleeping on Sunday nights.",
            created_at=NOW,
        )
        tea = new_memory(
            "preference",
            "The keeper prefers tea over coffee.",
            created_at=NOW,
        )
        self.assertGreater(relevance("sleep", sleeping), relevance("sleep", tea))

    def test_retrieve_is_budgeted_and_touches_selected(self):
        memories = [
            new_memory("fact", "A" * 100, created_at=NOW, importance=0.9),
            new_memory("fact", "B" * 100, created_at=NOW, importance=0.8),
            new_memory("fact", "C" * 100, created_at=NOW, importance=0.7),
        ]
        selected = retrieve(memories, "anything", NOW, k=3, max_chars=250)
        self.assertEqual(len(selected), 2)
        self.assertTrue(all(memory.last_accessed_at == NOW for memory in selected))

    def test_retrieve_filters_branch_and_tombstones(self):
        memories = [
            new_memory("fact", "kept", branch_id="main"),
            new_memory("fact", "other", branch_id="alt"),
        ]
        memories[1].status = "tombstoned"
        selected = retrieve(memories, "kept", NOW, branch="main")
        self.assertEqual([memory.text for memory in selected], ["kept"])

    def test_decay_is_time_based_and_floored(self):
        memory = new_memory(
            "fact",
            "a fact",
            importance=1.0,
            created_at=NOW - 14 * 24 * 3600,
        )
        decay(memory, NOW, half_life=7 * 24 * 3600, floor=0.05)
        self.assertAlmostEqual(memory.importance, 0.25, places=5)
        decay(memory, NOW + 1000 * 24 * 3600, half_life=7 * 24 * 3600, floor=0.05)
        self.assertGreaterEqual(memory.importance, 0.05)

    def test_fork_copies_active_memories_only(self):
        source = [
            new_memory(
                "fact", "active", branch_id="main", meta={"user_id": "u1"}
            ),
            new_memory(
                "fact",
                "gone",
                branch_id="main",
                status="tombstoned",
                meta={"user_id": "u1"},
            ),
        ]
        child = fork(source, "main", "alt", user_id="u1")
        self.assertEqual(len(child), 1)
        self.assertEqual(child[0].branch_id, "alt")
        self.assertEqual(child[0].parent_id, source[0].id)
        self.assertNotEqual(child[0].id, source[0].id)

    def test_fork_never_copies_another_owner_from_a_shared_branch(self):
        # #621: ``main`` is shared by every conversation on the character, so
        # a branch filter alone would hand u2's private text to u1's fork.
        source = [
            new_memory("fact", "u1", branch_id="main", meta={"user_id": "u1"}),
            new_memory("fact", "u2", branch_id="main", meta={"user_id": "u2"}),
            new_memory("fact", "unowned", branch_id="main"),
        ]
        child = fork(source, "main", "alt", user_id="u1")
        self.assertEqual([memory.text for memory in child], ["u1"])

    def test_fork_requires_an_owner(self):
        with self.assertRaises(ValueError):
            fork([], "main", "alt", user_id="")

    def test_rollback_tombstones_memories_after_turn(self):
        branch = [
            new_memory(
                "fact",
                "early",
                branch_id="alt",
                source_turn=2,
                meta={"user_id": "u1"},
            ),
            new_memory(
                "fact",
                "late",
                branch_id="alt",
                source_turn=8,
                meta={"user_id": "u1"},
            ),
        ]
        changed = rollback(branch, "alt", to_turn=4, user_id="u1")
        self.assertEqual(len(changed), 1)
        self.assertEqual(branch[0].status, "active")
        self.assertEqual(branch[1].status, "tombstoned")
        self.assertIn("tombstone_reason", branch[1].meta)

    def test_rollback_leaves_another_owner_on_the_shared_branch_alone(self):
        branch = [
            new_memory(
                "fact",
                "u1",
                branch_id="main",
                source_turn=8,
                meta={"user_id": "u1"},
            ),
            new_memory(
                "fact",
                "u2",
                branch_id="main",
                source_turn=8,
                meta={"user_id": "u2"},
            ),
        ]
        changed = rollback(branch, "main", to_turn=4, user_id="u1")
        self.assertEqual([memory.text for memory in changed], ["u1"])
        self.assertEqual(branch[1].status, "active")

    def test_rollback_can_be_scoped_to_the_removed_messages(self):
        branch = [
            new_memory(
                "fact",
                "conversation a",
                branch_id="main",
                source_turn=8,
                source_id="msg_a",
                meta={"user_id": "u1"},
            ),
            new_memory(
                "fact",
                "conversation b",
                branch_id="main",
                source_turn=8,
                source_id="msg_b",
                meta={"user_id": "u1"},
            ),
        ]
        changed = rollback(
            branch, "main", to_turn=4, user_id="u1", source_ids={"msg_a"}
        )
        self.assertEqual([memory.text for memory in changed], ["conversation a"])
        self.assertEqual(branch[1].status, "active")

    def test_rollback_requires_an_owner(self):
        with self.assertRaises(ValueError):
            rollback([], "alt", to_turn=0, user_id="")

    def test_from_dict_roundtrip(self):
        memory = new_memory("promise", "I will remember this.", created_at=NOW)
        restored = Memory.from_dict(memory.to_dict())
        self.assertEqual(restored.id, memory.id)
        self.assertEqual(restored.text, memory.text)


class WritePlanTests(unittest.TestCase):
    def candidates(self, *items):
        return [
            {"kind": kind, "text": text, "importance": importance, "confidence": 0.8}
            for kind, text, importance in items
        ]

    def test_exact_duplicate_is_skipped_and_refreshed(self):
        existing = [new_memory("preference", "I prefer tea over coffee.", importance=0.5)]
        plan = plan_writes(existing, self.candidates(("preference", "I prefer tea over coffee.", 0.9)))
        self.assertEqual(plan.writes, [])
        self.assertEqual(len(plan.skipped), 1)
        self.assertEqual(plan.refreshed[0].importance, 0.9)
        self.assertEqual(plan.refreshed[0].status, "active")

    def test_near_duplicate_is_skipped(self):
        existing = [new_memory("fact", "I adopted a cat named Miso.", importance=0.8)]
        plan = plan_writes(existing, self.candidates(("fact", "I adopted a cat named Miso", 0.6)))
        self.assertEqual(plan.writes, [])
        self.assertEqual(plan.skipped[0]["reason"], "duplicate")

    def test_distinct_memory_is_written(self):
        plan = plan_writes([], self.candidates(("event", "I visited Kyoto in spring.", 0.6)))
        self.assertEqual(len(plan.writes), 1)
        self.assertEqual(plan.writes[0].text, "I visited Kyoto in spring.")
        self.assertEqual(plan.superseded, [])

    def test_preference_flip_supersedes_old(self):
        existing = [new_memory("preference", "I prefer tea over coffee.", importance=0.7)]
        plan = plan_writes(existing, self.candidates(("preference", "I hate tea now.", 0.8)))
        self.assertEqual(len(plan.writes), 1)
        self.assertEqual(plan.superseded[0].status, "superseded")
        self.assertEqual(plan.superseded[0].meta["supersede_reason"], "contradiction")
        self.assertEqual(plan.superseded[0].meta["superseded_by"], plan.writes[0].id)
        self.assertIn(plan.superseded[0].id, plan.writes[0].meta["contradicts"])

    def test_preference_same_polarity_is_not_a_contradiction(self):
        existing = [new_memory("preference", "I like tea.", importance=0.7)]
        plan = plan_writes(existing, self.candidates(("preference", "I love tea.", 0.7)))
        # Same polarity + overlapping object is a near-duplicate, not a flip.
        self.assertEqual(plan.superseded, [])

    def test_different_object_is_not_a_contradiction(self):
        existing = [new_memory("preference", "I like tea.", importance=0.7)]
        plan = plan_writes(existing, self.candidates(("preference", "I hate coffee.", 0.7)))
        self.assertEqual(plan.superseded, [])
        self.assertEqual(len(plan.writes), 1)

    def test_cjk_preference_flip_supersedes_old(self):
        existing = [new_memory("preference", "我喜欢喝绿茶。", importance=0.7)]
        plan = plan_writes(existing, self.candidates(("preference", "我不再喜欢绿茶了。", 0.8)))
        self.assertEqual(len(plan.writes), 1)
        self.assertEqual(plan.superseded[0].status, "superseded")

    def test_batch_internal_dedup(self):
        plan = plan_writes(
            [],
            self.candidates(
                ("fact", "My name is Alice.", 0.9),
                ("fact", "My name is Alice.", 0.8),
            ),
        )
        self.assertEqual(len(plan.writes), 1)
        self.assertEqual(len(plan.skipped), 1)


class RetrievalParityTests(unittest.TestCase):
    """The P18 snapshot must not change what retrieval selects or how it ranks."""

    def _negative_cosine_setup(self):
        embedder = DeterministicEmbedder(dim=32)
        query = "w0000 w0001"
        query_embedding = embedder.embed([query])[0]
        negative_token = None
        negative_vector = None
        for index in range(4000):
            token = "w%04d" % index
            vector = embedder.embed([token])[0]
            if sum(a * b for a, b in zip(query_embedding, vector)) <= -0.5:
                negative_token, negative_vector = token, vector
                break
        self.assertIsNotNone(negative_token)
        return query, query_embedding, negative_token, negative_vector

    def test_negative_dense_similarity_is_not_clamped(self):
        query, query_embedding, token, vector = self._negative_cosine_setup()
        memory = new_memory("fact", token, importance=1.0, created_at=NOW - 100)
        embeddings = {memory.id: vector}
        components = score_components(
            memory, query, NOW, query_embedding=query_embedding, embeddings=embeddings
        )
        # A clamped cosine lifted the snapshot score above score() and
        # re-ordered the pool for any negative similarity.
        self.assertLess(components["dense"], 0.0)
        self.assertAlmostEqual(
            components["score"],
            round(
                score(
                    memory,
                    query,
                    NOW,
                    query_embedding=query_embedding,
                    embeddings=embeddings,
                ),
                6,
            ),
            places=6,
        )

    def test_negative_dense_similarity_keeps_the_selection(self):
        query, query_embedding, token, vector = self._negative_cosine_setup()
        lifted = Memory(
            id="s9m7", kind="fact", text=token, importance=1.0, created_at=NOW - 100
        )
        competitor = Memory(
            id="s9m8",
            kind="fact",
            text="w0000",
            importance=0.0,
            created_at=NOW - 5_000_000,
        )
        embeddings = {lifted.id: vector}
        selected, candidates = retrieve_with_candidates(
            [lifted, competitor],
            query,
            NOW,
            k=1,
            max_chars=1,
            query_embedding=query_embedding,
            embeddings=embeddings,
        )
        # score() ranks the competitor first; a clamp lifted the snapshot above
        # it and swapped which memory is retrieved.
        self.assertEqual([memory.id for memory in selected], [competitor.id])
        self.assertEqual(candidates[0]["memory_id"], competitor.id)

    def test_candidate_limit_only_bounds_the_payload_not_the_ranking(self):
        memories = []
        for index in range(240):
            if index == 0:
                text, importance = "s9 small fact", 1.0
            elif index < 200:
                text, importance = "s9 fact" + " " * 1000, 1.0
            else:
                text, importance = "s9 small fact", 0.0
            memories.append(
                Memory(
                    id="m%03d" % index,
                    kind="fact",
                    text=text,
                    importance=importance,
                    created_at=NOW - 1000,
                )
            )
        # limit 200 < k*4 = 240: capping before the window used to hide the
        # budget-friendly rows ranked 201..240 and return 1 instead of 41.
        selected, candidates = retrieve_with_candidates(
            memories, "s9 small fact", NOW, k=60, max_chars=800
        )
        self.assertEqual(len(selected), 41)
        selected_ids = {memory.id for memory in selected}
        self.assertTrue(selected_ids <= {row["memory_id"] for row in candidates})
        self.assertEqual(len(candidates), 240)
        capped = rank_candidates(memories, "s9 small fact", NOW, k=1)
        self.assertEqual(len(capped), 200)

    def test_ranking_uses_the_unrounded_score(self):
        query = "s9 tie alpha"
        probe_a = Memory(
            id="m901", kind="fact", text=query, importance=0.5, created_at=NOW - 50
        )
        probe_b = Memory(
            id="m900", kind="fact", text=query, importance=0.5, created_at=NOW - 40
        )
        tie_importance = 0.5 - (
            0.15 * (recency(probe_a, NOW) - recency(probe_b, NOW))
        ) / 0.25
        # Higher raw score, older timestamp, same 6dp snapshot score: sorting on
        # the rounded value falls through to created_at and picks the wrong one.
        preferred = Memory(
            id="m901",
            kind="fact",
            text=query,
            importance=tie_importance + 2e-7,
            created_at=NOW - 50,
        )
        other = Memory(
            id="m900", kind="fact", text=query, importance=0.5, created_at=NOW - 40
        )
        self.assertGreater(score(preferred, query, NOW), score(other, query, NOW))
        self.assertEqual(
            round(score(preferred, query, NOW), 6), round(score(other, query, NOW), 6)
        )
        selected, candidates = retrieve_with_candidates(
            [preferred, other], query, NOW, k=1, max_chars=5
        )
        self.assertEqual([memory.id for memory in selected], ["m901"])
        self.assertEqual(candidates[0]["memory_id"], "m901")


class CitationTests(unittest.TestCase):
    def test_score_components_reproduce_the_ranked_score(self):
        memory = new_memory(
            "preference", "I prefer tea over coffee.", importance=0.7
        )
        components = score_components(memory, "tea", NOW)
        self.assertEqual(
            set(components),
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
        self.assertGreater(components["jaccard"], 0.0)
        self.assertIsNone(components["dense"])
        self.assertIsNone(components["graph"])
        self.assertAlmostEqual(
            components["score"],
            0.6 * components["relevance"]
            + 0.25 * components["importance"]
            + 0.15 * components["recency"],
            places=5,
        )
        self.assertEqual(components["trust"], 0.8)

    def test_trust_tier_is_read_from_provenance(self):
        memory = new_memory(
            "fact", "Imported card.", meta={"source_trust": "external"}
        )
        self.assertEqual(trust(memory), 0.3)
        memory.meta["source_trust"] = "user_confirmed"
        self.assertEqual(trust(memory), 0.95)
        memory.meta["source_trust"] = "made-up"
        self.assertEqual(trust(memory), 0.8)

    def test_trust_factor_divides_by_the_extracted_baseline_and_clamps(self):
        cases = {
            "user_authored": 1.0,
            "user_confirmed": 1.0,
            "extracted": 1.0,
            "imported": 0.625,
            "external": 0.375,
        }
        for tier, expected in cases.items():
            memory = new_memory("fact", "A card.", meta={"source_trust": tier})
            self.assertAlmostEqual(trust_factor(memory), expected, delta=1e-9)

    def test_trust_factor_is_applied_once_and_the_snapshot_agrees_with_score(self):
        extracted = new_memory(
            "fact", "tea time", created_at=NOW, importance=0.7
        )
        imported = new_memory(
            "fact",
            "tea time",
            created_at=NOW,
            importance=0.7,
            meta={"source_trust": "imported"},
        )
        external = new_memory(
            "fact",
            "tea time",
            created_at=NOW,
            importance=0.7,
            meta={"source_trust": "external"},
        )
        self.assertEqual(trust_factor(extracted), 1.0)
        baseline = score(extracted, "tea", NOW)
        self.assertAlmostEqual(
            score(imported, "tea", NOW) / baseline, 0.625, delta=1e-9
        )
        self.assertAlmostEqual(
            score(external, "tea", NOW) / baseline, 0.375, delta=1e-9
        )
        selected, _ = retrieve_with_candidates([imported], "tea", NOW, k=1)
        self.assertEqual([memory.id for memory in selected], [imported.id])
        # The ranked row carries the exact value ``score()`` returns, and the
        # multiplier is published as its own component so a citation can be
        # reproduced without recomputing the tier.
        rows = rank_candidates([imported], "tea", NOW, k=1)
        self.assertEqual(len(rows), 1)
        self.assertAlmostEqual(
            score(imported, "tea", NOW), rows[0]["score_raw"], delta=1e-9
        )
        self.assertAlmostEqual(
            rows[0]["components"]["trust_factor"], 0.625, delta=1e-9
        )
        self.assertAlmostEqual(
            rows[0]["components"]["score"],
            round(score(imported, "tea", NOW), 6),
            delta=1e-9,
        )

    def test_a_quarantined_relic_is_never_a_candidate_now_or_in_the_past(self):
        hidden = new_memory(
            "fact", "tea time", created_at=NOW, status="quarantined"
        )
        self.assertEqual(retrieve([hidden], "tea", NOW), [])
        selected, candidates = retrieve_with_candidates(
            [hidden], "tea", NOW, as_of=NOW + 1
        )
        self.assertEqual(selected, [])
        self.assertEqual(candidates, [])

    def test_admission_quarantines_untrusted_tiers_and_keeps_their_turn(self):
        memory = new_memory(
            "fact", "A card.", source_turn=0, meta={"source_trust": "external"}
        )
        admit_write(memory)
        self.assertEqual(memory.status, "quarantined")
        self.assertEqual(memory.meta["source_trust"], "external")
        self.assertEqual(memory.source_turn, 0)
        self.assertEqual(memory.meta["quarantine"]["tier"], "external")

    def test_rank_candidates_explains_selection_and_budget_drops(self):
        memories = [
            new_memory("fact", "tea " + "x" * 120, importance=0.9),
            new_memory("fact", "tea " + "y" * 120, importance=0.8),
            new_memory("fact", "tea " + "z" * 120, importance=0.7),
            new_memory("fact", "unrelated", importance=0.6),
        ]
        selected, candidates = retrieve_with_candidates(
            memories, "tea", NOW, k=3, max_chars=130
        )
        self.assertEqual(len(selected), 1)
        self.assertEqual(len(candidates), 4)
        self.assertEqual([row["rank"] for row in candidates], [1, 2, 3, 4])
        self.assertTrue(candidates[0]["selected"])
        self.assertIsNone(candidates[0]["dropped_reason"])
        self.assertEqual(candidates[1]["dropped_reason"], "budget")
        self.assertEqual(candidates[2]["dropped_reason"], "budget")
        self.assertEqual(candidates[3]["dropped_reason"], "budget")
        self.assertIn("tea", candidates[0]["matched_terms"])
        self.assertIn("matched 1 query term", candidates[0]["reason"])

    def test_rank_candidates_marks_rows_beyond_the_top_k(self):
        memories = [new_memory("fact", "tea", importance=0.1 * index)
                    for index in range(10)]
        candidates = rank_candidates(memories, "tea", NOW, k=1)
        self.assertEqual(candidates[0]["dropped_reason"], None)
        self.assertEqual(candidates[1]["dropped_reason"], "top_k")
        self.assertEqual(candidates[3]["dropped_reason"], "top_k")
        self.assertEqual(candidates[4]["dropped_reason"], "window")

    def test_rank_candidates_marks_rows_beyond_the_window(self):
        memories = [new_memory("fact", "tea", importance=0.01 * index)
                    for index in range(6)]
        candidates = rank_candidates(memories, "tea", NOW, k=1)
        # The selection window is k * 4 = 4 rows; later rows are never scored
        # into the selection decision and say so.
        self.assertEqual(candidates[4]["dropped_reason"], "window")
        self.assertEqual(candidates[5]["dropped_reason"], "window")

    def test_candidate_text_is_capped_and_flagged(self):
        memory = new_memory("fact", "tea " + "x" * 2100)
        candidates = rank_candidates([memory], "tea", NOW)
        self.assertTrue(candidates[0]["text_truncated"])
        self.assertEqual(len(candidates[0]["text"]), 2000)




class MemoryConflictTests(unittest.TestCase):
    """#464: disagreeing scopes are noted, never merged or ranked away."""

    def memory(self, text, scope, **meta):
        from lares.memory import new_memory

        return new_memory("fact", text, meta={"scope": scope, **meta})

    def test_same_scope_is_not_a_cross_scope_conflict(self):
        from lares.memory import memory_conflicts

        rows = [
            self.memory("the user lives in Berlin", "user_profile", about="home"),
            self.memory("the user lives in Munich", "user_profile", about="home"),
        ]
        self.assertEqual(memory_conflicts(rows), [])

    def test_relics_without_a_declared_subject_are_never_compared(self):
        from lares.memory import memory_conflicts

        rows = [
            self.memory("the user lives in Berlin", "user_profile"),
            self.memory("the user lives in Munich", "character"),
            self.memory("a relic that resolves by provenance", "world"),
        ]
        self.assertEqual(memory_conflicts(rows), [])

    def test_agreement_in_two_scopes_is_not_a_conflict(self):
        from lares.memory import memory_conflicts

        rows = [
            self.memory("the user lives in Berlin", "user_profile", about="home"),
            self.memory("The user   lives in berlin", "character", about="Home"),
        ]
        self.assertEqual(memory_conflicts(rows), [])

    def test_disagreeing_scopes_produce_one_note_naming_both(self):
        from lares.memory import memory_conflicts

        rows = [
            self.memory("the user lives in Berlin", "user_profile", about="home"),
            self.memory("the user lives in Munich", "character", about="home"),
        ]
        self.assertEqual(
            memory_conflicts(rows),
            [
                "conflict: character says the user lives in Munich, "
                "user_profile says the user lives in Berlin"
            ],
        )

    def test_agreement_does_not_launder_a_third_disagreement(self):
        from lares.memory import memory_conflicts

        rows = [
            self.memory("the user lives in Berlin", "user_profile", about="home"),
            self.memory("the user lives in Berlin", "character", about="home"),
            self.memory("the user lives in Munich", "conversation", about="home"),
        ]
        notes = memory_conflicts(rows)
        self.assertEqual(len(notes), 2)
        self.assertTrue(all("Munich" in note for note in notes))

    def test_notes_are_deterministic_regardless_of_input_order(self):
        from lares.memory import memory_conflicts

        rows = [
            self.memory("the user lives in Berlin", "user_profile", about="home"),
            self.memory("the user lives in Munich", "character", about="home"),
            self.memory("the user lives in Lisbon", "world", about="home"),
        ]
        self.assertEqual(memory_conflicts(rows), memory_conflicts(list(reversed(rows))))


class RetrievalConflictWiringTests(unittest.TestCase):
    """#464: the note reaches the caller without changing ``relics``."""

    def setUp(self):
        from lares.app import App

        self.app = App()
        self.character = self.app.create_character(
            {
                "name": "Aurelia",
                "description": "A quiet archivist.",
                "system_prompt": "You are Aurelia.",
                "greeting": "You're back.",
                "canon": [],
            }
        )
        self.conversation = self.app.create_conversation(
            {"character_id": self.character["id"], "user_id": "u-1"}
        )

    def relic(self, memory_id, text, scope, **meta):
        from lares.memory import new_memory

        self.app.repo.save_memory(
            new_memory(
                "fact",
                text,
                id=memory_id,
                meta={
                    "scope": scope,
                    "scope_id": self.character["id"],
                    "character_id": self.character["id"],
                    "about": "home city",
                    "branch_id": "main",
                    **meta,
                },
            )
        )

    def test_retrieve_reports_conflicts_beside_the_relics(self):
        self.relic("mem-character-home", "the user lives in Munich", "character")
        self.relic(
            "mem-conversation-home",
            "the user lives in Berlin",
            "conversation",
            scope_id=self.conversation["id"],
            conversation_id=self.conversation["id"],
        )
        payload = self.app.retrieve(
            {
                "character_id": self.character["id"],
                "query": "where does the user live",
                "conversation_id": self.conversation["id"],
                "top_k": 8,
            }
        )

        self.assertIn("relics", payload)
        self.assertEqual(
            payload["conflicts"],
            [
                "conflict: conversation says the user lives in Berlin, "
                "character says the user lives in Munich"
            ],
        )

    def test_a_note_survives_a_relic_dropped_for_budget(self):
        """The note is about disagreement, not about who fit in the prompt."""

        self.relic("mem-character-home", "the user lives in Munich", "character")
        self.relic(
            "mem-conversation-home",
            "the user lives in Berlin and moved there last spring",
            "conversation",
            scope_id=self.conversation["id"],
            conversation_id=self.conversation["id"],
        )
        payload = self.app.retrieve(
            {
                "character_id": self.character["id"],
                "query": "where does the user live",
                "conversation_id": self.conversation["id"],
                "budget_tokens": 1,
            }
        )

        self.assertEqual(len(payload["items"]), 1)  # one relic did not fit
        self.assertEqual(len(payload["conflicts"]), 1)
        self.assertIn("Munich", payload["conflicts"][0])
        self.assertIn("Berlin", payload["conflicts"][0])

    def test_a_note_survives_a_relic_dropped_by_top_k(self):
        self.relic("mem-character-home", "the user lives in Munich", "character")
        self.relic(
            "mem-conversation-home",
            "the user lives in Berlin",
            "conversation",
            scope_id=self.conversation["id"],
            conversation_id=self.conversation["id"],
        )
        payload = self.app.retrieve(
            {
                "character_id": self.character["id"],
                "query": "where does the user live",
                "conversation_id": self.conversation["id"],
                "top_k": 1,
            }
        )

        self.assertEqual(len(payload["items"]), 1)
        self.assertEqual(len(payload["conflicts"]), 1)

    def test_another_readers_relic_never_reaches_the_note(self):
        """The disclosure case: the note must not quote what ``items`` hides.

        Both relics are in the character's store and in different conversations.
        The reader of one conversation may not read the other's, and
        ``filter_visible`` enforces that for ``items``. A note built from the
        unfiltered store would have leaked the other conversation's text.
        """

        other = self.app.create_conversation(
            {"character_id": self.character["id"], "user_id": "u-2"}
        )
        self.relic("mem-mine", "the user lives in Berlin", "character")
        self.relic(
            "mem-theirs",
            "the user lives in Munich",
            "conversation",
            scope_id=other["id"],
            conversation_id=other["id"],
        )
        payload = self.app.retrieve(
            {
                "character_id": self.character["id"],
                "query": "where does the user live",
                "conversation_id": self.conversation["id"],
            }
        )

        self.assertEqual([item["id"] for item in payload["items"]], ["mem-mine"])
        self.assertEqual(payload["conflicts"], [])

    def test_a_hidden_relic_does_not_suppress_the_visible_disagreement(self):
        """A hidden relic is neither quoted nor allowed to replace a note.

        The visible ``character`` and ``conversation`` relics disagree about
        the home city, so the note must name both. A third relic in another
        reader's conversation declares the same subject and disagrees too: it
        must not appear in the note. Before #516 the pool was filled from the
        store, so this note quoted the hidden text; reading only the visible
        pool keeps the visible pair intact and excludes the other reader.
        """

        other = self.app.create_conversation(
            {"character_id": self.character["id"], "user_id": "u-2"}
        )
        self.relic("mem-character-home", "the user lives in Berlin", "character")
        self.relic(
            "mem-conversation-home",
            "the user lives in Lisbon",
            "conversation",
            scope_id=self.conversation["id"],
            conversation_id=self.conversation["id"],
        )
        self.relic(
            "mem-other-home",
            "the user lives in Munich",
            "conversation",
            scope_id=other["id"],
            conversation_id=other["id"],
        )
        payload = self.app.retrieve(
            {
                "character_id": self.character["id"],
                "query": "where does the user live",
                "conversation_id": self.conversation["id"],
                "top_k": 8,
                "budget_tokens": 800,
            }
        )

        ids = [item["id"] for item in payload["items"]]
        self.assertEqual(
            sorted(ids), ["mem-character-home", "mem-conversation-home"]
        )
        self.assertNotIn("mem-other-home", ids)
        self.assertEqual(
            payload["conflicts"],
            [
                "conflict: conversation says the user lives in Lisbon, "
                "character says the user lives in Berlin"
            ],
        )
        self.assertNotIn("Munich", payload["conflicts"][0])

    def test_a_retrieval_without_a_declared_subject_reports_no_conflicts(self):
        self.app.repo.save_memory(
            __import__("lares.memory", fromlist=["new_memory"]).new_memory(
                "fact",
                "the user lives in Munich",
                id="mem-no-subject",
                meta={
                    "scope": "character",
                    "character_id": self.character["id"],
                    "branch_id": "main",
                },
            )
        )
        payload = self.app.retrieve(
            {"character_id": self.character["id"], "query": "home city"}
        )
        self.assertEqual(payload["conflicts"], [])

if __name__ == "__main__":
    unittest.main()


class ScopeWeightConfigTests(unittest.TestCase):
    """#618: the resolution order is a product default an operator may tune."""

    def test_the_defaults_are_the_ones_the_card_pins(self):
        with mock.patch.dict(os.environ, {SCOPE_WEIGHTS_ENV: ""}):
            self.assertEqual(resolve_scope_weights(), dict(SCOPE_WEIGHTS))
        self.assertEqual(
            [SCOPE_WEIGHTS[scope] for scope in SCOPE_ORDER],
            [1.0, 1.0, 0.8, 0.6],
        )

    def test_the_environment_merges_over_the_defaults_and_an_explicit_map_wins(self):
        with mock.patch.dict(
            os.environ, {SCOPE_WEIGHTS_ENV: '{"world": 1.0, "character": 0.1}'}
        ):
            weights = resolve_scope_weights()
            self.assertEqual((weights["world"], weights["character"]), (1.0, 0.1))
            self.assertEqual(weights["user_profile"], SCOPE_WEIGHTS["user_profile"])
            self.assertEqual(resolve_scope_weights({"world": 0.2})["world"], 0.2)

    def test_a_bad_key_or_weight_refuses_to_start(self):
        cases = (
            ('{"worldwide": 0.5}', "unknown scope"),
            ('{"world": 0}', "0 < w <= 1"),
            ('{"world": 1.5}', "0 < w <= 1"),
            ('{"world": -0.1}', "0 < w <= 1"),
            ('{"world": true}', "must be a number"),
            ('{"world": "high"}', "must be a number"),
            ("{", "not valid JSON"),
            ("[0.5]", "JSON object"),
        )
        for text, message in cases:
            with self.subTest(text=text):
                with mock.patch.dict(os.environ, {SCOPE_WEIGHTS_ENV: text}):
                    with self.assertRaises(ValueError) as caught:
                        resolve_scope_weights()
                self.assertIn(message, str(caught.exception))

    def test_the_tuned_weight_is_reported_and_the_one_ranking_uses(self):
        relics = [
            Memory(
                id=memory_id,
                kind="fact",
                text="Lives in Paris",
                created_at=NOW,
                meta={"scope": scope, "scope_id": scope},
            )
            for memory_id, scope in (("m_char", "character"), ("m_world", "world"))
        ]
        default = rank_candidates(relics, "Lives in Paris", NOW, k=5)
        self.assertEqual([row["memory_id"] for row in default], ["m_char", "m_world"])
        tuned = rank_candidates(
            relics,
            "Lives in Paris",
            NOW,
            k=5,
            scope_weights={"character": 0.1, "world": 1.0},
        )
        self.assertEqual([row["memory_id"] for row in tuned], ["m_world", "m_char"])
        self.assertEqual(
            [row["scope_weight"] for row in tuned], [1.0, 0.1]
        )
