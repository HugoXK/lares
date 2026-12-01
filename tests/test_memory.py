import unittest

from lares.memory import (
    Memory,
    decay,
    fork,
    new_memory,
    plan_writes,
    rank_candidates,
    relevance,
    retrieve,
    retrieve_with_candidates,
    rollback,
    score_components,
    tokens,
    trust,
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
            new_memory("fact", "active", branch_id="main"),
            new_memory("fact", "gone", branch_id="main", status="tombstoned"),
        ]
        child = fork(source, "main", "alt")
        self.assertEqual(len(child), 1)
        self.assertEqual(child[0].branch_id, "alt")
        self.assertEqual(child[0].parent_id, source[0].id)
        self.assertNotEqual(child[0].id, source[0].id)

    def test_rollback_tombstones_memories_after_turn(self):
        branch = [
            new_memory("fact", "early", branch_id="alt", source_turn=2),
            new_memory("fact", "late", branch_id="alt", source_turn=8),
        ]
        changed = rollback(branch, "alt", to_turn=4)
        self.assertEqual(len(changed), 1)
        self.assertEqual(branch[0].status, "active")
        self.assertEqual(branch[1].status, "tombstoned")
        self.assertIn("tombstone_reason", branch[1].meta)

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


if __name__ == "__main__":
    unittest.main()
