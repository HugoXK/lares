"""P15a-3 (#624): MMR diversity over the fused head, with an explainable pick."""

import itertools
import math
import os
import unittest
from unittest import mock

from lares.memory import (
    MMR_ENV,
    MMR_VERSION,
    Memory,
    _token_set,
    rank_candidates,
    resolve_mmr_lambda,
    retrieve_with_candidates,
)

NOW = 1_800_000_000.0


def relic(memory_id, text, *, importance=0.5, created_at=NOW):
    return Memory(
        id=memory_id, kind="fact", text=text,
        importance=importance, created_at=created_at,
    )


def redundant_pool():
    return [
        relic("dup1", "lisbon tram 28 lisbon tram 28 lisbon tram 28", importance=1.0),
        relic("dup2", "lisbon tram 28 route lisbon tram", importance=0.9,
              created_at=NOW - 1),
        relic("dup3", "lisbon tram 28 stops", importance=0.8, created_at=NOW - 2),
        relic("gold",
              "the bakery where we met is near the number 28 stop, and the "
              "lisbon tram passes it", importance=0.5, created_at=NOW - 3),
        relic("other", "a quiet archivist", importance=0.1, created_at=NOW - 4),
    ]


def order(rows):
    return [row["memory_id"] for row in rows]


def mean_redundancy(rows, k=3):
    pairs = itertools.combinations(rows[:k], 2)
    values = []
    for left, right in pairs:
        a, b = _token_set(left["text"]), _token_set(right["text"])
        values.append(len(a & b) / len(a | b) if a | b else 0.0)
    return sum(values) / len(values)


class MmrFixtureTests(unittest.TestCase):
    def test_diversity_recovers_the_gold_relic_from_paraphrases(self):
        # Measured on this fixture at lambda 0.7: recall@3 0.0 -> 1.0,
        # nDCG@3 0.4307 -> 0.6309, mean top-3 Jaccard 0.7000 -> 0.4611.
        baseline = rank_candidates(
            redundant_pool(), "lisbon tram 28", NOW, k=3, fusion=True
        )
        diverse = rank_candidates(
            redundant_pool(), "lisbon tram 28", NOW, k=3, fusion=True,
            mmr_lambda=0.7,
        )
        self.assertEqual(order(baseline)[:3], ["dup1", "dup2", "dup3"])
        self.assertEqual(order(diverse)[:3], ["dup1", "gold", "dup2"])
        self.assertAlmostEqual(mean_redundancy(baseline), 0.7, places=4)
        self.assertAlmostEqual(mean_redundancy(diverse), 0.4611, places=4)
        gold_rank = order(diverse).index("gold") + 1
        self.assertAlmostEqual(1 / math.log2(gold_rank + 1), 0.6309, places=4)

    def test_lambda_one_is_pure_relevance_but_still_explained(self):
        baseline = rank_candidates(
            redundant_pool(), "lisbon tram 28", NOW, k=3, fusion=True
        )
        pure = rank_candidates(
            redundant_pool(), "lisbon tram 28", NOW, k=3, fusion=True,
            mmr_lambda=1.0,
        )
        self.assertEqual(order(pure), order(baseline))
        self.assertEqual([row["mmr"]["rank"] for row in pure], [1, 2, 3, 4, 5])
        self.assertEqual(pure[0]["mmr"]["version"], MMR_VERSION)
        self.assertEqual(pure[0]["mmr"]["lambda"], 1.0)
        self.assertEqual(pure[0]["mmr"]["redundancy"], 0.0)

    def test_a_zero_lambda_prefers_distinct_text(self):
        rows = rank_candidates(
            redundant_pool(), "lisbon tram 28", NOW, k=4, fusion=True, mmr_lambda=0.0
        )
        self.assertEqual(order(rows)[:2], ["dup1", "other"])
        self.assertEqual([row["mmr"]["score"] for row in rows], sorted(
            [row["mmr"]["score"] for row in rows], reverse=True
        ))


class MmrSimilarityTests(unittest.TestCase):
    def test_embeddings_measure_similarity_even_without_shared_words(self):
        pool = [relic("a", "alpha"), relic("b", "beta"), relic("c", "gamma")]
        vectors = {"a": [1.0, 0.0], "b": [1.0, 0.0], "c": [0.0, 1.0]}
        lexical = rank_candidates(
            pool, "alpha", NOW, k=3, fusion=True, mmr_lambda=0.5
        )
        vector = rank_candidates(
            pool, "alpha", NOW, k=3, fusion=True, mmr_lambda=0.5, embeddings=vectors
        )
        self.assertEqual(order(lexical), ["a", "b", "c"])
        self.assertEqual(order(vector), ["a", "c", "b"])
        by_id = {row["memory_id"]: row for row in vector}
        self.assertEqual(by_id["b"]["mmr"]["redundancy"], 1.0)

    def test_a_degenerate_vector_does_not_divide_by_zero(self):
        pool = [relic("a", "alpha"), relic("b", "beta")]
        rows = rank_candidates(
            pool, "alpha", NOW, k=2, fusion=True, mmr_lambda=0.5,
            embeddings={"a": [0.0, 0.0], "b": [0.0, 0.0]},
        )
        self.assertTrue(all(row["mmr"]["redundancy"] == 0.0 for row in rows))

    def test_equal_scores_keep_the_existing_order(self):
        pool = [relic("m-b", "same text"), relic("m-a", "same text")]
        rows = rank_candidates(
            pool, "same", NOW, k=2, fusion=True, mmr_lambda=0.5
        )
        self.assertEqual(order(rows), ["m-a", "m-b"])
        self.assertEqual(rows[1]["mmr"]["redundancy"], 1.0)


class MmrContractTests(unittest.TestCase):
    def test_the_budget_and_k_survive_diversity(self):
        pool = redundant_pool() + [
            relic("long", "lisbon tram 28 " * 40, created_at=NOW - 5)
        ]
        selected, candidates = retrieve_with_candidates(
            pool, "lisbon tram 28", NOW, k=2, max_chars=100, fusion=True,
            mmr_lambda=0.7,
        )
        self.assertLessEqual(sum(len(memory.text) for memory in selected), 100)
        self.assertLessEqual(len(selected), 2)
        chosen = [row for row in candidates if row["selected"]]
        self.assertTrue(chosen)
        self.assertTrue(all(row["mmr"] is not None for row in chosen))

    def test_the_candidate_payload_is_null_when_mmr_is_off(self):
        _, candidates = retrieve_with_candidates(
            redundant_pool(), "lisbon tram 28", NOW, k=3, fusion=True
        )
        self.assertTrue(all(row["mmr"] is None for row in candidates))

    def test_the_payload_names_every_ranked_signal(self):
        _, candidates = retrieve_with_candidates(
            redundant_pool(), "lisbon tram 28", NOW, k=3, fusion=True,
            mmr_lambda=0.7,
        )
        top = candidates[0]
        for field in ("reason", "components", "matched_terms", "fusion", "mmr"):
            self.assertIn(field, top)
        self.assertEqual(
            set(top["mmr"]),
            {"version", "lambda", "top_n", "relevance", "redundancy", "score", "rank"},
        )
        self.assertIsNotNone(top["fusion"]["ranks"]["lexical"])

    def test_resolution_accepts_the_edges_and_refuses_the_rest(self):
        for value in (None, "", "off", " OFF "):
            self.assertIsNone(resolve_mmr_lambda(value))
        self.assertEqual(resolve_mmr_lambda("0"), 0.0)
        self.assertEqual(resolve_mmr_lambda("1"), 1.0)
        self.assertEqual(resolve_mmr_lambda("0.7"), 0.7)
        for value in ("-0.1", "1.1", "abc", "nan", "inf"):
            with self.subTest(value=value):
                with self.assertRaises(ValueError) as caught:
                    resolve_mmr_lambda(value)
                self.assertIn(MMR_ENV, str(caught.exception))

    def test_the_service_reads_the_switch_once(self):
        from lares.app import App

        with mock.patch.dict(os.environ, {MMR_ENV: "0.7"}):
            app = App()
        self.assertEqual(app.mmr_lambda, 0.7)
        self.assertIsNone(App().mmr_lambda)
