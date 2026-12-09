"""P15a-1: BM25 + reciprocal-rank fusion. The bottom fixture reports recall@k
and nDCG@k for the legacy quality ranking and for the fused ranking.
"""

import math
import unittest

from lares.embeddings import DeterministicEmbedder
from lares.memory import (
    FUSION_VERSION,
    RRF_K,
    Memory,
    bm25_scores,
    rank_candidates,
    retrieve_with_candidates,
    tokens,
)

NOW = 1_800_000_000.0


def relic(memory_id, text, *, importance=0.5, created_at=NOW):
    return Memory(
        id=memory_id,
        kind="fact",
        text=text,
        importance=importance,
        created_at=created_at,
    )


class Bm25Tests(unittest.TestCase):
    def test_a_rare_term_outweighs_a_common_one(self):
        documents = {"rare": tokens("The Lisbon tram route")}
        documents.update({"c%d" % i: tokens("Lisbon traffic") for i in range(9)})
        scores = bm25_scores(documents, {"lisbon", "tram", "route"})
        self.assertGreater(scores["rare"], scores["c0"])

    def test_idf_comes_from_the_pool_not_a_global_corpus(self):
        document = tokens("harbour festival")
        alone = bm25_scores({"m": document}, {"harbour"})
        crowded = bm25_scores(
            {"m": document, **{"f%d" % i: tokens("harbour") for i in range(20)}},
            {"harbour"},
        )
        self.assertGreater(alone["m"], crowded["m"])


class FusionRankingTests(unittest.TestCase):
    def _pool(self):
        lexical = relic("mlex", "alpha noise", importance=0.0, created_at=NOW - 864000)
        important = relic("mimp", "unrelated lamp", importance=1.0)
        fillers = [
            relic("mf%d" % i, "filler number %d" % i, importance=0.1)
            for i in range(4)
        ]
        return [important] + fillers + [lexical]

    def test_fusion_promotes_a_lexical_match_over_pure_importance(self):
        pool = self._pool()
        legacy = rank_candidates(pool, "alpha beta", NOW, k=1)
        fused = rank_candidates(pool, "alpha beta", NOW, k=1, fusion=True)
        self.assertEqual(legacy[0]["memory_id"], "mimp")
        self.assertEqual(fused[0]["memory_id"], "mlex")

    def test_the_receipt_names_every_signal_and_its_rank(self):
        rows = rank_candidates(self._pool(), "alpha beta", NOW, k=3, fusion=True)
        fusion = rows[0]["fusion"]
        self.assertEqual((fusion["version"], fusion["k"]), (FUSION_VERSION, RRF_K))
        self.assertEqual(fusion["ranks"]["lexical"], 1)
        self.assertGreater(fusion["bm25"], 0.0)
        self.assertAlmostEqual(
            fusion["rrf"], sum(fusion["signals"].values()), places=6
        )
        missing = next(row for row in rows if row["memory_id"] == "mimp")
        self.assertIsNone(missing["fusion"]["ranks"]["lexical"])

    def test_fusion_off_keeps_the_legacy_payload_shape(self):
        rows = rank_candidates(self._pool(), "alpha beta", NOW, k=2)
        self.assertTrue(all(row["fusion"] is None for row in rows))
        self.assertNotIn("bm25", rows[0]["components"])

    def test_equal_scores_tie_break_on_created_at_then_id(self):
        first = relic("m-b", "same text", created_at=NOW - 5)
        second = relic("m-a", "same text", created_at=NOW - 5)
        for pool in ([first, second], [second, first]):
            rows = rank_candidates(pool, "same", NOW, k=2, fusion=True)
            self.assertEqual([row["memory_id"] for row in rows], ["m-a", "m-b"])

    def test_dense_adds_a_rank_only_when_a_vector_exists(self):
        embedder = DeterministicEmbedder(dim=32)
        lexical = relic("mtext", "harbour lantern", importance=0.0)
        vector = relic("mvec", "zzz unrelated", importance=0.0)
        selected, rows = retrieve_with_candidates(
            [lexical, vector],
            "harbour lantern",
            NOW,
            k=2,
            query_embedding=embedder.embed(["harbour lantern"])[0],
            embeddings={vector.id: embedder.embed(["zzz unrelated"])[0]},
            fusion=True,
        )
        by_id = {row["memory_id"]: row for row in rows}
        self.assertIsNotNone(by_id["mvec"]["fusion"]["ranks"]["dense"])
        self.assertIsNone(by_id["mvec"]["fusion"]["ranks"]["lexical"])
        self.assertEqual(len(selected), 2)


FIXTURE = (
    {
        "query": "lisbon tram route",
        "gold": (
            "The Lisbon tram route passes the bakery where we met, and the "
            "number 28 stops right there."
        ),
        "distractors": [
            "The Lisbon tram timetable is confusing.",
            "Route 28 stops in Lisbon.",
            "A bakery opened downtown.",
        ],
    },
    {
        "query": "sourdough starter feeding",
        "gold": (
            "Feed the sourdough starter every morning with a spoonful of rye "
            "flour and a little warm water."
        ),
        "distractors": [
            "Sourdough starter maintenance schedule.",
            "The starter motor needs a feed of oil.",
            "Morning light in the kitchen.",
        ],
    },
)


def _rows(case, fusion):
    pool = [relic("gold", case["gold"], importance=0.4)] + [
        relic("d%d" % i, text, importance=0.4)
        for i, text in enumerate(case["distractors"])
    ]
    return rank_candidates(pool, case["query"], NOW, k=4, fusion=fusion)


def _metrics(fusion):
    rows = [_rows(case, fusion) for case in FIXTURE]
    recall = sum(row[0]["memory_id"] == "gold" for row in rows) / len(rows)
    ndcg = 0.0
    for ranked in rows:
        for index, row in enumerate(ranked[:3]):
            if row["memory_id"] == "gold":
                ndcg += 1.0 / math.log2(index + 2)
    return recall, ndcg / len(rows)


class RecallFixtureTests(unittest.TestCase):
    def test_fusion_improves_recall_without_lowering_ndcg(self):
        legacy_recall, legacy_ndcg = _metrics(False)
        fused_recall, fused_ndcg = _metrics(True)
        message = "legacy recall@1 %.3f nDCG@3 %.3f -> fused %.3f / %.3f" % (
            legacy_recall,
            legacy_ndcg,
            fused_recall,
            fused_ndcg,
        )
        self.assertGreaterEqual(fused_recall, legacy_recall, message)
        self.assertGreater(fused_recall, legacy_recall, message)
        self.assertGreaterEqual(fused_ndcg, legacy_ndcg, message)


if __name__ == "__main__":
    unittest.main()
