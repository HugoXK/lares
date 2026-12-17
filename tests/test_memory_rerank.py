"""P15a-2 (#624): bounded rerank over the fused head, with a safe fallback."""

import math
import time
import unittest

from lares.memory import (
    RERANK_ENV,
    RERANK_TOP_N,
    RERANK_VERSION,
    LexicalReranker,
    Memory,
    RerankOutcome,
    build_reranker,
    rank_candidates,
    retrieve_with_candidates,
)

NOW = 1_800_000_000.0


def relic(memory_id, text, *, importance=0.5, created_at=NOW):
    return Memory(
        id=memory_id, kind="fact", text=text,
        importance=importance, created_at=created_at,
    )


class ByIdReranker:
    """Scores by text so a test controls the exact order."""

    name = "by-id"

    def __init__(self, scores, *, cost_micros=0):
        self.scores, self.cost_micros = scores, cost_micros

    def rerank(self, query, texts, *, timeout):
        return RerankOutcome(
            tuple(float(self.scores.get(text, 0.0)) for text in texts),
            self.cost_micros, self.name,
        )


class BoomReranker:
    name = "boom"

    def rerank(self, query, texts, *, timeout):
        raise RuntimeError("provider is down")


class SlowReranker:
    name = "slow"

    def rerank(self, query, texts, *, timeout):
        time.sleep(0.05)
        return RerankOutcome(tuple(1.0 for _ in texts))


class BadReranker:
    """Wrong length, or a non-finite score."""

    name = "bad"

    def __init__(self, score=1.0, length=1):
        self.score, self.length = score, length

    def rerank(self, query, texts, *, timeout):
        return RerankOutcome(tuple(self.score for _ in range(self.length)))


class LexicalRerankerTests(unittest.TestCase):
    def test_an_exact_phrase_outranks_partial_coverage(self):
        outcome = LexicalReranker().rerank(
            "alpha beta", ["alpha beta", "alpha", "gamma"]
        )
        self.assertGreater(outcome.scores[0], outcome.scores[1])
        self.assertGreater(outcome.scores[1], outcome.scores[2])
        self.assertEqual((outcome.cost_micros, outcome.model), (0, "lexical-overlap"))

    def test_a_cjk_bigram_is_rewarded(self):
        outcome = LexicalReranker().rerank("家灵", ["家灵在这里", "别的"])
        self.assertGreater(outcome.scores[0], outcome.scores[1])


class RerankIntegrationTests(unittest.TestCase):
    def _pool(self):
        return [
            relic("first", "alpha beta", importance=1.0),
            relic("second", "alpha only", created_at=NOW - 10),
            relic("third", "gamma", created_at=NOW - 20),
        ]

    def _order(self, **kwargs):
        rows = rank_candidates(self._pool(), "alpha beta", NOW, k=3, fusion=True, **kwargs)
        return [row["memory_id"] for row in rows], rows

    def test_a_reranker_reorders_the_head_and_records_its_cost(self):
        order, rows = self._order(
            rerank=ByIdReranker(
                {"gamma": 9.0, "alpha only": 5.0, "alpha beta": 1.0}, cost_micros=17
            )
        )
        self.assertEqual(order, ["third", "second", "first"])
        top = rows[0]["rerank"]
        self.assertEqual(
            (top["status"], top["version"], top["model"], top["rank"], top["score"]),
            ("reranked", RERANK_VERSION, "by-id", 1, 9.0),
        )
        self.assertTrue(all(row["rerank"]["cost_micros"] == 17 for row in rows))

    def test_only_the_head_is_reranked(self):
        pool = [relic("m%d" % index, "text %d alpha" % index) for index in range(5)]
        rows = rank_candidates(
            pool, "alpha", NOW, k=5, fusion=True,
            rerank=ByIdReranker({}), rerank_top_n=2,
        )
        self.assertEqual([row["rerank"]["status"] for row in rows],
                         ["reranked", "reranked"] + ["outside_window"] * 3)
        self.assertEqual([row["rerank"]["rank"] for row in rows[2:]], [None] * 3)
        self.assertEqual(rows[0]["rerank"]["top_n"], 2)
        self.assertGreater(RERANK_TOP_N, 0)

    def test_provider_failure_or_timeout_restores_the_fused_order(self):
        fused, _ = self._order()
        for reranker, timeout, reason in (
            (BoomReranker(), 0.25, "RuntimeError"),
            (SlowReranker(), 0.001, "TimeoutError"),
        ):
            with self.subTest(reranker=reranker.name):
                order, rows = self._order(rerank=reranker, rerank_timeout=timeout)
                self.assertEqual(order, fused)
                self.assertTrue(all(row["rerank"]["status"] == "fallback" for row in rows))
                self.assertIn(reason, rows[0]["rerank"]["reason"])

    def test_a_wrong_length_or_non_finite_answer_is_refused(self):
        for reranker in (
            BadReranker(length=1), BadReranker(score=float("nan"), length=3)
        ):
            with self.subTest(score=reranker.score):
                _, rows = self._order(rerank=reranker)
                self.assertTrue(all(row["rerank"]["status"] == "fallback" for row in rows))
                self.assertIn("RerankError", rows[0]["rerank"]["reason"])
                self.assertTrue(
                    all(row["rerank"]["score"] is None
                        or math.isfinite(row["rerank"]["score"]) for row in rows)
                )

    def test_the_candidate_payload_carries_the_receipt_and_selection(self):
        selected, candidates = retrieve_with_candidates(
            self._pool(), "alpha beta", NOW, k=2, fusion=True,
            rerank=LexicalReranker(),
        )
        self.assertTrue(selected)
        self.assertTrue(all("rerank" in candidate for candidate in candidates))
        chosen = [candidate for candidate in candidates if candidate["selected"]]
        self.assertTrue(chosen)
        self.assertTrue(all(c["rerank"]["status"] == "reranked" for c in chosen))

    def test_no_reranker_keeps_the_old_payload_shape(self):
        _, rows = retrieve_with_candidates(self._pool(), "alpha", NOW, k=2, fusion=True)
        self.assertTrue(all(row["rerank"] is None for row in rows))


class RerankerSelectionTests(unittest.TestCase):
    def test_off_lexical_and_an_unknown_mode(self):
        for value in (None, "", "off", " OFF "):
            self.assertIsNone(build_reranker(value))
        self.assertIsInstance(build_reranker("lexical"), LexicalReranker)
        with self.assertRaises(ValueError) as caught:
            build_reranker("cross-encoder")
        self.assertIn(RERANK_ENV, str(caught.exception))

