import unittest

from lares.grounding import (
    AMBIGUOUS_FLOOR,
    SUPPORT_THRESHOLD,
    evaluate_grounding,
    format_grounding,
    ground_reply,
    is_claim,
    run_grounding_suite,
    split_sentences,
)


def candidate(memory_id, text, **overrides):
    record = {
        "memory_id": memory_id,
        "kind": "fact",
        "text": text,
        "text_truncated": False,
        "branch_id": "main",
        "source_turn": 1,
        "source_id": "msg_1",
        "status": "active",
        "rank": 1,
        "selected": True,
        "dropped_reason": None,
        "score": 0.9,
        "components": {
            "jaccard": 0.6,
            "dense": None,
            "graph": None,
            "relevance": 0.6,
            "importance": 0.7,
            "recency": 0.8,
            "trust": 0.8,
            "weights": {"relevance": 0.6, "importance": 0.25, "recency": 0.15},
            "score": 0.9,
        },
        "matched_terms": ["tea"],
        "reason": "matched 1 query term",
    }
    record.update(overrides)
    return record


class SentenceTests(unittest.TestCase):
    def test_split_keeps_terminal_punctuation_and_newlines(self):
        text = "First. Second! Third? 第四。\nFifth"
        self.assertEqual(
            split_sentences(text),
            ["First.", "Second!", "Third?", "第四。", "Fifth"],
        )

    def test_short_greetings_and_questions_are_not_claims(self):
        self.assertFalse(is_claim("I'm here."))
        self.assertFalse(is_claim("Tell me how today felt."))
        self.assertFalse(is_claim("Do you remember the tea?"))
        self.assertFalse(is_claim(""))
        self.assertTrue(is_claim("I remember you prefer tea over coffee."))


class GroundingTests(unittest.TestCase):
    def test_supported_claim_carries_the_candidate_score_breakdown(self):
        result = ground_reply(
            "I remember you prefer tea over coffee.",
            [candidate("mem_tea", "You prefer tea over coffee.")],
        )
        self.assertEqual(result["grounding"]["status"], "grounded")
        self.assertEqual(result["grounding"]["claims"], 1)
        self.assertEqual(result["grounding"]["supported"], 1)
        self.assertEqual(result["grounding"]["support_rate"], 1.0)
        self.assertEqual(len(result["grounding"]["decision_id"]), 64)
        self.assertEqual(len(result["grounding"]["input_hash"]), 64)
        self.assertEqual(result["grounding"]["policy"], "token-coverage")
        self.assertEqual(result["grounding"]["policy_version"], "1")
        sentence = result["grounding"]["sentences"][0]
        self.assertTrue(sentence["supported"])
        self.assertEqual(sentence["citations"][0]["role"], "primary")
        citation = result["citations"][0]
        self.assertEqual(citation["memory_id"], "mem_tea")
        self.assertEqual(citation["components"]["trust"], 0.8)
        self.assertEqual(citation["score"], 0.9)

    def test_unsupported_claim_is_flagged_and_cites_nothing(self):
        result = ground_reply(
            "You own three motorcycles in Osaka.",
            [candidate("mem_tea", "You prefer tea over coffee.")],
        )
        self.assertEqual(result["grounding"]["status"], "unsupported")
        self.assertEqual(result["citations"], [])
        sentence = result["grounding"]["sentences"][0]
        self.assertFalse(sentence["supported"])
        self.assertIn("no supporting relic", sentence["reason"])

    def test_partial_reply_reports_both_states(self):
        result = ground_reply(
            "You prefer tea over coffee. You own three motorcycles in Osaka.",
            [candidate("mem_tea", "You prefer tea over coffee.")],
        )
        self.assertEqual(result["grounding"]["status"], "partial")
        self.assertEqual(result["grounding"]["supported"], 1)
        self.assertEqual(result["grounding"]["unsupported"], 1)

    def test_two_relics_can_share_one_sentence_with_roles(self):
        result = ground_reply(
            "You prefer tea over coffee and moved to Kyoto last spring.",
            [
                candidate("mem_tea", "You prefer tea over coffee."),
                candidate("mem_city", "You moved to Kyoto last spring.", rank=2),
            ],
        )
        sentence = result["grounding"]["sentences"][0]
        self.assertTrue(sentence["supported"])
        self.assertEqual(
            [row["role"] for row in sentence["citations"]],
            ["primary", "supporting"],
        )
        self.assertEqual(
            {row["memory_id"] for row in sentence["citations"]},
            {"mem_tea", "mem_city"},
        )
        self.assertEqual(len(result["citations"]), 2)

    def test_only_selected_candidates_can_be_cited(self):
        result = ground_reply(
            "You prefer tea over coffee.",
            [
                candidate("mem_dropped", "You prefer tea over coffee.",
                          selected=False, dropped_reason="top_k")
            ],
        )
        self.assertEqual(result["grounding"]["status"], "unsupported")
        self.assertEqual(result["citations"], [])

    def test_ambiguous_band_uses_the_judge_and_rejects_unknown_ids(self):
        calls = []

        def judge(sentence, candidates):
            calls.append(sentence)
            return "mem_invented"

        result = ground_reply(
            "You prefer tea over coffee because you grew up in Kyoto.",
            [candidate("mem_tea", "You prefer tea over coffee.")],
            judge=judge,
        )
        self.assertEqual(len(calls), 1)
        self.assertEqual(result["grounding"]["status"], "unsupported")
        self.assertEqual(result["citations"], [])
        self.assertIn("unknown relic", result["grounding"]["sentences"][0]["reason"])

    def test_judge_can_attribute_an_ambiguous_sentence(self):
        def judge(sentence, candidates):
            return "mem_tea"

        result = ground_reply(
            "You prefer tea over coffee because you grew up in Kyoto.",
            [candidate("mem_tea", "You prefer tea over coffee.")],
            judge=judge,
        )
        sentence = result["grounding"]["sentences"][0]
        self.assertTrue(sentence["supported"])
        self.assertEqual(sentence["citations"][0]["memory_id"], "mem_tea")
        self.assertEqual(result["citations"][0]["memory_id"], "mem_tea")

    def test_judge_is_not_consulted_above_the_threshold(self):
        calls = []

        def judge(sentence, candidates):
            calls.append(sentence)
            return None

        ground_reply(
            "You prefer tea over coffee.",
            [candidate("mem_tea", "You prefer tea over coffee.")],
            judge=judge,
        )
        self.assertEqual(calls, [])

    def test_reply_without_claims_is_explicitly_marked(self):
        result = ground_reply("I'm here. Tell me how today felt.", [])
        self.assertEqual(result["grounding"]["status"], "no_claims")
        self.assertEqual(result["grounding"]["claims"], 0)
        self.assertEqual(result["citations"], [])


class LabelledSetTests(unittest.TestCase):
    def test_suite_meets_the_precision_gate(self):
        report = run_grounding_suite()
        self.assertGreater(report["cases"], 10)
        self.assertGreaterEqual(report["precision"], 0.8)
        self.assertTrue(report["passed"])
        self.assertEqual(report["false_negatives"], 0)

    def test_evaluate_reports_confusion_counts(self):
        cases = [
            {
                "sentence": "You prefer tea over coffee.",
                "candidates": [candidate("mem_tea", "You prefer tea over coffee.")],
                "expected_supported": True,
            },
            {
                "sentence": "You own three motorcycles in Osaka.",
                "candidates": [candidate("mem_tea", "You prefer tea over coffee.")],
                "expected_supported": False,
            },
        ]
        report = evaluate_grounding(cases)
        self.assertEqual(report["cases"], 2)
        self.assertEqual(report["supported"], 1)
        self.assertEqual(report["unsupported"], 1)
        self.assertEqual(report["precision"], 1.0)

    def test_format_renders_precision_and_failures(self):
        report = run_grounding_suite()
        rendered = format_grounding(report)
        self.assertIn("precision=", rendered)
        self.assertIn("PASS", rendered)

    def test_thresholds_are_ordered(self):
        self.assertLess(AMBIGUOUS_FLOOR, SUPPORT_THRESHOLD)


if __name__ == "__main__":
    unittest.main()
