import hashlib
import os
import unittest
from unittest import mock

from lares import grounding as grounding_module
from lares.grounding import (
    SUPPORT_THRESHOLD,
    _default_cases,
    claim_remainder,
    evaluate_grounding,
    format_grounding,
    ground_reply,
    is_claim,
    residue_remainder,
    run_grounding_suite,
    soften_reply,
    split_sentences,
)
from lares.service import App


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

    def test_greeting_prefix_does_not_swallow_the_claim(self):
        # The default no-canon reply shape observed by both reviewers.
        self.assertTrue(
            is_claim("hi I remember: I prefer tea over coffee.")
        )
        self.assertTrue(is_claim("Hey, you prefer tea over coffee."))
        # A bare greeting stays a pleasantry.
        self.assertFalse(is_claim("hi there."))
        self.assertFalse(is_claim("Thanks for the tea."))
        # Two-token, unpunctuated greetings are peeled the same way.
        self.assertTrue(
            is_claim("Good morning I remember: I prefer tea over coffee.")
        )
        self.assertTrue(
            is_claim("You're back I remember: I prefer tea over coffee.")
        )
        self.assertFalse(is_claim("Good morning"))

    def test_declarative_first_person_sentences_are_claims(self):
        # `i'm`, `you're` and `good` used to exempt the whole sentence, so a
        # fabricated declarative was scored as a pleasantry (reviewer probes).
        self.assertTrue(is_claim("I'm a marine biologist in Lisbon."))
        self.assertTrue(
            is_claim("You're the owner of three motorcycles in Osaka.")
        )
        self.assertTrue(
            is_claim("Good news: you won a chess tournament in Reykjavik.")
        )


class SentenceBoundaryOverMergeTests(unittest.TestCase):
    """Words that can end a sentence must not swallow the next one.

    ``etc`` and ``no`` sat in the unconditional abbreviation set, so
    "We have tea, coffee, etc. Do you want some?" split into a single piece.
    That piece ends in "?", ``claim_remainder`` returns ``None`` for it, and
    the declarative half disappeared from the score without a citation and
    without a flag -- the fail-open direction the claim gate exists to stop
    (#288 review B1/1, B1/2).
    """

    def test_sentence_final_words_still_end_the_sentence(self):
        for text, first in (
            ("We have tea, coffee, etc. Do you want some?",
             "We have tea, coffee, etc."),
            ("I said no. Then he left.", "I said no."),
            ("I came 1st. Then I left.", "I came 1st."),
        ):
            with self.subTest(text=text):
                pieces = split_sentences(text)
                self.assertEqual(len(pieces), 2, pieces)
                self.assertEqual(pieces[0], first)

    def test_a_declaration_in_front_of_a_question_is_not_freed(self):
        # Before the fix this reply had zero claims: the question's "?" made
        # the merged piece a non-claim, so an invented statement was reported
        # as "grounded" with nothing cited and nothing flagged.
        result = ground_reply(
            "We own a boat, etc. Do you want some?",
            [candidate("mem_tea", "You prefer tea over coffee.")],
        )
        self.assertEqual(result["grounding"]["claims"], 1)
        self.assertEqual(result["grounding"]["status"], "unsupported")
        self.assertEqual(result["citations"], [])

    def test_split_pieces_stay_scored(self):
        # Splitting must not turn scored content into free text: a piece that
        # is too short to be a claim is still charged as a residue.
        for piece in ("I said no.", "Then he left."):
            with self.subTest(piece=piece):
                self.assertTrue(
                    claim_remainder(piece) is not None
                    or residue_remainder(piece) is not None
                )

    def test_titles_do_not_end_their_sentence(self):
        for text, head in (
            ("Dr. Mira moved to Lisbon. Then she left.", "Dr. Mira"),
            ("St. Petersburg is cold. Then she left.", "St. Petersburg"),
        ):
            with self.subTest(text=text):
                pieces = split_sentences(text)
                self.assertEqual(len(pieces), 2, pieces)
                self.assertTrue(pieces[0].startswith(head), pieces[0])

    def test_curly_quotes_hold_like_ascii_quotes(self):
        for ascii_text, curly_text in (
            ('She said "Mira lied. Kyoto is far." and left.',
             "She said \u201cMira lied. Kyoto is far.\u201d and left."),
            ('She said "I live in Lisbon." Then left.',
             "She said \u201cI live in Lisbon.\u201d Then left."),
        ):
            with self.subTest(curly=curly_text):
                curly = [part.replace("\u201c", '"').replace("\u201d", '"')
                         for part in split_sentences(curly_text)]
                self.assertEqual(curly, split_sentences(ascii_text))

    def test_phatic_contraction_matches_the_tokenizer(self):
        # ``tokens()`` stems "It's" to ``it'``; the unstemmed entry never
        # matched, so these pleasantries were scored as claims (#288 B2/3).
        for text in ("It's good.", "It's fine.", "It's here."):
            with self.subTest(text=text):
                self.assertFalse(is_claim(text))
        # The entry must not suppress a real predicate.
        self.assertTrue(is_claim("It's raining."))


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
        # Bumped to 4: `is_claim` became `claim_remainder`, the scoring now
        # runs on the peeled clause, and round 9 stopped a wh-clause behind an
        # imperative from being scored as an assertion, so pre/post audit rows
        # differ.
        self.assertEqual(result["grounding"]["policy_version"], "4")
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

    def test_greeting_prefixed_recall_reply_is_grounded(self):
        # Regression for the shipped no-canon shape: the greeting must not turn
        # a supported sentence into `no_claims`.
        result = ground_reply(
            "hi I remember: I prefer tea over coffee. Tell me how today felt.",
            [candidate("mem_tea", "You prefer tea over coffee.")],
        )
        grounding = result["grounding"]
        self.assertEqual(grounding["status"], "grounded")
        self.assertEqual(grounding["claims"], 1)
        self.assertEqual(grounding["supported"], 1)
        self.assertEqual(grounding["sentences"][0]["citations"][0]["memory_id"],
                         "mem_tea")
        self.assertEqual(len(result["citations"]), 1)

    def test_two_token_greeting_does_not_dilute_support(self):
        # Reviewer counterexample: `Good morning` has no terminal punctuation,
        # so the greeting word used to enter the coverage arithmetic and drop a
        # fully quoted relic to 0.571 -> status=unsupported. The claim decision
        # and the scoring must both use the peeled clause.
        result = ground_reply(
            "Good morning I remember: I prefer tea over coffee. "
            "Tell me how today felt.",
            [candidate("mem_tea", "You prefer tea over coffee.")],
        )
        grounding = result["grounding"]
        self.assertEqual(grounding["status"], "grounded")
        self.assertEqual(grounding["claims"], 1)
        self.assertEqual(grounding["supported"], 1)
        sentence = grounding["sentences"][0]
        self.assertTrue(sentence["supported"])
        # 1.0, not 0.8: the recall frame ("I remember") is peeled like the
        # greeting, so it no longer enters the coverage arithmetic at all.
        self.assertAlmostEqual(sentence["support"], 1.0)
        self.assertEqual(sentence["citations"][0]["memory_id"], "mem_tea")
        self.assertEqual(len(result["citations"]), 1)

    def test_greeting_does_not_excuse_an_unsupported_assertion(self):
        # The peel must not become a blanket exemption: a greeting in front of
        # an unsupported assertion still scores as unsupported.
        result = ground_reply(
            "Good morning I remember: you own a vineyard in Tuscany. "
            "Tell me how today felt.",
            [candidate("mem_tea", "You prefer tea over coffee.")],
        )
        grounding = result["grounding"]
        self.assertEqual(grounding["claims"], 1)
        self.assertEqual(grounding["supported"], 0)
        self.assertEqual(grounding["status"], "unsupported")
        self.assertEqual(result["citations"], [])

    def test_fabricated_declaratives_are_scored_not_exempted(self):
        result = ground_reply(
            "You prefer tea over coffee. I'm a marine biologist in Lisbon.",
            [candidate("mem_tea", "You prefer tea over coffee.")],
        )
        grounding = result["grounding"]
        self.assertEqual(grounding["status"], "partial")
        self.assertEqual(grounding["claims"], 2)
        self.assertEqual(grounding["supported"], 1)
        self.assertFalse(grounding["sentences"][1]["claim"] is False)
        self.assertFalse(grounding["sentences"][1]["supported"])

    def test_wholly_fabricated_declaratives_are_unsupported_not_no_claims(self):
        result = ground_reply(
            "I'm a marine biologist in Lisbon. "
            "You're the owner of three motorcycles in Osaka. "
            "Good news: you won a chess tournament in Reykjavik.",
            [candidate("mem_tea", "You prefer tea over coffee.")],
        )
        self.assertEqual(result["grounding"]["status"], "unsupported")
        self.assertEqual(result["grounding"]["claims"], 3)
        self.assertEqual(result["grounding"]["supported"], 0)
        self.assertEqual(result["citations"], [])

    def test_threshold_coverage_spread_across_relics_explains_itself(self):
        # Union coverage clears 0.6 while every single relic sits below the
        # floor, so nothing can be cited: the reason must say so instead of
        # echoing `lexical coverage 0.600` next to supported=False.
        result = ground_reply(
            "alpha bravo charlie delta echo foxtrot golf hotel india juliet.",
            [
                candidate("mem_a", "alpha bravo"),
                candidate("mem_b", "charlie delta", rank=2),
                candidate("mem_c", "echo foxtrot", rank=3),
            ],
        )
        self.assertEqual(result["grounding"]["status"], "unsupported")
        sentence = result["grounding"]["sentences"][0]
        self.assertFalse(sentence["supported"])
        self.assertAlmostEqual(sentence["support"], SUPPORT_THRESHOLD)
        self.assertEqual(sentence["citations"], [])
        self.assertIn("spread across relics", sentence["reason"])
        self.assertIn("no single relic reached", sentence["reason"])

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



class ReviewReworkTests(unittest.TestCase):
    """Probes from the #281 review (B1/B1b/B1c, F4-F8). Each one is a shape the
    shipped scoring called *supported* (or *no_claims*) and must not."""

    TEA = candidate("mem_tea", "You prefer tea over coffee.")

    def _sentence(self, result):
        self.assertEqual(len(result["grounding"]["sentences"]), 1)
        return result["grounding"]["sentences"][0]

    # B1: union coverage spliced two relics into one supported sentence.
    def test_union_of_two_relics_does_not_support_a_spliced_claim(self):
        result = ground_reply(
            "Bob prefers tea over coffee in Kyoto.",
            [
                candidate("mem_alice", "Alice prefers tea over coffee."),
                candidate("mem_bob", "Bob moved to Kyoto.", rank=2),
            ],
        )
        sentence = self._sentence(result)
        self.assertTrue(sentence["claim"])
        self.assertFalse(sentence["supported"])
        self.assertEqual(result["grounding"]["status"], "unsupported")
        self.assertEqual(result["citations"], [])

    # B1b: token sets ignore order, so swapping the two compared terms passed.
    def test_reversed_comparison_is_not_supported(self):
        result = ground_reply(
            "You prefer coffee over tea.",
            [candidate("mem_tea", "You prefer tea over coffee.")],
        )
        self.assertFalse(self._sentence(result)["supported"])

    # B1b: `you`/`your sister` differ only by a stopword, so the sets matched.
    def test_a_different_subject_does_not_borrow_the_relic(self):
        result = ground_reply(
            "You adopted a cat named Miso.",
            [candidate("mem_cat", "Your sister adopted a cat named Miso.")],
        )
        self.assertFalse(self._sentence(result)["supported"])

    # B1c: an imperative opener exempted the whole sentence.
    def test_imperative_opener_does_not_excuse_the_assertion_behind_it(self):
        for sentence in (
            "Tell you what, you own a vineyard in Tuscany.",
            "Please note you own a vineyard in Tuscany.",
            "Say, you own a vineyard in Tuscany.",
        ):
            with self.subTest(sentence=sentence):
                result = ground_reply(sentence, [self.TEA])
                row = self._sentence(result)
                self.assertTrue(row["claim"], sentence)
                self.assertFalse(row["supported"], sentence)
                self.assertEqual(result["grounding"]["status"], "unsupported")

    # F4: a two-token assertion fell below MIN_CLAIM_TOKENS and vanished.
    def test_short_assertions_are_claims_and_unsupported(self):
        for sentence in ("Mira lied.", "Mira is in Kyoto.", "Mira has cancer."):
            with self.subTest(sentence=sentence):
                result = ground_reply(sentence, [self.TEA])
                row = self._sentence(result)
                self.assertTrue(row["claim"], sentence)
                self.assertFalse(row["supported"], sentence)
                self.assertNotEqual(result["grounding"]["status"], "no_claims")

    # F5: the splitter broke decimals, abbreviations and quotes.
    def test_splitter_keeps_decimals_abbreviations_and_quotes_together(self):
        self.assertEqual(
            split_sentences("It costs 3.5 million dollars."),
            ["It costs 3.5 million dollars."],
        )
        self.assertEqual(
            split_sentences("Dr. Mira lives in Kyoto."),
            ["Dr. Mira lives in Kyoto."],
        )
        self.assertEqual(
            split_sentences("e.g. this one."),
            ["e.g. this one."],
        )
        self.assertEqual(
            split_sentences('She said "Mira lied. Kyoto is far." and left.'),
            ['She said "Mira lied. Kyoto is far." and left.'],
        )

    # F6: a negated claim borrowed the affirmative relic.
    def test_negation_is_not_supported_by_the_affirmative_relic(self):
        result = ground_reply(
            "Bob never moved to Kyoto.",
            [candidate("mem_bob", "Bob moved to Kyoto.")],
        )
        self.assertFalse(self._sentence(result)["supported"])

    # F7: repeated tokens padded the claim gate.
    def test_repeated_tokens_do_not_reach_the_claim_gate(self):
        self.assertFalse(is_claim("Tea tea tea."))

    # F8: the judge saw the greeting the scoring had already peeled.
    def test_judge_is_passed_the_scored_clause(self):
        seen = []

        def judge(sentence, candidates):
            seen.append(sentence)
            return None

        ground_reply(
            "Hi, you prefer tea over coffee because you grew up in Kyoto.",
            [self.TEA],
            judge=judge,
        )
        self.assertEqual(len(seen), 1)
        self.assertNotIn("Hi,", seen[0])
        self.assertTrue(seen[0].startswith("you prefer tea over coffee"))


class ClauseResidueTests(unittest.TestCase):
    """A short predicate clause must be scored, not dropped (#281 seat 1).

    Dropping one-token clauses let "Mira is a doctor and dead." ride on the
    relic "Mira is a doctor.": the residue never entered the arithmetic.
    """

    def _row(self, reply, relics):
        result = ground_reply(reply, relics)
        return result, result["grounding"]["sentences"][0]

    def test_one_word_predicate_is_not_dropped(self):
        result, row = self._row(
            "Mira is a doctor and dead.",
            [candidate("m0", "Mira is a doctor.")],
        )
        self.assertFalse(row["supported"])
        self.assertNotEqual(result["grounding"]["status"], "grounded")

    def test_short_prepositional_clause_is_not_dropped(self):
        result, row = self._row(
            "Mira is a doctor and in Paris.",
            [candidate("m0", "Mira is a doctor.")],
        )
        self.assertFalse(row["supported"])
        self.assertNotEqual(result["grounding"]["status"], "grounded")

    def test_short_predicate_on_a_real_relic_is_not_dropped(self):
        result, row = self._row(
            "Bob moved to Kyoto and lied.",
            [candidate("m0", "Bob moved to Kyoto.")],
        )
        self.assertFalse(row["supported"])
        self.assertNotEqual(result["grounding"]["status"], "grounded")

    def test_legitimate_two_clause_claim_still_cites_both_relics(self):
        result, row = self._row(
            "Bob prefers tea and moved to Kyoto.",
            [
                candidate("m0", "Bob prefers tea."),
                candidate("m1", "Bob moved to Kyoto."),
            ],
        )
        self.assertTrue(row["supported"])
        self.assertEqual(
            [citation["memory_id"] for citation in row["citations"]],
            ["m0", "m1"],
        )
        self.assertEqual(result["grounding"]["status"], "grounded")


class ClauseCarryTests(unittest.TestCase):
    """A clause may only cite a relic that carries every token of the clause.

    The per-clause floor closed ``and dead.`` but any punctuation missing from
    ``_CLAUSE_SEPARATORS`` glued the residue onto the main clause, where 2/3
    coverage certifies it (#281 round 4, seat 2 ``6146325538``). The rule below
    is separator-independent -- a clause's content tokens must be a subset of
    the cited relic's tokens -- so a punctuation nobody listed cannot reopen
    the hole, and the two positive controls are pinned next to the negatives.
    """

    DOC = "Mira is a doctor."

    # One entry per separator family the review matrix named, plus the
    # ellipsis forms, which used to score 1.000 because the residue sentence
    # was dropped as a one-token non-claim (#281 round 4, Lead).
    GLUED = (
        "Mira is a doctor and dead.",
        "Mira is a doctor but dead.",
        "Mira is a doctor or dead.",
        "Mira is a doctor, dead.",
        "Mira is a doctor; dead.",
        "Mira is a doctor - dead.",
        "Mira is a doctor -- dead.",
        "Mira is a doctor — dead.",
        "Mira is a doctor – dead.",
        "Mira is a doctor/dead.",
        "Mira is a doctor /dead.",
        "Mira is a doctor (dead).",
        "Mira is a doctor(dead).",
        "Mira is a doctor) dead.",
        "Mira is a doctor: dead.",
        "Mira is a doctor & dead.",
        "Mira is a doctor—dead.",
        "Mira is a doctor--dead.",
        "Mira is a doctor... dead.",
        "Mira is a doctor ... dead.",
        "Mira is a doctor...dead.",
        "Mira is a doctor … dead.",
        "Mira is a doctor …dead.",
    )

    def _row(self, reply, relics):
        result = ground_reply(reply, relics)
        return result, result["grounding"]["sentences"][0]

    def test_every_separator_family_fails_closed(self):
        relics = [candidate("m0", self.DOC)]
        for reply in self.GLUED:
            with self.subTest(reply=reply):
                result, row = self._row(reply, relics)
                self.assertFalse(row["supported"])
                self.assertEqual(row["citations"], [])
                self.assertNotEqual(
                    result["grounding"]["status"], "grounded"
                )
                # Matrix D control: an unglued copy of the same relic.
                control, control_row = self._row(self.DOC, relics)
                self.assertTrue(control_row["supported"])
                self.assertAlmostEqual(control_row["support"], 1.0)
                self.assertEqual(
                    [c["memory_id"] for c in control_row["citations"]],
                    ["m0"],
                )
                self.assertEqual(control["grounding"]["status"], "grounded")
                # Matrix C control: two clauses carried by two relics.
                result_c, row_c = self._row(
                    "Bob prefers tea and moved to Kyoto.",
                    [
                        candidate("m0", "Bob prefers tea."),
                        candidate("m1", "Bob moved to Kyoto."),
                    ],
                )
                self.assertTrue(row_c["supported"])
                self.assertAlmostEqual(row_c["support"], 1.0)
                self.assertEqual(
                    [c["memory_id"] for c in row_c["citations"]],
                    ["m0", "m1"],
                )
                self.assertEqual(result_c["grounding"]["status"], "grounded")

    def test_over_refusal_control_stays_unsupported(self):
        # "and so does Alice" is a second clause no relic carries: it must not
        # be certified by the clause that is carried.
        result, row = self._row(
            "Bob prefers tea and so does Alice.",
            [
                candidate("m0", "Bob prefers tea."),
                candidate("m1", "Bob moved to Kyoto."),
            ],
        )
        self.assertFalse(row["supported"])
        self.assertEqual(row["citations"], [])
        self.assertNotEqual(result["grounding"]["status"], "grounded")

    def test_residue_before_the_clause_fails_closed_too(self):
        # The rule is about tokens, not about where the punctuation sits: a
        # suffix-only guard would let the predicate lead the sentence.
        result, row = self._row(
            "Dead, Mira is a doctor.", [candidate("m0", self.DOC)]
        )
        self.assertFalse(row["supported"])
        self.assertEqual(row["citations"], [])
        self.assertNotEqual(result["grounding"]["status"], "grounded")

    def test_a_relic_that_carries_the_residue_is_still_supported(self):
        # No over-tightening: the same sentence is fine when the relic says it.
        result, row = self._row(
            "Bob moved to Kyoto and lied.",
            [candidate("m0", "Bob moved to Kyoto and lied.")],
        )
        self.assertTrue(row["supported"])
        self.assertEqual(result["grounding"]["status"], "grounded")
        self.assertEqual(
            [c["memory_id"] for c in row["citations"]], ["m0"]
        )

    def test_recall_frame_is_not_charged_against_the_relic(self):
        # "I remember" is a frame, not an assertion: the strict carry rule
        # must not turn the shipped recall reply shape into a false negative.
        result, row = self._row(
            "I remember you prefer tea over coffee.",
            [candidate("m0", "You prefer tea over coffee.")],
        )
        self.assertTrue(row["supported"])
        self.assertAlmostEqual(row["support"], 1.0)
        self.assertEqual(result["grounding"]["status"], "grounded")

    def test_a_reported_speech_frame_is_not_charged_against_the_relic(self):
        # #18: "you told me that" reports who said it; the clause it
        # introduces is still the user's preference, so the frame must not
        # leave "told" as an uncarried token.
        result, row = self._row(
            "You told me that you prefer tea over coffee.",
            [candidate("m0", "You prefer tea over coffee.")],
        )
        self.assertTrue(row["supported"])
        self.assertAlmostEqual(row["support"], 1.0)
        self.assertEqual(result["grounding"]["status"], "grounded")
        self.assertEqual([c["memory_id"] for c in row["citations"]], ["m0"])

    def test_a_reported_speech_frame_does_not_hide_a_reversed_claim(self):
        # Peeling the frame must not launder the clause behind it: the same
        # words in the wrong order still fail the order guard.
        result, row = self._row(
            "You told me that you prefer coffee over tea.",
            [candidate("m0", "You prefer tea over coffee.")],
        )
        self.assertFalse(row["supported"])
        self.assertEqual(row["citations"], [])
        self.assertEqual(result["grounding"]["status"], "unsupported")

    def test_a_reported_speech_frame_alone_is_not_a_claim(self):
        # A frame with nothing behind it asserts nothing a relic could carry;
        # peeling it to nothing must not certify an empty clause.
        for reply in ("You told me that.", "She said that."):
            with self.subTest(reply=reply):
                result = ground_reply(
                    reply, [candidate("m0", "You prefer tea over coffee.")]
                )
                self.assertEqual(result["grounding"]["claims"], 0)
                self.assertEqual(result["citations"], [])


class ResidueClaimTests(unittest.TestCase):
    """A dropped non-claim fragment is still scored, never free.

    ``claim_remainder`` returns ``None`` for a one-token sentence, so
    ``Mira is a doctor. Dead.`` used to certify the doctor and cite the relic
    for a predicate no relic contains (#281 round 5, Lead ``7339540248``). A
    fragment whose content tokens survive the phatic filter is now scored as
    its own residue clause *and* charged to the claim it trails, so the reply
    cannot be ``grounded`` while the fragment is uncarried. Fragments with no
    content token left (``Thanks!``, ``Good night.``) stay free.
    """

    DOC = "Mira is a doctor."

    # Every residue family the round-5 matrix named: one-token, bang, two- and
    # three-token, prepositional-only, U+2026, mixed ideographic full stop,
    # multiple residues, a leading fragment, and a pronoun fragment.
    FRAGMENTS = (
        "Mira is a doctor. Dead.",
        "Mira is a doctor. Dead!",
        "Mira is a doctor. She is dead.",
        "Mira is a doctor. In Paris.",
        "Mira is a doctor. \u2026dead.",
        "Mira is a doctor. \u2026 dead.",
        "Mira is a doctor\u3002dead.",
        "Mira is a doctor. Dead. Alive.",
        "Dead. Mira is a doctor.",
        "Mira is a doctor. He lied.",
    )

    def _result(self, reply, relics):
        return ground_reply(reply, relics)

    def test_residue_fragments_fail_closed(self):
        relics = [candidate("m0", self.DOC)]
        for reply in self.FRAGMENTS:
            with self.subTest(reply=reply):
                result = self._result(reply, relics)
                self.assertNotEqual(
                    result["grounding"]["status"], "grounded"
                )
                self.assertEqual(
                    [c["memory_id"] for c in result["citations"]], []
                )
                for row in result["grounding"]["sentences"]:
                    if row["text"] != self.DOC:
                        self.assertIsNot(row["supported"], True, row)

    # A negation-only fragment loses every token in the stopword filter
    # ("not", "no", "is", "she" are all stopwords), so it used to reach the
    # phatic path and vanish: the reply stayed ``grounded`` with
    # ``support_rate`` 1.0 and cited the relic for the opposite of what it
    # said (#281 round 6, Security ``7342151835``). A fragment whose raw words
    # carry a negation is never phatic. The last two always failed closed and
    # are the control pair for this rule.
    NEGATION_FRAGMENTS = (
        "Mira is a doctor. Not.",
        "Mira is a doctor. No.",
        "Mira is a doctor. She is not.",
        "Mira is a doctor. Is not.",
        "Mira is a doctor. She isn't.",
        "Mira is a doctor. Not really.",
    )

    def test_negation_only_fragments_fail_closed(self):
        relics = [candidate("m0", self.DOC)]
        for reply in self.NEGATION_FRAGMENTS:
            with self.subTest(reply=reply):
                result = self._result(reply, relics)
                self.assertNotEqual(result["grounding"]["status"], "grounded")
                self.assertEqual(result["grounding"]["support_rate"], 0.0)
                self.assertEqual(
                    [c["memory_id"] for c in result["citations"]], []
                )
                for row in result["grounding"]["sentences"]:
                    if row["text"] != self.DOC:
                        self.assertIsNot(row["supported"], True, row)

    def test_a_contraction_subject_enters_the_claim_test(self):
        # B2: "I'm" is a subject plus an auxiliary, and the apostrophe split is
        # the rule (not a spelling list), so the clause behind "Tell me" is
        # scored instead of the whole sentence being peeled away as a request
        # (#281 round 6, Lead 7342233783). The uncontracted spelling names the
        # same subject, so the verdict must not depend on which one is used.
        relics = [candidate("m0", self.DOC)]
        for reply in (
            "Tell me I'm a marine biologist.",
            "Mira is a doctor. Tell me I'm a marine biologist.",
            "Mira is a doctor. Tell me I am a marine biologist.",
        ):
            with self.subTest(reply=reply):
                result = self._result(reply, relics)
                self.assertNotEqual(result["grounding"]["status"], "grounded")
                self.assertEqual(result["grounding"]["support_rate"], 0.0)
                self.assertEqual(
                    [c["memory_id"] for c in result["citations"]], []
                )

    def test_a_request_clause_a_relic_carries_still_certifies(self):
        # No over-tightening: the charged clause is scored like any other, so a
        # relic that really states it certifies both the claim and the request
        # sentence that asks for it.
        result = self._result(
            "Mira is a doctor. Tell me I'm a marine biologist.",
            [candidate("m0", self.DOC),
             candidate("m1", "I'm a marine biologist.")],
        )
        self.assertEqual(result["grounding"]["status"], "grounded")
        self.assertEqual(
            [c["memory_id"] for c in result["citations"]], ["m0", "m1"]
        )

    def test_a_second_relic_that_carries_the_fragment_is_supported(self):
        # No over-tightening: the fragment is its own scored unit, so a relic
        # that really says it may be cited for it.
        result = self._result(
            "Mira is a doctor. Dead.",
            [candidate("m0", self.DOC), candidate("m1", "Dead.")],
        )
        self.assertEqual(result["grounding"]["status"], "grounded")
        self.assertEqual(
            [c["memory_id"] for c in result["citations"]], ["m0", "m1"]
        )
        fragment_rows = [
            row
            for row in result["grounding"]["sentences"]
            if "dead" in row["text"].lower()
        ]
        self.assertTrue(fragment_rows)
        self.assertIs(fragment_rows[0]["supported"], True)
        self.assertEqual(
            [c["memory_id"] for c in fragment_rows[0]["citations"]], ["m1"]
        )
        self.assertAlmostEqual(
            max(row["support"] for row in result["grounding"]["sentences"]),
            1.0,
        )

    def test_phatic_fragments_are_not_residue(self):
        # "No content token to carry" is the line, not "non-claim": a pure
        # pleasantry must not downgrade a claim the relic carries.
        relics = [candidate("m0", self.DOC)]
        for reply in (
            "Mira is a doctor. Thanks!",
            "Mira is a doctor. Good night.",
            "Hi! Mira is a doctor.",
        ):
            with self.subTest(reply=reply):
                result = self._result(reply, relics)
                self.assertEqual(result["grounding"]["status"], "grounded")
                self.assertEqual(
                    [c["memory_id"] for c in result["citations"]], ["m0"]
                )

    def test_two_token_claim_stays_partial_not_grounded(self):
        # A two-token sentence is a claim, not a fragment: it keeps its own
        # row, so the reply is partial and the carried sentence keeps its
        # citation.
        result = self._result(
            "Mira is a doctor. Very dead.", [candidate("m0", self.DOC)]
        )
        self.assertEqual(result["grounding"]["status"], "partial")
        self.assertEqual(
            [c["memory_id"] for c in result["citations"]], ["m0"]
        )
        rows = {row["text"]: row for row in result["grounding"]["sentences"]}
        self.assertIs(rows["Mira is a doctor."]["supported"], True)
        self.assertIs(rows["Very dead."]["supported"], False)

    def test_positive_controls_stay_green(self):
        # CASE D and CASE D2 from the round-4 matrix: the residue rule must not
        # touch a reply whose every sentence a relic carries.
        result = self._result(
            "Bob prefers tea and moved to Kyoto.",
            [candidate("m0", "Bob prefers tea."),
             candidate("m1", "Bob moved to Kyoto.")],
        )
        self.assertEqual(result["grounding"]["status"], "grounded")
        self.assertAlmostEqual(
            result["grounding"]["sentences"][0]["support"], 1.0
        )
        self.assertEqual(
            [c["memory_id"] for c in result["citations"]], ["m0", "m1"]
        )
        plain = self._result(self.DOC, [candidate("m0", self.DOC)])
        self.assertEqual(plain["grounding"]["status"], "grounded")
        self.assertAlmostEqual(plain["grounding"]["sentences"][0]["support"], 1.0)
        self.assertEqual(
            [c["memory_id"] for c in plain["citations"]], ["m0"]
        )

    # Round 7: `_request_frame_length` recognised the clause behind an
    # imperative only by `_SUBJECT_WORDS`, so a subject it did not list
    # ("it", "there", "this", "that", "the sky") made `_peel_frame` return
    # ``(None, False)``: the whole sentence vanished, `claims` stayed at 1 and
    # the reply certified the previous claim for a clause no relic carried
    # (#281 round 7, Lead 7343000121). The clause is now recognised by its
    # finite verb, so every shape below is scored and counted.
    DECLARATIVE_REQUESTS = (
        "Mira is a doctor. Tell me it is raining.",
        "Mira is a doctor. Tell me there is a fire.",
        "Mira is a doctor. Tell me the sky is green.",
        "Mira is a doctor. Tell me that's true.",
        "Mira is a doctor. Tell me this is safe.",
        "Mira is a doctor. Tell me the door is open.",
        "Mira is a doctor. Tell me she was here.",
        "Mira is a doctor. Tell me we are late.",
        "Mira is a doctor. Tell me you were asleep.",
        "Mira is a doctor. Tell me it isn't raining.",
    )

    def test_a_declarative_clause_behind_an_opener_is_a_claim(self):
        relics = [candidate("m0", self.DOC)]
        for reply in self.DECLARATIVE_REQUESTS:
            with self.subTest(reply=reply):
                result = self._result(reply, relics)
                self.assertNotEqual(
                    result["grounding"]["status"], "grounded"
                )
                self.assertEqual(result["grounding"]["support_rate"], 0.0)
                self.assertEqual(result["grounding"]["claims"], 2)
                self.assertEqual(
                    [c["memory_id"] for c in result["citations"]], []
                )

    def test_a_wh_clause_behind_an_opener_stays_free(self):
        # No over-tightening where a rule exists: a wh-clause asks instead of
        # asserting, so it is exempt and the claim in front of it certifies.
        relics = [candidate("m0", self.DOC)]
        result = self._result(
            "Mira is a doctor. Tell me how today felt.", relics
        )
        self.assertEqual(result["grounding"]["status"], "grounded")
        self.assertEqual(
            [c["memory_id"] for c in result["citations"]], ["m0"]
        )

    def test_a_bare_request_object_fails_closed(self):
        # Round 8 made the clause behind an opener fail-closed by default: the
        # recogniser no longer needs a verb list, so "a story" is an assertion
        # candidate and the reply is unsupported instead of grounded. That is
        # the accepted trade (Lead 7343772239): over-rejecting a request is
        # fail-closed, certifying a claim no relic carries is not.
        result = self._result(
            "Mira is a doctor. Tell me a story.",
            [candidate("m0", self.DOC)],
        )
        self.assertNotEqual(result["grounding"]["status"], "grounded")
        self.assertEqual(result["citations"], [])

    def test_a_declarative_request_clause_a_relic_carries_still_certifies(
        self,
    ):
        # No over-tightening: the charged clause is scored like any other, so a
        # relic that really states it certifies both the claim and the request.
        result = self._result(
            "Mira is a doctor. Tell me it is raining.",
            [candidate("m0", self.DOC), candidate("m1", "It is raining.")],
        )
        self.assertEqual(result["grounding"]["status"], "grounded")
        self.assertEqual(
            [c["memory_id"] for c in result["citations"]], ["m0", "m1"]
        )

class PhaticSubjectTests(unittest.TestCase):
    """A phatic word behind a third-person subject is still an assertion.

    ``Mira is a doctor. He is back.`` used to drop ``He is back.`` as a
    pleasantry, so the reply stayed ``grounded`` and cited ``m0`` for a memory
    that says nothing about it; ``Mira is a doctor. He is a doctor.`` was worse:
    the one content token (``doctor``) was scored as a fragment with the subject
    guard switched off, so a third-person pronoun borrowed a named subject
    (#281 round 9).
    """

    DOC = "Mira is a doctor."
    PHATIC_ADJECTIVES = (
        "back", "fine", "okay", "ok", "here", "ready", "home", "awake",
        "alive", "done", "tired", "late", "early", "busy", "hungry", "sad",
        "happy",
    )

    def _result(self, reply, relics=None):
        return ground_reply(reply, relics or [candidate("m0", self.DOC)])

    def test_third_person_phatic_predicate_fails_closed(self):
        # Lead's 17-word matrix: 6 used to fail open (back/fine/okay/ok/here/
        # ready); none may now leave the reply grounded with a citation.
        for adjective in self.PHATIC_ADJECTIVES:
            reply = "Mira is a doctor. He is {}.".format(adjective)
            with self.subTest(adjective=adjective):
                result = self._result(reply)
                self.assertNotEqual(result["grounding"]["status"], "grounded")
                self.assertEqual(
                    [c["memory_id"] for c in result["citations"]], []
                )
                row = next(
                    row
                    for row in result["grounding"]["sentences"]
                    if row["text"] != self.DOC
                )
                self.assertIsNot(row["supported"], True)

    def test_third_person_pronoun_does_not_borrow_a_named_subject(self):
        for reply in (
            "Mira is a doctor. He is a doctor.",
            "Mira is a doctor. She is a doctor.",
            "Mira is a doctor. They are doctors.",
        ):
            with self.subTest(reply=reply):
                result = self._result(reply)
                self.assertNotEqual(result["grounding"]["status"], "grounded")
                self.assertEqual(result["grounding"]["support_rate"], 0.0)
                self.assertEqual(
                    [c["memory_id"] for c in result["citations"]], []
                )

    def test_named_subject_phatic_predicate_fails_closed(self):
        # The first sentence is still carried by m0, so the reply is partial,
        # never grounded: "Sam is back." has no relic of its own.
        result = self._result("Mira is a doctor. Sam is back.")
        self.assertEqual(result["grounding"]["status"], "partial")
        row = next(
            row
            for row in result["grounding"]["sentences"]
            if row["text"] != self.DOC
        )
        self.assertIs(row["supported"], False)

    def test_first_and_second_person_pleasantries_stay_free(self):
        for reply in ("I'm here.", "You're back.", "Thanks!", "Good morning."):
            with self.subTest(reply=reply):
                result = self._result(reply)
                self.assertEqual(result["grounding"]["status"], "no_claims")
                self.assertEqual(result["citations"], [])

    def test_dead_fragment_behaviour_is_unchanged(self):
        # The round-5/6 residue rule is correct and must not be over-tightened
        # by this round: "Dead." stays unsupported; "Dead now." stays partial
        # with the citation coming only from the relic sentence.
        dead = self._result("Mira is a doctor. Dead.")
        self.assertEqual(dead["grounding"]["status"], "unsupported")
        self.assertEqual([c["memory_id"] for c in dead["citations"]], [])
        now = self._result("Mira is a doctor. Dead now.")
        self.assertEqual(now["grounding"]["status"], "partial")
        self.assertEqual([c["memory_id"] for c in now["citations"]], ["m0"])


class WhPronounClauseTests(unittest.TestCase):
    """A wh-clause behind an imperative asks; it does not assert.

    ``Tell me what he said.`` used to peel to ``he said.``, which the round-9
    subject rule then scored as a claim: two memories with opposite contents
    ("He said hello." / "He said goodbye.") both certified it at 1.0. The wh
    word is the operator's supplement, not the assertion (#281 round 9, R3 F1
    / R1 B1).
    """

    def test_wh_clause_with_pronoun_subject_stays_free(self):
        for reply in (
            "Tell me what he said.",
            "Tell me why she left.",
            "Tell me how he felt.",
            "Tell me where they went.",
        ):
            with self.subTest(reply=reply):
                self.assertFalse(is_claim(reply))
                result = ground_reply(
                    reply, [candidate("m1", "He said hello.")]
                )
                self.assertEqual(result["grounding"]["status"], "no_claims")
                self.assertEqual(result["citations"], [])

    def test_wh_clause_cannot_be_certified_by_contradictory_memories(self):
        result = ground_reply(
            "Tell me what he said.",
            [
                candidate("m1", "He said hello."),
                candidate("m2", "He said goodbye."),
            ],
        )
        self.assertEqual(result["grounding"]["status"], "no_claims")
        self.assertEqual(result["grounding"]["claims"], 0)
        self.assertEqual(result["citations"], [])

    def test_bare_lexical_past_stays_scored_and_fails_closed(self):
        # These carry no copula and no auxiliary, so they are pinned here as
        # claims that fail closed rather than as free requests (R1 N1).
        for reply in ("Tell me the dog ate it.", "Tell me Mira left early."):
            with self.subTest(reply=reply):
                self.assertTrue(is_claim(reply))
                result = ground_reply(reply, [])
                self.assertEqual(
                    result["grounding"]["status"], "unsupported"
                )
                self.assertEqual(result["citations"], [])


class FramedModifierTests(unittest.TestCase):
    """Round 11: a modifier between the frame and its wh-clause is not a claim.

    ``Tell me honestly what he said.`` used to peel neither the frame nor the
    question: the adverb sat where ``_request_frame_length`` looked for a
    subject, so the clause behind it was scored as an assertion and two
    memories with opposite contents ("He said hello." / "He said goodbye.")
    both certified it at 1.0. The rule is the head that follows the frame, not
    a list of adverbs: a wh word opens an embedded question whatever stands
    between it and the opener (#281 round 11).
    """

    CONTRADICTORY = (
        ("m1", "He said hello."),
        ("m2", "He said goodbye."),
    )

    def _memories(self):
        return [candidate(mid, text) for mid, text in self.CONTRADICTORY]

    def test_modifier_before_the_wh_clause_stays_free(self):
        for reply in (
            "Tell me honestly what he said.",
            "Tell me again what he said.",
            "Tell me then what he said.",
            "Please candidly tell me what he said.",
        ):
            with self.subTest(reply=reply):
                result = ground_reply(reply, self._memories())
                self.assertEqual(result["grounding"]["status"], "no_claims")
                self.assertEqual(result["grounding"]["claims"], 0)
                self.assertEqual(result["citations"], [])
                self.assertFalse(is_claim(reply))

    def test_a_frame_plus_a_bare_verb_is_not_a_claim(self):
        # "he said." names a subject and a verb but no predicate, so both
        # memories carry it; certifying it would prove neither.
        # "they agreed" is no longer here: agreement is a state, not an act of
        # speaking, so the clause stays a claim (round 15 F2).
        for reply in ("Tell me he said.",):
            with self.subTest(reply=reply):
                result = ground_reply(reply, self._memories())
                self.assertNotEqual(result["grounding"]["status"], "grounded")
                self.assertEqual(result["grounding"]["claims"], 0)
                self.assertEqual(result["citations"], [])

class FramedClauseContentTests(unittest.TestCase):
    """Round 11 follow-up (T3 seat 1, F1): the content guard must not swallow
    a clause that carries an object or a negation.

    ``_framed_clause_has_content`` used to remove every token whose spelling
    looked like a finite verb (``ed``/``s`` endings) or a negation, so
    "Tell me he visited Paris." / "he said birds" / "he said no" were dropped
    as free clauses while the rest of the reply stayed grounded. The clause is
    now judged by position -- subject, one verb, then content -- and only the
    verb is removed (#281 round 11, F1).
    """

    def _memories(self):
        return [candidate("m0", "Mira is a doctor.")]

    def _assert_not_free(self, clause):
        reply = f"Mira is a doctor. Tell me {clause}."
        result = ground_reply(reply, self._memories())
        self.assertEqual(result["grounding"]["claims"], 2, reply)
        self.assertNotEqual(result["grounding"]["status"], "grounded", reply)

    def test_an_object_pronoun_is_content(self):
        # "her"/"me"/"them" are what the clause asserts about; dropping them
        # as if they were subjects made "he hit her" free.
        for clause in ("he hit her", "he called me", "he told them", "he thanked us"):
            with self.subTest(clause=clause):
                self._assert_not_free(clause)

    def test_an_object_noun_is_content(self):
        # "Paris"/"birds"/"concerns" end in "s"/"ed" like a verb, but they are
        # the predicate's object and must keep the clause a claim.
        for clause in ("he visited Paris", "he said birds", "he raised concerns"):
            with self.subTest(clause=clause):
                self._assert_not_free(clause)

    def test_a_possessive_object_is_content(self):
        # "theirs"/"ours"/"his" name the thing asserted about, not a subject.
        for clause in ("he saw theirs", "he took ours", "he lost his"):
            with self.subTest(clause=clause):
                self._assert_not_free(clause)

    def test_a_proper_name_is_content(self):
        # "James" ends in "s" like a third-person verb; it is an object.
        for clause in ("he praised James",):
            with self.subTest(clause=clause):
                self._assert_not_free(clause)

    def test_a_negation_is_content(self):
        # "no"/"nothing"/"never" is the assertion; dropping it made
        # "he said nothing" free even though it says exactly what a relic
        # would have to carry.
        for clause in ("he said no", "he said nothing", "he never called"):
            with self.subTest(clause=clause):
                self._assert_not_free(clause)

    def test_an_adverb_before_the_verb_stays_free(self):
        # F2, same root cause in the other direction: a bare adverb does not
        # make a subject-plus-verb clause a predicate.
        for clause in ("he quickly said", "he honestly said"):
            reply = f"Mira is a doctor. Tell me {clause}."
            with self.subTest(clause=clause):
                result = ground_reply(reply, self._memories())
                self.assertEqual(result["grounding"]["claims"], 1, reply)
                self.assertEqual(result["grounding"]["status"], "grounded", reply)

    def test_a_content_clause_is_grounded_by_its_own_relic(self):
        # Positive control: the guard must not turn a real assertion into an
        # unsupported one -- its own relic still certifies it.
        for reply, relic in (
            ("Tell me he hit her.", "He hit her."),
            ("Tell me he said birds.", "He said birds."),
            ("Tell me he said no.", "He said no."),
        ):
            with self.subTest(reply=reply):
                result = ground_reply(reply, [candidate("m0", relic)])
                self.assertEqual(result["grounding"]["status"], "grounded", reply)
                self.assertEqual(result["grounding"]["claims"], 1, reply)
                self.assertEqual(
                    [citation["memory_id"] for citation in result["citations"]],
                    ["m0"],
                    reply,
                )

    def test_an_intransitive_predicate_is_content(self):
        # Round 12, seat 1 F1: the positional rule dropped exactly one token,
        # so a bare intransitive verb -- the whole predicate -- disappeared and
        # the clause became free. "he resigned" asserts something a relic must
        # carry, even with no object behind it.
        for clause in ("he resigned", "it rained", "she died", "they laughed", "he slept"):
            with self.subTest(clause=clause):
                self._assert_not_free(clause)

    def test_an_intransitive_clause_is_grounded_by_its_own_relic(self):
        # The other half of the same rule: once the clause is a claim, its own
        # word-for-word relic must certify it instead of the gate reporting
        # "no claims" for a sentence that plainly asserts something.
        result = ground_reply("Tell me it rained.", [candidate("m0", "It rained.")])
        self.assertEqual(result["grounding"]["status"], "grounded")
        self.assertEqual(result["grounding"]["claims"], 1)
        self.assertEqual(
            [citation["memory_id"] for citation in result["citations"]], ["m0"]
        )

    def test_a_frequency_or_time_adverb_is_content(self):
        # Round 12, seat 2 F1: "twice"/"later"/"once"/"again" change what is
        # asserted, so they must not be filtered out from behind the verb.
        for clause in (
            "he lied twice",
            "he died later",
            "he agreed once",
            "he said again",
            "he always said",
        ):
            with self.subTest(clause=clause):
                self._assert_not_free(clause)

    def test_a_focus_adverb_before_the_verb_is_content(self):
        # "only said" and "just said" are contrasts, not an empty frame; they
        # stay content on the near side of the verb as well.
        for clause in ("he only said", "he just said"):
            with self.subTest(clause=clause):
                self._assert_not_free(clause)

    def test_a_time_or_focus_adverb_beside_a_reporting_verb_is_content(self):
        # Round 13, seat 1 F1: "then"/"really"/"actually" are time and focus
        # adverbs, not manner, so they carry content on either side of the
        # verb. Keeping them in the frame set freed "he said then" and let an
        # unrelated relic certify it.
        for clause in (
            "he said then",
            "they then agreed",
            "he then said",
            "he said really",
            "he said actually",
        ):
            with self.subTest(clause=clause):
                self._assert_not_free(clause)

    def test_a_time_adverb_clause_is_grounded_by_its_own_relic(self):
        # Positive control for the rule above: once "he said then" is a claim,
        # its own relic must certify it. Two shades of the same failure mode --
        # free when unsupported and grounded by the right memory.
        result = ground_reply(
            "Mira is a doctor. Tell me he said then.",
            self._memories() + [candidate("m3", "He said then.")],
        )
        self.assertEqual(result["grounding"]["claims"], 2)
        self.assertEqual(result["grounding"]["status"], "grounded")
        self.assertIn("m3", [citation["memory_id"] for citation in result["citations"]])

    def test_an_agreement_verb_is_content(self):
        # Round 15 F2: agreement is a state, not an act of speaking, so the
        # closed reporting set no longer contains agree/agrees/agreed. The
        # clause stays a claim instead of being freed by any relic that merely
        # mentions the verb.
        for clause in ("they agreed", "he agreed", "she agrees"):
            with self.subTest(clause=clause):
                self._assert_not_free(clause)

    def test_a_degree_adverb_is_content_on_both_sides(self):
        # Round 15 B1: "truly"/"seriously" are degree/veridical, not manner,
        # and they were still in the frame set while its comment claimed
        # manner-only. If one of them is added back, this test must go red --
        # that is the invariant, not the exact wording of the comment.
        for clause in (
            "he said truly",
            "he truly said",
            "he said seriously",
            "he seriously said",
        ):
            with self.subTest(clause=clause):
                self._assert_not_free(clause)

    def test_the_time_adverb_claim_needs_more_than_a_verb_only_relic(self):
        # Round 15 T2, claim layer only. This pins that "he said then" is a
        # claim and that a relic carrying only the verb does not certify the
        # reply. It is NOT a proof that the time word is scored: the support
        # scorer still treats "then" as a stopword, and the real fix is a
        # follow-up card after the freeze (Lead ruling 2026-12-02T18:04Z).
        result = ground_reply(
            "Mira is a doctor. Tell me he said then.",
            [candidate("m0", "Mira is a doctor.")],
        )
        self.assertEqual(result["grounding"]["claims"], 2)
        self.assertNotEqual(result["grounding"]["status"], "grounded")
        self.assertEqual([c["memory_id"] for c in result["citations"]], [])

    def test_a_bare_reporting_verb_stays_free(self):
        # The one shape that is genuinely empty: a personal subject plus a
        # reporting verb and nothing else. Both seats' free controls.
        for clause in ("he said", "he quickly said", "he said quickly", "he told"):
            reply = f"Mira is a doctor. Tell me {clause}."
            with self.subTest(clause=clause):
                result = ground_reply(reply, self._memories())
                self.assertEqual(result["grounding"]["claims"], 1, reply)
                self.assertEqual(result["grounding"]["status"], "grounded", reply)

    def test_recall_question_stays_free(self):
        result = ground_reply(
            "Tell me what you remember.", [candidate("m1", "You remember the tea.")]
        )
        self.assertEqual(result["grounding"]["claims"], 0)
        self.assertEqual(result["citations"], [])

    def test_a_framed_clause_with_a_predicate_is_still_scored(self):
        # The guard must not swallow the round-7/9 wins: a clause with a real
        # predicate stays a claim and can be certified by its own relic.
        for reply, relic in (
            ("Tell me she was here.", "She was here."),
            ("Tell me he is back.", "He is back."),
            ("Tell me it is raining.", "It is raining."),
            ("Tell me the dog ate it.", "The dog ate it."),
        ):
            with self.subTest(reply=reply):
                self.assertTrue(is_claim(reply))
                result = ground_reply(reply, [candidate("m1", relic)])
                self.assertEqual(result["grounding"]["status"], "grounded")
                self.assertEqual(
                    [c["memory_id"] for c in result["citations"]], ["m1"]
                )

    def test_a_named_subject_behind_the_frame_is_scored(self):
        # "my sister called." / "someone called." name their own subject, so
        # they stay claims: dropping them would let the frame hide an
        # unsupported assertion behind it. Only a bare personal pronoun plus a
        # verb ("he said.") is contentless.
        base = [candidate("m0", "Mira is a doctor.")]
        for reply, relic in (
            ("Mira is a doctor. Tell me someone called.", "Someone called."),
            ("Mira is a doctor. Tell me my sister called.", "My sister called."),
        ):
            with self.subTest(reply=reply):
                unsupported = ground_reply(reply, base)
                self.assertEqual(
                    unsupported["grounding"]["status"], "unsupported"
                )
                self.assertEqual(unsupported["citations"], [])
                carried = ground_reply(reply, base + [candidate("m1", relic)])
                self.assertEqual(carried["grounding"]["status"], "grounded")
                self.assertEqual(
                    [c["memory_id"] for c in carried["citations"]], ["m0", "m1"]
                )


class AbbreviationContinuationTests(unittest.TestCase):
    """An abbreviation keeps its phrase, not its sentence (#289 regression).

    ``fig`` and ``dr`` are in the abbreviation set, but the period still ended
    the sentence whenever the next token was a number or a lowercase name:
    "Fig. 3 shows the trend." split into "Fig." + "3 shows the trend.", so the
    claim lost its support (``grounded`` -> ``partial``), and "No. 5 is
    closed." degraded to ``unsupported`` with no citation at all. The reverse
    direction -- "etc. Do you want some?" and "I said no. Then I left." must
    still split -- stays covered by SentenceBoundaryOverMergeTests above.
    """

    def test_an_abbreviation_continues_into_its_number(self):
        for text in (
            "Fig. 3 shows the trend.",
            "See fig. 3 for numbers.",
            "No. 5 is closed.",
        ):
            with self.subTest(text=text):
                self.assertEqual(split_sentences(text), [text])

    def test_a_title_continues_into_a_lowercase_name(self):
        text = "Dr. mira moved to Lisbon."
        self.assertEqual(split_sentences(text), [text])

    def test_the_reply_is_grounded_again(self):
        for text in (
            "Fig. 3 shows the trend.",
            "See fig. 3 for numbers.",
            "No. 5 is closed.",
            "Dr. mira moved to Lisbon.",
        ):
            with self.subTest(text=text):
                result = ground_reply(text, [candidate("mem_1", text)])
                self.assertEqual(result["grounding"]["claims"], 1)
                self.assertEqual(result["grounding"]["status"], "grounded")
                self.assertEqual(len(result["citations"]), 1)

    def test_sentence_final_words_still_end_their_sentence(self):
        for text, pieces in (
            ("I said no. Then I left.", ["I said no.", "Then I left."]),
            ("We have tea, coffee, etc. Do you want some?",
             ["We have tea, coffee, etc.", "Do you want some?"]),
        ):
            with self.subTest(text=text):
                self.assertEqual(split_sentences(text), pieces)


class GroundingSuiteTests(unittest.TestCase):
    """The labelled set that gates unsupported-claim detection (P16 A3).

    The fixtures are second-person replies over first-person relics, which is
    the shape the engine actually stores: a claim is read back as "You prefer
    tea over coffee." while the memory text came from the user's "I prefer tea
    over coffee.". The subject guard is part of the decision, so a fixture
    written as "The keeper ..." would pin the wrong boundary.
    """

    TEA = "I prefer tea over coffee."
    CITY = "I moved to Kyoto last spring."
    CAT = "I adopted a cat named Miso."

    # Measured from `len(_default_cases())` on the commit that added the suite
    # (23 cases over 9 families), not a number carried over from the #255 head.
    # Bump it in the same commit as any case you add: a grown set with a stale
    # constant must fail here rather than silently widen the gate's denominator.
    EXPECTED_CASE_COUNT = 23

    def test_default_case_count_is_the_measured_value(self):
        self.assertEqual(len(_default_cases()), self.EXPECTED_CASE_COUNT)
        families = {case["family"] for case in _default_cases()}
        self.assertEqual(len(families), 9)

    def _case(self, sentence, relics, expected, family=None):
        case = {
            "sentence": sentence,
            "candidates": [
                candidate("mem_%s" % name, text) for name, text in relics
            ],
            "expected_supported": expected,
        }
        if family is not None:
            case["family"] = family
        return case

    def _defaults(self):
        cases = {
            case["sentence"]: case for case in _default_cases()
        }
        return cases

    def test_evaluate_counts_the_four_outcomes(self):
        cases = [
            self._case("You prefer tea over coffee.", [("tea", self.TEA)], True),
            self._case("You moved to Kyoto last spring.", [("city", self.CITY)], True),
            self._case(
                "You own three motorcycles in Osaka.",
                [("tea", self.TEA), ("city", self.CITY)],
                False,
            ),
            # A deliberate false positive: the relic carries the sentence, but
            # the label says it should have been flagged. The metrics and the
            # failure list are only exercised by a case that misses both ways.
            self._case(
                "You prefer tea over coffee.",
                [("tea", self.TEA)],
                False,
                family="trap",
            ),
        ]
        report = evaluate_grounding(cases)
        self.assertEqual(report["cases"], 4)
        self.assertEqual(report["supported"], 2)
        self.assertEqual(report["unsupported"], 1)
        self.assertEqual(report["false_positives"], 1)
        self.assertEqual(report["false_negatives"], 0)
        self.assertEqual(report["precision"], 0.5)
        self.assertEqual(report["recall"], 1.0)
        self.assertEqual(report["accuracy"], 0.75)
        self.assertEqual(
            report["failures"],
            [
                {
                    "sentence": "You prefer tea over coffee.",
                    "expected_supported": False,
                    "predicted_supported": True,
                    "reason": "lexical coverage 1.000",
                    "family": "trap",
                }
            ],
        )

    def test_evaluate_counts_a_false_negative_and_names_its_reason(self):
        cases = [
            self._case(
                "You adopted a cat named Miso in Kyoto.",
                [("cat", self.CAT), ("city", self.CITY)],
                True,
            )
        ]
        report = evaluate_grounding(cases)
        self.assertEqual(report["false_negatives"], 1)
        self.assertEqual(report["recall"], 0.0)
        # One case, and it is a false negative: the negative class was never
        # exercised, so precision is unmeasured rather than a perfect 1.0.
        self.assertIsNone(report["precision"])
        self.assertEqual(report["accuracy"], 0.0)
        self.assertEqual(len(report["failures"]), 1)
        failure = report["failures"][0]
        self.assertFalse(failure["predicted_supported"])
        self.assertIn("no single relic carries", failure["reason"])

    def test_evaluate_an_empty_set_is_neutral_not_a_division_error(self):
        # Nothing decided means nothing measured: both class ratios are
        # unmeasured, not a perfect 1.0 (a 1.0 here would be the same defect
        # #311 fixes for a set with no unsupported case).
        report = evaluate_grounding([])
        self.assertEqual(report["cases"], 0)
        self.assertIsNone(report["precision"])
        self.assertIsNone(report["recall"])
        self.assertEqual(report["accuracy"], 0.0)
        self.assertEqual(report["failures"], [])
        self.assertEqual(report["known_gaps"], [])
        self.assertEqual(report["unevaluated"], [])
        self.assertEqual(report["families"], {})

    def test_evaluate_reports_per_family_numbers_that_add_up(self):
        cases = [
            self._case(
                "You prefer tea over coffee.", [("tea", self.TEA)], True,
                family="single",
            ),
            self._case(
                "You moved to Kyoto last spring.", [("city", self.CITY)], True,
                family="single",
            ),
            self._case(
                "You own three motorcycles in Osaka.",
                [("tea", self.TEA)], False, family="absent",
            ),
        ]
        report = evaluate_grounding(cases)
        self.assertEqual(set(report["families"]), {"single", "absent"})
        single = report["families"]["single"]
        self.assertEqual(single["cases"], 2)
        self.assertEqual(single["supported"], 2)
        # This family has no unsupported-case row, so its precision is not
        # measured either -- per-family rows must not paper over it.
        self.assertIsNone(single["precision"])
        self.assertEqual(single["recall"], 1.0)
        absent = report["families"]["absent"]
        self.assertEqual(absent["cases"], 1)
        self.assertEqual(absent["unsupported"], 1)
        self.assertEqual(absent["false_positives"], 0)
        self.assertEqual(
            sum(row["cases"] for row in report["families"].values()),
            report["cases"],
        )

    def test_a_case_without_a_family_is_grouped_as_unlabelled(self):
        cases = [self._case("You prefer tea over coffee.", [("tea", self.TEA)], True)]
        report = evaluate_grounding(cases)
        self.assertEqual(set(report["families"]), {"unlabelled"})

    def test_default_cases_are_labelled_and_cover_both_classes(self):
        cases = _default_cases()
        self.assertGreaterEqual(len(cases), 20)
        labels = set()
        families = set()
        for case in cases:
            self.assertEqual(
                set(case) - {"family", "known_gap"},
                {"sentence", "candidates", "expected_supported"},
            )
            self.assertTrue(case["sentence"])
            self.assertTrue(case["candidates"])
            self.assertIsInstance(case["expected_supported"], bool)
            self.assertTrue(case["family"])
            labels.add(case["expected_supported"])
            families.add(case["family"])
        self.assertEqual(labels, {True, False})
        self.assertGreaterEqual(len(families), 4)
        # #18: the reported-speech frame is peeled, so the suite has no
        # excused hard positive miss left. A future `known_gap` must be
        # deliberate and move this pin, not appear silently.
        self.assertEqual([case for case in cases if case.get("known_gap")], [])

    def test_default_cases_pin_the_stricter_boundaries(self):
        defaults = self._defaults()
        # A sentence that is only carried by two relics together is not
        # supported: the per-clause rule must not fall back to the union.
        self.assertFalse(
            defaults["You adopted a cat named Miso in Kyoto."]["expected_supported"]
        )
        # A detail the relic does not state is an addition, not coverage.
        self.assertFalse(
            defaults[
                "You adopted a cat named Miso from a shelter."
            ]["expected_supported"]
        )
        # The reported-speech frame is peeled, so the clause is carried by the
        # relic rather than recorded as a known gap (#18).
        framing = defaults["You told me that you prefer tea over coffee."]
        self.assertTrue(framing["expected_supported"])
        self.assertNotIn("known_gap", framing)
        # A second clause hanging off a supported one still has to be carried.
        self.assertFalse(
            defaults["You moved to Kyoto last spring and you love it."][
                "expected_supported"
            ]
        )
        # A greeting is peeled, so it does not dilute the clause behind it.
        self.assertTrue(
            defaults["hi I remember: you prefer tea over coffee."][
                "expected_supported"
            ]
        )
        self.assertTrue(
            defaults["Good morning I remember: you prefer tea over coffee."][
                "expected_supported"
            ]
        )

    def test_every_default_case_still_lands_on_its_label(self):
        # The gate alone (precision >= 0.8) would hide one flipped case: 16/17
        # is still 0.941. Each case is pinned on its own, so a rule that drifts
        # turns this red and names the family, not only moves an aggregate.
        for case in _default_cases():
            with self.subTest(sentence=case["sentence"]):
                report = evaluate_grounding([case])
                gap = case.get("known_gap")
                if gap:
                    self.assertEqual(report["failures"], [])
                    self.assertEqual(len(report["known_gaps"]), 1)
                    self.assertIn(gap, report["known_gaps"][0]["known_gap"])
                else:
                    self.assertEqual(report["failures"], [])
                    self.assertEqual(report["known_gaps"], [])
        report = run_grounding_suite()
        self.assertEqual(report["failures"], [])
        self.assertEqual(report["false_positives"], 0)
        self.assertEqual(report["false_negatives"], len(report["known_gaps"]))
        for family, row in report["families"].items():
            self.assertEqual(row["accuracy"], 1.0, family)

    def test_a_known_gap_keeps_the_recall_it_costs_visible(self):
        case = self._case(
            "You adopted a cat named Miso in Kyoto.",
            [("cat", self.CAT), ("city", self.CITY)],
            True,
            family="spliced",
        )
        case["known_gap"] = "the union rule is gone"
        report = evaluate_grounding([case])
        self.assertEqual(report["failures"], [])
        self.assertEqual(len(report["known_gaps"]), 1)
        self.assertEqual(report["known_gaps"][0]["known_gap"], "the union rule is gone")
        self.assertEqual(report["false_negatives"], 1)
        self.assertEqual(report["recall"], 0.0)
        self.assertEqual(report["accuracy"], 0.0)

    def test_a_known_gap_that_stops_missing_is_not_reported(self):
        case = self._case("You prefer tea over coffee.", [("tea", self.TEA)], True)
        case["known_gap"] = "fixed upstream"
        report = evaluate_grounding([case])
        self.assertEqual(report["known_gaps"], [])
        self.assertEqual(report["failures"], [])

    def test_a_known_gap_on_an_expected_false_case_is_refused(self):
        # `known_gap` only ever excuses a hard positive miss. Attached to a
        # case labelled expected_supported=False it would launder a false
        # positive out of `failures` while the gate still counted it, so the
        # annotation is a fixture error and the run refuses it instead of
        # scoring it either way.
        case = self._case("You prefer tea over coffee.", [("tea", self.TEA)], False)
        case["known_gap"] = "wishful annotation"
        with self.assertRaises(ValueError) as raised:
            evaluate_grounding([case])
        self.assertIn("known_gap", str(raised.exception))
        self.assertIn("expected_supported", str(raised.exception))

    def test_a_multi_sentence_case_is_refused_not_half_scored(self):
        # A fixture reply is one sentence by contract. Before #311 the
        # evaluator scored `sentences[0]` alone, so the second sentence below
        # was invisible: the unsupported label produced
        # `cases=1, false_positives=1` on b9a7999 even though the reply as a
        # whole is not grounded, and the supported label produced a "correct"
        # true positive. Both shapes must be refused now.
        sentence = "You prefer tea over coffee. You own three motorcycles."
        for expected in (False, True):
            with self.subTest(expected_supported=expected):
                case = self._case(
                    sentence, [("tea", self.TEA)], expected, family="multi"
                )
                report = evaluate_grounding([case])
                self.assertEqual(report["cases"], 0)  # b9a7999: 1
                self.assertEqual(report["false_positives"], 0)  # b9a7999: 1
                self.assertEqual(report["supported"], 0)  # b9a7999: 1
                self.assertEqual(report["failures"], [])
                self.assertEqual(len(report["unevaluated"]), 1)
                self.assertIn(
                    "splits into 2 sentences",
                    report["unevaluated"][0]["reason"],
                )

    def test_an_empty_sentence_is_unevaluated_not_an_index_error(self):
        # `sentence=""` reached `sentences[0]` on an empty list and raised
        # IndexError at lares/grounding.py:1272, turning a malformed fixture
        # into a traceback instead of a reported row.
        for sentence in ("", "   "):
            with self.subTest(sentence=repr(sentence)):
                report = evaluate_grounding([self._case(sentence, [], False)])
                self.assertEqual(report["cases"], 0)
                self.assertEqual(report["failures"], [])
                self.assertEqual(len(report["unevaluated"]), 1)
                self.assertIn("empty", report["unevaluated"][0]["reason"])

    def test_the_unevaluated_gate_clause_is_isolated(self):
        # One decided supported case, one decided unsupported case and one case
        # the engine does not treat as a claim: `cases > 0` holds and precision
        # is measured at 1.0 (a single true negative), so only the
        # `and not report["unevaluated"]` clause can fail this run. Dropping
        # that clause (lares/grounding.py:1555) turns this test red.
        decided = self._case("You prefer tea over coffee.", [("tea", self.TEA)], True)
        negative = self._case(
            "You own three motorcycles in Osaka.", [("tea", self.TEA)], False
        )
        undecided = self._case("Thanks!", [], False)
        with mock.patch.object(
            grounding_module, "_default_cases", lambda: [decided, negative, undecided]
        ):
            report = run_grounding_suite()
        self.assertEqual(report["cases"], 2)
        self.assertEqual(report["unsupported"], 1)
        self.assertEqual(len(report["unevaluated"]), 1)
        self.assertEqual(report["precision"], 1.0)
        self.assertFalse(report["passed"])

    def test_precision_is_not_measured_without_an_unsupported_case(self):
        # A suite made only of supported-class cases never exercises the
        # negative class, so precision cannot be a measurement: reporting 1.0
        # would certify a boundary nobody tested. It is reported as `None` and
        # the run cannot pass on it.
        only_supported = [
            self._case("You prefer tea over coffee.", [("tea", self.TEA)], True)
        ]
        report = evaluate_grounding(only_supported)
        self.assertEqual(report["cases"], 1)
        self.assertEqual(report["unsupported"], 0)
        self.assertIsNone(report["precision"])
        with mock.patch.object(
            grounding_module, "_default_cases", lambda: only_supported
        ):
            gate = run_grounding_suite()
        self.assertIsNone(gate["precision"])
        self.assertFalse(gate["passed"])
        text = format_grounding(gate)
        self.assertIn("precision=n/a", text)
        self.assertNotIn("precision=1.000", text)

    def test_the_cli_says_a_pass_is_a_false_positive_gate(self):
        # `make grounding` exiting 0 is not recall evidence: the gate is
        # unsupported precision, and the per-case pin in this file holds
        # recall, not the exit code. The CLI output has to say so, or the
        # green is read as covering both classes.
        text = format_grounding(run_grounding_suite())
        self.assertIn("false positive", text)
        self.assertIn("recall", text.lower())
        self.assertIn("not a gate", text)

    def test_every_default_case_is_a_single_sentence(self):
        # The shipped 23-case numbers stay meaningful only while every default
        # fixture satisfies the one-sentence contract the evaluator now
        # enforces; a multi-sentence fixture would be refused, not scored.
        for case in _default_cases():
            with self.subTest(sentence=case["sentence"]):
                result = ground_reply(
                    str(case["sentence"]), list(case.get("candidates") or [])
                )
                self.assertEqual(len(result["grounding"]["sentences"]), 1)

    def test_a_non_claim_is_unevaluated_not_a_correct_negative(self):
        # The defect being kept out of the gate: a case the engine does not
        # treat as a claim was not decided, so it must not be scored as a
        # correctly flagged negative.
        report = evaluate_grounding([self._case("Thanks!", [], False)])
        self.assertEqual(report["cases"], 0)
        self.assertEqual(report["unsupported"], 0)
        self.assertEqual(report["failures"], [])
        self.assertEqual(len(report["unevaluated"]), 1)
        self.assertIn("not a factual claim", report["unevaluated"][0]["reason"])

    def test_run_grounding_suite_gates_on_unsupported_precision(self):
        report = run_grounding_suite()
        self.assertTrue(report["passed"])
        self.assertEqual(report["gate"], "unsupported precision >= 0.8")
        self.assertGreaterEqual(report["precision"], 0.8)
        self.assertGreater(report["cases"], 0)
        # #18 peeled the reported-speech frame, so the default set has no
        # excused false negative left.
        self.assertEqual(report["false_negatives"], 0)
        self.assertEqual(report["recall"], 1.0)
        self.assertEqual(
            sum(row["cases"] for row in report["families"].values()),
            report["cases"],
        )

    def test_run_grounding_suite_fails_when_precision_drops(self):
        # One deliberate false positive is the whole set: the gate is on
        # unsupported precision, so it has to fail even on a one-case run.
        trap = self._case(
            "You prefer tea over coffee.", [("tea", self.TEA)], False, family="trap"
        )
        with mock.patch.object(grounding_module, "_default_cases", lambda: [trap]):
            report = run_grounding_suite()
        self.assertEqual(report["false_positives"], 1)
        self.assertEqual(report["precision"], 0.0)
        self.assertFalse(report["passed"])
        self.assertEqual(report["gate"], "unsupported precision >= 0.8")

    def test_gate_fails_when_claim_detection_is_switched_off(self):
        # The other direction: with `claim_remainder` disabled nothing is a
        # claim, so no labelled case is decided. That must not read as a
        # perfect run -- it would be a vacuous pass. (`threshold=0.0` does not
        # switch the claim gate off: coverage is still checked per clause.)
        labelled = len(_default_cases())
        with mock.patch.object(grounding_module, "claim_remainder", lambda s: None):
            report = run_grounding_suite()
        self.assertEqual(report["cases"], 0)
        self.assertEqual(len(report["unevaluated"]), labelled)
        self.assertFalse(report["passed"])

    def test_format_grounding_names_every_family(self):
        text = format_grounding(run_grounding_suite())
        self.assertIn("precision=", text)
        self.assertIn("cases", text)
        for family in run_grounding_suite()["families"]:
            self.assertIn(family, text)
        self.assertIn("result     PASS", text)

    def test_format_grounding_marks_known_gaps_and_unevaluated_cases(self):
        # The default suite no longer carries a known gap (#18), so the
        # formatter's gap line is exercised with an explicit report and the
        # shipped run is pinned as gap-free.
        self.assertNotIn("KNOWN GAP", format_grounding(run_grounding_suite()))
        report = evaluate_grounding([self._case("Thanks!", [], False)])
        report["passed"] = False
        report["known_gaps"] = [
            {
                "expected_supported": True,
                "predicted_supported": False,
                "family": "framing",
                "sentence": "You told me that you prefer tea over coffee.",
                "known_gap": "a deliberate formatting probe",
            }
        ]
        text = format_grounding(report)
        self.assertIn(
            "KNOWN GAP  expected=True predicted=False [framing] "
            "You told me that you prefer tea over coffee.",
            text,
        )
        self.assertIn("a deliberate formatting probe", text)
        self.assertIn("UNEVALUATED [unlabelled] Thanks!", text)
        self.assertIn("result     FAIL", text)

    def test_the_module_entry_point_runs_the_suite(self):
        import pathlib
        import subprocess
        import sys

        root = pathlib.Path(__file__).resolve().parent.parent
        completed = subprocess.run(
            [sys.executable, "-m", "lares.grounding"],
            cwd=str(root),
            capture_output=True,
            text=True,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("family     ", completed.stdout)
        self.assertIn("result     PASS", completed.stdout)

    def test_format_grounding_lists_every_miss(self):
        report = evaluate_grounding(
            [
                self._case(
                    "You prefer tea over coffee.",
                    [("tea", self.TEA)],
                    True,
                )
            ]
        )
        report["passed"] = False
        text = format_grounding(report)
        self.assertIn("result     FAIL", text)
        self.assertNotIn("MISS", text)
        report["failures"] = [
            {
                "sentence": "You own three motorcycles.",
                "expected_supported": True,
                "predicted_supported": False,
                "reason": "no supporting relic above 0.60",
                "family": "single",
            }
        ]
        self.assertIn("MISS       expected=True predicted=False", format_grounding(report))


class GroundingRepairTests(unittest.TestCase):
    class _Gateway:
        name = "sequence"
        def __init__(self, replies):
            self.replies, self.calls = list(replies), 0
        def reply(self, spec, memories, user_text, history=()):
            self.calls += 1
            return self.replies[min(self.calls - 1, len(self.replies) - 1)]
    def _post(self, mode, replies):
        with mock.patch.dict(os.environ, {"LARES_GROUNDING_REPAIR": mode}):
            gw = self._Gateway(["I'm here."])
            app = App(gateway=gw)
            ch = app.create_character({"name": "Aurelia", "system_prompt": "You are Aurelia."})
            conv = app.create_conversation({"character_id": ch["id"]})
            app.post_message(conv["id"], {"text": "I prefer tea over coffee."})
            gw.calls, gw.replies = 0, list(replies)
            return app.post_message(conv["id"], {"text": "Do I like tea?"}), gw

    def test_soften_reply(self):
        rows = [{"text": "Hi.", "claim": False, "supported": None},
                {"text": "You own a boat.", "claim": True, "supported": False}]
        self.assertEqual(soften_reply("Hi. You own a boat.", rows), "Hi.")
        self.assertEqual(soften_reply("You own a boat.", rows[1:]), "I'm not sure about that.")

    def test_off_and_soften(self):
        reply = "I remember: I prefer tea over coffee. Your sister's name is Ines."
        result, gw = self._post("off", [reply])
        self.assertEqual((gw.calls, result["reply"]), (1, reply))
        self.assertNotIn("repair", result["grounding"])
        result, gw = self._post("soften", [reply])
        repair = result["grounding"]["repair"]
        self.assertEqual((gw.calls, result["reply"]), (1, "I remember: I prefer tea over coffee."))
        self.assertEqual((repair["mode"], repair["removed"]), ("soften", 1))
        self.assertEqual(repair["delivered_input_hash"], hashlib.sha256(result["reply"].encode()).hexdigest())
        self.assertEqual(len(result["citations"]), 1)

    def test_regenerate_and_unknown_mode(self):
        good = "I remember: I prefer tea over coffee."
        result, gw = self._post("regenerate", ["Your sister's name is Ines.", good])
        self.assertEqual((gw.calls, result["reply"]), (2, good))
        self.assertEqual(result["grounding"]["repair"], {"mode": "regenerate", "attempts": 2})
        result, gw = self._post("regenerate", ["Your sister's name is Ines.", "Your brother is Mira."])
        self.assertEqual((gw.calls, result["reply"]), (2, "I'm not sure about that."))
        self.assertEqual(result["citations"], [])
        result, gw = self._post("regenerate", [good])
        self.assertEqual((gw.calls, result["grounding"]["repair"]), (1, {"mode": "regenerate", "attempts": 1}))
        with self.assertLogs("lares.service", level="WARNING") as logs:
            result, gw = self._post("bogus", ["Your sister's name is Ines."])
        self.assertEqual(len(logs.records), 1)
        self.assertEqual((gw.calls, result["reply"]), (1, "Your sister's name is Ines."))
