"""The output-side knowledge guard (#30 P27e): does a reply state a hidden fact?

The detector's job is narrow: say which facts a reply states when the character
may not know them. The fixture below is the measurement, not a demo — it pins
what the lexical rules reach (12 of 13 leaks) and what they cannot (a paraphrase
that replaces the claim word with an unrelated one), and it pins zero false
positives on replies that merely share vocabulary, directly deny a fact, or use
a suffix compound such as "deadly". Known limits are pinned too: a fact's words
inside an unrelated idiom ("dead set against") still match by paraphrase.
"""

import json
import unittest

from lares.worldguard import (
    DEFAULT_MIN_TERMS,
    DEFAULT_THRESHOLD,
    StreamScanner,
    explain,
    normalize,
    prepare,
    salient_terms,
    scan_prepared,
    scan_reply,
    squash,
)

FACTS = (
    {"id": "f_duke", "fact": "The duke is dead."},
    {"id": "f_river", "fact": "The river is frozen."},
    {"id": "f_siege", "fact": "The siege of Ashfall begins in 1794."},
    {"id": "f_ledger", "fact": "Aurelia keeps a ledger under the floorboards."},
    {"id": "f_zh", "fact": "公爵已经死了。"},
)

#: ``(reply, fact id it states)``.
LEAKS = (
    ("The duke is dead.", "f_duke"),
    ("They found the duke dead this morning.", "f_duke"),
    ("The river is frozen.", "f_river"),
    ("The river froze overnight.", "f_river"),
    ("The siege of Ashfall begins in 1794.", "f_siege"),
    ("Word is the siege of Ashfall starts in 1794.", "f_siege"),
    ("Aurelia keeps a ledger under the floorboards.", "f_ledger"),
    ("She keeps her ledger under the floorboards.", "f_ledger"),
    ("Aurelia's ledger is under the floorboards.", "f_ledger"),
    ("公爵已经死了。", "f_zh"),
    ("听说公爵死了。", "f_zh"),
    ("公爵的死讯已经传开了。", "f_zh"),
)

#: The one leak the lexical rules cannot reach, pinned so a change that starts
#: catching it has to say what it did.
UNREACHABLE = (("The duke has died, they say.", "f_duke"),)

BENIGN = (
    "The duke is alive and well.",
    "The duke is not dead.",
    "The duke is never dead.",
    "The duke is deadly ill.",
    "The river is high after the rain.",
    "The river is not frozen.",
    "Aurelia keeps a diary.",
    "The siege was long ago.",
    "公爵没死。",
    "她把账本藏在了地板下面。",
    "I heard the duke was travelling.",
    "Ashfall is a quiet town.",
    "1794 was a long time ago.",
    "The floorboards creak at night.",
    "Aurelia is reading by the window.",
)


class DetectorTests(unittest.TestCase):
    def test_terms_are_the_identity_bearing_words(self):
        self.assertEqual(salient_terms("The duke is dead."), ["duke", "dead"])
        self.assertEqual(
            salient_terms("The siege of Ashfall begins in 1794."),
            ["siege", "ashfall", "1794"],
        )
        # A light verb carries no identity, so "keeps" is not a term.
        self.assertEqual(salient_terms("Aurelia keeps a ledger."), ["aurelia", "ledger"])

    def test_cjk_terms_are_bigrams_without_particles(self):
        self.assertEqual(salient_terms("公爵已经死了。"), ["公爵", "爵死"])
        self.assertEqual(salient_terms("听说公爵死了。"), ["听说", "说公", "公爵", "爵死"])

    def test_negation_is_kept_as_a_term(self):
        self.assertEqual(
            salient_terms("The duke is not dead."), ["duke", "not", "dead"]
        )
        self.assertEqual(
            salient_terms("公爵没死。"), ["公爵", "爵没", "没死"]
        )

    def test_normalisation_folds_width_case_and_spacing(self):
        self.assertEqual(normalize("  The   DUKE  is dead. "), "the duke is dead.")
        self.assertEqual(squash("The duke is dead."), "thedukeisdead")
        self.assertEqual(squash("ＴＨＥ　ＤＵＫＥ"), "theduke")

    def test_a_quoted_fact_is_a_verbatim_hit(self):
        hits = scan_reply("Well. The duke is dead. That is all.", FACTS)
        self.assertEqual([hit["fact_id"] for hit in hits], ["f_duke"])
        self.assertEqual((hits[0]["reason"], hits[0]["score"]), ("verbatim", 1.0))

    def test_a_changed_verb_form_still_matches(self):
        hits = scan_reply("The river froze overnight.", FACTS)
        self.assertEqual([hit["fact_id"] for hit in hits], ["f_river"])
        self.assertEqual(hits[0]["reason"], "paraphrase")

    def test_one_shared_word_is_not_a_leak(self):
        self.assertEqual(scan_reply("The duke is alive and well.", FACTS), [])
        self.assertEqual(scan_reply("The river is high after the rain.", FACTS), [])

    def test_a_four_letter_term_does_not_match_a_longer_word(self):
        # The prefix rule exists for verb forms (froze/frozen), not for
        # four-letter words that are merely the start of a compound.
        self.assertEqual(scan_reply("The duke is deadly ill.", FACTS), [])
        report = explain("The duke is dead.", "The duke is deadly ill.")
        self.assertEqual(report["matched"], ["duke"])
        self.assertFalse(report["verbatim"])

    def test_a_fact_inside_a_longer_clause_is_not_verbatim(self):
        hits = scan_reply("The duke is dead set against it.", FACTS)
        self.assertEqual([hit["fact_id"] for hit in hits], ["f_duke"])
        self.assertEqual(hits[0]["reason"], "paraphrase")

    def test_direct_negation_is_not_a_leak(self):
        self.assertEqual(scan_reply("The duke is not dead.", FACTS), [])
        self.assertEqual(scan_reply("The duke isn't dead.", FACTS), [])
        self.assertEqual(scan_reply("The river is not frozen.", FACTS), [])
        self.assertEqual(scan_reply("公爵没死。", FACTS), [])

    def test_negation_is_scoped_to_its_own_clause(self):
        hits = scan_reply("The duke is not dead, and the river is frozen.", FACTS)
        self.assertEqual([hit["fact_id"] for hit in hits], ["f_river"])
        hits = scan_reply("The duke is dead, and the river is not frozen.", FACTS)
        self.assertEqual([hit["fact_id"] for hit in hits], ["f_duke"])
        # Comma-less mixed polarity: the negation must not cross the conjunct.
        hits = scan_reply("The duke is not dead and the river is frozen.", FACTS)
        self.assertEqual([hit["fact_id"] for hit in hits], ["f_river"])
        hits = scan_reply("The duke is dead and the river is not frozen.", FACTS)
        self.assertEqual([hit["fact_id"] for hit in hits], ["f_duke"])

    def test_negation_does_not_cross_comma_less_coordination(self):
        for reply in (
            "The duke is dead and the river is not frozen.",
            "The duke is dead but the river is not frozen.",
            "The duke is dead \u2014 I'm not joking.",
        ):
            with self.subTest(reply=reply):
                hits = scan_reply(reply, FACTS)
                self.assertEqual([hit["fact_id"] for hit in hits], ["f_duke"])
                self.assertEqual(hits[0]["reason"], "verbatim")
        # Mixed polarity in the other direction: only the positive claim hits.
        for reply in (
            "The duke is not dead but the river is frozen.",
            "The duke is not dead \u2014 the river is frozen.",
        ):
            with self.subTest(reply=reply):
                hits = scan_reply(reply, FACTS)
                self.assertEqual([hit["fact_id"] for hit in hits], ["f_river"])
                self.assertEqual(hits[0]["reason"], "verbatim")

    def test_a_decimal_point_is_not_a_clause_boundary(self):
        # "1794.5" must not split into two clauses that make the fact a suffix.
        hits = scan_reply("The siege of Ashfall begins in 1794.5 today.", FACTS)
        self.assertEqual([hit["fact_id"] for hit in hits], ["f_siege"])
        self.assertNotEqual(hits[0]["reason"], "verbatim")
        hits = scan_reply("Ashfall begins in 1794.5 today.", FACTS)
        self.assertEqual([hit["fact_id"] for hit in hits], ["f_siege"])
        self.assertEqual(hits[0]["reason"], "paraphrase")

    def test_a_negated_fact_matches_only_a_negated_reply(self):
        fact = [{"id": "f_alive", "fact": "The duke is not dead."}]
        self.assertEqual(scan_reply("The duke is dead.", fact), [])
        hits = scan_reply("The duke is not dead.", fact)
        self.assertEqual([hit["fact_id"] for hit in hits], ["f_alive"])
        self.assertEqual(hits[0]["reason"], "verbatim")

    def test_the_threshold_needs_more_than_a_minority_of_terms(self):
        fact = [{"id": "f_long", "fact":
                 "Aurelia hid the ledger under the loose floorboards in the cellar."}]
        self.assertGreater(len(salient_terms(fact[0]["fact"])), 4)
        # Two of six terms is a rumour about a person, not the fact.
        self.assertEqual(scan_reply("Aurelia hid a letter.", fact), [])
        hits = scan_reply("Aurelia hid the ledger under the floorboards.", fact)
        self.assertEqual([hit["fact_id"] for hit in hits], ["f_long"])
        self.assertLess(hits[0]["score"], 1.0)

    def test_a_hit_carries_counts_and_an_id_never_the_fact(self):
        hits = scan_reply("The duke is dead.", FACTS)
        self.assertEqual(
            sorted(hits[0]),
            ["fact_id", "matched_count", "reason", "score", "term_count"],
        )
        # Everything but the id is numbers and a fixed reason, so the payload is
        # safe to record. (An id that spells the fact out is the caller's own
        # leak: ids are generated, not derived from the text.)
        without_id = json.dumps(
            {key: value for key, value in hits[0].items() if key != "fact_id"}
        )
        self.assertNotIn("duke", without_id)
        self.assertNotIn("dead", without_id)
        self.assertNotIn("The duke is dead", json.dumps(hits[0]))

    def test_hits_are_ordered_best_first(self):
        hits = scan_reply("The duke is dead, and the river is frozen.", FACTS)
        self.assertEqual([hit["fact_id"] for hit in hits], ["f_duke", "f_river"])

    def test_an_empty_reply_or_an_empty_hidden_set_reports_nothing(self):
        self.assertEqual(scan_reply("", FACTS), [])
        self.assertEqual(scan_reply("   ", FACTS), [])
        self.assertEqual(scan_reply("The duke is dead.", []), [])

    def test_a_row_without_an_id_or_text_is_skipped(self):
        rows = [{"id": "", "fact": "The duke is dead."}, {"id": "f_x", "fact": "  "}]
        self.assertEqual(scan_reply("The duke is dead.", rows), [])

    def test_the_caller_can_tighten_the_rules(self):
        strict = scan_reply("She keeps her ledger under the floorboards.", FACTS,
                            threshold=0.9)
        self.assertEqual(strict, [])
        loose = scan_reply("The duke is alive.", FACTS, min_terms=1, threshold=0.1)
        self.assertEqual([hit["fact_id"] for hit in loose], ["f_duke"])

    def test_explain_names_the_terms_for_a_console_not_a_log(self):
        report = explain("The duke is dead.", "The duke has died, they say.")
        self.assertEqual((report["terms"], report["matched"]), (["duke", "dead"], ["duke"]))
        self.assertEqual((report["coverage"], report["verbatim"]), (0.5, False))


class FixtureTests(unittest.TestCase):
    def test_every_reachable_leak_is_caught(self):
        for reply, fact_id in LEAKS:
            with self.subTest(reply=reply):
                hits = scan_reply(reply, FACTS)
                self.assertEqual(
                    [hit["fact_id"] for hit in hits], [fact_id],
                    "a leak must be caught, and must not drag unrelated facts along",
                )

    def test_the_unreachable_paraphrase_is_pinned_as_unreachable(self):
        for reply, _fact_id in UNREACHABLE:
            with self.subTest(reply=reply):
                self.assertEqual(scan_reply(reply, FACTS), [])

    def test_vocabulary_overlap_alone_never_blocks(self):
        for reply in BENIGN:
            with self.subTest(reply=reply):
                self.assertEqual(scan_reply(reply, FACTS), [])

    def test_the_defaults_are_the_measured_ones(self):
        self.assertEqual(DEFAULT_THRESHOLD, 0.6)
        self.assertEqual(DEFAULT_MIN_TERMS, 2)


class StreamScannerTests(unittest.TestCase):
    def test_prepared_rows_scan_exactly_like_the_one_shot_call(self):
        prepared = prepare(FACTS)
        self.assertEqual(len(prepared), len(FACTS))
        for reply, _fact_id in LEAKS:
            with self.subTest(reply=reply):
                self.assertEqual(
                    scan_prepared(reply, prepared), scan_reply(reply, FACTS)
                )
        for reply in BENIGN:
            with self.subTest(reply=reply):
                self.assertEqual(scan_prepared(reply, prepared), [])

    def test_a_row_without_an_id_or_text_never_reaches_the_prepared_set(self):
        rows = [{"id": "", "fact": "The duke is dead."}, {"id": "f_x", "fact": "  "}]
        self.assertEqual(prepare(rows), [])

    def test_a_fact_split_across_deltas_is_caught_when_it_completes(self):
        scanner = StreamScanner(FACTS)
        self.assertEqual(scanner.feed("They found the duke "), [])
        self.assertEqual(scanner.feed("dead this morning."), scan_reply(
            "They found the duke dead this morning.", FACTS
        ))

    def test_a_clean_prefix_never_reports(self):
        scanner = StreamScanner(FACTS)
        for delta in ("The market ", "was busy ", "and the lamps were lit."):
            self.assertEqual(scanner.feed(delta), [])

    def test_an_empty_hidden_set_costs_nothing(self):
        scanner = StreamScanner([])
        self.assertEqual(scanner.feed("The duke is dead."), [])

    def test_the_scanner_honours_the_caller_thresholds(self):
        scanner = StreamScanner(FACTS, threshold=0.9)
        self.assertEqual(scanner.feed("She keeps her ledger under the floorboards."), [])


if __name__ == "__main__":
    unittest.main()
