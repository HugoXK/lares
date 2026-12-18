import hashlib
import json
import unittest

from lares.lore import (
    LORE_BUDGET_TOKENS,
    LORE_REASONS,
    LoreTrace,
    entries_from_card,
    estimate_tokens,
    select,
)


def entry(entry_id, keys, content="lore text", priority=0, ordinal=0, **extra):
    value = {
        "id": entry_id,
        "keys": keys,
        "content": content,
        "priority": priority,
        "position": "after",
        "enabled": 1,
        "ordinal": ordinal,
    }
    value.update(extra)
    return value


class MatchingTests(unittest.TestCase):
    def test_an_ascii_key_matches_a_whole_word_only(self):
        entries = [entry("a", ["art"])]

        selected, trace = select(entries, "I love heart surgery")
        self.assertEqual(selected, [])
        self.assertEqual(trace[0]["reason"], "no_match")

        selected, trace = select(entries, "The art is old")
        self.assertEqual([item["id"] for item in selected], ["a"])
        self.assertEqual(trace[0]["matched_key"], "art")

    def test_matching_is_casefolded_and_nfkc_normalised(self):
        selected, _ = select([entry("a", ["ＢＡＫＥＲＹ"])], "the Bakery opens")
        self.assertEqual([item["id"] for item in selected], ["a"])

    def test_a_cjk_key_matches_on_bigrams(self):
        entries = [entry("a", ["面包店"])]
        selected, _ = select(entries, "街角的面包店六点关门")
        self.assertEqual([item["id"] for item in selected], ["a"])

        selected, _ = select(entries, "我只买了面包")
        self.assertEqual(selected, [])

    def test_a_single_character_cjk_key_is_a_substring(self):
        selected, _ = select([entry("a", ["雨"])], "外面下雨了")
        self.assertEqual([item["id"] for item in selected], ["a"])

    def test_secondary_keys_are_an_and_filter(self):
        entries = [
            entry("a", ["bakery"], secondary_keys=["rain"]),
            entry("b", ["bakery"], secondary_keys=["sun"]),
        ]

        selected, trace = select(entries, "the bakery in the rain")
        self.assertEqual([item["id"] for item in selected], ["a"])
        reasons = {row["entry_id"]: row["reason"] for row in trace}
        self.assertEqual(reasons, {"a": "matched", "b": "secondary_missing"})


class OrderAndBudgetTests(unittest.TestCase):
    def test_priority_then_ordinal_decides_the_order(self):
        entries = [
            entry("low", ["x"], priority=1, ordinal=0),
            entry("high", ["x"], priority=9, ordinal=2),
            entry("high-first", ["x"], priority=9, ordinal=1),
        ]

        selected, _ = select(entries, "x")
        self.assertEqual([item["id"] for item in selected], ["high-first", "high", "low"])

    def test_disabled_never_activates(self):
        selected, trace = select([entry("a", ["rain"], enabled=0)], "rain")
        self.assertEqual(selected, [])
        self.assertEqual(trace[0]["reason"], "disabled")

    def test_budget_skips_an_expensive_entry_and_keeps_walking(self):
        entries = [
            entry("expensive", ["rain"], content="x" * 400, priority=9),
            entry("cheap", ["rain"], content="x" * 4, priority=1),
        ]

        selected, trace = select(entries, "rain", budget_tokens=10)
        self.assertEqual([item["id"] for item in selected], ["cheap"])
        reasons = {row["entry_id"]: row["reason"] for row in trace}
        self.assertEqual(reasons, {"expensive": "budget", "cheap": "matched"})
        self.assertLessEqual(sum(row["tokens"] for row in trace if row["selected"]), 10)

    def test_the_default_budget_is_two_hundred_tokens(self):
        self.assertEqual(LORE_BUDGET_TOKENS, 200)


class TraceTests(unittest.TestCase):
    def test_every_row_has_the_closed_shape_and_reason(self):
        rows = [
            entry("ok", ["rain"]),
            entry("off", ["rain"], enabled=0),
            entry("none", ["snow"]),
            entry("second", ["rain"], secondary_keys=["sun"]),
            entry("big", ["rain"], content="x" * 1000),
        ]
        selected, trace = select(rows, "rain", budget_tokens=40)

        self.assertIsInstance(trace, LoreTrace)
        self.assertIsInstance(trace, list)
        self.assertEqual(len(trace), len(rows))
        for row in trace:
            self.assertEqual(
                set(row),
                {"entry_id", "matched_key", "priority", "position",
                 "tokens", "selected", "reason"},
            )
            self.assertIn(row["reason"], LORE_REASONS)
        self.assertEqual(
            [row["id"] for row in selected], ["ok"]
        )

    def test_the_trace_carries_a_text_hash_not_the_turn(self):
        text = "the bakery in the rain"
        _, trace = select([entry("a", ["bakery"])], text)

        self.assertEqual(trace.text_hash, hashlib.sha256(text.encode("utf-8")).hexdigest()[:16])
        self.assertNotIn(text, json.dumps({"hash": trace.text_hash}))

    def test_an_empty_bank_is_not_an_error(self):
        selected, trace = select([], "rain")
        self.assertEqual((selected, list(trace)), ([], []))
        self.assertEqual(trace.text_hash, hashlib.sha256(b"rain").hexdigest()[:16])

    def test_select_accepts_storage_entries_from_a_card(self):
        card = {"data": {"character_book": {"entries": [
            {"keys": ["bakery"], "content": "The bakery closes at six.",
             "insertion_order": 3, "position": 1},
        ]}}}
        selected, trace = select(entries_from_card(card), "the bakery")
        self.assertEqual([item["content"] for item in selected],
                         ["The bakery closes at six."])
        self.assertEqual(trace[0]["position"], "after")
        self.assertEqual(trace[0]["matched_key"], "bakery")


class TokenEstimateTests(unittest.TestCase):
    def test_the_estimate_counts_cjk_per_character_and_latin_per_four(self):
        self.assertEqual(estimate_tokens(""), 0)
        self.assertEqual(estimate_tokens("abcd"), 1)
        self.assertEqual(estimate_tokens("abcde"), 2)
        self.assertEqual(estimate_tokens("面包店"), 3)


def _entry(**fields):
    """Map one book entry through the public card path."""

    raw = {"content": "Lore.", "insertion_order": 1}
    raw.update(fields)
    card = {"spec": "chara_card_v2", "data": {"character_book": {"entries": [raw]}}}
    entries = entries_from_card(card)
    assert len(entries) == 1
    return entries[0]


class EnabledFlagTests(unittest.TestCase):
    """``enabled`` is a V2 field; ``disabled``/``disable`` are older spellings."""

    def test_enabled_false_disables_the_entry(self):
        self.assertEqual(_entry(enabled=False)["enabled"], 0)

    def test_enabled_true_wins_over_a_disabled_flag(self):
        self.assertEqual(_entry(enabled=True, disabled=True)["enabled"], 1)

    def test_disabled_fallback(self):
        self.assertEqual(_entry(disabled=True)["enabled"], 0)
        self.assertEqual(_entry(disabled=False)["enabled"], 1)

    def test_disable_fallback(self):
        self.assertEqual(_entry(disable=True)["enabled"], 0)
        self.assertEqual(_entry(disable=False)["enabled"], 1)

    def test_enabled_wins_over_disable(self):
        self.assertEqual(_entry(enabled=True, disable=True)["enabled"], 1)
        self.assertEqual(_entry(enabled=False, disable=False)["enabled"], 0)

    def test_absent_flags_default_to_active(self):
        self.assertEqual(_entry()["enabled"], 1)

    def test_string_false_flags_disable(self):
        for value in ("false", "FALSE", " 0 ", "no", "off"):
            with self.subTest(enabled=value):
                self.assertEqual(_entry(enabled=value)["enabled"], 0)
        for value in ("false", "0", "no", "off"):
            with self.subTest(disabled=value):
                self.assertEqual(_entry(disabled=value)["enabled"], 1)

    def test_string_true_flags_enable(self):
        for value in ("true", "TRUE", " 1 ", "yes", "on"):
            with self.subTest(enabled=value):
                self.assertEqual(_entry(enabled=value)["enabled"], 1)
        for value in ("true", "1", "yes", "on"):
            with self.subTest(disabled=value):
                self.assertEqual(_entry(disabled=value)["enabled"], 0)

    def test_other_strings_keep_their_truthiness(self):
        self.assertEqual(_entry(enabled="maybe")["enabled"], 1)
        self.assertEqual(_entry(disabled="maybe")["enabled"], 0)


class KeyToleranceTests(unittest.TestCase):
    """A hand-edited card must never crash the import on a bad key type."""

    def test_a_string_is_one_key(self):
        self.assertEqual(_entry(keys="harbor")["keys"], ["harbor"])

    def test_a_tuple_is_cleaned(self):
        self.assertEqual(_entry(keys=("harbor", 7, "", "  tide  "))["keys"],
                         ["harbor", "tide"])

    def test_numeric_keys_are_empty(self):
        self.assertEqual(_entry(keys=5)["keys"], [])

    def test_dict_keys_are_not_flattened_into_its_keys(self):
        self.assertEqual(_entry(keys={"harbor": 1})["keys"], [])

    def test_bool_keys_are_empty(self):
        self.assertEqual(_entry(keys=True)["keys"], [])

    def test_none_keys_are_empty(self):
        self.assertEqual(_entry(keys=None)["keys"], [])

    def test_a_mixed_list_keeps_only_strings(self):
        self.assertEqual(_entry(keys=["harbor", 7, None, "  tide  ", ""])["keys"],
                         ["harbor", "tide"])

    def test_secondary_keys_tolerate_the_same_shapes(self):
        self.assertEqual(_entry(secondary_keys=5)["secondary_keys"], [])
        self.assertEqual(_entry(secondary_keys={"night": 1})["secondary_keys"], [])
        self.assertEqual(_entry(secondary_keys=["night", 7, "  moon "])["secondary_keys"],
                         ["night", "moon"])


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
