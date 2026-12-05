"""Regression tests for the Tavern ``character_book`` mapping (#31, #399)."""

import unittest

from lares.lore import entries_from_card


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


if __name__ == "__main__":
    unittest.main()
