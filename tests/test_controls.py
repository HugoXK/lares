"""#20 controls S1: deterministic do-not-remember pattern primitives."""

import unittest

from lares.controls import (
    normalize_pattern,
    pattern_matches,
    pattern_tokens,
    pattern_warning,
)


class PatternNormalizeTests(unittest.TestCase):
    def test_normalise_folds_case_and_whitespace_idempotently(self):
        once = normalize_pattern("  My\t  Address  ")
        self.assertEqual(once, "my address")
        self.assertEqual(normalize_pattern(once), once)

    def test_empty_input_normalises_to_empty(self):
        for value in ("", "   ", None):
            self.assertEqual(normalize_pattern(value), "")


class PatternTokenTests(unittest.TestCase):
    def test_tokens_are_content_words_through_the_retrieval_stemmer(self):
        self.assertEqual(pattern_tokens("My Emails"), {"email"})
        self.assertEqual(pattern_tokens("medications"), {"medication"})
        self.assertEqual(pattern_tokens("the"), set())

    def test_matching_is_token_boundary_not_substring(self):
        self.assertTrue(pattern_matches("tea", "I prefer tea over coffee."))
        self.assertFalse(pattern_matches("tea", "I have a teapot."))
        self.assertTrue(pattern_matches("my address", "My address is 12 Example Street."))
        self.assertFalse(pattern_matches("my address", "I moved to Kyoto last spring."))

    def test_stopword_only_pattern_matches_nothing_instead_of_everything(self):
        self.assertFalse(pattern_matches("the", "the answer is tea"))


class PatternWarningTests(unittest.TestCase):
    def test_broad_or_empty_patterns_warn_instead_of_raising(self):
        for pattern in ("my", "the", "  ", "tea"):
            warning = pattern_warning(pattern)
            self.assertIsInstance(warning, str, pattern)
            self.assertTrue(warning.strip(), pattern)

    def test_a_specific_pattern_has_no_warning(self):
        self.assertIsNone(pattern_warning("my address"))
        self.assertIsNone(pattern_warning("medication schedule"))


if __name__ == "__main__":
    unittest.main()
