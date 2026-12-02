import unittest

from lares.grounding import is_claim, split_sentences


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

