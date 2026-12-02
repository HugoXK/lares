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

    def test_decimals_and_abbreviations_do_not_split_sentences(self):
        # #288 review B1: a split inside "3.5" leaves "5 dollars…" as a
        # one-token fragment that is then scored as a false unsupported claim.
        self.assertEqual(
            split_sentences("I paid 3.5 dollars for the tea. It was cold."),
            ["I paid 3.5 dollars for the tea.", "It was cold."],
        )
        self.assertEqual(
            split_sentences("Dr. Mira said hello."),
            ["Dr. Mira said hello."],
        )
        self.assertEqual(
            split_sentences("Use e.g. a lamp. Then leave."),
            ["Use e.g. a lamp.", "Then leave."],
        )

    def test_quotes_and_ellipses_stay_inside_their_sentence(self):
        # #288 review F2: quoted speech and "..." are not sentence boundaries.
        self.assertEqual(
            split_sentences('She said "I like tea. I like coffee." Then left.'),
            ['She said "I like tea. I like coffee." Then left.'],
        )
        self.assertEqual(
            split_sentences("Wait... I remember the tea."),
            ["Wait... I remember the tea."],
        )
        # An em dash is not a terminator either; the CJK full stop still is.
        self.assertEqual(
            split_sentences("他走了——我又想起你。"),
            ["他走了——我又想起你。"],
        )

    def test_short_declaratives_are_claims(self):
        # #288 review B2/F3: two content tokens are enough to assert something;
        # the gate of three dropped these silently, which is the fail-open
        # direction P16 exists to close.
        self.assertTrue(is_claim("I like tea."))
        self.assertTrue(is_claim("I live in Lisbon."))
        self.assertTrue(is_claim("You live in Lisbon."))
        self.assertFalse(is_claim("I'm here."))
        self.assertFalse(is_claim("Tea tea tea."))

    def test_imperative_opener_peels_to_the_clause_behind_it(self):
        # #288 review B3: the greeting peel is shared with imperative openers,
        # so an assertion behind "Tell me:" is scored instead of riding free.
        self.assertTrue(is_claim("Tell me: you had a dog in Lisbon."))
        self.assertTrue(
            is_claim("Let me check: you had a dog named Rex in Lisbon.")
        )
        self.assertTrue(is_claim("Tell me I'm a marine biologist."))
        # A request with no clause behind the frame stays free.
        self.assertFalse(is_claim("Tell me a story."))
        self.assertFalse(is_claim("Tell me how today felt."))

    def test_cjk_greeting_opener_is_a_known_limitation(self):
        # #288 review F1: only ASCII greetings are peeled, so a CJK greeting
        # glued to a claim stays part of it. That errs on the fail-closed side
        # (the greeting tokens dilute coverage instead of exempting the
        # sentence) and is tracked as a follow-up, not fixed here.
        self.assertTrue(is_claim("嗨 我记得：我喜欢茶。"))
