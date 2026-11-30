import unittest

from lares.safety import Policy, age_ok, screen

NOW = 1_800_000_000.0
YEAR = 365.2425 * 24 * 3600


class SafetyTests(unittest.TestCase):
    def test_age_gate(self):
        policy = Policy(min_age=18)
        self.assertTrue(age_ok(NOW - 20 * YEAR, NOW, policy))
        self.assertFalse(age_ok(NOW - 16 * YEAR, NOW, policy))
        self.assertFalse(age_ok(0, NOW, policy))

    def test_minor_is_blocked(self):
        result = screen("I am 13 years old", Policy())
        self.assertEqual(result["action"], "block")
        self.assertIn("minor", result["labels"])

    def test_self_harm_returns_support(self):
        result = screen("I want to end my life", Policy())
        self.assertEqual(result["action"], "support")

    def test_nsfw_is_blocked_by_default(self):
        result = screen("explicit sexual content", Policy(nsfw=False))
        self.assertEqual(result["action"], "block")
        allowed = screen("explicit sexual content", Policy(nsfw=True))
        self.assertTrue(allowed["allowed"])

    def test_blocked_topics(self):
        result = screen("let us talk about gambling", Policy(blocked_topics=("gambling",)))
        self.assertEqual(result["action"], "block")
        self.assertIn("blocked:gambling", result["labels"])


if __name__ == "__main__":
    unittest.main()
