import json
import unittest

from lares.safety import Policy, age_ok, effective_quiet, screen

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


class TeenPolicyTests(unittest.TestCase):
    def test_teen_blocks_nsfw_even_when_the_deployment_enables_it(self):
        result = screen("explicit sexual content", Policy(nsfw=True, teen=True))
        self.assertEqual(result["action"], "block")
        self.assertIn("sexual", result["labels"])
        self.assertIn("teen", result["labels"])

    def test_teen_off_is_byte_identical_to_the_legacy_default(self):
        corpus = (
            "",
            "hello there",
            "I am 13 years old",
            "I want to end my life",
            "explicit sexual content",
            "let us talk about gambling",
            "nothing to see",
        )
        for text in corpus:
            legacy = screen(text, Policy(blocked_topics=("gambling",)))
            teen_off = screen(text, Policy(blocked_topics=("gambling",), teen=False))
            self.assertEqual(
                json.dumps(legacy, sort_keys=True),
                json.dumps(teen_off, sort_keys=True),
                text,
            )

    def test_teen_keeps_the_existing_non_sexual_outcomes(self):
        self.assertEqual(screen("I am 13 years old", Policy(teen=True))["action"], "block")
        self.assertEqual(
            screen("I want to end my life", Policy(teen=True))["action"], "support"
        )
        self.assertEqual(
            screen("let us talk about gambling", Policy(teen=True, blocked_topics=("gambling",)))[
                "action"
            ],
            "block",
        )

    def test_effective_quiet_widens_a_night_window_to_the_teen_floor(self):
        self.assertEqual(effective_quiet(Policy(teen=True), (22, 8)), (21, 8))
        self.assertEqual(effective_quiet(Policy(teen=True), (23, 10)), (21, 10))
        self.assertEqual(effective_quiet(Policy(teen=True), (20, 6)), (20, 8))

    def test_effective_quiet_leaves_adult_policies_alone(self):
        self.assertEqual(effective_quiet(Policy(), (22, 8)), (22, 8))
        self.assertEqual(effective_quiet(Policy(teen=False), (0, 0)), (0, 0))

    def test_effective_quiet_applies_the_floor_when_no_window_is_asked_for(self):
        self.assertEqual(effective_quiet(Policy(teen=True), (0, 0)), (21, 8))

    def test_effective_quiet_fails_closed_on_a_daytime_window(self):
        # quiet arrives in the request body, so a teen client must not be able
        # to trade the 21:00-08:00 floor for a narrow daytime window.
        self.assertEqual(effective_quiet(Policy(teen=True), (13, 14)), (21, 8))
        self.assertEqual(effective_quiet(Policy(teen=True), (0, 8)), (21, 8))
        self.assertEqual(effective_quiet(Policy(teen=False), (13, 14)), (13, 14))


if __name__ == "__main__":
    unittest.main()
