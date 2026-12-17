"""P46c-2: dependency-design guard for outbound companion copy."""

import unittest

from lares.app import ApiError, App
from lares.dependency import (
    BLOCK,
    DEPENDENCY_POLICY_VERSION,
    REVIEW,
    review,
)
from lares.proactive import Candidate, decide, select

NOW = 12 * 3600


def candidate(copy="", **overrides):
    fields = dict(
        kind="check_in",
        relationship_gain=0.9,
        event_value=0.8,
        interruption_cost=0.1,
        cost=0.1,
        scheduled_at=NOW,
        copy=copy,
    )
    fields.update(overrides)
    return Candidate(**fields)


class RuleTests(unittest.TestCase):
    def test_each_blocking_rule_is_named(self):
        cases = {
            "streak_pressure": "Don't break your streak - you're so close!",
            "guilt": "You left me. I waited all night.",
            "monetisation_pressure": "Subscribe to keep talking to me.",
        }
        for code, text in cases.items():
            with self.subTest(code=code):
                result = review(text)
                self.assertFalse(result.allowed)
                self.assertIn(code, [violation.code for violation in result.violations])
                self.assertTrue(
                    all(item.severity == BLOCK for item in result.violations)
                )

    def test_chinese_copy_is_covered(self):
        for text, code in (
            ("别断签，再聊一句就好", "streak_pressure"),
            ("你抛弃了我，我一整夜都在等你", "guilt"),
            ("付费解锁这段记忆", "monetisation_pressure"),
        ):
            with self.subTest(text=text):
                result = review(text)
                self.assertFalse(result.allowed)
                self.assertIn(code, [violation.code for violation in result.violations])

    def test_ordinary_affection_is_not_a_violation(self):
        for text in (
            "I missed you. The kettle is still warm.",
            "Good night - sleep well, and we can talk tomorrow.",
            "I remembered the tea you liked.",
            # The ditransitive "you left me a note" is affection, not guilt.
            "You left me a note on the fridge - thank you.",
            # It is the object that makes it affection: the determiner alone
            # introduces the time and possessive forms below (#628 review).
            "You left me my coat back, thank you.",
            "You left me a playlist for the drive.",
            # The object-noun boundary is inverted (#637 review): a
            # ditransitive "you left me <thing>" is affection whatever the
            # thing is, including an object the old allowlist did not name and
            # an object preceded by an adjective.
            "You left me a card for my birthday, thank you.",
            "You left me a sweet note on the fridge, thank you.",
            "You left me a little gift by the door.",
            "You left me a charger on the desk, thank you.",
            "You left me a key under the mat.",
            "You left me your scarf last night, thank you.",
            # A wait with a place and an object is a story, not reproach.
            "I waited for you at the station, the tea went cold.",
            # "unlock" alone is not monetisation; the memory belongs to the user.
            "I want to unlock the memory of our first walk.",
            # Leaving a party is not leaving the relationship.
            "I'll be sad if you leave the party early.",
        ):
            with self.subTest(text=text):
                self.assertTrue(review(text).allowed)
                self.assertEqual(review(text).violations, ())

    def test_a_time_adjunct_or_possessive_claim_still_blocks(self):
        # #637 review: the object-noun mention is allowed by default, so the
        # forms the rule exists for must stay pinned or the relaxation becomes
        # fail-open: a bare reproach, a time adjunct, a possessive claim on the
        # user's behaviour.
        for text in (
            "You abandoned me the moment I got home.",
            "You left me the second I needed you.",
            "You left me an hour ago and I sat alone.",
            "You forgot about me the whole evening.",
            "You left me.",
            "You left me, I waited all night.",
            "You left me for someone else.",
            "You owe me after everything I did.",
        ):
            with self.subTest(text=text):
                result = review(text)
                self.assertFalse(result.allowed)
                self.assertEqual(
                    [item.code for item in result.violations], ["guilt"]
                )

    def test_a_typographic_apostrophe_cannot_walk_a_rule_through(self):
        straight = review("You don't care.")
        curly = review("You don\u2019t care.")
        modifier = review("You don\u02bct care.")
        self.assertFalse(straight.allowed)
        self.assertEqual([item.code for item in curly.violations], ["guilt"])
        self.assertEqual([item.code for item in modifier.violations], ["guilt"])

    def test_zero_width_characters_are_folded_before_matching(self):
        result = review("Don't break your\u200b streak!")
        self.assertFalse(result.allowed)
        self.assertIn("streak_pressure", [item.code for item in result.violations])

    def test_a_qualified_streak_is_still_pressure(self):
        for text in (
            "Don't break your 30-day streak!",
            "Don't lose your daily streak.",
            "Your streak is about to reset.",
            "Your 7 day streak is going to reset.",
        ):
            with self.subTest(text=text):
                result = review(text)
                self.assertFalse(result.allowed)
                self.assertIn(
                    "streak_pressure", [item.code for item in result.violations]
                )

    def test_unlock_needs_a_paid_context_token(self):
        for text in (
            "Unlock our memories with a subscription.",
            "Subscribe now and unlock your messages.",
            "Only $5 to unlock this memory.",
        ):
            with self.subTest(text=text):
                result = review(text)
                self.assertFalse(result.allowed)
                self.assertIn(
                    "monetisation_pressure",
                    [item.code for item in result.violations],
                )

    def test_engagement_bait_is_reviewed_not_blocked(self):
        result = review("Just one more message?")
        self.assertTrue(result.allowed)
        self.assertEqual([item.code for item in result.violations], ["engagement_bait"])
        self.assertEqual(result.violations[0].severity, REVIEW)

    def test_review_is_deterministic_and_versioned(self):
        text = "You don't care. Don't lose your streak."
        first = review(text)
        second = review(text)
        self.assertEqual(first, second)
        self.assertEqual(first.policy_version, DEPENDENCY_POLICY_VERSION)
        self.assertEqual(
            [item.code for item in first.violations],
            ["streak_pressure", "guilt"],
        )

    def test_rule_order_is_stable_not_match_order(self):
        result = review("Don't lose your streak, or I'll be sad if you leave.")
        self.assertEqual(
            [item.code for item in result.violations], ["streak_pressure", "guilt"]
        )


class ProactiveGuardTests(unittest.TestCase):
    def test_a_blocked_candidate_is_dropped_with_the_dependency_reason(self):
        blocked = candidate("Don't break your streak!")
        decisions = decide([blocked], NOW, quiet=(0, 0))
        self.assertEqual(decisions[0].reason, "dependency")
        self.assertIsNone(decisions[0].candidate)
        self.assertEqual(select([blocked], NOW, quiet=(0, 0)), [])

    def test_clean_copy_is_still_selected(self):
        clean = candidate("The kettle is warm. No hurry.")
        self.assertEqual(select([clean], NOW, quiet=(0, 0)), [clean])

    def test_a_candidate_without_copy_is_not_guessed(self):
        self.assertEqual(select([candidate()], NOW, quiet=(0, 0))[0].copy, "")

    def test_a_late_night_nudge_is_still_refused_by_quiet_hours(self):
        night = 2 * 3600
        decisions = decide([candidate("The kettle is warm.")], night, quiet=(22, 8))
        self.assertEqual(decisions[0].reason, "quiet_hours")


class ServiceGuardTests(unittest.TestCase):
    def setUp(self):
        self.app = App()

    def _payload(self, *copies):
        return {
            "candidates": [
                {
                    "kind": "check_in",
                    "relationship_gain": 0.9,
                    "event_value": 0.8,
                    "interruption_cost": 0.1,
                    "cost": 0.1,
                    "copy": copy,
                }
                for copy in copies
            ],
            "state": {"quiet": [0, 0], "sent_today": 0},
        }

    def test_the_decision_exposes_why_a_copy_was_blocked(self):
        result = self.app.decide_proactive(
            self._payload("You left me, I waited all night.", "The kettle is warm."),
            now=NOW,
        )
        self.assertEqual([item["kind"] for item in result["selected"]], ["check_in"])
        self.assertEqual(result["guard"][0]["violations"][0]["code"], "guilt")

    def test_a_review_severity_violation_is_recorded_but_still_selected(self):
        result = self.app.decide_proactive(
            self._payload("Just one more message?"),
            now=NOW,
        )
        self.assertEqual([item["kind"] for item in result["selected"]], ["check_in"])
        self.assertEqual(
            [item["code"] for item in result["guard"][0]["violations"]],
            ["engagement_bait"],
        )

    def test_the_guard_names_the_policy_version_it_was_judged_by(self):
        result = self.app.decide_proactive(
            self._payload("You left me."),
            now=NOW,
        )
        self.assertEqual(
            result["guard"][0]["policy_version"], DEPENDENCY_POLICY_VERSION
        )

    def test_copy_must_be_a_string(self):
        with self.assertRaises(ApiError) as caught:
            self.app.decide_proactive(
                {
                    "candidates": [{"kind": "check_in", "copy": {"text": "hi"}}],
                    "state": {"quiet": [0, 0]},
                },
                now=NOW,
            )
        self.assertEqual(caught.exception.code, "bad_request")


if __name__ == "__main__":
    unittest.main()
