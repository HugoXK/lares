"""#23 P20a: one token budget for a turn, spent by marginal utility.

The contract is small enough to state as tests: the persona and canon survive
any budget, droppable sections rank by utility per token and are recorded when
dropped, the plan is deterministic, and assembly keeps the user message last.
The estimator is crude by design, so the tests pin its two conventions and the
calibration knob rather than pretending it matches a provider.
"""

import unittest

from lares.context_budget import (
    SECTION_ORDER,
    Section,
    estimate_tokens,
    plan,
    sections_from_turn,
)


def turn(**overrides):
    parts = dict(
        system_text="You are Aurelia. Never invent a memory.",
        canon_text="Aurelia keeps the household ledger.",
        relics=[
            ("m-keep", "- the keeper adopted a cat named Miso", 0.9),
            ("m-drop", "- a long note " * 40, 0.1),
        ],
        history=[("user", "hello"), ("assistant", "you're back")],
        user_text="what do you remember?",
    )
    parts.update(overrides)
    return sections_from_turn(**parts)


class EstimateTests(unittest.TestCase):
    def test_ascii_and_cjk_conventions(self):
        self.assertEqual(estimate_tokens("abcd"), 1)
        self.assertEqual(estimate_tokens("abcdefgh"), 2)
        # One token per CJK character, regardless of the four-char rule.
        self.assertEqual(estimate_tokens("你好世界"), 4)

    def test_calibration_scales_the_estimate(self):
        self.assertEqual(estimate_tokens("abcdefgh", calibration=2.0), 4)
        self.assertEqual(estimate_tokens("abcdefgh", calibration=0.5), 1)


class RelicShapingTests(unittest.TestCase):
    """#521: cap one oversized relic, and charge duplicate text once."""

    def test_one_huge_relic_is_capped_and_still_ranked(self):
        huge = "- ledger note " * 200  # ~700 tokens: more than the whole budget
        sections = sections_from_turn(
            system_text="You are Aurelia.",
            relics=[("m-huge", huge, 0.9), ("m-small", "- the cat is Miso", 0.4)],
            user_text="hi",
            max_item_tokens=40,
        )
        allocation = plan(sections, 80)
        rows = {row["name"]: row for row in allocation.sections}
        huge_row = rows["relics:0000:m-huge"]
        # Capped, not silently dropped: the huge memory still reaches the prompt.
        self.assertFalse(huge_row["dropped"])
        self.assertTrue(huge_row["truncated"])
        self.assertLessEqual(huge_row["tokens"], 40)
        self.assertIn("relics:0000:m-huge", allocation.compressed)
        # And it no longer eats the room the other relic needs.
        self.assertFalse(rows["relics:0001:m-small"]["dropped"])
        self.assertLessEqual(allocation.tokens_used, allocation.budget)

    def test_the_cap_is_opt_in_so_the_default_shape_is_unchanged(self):
        sections = sections_from_turn(
            system_text="s",
            relics=[("m-a", "- a" * 50, 0.9)],
            user_text="u",
        )
        relics = [section for section in sections if section.name.startswith("relics:")]
        self.assertEqual([section.max_tokens for section in relics], [None])
        self.assertFalse(any(section.compressible for section in relics))

    def test_duplicate_relic_text_is_charged_once(self):
        text = "- the keeper adopted a cat named Miso"
        parts = dict(
            system_text="s",
            user_text="u",
            relics=[("m-a", text, 0.5), ("m-b", "  " + text + "  ", 0.9)],
        )
        sections = sections_from_turn(**parts)
        relics = [section for section in sections if section.name.startswith("relics:")]
        # Same text once whitespace is stripped: the highest-utility copy wins.
        self.assertEqual([section.item_id for section in relics], ["m-b"])
        self.assertEqual(relics[0].utility, 0.9)
        alone = sections_from_turn(
            system_text="s", user_text="u",
            relics=[("m-b", "  " + text + "  ", 0.9)],
        )
        self.assertEqual(plan(sections, 1000).tokens_used, plan(alone, 1000).tokens_used)

        # A tie keeps the earliest position, so the choice is deterministic.
        tied = sections_from_turn(
            system_text="s", user_text="u",
            relics=[("first", text, 0.5), ("second", text, 0.5)],
        )
        self.assertEqual(
            [section.item_id for section in tied if section.name.startswith("relics:")],
            ["first"],
        )
        # And the caller can turn the collapse off.
        kept = sections_from_turn(
            system_text="s", user_text="u",
            relics=[("first", text, 0.5), ("second", text, 0.5)],
            collapse_duplicates=False,
        )
        self.assertEqual(
            [section.item_id for section in kept if section.name.startswith("relics:")],
            ["first", "second"],
        )


class PlanTests(unittest.TestCase):
    def test_protected_sections_survive_a_tiny_budget(self):
        allocation = plan(turn(), 1)
        kept = {row["name"] for row in allocation.sections if not row["dropped"]}
        self.assertLessEqual({"system", "canon", "user"}, kept)
        self.assertTrue(allocation.over_budget)

    def test_a_low_utility_section_is_dropped_and_recorded(self):
        allocation = plan(turn(), 120)
        dropped = {row["name"] for row in allocation.sections if row["dropped"]}
        self.assertIn("relics:0001:m-drop", dropped)
        self.assertIn("m-drop", allocation.dropped_ids)
        self.assertFalse(allocation.over_budget)
        self.assertLessEqual(allocation.tokens_used, allocation.budget)

    def test_a_capped_section_is_priced_at_what_it_is_charged(self):
        # A caller caps relics to keep them small; that must not make the relics
        # lose the auction to a dearer section with less utility. 500 tokens of
        # relics capped at 50 beats 25 tokens of history, so the relics are
        # charged their cap and history is dropped. Priced at the uncapped cost
        # (10/500 < 1/25) the order flips and the relics would be the dropped
        # one while 25 tokens of budget stayed spent on history.
        sections = [
            Section(name="persona", text="Persona.", utility=5.0),
            Section(
                name="relics:a", text="word " * 400, utility=10.0, max_tokens=50
            ),
            Section(name="history", text="tiny " * 20, utility=1.0),
        ]
        allocation = plan(sections, 60)
        by_name = {item["name"]: item for item in allocation.sections}
        self.assertFalse(by_name["relics:a"]["dropped"])
        self.assertTrue(by_name["relics:a"]["truncated"])
        self.assertEqual(by_name["relics:a"]["tokens"], 50)
        self.assertTrue(by_name["history"]["dropped"])
        self.assertFalse(by_name["history"]["truncated"])
        self.assertEqual(allocation.tokens_used, 52)

        # The tighter budget is the review's probe: the capped section cannot
        # fit whole, but it is already sanctioned to be shortened, so it takes
        # the room left rather than being dropped and leaving the budget unspent.
        tight = plan(sections, 40)
        by_name = {item["name"]: item for item in tight.sections}
        self.assertFalse(by_name["relics:a"]["dropped"])
        self.assertEqual(by_name["relics:a"]["tokens"], 38)
        self.assertTrue(by_name["history"]["dropped"])
        self.assertEqual(tight.tokens_used, 40)

    def test_compressible_section_is_truncated_not_dropped(self):
        sections = sections_from_turn(
            system_text="You are Aurelia.",
            summaries=["a summary that can lose detail " * 20],
            user_text="hi",
            summary_tokens=10,
        )
        allocation = plan(sections, 200)
        summaries = [row for row in allocation.sections if row["name"] == "summaries"]
        self.assertEqual(len(summaries), 1)
        self.assertFalse(summaries[0]["dropped"])
        self.assertTrue(summaries[0]["truncated"])

    def test_comparable_turns_are_dropped_oldest_first(self):
        # Equal-size turns, so price cannot decide the outcome and only recency
        # can: with the curve inverted the newest turn is the cheapest to lose
        # and this fixture kept it, so the old version of this test was green
        # while the prompt threw away the turn just before the user message.
        history = [("user", "t" * 64) for _ in range(4)]
        allocation = plan(
            sections_from_turn(system_text="s", history=history, user_text="u"), 60
        )
        dropped = {row["name"] for row in allocation.sections if row["dropped"]}
        kept = {row["name"] for row in allocation.sections if not row["dropped"]}
        self.assertEqual(dropped, {"history:0000"})
        self.assertIn("history:0003", kept)

    def test_the_newest_turn_is_never_auctioned_away(self):
        """The immediate context is pinned; older turns still trade on price.

        A 400-character assistant turn from one turn ago costs more than the
        whole band, so the old arithmetic dropped it and kept a 4-character turn
        from ten turns ago. A continuation cannot survive that shape: the re-ask
        would say "continue where you stopped" without the text, so the model
        restarts and the caller gets ``partial + a whole new answer`` (CR at
        a82b17dd). The newest turn is pinned the way ``fit_history`` always kept
        it, and the turn reports ``over_budget`` instead of silently losing it.
        """

        history = [("user", "a" * 4), ("assistant", "b" * 400)]
        allocation = plan(
            sections_from_turn(system_text="s", history=history, user_text="u"), 105
        )
        rows = {row["name"]: row for row in allocation.sections}
        self.assertFalse(rows["history:0001"]["dropped"])
        self.assertTrue(rows["history:0000"]["dropped"])

    def test_a_newer_turn_outranks_an_older_one(self):
        history = [("user", "a" * 64), ("user", "b" * 64), ("user", "c" * 64)]
        sections = sections_from_turn(system_text="s", history=history, user_text="u")
        utilities = {
            section.name: section.utility
            for section in sections
            if section.name.startswith("history:")
        }
        self.assertLess(utilities["history:0000"], utilities["history:0001"])
        self.assertLess(utilities["history:0001"], utilities["history:0002"])
        self.assertLessEqual(max(utilities.values()), 1.0)

    def test_the_plan_is_deterministic(self):
        self.assertEqual(plan(turn(), 200).to_dict(), plan(turn(), 200).to_dict())

    def test_assembly_keeps_canonical_order_and_the_user_message_last(self):
        allocation = plan(turn(), 400)
        text = allocation.text()
        self.assertTrue(text.startswith("You are Aurelia."))
        self.assertTrue(text.endswith("what do you remember?"))
        order = [SECTION_ORDER.index(row["name"].split(":")[0]) for row in allocation.sections]
        self.assertEqual(order, sorted(order))
        self.assertEqual(allocation.over_budget, allocation.tokens_used > allocation.budget)


if __name__ == "__main__":
    unittest.main()
