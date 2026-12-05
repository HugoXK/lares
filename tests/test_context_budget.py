"""#23 P20a: one token budget for a turn, spent by marginal utility.

The planner's contract is small enough to state as tests: the persona and canon
survive any budget, droppable sections are ranked by utility per token and
recorded when dropped, the plan is deterministic, and the assembled prompt keeps
the user message last. The estimator is crude by design, so the tests pin its
two conventions (CJK one token per character, other text four characters per
token) and the calibration knob rather than pretending it matches a provider.
"""

import io
import unittest
from contextlib import redirect_stdout

from lares import cli
from lares.context_budget import (
    estimate_error,
    estimate_tokens,
    plan,
    sections_from_turn,
)
from lares.llm import as_messages, assemble_messages, last_allocation
from lares.memory import new_memory
from lares.persona import PersonaSpec


def persona():
    return PersonaSpec.from_card(
        {
            "name": "Aurelia",
            "description": "A quiet archivist.",
            "personality": "Warm.",
            "system_prompt": "You are Aurelia. Never invent a memory.",
            "greeting": "You're back.",
            "canon": ["Aurelia keeps the household ledger."],
        }
    )


def relic(text, *, importance=0.5, **kwargs):
    return new_memory("fact", text, importance=importance, **kwargs)


class EstimateTests(unittest.TestCase):
    def test_ascii_and_cjk_conventions(self):
        self.assertEqual(estimate_tokens("abcd"), 1)
        self.assertEqual(estimate_tokens("abcdefgh"), 2)
        # One token per CJK character regardless of the four-char rule.
        self.assertEqual(estimate_tokens("你好世界"), 4)

    def test_calibration_scales_the_estimate(self):
        self.assertEqual(estimate_tokens("abcdefgh", calibration=2.0), 4)
        self.assertEqual(estimate_tokens("abcdefgh", calibration=0.5), 1)

    def test_estimate_error_is_none_without_an_observation(self):
        self.assertIsNone(estimate_error(10, None))
        self.assertIsNone(estimate_error(10, 0))
        self.assertEqual(estimate_error(10, 20), 0.5)


class PlanTests(unittest.TestCase):
    def sections(self):
        return sections_from_turn(
            system_text="You are Aurelia. Never invent a memory.",
            canon_text="Aurelia keeps the household ledger.",
            relics=[
                ("m-keep", "- the keeper adopted a cat named Miso", 0.9),
                ("m-drop", "- a long note " * 40, 0.1),
            ],
            history=[("user", "hello"), ("assistant", "you're back")],
            user_text="what do you remember?",
        )

    def test_protected_sections_survive_a_tiny_budget(self):
        allocation = plan(self.sections(), 1)
        kept = {row["name"] for row in allocation.sections if not row["dropped"]}
        self.assertIn("system", kept)
        self.assertIn("canon", kept)
        self.assertIn("user", kept)
        self.assertTrue(allocation.over_budget)

    def test_a_low_utility_section_is_dropped_and_recorded(self):
        # Room for the protected sections and the useful relic only.
        allocation = plan(self.sections(), 120)
        dropped = {row["name"]: row for row in allocation.sections if row["dropped"]}
        self.assertIn("relics:0001:m-drop", dropped)
        self.assertIn("m-drop", allocation.dropped_ids)
        self.assertFalse(allocation.over_budget)
        self.assertLessEqual(allocation.tokens_used, allocation.budget)

    def test_compressible_section_is_truncated_not_dropped(self):
        sections = sections_from_turn(
            system_text="You are Aurelia.",
            summaries=["a summary that can lose detail " * 20],
            user_text="hi",
            summary_tokens=10,
        )
        allocation = plan(sections, 200)
        summaries = [
            row for row in allocation.sections if row["name"] == "summaries"
        ]
        self.assertEqual(len(summaries), 1)
        self.assertFalse(summaries[0]["dropped"])
        self.assertTrue(summaries[0]["truncated"])

    def test_the_plan_is_deterministic(self):
        first = plan(self.sections(), 200).to_dict()
        second = plan(self.sections(), 200).to_dict()
        self.assertEqual(first, second)

    def test_allocation_text_joins_kept_sections_in_order(self):
        allocation = plan(self.sections(), 400)
        text = allocation.text()
        self.assertTrue(text.startswith("You are Aurelia."))
        self.assertTrue(text.endswith("what do you remember?"))


class AssembleTests(unittest.TestCase):
    def setUp(self):
        self.spec = persona()
        self.memories = [
            relic("the keeper adopted a cat named Miso", importance=0.9),
            relic("word " * 400, importance=0.05),
        ]

    def test_default_assembly_is_unchanged_and_runs_no_plan(self):
        messages = assemble_messages(self.spec, self.memories, "hello", ())
        self.assertEqual(messages[-1], {"role": "user", "content": "hello"})
        system = messages[0]["content"]
        self.assertIn("## Relevant memories", system)
        for memory in self.memories:
            self.assertIn(memory.text, system)
        self.assertIsNone(last_allocation())

    def test_a_tight_budget_drops_the_useless_relic(self):
        messages = assemble_messages(
            self.spec, self.memories, "hello", (), context_budget=200
        )
        allocation = last_allocation()
        self.assertIsNotNone(allocation)
        self.assertIn(self.memories[1].id, allocation.dropped_ids)
        self.assertNotIn(self.memories[1].text, messages[0]["content"])
        self.assertIn(self.memories[0].text, messages[0]["content"])
        self.assertEqual(messages[-1]["content"], "hello")

    def test_history_is_dropped_oldest_first_when_the_budget_is_tight(self):
        history = [
            {"role": "user", "text": "oldest " * 60},
            {"role": "assistant", "text": "answer " * 60},
            {"role": "user", "text": "newest " * 5},
        ]
        messages = assemble_messages(
            self.spec,
            [],
            "hello",
            history,
            max_history_chars=10000,
            context_budget=140,
        )
        joined = "\n".join(
            message["content"] for message in messages if message["role"] != "system"
        )
        self.assertIn("newest", joined)
        self.assertNotIn("oldest", joined)

    def test_as_messages_forwards_the_budget(self):
        messages = as_messages(
            self.spec, self.memories, "hello", context_budget=200
        )
        self.assertIsNotNone(last_allocation())
        self.assertEqual(messages[-1]["content"], "hello")


class CliTraceTests(unittest.TestCase):
    def run_cli(self, argv):
        output = io.StringIO()
        with redirect_stdout(output):
            code = cli.main(argv)
        return code, output.getvalue()

    def test_ask_trace_prints_the_allocation(self):
        code, output = self.run_cli(
            ["ask", "--trace", "--budget", "200", "what do you remember"]
        )
        self.assertEqual(code, 0)
        self.assertIn("Context budget:", output)
        self.assertIn("budget 200 tokens", output)
        self.assertIn("protected", output)
        self.assertIn("dropped ids:", output)

    def test_ask_without_a_budget_says_the_planner_is_off(self):
        code, output = self.run_cli(
            ["ask", "--trace", "what do you remember"]
        )
        self.assertEqual(code, 0)
        self.assertIn("off (LARES_CONTEXT_BUDGET_TOKENS=0)", output)

    def test_ask_without_trace_does_not_print_a_plan(self):
        code, output = self.run_cli(["ask", "what do you remember"])
        self.assertEqual(code, 0)
        self.assertNotIn("Context budget:", output)


if __name__ == "__main__":
    unittest.main()
