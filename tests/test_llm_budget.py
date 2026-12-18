"""#23 P20a wiring: the turn's prompt is spent from one token budget.

``lares.context_budget`` shipped with eleven tests but nothing imported it, so
the character cap (``LARES_HISTORY_MAX_CHARS``) was still the only budget in
force. These tests pin the wiring: with a configured budget the planner decides
what each turn keeps, the pinned sections survive any budget, overflow is
visible on the trace instead of being swallowed, and with no budget configured
the old character-cap path is unchanged.
"""

import unittest
from unittest.mock import patch

from lares.config import Config
from lares.llm import (
    DEFAULT_MAX_HISTORY_CHARS,
    DeterministicGateway,
    as_messages,
    assemble_messages,
    build_gateway,
    fit_history,
)
from lares.memory import new_memory
from lares.persona import PersonaSpec
from lares.repository import InMemoryRepository
from lares.tracing import TraceCollector, capture_trace

SPEC = PersonaSpec.from_card(
    {
        "name": "Aurelia",
        "description": "An archivist who keeps the household ledger.",
        "personality": "Warm and precise.",
        "system_prompt": "Stay in character. Never invent a memory.",
        "greeting": "You are back.",
        "canon": ["The city is called Mareth.", "Aurelia keeps the ledger."],
    }
)

MEMORIES = (
    new_memory("fact", "The keeper adopted a cat named Miso."),
    new_memory("fact", "They live in a flat above the shop."),
    new_memory("fact", "The ledger has a red cover."),
)

HISTORY = tuple(
    {"role": "user" if index % 2 == 0 else "assistant", "text": text}
    for index, text in enumerate(
        [
            "Do you remember the first winter?",
            "I remember the snow and the broken window.",
            "We fixed it with a piece of the crate.",
            "You said the ledger would outlive us both.",
            "I still keep it on the shelf by the door.",
            "Miso slept through the whole afternoon.",
        ]
    )
)

USER_TEXT = "What do you remember about the cat?"


def roles(messages):
    return [message["role"] for message in messages]


def prompt_text(messages):
    return "\n".join(message["content"] for message in messages)


class BudgetWiringTests(unittest.TestCase):
    def test_budget_replaces_the_character_cap(self):
        legacy = assemble_messages(
            SPEC, MEMORIES, USER_TEXT, HISTORY, max_history_chars=DEFAULT_MAX_HISTORY_CHARS
        )
        self.assertEqual(
            len(legacy) - 2,
            len(fit_history(HISTORY, DEFAULT_MAX_HISTORY_CHARS)),
            "the legacy path must stay the character cap, message count included",
        )

        budgeted = assemble_messages(SPEC, MEMORIES, USER_TEXT, HISTORY, budget_tokens=120)
        self.assertLess(
            len(budgeted) - 2,
            len(legacy) - 2,
            "a token budget has to be able to admit fewer turns than a 2400-char cap",
        )
        self.assertEqual(budgeted[0]["role"], "system")
        self.assertEqual(budgeted[-1], {"role": "user", "content": USER_TEXT})

    def test_tiny_budget_keeps_pinned_sections_and_still_renders(self):
        repo = InMemoryRepository()
        self.addCleanup(repo.close)
        collector = TraceCollector(
            repo, turn_id="conv:1", trace_id="t" * 32, turn=1, persist=False
        )

        with capture_trace(collector):
            messages = assemble_messages(
                SPEC, MEMORIES, USER_TEXT, HISTORY, max_history_chars=0, budget_tokens=1
            )

        # assemble_messages itself does not open a span; the gateway does. Use it
        # to prove the decision is traced, not just applied.
        #
        # At any budget the persona, the user's turn, and the newest history turn
        # survive: the last one is the immediate context a continuation has to
        # see, so it is pinned instead of auctioned, and the overflow is reported
        # as ``context_over_budget`` rather than silently dropping the prompt.
        self.assertEqual(roles(messages), ["system", "assistant", "user"])
        self.assertEqual(messages[-2]["content"], HISTORY[-1]["text"])
        self.assertIn("Mareth", messages[0]["content"], "canon must survive any budget")
        self.assertEqual(messages[-1]["content"], USER_TEXT)

    def test_gateway_records_over_budget_on_the_trace(self):
        repo = InMemoryRepository()
        self.addCleanup(repo.close)
        collector = TraceCollector(
            repo, turn_id="conv:1", trace_id="t" * 32, turn=1, persist=False
        )
        gateway = DeterministicGateway(budget_tokens=1)

        with capture_trace(collector):
            gateway.reply(SPEC, MEMORIES, USER_TEXT, HISTORY)

        trace = collector.finish()
        spans = [span for span in trace["spans"] if span["name"] == "prompt.assemble"]
        self.assertEqual(len(spans), 1, "the budget decision must be traced")
        attributes = spans[0]["attributes"]
        self.assertTrue(attributes["context_over_budget"])
        self.assertEqual(attributes["context_budget_tokens"], 1)
        self.assertTrue(attributes["context_dropped_ids"])
        self.assertGreater(attributes["context_tokens_used"], 1)
        self.assertEqual(attributes["context_section_count"], 11)

    def test_empty_history_adds_no_section(self):
        for history in ((), None):
            messages = assemble_messages(
                SPEC, MEMORIES, USER_TEXT, history, budget_tokens=400
            )
            self.assertEqual(roles(messages), ["system", "user"])
            self.assertIn("Miso", messages[0]["content"])

    def test_no_budget_config_keeps_the_character_cap_path(self):
        self.assertEqual(
            assemble_messages(SPEC, MEMORIES, USER_TEXT, HISTORY),
            assemble_messages(SPEC, MEMORIES, USER_TEXT, HISTORY, budget_tokens=None),
        )
        self.assertEqual(
            assemble_messages(SPEC, MEMORIES, USER_TEXT, HISTORY),
            as_messages(SPEC, MEMORIES, USER_TEXT, HISTORY),
        )
        self.assertGreater(len(assemble_messages(SPEC, MEMORIES, USER_TEXT, HISTORY)), 2)

    def test_history_is_dropped_before_relics(self):
        """Overflow spends the cheapest turns first: old history before any relic."""

        dropped_at = None
        for budget in (800, 600, 400, 320, 260, 200, 160, 120, 90, 60, 40, 20, 1):
            messages = assemble_messages(
                SPEC, MEMORIES, USER_TEXT, HISTORY, budget_tokens=budget
            )
            text = prompt_text(messages)
            relics_kept = sum(1 for memory in MEMORIES if memory.text in text)
            history_kept = sum(1 for turn in HISTORY if turn["text"] in text)
            if history_kept < len(HISTORY):
                dropped_at = budget
                self.assertEqual(
                    relics_kept,
                    len(MEMORIES),
                    f"relics were dropped at budget {budget} before history was",
                )
                self.assertIn("Mareth", messages[0]["content"])
                break

        self.assertIsNotNone(dropped_at, "no budget in the sweep dropped any history")

    def test_oldest_history_is_dropped_first(self):
        messages = assemble_messages(SPEC, MEMORIES, USER_TEXT, HISTORY, budget_tokens=60)
        text = prompt_text(messages)
        kept = [index for index, turn in enumerate(HISTORY) if turn["text"] in text]
        if kept:
            self.assertEqual(
                kept,
                list(range(kept[0], len(HISTORY))),
                "history must be dropped from the oldest end, not from the middle",
            )

    def test_budget_is_deterministic(self):
        first = assemble_messages(SPEC, MEMORIES, USER_TEXT, HISTORY, budget_tokens=200)
        second = assemble_messages(SPEC, MEMORIES, USER_TEXT, HISTORY, budget_tokens=200)
        self.assertEqual(first, second)

    def test_config_reads_the_budget_from_env(self):
        with patch.dict("os.environ", {"LARES_CONTEXT_BUDGET_TOKENS": "400"}, clear=False):
            self.assertEqual(Config.from_env().context_budget_tokens, 400)
        with patch.dict("os.environ", {}, clear=True):
            self.assertIsNone(Config.from_env().context_budget_tokens)

    def test_zero_or_negative_budget_is_off(self):
        for budget in (0, -5):
            self.assertEqual(
                assemble_messages(SPEC, MEMORIES, USER_TEXT, HISTORY, budget_tokens=budget),
                assemble_messages(SPEC, MEMORIES, USER_TEXT, HISTORY),
            )

    def test_build_gateway_carries_the_budget(self):
        gateway = build_gateway(Config(context_budget_tokens=400, model_retries=0))
        self.assertIsInstance(gateway, DeterministicGateway)
        self.assertEqual(gateway.budget_tokens, 400)


if __name__ == "__main__":
    unittest.main()
