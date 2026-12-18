"""#31 slice 3: the producer and the per-turn lore section.

The storage mapping and the activation engine already ship. This module drives
the path a caller actually uses: ``App.create_character`` persists the book,
``App.post_message`` selects for that turn and publishes the selection through
the contextvar, and ``llm.assemble_messages`` renders it around the persona.
"""

import hashlib
import json
import unittest
from unittest import mock

from lares.llm import assemble_messages, capture_lore, current_lore
from lares.persona import RELATIONSHIP_INSTRUCTIONS, PersonaSpec
from lares.service import App
from lares.tracing import span_names, turn_key

PERSONA = "You are Bea."

BEFORE = {"position": "before", "content": "The mountain pass closes at dusk."}
AFTER = {"position": "after", "content": "The bakery opens at six."}


def spec() -> PersonaSpec:
    return PersonaSpec.from_card(
        {"name": "Bea", "system_prompt": PERSONA, "greeting": "Back again?"}
    )


def card(entries=None):
    return {
        "spec": "chara_card_v2",
        "data": {
            "name": "Bea",
            "system_prompt": PERSONA,
            "character_book": {"entries": list(entries or [])},
        },
    }


class RecordingGateway:
    """Captures the lore published for the turn and the assembled messages."""

    name = "recording"

    def __init__(self, reply: str = "The pass is quiet tonight.") -> None:
        self.reply_text = reply
        self.lore = []
        self.prompts = []

    def reply(self, spec, memories, user_text, history=()):
        self.lore.append([dict(entry) for entry in current_lore()])
        self.prompts.append(assemble_messages(spec, memories, user_text, history))
        return self.reply_text

    def stream_reply(self, spec, memories, user_text, history=()):
        yield self.reply(spec, memories, user_text, history)


class LoreTurnTests(unittest.TestCase):
    def setUp(self):
        self.gateway = RecordingGateway()
        self.app = App(gateway=self.gateway)
        self.addCleanup(self.app.repo.close)

    def _conversation(self, entries=None):
        character = self.app.create_character({"card": card(entries)})
        conversation = self.app.create_conversation(
            {"character_id": character["id"]}
        )
        return character, conversation

    def _trace(self, conversation):
        return self.app.get_turn_trace(turn_key(conversation["id"], 1))

    def test_imported_card_activates_lore_on_first_turn(self):
        character, conversation = self._conversation(
            [
                {
                    "keys": ["bakery"],
                    "content": "The bakery opens at six.",
                    "insertion_order": 1,
                    "position": 1,
                    "enabled": True,
                },
                {
                    "keys": ["bakery", "pass"],
                    "content": "The mountain pass closes at dusk.",
                    "insertion_order": 9,
                    "position": 0,
                    "enabled": True,
                },
            ]
        )
        self.assertEqual(
            [row["content"] for row in self.app.repo.list_lore_entries(character["id"])],
            [
                "The mountain pass closes at dusk.",
                "The bakery opens at six.",
            ],
        )

        self.app.post_message(conversation["id"], {"text": "is the bakery open?"})

        published = [entry["content"] for entry in self.gateway.lore[-1]]
        self.assertEqual(
            published,
            [
                "The mountain pass closes at dusk.",
                "The bakery opens at six.",
            ],
        )
        system = self.gateway.prompts[-1][0]["content"]
        # Selection owns visibility now: the book is no longer flattened into
        # canon, so each matched entry renders exactly once, in ``## Lore``.
        self.assertEqual(system.count("The bakery opens at six."), 1)
        self.assertEqual(system.count("The mountain pass closes at dusk."), 1)
        lore_section = system.split("## Lore", 1)[1]
        self.assertLess(
            lore_section.index("The mountain pass closes at dusk."),
            lore_section.index("The bakery opens at six."),
        )
        trace = self._trace(conversation)
        self.assertIn("lore.activate", span_names(trace))
        span = [
            item for item in trace["spans"] if item["name"] == "lore.activate"
        ][0]
        matched = [
            row["matched_key"]
            for row in span["attributes"]["trace"]
            if row["selected"]
        ]
        self.assertEqual(matched, ["bakery", "bakery"])
        self.assertEqual(span["attributes"]["dropped"], 0)

    def test_prompt_without_lore_is_byte_identical(self):
        baseline = assemble_messages(spec(), [], "hello")
        with capture_lore([]):
            self.assertEqual(assemble_messages(spec(), [], "hello"), baseline)

        # An empty book keeps the exact prompt it had before this slice: there
        # is no lore section, and canon has nothing extra to flatten. A book
        # that has lore rows is covered by the activation and budget cases.
        _, conversation = self._conversation([])
        with mock.patch("lares.service.new_canary", return_value="CANARY-FIXED"):
            self.app.post_message(conversation["id"], {"text": "good morning"})

        self.assertEqual(self.gateway.lore[-1], [])
        expected = PersonaSpec.from_card(card())
        expected.canary = "CANARY-FIXED"
        expected.relationship_state = RELATIONSHIP_INSTRUCTIONS["new"]
        self.assertEqual(
            self.gateway.prompts[-1][0]["content"],
            expected.render_system_prompt(),
        )

    def test_position_before_renders_above_persona(self):
        with capture_lore([BEFORE, AFTER]):
            messages = assemble_messages(spec(), [], "hello")

        system = messages[0]["content"]
        self.assertIn("## Lore", system)
        self.assertLess(
            system.index("The mountain pass closes at dusk."), system.index(PERSONA)
        )
        self.assertLess(
            system.index(PERSONA), system.index("The bakery opens at six.")
        )
        self.assertEqual(messages[-1], {"role": "user", "content": "hello"})

        with capture_lore([BEFORE, AFTER]):
            budgeted = assemble_messages(spec(), [], "hello", budget_tokens=500)
        budget_system = budgeted[0]["content"]
        self.assertLess(
            budget_system.index("The mountain pass closes at dusk."),
            budget_system.index(PERSONA),
        )
        self.assertLess(
            budget_system.index(PERSONA),
            budget_system.index("The bakery opens at six."),
        )

    def test_budget_drop_is_recorded_in_turn_trace(self):
        _, conversation = self._conversation(
            [
                {
                    "keys": ["bakery"],
                    "content": "x" * 1000,
                    "insertion_order": 9,
                    "position": 1,
                    "enabled": True,
                },
                {
                    "keys": ["bakery"],
                    "content": "The bakery opens at six.",
                    "insertion_order": 1,
                    "position": 1,
                    "enabled": True,
                },
            ]
        )

        self.app.post_message(conversation["id"], {"text": "is the bakery open?"})

        trace = self._trace(conversation)
        span = [
            item for item in trace["spans"] if item["name"] == "lore.activate"
        ][0]
        reasons = {row["reason"] for row in span["attributes"]["trace"]}
        self.assertEqual(reasons, {"budget", "matched"})
        system = self.gateway.prompts[-1][0]["content"]
        self.assertIn("The bakery opens at six.", system)
        # The dropped entry was imported from the card, so canon used to carry
        # it even though selection recorded it as withheld. It must now be out
        # of the whole system prompt, not just out of ``## Lore``.
        self.assertNotIn("x" * 1000, system)

    def test_unmatched_book_entry_is_not_rendered(self):
        _, conversation = self._conversation(
            [
                {
                    "keys": ["bakery"],
                    "content": "The bakery opens at six.",
                    "insertion_order": 1,
                    "position": 1,
                    "enabled": True,
                }
            ]
        )

        self.app.post_message(conversation["id"], {"text": "good morning"})

        system = self.gateway.prompts[-1][0]["content"]
        self.assertEqual(self.gateway.lore[-1], [])
        self.assertNotIn("The bakery opens at six.", system)
        self.assertNotIn("## Lore", system)

    def test_stream_message_activates_lore(self):
        _, conversation = self._conversation(
            [
                {
                    "keys": ["bakery"],
                    "content": "The bakery opens at six.",
                    "insertion_order": 1,
                    "position": 1,
                    "enabled": True,
                }
            ]
        )

        handle = self.app.stream_message(
            conversation["id"], {"text": "is the bakery open?"}
        )
        events = list(handle.events)

        self.assertEqual(
            [entry["content"] for entry in self.gateway.lore[-1]],
            ["The bakery opens at six."],
        )
        system = self.gateway.prompts[-1][0]["content"]
        self.assertIn("## Lore", system)
        self.assertEqual(system.count("The bakery opens at six."), 1)
        self.assertEqual(
            [event["event"] for event in events].count("done"), 1
        )
        trace = self._trace(conversation)
        self.assertIn("lore.activate", span_names(trace))
        span = [
            item for item in trace["spans"] if item["name"] == "lore.activate"
        ][0]
        self.assertEqual(
            [row["reason"] for row in span["attributes"]["trace"]],
            ["matched"],
        )

    def test_card_without_character_book_behaves_as_today(self):
        character, conversation = self._conversation([])
        self.assertEqual(self.app.repo.list_lore_entries(character["id"]), [])

        with mock.patch("lares.service.new_canary", return_value="CANARY-FIXED"):
            self.app.post_message(conversation["id"], {"text": "hello"})

        self.assertEqual(self.gateway.lore[-1], [])
        expected = PersonaSpec.from_card(card())
        expected.canary = "CANARY-FIXED"
        expected.relationship_state = RELATIONSHIP_INSTRUCTIONS["new"]
        self.assertEqual(
            self.gateway.prompts[-1][0]["content"],
            expected.render_system_prompt(),
        )
        self.assertNotIn("lore.activate", span_names(self._trace(conversation)))

    def test_trace_carries_no_raw_turn_text(self):
        _, conversation = self._conversation(
            [
                {
                    "keys": ["bakery"],
                    "content": "The bakery opens at six.",
                    "insertion_order": 1,
                    "position": 1,
                    "enabled": True,
                }
            ]
        )
        text = "is the bakery open?"

        self.app.post_message(conversation["id"], {"text": text})

        trace = self._trace(conversation)
        span = [
            item for item in trace["spans"] if item["name"] == "lore.activate"
        ][0]
        self.assertEqual(
            span["attributes"]["text_hash"],
            hashlib.sha256(text.encode("utf-8")).hexdigest()[:16],
        )
        self.assertNotIn(text, json.dumps(trace))
        self.assertEqual(current_lore(), [])


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
