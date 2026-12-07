"""Generated model dataclasses round-trip and reject malformed payloads."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sdks" / "python"))

from lares_sdk import CharacterInput, ChatReply, Memory  # noqa: E402


class ModelRoundTripTests(unittest.TestCase):
    def test_character_input_round_trips_through_a_mapping(self):
        model = CharacterInput(
            name="Aurelia",
            description="A quiet archivist.",
            canon=["Keeps a notebook."],
        )
        payload = model.to_dict()
        self.assertEqual(payload["name"], "Aurelia")
        self.assertEqual(payload["canon"], ["Keeps a notebook."])
        self.assertEqual(CharacterInput.from_dict(payload), model)

    def test_character_input_requires_a_name_or_a_card(self):
        with self.assertRaises(ValueError) as caught:
            CharacterInput.from_dict({})
        self.assertIn("requires one of: name, card", str(caught.exception))

    def test_nested_chat_reply_model_is_decoded(self):
        model = ChatReply.from_dict(
            {
                "reply": "You keep a notebook.",
                "engine": "deterministic",
                "citations": [
                    {
                        "memory_id": "mem_1",
                        "text": "I keep a notebook by the window.",
                        "score": 0.9,
                    }
                ],
                "grounding": {"status": "grounded", "claims": []},
            }
        )
        self.assertEqual(model.reply, "You keep a notebook.")
        self.assertEqual(model.citations[0].memory_id, "mem_1")
        self.assertEqual(model.to_dict()["citations"][0]["memory_id"], "mem_1")

    def test_nested_mapping_is_rejected_instead_of_silently_coerced(self):
        with self.assertRaises(ValueError) as caught:
            ChatReply.from_dict(
                {
                    "reply": "hi",
                    "engine": "deterministic",
                    "citations": {"memory_id": "mem_1"},
                    "grounding": {"status": "grounded"},
                }
            )
        self.assertIn("citations must be a list", str(caught.exception))

    def test_memory_optional_fields_are_preserved_when_present(self):
        model = Memory.from_dict(
            {
                "id": "mem_1",
                "character_id": "lar_1",
                "text": "I prefer tea.",
                "branch": "main",
                "status": "active",
                "kind": "preference",
            }
        )
        self.assertEqual(model.kind, "preference")
        self.assertEqual(model.to_dict()["text"], "I prefer tea.")


if __name__ == "__main__":
    unittest.main()
