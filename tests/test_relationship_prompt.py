"""#29 follow-up: relationship state rendered as a prompt instruction."""

import math
import re
import unittest
from unittest import mock

from lares.llm import DeterministicGateway
from lares.relationship_prompt import (
    RelationshipPromptError,
    describe_relationship,
    render_relationship_instruction,
)
from lares.service import App
from lares.tracing import span_names, turn_key
from lares.turn_replay import run_turn_replay


class RecordingGateway(DeterministicGateway):
    name = "recording"
    provider = "reference"

    def __init__(self, *replies):
        super().__init__()
        self.replies = list(replies)
        self.prompts = []

    def reply(self, spec, memories, user_text, history=()):
        self.prompts.append(spec.render_system_prompt())
        if self.replies:
            return self.replies.pop(0)
        return super().reply(spec, memories, user_text, history=history)


def state(trust=0.0, intimacy=0.0, tension=0.0):
    return {"trust": trust, "intimacy": intimacy, "tension": tension}


class RelationshipPromptTests(unittest.TestCase):
    def test_every_band_renders_deterministic_non_numeric_copy(self):
        samples = [
            state(),
            state(0.3, 0.3, 0.3),
            state(0.9, 0.9, 0.0),
            state(0.9, 0.9, 0.9),
            state(0.1, 0.1, 0.9),
            state(1.5, -1.0, 2.0),
        ]
        for sample in samples:
            with self.subTest(state=sample):
                first = describe_relationship(sample)
                second = describe_relationship(sample)
                self.assertEqual(first, second)
                self.assertEqual(
                    first.context,
                    "trust={0},intimacy={1},tension={2}".format(
                        first.bands["trust"],
                        first.bands["intimacy"],
                        first.bands["tension"],
                    ),
                )
                self.assertTrue(first.instruction)
                self.assertIsNone(re.search(r"[0-9]", first.instruction))
                self.assertEqual(
                    render_relationship_instruction(sample),
                    first.instruction,
                )
                for value in sample.values():
                    self.assertNotIn(str(abs(float(value))), first.instruction)

    def test_each_copy_library_entry_is_reachable_without_unknown_labels(self):
        from lares import relationship_prompt as module

        seen_trust, seen_intimacy, seen_tension = set(), set(), set()
        for trust in (0.0, 0.4, 0.8):
            for intimacy in (0.0, 0.4, 0.8):
                for tension in (0.0, 0.4, 0.8):
                    prompt = describe_relationship(
                        state(trust, intimacy, tension)
                    )
                    bands = prompt.bands
                    self.assertIn(bands["trust"], module.TRUST_COPY)
                    self.assertIn(bands["intimacy"], module.INTIMACY_COPY)
                    self.assertIn(bands["tension"], module.TENSION_COPY)
                    seen_trust.add(bands["trust"])
                    seen_intimacy.add(bands["intimacy"])
                    seen_tension.add(bands["tension"])
                    if bands["tension"] == "high":
                        self.assertIn(module.TENSION_HIGH_CLOSENESS, prompt.instruction)
                        self.assertNotIn(
                            module.INTIMACY_COPY[bands["intimacy"]],
                            prompt.instruction,
                        )
                    else:
                        self.assertIn(
                            module.INTIMACY_COPY[bands["intimacy"]],
                            prompt.instruction,
                        )
        self.assertEqual(seen_trust, {"low", "medium", "high"})
        self.assertEqual(seen_intimacy, {"low", "medium", "high"})
        self.assertEqual(seen_tension, {"none", "some", "high"})

    def test_boundaries_and_missing_dimensions_are_explicit(self):
        self.assertEqual(describe_relationship(state(0.249)).bands["trust"], "low")
        self.assertEqual(describe_relationship(state(0.25)).bands["trust"], "medium")
        self.assertEqual(describe_relationship(state(0.599)).bands["trust"], "medium")
        self.assertEqual(describe_relationship(state(0.6)).bands["trust"], "high")
        self.assertEqual(describe_relationship({}).bands, {
            "trust": "low", "intimacy": "low", "tension": "none"})

    def test_malformed_state_raises_a_typed_error(self):
        for bad in (None, [], "state", 3):
            with self.subTest(state=bad), self.assertRaises(
                RelationshipPromptError
            ):
                describe_relationship(bad)
        for value in (True, False, "0.5", None, math.nan, math.inf, -math.inf):
            with self.subTest(value=value), self.assertRaises(
                RelationshipPromptError
            ):
                describe_relationship({"trust": value})


class RelationshipPromptServiceTests(unittest.TestCase):
    def _app(self, *replies):
        gateway = RecordingGateway(*replies)
        app = App(gateway=gateway, clock=lambda: 1000.0)
        self.addCleanup(app.repo.close)
        card = {
            "name": "Aurelia",
            "system_prompt": "You are Aurelia. Stay in character.",
            "canon": ["Aurelia keeps the household ledger."],
        }
        character = app.create_character({"card": card})
        conversation = app.create_conversation({"character_id": character["id"]})
        app.repo.save_relationship({
            "character_id": character["id"],
            "user_id": conversation["user_id"],
            "trust": 0.9,
            "intimacy": 0.8,
            "tension": 0.1,
            "updated_at": 1000.0,
        })
        return app, character, conversation, gateway

    def test_chat_prompt_and_trace_carry_the_qualitative_posture(self):
        app, _character, conversation, gateway = self._app()
        app.post_message(conversation["id"], {"text": "hello"}, now=1000.0)
        expected = render_relationship_instruction(state(0.9, 0.8, 0.1))
        self.assertIn("## relationship\n" + expected, gateway.prompts[0])
        trace = app.repo.get_turn_trace(turn_key(conversation["id"], 1))
        span = next(
            row for row in trace["spans"] if row["name"] == "prompt.assemble"
        )
        self.assertEqual(
            span["attributes"]["relationship_context"],
            "trust=high,intimacy=high,tension=none",
        )
        self.assertNotIn("0.9", trace["prompt_preview"])
        self.assertNotIn("trust=", trace["prompt_preview"])

    def test_regenerate_uses_the_same_relationship_prompt(self):
        app, _character, conversation, gateway = self._app(
            "Aurelia keeps the ledger.", "Aurelia keeps the ledger."
        )
        app.post_message(conversation["id"], {"text": "hello"}, now=1000.0)
        gateway.prompts.clear()
        app.regenerate(conversation["id"], {})
        expected = render_relationship_instruction(state(0.9, 0.8, 0.1))
        self.assertTrue(gateway.prompts)
        self.assertIn("## relationship\n" + expected, gateway.prompts[0])

    def test_replay_reconstructs_the_same_prompt_hash(self):
        app, _character, conversation, _gateway = self._app()
        app.post_message(conversation["id"], {"text": "hello"}, now=1000.0)
        report = run_turn_replay(
            app.repo, conversation["id"], 1, tenant_id="default"
        )
        self.assertTrue(report["prompt_matches"])
        self.assertTrue(report["output_matches"])

    def test_corrupt_state_is_skipped_without_failing_the_turn(self):
        app, _character, conversation, gateway = self._app()
        with mock.patch.object(
            app.repo,
            "decayed_relationship",
            return_value={"trust": "corrupt"},
        ):
            result = app.post_message(
                conversation["id"], {"text": "hello"}, now=1000.0
            )
        self.assertEqual(result["reply"], "I'm here.")
        self.assertNotIn("## relationship", gateway.prompts[0])
        trace = app.repo.get_turn_trace(turn_key(conversation["id"], 1))
        self.assertIn("prompt.assemble", span_names(trace))
        span = next(
            row for row in trace["spans"] if row["name"] == "prompt.assemble"
        )
        self.assertNotIn("relationship_context", span["attributes"])


if __name__ == "__main__":
    unittest.main()
