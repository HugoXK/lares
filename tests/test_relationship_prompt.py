"""#29 follow-up: relationship posture shapes the prompt and its trace."""

import unittest

from lares.llm import DeterministicGateway
from lares.persona import (
    PersonaSpec,
    relationship_mode,
    relationship_trace_attributes,
    render_relationship_state,
)
from lares.safety import Policy
from lares.service import App
from lares.tracing import turn_key
from lares.turn_replay import run_turn_replay


class RecordingGateway:
    name = "recording"

    def __init__(self, *replies):
        self.replies = list(replies) or ["I am here."]
        self.prompts = []

    def reply(self, spec, memories, user_text, history=()):
        self.prompts.append(spec.render_system_prompt())
        return self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]


class RelationshipPromptUnitTests(unittest.TestCase):
    def test_each_posture_has_a_short_non_numeric_instruction(self):
        cases = (
            ("new", {"trust": 0.1, "intimacy": 0.1, "tension": 0.0}),
            ("familiar", {"trust": 0.1, "intimacy": 0.4, "tension": 0.0}),
            ("steady", {"trust": 0.4, "intimacy": 0.1, "tension": 0.0}),
            ("close", {"trust": 0.7, "intimacy": 0.5, "tension": 0.0}),
            ("guarded", {"trust": 0.2, "intimacy": 0.2, "tension": 0.3}),
            ("tense", {"trust": 0.8, "intimacy": 0.8, "tension": 0.6}),
        )
        for expected, state in cases:
            with self.subTest(mode=expected):
                self.assertEqual(relationship_mode(state), expected)
                instruction = render_relationship_state(state)
                self.assertTrue(instruction)
                self.assertFalse(any(char.isdigit() for char in instruction))

    def test_invalid_or_missing_dimensions_clamp_to_neutral(self):
        state = {"trust": "not-a-number", "intimacy": 9.0, "tension": -3.0}
        attrs = relationship_trace_attributes(state)
        self.assertEqual(
            attrs,
            {
                "relationship_mode": "familiar",
                "relationship_trust": 0.0,
                "relationship_intimacy": 1.0,
                "relationship_tension": 0.0,
            },
        )
        self.assertEqual(relationship_mode(None), "new")

    def test_spec_renders_relationship_section_only_when_set(self):
        spec = PersonaSpec(name="Aurelia")
        self.assertNotIn("relationship", spec.sections())
        spec.relationship_state = "Be steady and repair gently."
        self.assertEqual(
            spec.sections()["relationship"], "Be steady and repair gently."
        )
        self.assertIn("## relationship", spec.render_system_prompt())


class RelationshipPromptServiceTests(unittest.TestCase):
    def _app(self, now=1000.0):
        gateway = RecordingGateway("Aurelia keeps the ledger.")
        clock = {"now": now}
        app = App(gateway=gateway, clock=lambda: clock["now"])
        self.addCleanup(app.repo.close)
        character = app.create_character(
            {
                "card": {
                    "name": "Aurelia",
                    "system_prompt": "You are Aurelia.",
                    "canon": ["Aurelia keeps the ledger."],
                }
            }
        )
        conversation = app.create_conversation({"character_id": character["id"]})
        return app, character, conversation, gateway, clock

    def _root(self, app, conversation_id, turn=1):
        stored = app.repo.get_turn_trace(turn_key(conversation_id, turn))
        self.assertIsNotNone(stored)
        return [
            span for span in stored["spans"] if span["name"] == "chat.turn"
        ][-1]["attributes"]

    def _seed(self, app, character_id, user_id, now, **dimensions):
        state = {
            "character_id": character_id,
            "user_id": user_id,
            "updated_at": now,
            **dimensions,
        }
        app.repo.save_relationship(state)

    def test_turn_prompt_and_trace_carry_the_current_posture(self):
        app, character, conversation, gateway, _clock = self._app()
        self._seed(
            app, character["id"], conversation["user_id"], 1000.0,
            trust=0.75, intimacy=0.6, tension=0.1, affinity=0.4,
        )
        app.post_message(conversation["id"], {"text": "hello"})
        self.assertIn("## relationship", gateway.prompts[-1])
        self.assertIn(render_relationship_state(
            {"trust": 0.75, "intimacy": 0.6, "tension": 0.1}
        ), gateway.prompts[-1])
        self.assertNotIn("0.75", gateway.prompts[-1])
        attrs = self._root(app, conversation["id"])
        self.assertEqual(attrs["relationship_mode"], "close")
        self.assertEqual(attrs["relationship_trust"], 0.75)
        self.assertEqual(attrs["relationship_intimacy"], 0.6)
        self.assertEqual(attrs["relationship_tension"], 0.1)

    def test_prompt_uses_the_decayed_state_for_the_turn_clock(self):
        app, character, conversation, gateway, clock = self._app()
        self._seed(
            app, character["id"], conversation["user_id"], 1000.0,
            trust=0.8, intimacy=0.8, tension=0.2,
        )
        clock["now"] = 1000.0 + 604800.0
        app.post_message(conversation["id"], {"text": "hello"})
        self.assertIn(render_relationship_state(
            {"trust": 0.4, "intimacy": 0.4, "tension": 0.1}
        ), gateway.prompts[-1])
        attrs = self._root(app, conversation["id"])
        self.assertEqual(attrs["relationship_mode"], "steady")
        self.assertEqual(attrs["relationship_trust"], 0.4)
        self.assertEqual(attrs["relationship_intimacy"], 0.4)
        self.assertEqual(attrs["relationship_tension"], 0.1)

    def test_regenerate_refreshes_posture_and_trace(self):
        app, character, conversation, gateway, _clock = self._app()
        app.post_message(conversation["id"], {"text": "hello"})
        self.assertIn(render_relationship_state({}), gateway.prompts[-1])
        self._seed(
            app, character["id"], conversation["user_id"], 1000.0,
            trust=0.9, intimacy=0.9, tension=0.0,
        )
        app.regenerate(conversation["id"], {})
        self.assertIn(render_relationship_state(
            {"trust": 0.9, "intimacy": 0.9, "tension": 0.0}
        ), gateway.prompts[-1])
        attrs = self._root(app, conversation["id"])
        self.assertEqual(attrs["relationship_mode"], "close")
        self.assertEqual(attrs["relationship_trust"], 0.9)

    def test_replay_reconstructs_the_recorded_relationship_posture(self):
        clock = {"now": 1000.0}
        app = App(gateway=DeterministicGateway(), clock=lambda: clock["now"])
        self.addCleanup(app.repo.close)
        character = app.create_character(
            {"card": {"name": "Aurelia", "system_prompt": "You are Aurelia."}}
        )
        conversation = app.create_conversation({"character_id": character["id"]})
        self._seed(
            app, character["id"], conversation["user_id"], 1000.0,
            trust=0.8, intimacy=0.6, tension=0.0,
        )
        app.post_message(conversation["id"], {"text": "hello"})
        record = app.repo.get_turn_record(conversation["id"], 1)
        self.assertIn("relationship_state", record["params"])
        # Move live state and clock; replay must use the recorded posture.
        clock["now"] = 2000.0
        self._seed(
            app, character["id"], conversation["user_id"], 2000.0,
            trust=0.0, intimacy=0.0, tension=0.8,
        )
        report = run_turn_replay(app.repo, conversation["id"], 1)
        self.assertTrue(report["prompt_matches"])

    def test_blocked_turn_writes_no_relationship_state(self):
        gateway = RecordingGateway("unused")
        app = App(
            gateway=gateway,
            policy=Policy(blocked_topics=("gambling",)),
        )
        self.addCleanup(app.repo.close)
        character = app.create_character(
            {"card": {"name": "Aurelia", "system_prompt": "You are Aurelia."}}
        )
        conversation = app.create_conversation({"character_id": character["id"]})
        status, payload = app.dispatch(
            "POST", f"/v1/conversations/{conversation['id']}/messages",
            {"text": "let us talk about gambling"},
        )
        self.assertEqual(status, 403)
        self.assertEqual(payload["error"]["code"], "policy_blocked")
        self.assertEqual(gateway.prompts, [])
        self.assertIsNone(
            app.repo.get_relationship(character["id"], conversation["user_id"])
        )


if __name__ == "__main__":
    unittest.main()
