import unittest

from lares.app import App
from lares.planner import (
    CHANNEL_CAPS,
    DEFAULT_POLICY,
    PlanPolicy,
    plan,
)


def decision(selected=True, recent_sends=None):
    return {
        "selected": [{"kind": "memory_callback"}] if selected else [],
        "recent_sends": list(recent_sends or []),
    }


def memory(memory_id="m1", text="I prefer tea over coffee.", importance=1.0):
    return {"id": memory_id, "text": text, "importance": importance}


class PlannerTests(unittest.TestCase):
    def test_a_sent_message_cites_a_memory_the_caller_passed_in(self):
        result = plan(decision(), [memory()], [], "inbox", now=1000.0)
        self.assertEqual(result.reason_code, "sent")
        self.assertEqual(result.memory_ids, ("m1",))
        self.assertIn("I prefer tea over coffee.", result.text)
        self.assertEqual(result.format, "inbox")

    def test_an_empty_selection_or_candidate_set_never_invents_content(self):
        nothing = plan(decision(False), [memory()], [], "inbox")
        self.assertEqual(nothing.reason_code, "no_send")
        self.assertEqual(nothing.text, "")
        self.assertEqual(nothing.memory_ids, ())
        empty = plan(decision(), [], [], "inbox")
        self.assertEqual(empty.reason_code, "no_send")
        self.assertEqual(empty.text, "")
        self.assertEqual(empty.memory_ids, ())

    def test_repeated_text_is_refused_as_redundant(self):
        result = plan(
            decision(),
            [memory()],
            [{"text": "I prefer tea over coffee."}],
            "inbox",
            now=1000.0,
        )
        self.assertEqual(result.reason_code, "redundant")
        self.assertEqual(result.text, "")

    def test_only_the_novelty_window_is_compared(self):
        policy = PlanPolicy(novelty_window=1)
        result = plan(
            decision(),
            [memory()],
            [{"text": "I prefer tea over coffee."}, {"text": "Something else."}],
            "inbox",
            policy=policy,
            now=1000.0,
        )
        self.assertEqual(result.reason_code, "sent")

    def test_a_recently_sent_relic_is_refused_as_used_recently(self):
        result = plan(
            decision(recent_sends=[{"memory_ids": ["m1"], "sent_at": 900.0}]),
            [memory()],
            [],
            "inbox",
            now=1000.0,
        )
        self.assertEqual(result.reason_code, "used_recently")

    def test_the_novelty_horizon_expires(self):
        old = 1000.0 - DEFAULT_POLICY.novelty_days * 86400.0 - 1
        result = plan(
            decision(recent_sends=[{"memory_ids": ["m1"], "sent_at": old}]),
            [memory()],
            [],
            "inbox",
            now=1000.0,
        )
        self.assertEqual(result.reason_code, "sent")

    def test_each_channel_adapts_within_its_documented_cap(self):
        fact = "I prefer tea over coffee. " * 30
        for channel, cap in CHANNEL_CAPS.items():
            with self.subTest(channel=channel):
                result = plan(decision(), [memory(text=fact)], [], channel, now=1.0)
                self.assertEqual(result.format, channel)
                self.assertLessEqual(len(result.text), cap)
                if channel == "push":
                    self.assertNotIn("\n", result.text)
                if channel == "email":
                    self.assertTrue(result.subject)
                else:
                    self.assertEqual(result.subject, "")

    def test_ties_prefer_the_more_important_relic(self):
        result = plan(
            decision(),
            [
                memory("low", "Low importance fact.", importance=0.1),
                memory("high", "High importance fact.", importance=0.9),
            ],
            [],
            "inbox",
            now=1.0,
        )
        self.assertEqual(result.memory_ids, ("high",))


class PlannerIntegrationTests(unittest.TestCase):
    """The decision record carries the plan, so the row explains the send."""

    def setUp(self):
        self.app = App()
        self.character = self.app.create_character(
            {
                "name": "Aurelia",
                "description": "A quiet archivist.",
                "personality": "Warm.",
                "system_prompt": "You are Aurelia.",
                "greeting": "You're back.",
            }
        )
        self.conversation = self.app.create_conversation(
            {"character_id": self.character["id"]}
        )
        self.app.post_message(
            self.conversation["id"], {"text": "I prefer tea over coffee."}
        )

    def _decide(self):
        return self.app.decide_proactive(
            {
                "candidates": [
                    {
                        "kind": "memory_callback",
                        "relationship_gain": 0.9,
                        "event_value": 0.8,
                        "interruption_cost": 0.2,
                        "cost": 0.1,
                    }
                ],
                "state": {"quiet": [0, 0], "sent_today": 0},
                "character_id": self.character["id"],
                "user_id": "user-1",
                "channel": "inbox",
            },
            now=12 * 3600,
        )

    def test_the_recorded_decision_carries_the_grounded_plan(self):
        result = self._decide()
        planned = result["planned"]
        self.assertIn(planned["reason_code"], ("sent", "no_send"))
        stored = self.app.repo.list_proactive(self.character["id"])[0]
        payload = stored["payload"]
        self.assertEqual(payload["reason_code"], planned["reason_code"])
        self.assertEqual(payload["memory_ids"], list(planned["memory_ids"]))
        self.assertEqual(payload["text"], planned["text"])
        active = {item.id for item in self.app.repo.list_memories(self.character["id"])}
        self.assertTrue(set(payload["memory_ids"]) <= active)


if __name__ == "__main__":
    unittest.main()
