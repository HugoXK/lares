"""#29 follow-up: dialogue-act to relationship-event mapping and service wiring."""

import unittest

from lares.relationship_acts import (
    ACT_EVENT_TYPES,
    DIALOGUE_ACT_POLICY_VERSION,
    DIALOGUE_ACT_RULES,
    MAX_DIALOGUE_ACT_CHARS,
    classify_dialogue_act,
    plan_dialogue_act,
)
from lares.relationship_policy import TRANSITION_DELTAS
from lares.service import App

ZERO = {"trust": 0.0, "intimacy": 0.0, "tension": 0.0}
STATE = {"trust": 0.38, "intimacy": 0.2, "tension": 0.2}


class DialogueActTests(unittest.TestCase):
    def test_rules_cover_every_transition_event_in_unique_priority_order(self):
        self.assertEqual(set(ACT_EVENT_TYPES.values()), set(TRANSITION_DELTAS))
        self.assertEqual({r.act for r in DIALOGUE_ACT_RULES}, set(ACT_EVENT_TYPES))
        priorities = [r.priority for r in DIALOGUE_ACT_RULES]
        self.assertEqual(priorities, sorted(priorities, reverse=True))
        self.assertEqual(len(priorities), len(set(priorities)))
        for rule in DIALOGUE_ACT_RULES:
            self.assertEqual(ACT_EVENT_TYPES[rule.act], rule.event_type)
            self.assertTrue(rule.patterns)

    def test_english_and_chinese_cues_map_to_expected_acts(self):
        cases = [
            ("I broke my promise.", "promise_broken", "promise_broken"),
            ("我又食言了。", "promise_broken", "promise_broken"),
            ("Shut up!", "boundary_violation", "boundary_violation"),
            ("闭嘴！", "boundary_violation", "boundary_violation"),
            ("You're wrong about that.", "conflict", "conflict"),
            ("你错了。", "conflict", "conflict"),
            ("I kept my word.", "promise_kept", "promise_kept"),
            ("我守约了。", "promise_kept", "promise_kept"),
            ("Happy anniversary!", "milestone", "milestone"),
            ("纪念日快乐！", "milestone", "milestone"),
            ("I'm scared.", "vulnerability", "vulnerability"),
            ("我有点害怕。", "vulnerability", "vulnerability"),
            ("I'm so sorry.", "apology", "repair"),
            ("对不起。", "apology", "repair"),
        ]
        for text, name, event_type in cases:
            with self.subTest(text=text):
                act = classify_dialogue_act(text)
                self.assertIsNotNone(act)
                self.assertEqual((act.name, act.event_type), (name, event_type))
                self.assertTrue(act.cue)
                self.assertEqual(act, classify_dialogue_act(text))

    def test_normalisation_negation_and_harm_priority(self):
        self.assertEqual(classify_dialogue_act("  I\u2019M   SO\u3000SORRY ").name, "apology")
        self.assertEqual(classify_dialogue_act("Ｉ\u2019Ｍ\u3000ＳＯＲＲＹ！").name, "apology")
        for neutral in ("", "   ", "Hello there.", "I'm not sorry.",
                        "I don't hate you.", "I'm not scared.",
                        "You're not wrong.", "我不恨你。", "我不害怕。", "你没错。"):
            with self.subTest(text=neutral):
                self.assertIsNone(classify_dialogue_act(neutral))
        self.assertEqual(classify_dialogue_act("I'm sorry I broke my promise.").name, "promise_broken")
        self.assertEqual(classify_dialogue_act("I'm sorry, but you're wrong.").name, "conflict")
        self.assertEqual(classify_dialogue_act("对不起，我恨你。").name, "boundary_violation")

    def test_leading_negation_and_ambiguous_cues_yield_no_act(self):
        for neutral in (
            "I'm not saying you're wrong.",
            "I never said I hate you.",
            "I don't think you're stupid.",
            "我没说你错了。",
            "We made it to the airport.",
            "I need you to send me the file.",
            "I want to fix this bug in the build.",
            "I never said I'm sorry.",
            "我没说对不起。",
        ):
            with self.subTest(text=neutral):
                self.assertIsNone(classify_dialogue_act(neutral))
        self.assertEqual(classify_dialogue_act("I want to fix us.").name, "apology")
        self.assertEqual(classify_dialogue_act("I want to repair our relationship.").name, "apology")
        self.assertEqual(classify_dialogue_act("I need someone to talk to.").name, "vulnerability")
        self.assertEqual(classify_dialogue_act("I need you.").name, "vulnerability")
        self.assertEqual(classify_dialogue_act("我需要你。").name, "vulnerability")
        self.assertIsNone(classify_dialogue_act("我需要你帮我发文件。"))
        self.assertEqual(classify_dialogue_act("I don't hate you, but I'm sorry.").name, "apology")
        self.assertEqual(classify_dialogue_act("I'm not angry, you're wrong.").name, "conflict")

    def test_quoted_cues_after_negated_reporting_verbs_and_chinese_milestone(self):
        for neutral in (
            'I never said: "I\'m sorry."',
            'I never said, "I hate you."',
            'I never said: "I\'m sorry, I was wrong."',
            "I never said: \"I'm sorry, I'm not angry, you're wrong.\"",
            'I never said, "I hate you, you\'re stupid."',
            "I never said, \"I'm sorry,\" and I don't owe you one.",
            'I said, "I\'m not sorry."',
            "我没说：\"对不起，我错了。\"",
            "我没说：“我恨你，你真没用。”",
            "我从没说过：「对不起，我错了。」",
            "I never said, 'I'm sorry, I was wrong.'",
            "我没说：‘对不起，我错了。’",
            "我们做到了。",
            "我们做到了！",
            # Nested quotations keep the outer negation at every depth.
            'I never said, \'He said "I\'m sorry."\'',
            "I never said: \"He said, 'I'm sorry.'\"",
            "我没说：\"他说「我恨你」。\"",
            "我没说：“他说「我恨你」。”",
            # Parallel quoted objects share the negated reporting clause.
            'I never said, "I\'m sorry", "I hate you."',
            "我没说：“对不起”，“我恨你。”",
            # An unclosed quotation still is the negated reporting object and
            # must not leak a repair cue or consume the repair window.
            'I never said, "I\'m sorry',
            'I never said: "I\'m sorry, I was wrong',
            "我没说：“对不起，我错了",
            # Intervening words between a negated reporting verb and its
            # comma/colon still introduce the quoted object.
            'I never said to you, "I hate you."',
            'I never said that, "I hate you."',
            'I never said to you: "I\'m sorry."',
            # Same-style nested double quotes keep the outer negation.
            'I never said: "He said "I hate you.""',
            'I never said, "He said "I\'m sorry.""',
            "我没说：“他说“我恨你。””",
            "我没说：“他说“对不起。””",
            # Nested introducers may carry ordinary comma/colon punctuation.
            'I never said, "He said, "I hate you.""',
            'I never said: "He said: "I hate you.""',
            "I never said, \"He told me, \"I'm sorry.\"\"",
            '我没说:"他说:"我恨你。""',
            '我没说:"他说:"对不起。""',
            # Nested same-style quotes may themselves be unclosed.
            'I never said, "He said "I\'m sorry',
            "我没说：“他说“对不起",
            # Ordinary reporting-clause object words and ellipses keep the
            # leading negation attached to the quoted object.
            'I never told anyone, "I hate you."',
            'I never said anything at all, "I hate you."',
            'I never said a word, "I\'m sorry."',
            'I never said... "I hate you."',
        ):
            with self.subTest(text=neutral):
                self.assertIsNone(classify_dialogue_act(neutral))
        self.assertEqual(classify_dialogue_act('I said, "I\'m sorry."').name, "apology")
        self.assertEqual(classify_dialogue_act('I said: "I hate you."').name, "boundary_violation")
        self.assertEqual(
            classify_dialogue_act('I said: "I\'m sorry, I was wrong."').name,
            "apology",
        )
        self.assertEqual(
            classify_dialogue_act('I said, "I\'m not angry, you\'re wrong."').name,
            "conflict",
        )
        self.assertEqual(classify_dialogue_act("我说：\"对不起，我错了。\"").name, "apology")
        self.assertEqual(
            classify_dialogue_act("I said, 'I'm sorry, I was wrong.'").name,
            "apology",
        )
        self.assertEqual(classify_dialogue_act("我说：‘对不起，我错了。’").name, "apology")
        self.assertEqual(classify_dialogue_act("纪念日快乐！").name, "milestone")
        self.assertEqual(
            classify_dialogue_act('I said, \'He said "I\'m sorry."\'').name,
            "apology",
        )
        self.assertEqual(
            classify_dialogue_act("我说：“他说「对不起」。”").name, "apology",
        )
        self.assertEqual(
            classify_dialogue_act('I said, "I\'m sorry').name, "apology",
        )
        self.assertEqual(
            classify_dialogue_act('I said to you, "I\'m sorry."').name,
            "apology",
        )
        self.assertEqual(
            classify_dialogue_act('I said to you: "I hate you."').name,
            "boundary_violation",
        )
        self.assertEqual(
            classify_dialogue_act('I said, "He said "I\'m sorry.""').name,
            "apology",
        )
        self.assertEqual(
            classify_dialogue_act('I said, "He said, "I\'m sorry.""').name,
            "apology",
        )
        self.assertEqual(
            classify_dialogue_act("我说：“他说“对不起。””").name, "apology",
        )
        self.assertEqual(
            classify_dialogue_act('我说:"他说:"对不起。""').name, "apology",
        )
        # A closed quote followed by sentence punctuation is not an opening
        # nested quotation; the next quoted sentence keeps its own act.
        self.assertEqual(
            classify_dialogue_act('I never said "I said it". "You\'re wrong."').name,
            "conflict",
        )
        self.assertEqual(
            classify_dialogue_act('I never said "I said it". "I\'m sorry."').name,
            "apology",
        )
        # Over-suppression regression: the comma after a non-reporting clause
        # is a clause break, so the quoted conflict cue still classifies.
        self.assertEqual(
            classify_dialogue_act('I\'m not angry, "you\'re wrong."').name,
            "conflict",
        )
        self.assertEqual(
            classify_dialogue_act("我没生气，“你错了。”").name, "conflict",
        )

    def test_invalid_input_is_rejected_and_length_is_bounded(self):
        for bad in (None, 7, ["sorry"]):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    classify_dialogue_act(bad)
        with self.assertRaises(ValueError):
            classify_dialogue_act("x" * (MAX_DIALOGUE_ACT_CHARS + 1))
        padded = "I'm sorry." + " " * (MAX_DIALOGUE_ACT_CHARS - len("I'm sorry."))
        self.assertEqual(classify_dialogue_act(padded).name, "apology")

    def test_plan_dialogue_act_uses_transition_deltas_and_guards(self):
        act, step = plan_dialogue_act("I kept my word.", ZERO, [], now=1000.0,
                                      source_turn=1, conversation_id="c")
        self.assertEqual((act.name, step.event_type, step.applied), ("promise_kept", "promise_kept", True))
        self.assertEqual(step.delta, TRANSITION_DELTAS["promise_kept"])
        self.assertIsNone(plan_dialogue_act("Nothing to report.", ZERO, [],
                                            now=1000.0, source_turn=1))
        _, blocked = plan_dialogue_act("I'm sorry.", STATE, [], now=1000.0,
                                       source_turn=1)
        self.assertEqual((blocked.applied, blocked.reason), (False, "repair_not_applicable"))
        harms = [{"type": "boundary_violation", "source_turn": 1,
                  "created_at": 1000.0, "conversation_id": "c"}]
        _, repair = plan_dialogue_act("I'm sorry.", STATE, harms, now=1060.0,
                                      source_turn=2, conversation_id="c")
        self.assertTrue(repair.applied)
        self.assertGreater(repair.delta["trust"], 0.0)
        self.assertLess(repair.delta["tension"], 0.0)


class DialogueActServiceTests(unittest.TestCase):
    def setUp(self):
        self.app = App()
        self.addCleanup(self.app.repo.close)
        self.cid = self.app.create_character(
            {"card": {"name": "Aurelia", "system_prompt": "You are Aurelia."}}
        )["id"]
        self.conv = self.app.create_conversation({"character_id": self.cid})["id"]
        self.app.repo.save_relationship({
            "character_id": self.cid, "user_id": "keeper", "trust": 0.5,
            "intimacy": 0.2, "tension": 0.0, "updated_at": 1000.0})

    def decisions(self, action):
        return {row["payload"]["decision_id"]: row["payload"]
                for row in self.app.list_events(event_type="decision.recorded")
                if row["payload"]["action"] == action}

    def test_apply_dialogue_act_classifies_applies_and_audits(self):
        harm = self.app.apply_dialogue_act(self.cid, "keeper", "Shut up!", 1,
                                           conversation_id=self.conv, now=1000.0)
        self.assertEqual((harm["act"], harm["type"], harm["applied"]), ("boundary_violation", "boundary_violation", True))
        self.assertAlmostEqual(harm["state"]["trust"], 0.35)
        self.assertAlmostEqual(harm["state"]["tension"], 0.2)
        repair = self.app.apply_dialogue_act(
            self.cid, "keeper", "I'm sorry, I was wrong.", 2,
            conversation_id=self.conv, now=1060.0)
        self.assertEqual((repair["act"], repair["type"], repair["applied"]), ("apology", "repair", True))
        self.assertAlmostEqual(repair["state"]["trust"], 0.45)
        self.assertAlmostEqual(repair["state"]["tension"], 0.0)
        events = self.app.repo.list_relationship_events(self.cid, "keeper")
        self.assertEqual([event["type"] for event in events], ["boundary_violation", "repair"])
        classified = self.decisions("relationship_dialogue_act")
        first = classified[harm["classification_decision_id"]]
        self.assertEqual((first["outcome"], first["policy_version"]), ("boundary_violation", DIALOGUE_ACT_POLICY_VERSION))
        self.assertEqual(first["scores"]["priority"], 60.0)
        self.assertEqual(classified[repair["classification_decision_id"]]["outcome"], "apology")
        transitions = self.decisions("relationship_transition")
        self.assertEqual(transitions[harm["decision_id"]]["outcome"], "applied")
        self.assertEqual(transitions[repair["decision_id"]]["outcome"], "applied")

    def test_neutral_text_is_audited_without_writing_relationship_state(self):
        conversation = self.app.create_conversation(
            {"character_id": self.cid, "user_id": "stranger"})
        result = self.app.apply_dialogue_act(
            self.cid, "stranger", "Hello there.", 1,
            conversation_id=conversation["id"], now=1000.0)
        self.assertEqual((result["act"], result["applied"], result["reason"], result["type"], result["state"], result["decision_id"]), (None, False, "no_dialogue_act", None, None, None))
        self.assertIsNone(self.app.repo.get_relationship(self.cid, "stranger"))
        self.assertEqual(self.app.repo.list_relationship_events(self.cid, "stranger"), [])
        record = self.decisions("relationship_dialogue_act")[result["classification_decision_id"]]
        self.assertEqual((record["outcome"], record["scores"], record["policy_version"]), ("no_dialogue_act", {}, DIALOGUE_ACT_POLICY_VERSION))

    def test_negated_and_ambiguous_text_does_not_apply_or_consume_repair_window(self):
        harm = self.app.apply_dialogue_act(
            self.cid, "keeper", "Shut up!", 1,
            conversation_id=self.conv, now=1000.0)
        self.assertTrue(harm["applied"])
        probes = (
            "I'm not saying you're wrong.",
            "I never said I hate you.",
            "I don't think you're stupid.",
            "我没说你错了。",
            "We made it to the airport.",
            "I need you to send me the file.",
            "I want to fix this bug in the build.",
            'I never said: "I\'m sorry, I was wrong."',
            'I never said, "I hate you, you\'re stupid."',
            "我没说：\"对不起，我错了。\"",
            "我没说：“我恨你，你真没用。”",
            'I never said, \'He said "I\'m sorry."\'',
            "我没说：“他说「我恨你」。”",
            'I never said, "I\'m sorry',
            "我没说：“对不起，我错了",
            'I never said to you, "I hate you."',
            'I never said to you: "I\'m sorry."',
            'I never said: "He said "I hate you.""',
            'I never said, "He said, "I hate you.""',
            'I never said: "He said: "I hate you.""',
            "I never said, \"He told me, \"I'm sorry.\"\"",
            'I never said, "He said "I\'m sorry',
            "我没说：“他说“对不起",
            "我没说：“他说“我恨你。””",
            '我没说:"他说:"我恨你。""',
            '我没说:"他说:"对不起。""',
            'I never told anyone, "I hate you."',
            'I never said anything at all, "I hate you."',
            'I never said a word, "I\'m sorry."',
            'I never said... "I hate you."',
        )
        for turn, text in enumerate(probes, start=2):
            with self.subTest(text=text):
                result = self.app.apply_dialogue_act(
                    self.cid, "keeper", text, turn,
                    conversation_id=self.conv, now=1060.0)
                self.assertEqual(
                    (result["act"], result["applied"], result["reason"],
                     result["decision_id"]),
                    (None, False, "no_dialogue_act", None))
                self.assertEqual(
                    (result["state"]["trust"], result["state"]["tension"]),
                    (harm["state"]["trust"], harm["state"]["tension"]))
        events = self.app.repo.list_relationship_events(self.cid, "keeper")
        self.assertEqual([event["type"] for event in events], ["boundary_violation"])
        repair = self.app.apply_dialogue_act(
            self.cid, "keeper", "I'm sorry.", 20,
            conversation_id=self.conv, now=1060.0)
        self.assertEqual((repair["act"], repair["type"], repair["applied"]),
                         ("apology", "repair", True))
        self.assertAlmostEqual(repair["state"]["trust"], 0.45)

    def test_post_period_quote_after_negated_reporting_clause_keeps_conflict(self):
        result = self.app.apply_dialogue_act(
            self.cid, "keeper", 'I never said "I said it". "You\'re wrong."', 1,
            conversation_id=self.conv, now=1000.0)
        self.assertEqual((result["act"], result["type"], result["applied"]),
                         ("conflict", "conflict", True))
        self.assertAlmostEqual(result["state"]["trust"], 0.44)
        self.assertEqual(
            [event["type"] for event in
             self.app.repo.list_relationship_events(self.cid, "keeper")],
            ["conflict"])

    def test_post_period_quote_after_negated_reporting_clause_keeps_apology(self):
        harm = self.app.apply_dialogue_act(
            self.cid, "keeper", "Shut up!", 1,
            conversation_id=self.conv, now=1000.0)
        self.assertTrue(harm["applied"])
        repair = self.app.apply_dialogue_act(
            self.cid, "keeper", 'I never said "I said it". "I\'m sorry."', 2,
            conversation_id=self.conv, now=1060.0)
        self.assertEqual((repair["act"], repair["type"], repair["applied"]),
                         ("apology", "repair", True))
        self.assertAlmostEqual(repair["state"]["trust"], 0.45)
        self.assertAlmostEqual(repair["state"]["tension"], 0.0)

    def test_replay_and_invalid_inputs_are_rejected(self):
        first = self.app.apply_dialogue_act(
            self.cid, "keeper", "I kept my word.", 1,
            conversation_id=self.conv, now=1000.0)
        replay = self.app.apply_dialogue_act(
            self.cid, "keeper", "I kept my word.", 1,
            conversation_id=self.conv, now=1100.0)
        self.assertTrue(first["applied"])
        self.assertEqual((replay["applied"], replay["reason"]), (False, "duplicate"))
        self.assertEqual(len(self.app.repo.list_relationship_events(self.cid, "keeper")), 1)
        other = self.app.create_character(
            {"card": {"name": "Marek", "system_prompt": "You are Marek."}})
        foreign = self.app.create_conversation(
            {"character_id": other["id"], "user_id": "keeper"})
        for kwargs in (
            {"text": 7, "source_turn": 2},
            {"text": "x" * (MAX_DIALOGUE_ACT_CHARS + 1), "source_turn": 2},
            {"text": "Shut up!", "source_turn": -1},
            {"text": "Shut up!", "source_turn": 2, "conversation_id": foreign["id"]},
            {"text": "Hello.", "source_turn": 2, "conversation_id": foreign["id"]},
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(Exception) as caught:
                    self.app.apply_dialogue_act(self.cid, "keeper", now=1000.0, **kwargs)
                self.assertEqual(getattr(caught.exception, "status", None), 400)
        self.assertEqual(len(self.app.repo.list_relationship_events(self.cid, "keeper")), 1)


if __name__ == "__main__":
    unittest.main()
