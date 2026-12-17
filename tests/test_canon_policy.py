"""#25 follow-up: per-character canon severity policy and shadow mode."""

import unittest

from lares.app import ApiError
from lares.errors import LaresError
from lares.persona import PersonaSpec, compile_canon, validate_reply
from lares.repository import InMemoryRepository
from lares.service import App


class FixedGateway:
    name = "fixed"

    def __init__(self, text):
        self.text = text

    def reply(self, spec, memories, user_text, history=()):
        return self.text


class CanonPolicyTests(unittest.TestCase):
    BASE = {
        "name": "Aurelia",
        "system_prompt": "You are Aurelia.",
        "canon": {
            "must_mention": ["Aurelia", "ledger"],
            "must_not_contain": ["AI"],
        },
    }

    def test_type_and_exact_rule_overrides_apply_in_order(self):
        spec = PersonaSpec.from_card({
            **self.BASE,
            "canon_policy": {
                "overrides": {
                    "must_mention": "soft",
                    "must_mention:Aurelia": "hard",
                    "must_not_contain": "soft",
                },
            },
        })
        rules = compile_canon(spec)
        self.assertEqual(
            [(rule.rule_id, rule.severity) for rule in rules],
            [
                ("must_mention:Aurelia", "hard"),
                ("must_mention:ledger", "soft"),
                ("must_not_contain:AI", "soft"),
            ],
        )
        found = validate_reply("I am an AI.", {}, rules)
        self.assertEqual(
            [(item["rule_id"], item["severity"]) for item in found],
            [
                ("must_mention:Aurelia", "hard"),
                ("must_mention:ledger", "soft"),
                ("must_not_contain:AI", "soft"),
            ],
        )

    def test_shadow_mode_forces_every_rule_soft_and_changes_the_hash(self):
        enforce = PersonaSpec.from_card(self.BASE)
        shadow = PersonaSpec.from_card({
            **self.BASE,
            "canon_policy": {
                "mode": "shadow",
                "overrides": {"must_not_contain": "hard"},
            },
        })
        rules = compile_canon(shadow)
        self.assertEqual({rule.severity for rule in rules}, {"soft"})
        self.assertNotEqual(enforce.rules_hash, shadow.rules_hash)
        self.assertEqual(shadow.rules_hash, compile_canon(shadow).rules_hash)

    def test_invalid_policy_is_a_validation_issue_and_compile_error(self):
        bad = (
            "shadow",
            [],
            False,
            0,
            "",
            {"mode": "warn"},
            {"mode": ""},
            {"mode": False},
            {"unknown": True},
            {"overrides": []},
            {"overrides": {"": "soft"}},
            {"overrides": {"must_mention": "fatal"}},
            {"overrides": {"must_mention": True}},
        )
        for policy in bad:
            with self.subTest(policy=policy):
                spec = PersonaSpec.from_card({
                    **self.BASE, "canon_policy": policy,
                })
                self.assertTrue(
                    any("canon does not compile" in issue
                        for issue in spec.validate()),
                    spec.validate(),
                )
                with self.assertRaises(ValueError):
                    compile_canon(spec)

    def test_policy_is_part_of_the_persona_version_rules_hash(self):
        repo = InMemoryRepository()
        base = {"canon": {"must_not_contain": ["AI"]}}
        plain = repo.save_persona_version(character_id="chr_policy", spec=base)
        shadow = repo.save_persona_version(
            character_id="chr_policy",
            spec={**base, "canon_policy": {"mode": "shadow"}},
        )
        again = repo.save_persona_version(
            character_id="chr_policy",
            spec={**base, "canon_policy": {"mode": "shadow"}},
        )
        self.assertEqual((shadow["id"], shadow["rules_hash"]),
                         (again["id"], again["rules_hash"]))
        self.assertNotEqual(plain["rules_hash"], shadow["rules_hash"])


class CanonPolicyServiceTests(unittest.TestCase):
    def test_shadow_mode_reports_without_repairing_or_blocking(self):
        app = App(gateway=FixedGateway("I am an AI."))
        self.addCleanup(app.repo.close)
        character = app.create_character({"card": {
            "name": "Aurelia",
            "system_prompt": "You are Aurelia.",
            "canon": {"must_not_contain": ["AI"]},
            "canon_policy": {"mode": "shadow"},
        }})
        conversation = app.create_conversation(
            {"character_id": character["id"]}
        )
        result = app.post_message(conversation["id"], {"text": "hi"})
        self.assertEqual(result["reply"], "I am an AI.")
        self.assertEqual(
            [(item["rule_id"], item["severity"])
             for item in result["canon_violations"]],
            [("must_not_contain:AI", "soft")],
        )
        self.assertEqual(
            [m["role"] for m in app.list_messages(conversation["id"])],
            ["user", "assistant"],
        )

    def test_hard_override_restores_blocking_for_a_soft_card_rule(self):
        app = App(gateway=FixedGateway("Hello there."))
        self.addCleanup(app.repo.close)
        character = app.create_character({"card": {
            "name": "Aurelia",
            "system_prompt": "You are Aurelia.",
            "canon": {
                "must_mention": [{"term": "Aurelia", "severity": "soft"}],
            },
            "canon_policy": {
                "overrides": {"must_mention:Aurelia": "hard"},
            },
        }})
        conversation = app.create_conversation(
            {"character_id": character["id"]}
        )
        with self.assertRaises(ApiError) as caught:
            app.post_message(conversation["id"], {"text": "hi"})
        self.assertEqual(
            (caught.exception.status, caught.exception.code),
            (422, "canon_violation"),
        )

    def test_invalid_policy_streaming_is_a_typed_422_not_a_dead_stream(self):
        app = App(gateway=FixedGateway("Hello there."))
        self.addCleanup(app.repo.close)
        character = app.create_character({"card": {
            "name": "Aurelia",
            "system_prompt": "You are Aurelia.",
            "canon": {"must_not_contain": ["AI"]},
            "canon_policy": ["bad"],
        }})
        self.assertTrue(
            any("canon does not compile" in issue
                for issue in character["spec_issues"]),
            character["spec_issues"],
        )
        conversation = app.create_conversation({"character_id": character["id"]})
        with self.assertRaises(ApiError) as caught:
            app.stream_message(conversation["id"], {"text": "hi"})
        self.assertEqual(
            (caught.exception.status, caught.exception.code),
            (422, "canon_invalid"),
        )
        self.assertIn("canon_policy", caught.exception.extra["canon_error"])
        self.assertEqual(
            [m["role"] for m in app.list_messages(conversation["id"])], ["user"]
        )

        body = {
            "model": "lares:" + character["id"],
            "messages": [{"role": "user", "content": "hi"}],
            "metadata": {"conversation_id": conversation["id"]},
            "stream": True,
        }
        with self.assertRaises(LaresError) as compat:
            app.open_chat_completions_stream(body, {})
        self.assertEqual(
            (compat.exception.status, compat.exception.code),
            (422, "canon_invalid"),
        )


if __name__ == "__main__":
    unittest.main()
