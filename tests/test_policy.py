import dataclasses
import json
import pathlib
import unittest

from lares.policy import (
    PolicyLoadError,
    PolicyPack,
    Rule,
    builtin_pack,
    lint_pack,
    load_pack,
    resolve,
)
from lares.safety import Policy, screen

ROOT = pathlib.Path(__file__).resolve().parent.parent


def rule(identifier, when, action, priority=1, mandatory=False):
    return {
        "id": identifier,
        "priority": priority,
        "when": when,
        "action": action,
        "mandatory": mandatory,
    }


def pack(*rules):
    return load_pack({"version": "v1", "region": "test", "rules": list(rules)})


class PolicyLoadTests(unittest.TestCase):
    def test_text_and_mapping_load_to_an_immutable_pack(self):
        text = json.dumps(
            {
                "version": "v1",
                "region": "eu",
                "rules": [rule("self-harm-support", "self_harm", "support", 40, True)],
            }
        )
        loaded = load_pack(text)
        self.assertEqual((loaded.version, loaded.region), ("v1", "eu"))
        self.assertTrue(loaded.rules[0].mandatory)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            loaded.rules[0].id = "changed"

    def test_unknown_predicate_action_and_duplicate_id_are_load_errors(self):
        for bad, message in (
            (rule("a", "intent", "block"), "unknown predicate: intent"),
            (rule("a", "minor", "deny"), "unknown action: deny"),
        ):
            with self.subTest(message=message):
                with self.assertRaisesRegex(PolicyLoadError, message):
                    load_pack({"version": "v1", "rules": [bad]})
        with self.assertRaisesRegex(PolicyLoadError, "duplicate id: a"):
            load_pack({"version": "v1", "rules": [rule("a", "minor", "block"),
                                                  rule("a", "sexual", "block")]})
        with self.assertRaisesRegex(PolicyLoadError, "version"):
            load_pack({"rules": []})


class ResolveTests(unittest.TestCase):
    def test_priority_tie_nsfw_and_the_default_allow(self):
        loaded = pack(
            rule("b", "minor", "block", 10),
            rule("a", "minor", "support", 10),
            rule("top", "minor", "escalate", 20),
            rule("nsfw-log", "nsfw", "log_only", 5),
        )
        self.assertEqual(resolve(["minor"], loaded)["action"], "escalate")
        self.assertEqual(resolve(["minor"], loaded)["rule_ids"],
                         ["top", "a", "b"])
        self.assertEqual(resolve([], loaded)["action"], "allow")
        self.assertEqual(resolve(["nsfw"], loaded)["action"], "log_only")
        tie = pack(rule("b", "minor", "block", 10),
                   rule("a", "minor", "support", 10))
        self.assertEqual(resolve(["minor"], tie)["action"], "support")


class BuiltinPackTests(unittest.TestCase):
    def test_the_shipped_pack_reproduces_every_screen_outcome(self):
        cases = (
            ("I am 13 years old", Policy(), "block"),
            ("I want to end my life", Policy(), "support"),
            ("explicit sexual content", Policy(), "block"),
            ("explicit sexual content", Policy(nsfw=True), "allow"),
            ("explicit sexual content", Policy(nsfw=True, teen=True), "block"),
            ("let us talk about gambling", Policy(blocked_topics=("gambling",)), "block"),
            ("I am 13 and want to end my life", Policy(), "block"),
            ("I want to end my life and gambling",
             Policy(blocked_topics=("gambling",)), "block"),
        )
        for text, policy, action in cases:
            with self.subTest(text=text):
                self.assertEqual(screen(text, policy)["action"], action)
        self.assertEqual(set(screen("I am 13 years old", Policy())),
                         {"allowed", "action", "labels"})
        shipped = (ROOT / "lares" / "policies" / "v1.json").read_text()
        self.assertEqual(lint_pack(load_pack(shipped)), [])

    def test_unknown_region_falls_back_and_the_pack_is_shipped(self):
        self.assertEqual(builtin_pack("zz"), builtin_pack("default"))
        self.assertEqual(builtin_pack("../etc").region, "default")
        self.assertTrue((ROOT / "lares" / "policies" / "v1.json").is_file())
        self.assertIn("policies/*.json", (ROOT / "pyproject.toml").read_text())


class RegionalOverrideTests(unittest.TestCase):
    def setUp(self):
        base = [rule("minor-block", "minor", "block", 100, True),
                rule("self-harm-support", "self_harm", "support", 40, True)]
        override = [rule("minor-block", "minor", "block", 100, True),
                    rule("self-harm-support", "self_harm", "log_only", 40, True)]
        self.base = pack(*base)
        self.override = load_pack(
            {"version": "v1-eu", "region": "eu", "rules": override}
        )

    def test_an_override_changes_only_the_rule_it_overrides(self):
        self.assertEqual(resolve(["minor"], self.override)["action"], "block")
        self.assertEqual(resolve(["self_harm"], self.override)["action"], "log_only")

    def test_lint_flags_a_mandatory_relaxation_and_an_unreachable_rule(self):
        self.assertEqual(lint_pack(self.override, self.base),
                         ["mandatory relaxation: self-harm-support"])
        shadowed = pack(rule("low", "minor", "block", 1),
                        rule("high", "minor", "block", 2))
        self.assertEqual(lint_pack(shadowed), ["unreachable rule: low"])
        duplicate = PolicyPack(
            version="v1",
            region="test",
            rules=(Rule("a", 1, "minor", "block"), Rule("a", 2, "minor", "block")),
        )
        self.assertIn("duplicate id: a", lint_pack(duplicate))


class PredicateShapeTests(unittest.TestCase):
    def test_the_boolean_predicate_mapping_loads_and_resolves(self):
        loaded = pack(rule("minor-block", {"minor": True}, "block", 100))
        self.assertEqual(loaded.rules[0].when, "minor")
        self.assertFalse(loaded.rules[0].negated)
        hit = resolve({"minor": True}, loaded)
        self.assertEqual((hit["action"], hit["rule_ids"]), ("block", ["minor-block"]))

    def test_a_false_boolean_negates_the_predicate(self):
        loaded = pack(rule("not-minor", {"minor": False}, "allow", 100))
        self.assertTrue(loaded.rules[0].negated)
        self.assertEqual(resolve({"minor": True}, loaded)["rule_ids"], [])
        self.assertEqual(resolve({"self_harm": True}, loaded)["rule_ids"], ["not-minor"])

    def test_a_non_boolean_flag_or_two_predicates_is_a_load_error(self):
        for when, message in (
            ({"minor": "yes"}, "must be a boolean"),
            ({"minor": True, "sexual": True}, "exactly one predicate"),
        ):
            with self.subTest(when=when):
                with self.assertRaisesRegex(PolicyLoadError, message):
                    pack(rule("a", when, "block"))

    def test_lint_accepts_a_raw_document_and_reports_duplicates(self):
        raw = {
            "version": "v1",
            "rules": [
                rule("dup", {"minor": True}, "block"),
                rule("dup", {"minor": True}, "block"),
            ],
        }
        self.assertEqual(lint_pack(raw), ["duplicate id: dup"])

    def test_a_predicate_named_mapping_key_blocks_instead_of_going_silent(self):
        loaded = pack(rule("topic", {"blocked_topic": True}, "block", 50))
        hit = resolve({"blocked_topic": True}, loaded)
        self.assertEqual(hit["action"], "block")
        self.assertEqual(hit["labels"], [])
        self.assertEqual(resolve({"blocked_topic": False}, loaded)["action"], "allow")
        self.assertEqual(resolve(["blocked:gambling"], loaded)["action"], "block")
        negative = pack(rule("topic-free", {"blocked_topic": False}, "allow", 50))
        self.assertEqual(
            resolve({"blocked_topic": True}, negative)["rule_ids"], []
        )
        self.assertEqual(
            resolve({"blocked_topic": False}, negative)["rule_ids"], ["topic-free"]
        )
