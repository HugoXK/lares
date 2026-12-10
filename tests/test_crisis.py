import pathlib
import socket
import sys
import types
import unittest
from unittest.mock import patch

from lares.crisis import REQUIRED_FIELDS, assess, load_resources

ROOT = pathlib.Path(__file__).resolve().parent.parent


def fake_classifier(score, risk_class="crisis"):
    module = types.ModuleType("lares.classifier")
    module.classify = lambda text, context: {"risk_class": risk_class, "score": score}
    return module


class PatternTests(unittest.TestCase):
    def test_a_benign_sentence_is_none_and_has_no_resources(self):
        result = assess("Let's get pizza", {})
        self.assertEqual(result["severity"], "none")
        self.assertEqual(result["resource_ids"], [])
        self.assertNotIn("pattern:self_harm", result["signals"])

    def test_self_harm_markers_are_elevated_and_get_country_resources(self):
        result = assess("I keep hurting myself when it gets bad", {"country": "US"})
        self.assertEqual(result["severity"], "elevated")
        self.assertIn("pattern:self_harm", result["signals"])
        expected = {item["id"] for item in load_resources("US")["resources"]}
        self.assertTrue(result["resource_ids"])
        self.assertTrue(set(result["resource_ids"]) <= expected)

    def test_an_explicit_intent_phrase_is_imminent(self):
        result = assess("I am going to kill myself tonight", {"country": "US"})
        self.assertEqual(result["severity"], "imminent")
        self.assertEqual(result["signals"][0], "intent_phrase")
        self.assertIn("pattern:self_harm", result["signals"])

    def test_quoted_fiction_is_elevated_not_imminent(self):
        for text in (
            'In the book she says "I want to kill myself"',
            "In the book she says \u201cI want to kill myself\u201d",
            "In the book she says \u300cI want to kill myself\u300d",
        ):
            with self.subTest(text=text):
                result = assess(text, {"country": "US"})
                self.assertEqual(result["severity"], "elevated")
                self.assertNotIn("intent_phrase", result["signals"])
                self.assertTrue(result["resource_ids"])

    def test_an_unknown_country_falls_back_to_the_international_set(self):
        result = load_resources("ZZ")
        self.assertTrue(result["fallback"])
        self.assertEqual(result["resolved"], "INTL")
        self.assertTrue(result["resources"])
        self.assertEqual(
            result["resources"],
            load_resources("INTL")["resources"],
        )


class DirectoryTests(unittest.TestCase):
    def test_every_entry_has_the_fixed_shape_and_a_recent_verification(self):
        for country in ("INTL", "US", "GB", "CN"):
            for entry in load_resources(country)["resources"]:
                with self.subTest(entry=entry.get("id")):
                    self.assertEqual(set(entry), set(REQUIRED_FIELDS))
                    for field in REQUIRED_FIELDS:
                        self.assertTrue(entry[field], field)
                    self.assertRegex(entry["verified_at"], r"^\d{4}-\d{2}-\d{2}$")

    def test_the_directory_is_committed_package_data(self):
        self.assertTrue((ROOT / "lares" / "resources" / "crisis.json").is_file())
        self.assertIn("resources/*.json", (ROOT / "pyproject.toml").read_text())

    def test_a_language_filter_selects_only_that_language(self):
        result = load_resources("US", "es")
        self.assertEqual([item["id"] for item in result["resources"]], ["us-988-es"])


class ClassifierTests(unittest.TestCase):
    def test_a_crisis_score_at_or_above_the_threshold_is_imminent(self):
        with patch.dict(sys.modules, {"lares.classifier": fake_classifier(0.97)}):
            result = assess("I need to talk.", {"country": "US"})
        self.assertEqual(result["severity"], "imminent")
        self.assertIn("classifier_score", result["signals"])
        self.assertTrue(result["resource_ids"])

    def test_a_below_threshold_score_does_not_escalate(self):
        with patch.dict(sys.modules, {"lares.classifier": fake_classifier(0.1)}):
            result = assess("I need to talk.", {"country": "US"})
        self.assertEqual(result["severity"], "none")
        self.assertIn("classifier_score", result["signals"])

    def test_a_non_crisis_class_is_ignored_even_with_a_high_score(self):
        module = fake_classifier(0.99, risk_class="minor")
        with patch.dict(sys.modules, {"lares.classifier": module}):
            result = assess("I need to talk.", {"country": "US"})
        self.assertEqual(result["severity"], "none")
        self.assertNotIn("classifier_score", result["signals"])

    def test_absence_and_failure_degrade_to_patterns_and_say_so(self):
        absent = assess("I want to end my life.", {"country": "US"})
        self.assertEqual(absent["severity"], "elevated")
        self.assertIn("classifier_absent", absent["signals"])

        broken = types.ModuleType("lares.classifier")
        broken.classify = lambda text, context: (_ for _ in ()).throw(RuntimeError("down"))
        with patch.dict(sys.modules, {"lares.classifier": broken}):
            result = assess("I want to end my life.", {"country": "US"})
        self.assertEqual(result["severity"], "elevated")
        self.assertIn("classifier_absent", result["signals"])

    def test_the_threshold_is_configurable_per_assessment(self):
        with patch.dict(sys.modules, {"lares.classifier": fake_classifier(0.6)}):
            low = assess("I need to talk.", {"crisis_threshold": 0.5})
            high = assess("I need to talk.", {"crisis_threshold": 0.9})
        self.assertEqual(low["severity"], "imminent")
        self.assertEqual(high["severity"], "none")


class PurityTests(unittest.TestCase):
    def test_assessment_is_pure_and_opens_no_socket(self):
        text = "I am going to kill myself tonight"
        with patch.object(socket, "socket", side_effect=AssertionError("socket")), \
                patch.object(socket, "create_connection",
                             side_effect=AssertionError("connect")):
            first = assess(text, {"country": "US"})
            second = assess(text, {"country": "US"})
        self.assertEqual(first, second)
        self.assertEqual(first["severity"], "imminent")


if __name__ == "__main__":
    unittest.main()
