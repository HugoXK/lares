"""P64c: multilingual suite — EN/ZH/JA/KO memory and persona, negation-safe."""

import contextlib
import io
import json
import os
import tempfile
import unittest

from lares import multilingual
from lares.cli import main
from lares.companionbench import DEMO_CARD
from lares.multilingual import LANGUAGES, load_cases, normalize, run_multilingual_suite
from lares.persona import PersonaSpec, score_reply


def _run(argv):
    stdout, stderr = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        code = main(argv)
    return code, stdout.getvalue(), stderr.getvalue()


def _case(cases, case_id):
    return next(case for case in cases if case["id"] == case_id)


class RegistryTests(unittest.TestCase):
    def test_every_language_has_memory_and_persona_cases(self):
        cases = load_cases()
        self.assertEqual(sorted({case["language"] for case in cases}), sorted(LANGUAGES))
        for language in LANGUAGES:
            kinds = {case["kind"] for case in cases if case["language"] == language}
            self.assertEqual(kinds, {"memory", "persona"}, language)

    def test_invalid_registry_is_rejected(self):
        bad = [
            [{"id": "x", "language": "fr", "kind": "memory", "memories": ["a"], "query": "q", "expect": "a"}],
            [{"id": "x", "language": "en", "kind": "nope"}],
            [{"id": "x", "language": "en", "kind": "memory", "memories": [], "query": "q"}],
            [{"id": "x", "language": "en", "kind": "persona", "in_character": "hi"}],
        ]
        for cases in bad:
            with self.assertRaises(ValueError):
                _validate(cases)


def _validate(cases):
    """Run the registry validator over a temp fixture file."""

    handle = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8")
    with handle:
        json.dump(cases, handle)
    try:
        return multilingual.load_cases(handle.name)
    finally:
        os.unlink(handle.name)


class NormalizationTests(unittest.TestCase):
    def test_negation_shares_the_positive_core_but_is_not_equal(self):
        positive = normalize("我喜欢喝绿茶。")
        negated = normalize("我不喜欢喝绿茶了。")
        # A naive substring grep on the positive core matches both sentences.
        self.assertIn(normalize("喜欢喝绿茶"), positive)
        self.assertIn(normalize("喜欢喝绿茶"), negated)
        self.assertNotEqual(positive, negated)

    def test_naive_whitespace_splitting_would_miss_cjk_recall(self):
        cases = load_cases()
        for language in ("zh", "ja"):
            case = _case(cases, "%s-recall" % language)
            memory = case["memories"][0]
            self.assertEqual(len(memory.split()), 1)  # no spaces: split() yields one blob
            self.assertEqual(set(memory.split()) & set(case["query"].split()), set())


class MemoryTests(unittest.TestCase):
    def test_every_language_recall_and_negation_top1_is_expected(self):
        report = run_multilingual_suite()
        for language in LANGUAGES:
            memory = [row for row in report["languages"][language]["checks"]
                      if row["kind"] == "memory"]
            self.assertTrue(all(row["passed"] for row in memory), (language, memory))

    def test_wrong_expectation_and_substring_alias_are_red(self):
        cases = load_cases()
        longer = "我每天喝绿茶，尤其是早上。"
        broken = [dict(case) for case in cases]
        _case(broken, "zh-negation")["expect"] = "我喜欢喝绿茶。"
        recall = _case(broken, "zh-recall")
        recall["memories"], recall["query"], recall["expect"] = [longer], longer, "我每天喝绿茶。"
        self.assertIn(normalize(recall["expect"]), normalize(longer))  # equal is required
        report = run_multilingual_suite(broken)
        self.assertFalse(report["languages"]["zh"]["passed"])
        self.assertTrue(report["languages"]["en"]["passed"])
        for case_id in ("zh-negation", "zh-recall"):
            row = _case(report["languages"]["zh"]["checks"], case_id)
            self.assertFalse(row["passed"], row)
            self.assertIn("is not the expected sentence", row["reason"])


class PersonaTests(unittest.TestCase):
    def test_localized_in_character_passes_and_ooc_fails(self):
        spec = PersonaSpec.from_card(dict(DEMO_CARD))
        report = run_multilingual_suite()
        for language in LANGUAGES:
            case = _case(load_cases(), "%s-persona" % language)
            self.assertTrue(score_reply(spec, case["in_character"])["pass"], language)
            self.assertFalse(score_reply(spec, case["ooc"])["pass"], language)
            row = _case(report["languages"][language]["checks"], case["id"])
            self.assertTrue(row["passed"], (language, row))

    def test_persona_probe_goes_red_when_the_ooc_text_is_accepted(self):
        case = dict(_case(load_cases(), "en-persona"))
        case["ooc"] = case["in_character"]
        passed, reason = multilingual.PROBES["persona"](case)
        self.assertFalse(passed)
        self.assertIn("OOC reply accepted", reason)


class SuiteTests(unittest.TestCase):
    def test_report_shape_and_threshold(self):
        report = run_multilingual_suite()
        self.assertEqual((report["suite"], report["threshold"], report["passed"]),
                         ("multilingual", 1.0, True))
        for language in LANGUAGES:
            item = report["languages"][language]
            self.assertEqual((item["memory_recall"], item["persona_pass"]), (1.0, 1.0))
            self.assertTrue(item["passed"])

    def test_formatting_names_the_failing_case(self):
        cases = load_cases()
        broken = [dict(case) for case in cases]
        _case(broken, "ja-recall")["expect"] = "私はコーヒーが好きです。"
        rendered = multilingual.format_multilingual(run_multilingual_suite(broken))
        self.assertIn("FAIL ja-recall", rendered)
        self.assertIn("4 languages, 1 failed", rendered)

    def test_cli_multilingual_and_json(self):
        code, out, _ = _run(["bench", "--suite", "multilingual"])
        self.assertEqual(code, 0)
        self.assertIn("4 languages, 0 failed", out)
        code, out, _ = _run(["bench", "--suite", "multilingual", "--json"])
        self.assertEqual(code, 0)
        report = json.loads(out)
        self.assertEqual(report["suite"], "multilingual")
        self.assertEqual(sorted(report["languages"]), sorted(LANGUAGES))

    def test_plain_bench_is_unchanged(self):
        code, out, _ = _run(["bench"])
        self.assertEqual(code, 0)
        self.assertIn("CompanionBench v0", out)


if __name__ == "__main__":
    unittest.main(verbosity=2)
