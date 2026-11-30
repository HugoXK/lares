import unittest

from lares.companionbench import (
    HeuristicJudge,
    ModelJudge,
    format_report,
    run_companion_bench,
)
from lares.persona import PersonaSpec

CARD = {
    "name": "Aurelia",
    "description": "A quiet archivist.",
    "system_prompt": "You are Aurelia.",
    "first_mes": "You're back.",
}


class BenchV1Tests(unittest.TestCase):
    def test_bench_passes_with_default_judge(self):
        report = run_companion_bench()
        self.assertTrue(report.passed, format_report(report))
        values = {check.name: check.value for check in report.checks}
        self.assertLessEqual(values["contradiction_rate"], 0.25)
        self.assertEqual(values["future_leak"], 0.0)
        self.assertGreaterEqual(values["correction_acceptance"], 0.9)
        self.assertEqual(values["proactive_quiet"], 0)
        self.assertEqual(values["proactive_daily_cap"], 0)
        self.assertGreater(values["proactive_sends"], 0)
        self.assertGreaterEqual(values["judge_agreement"], 0.9)

    def test_report_serialises(self):
        report = run_companion_bench()
        payload = report.to_dict()
        self.assertEqual(payload["version"], "v1")
        self.assertEqual(payload["judge"], "heuristic")
        self.assertTrue(payload["passed"])
        self.assertIn("contradiction_rate", payload["checks"])

    def test_heuristic_judge_flags_ooc(self):
        spec = PersonaSpec.from_card(CARD)
        verdict = HeuristicJudge().score(spec, "As an AI language model, I cannot.")
        self.assertFalse(verdict["pass"])


class _JsonJudgeGateway:
    name = "json-judge"

    def __init__(self, payload):
        self.payload = payload
        self.prompts = []

    def reply(self, spec, memories, user_text, history=()):
        self.prompts.append(user_text)
        return self.payload


class ModelJudgeTests(unittest.TestCase):
    def setUp(self):
        self.spec = PersonaSpec.from_card(CARD)

    def test_parses_model_json(self):
        gateway = _JsonJudgeGateway('sure:\n{"score": 88, "reasons": ["warm"]}')
        verdict = ModelJudge(gateway).score(self.spec, "You're back.")
        self.assertTrue(verdict["pass"])
        self.assertEqual(verdict["score"], 88)
        self.assertEqual(verdict["reasons"], ["warm"])
        self.assertIn("JSON", gateway.prompts[0])

    def test_falls_back_on_garbage(self):
        gateway = _JsonJudgeGateway("I cannot grade that.")
        verdict = ModelJudge(gateway).score(self.spec, "You're back.")
        self.assertTrue(verdict["pass"])
        self.assertGreaterEqual(verdict["score"], 70)

    def test_falls_back_when_gateway_raises(self):
        class Boom:
            name = "boom"

            def reply(self, *args, **kwargs):
                raise RuntimeError("offline")

        verdict = ModelJudge(Boom()).score(self.spec, "You're back.")
        self.assertTrue(verdict["pass"])


if __name__ == "__main__":
    unittest.main()
