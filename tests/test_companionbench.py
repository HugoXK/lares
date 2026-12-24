import json
import os
import tempfile
import unittest
from unittest import mock

from lares.companionbench import (
    CITATION_SUPPORT_THRESHOLD,
    NOW,
    SIMULATION_POLICIES,
    HeuristicJudge,
    ModelJudge,
    _citation_support_rate,
    evaluate_simulation_gate,
    format_report,
    run_companion_bench,
    run_proactive_simulation,
)
from lares.persona import PersonaSpec
from lares.repository import InMemoryRepository
from lares.service import App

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
        self.assertGreaterEqual(values["citation_support"], 0.8)
        self.assertEqual(report.citation_support_rate, values["citation_support"])

    def test_report_serialises(self):
        report = run_companion_bench()
        payload = report.to_dict()
        self.assertEqual(payload["version"], "v1")
        self.assertEqual(payload["judge"], "heuristic")
        self.assertTrue(payload["passed"])
        self.assertIn("contradiction_rate", payload["checks"])
        self.assertEqual(payload["citation_support_rate"], report.citation_support_rate)
        self.assertEqual(payload["checks"]["citation_support"], report.citation_support_rate)
        self.assertEqual(
            payload["thresholds"]["citation_support"],
            ">= %s" % CITATION_SUPPORT_THRESHOLD,
        )
        self.assertEqual(payload["checks"]["contradiction_rate"], 0.0)
        self.assertEqual(payload["thresholds"]["contradiction_rate"], "<= 0.25")
        self.assertEqual(payload["thresholds"]["future_leak"], "== 0")
        self.assertEqual(json.loads(json.dumps(payload)), payload)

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


class ProactiveSimulationTests(unittest.TestCase):
    def test_a_month_is_deterministic_bounded_and_offline(self):
        with mock.patch("time.sleep", side_effect=AssertionError("slept")):
            first = run_proactive_simulation(days=30, policy="baseline", seed=7, now=0.0)
            second = run_proactive_simulation(days=30, policy="baseline", seed=7, now=0.0)
        self.assertEqual(
            json.dumps(first, sort_keys=True, separators=(",", ":")),
            json.dumps(second, sort_keys=True, separators=(",", ":")),
        )
        self.assertEqual(first["policy"], "baseline")
        self.assertEqual(first["seed"], 7)
        self.assertEqual(len(first["days"]), 30)
        self.assertEqual([day["day"] for day in first["days"]], list(range(30)))
        self.assertEqual(set(first["days"][0]), {"day", "sends", "replies", "dismissals", "mutes"})
        self.assertGreater(sum(day["sends"] for day in first["days"]), 0)
        self.assertIsNone(first["skipped_reason"])

    def test_report_is_written_only_when_a_path_is_given(self):
        directory = tempfile.mkdtemp()
        path = os.path.join(directory, "report.json")
        report = run_proactive_simulation(days=1, policy="baseline", seed=3, report_path=path)
        with open(path, encoding="utf-8") as handle:
            self.assertEqual(json.load(handle), report)
        self.assertEqual(os.listdir(directory), ["report.json"])
        run_proactive_simulation(days=1, policy="baseline", seed=3)
        self.assertEqual(os.listdir(directory), ["report.json"])

    def test_an_unknown_policy_is_named(self):
        with self.assertRaises(ValueError):
            run_proactive_simulation(days=1, policy="nope")

    def test_two_policies_share_one_seed_and_produce_deltas(self):
        report = run_proactive_simulation(days=4, policy=None, seed=7, now=0.0)
        self.assertEqual(set(report["policies"]), set(SIMULATION_POLICIES))
        self.assertEqual(set(report["delta"]), {"sends", "replies", "dismissals", "mutes"})
        for name in SIMULATION_POLICIES:
            self.assertEqual(len(report["policies"][name]["days"]), 4)
            self.assertEqual(report["policies"][name]["seed"], 7)
        self.assertGreater(report["delta"]["sends"], 0)

    def test_a_missing_prefs_store_is_reported_not_hidden(self):
        app = App(repository=InMemoryRepository(), clock=lambda: 0.0)
        app.repo.save_proactive_prefs = None
        report = run_proactive_simulation(days=1, policy="baseline", seed=1, app=app)
        self.assertEqual(report["skipped_reason"], "P35a prefs store not available")
        self.assertGreater(sum(day["sends"] for day in report["days"]), 0)

    def test_importing_the_harness_does_not_change_the_bench_report(self):
        before = format_report(run_companion_bench())
        run_proactive_simulation(days=1)
        self.assertEqual(format_report(run_companion_bench()), before)


class _FixedReplyGateway:
    name = "fixed"

    def __init__(self, text):
        self.text = text

    def reply(self, spec, memories, user_text, history=()):
        return self.text


class _RecordingApp(App):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.records = []

    def post_message(self, conversation_id, payload, *, now=None):
        result = super().post_message(conversation_id, payload, now=now)
        if isinstance(result, dict) and isinstance(result.get("grounding"), dict):
            self.records.append((conversation_id, result["grounding"]))
        return result


class CitationSupportTests(unittest.TestCase):
    @staticmethod
    def _app(text=None):
        gateway = _FixedReplyGateway(text) if text is not None else None
        return App(
            repository=InMemoryRepository(),
            gateway=gateway,
            clock=lambda: NOW,
        )

    @staticmethod
    def _check(report):
        return {check.name: check for check in report.checks}["citation_support"]

    def test_default_rate_is_the_mean_of_the_scored_demo_turns(self):
        app = _RecordingApp(repository=InMemoryRepository(), clock=lambda: NOW)
        report = run_companion_bench(app=app)
        conversation_id = app.records[0][0]
        rates = [
            record["support_rate"]
            for cid, record in app.records
            if cid == conversation_id
            and record.get("claims", 0) > 0
            and record.get("status") not in ("no_claims", "unavailable")
        ]
        self.assertTrue(rates)
        self.assertEqual(
            report.citation_support_rate,
            round(sum(rates) / len(rates), 6),
        )
        self.assertGreaterEqual(report.citation_support_rate, 0.8)
        check = self._check(report)
        self.assertTrue(check.ok)
        self.assertFalse(check.skipped)
        self.assertEqual(check.value, report.citation_support_rate)
        self.assertEqual(check.rule, ">= 0.8")

    def test_uncited_fabricated_claim_fails_the_check(self):
        report = run_companion_bench(app=self._app("You own a lighthouse in Lisbon."))
        check = self._check(report)
        self.assertLess(check.value, 0.8)
        self.assertFalse(check.ok)
        rendered = format_report(report)
        self.assertIn("citation_support", rendered)
        self.assertIn("FAIL", rendered)
        self.assertIn("(>= 0.8)", rendered)

    def test_no_claims_only_is_skipped_not_failed(self):
        report = run_companion_bench(app=self._app("You're back. Tell me how today felt."))
        check = self._check(report)
        self.assertIsNone(report.citation_support_rate)
        self.assertIsNone(check.value)
        self.assertTrue(check.ok)
        self.assertTrue(check.skipped)
        self.assertTrue(report.passed)
        rendered = format_report(report)
        self.assertIn("citation_support", rendered)
        self.assertIn("SKIP", rendered)
        self.assertIn("None", rendered)
        payload = report.to_dict()
        self.assertIsNone(payload["citation_support_rate"])
        self.assertIsNone(payload["checks"]["citation_support"])
        self.assertIn("citation_support", payload["skipped"])

    def test_mean_excludes_no_claims_and_unavailable_and_rounds_six(self):
        records = [
            {"status": "grounded", "claims": 2, "support_rate": 1.0},
            {"status": "partial", "claims": 3, "support_rate": 0.6666666},
            {"status": "no_claims", "claims": 0, "support_rate": 0.0},
            {"status": "unavailable", "claims": 0, "support_rate": 0.0},
        ]
        self.assertEqual(_citation_support_rate(records), 0.833333)
        self.assertIsNone(_citation_support_rate(records[2:]))


class SimulationGateTests(unittest.TestCase):
    @staticmethod
    def _report(sends, replies, mutes):
        # Day 1 improves replies; day 20 is where a bad policy's mutes land.
        days = [
            {"day": day, "sends": 0, "replies": 0, "dismissals": 0, "mutes": 0}
            for day in range(30)
        ]
        days[1].update(sends=sends, replies=replies)
        days[20].update(mutes=mutes)
        return {"policy": "x", "seed": 0, "days": days, "skipped_reason": None}

    def test_pass_needs_more_replies_and_a_bounded_mute_delta(self):
        gate = evaluate_simulation_gate(
            self._report(10, 5, 1), self._report(12, 7, 2), max_mute_delta=1
        )
        self.assertEqual(gate["verdict"], "pass")
        self.assertEqual(gate["reasons"], [])
        self.assertEqual(gate["delta"], {"replies": 2, "dismissals": 0, "mutes": 1})

    def test_late_mutes_fail_even_when_early_replies_improve(self):
        gate = evaluate_simulation_gate(
            self._report(10, 5, 1), self._report(30, 20, 6), max_mute_delta=2
        )
        self.assertEqual(gate["verdict"], "fail")
        self.assertTrue(any("mute delta" in reason for reason in gate["reasons"]))

    def test_a_policy_with_no_sends_fails(self):
        gate = evaluate_simulation_gate(
            self._report(10, 5, 1), self._report(0, 0, 0), max_mute_delta=5
        )
        self.assertEqual(gate["verdict"], "fail")
        self.assertIn("candidate produced no sends", gate["reasons"])

    def test_no_reply_improvement_fails(self):
        gate = evaluate_simulation_gate(
            self._report(10, 5, 1), self._report(12, 5, 1), max_mute_delta=5
        )
        self.assertEqual(gate["verdict"], "fail")
        self.assertIn("candidate did not improve replies", gate["reasons"])



if __name__ == "__main__":
    unittest.main()
