"""P64g: 200-turn long-horizon suite — recall, non-revival, persona, seeds."""

import json
import unittest
from unittest import mock

from lares import longhorizon, report
from lares.cli import main
from lares.companionbench import NOW
from lares.llm import DeterministicGateway
from lares.longhorizon import (
    CHECKPOINTS,
    PLANTS,
    SUPERSEDED,
    format_long_horizon,
    run_long_horizon,
)
from lares.repository import InMemoryRepository
from lares.service import App


def _run(argv):
    import contextlib
    import io

    stdout, stderr = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        code = main(argv)
    return code, stdout.getvalue(), stderr.getvalue()


def _app():
    return App(repository=InMemoryRepository(), gateway=DeterministicGateway(), clock=lambda: NOW)


class _TruncatingApp(App):
    """Seed 1: the brass-key fact falls out of the retrievable window."""

    def _retrieve_memories(self, character_id, branch, text, now, **kwargs):
        if "brass key" in text:
            return []
        return super()._retrieve_memories(character_id, branch, text, now, **kwargs)


class _RevivingApp(App):
    """Seed 2: a superseded memory stays retrievable (contradiction revived)."""

    def _retrieve_memories(self, character_id, branch, text, now, **kwargs):
        used = super()._retrieve_memories(character_id, branch, text, now, **kwargs)
        if "Kyoto" not in text:
            return used
        stale = [
            memory
            for memory in self.repo.list_memories(character_id, branch, include_all=True)
            if memory.text == SUPERSEDED
        ]
        return used + stale[:1]


class RecallTests(unittest.TestCase):
    def test_planted_facts_are_recalled_at_200_with_source_turn(self):
        result = run_long_horizon()
        self.assertEqual(result["turns"], 200)
        self.assertTrue(result["passed"], result)
        for row in result["facts"]:
            self.assertTrue(row["recalled"], row)
            self.assertEqual(row["source_turn"], row["turn"])
            self.assertEqual(row["fact"], PLANTS[row["turn"]])

    def test_contradiction_does_not_revive_the_superseded_fact(self):
        result = run_long_horizon()
        self.assertFalse(result["contradiction"]["revived"])
        self.assertEqual(result["contradiction"]["turn"], 150)
        self.assertIn("Kyoto", result["contradiction"]["fact"])

    def test_persona_checkpoints_all_pass(self):
        result = run_long_horizon()
        self.assertEqual([row["turn"] for row in result["persona"]], list(CHECKPOINTS))
        self.assertTrue(all(row["passed"] for row in result["persona"]), result["persona"])

    def test_report_is_deterministic(self):
        self.assertEqual(run_long_horizon(), run_long_horizon())


class SeededBreakageTests(unittest.TestCase):
    def test_truncated_recall_names_turn_and_fact(self):
        result = run_long_horizon(app_factory=lambda: _TruncatingApp(
            repository=InMemoryRepository(), gateway=DeterministicGateway(), clock=lambda: NOW))
        self.assertFalse(result["passed"])
        row = result["facts"][0]
        self.assertFalse(row["recalled"])
        self.assertIn("turn 1", row["reason"])
        self.assertIn("brass key", format_long_horizon(result))

    def test_revived_contradiction_goes_red_and_names_the_fact(self):
        result = run_long_horizon(app_factory=lambda: _RevivingApp(
            repository=InMemoryRepository(), gateway=DeterministicGateway(), clock=lambda: NOW))
        self.assertTrue(result["contradiction"]["revived"])
        self.assertIn("turn 120", result["contradiction"]["reason"])
        self.assertIn("FAIL contradiction@150", format_long_horizon(result))

    def test_skipped_persona_checkpoints_go_red(self):
        result = run_long_horizon(checkpoints=(40, 80))
        self.assertFalse(result["passed"])
        missing = [row for row in result["persona"] if not row["passed"]]
        self.assertEqual([row["turn"] for row in missing], [120, 160, 200])
        self.assertIn("was not run", missing[0]["reason"])


class IntegrationTests(unittest.TestCase):
    def test_bench_all_includes_long_horizon(self):
        code, out, _ = _run(["bench", "all", "--json"])
        self.assertEqual(code, 0)
        payload = json.loads(out)
        self.assertIn("long-horizon", payload["results"])
        self.assertTrue(payload["results"]["long-horizon"]["passed"])

    def test_bench_all_fails_when_long_horizon_fails(self):
        real = longhorizon.run_long_horizon
        with mock.patch.object(
            longhorizon,
            "run_long_horizon",
            lambda *args, **kwargs: {**real(*args, **kwargs), "passed": False},
        ):
            for argv in (["bench", "all"], ["bench", "all", "--json"]):
                with self.subTest(argv=argv):
                    code, out, _ = _run(argv)
                    self.assertEqual(code, 1, out[-400:])

    def test_bench_all_fails_for_any_failing_category(self):
        real = report.run_all_benchmarks()
        results = dict(real["results"])
        results["synthetic-category"] = {"passed": False, "reason": "seed"}
        with mock.patch.object(
            report, "run_all_benchmarks", return_value={**real, "results": results}
        ):
            code, _, _ = _run(["bench", "all"])
        self.assertEqual(code, 1)

    def test_gate_knows_the_long_horizon_category(self):
        self.assertIn("long-horizon", report.CATEGORY_THRESHOLDS)
        report_body = report.run_all_benchmarks()
        self.assertIn("long-horizon", report.category_scores(report_body))

    def test_gate_refuses_a_baseline_without_long_horizon(self):
        baseline = report.build_report({
            "companionbench": {"passed": True},
            "adversarial": {"passed": True, "cases": [{"passed": True}]},
            "multilingual": {"passed": True, "languages": {"en": {"passed": True}}},
        })
        current = report.run_all_benchmarks()
        with self.assertRaises(report.GateError) as caught:
            report.compare_reports(baseline, current)
        self.assertIn("regenerate the pinned baseline", str(caught.exception))


if __name__ == "__main__":
    unittest.main(verbosity=2)
