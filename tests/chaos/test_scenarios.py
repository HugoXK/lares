"""The model and database scenarios, their broken twins, and the counters (#65).

A chaos scenario earns its place only if a green run cannot come from the fault
never landing, so every assertion here is paired with a counter or a negative
case. The broken twin is the important one: it is the same code path with the
regression the scenario exists to catch, and the scenario has to go red on it.
"""

from __future__ import annotations

import json
import os
import unittest

from lares import chaos
from lares.chaos import (
    CHAOS_ENV,
    ChaosGuardError,
    FaultyGateway,
    ModelFault,
    fault_for_seed,
    report_document,
    run,
)


class ChaosEnvironment:
    """Set LARES_CHAOS=1 for the test process and restore what was there."""

    def setUp(self) -> None:
        self._previous = os.environ.get(CHAOS_ENV)
        os.environ[CHAOS_ENV] = "1"

    def tearDown(self) -> None:
        if self._previous is None:
            os.environ.pop(CHAOS_ENV, None)
        else:
            os.environ[CHAOS_ENV] = self._previous


class ModelTimeoutScenarioTests(ChaosEnvironment, unittest.TestCase):
    def test_model_timeout_no_duplicate_turn_holds(self):
        report = chaos.model_timeout_no_duplicate_turn(seed=7)

        self.assertTrue(report.ok, report.violations)
        self.assertEqual(report.scenario, "model_timeout_no_duplicate_turn")
        self.assertIn("no_assistant_row_for_a_timed_out_turn", report.invariants)
        # The timeout hit the model, the retry completed exactly one turn.
        self.assertGreaterEqual(report.exercised["model_calls"], 2)
        self.assertGreaterEqual(report.exercised["model_errors"], 1)
        self.assertEqual(report.exercised["assistant_rows"], 1)
        self.assertEqual(
            report.exercised["user_rows"],
            report.parameters["fail_calls"] + 1,
        )
        self.assertGreater(report.recovery_seconds, 0.0)

    def test_model_timeout_no_duplicate_turn_fails_when_broken(self):
        healthy = chaos.model_timeout_no_duplicate_turn(seed=7)
        broken = chaos.model_timeout_no_duplicate_turn(seed=7, broken=True)

        self.assertTrue(healthy.ok, healthy.violations)
        self.assertFalse(broken.ok, "the broken twin passed, so the check is vacuous")
        self.assertTrue(
            any("timed-out turn left" in item for item in broken.violations),
            broken.violations,
        )

    def test_a_wrong_turn_assistant_row_fails_the_scenario(self):
        report = chaos.model_timeout_no_duplicate_turn(
            seed=7, wrong_assistant_turn=True
        )

        self.assertFalse(report.ok, "the ghost row on the timed-out turn passed")
        timed_out_turn = report.exercised["timed_out_turns"][0]
        self.assertTrue(
            any(
                "timed-out turn" in item and str(timed_out_turn) in item
                for item in report.violations
            ),
            report.violations,
        )
        self.assertEqual(report.exercised["complete_turns"], 0)

    def test_a_duplicate_user_turn_fails_the_scenario(self):
        report = chaos.model_timeout_no_duplicate_turn(
            seed=7, duplicate_user_turn=True
        )

        self.assertFalse(report.ok, "a duplicate user turn passed")
        self.assertTrue(
            any("share one turn" in item for item in report.violations),
            report.violations,
        )

    def test_a_truncated_reply_fails_the_scenario(self):
        report = chaos.model_timeout_no_duplicate_turn(
            seed=7, truncate_assistant_reply=True
        )

        self.assertFalse(report.ok, "a persisted partial reply passed")
        self.assertTrue(
            any("completed reply" in item for item in report.violations),
            report.violations,
        )

    def test_exercised_counters_are_non_zero(self):
        report = run("model_timeout_no_duplicate_turn", seed=3)[0]

        self.assertTrue(report.ok, report.violations)
        for name in (
            "model_calls",
            "model_errors",
            "messages_total",
            "user_rows",
            "assistant_rows",
            "complete_turns",
        ):
            self.assertGreater(report.exercised[name], 0, name)
        self.assertNotEqual(report.parameters, {})
        # The scenario never streams, so no partial chunk can exist or persist.
        self.assertEqual(report.exercised["partial_chunks"], 0)
        self.assertEqual(report.exercised["model_partial_streams"], 0)

    def test_a_run_leaves_no_temporary_directory(self):
        import glob
        import tempfile

        before = set(glob.glob(os.path.join(tempfile.gettempdir(), "lares-chaos-*")))
        report = chaos.model_timeout_no_duplicate_turn(seed=7)

        self.assertTrue(report.ok, report.violations)
        after = set(glob.glob(os.path.join(tempfile.gettempdir(), "lares-chaos-*")))
        self.assertEqual(after - before, set())


class DatabaseFailureScenarioTests(ChaosEnvironment, unittest.TestCase):
    def test_db_failure_no_lost_event_holds(self):
        for seed in (0, 1):
            report = chaos.db_failure_no_lost_event(seed=seed)

            self.assertTrue(report.ok, report.violations)
            self.assertEqual(report.scenario, "db_failure_no_lost_event")
            self.assertIn("no_lost_outbox_event", report.invariants)
            self.assertGreaterEqual(report.exercised["db_errors"], 1)
            self.assertEqual(report.exercised["pending_after_failure"], 1)
            self.assertEqual(report.exercised["pending_after_retry"], 0)
            self.assertEqual(report.exercised["delivered"], 1)
            self.assertIn(
                report.parameters["method"],
                {"claim_outbox_events", "complete_outbox_event"},
            )
            self.assertGreater(report.recovery_seconds, 0.0)

    def test_db_failure_fails_when_the_event_is_lost(self):
        report = chaos.db_failure_no_lost_event(seed=1, broken=True)

        self.assertFalse(
            report.ok, "the lost-event twin passed, so the check is vacuous"
        )
        self.assertTrue(
            any("delivered 0 time(s)" in item for item in report.violations),
            report.violations,
        )
        self.assertEqual(report.exercised["pending_after_retry"], 0)

    def test_the_repository_fault_point_follows_the_seed(self):
        first = chaos.repository_fault_for_seed(0)
        second = chaos.repository_fault_for_seed(1)

        self.assertNotEqual(first.method, second.method)

    def test_a_failure_lands_after_the_healthy_calls(self):
        class Tiny:
            def read(self):
                return "ok"

        proxy = chaos.FaultyRepository(
            Tiny(),
            chaos.RepositoryFault(method="read", after_calls=1, fail_calls=1),
        )

        self.assertEqual(proxy.read(), "ok")
        with self.assertRaises(OSError):
            proxy.read()
        self.assertEqual(proxy.read(), "ok")
        self.assertEqual(proxy.exercised["db_calls"], 3)
        self.assertEqual(proxy.exercised["db_errors"], 1)

    def test_a_repository_fault_requires_the_guard(self):
        saved = os.environ.pop(CHAOS_ENV, None)
        try:
            with self.assertRaises(ChaosGuardError):
                chaos.FaultyRepository(object(), chaos.RepositoryFault())
        finally:
            if saved is not None:
                os.environ[CHAOS_ENV] = saved

    def test_a_full_run_covers_every_scenario(self):
        document = report_document(run(seed=3), seed=3)

        self.assertTrue(document["ok"], document)
        names = {item["scenario"] for item in document["scenarios"]}
        self.assertEqual(names, set(chaos.SCENARIOS))


class DeterminismTests(ChaosEnvironment, unittest.TestCase):
    def test_a_fixed_seed_reproduces_an_identical_report(self):
        first = run("model_timeout_no_duplicate_turn", seed=11)[0]
        second = run("model_timeout_no_duplicate_turn", seed=11)[0]

        self.assertTrue(first.ok, first.violations)
        self.assertEqual(first.fingerprint, second.fingerprint)
        self.assertEqual(first.as_dict()["parameters"], second.as_dict()["parameters"])
        # Durations are the only part allowed to move between runs.
        self.assertIn("duration_seconds", first.as_dict())

    def test_a_different_seed_changes_the_parameters(self):
        first = fault_for_seed(1)
        second = fault_for_seed(2)

        self.assertNotEqual(first.latency_seconds, second.latency_seconds)

    def test_the_report_document_carries_the_verdict_and_the_seed(self):
        document = report_document(
            run("model_timeout_no_duplicate_turn", seed=5), seed=5
        )

        self.assertTrue(document["ok"])
        self.assertEqual(document["seed"], 5)
        payload = json.dumps(document, sort_keys=True)
        self.assertIn("recovery_seconds", payload)
        self.assertIn("fingerprint", payload)


class GuardTests(ChaosEnvironment, unittest.TestCase):
    def test_a_fault_cannot_be_installed_without_the_environment_guard(self):
        saved = os.environ.pop(CHAOS_ENV, None)
        try:
            with self.assertRaises(ChaosGuardError):
                FaultyGateway(object(), ModelFault())
        finally:
            if saved is not None:
                os.environ[CHAOS_ENV] = saved

    def test_the_cli_refuses_without_the_guard(self):
        from lares.cli import main

        saved = os.environ.pop(CHAOS_ENV, None)
        try:
            self.assertEqual(
                main(["chaos", "run", "--scenario", "model_timeout_no_duplicate_turn"]),
                2,
            )
        finally:
            if saved is not None:
                os.environ[CHAOS_ENV] = saved

    def test_serve_refuses_with_the_chaos_guard(self):
        from lares.cli import main

        # ``setUp`` owns LARES_CHAOS=1: a server must not start with it armed.
        self.assertEqual(main(["serve", "--port", "0"]), 2)

    def test_an_unknown_scenario_is_refused(self):
        with self.assertRaises(chaos.ChaosViolation):
            run("no_such_scenario", seed=1)

        from lares.cli import main

        self.assertEqual(main(["chaos", "run", "--scenario", "no_such_scenario"]), 2)


class FaultShapeTests(ChaosEnvironment, unittest.TestCase):
    def test_a_partial_stream_dies_after_the_deltas_it_already_sent(self):
        from lares.llm import DeterministicGateway

        gateway = FaultyGateway(
            DeterministicGateway(),
            ModelFault(fail_calls=0, partial_chunks=2, latency_seconds=0.0),
        )
        spec = _spec()
        seen = []
        with self.assertRaises(TimeoutError):
            for chunk in gateway.stream_reply(spec, [], "hello there"):
                seen.append(chunk)
        self.assertEqual(len(seen), 2)
        self.assertEqual(gateway.exercised["model_partial_streams"], 1)

    def test_the_gateway_answers_normally_once_the_faults_are_spent(self):
        from lares.llm import DeterministicGateway

        gateway = FaultyGateway(
            DeterministicGateway(), ModelFault(fail_calls=1, latency_seconds=0.0)
        )
        with self.assertRaises(TimeoutError):
            gateway.reply(_spec(), [], "hello")
        answer = gateway.reply(_spec(), [], "hello")
        self.assertIsInstance(answer, str)
        self.assertTrue(answer)
        self.assertEqual(gateway.exercised["model_errors"], 1)


class CliTests(ChaosEnvironment, unittest.TestCase):
    def test_the_cli_writes_a_report_and_prints_the_verdict(self):
        import tempfile

        from lares.cli import main

        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "chaos.json")
            code = main(
                [
                    "chaos",
                    "run",
                    "--scenario",
                    "model_timeout_no_duplicate_turn",
                    "--seed",
                    "13",
                    "--json",
                    "--report",
                    path,
                ]
            )
            self.assertEqual(code, 0)
            with open(path, encoding="utf-8") as handle:
                document = json.load(handle)
        self.assertTrue(document["ok"])
        self.assertEqual(document["seed"], 13)
        self.assertEqual(document["scenarios"][0]["seed"], 13)


def _spec():
    from lares.persona import PersonaSpec

    return PersonaSpec.from_card(
        {
            "name": "Aurelia",
            "description": "A quiet archivist.",
            "system_prompt": "You are Aurelia.",
            "canon": ["Aurelia keeps the ledger."],
        }
    )
