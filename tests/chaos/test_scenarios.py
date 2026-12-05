"""End-to-end tests for the chaos suite (#65).

The important property of these tests is that they do not merely exercise the
fault proxies: they also prove a broken invariant is *detected*.  Each positive
case asserts that the feature under test reported non-zero ``exercised``
counters, and each negative case swaps in a repository that corrupts one
invariant and expects the scenario verdict to become ``fail``.
"""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional

from lares.chaos import (
    SCENARIO_NAMES,
    FaultyGateway,
    FaultyRepository,
    ManualClock,
    RepositoryFault,
    _run_clock_skew_ordering_stable,
    _run_db_failure_no_lost_event,
    _run_model_timeout_no_duplicate_turn,
    chaos_enabled,
    default_report_path,
    ensure_chaos_disabled_for_serve,
    load_report,
    render_report,
    report_path,
    run,
    write_report,
)
from lares.llm import DeterministicGateway
from lares.repository import InMemoryRepository

_PREVIOUS_CHAOS: Optional[str] = None


def setUpModule() -> None:  # noqa: N802 - unittest API
    global _PREVIOUS_CHAOS
    _PREVIOUS_CHAOS = os.environ.get("LARES_CHAOS")
    os.environ["LARES_CHAOS"] = "1"


def tearDownModule() -> None:  # noqa: N802 - unittest API
    if _PREVIOUS_CHAOS is None:
        os.environ.pop("LARES_CHAOS", None)
    else:
        os.environ["LARES_CHAOS"] = _PREVIOUS_CHAOS


class _RepositoryProxy:
    """A pass-through proxy used by the deliberately broken repositories."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


class _DuplicatingRepository(_RepositoryProxy):
    """Commits every assistant message twice."""

    def append_message(self, message: Dict[str, Any]) -> Any:
        stored = self._inner.append_message(message)
        if message.get("role") == "assistant":
            self._inner.append_message(dict(message))
        return stored


class _DroppingRepository(_RepositoryProxy):
    """Pretends to commit ``message.user`` events without storing them."""

    def append_event(self, event: Dict[str, Any]) -> Dict[str, Any]:
        if event.get("type") == "message.user":
            return {
                "id": "evt_dropped",
                "type": event.get("type"),
                "payload": event.get("payload"),
                "created_at": event.get("created_at", 0.0),
            }
        return self._inner.append_event(event)


class _MisorderedEventRepository(_RepositoryProxy):
    """Returns events sorted by timestamp instead of append order."""

    def list_events(self, *args: Any, **kwargs: Any) -> List[Dict[str, Any]]:
        events = self._inner.list_events(*args, **kwargs)
        return sorted(
            events,
            key=lambda event: float(event.get("created_at") or 0.0),
            reverse=True,
        )


class ChaosScenarioTests(unittest.TestCase):
    def _assert_pass(self, report: Dict[str, Any]) -> None:
        self.assertEqual(report["schema"], "lares.chaos/v1")
        self.assertEqual(report["summary"]["failed"], 0, report)
        self.assertEqual(report["summary"]["verdict"], "pass", report)
        self.assertEqual(
            report["summary"]["passed"], len(report["scenarios"])
        )
        for entry in report["scenarios"]:
            self.assertEqual(entry["verdict"], "pass", entry)
            self.assertEqual(entry["violations"], [], entry)
            self.assertTrue(entry["invariants"], entry)
            self.assertTrue(
                all(entry["invariants"].values()), entry["invariants"]
            )
            self.assertTrue(entry["exercised"], entry)
            self.assertTrue(
                all(int(value) > 0 for value in entry["exercised"].values()),
                entry["exercised"],
            )
            self.assertGreater(entry["duration"], 0.0, entry)
            self.assertGreater(entry["recovery_time"], 0.0, entry)

    def test_model_timeout_scenario_passes_on_in_memory_and_sqlite(self) -> None:
        report = run(["model_timeout_no_duplicate_turn"], seed=3)
        self._assert_pass(report)
        entry = report["scenarios"][0]
        self.assertIn("in-memory", entry["repositories"])
        self.assertIn("sqlite", entry["repositories"])

    def test_database_failure_scenario_passes_on_in_memory_and_sqlite(
        self,
    ) -> None:
        report = run(["db_failure_no_lost_event"], seed=3)
        self._assert_pass(report)
        entry = report["scenarios"][0]
        self.assertIn("in-memory", entry["repositories"])
        self.assertIn("sqlite", entry["repositories"])

    def test_clock_skew_scenario_passes_on_in_memory_and_sqlite(self) -> None:
        report = run(["clock_skew_ordering_stable"], seed=3)
        self._assert_pass(report)
        entry = report["scenarios"][0]
        self.assertIn("in-memory", entry["repositories"])
        self.assertIn("sqlite", entry["repositories"])

    def test_model_timeout_fails_when_assistant_message_is_duplicated(
        self,
    ) -> None:
        broken = _DuplicatingRepository(InMemoryRepository())
        result = _run_model_timeout_no_duplicate_turn(
            broken, seed=3, clock=ManualClock()
        )
        self.assertEqual(result["verdict"], "fail")
        self.assertTrue(
            any("assistant message" in item for item in result["violations"]),
            result["violations"],
        )

    def test_database_failure_fails_when_committed_event_is_dropped(self) -> None:
        broken = _DroppingRepository(InMemoryRepository())
        result = _run_db_failure_no_lost_event(
            broken, seed=3, clock=ManualClock()
        )
        self.assertEqual(result["verdict"], "fail")
        self.assertTrue(
            any("message.user event" in item for item in result["violations"]),
            result["violations"],
        )

    def test_clock_skew_fails_when_event_order_is_reordered(self) -> None:
        broken = _MisorderedEventRepository(InMemoryRepository())
        result = _run_clock_skew_ordering_stable(
            broken, seed=3, clock=ManualClock()
        )
        self.assertEqual(result["verdict"], "fail")
        self.assertTrue(
            any("event order" in item for item in result["violations"]),
            result["violations"],
        )

    def test_all_scenarios_are_covered(self) -> None:
        self.assertEqual(
            set(SCENARIO_NAMES),
            {
                "model_timeout_no_duplicate_turn",
                "db_failure_no_lost_event",
                "clock_skew_ordering_stable",
            },
        )


class ChaosGuardTests(unittest.TestCase):
    def test_fault_injection_requires_the_environment_flag(self) -> None:
        previous = os.environ.pop("LARES_CHAOS", None)
        try:
            self.assertFalse(chaos_enabled())
            with self.assertRaises(RuntimeError):
                FaultyGateway(DeterministicGateway())
            with self.assertRaises(RuntimeError):
                FaultyRepository(InMemoryRepository())
            with self.assertRaises(RuntimeError):
                run(["clock_skew_ordering_stable"], seed=1)
            # Serving without the flag is fine.
            ensure_chaos_disabled_for_serve()
        finally:
            if previous is not None:
                os.environ["LARES_CHAOS"] = previous

    def test_serve_refuses_the_chaos_flag(self) -> None:
        previous = os.environ.get("LARES_CHAOS")
        os.environ["LARES_CHAOS"] = "1"
        try:
            self.assertTrue(chaos_enabled())
            with self.assertRaises(RuntimeError) as caught:
                ensure_chaos_disabled_for_serve()
            self.assertIn("LARES_CHAOS", str(caught.exception))
        finally:
            if previous is None:
                os.environ.pop("LARES_CHAOS", None)
            else:
                os.environ["LARES_CHAOS"] = previous

    def test_repository_fault_is_raised_after_the_configured_operation(
        self,
    ) -> None:
        repository = FaultyRepository(InMemoryRepository(), fail_after=0)
        with self.assertRaises(RepositoryFault):
            repository.list_characters(limit=1)


class ChaosReportTests(unittest.TestCase):
    def test_fixed_seed_reproduces_the_same_report(self) -> None:
        first = run(seed=7)
        second = run(seed=7)
        self.assertEqual(
            json.dumps(first, sort_keys=True),
            json.dumps(second, sort_keys=True),
        )
        different = run(seed=8)
        self.assertNotEqual(
            json.dumps(first, sort_keys=True),
            json.dumps(different, sort_keys=True),
        )
        self.assertEqual(different["summary"]["verdict"], "pass")
        self.assertEqual(different["seed"], 8)

    def test_report_has_the_documented_shape_and_positive_recovery(
        self,
    ) -> None:
        report = run(["clock_skew_ordering_stable"], seed=2)
        entry = report["scenarios"][0]
        for field in (
            "name",
            "seed",
            "duration",
            "recovery_time",
            "verdict",
            "repositories",
            "exercised",
            "invariants",
            "violations",
        ):
            self.assertIn(field, entry)
        self.assertIsInstance(entry["duration"], float)
        self.assertIsInstance(entry["recovery_time"], float)
        self.assertGreater(entry["recovery_time"], 0.0)
        self.assertIsInstance(entry["exercised"], dict)
        self.assertTrue(
            all(
                isinstance(value, int) and value > 0
                for value in entry["exercised"].values()
            )
        )
        self.assertIsInstance(entry["invariants"], dict)
        self.assertTrue(all(entry["invariants"].values()))
        self.assertEqual(entry["violations"], [])

    def test_render_report_includes_scenario_and_recovery(self) -> None:
        report = run(["model_timeout_no_duplicate_turn"], seed=2)
        text = render_report(report)
        self.assertIn("model_timeout_no_duplicate_turn", text)
        self.assertIn("recovery=", text)
        self.assertIn("invariants:", text)
        self.assertIn("violations: none", text)
        self.assertIn("summary:", text)

    def test_write_and_load_report_round_trip(self) -> None:
        report = run(["clock_skew_ordering_stable"], seed=2)
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "nested" / "chaos-report.json"
            written = write_report(report, target)
            self.assertEqual(written, target)
            loaded = load_report(target)
            self.assertEqual(loaded, report)
            text = target.read_text(encoding="utf-8")
            self.assertTrue(text.endswith("\n"))
            self.assertEqual(
                text,
                json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True)
                + "\n",
            )

    def test_missing_report_returns_none(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            self.assertIsNone(
                load_report(Path(directory) / "does-not-exist.json")
            )

    def test_unknown_scenario_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            run(["not_a_scenario"], seed=1)

    def test_default_report_path_is_stable(self) -> None:
        self.assertEqual(
            default_report_path(), Path(".lares/chaos-report.json")
        )
        self.assertEqual(
            report_path("custom.json"), Path("custom.json")
        )


@unittest.skipUnless(
    os.environ.get("LARES_POSTGRES_DSN")
    or os.environ.get("LARES_TEST_POSTGRES_DSN"),
    "set LARES_POSTGRES_DSN to run the Postgres chaos integration test",
)
class ChaosPostgresTests(unittest.TestCase):
    def test_all_scenarios_pass_on_postgres(self) -> None:
        report = run(seed=5)
        self.assertEqual(report["summary"]["verdict"], "pass", report)
        repositories = report["scenarios"][0]["repositories"]
        self.assertIn("postgres", repositories)
        for entry in report["scenarios"]:
            self.assertEqual(entry["verdict"], "pass", entry)
            self.assertTrue(all(entry["invariants"].values()), entry)
            self.assertTrue(
                all(value > 0 for value in entry["exercised"].values()),
                entry["exercised"],
            )


if __name__ == "__main__":
    unittest.main()
