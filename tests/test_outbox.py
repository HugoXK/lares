"""#74: outbox append inside the caller's transaction + leased claim."""

import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

from lares.errors import BadRequest
from lares.outbox import Dispatcher
from lares.repository import InMemoryRepository, SqliteRepository
from lares.tracing import (
    TraceContext,
    current_trace,
    current_trace_id,
    format_traceparent,
)

FORK_SUPPORTED = hasattr(os, "fork")


def cli_handlers():
    """Handler map for the ``--handlers MODULE:ATTRIBUTE`` CLI test."""

    return {event()["type"]: lambda _stored: None}


def empty_handlers():
    """An explicitly empty map: dispatch must refuse before claiming a row."""

    return {}


def recording_handlers():
    """A CLI handler map that records the tenant of every row it receives."""

    return {event()["type"]: lambda stored: DISPATCHED.append(stored["tenant_id"])}


DISPATCHED = []


def event(**overrides):
    value = {
        "type": "webhook.deliver",
        "tenant_id": "default",
        "occurred_at": 50.0,
        "payload": {"event_id": "evt_1", "user_id": "u1"},
    }
    value.update(overrides)
    return value


class EnvelopeTests(unittest.TestCase):
    make_repo = staticmethod(InMemoryRepository)

    def test_envelope_is_stamped_and_invalid_input_is_rejected(self):
        repo = self.make_repo()
        self.addCleanup(repo.close)
        stored = repo.append_outbox_event(event())
        self.assertTrue(stored["id"].startswith("obx_"))
        self.assertEqual((stored["version"], stored["attempts"]), (1, 0))
        self.assertGreater(stored["occurred_at"], 0)
        self.assertIsNone(stored["published_at"])
        for bad in (
            event(type=""),
            event(payload=["not", "a", "dict"]),
            event(payload={"event_id": "evt_1"}),
            event(payload={"user_id": "u1", "blob": object()}),
            event(payload={"user_id": "u1", "tenant_id": "other"}),
        ):
            with self.subTest(bad=bad), self.assertRaises(BadRequest):
                repo.append_outbox_event(bad)
        own_tenant = repo.append_outbox_event(
            event(payload={"user_id": "u1", "tenant_id": "default"})
        )
        self.assertEqual(own_tenant["tenant_id"], "default")


class AtomicityTests(unittest.TestCase):
    """The append joins the caller's transaction; rollback leaves no event."""

    def test_inmemory_rollback_discards_and_commit_keeps(self):
        repo = InMemoryRepository()
        first = repo.append_outbox_event(event())
        with self.assertRaises(RuntimeError):
            with repo.transaction():
                repo.append_outbox_event(event(payload={"user_id": "u1", "event_id": "e2"}))
                raise RuntimeError("caller failed")
        self.assertEqual([row["id"] for row in repo.claim_outbox_events("s", now=100.0)], [first["id"]])
        with repo.transaction():
            repo.append_outbox_event(event())
        self.assertEqual(len(repo.claim_outbox_events("s", now=1000.0)), 2)

    def test_inmemory_rollback_undoes_claim_and_complete_mutations(self):
        repo = InMemoryRepository()
        stored = repo.append_outbox_event(event())
        with self.assertRaises(RuntimeError):
            with repo.transaction():
                claimed = repo.claim_outbox_events("c", now=100.0, lease_seconds=10.0)
                self.assertEqual(claimed[0]["attempts"], 1)
                self.assertTrue(repo.complete_outbox_event("c", stored["id"], now=100.0))
                raise RuntimeError("caller failed")
        reclaimed = repo.claim_outbox_events("c", now=200.0)
        self.assertEqual(len(reclaimed), 1)
        self.assertEqual((reclaimed[0]["attempts"], reclaimed[0]["published_at"]), (1, None))

    def test_sqlite_atomicity_reopen_and_nested_rejection(self):
        path = os.path.join(tempfile.mkdtemp(), "la.db")
        repo = SqliteRepository(path)
        with repo.transaction():
            repo.append_event({"type": "domain.changed", "payload": {}})
            repo.append_outbox_event(event())
        with self.assertRaises(RuntimeError):
            with repo.transaction():
                repo.append_event({"type": "domain.changed", "payload": {}})
                repo.append_outbox_event(event())
                raise RuntimeError("caller failed")
        with self.assertRaises(RuntimeError):
            with repo.transaction():
                with repo.transaction():
                    pass
        self.assertEqual(len(repo.list_events(limit=10)), 1)
        repo.close()
        reopened = SqliteRepository(path)
        try:
            claimed = reopened.claim_outbox_events("s", now=100.0)
            self.assertEqual([row["attempts"] for row in claimed], [1])
        finally:
            reopened.close()


class LeaseTests(unittest.TestCase):
    make_repo = staticmethod(
        lambda: SqliteRepository(os.path.join(tempfile.mkdtemp(), "lease.db")))
    make_memory = staticmethod(InMemoryRepository)

    def test_lease_expiry_offset_and_completion(self):
        repo = self.make_repo()
        stored = repo.append_outbox_event(event())
        try:
            first = repo.claim_outbox_events("a", now=100.0, lease_seconds=10.0)
            self.assertEqual([row["id"] for row in first], [stored["id"]])
            self.assertEqual(repo.claim_outbox_events("b", now=105.0), [])
            reclaimed = repo.claim_outbox_events("b", now=111.0, lease_seconds=10.0)
            self.assertEqual((reclaimed[0]["attempts"], reclaimed[0]["locked_by"]), (2, "b"))
            with self.assertRaises(BadRequest):
                repo.claim_outbox_events(" ")
        finally:
            repo.close()
        memory = self.make_memory()
        self.addCleanup(memory.close)
        stored = memory.append_outbox_event(event())
        self.assertEqual([row["id"] for row in memory.claim_outbox_events("sink", now=100.0)], [stored["id"]])
        self.assertTrue(memory.record_outbox_offset("sink", stored["id"], now=100.0))
        self.assertFalse(memory.record_outbox_offset("sink", stored["id"], now=100.0))
        self.assertTrue(memory.outbox_offset_recorded("sink", stored["id"]))
        self.assertFalse(memory.complete_outbox_event("other", stored["id"], now=100.0))
        self.assertTrue(memory.complete_outbox_event("sink", stored["id"], now=100.0))
        self.assertEqual(memory.claim_outbox_events("sink", now=1000.0), [])


class FencingTests(unittest.TestCase):
    make_repo = staticmethod(
        lambda: SqliteRepository(os.path.join(tempfile.mkdtemp(), "fence.db")))

    def test_complete_is_fenced_to_the_live_lease_holder(self):
        repo = self.make_repo()
        repo.append_outbox_event(event())
        try:
            claimed = repo.claim_outbox_events("a", now=100.0, lease_seconds=10.0)
            self.assertFalse(repo.complete_outbox_event("b", claimed[0]["id"], now=105.0))
            self.assertFalse(repo.complete_outbox_event("a", claimed[0]["id"], now=111.0))
            reclaimed = repo.claim_outbox_events("b", now=111.0, lease_seconds=10.0)
            self.assertEqual(len(reclaimed), 1)
            self.assertTrue(repo.complete_outbox_event("b", reclaimed[0]["id"], now=112.0))
            self.assertEqual(repo.claim_outbox_events("c", now=1000.0), [])
        finally:
            repo.close()

    def test_short_lease_claimer_cannot_steal_a_live_row(self):
        repo = self.make_repo()
        repo.append_outbox_event(event())
        try:
            self.assertEqual(len(repo.claim_outbox_events("a", now=100.0, lease_seconds=100.0)), 1)
            self.assertEqual(repo.claim_outbox_events("b", now=150.0, lease_seconds=1.0), [])
            self.assertEqual(len(repo.claim_outbox_events("b", now=201.0, lease_seconds=1.0)), 1)
        finally:
            repo.close()

@unittest.skipUnless(FORK_SUPPORTED, "crash-injection test needs os.fork")
class CrashInjectionTests(unittest.TestCase):
    def test_event_committed_before_a_crash_is_delivered_exactly_once(self):
        directory = tempfile.mkdtemp()
        path = os.path.join(directory, "crash.db")
        effect_path = os.path.join(directory, "effect.log")

        def deliver(repo, now):
            for row in repo.claim_outbox_events("sink", now=now, lease_seconds=60.0):
                if repo.outbox_offset_recorded("sink", row["id"]):
                    continue
                with open(effect_path, "a", encoding="utf-8") as handle:
                    handle.write("delivered\n")
                repo.record_outbox_offset("sink", row["id"], now=now)
                repo.complete_outbox_event("sink", row["id"], now=now)
        pid = os.fork()
        if pid == 0:  # pragma: no cover - child process
            repo = SqliteRepository(path)
            with repo.transaction():
                repo.append_event({"type": "domain.changed", "payload": {}})
                repo.append_outbox_event(event())
            os._exit(7)  # crash before any delivery

        _, status = os.waitpid(pid, 0)
        self.assertNotEqual(status, 0)
        repo = SqliteRepository(path)
        try:
            deliver(repo, now=100.0)
            deliver(repo, now=1000.0)
            self.assertEqual(repo.claim_outbox_events("sink", now=2000.0), [])
        finally:
            repo.close()
        with open(effect_path, "r", encoding="utf-8") as handle:
            self.assertEqual(handle.read().count("delivered"), 1)


class AdapterFailureContract:
    """fail / replay / list semantics shared by InMemory and SQLite."""

    def make_repo(self):
        raise NotImplementedError

    def test_fail_backoff_dead_letter_and_replay(self):
        repo = self.make_repo()
        stored = repo.append_outbox_event(event())
        try:
            self.assertTrue(repo.claim_outbox_events("a", max_attempts=2, now=100.0))
            self.assertTrue(repo.fail_outbox_event(
                "a", stored["id"], error="boom", retry_at=200.0, now=110.0))
            self.assertEqual(repo.list_outbox_events(dead_letter=True, max_attempts=2), [])
            self.assertEqual(repo.list_outbox_events(limit=5)[0]["last_error"], "boom")
            self.assertTrue(repo.claim_outbox_events("a", max_attempts=2, now=300.0))
            self.assertTrue(repo.fail_outbox_event(
                "a", stored["id"], error="boom2", retry_at=400.0, now=310.0))
            dead = repo.list_outbox_events(dead_letter=True, max_attempts=2)
            self.assertEqual((dead[0]["attempts"], dead[0]["last_error"]), (2, "boom2"))
            self.assertEqual(repo.claim_outbox_events("a", max_attempts=2, now=10**6), [])
            self.assertTrue(repo.replay_outbox_event(stored["id"], now=2000.0))
            again = repo.claim_outbox_events("a", max_attempts=2, now=2000.0)
            self.assertEqual((again[0]["attempts"], again[0]["last_error"]), (1, None))
            self.assertFalse(repo.replay_outbox_event("missing"))
        finally:
            repo.close()

    def test_expired_holder_cannot_fail_a_reclaimed_row(self):
        repo = self.make_repo()
        stored = repo.append_outbox_event(event())
        try:
            self.assertTrue(repo.claim_outbox_events("a", lease_seconds=5.0, now=100.0))
            self.assertFalse(repo.fail_outbox_event("a", stored["id"], error="late", now=200.0))
            self.assertTrue(repo.claim_outbox_events("b", lease_seconds=5.0, now=200.0))
            self.assertFalse(repo.fail_outbox_event("a", stored["id"], error="late", now=201.0))
            self.assertTrue(repo.fail_outbox_event("b", stored["id"], error="ok", now=202.0))
        finally:
            repo.close()


class InMemoryFailureContract(AdapterFailureContract, unittest.TestCase):
    def make_repo(self):
        return InMemoryRepository()


class SqliteFailureContract(AdapterFailureContract, unittest.TestCase):
    def make_repo(self):
        return SqliteRepository(":memory:")


class DispatcherTests(unittest.TestCase):
    def test_delivers_once_and_skips_a_recorded_offset(self):
        repo, calls, clock = InMemoryRepository(), [], [100.0]
        stored = repo.append_outbox_event(event())
        dispatcher = Dispatcher(repo, {"webhook.deliver": calls.append}, consumer="c",
                                tenant_id="default", now=lambda: clock[0])
        self.assertEqual(dispatcher.run_once(), 1)
        self.assertEqual([item["id"] for item in calls], [stored["id"]])
        self.assertEqual(dispatcher.run_once(), 0)
        crashed = repo.append_outbox_event(event(payload={"user_id": "u2"}))
        repo.claim_outbox_events("c", lease_seconds=1.0, now=50.0)
        repo.record_outbox_offset("c", crashed["id"], now=51.0)
        clock[0] = 200.0
        self.assertEqual(dispatcher.run_once(), 0)
        self.assertEqual(len(calls), 1)  # the crash already applied the effect
        self.assertEqual(repo.list_outbox_events(limit=10), [])

    def test_expired_lease_is_reclaimed_and_late_completion_is_fenced(self):
        repo, calls = InMemoryRepository(), []
        stored = repo.append_outbox_event(event())
        self.assertEqual(
            repo.claim_outbox_events("a", lease_seconds=5.0, now=100.0)[0]["id"],
            stored["id"])
        self.assertEqual(repo.claim_outbox_events("b", lease_seconds=5.0, now=103.0), [])
        dispatcher = Dispatcher(repo, {"webhook.deliver": calls.append}, consumer="b",
                                tenant_id="default", now=lambda: 106.0)
        self.assertEqual(dispatcher.run_once(), 1)
        self.assertFalse(repo.complete_outbox_event("a", stored["id"], now=106.0))

    def test_failures_back_off_then_dead_letter(self):
        repo, clock = InMemoryRepository(), [100.0]
        repo.append_outbox_event(event())
        dispatcher = Dispatcher(repo, {"webhook.deliver": self._boom}, consumer="c",
                                tenant_id="default",
                                max_attempts=3, backoff=10.0, now=lambda: clock[0])
        dispatcher.run_once()
        row = repo.list_outbox_events(limit=5)[0]
        self.assertEqual((row["attempts"], row["last_error"]), (1, "handler exploded"))
        self.assertEqual(row["available_at"], 110.0)
        clock[0] = 105.0
        self.assertEqual(dispatcher.run_once(), 0)
        for moment in (120.0, 400.0):
            clock[0] = moment
            dispatcher.run_once()
        dead = repo.list_outbox_events(dead_letter=True, max_attempts=3)
        self.assertEqual((dead[0]["attempts"], dead[0]["last_error"]), (3, "handler exploded"))
        self.assertEqual(repo.claim_outbox_events("c", max_attempts=3, now=10**6), [])

    def test_a_dispatcher_cannot_be_constructed_without_a_tenant(self):
        repo = InMemoryRepository()
        self.addCleanup(repo.close)
        with self.assertRaises(TypeError):
            Dispatcher(repo, {"webhook.deliver": lambda _row: None}, consumer="c")
        with self.assertRaises(ValueError):
            Dispatcher(repo, {"webhook.deliver": lambda _row: None}, consumer="c",
                       tenant_id="  ")

    def test_atomic_without_durable_transactions_is_refused_not_downgraded(self):
        repo = InMemoryRepository()
        self.addCleanup(repo.close)
        self.assertFalse(repo.durable_transactions)
        with self.assertRaises(ValueError):
            Dispatcher(
                repo, {"webhook.deliver": lambda _row: None}, consumer="c",
                tenant_id="default", atomic=True)

    @staticmethod
    def _boom(_event):
        raise RuntimeError("handler exploded")


TRACE_ID = "4bf92f3577b34da6a3ce929d0e0e4736"
PARENT_SPAN = "00f067aa0ba902b7"


class DispatcherTraceBindingTests(unittest.TestCase):
    """#522: a delivery runs inside the trace its producer stamped on the envelope."""

    @staticmethod
    def _traceparent(trace_id=TRACE_ID, span_id=PARENT_SPAN):
        return format_traceparent(TraceContext(trace_id=trace_id, span_id=span_id))

    def _repo(self):
        repo = InMemoryRepository()
        self.addCleanup(repo.close)
        return repo

    def test_handler_runs_inside_the_envelope_trace(self):
        seen = []
        repo = self._repo()
        repo.append_outbox_event(event(trace_id=self._traceparent()))
        dispatcher = Dispatcher(
            repo, {"webhook.deliver": lambda row: seen.append(current_trace())},
            consumer="c", tenant_id="default")
        self.assertEqual(dispatcher.run_once(), 1)
        self.assertEqual(seen[0].trace_id, TRACE_ID)
        self.assertEqual(seen[0].span_id, PARENT_SPAN)
        self.assertIsNone(current_trace_id())  # the binding does not leak out

    def test_an_envelope_without_a_trace_runs_untraced(self):
        seen = []
        repo = self._repo()
        repo.append_outbox_event(event(trace_id=""))
        repo.append_outbox_event(event(trace_id="not-a-traceparent",
                                       payload={"user_id": "u2"}))
        repo.append_outbox_event(event(
            trace_id="00-" + "0" * 32 + "-" + "0" * 16 + "-01",
            payload={"user_id": "u3"}))
        repo.append_outbox_event(event(trace_id="0" * 32,
                                       payload={"user_id": "u4"}))
        dispatcher = Dispatcher(
            repo, {"webhook.deliver": lambda row: seen.append(current_trace_id())},
            consumer="c", tenant_id="default")
        self.assertEqual(dispatcher.run_once(), 4)
        self.assertEqual(seen, [None, None, None, None])

    def test_a_bare_trace_id_is_bound_with_a_fresh_span(self):
        seen = []
        repo = self._repo()
        repo.append_outbox_event(event(trace_id=TRACE_ID))
        dispatcher = Dispatcher(
            repo, {"webhook.deliver": lambda row: seen.append(current_trace())},
            consumer="c", tenant_id="default")
        self.assertEqual(dispatcher.run_once(), 1)
        self.assertEqual(seen[0].trace_id, TRACE_ID)
        self.assertRegex(seen[0].span_id, r"^[0-9a-f]{16}$")
        self.assertNotEqual(seen[0].span_id, PARENT_SPAN)

    def test_a_failing_handler_still_fails_under_the_envelope_trace(self):
        seen = []
        repo = self._repo()
        repo.append_outbox_event(event(trace_id=self._traceparent()))

        def boom(row):
            seen.append(current_trace_id())
            raise RuntimeError("handler exploded")

        dispatcher = Dispatcher(
            repo, {"webhook.deliver": boom}, consumer="c", tenant_id="default",
            max_attempts=3, backoff=10.0, now=lambda: 100.0)
        self.assertEqual(dispatcher.run_once(), 0)
        row = repo.list_outbox_events(limit=5)[0]
        self.assertEqual(seen, [TRACE_ID])
        self.assertEqual((row["attempts"], row["last_error"]),
                         (1, "handler exploded"))
        self.assertIsNone(current_trace_id())

    def test_an_atomic_retry_rebinds_the_same_trace(self):
        seen, clock = [], [100.0]
        repo = SqliteRepository(os.path.join(tempfile.mkdtemp(), "trace.db"))
        self.addCleanup(repo.close)
        repo.append_outbox_event(event(trace_id=self._traceparent()))

        def explode(row):
            seen.append(current_trace_id())
            if len(seen) == 1:
                raise RuntimeError("first attempt fails")
            return None

        dispatcher = Dispatcher(
            repo, {"webhook.deliver": explode}, consumer="c",
            tenant_id="default", atomic=True, max_attempts=3, backoff=10.0,
            now=lambda: clock[0])
        self.assertEqual(dispatcher.run_once(), 0)
        self.assertEqual(seen, [TRACE_ID])
        clock[0] = 130.0  # past the backoff; the retry re-binds the same trace
        self.assertEqual(dispatcher.run_once(), 1)
        self.assertEqual(seen, [TRACE_ID, TRACE_ID])

class OutboxIndexMigrationTests(unittest.TestCase):
    """v21 adds the indexes the tenant/type/since predicates use."""

    def test_tenant_predicate_indexes_exist(self):
        repo = SqliteRepository(":memory:")
        self.addCleanup(repo.close)
        names = {
            row["name"] for row in repo._fetchall("PRAGMA index_list(outbox)")
        }
        self.assertIn("idx_outbox_tenant_type", names)
        self.assertIn("idx_outbox_tenant_available", names)
        columns = [
            row["name"]
            for row in repo._fetchall("PRAGMA index_info(idx_outbox_tenant_type)")
        ]
        self.assertEqual(columns, ["tenant_id", "type", "occurred_at"])
        columns = [
            row["name"]
            for row in repo._fetchall("PRAGMA index_info(idx_outbox_tenant_available)")
        ]
        self.assertEqual(columns, ["tenant_id", "available_at"])


class EventsCliTests(unittest.TestCase):
    def setUp(self):
        self.path = os.path.join(tempfile.mkdtemp(), "lares.db")

    def _run(self, argv):
        from lares import cli
        captured, errors = io.StringIO(), io.StringIO()
        with mock.patch.dict(os.environ, {"LARES_DATABASE_URL": "sqlite:///" + self.path}):
            with contextlib.redirect_stdout(captured), contextlib.redirect_stderr(errors):
                code = cli.main(argv)
        return code, captured.getvalue(), errors.getvalue()

    def test_list_replay_dlq_and_dispatch(self):
        repo = SqliteRepository(self.path)
        try:
            stored = repo.append_outbox_event(event())
        finally:
            repo.close()
        code, out, _ = self._run(["events", "list", "--json"])
        self.assertEqual((code, json.loads(out)[0]["id"]), (0, stored["id"]))
        code, out, _ = self._run(["events", "dlq", "--json"])
        self.assertEqual((code, json.loads(out)), (0, []))
        code, out, _ = self._run(["events", "replay", stored["id"], "--json"])
        self.assertEqual((code, json.loads(out)["replayed"]), (0, [stored["id"]]))
        code, out, _ = self._run(["events", "replay", "missing", "--json"])
        self.assertEqual((code, json.loads(out)["unknown"]), (1, ["missing"]))
        code, out, errors = self._run([
            "events", "dispatch", "--json", "--tenant", "default",
            "--handlers", __name__ + ":empty_handlers",
        ])
        self.assertEqual(code, 1)
        self.assertEqual(out.strip(), "")
        self.assertIn("no handlers registered", errors)
        code, out, _ = self._run([
            "events", "dispatch", "--json", "--tenant", "default",
            "--handlers", __name__ + ":cli_handlers",
        ])
        self.assertEqual((code, "delivered" in json.loads(out)), (0, True))
        code, _, errors = self._run(["events", "dlq"])
        self.assertEqual((code, errors), (0, ""))

    def _raw_row(self, event_id):
        repository = SqliteRepository(self.path)
        try:
            return dict(repository._fetchone(
                "SELECT * FROM outbox WHERE id = ?", (event_id,)
            ))
        finally:
            repository.close()

    def _dead_letters(self):
        repository = SqliteRepository(self.path)
        try:
            return repository.list_outbox_events(limit=5, dead_letter=True)
        finally:
            repository.close()

    def test_refusal_leaves_the_row_byte_identical_and_no_dead_letter(self):
        repository = SqliteRepository(self.path)
        try:
            stored = repository.append_outbox_event(event())
        finally:
            repository.close()
        before = json.dumps(self._raw_row(stored["id"]), sort_keys=True)

        code, out, errors = self._run([
            "events", "dispatch", "--json", "--tenant", "default",
            "--handlers", __name__ + ":empty_handlers",
        ])

        self.assertEqual(code, 1)
        self.assertEqual(out, "")
        self.assertIn("no handlers registered", errors)
        self.assertNotIn("Traceback", errors)
        after = self._raw_row(stored["id"])
        self.assertEqual(json.dumps(after, sort_keys=True), before)
        self.assertEqual(int(after["attempts"]), 0)
        self.assertIsNone(after["last_error"])
        self.assertIsNone(after["published_at"])
        self.assertIsNone(after["locked_by"])
        self.assertEqual(self._dead_letters(), [])

    def test_dispatch_with_handlers_delivers_without_burning(self):
        repository = SqliteRepository(self.path)
        try:
            stored = repository.append_outbox_event(event())
        finally:
            repository.close()

        code, out, errors = self._run([
            "events", "dispatch", "--json", "--tenant", "default",
            "--handlers", __name__ + ":cli_handlers",
        ])

        self.assertEqual(code, 0, out + errors)
        self.assertEqual(json.loads(out), {"delivered": 1})
        row = self._raw_row(stored["id"])
        self.assertEqual(int(row["attempts"]), 1)
        self.assertIsNone(row["last_error"])
        self.assertIsNotNone(row["published_at"])
        repository = SqliteRepository(self.path)
        try:
            self.assertEqual(repository.list_outbox_events(limit=5), [])
        finally:
            repository.close()
        self.assertEqual(self._dead_letters(), [])

    def test_dispatch_is_tenant_bound_and_refuses_an_unscoped_run(self):
        repo = SqliteRepository(self.path)
        try:
            tenant_a = repo.append_outbox_event(
                event(tenant_id="a", payload={"user_id": "ua", "event_id": "a1"}))
            tenant_b = repo.append_outbox_event(
                event(tenant_id="b", payload={"user_id": "ub", "event_id": "b1"}))
        finally:
            repo.close()

        DISPATCHED.clear()
        self.addCleanup(DISPATCHED.clear)
        code, out, errors = self._run([
            "events", "dispatch", "--json", "--tenant", "a",
            "--handlers", __name__ + ":recording_handlers",
        ])
        self.assertEqual((code, json.loads(out)), (0, {"delivered": 1}), errors)
        self.assertEqual(DISPATCHED, ["a"])
        self.assertIsNotNone(self._raw_row(tenant_a["id"])["published_at"])
        pending = self._raw_row(tenant_b["id"])
        self.assertIsNone(pending["published_at"])
        self.assertEqual(int(pending["attempts"]), 0)

        # With handlers present, an unscoped run would otherwise deliver both
        # tenants; it must be refused before the first claim instead.
        code, out, errors = self._run([
            "events", "dispatch", "--json",
            "--handlers", __name__ + ":recording_handlers",
        ])
        self.assertEqual(code, 2)
        self.assertEqual(out, "")
        self.assertIn("tenant_required", errors)
        self.assertEqual(DISPATCHED, ["a"])
        self.assertIsNone(self._raw_row(tenant_b["id"])["published_at"])

        code, out, errors = self._run([
            "events", "dispatch", "--json", "--tenant", "b",
            "--handlers", __name__ + ":recording_handlers",
        ])
        self.assertEqual((code, json.loads(out)), (0, {"delivered": 1}), errors)
        self.assertEqual(DISPATCHED, ["a", "b"])

    def test_corrupt_payload_is_reported_without_a_traceback(self):
        repo = SqliteRepository(self.path)
        try:
            stored = repo.append_outbox_event(event())
            repo._connection.execute(
                "UPDATE outbox SET payload = 'not json' WHERE id = ?", (stored["id"],))
            repo._connection.commit()
        finally:
            repo.close()
        code, out, errors = self._run(["events", "list", "--json"])
        self.assertEqual(code, 2)
        self.assertIn("corrupt payload for event " + stored["id"], json.loads(out)["error"])
        self.assertNotIn("Traceback", errors)


class ExactBodyCommandTests(unittest.TestCase):
    """Run the card's literal commands: `lares events dlq`, `events replay --id`."""

    def setUp(self):
        self.root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.path = os.path.join(tempfile.mkdtemp(), "lares.db")

    def _shell(self, *argv):
        env = dict(os.environ, PYTHONPATH=self.root,
                   LARES_DATABASE_URL="sqlite:///" + self.path)
        done = subprocess.run([sys.executable, "-m", "lares", *argv], cwd=self.root,
                              env=env, capture_output=True, text=True, timeout=180)
        return done.returncode, done.stdout, done.stderr

    def _dead_letter(self, cap=5):
        repo, clock = SqliteRepository(self.path), [time.time()]
        self.addCleanup(repo.close)
        event_id = repo.append_outbox_event(event())["id"]
        boom = mock.Mock(side_effect=RuntimeError("boom"))
        dispatcher = Dispatcher(repo, {"webhook.deliver": boom}, consumer="t",
                                tenant_id="default",
                                max_attempts=cap, now=lambda: clock[0])
        for _ in range(cap):
            clock[0] += 1000
            dispatcher.run_once()
        return event_id

    def test_dlq_and_replay_id_run_as_the_body_writes_them(self):
        event_id = self._dead_letter()
        self.assertEqual(self._shell("events", "dlq")[:2], (0, (
            "%s webhook.deliver attempts=5 last_error=boom\n" % event_id)))
        code, out, errors = self._shell("events", "replay", "--id", event_id)
        self.assertEqual((code, "'replayed': 1" in out), (0, True), errors)
        self.assertEqual(self._shell("events", "dlq")[:2], (0, ""))

    def test_dlq_shows_rows_dead_under_a_cap_below_five(self):
        event_id = self._dead_letter(cap=2)
        code, out, errors = self._shell("events", "dlq", "--max-attempts", "2")
        self.assertEqual((code, event_id in out), (0, True), errors)


class TenantIsolationContract:
    """A tenant-scoped consumer must never see another tenant's payload."""

    def make_repo(self):
        raise NotImplementedError

    def test_claim_list_and_dispatcher_are_tenant_scoped(self):
        repo = self.make_repo()
        self.addCleanup(repo.close)
        tenant_a = repo.append_outbox_event(
            event(tenant_id="a", payload={"user_id": "ua", "event_id": "a1"}))
        tenant_b = repo.append_outbox_event(
            event(tenant_id="b", payload={"user_id": "ub", "event_id": "b1"}))

        claimed = repo.claim_outbox_events("consumer-a", tenant_id="a", now=100.0)
        self.assertEqual([row["id"] for row in claimed], [tenant_a["id"]])
        self.assertEqual(
            [row["id"] for row in repo.list_outbox_events(tenant_id="a")],
            [tenant_a["id"]],
        )
        # Tenant A's read cannot see B's row, and B was not touched by A's claim.
        self.assertEqual(
            [row["id"] for row in repo.list_outbox_events(tenant_id="b")],
            [tenant_b["id"]],
        )
        self.assertEqual(repo.list_outbox_events(tenant_id="b")[0]["attempts"], 0)

        calls = []
        dispatcher = Dispatcher(
            repo, {"webhook.deliver": lambda row: calls.append(row["tenant_id"])},
            consumer="tenant-a", tenant_id="a", now=lambda: 100.0)
        self.assertEqual(dispatcher.run_once(), 0)  # A is already leased
        self.assertEqual(calls, [])

    def test_replay_is_tenant_scoped(self):
        repo = self.make_repo()
        self.addCleanup(repo.close)
        tenant_a = repo.append_outbox_event(
            event(tenant_id="a", payload={"user_id": "ua", "event_id": "a1"}))
        tenant_b = repo.append_outbox_event(
            event(tenant_id="b", payload={"user_id": "ub", "event_id": "b1"}))

        self.assertFalse(repo.replay_outbox_event(tenant_b["id"], tenant_id="a"))
        self.assertTrue(repo.replay_outbox_event(tenant_a["id"], tenant_id="a"))
        rows = {
            row["id"]: row
            for row in repo.list_outbox_events(limit=10, all_tenants=True)
        }
        self.assertEqual((rows[tenant_a["id"]]["attempts"], rows[tenant_a["id"]]["last_error"]),
                         (0, None))
        self.assertEqual(rows[tenant_b["id"]]["attempts"], 0)

    def test_unscoped_storage_and_queries_use_the_default_tenant_sentinel(self):
        repo = self.make_repo()
        self.addCleanup(repo.close)
        tenant_a = repo.append_outbox_event(
            event(tenant_id="a", payload={"user_id": "ua", "event_id": "a1"}))
        tenant_b = repo.append_outbox_event(
            event(tenant_id="b", payload={"user_id": "ub", "event_id": "b1"}))
        # No tenant_id in the envelope at all: storage stamps the same sentinel
        # a query without tenant_id reads, so it cannot become invisible.
        unscoped = repo.append_outbox_event(
            {"type": "webhook.deliver", "occurred_at": 50.0,
             "payload": {"user_id": "u0", "event_id": "unscoped"}})
        self.assertEqual(unscoped["tenant_id"], "default")

        claimed = repo.claim_outbox_events("c", now=100.0)
        self.assertEqual([row["id"] for row in claimed], [unscoped["id"]])
        self.assertEqual(
            [row["id"] for row in repo.list_outbox_events()],
            [unscoped["id"]],
        )
        # The explicit all-tenant read still sees the other tenants' rows.
        self.assertEqual(
            {row["id"] for row in repo.list_outbox_events(all_tenants=True)},
            {tenant_a["id"], tenant_b["id"], unscoped["id"]},
        )
        # An unscoped replay is the default tenant's replay, not every tenant's.
        self.assertFalse(repo.replay_outbox_event(tenant_a["id"]))
        self.assertTrue(repo.replay_outbox_event(unscoped["id"]))
        with self.assertRaises(BadRequest):
            repo.list_outbox_events(all_tenants=True, tenant_id="a")

    def test_blank_tenant_is_rejected(self):
        repo = self.make_repo()
        self.addCleanup(repo.close)
        with self.assertRaises(BadRequest):
            repo.claim_outbox_events("c", tenant_id="  ")
        with self.assertRaises(BadRequest):
            repo.list_outbox_events(tenant_id="")
        with self.assertRaises(BadRequest):
            repo.replay_outbox_events(tenant_id="")


class InMemoryTenantIsolationTests(TenantIsolationContract, unittest.TestCase):
    def make_repo(self):
        return InMemoryRepository()


class SqliteTenantIsolationTests(TenantIsolationContract, unittest.TestCase):
    def make_repo(self):
        return SqliteRepository(":memory:")


class ReplayFilterContract:
    """`replay_outbox_events` selects by tenant, type and occurrence time."""

    def make_repo(self):
        raise NotImplementedError

    def test_replay_since_and_type_select_only_matching_rows(self):
        repo = self.make_repo()
        self.addCleanup(repo.close)
        old = repo.append_outbox_event(
            event(tenant_id="a", occurred_at=100.0,
                  payload={"user_id": "ua", "event_id": "old"}))
        new = repo.append_outbox_event(
            event(tenant_id="a", occurred_at=200.0,
                  payload={"user_id": "ua", "event_id": "new"}))
        other_type = repo.append_outbox_event(
            event(tenant_id="a", occurred_at=200.0, type="billing.event",
                  payload={"user_id": "ua", "event_id": "billing"}))
        other_tenant = repo.append_outbox_event(
            event(tenant_id="b", occurred_at=200.0,
                  payload={"user_id": "ub", "event_id": "other"}))

        selected = repo.replay_outbox_events(
            since=150.0, event_type="webhook.deliver", tenant_id="a")
        self.assertEqual(selected, [new["id"]])
        # Replay is a reset, not a delivery: running it again is safe and
        # returns the same row without touching any other row.
        self.assertEqual(
            repo.replay_outbox_events(
                since=150.0, event_type="webhook.deliver", tenant_id="a"),
            [new["id"]],
        )
        listed = {
            row["id"]
            for row in repo.list_outbox_events(limit=10, all_tenants=True)
        }
        self.assertEqual(listed, {old["id"], new["id"], other_type["id"], other_tenant["id"]})

    def test_replay_limit_is_bounded(self):
        repo = self.make_repo()
        self.addCleanup(repo.close)
        ids = [
            repo.append_outbox_event(
                event(occurred_at=200.0 + index,
                      payload={"user_id": "u1", "event_id": "e%d" % index}))["id"]
            for index in range(3)
        ]
        self.assertEqual(repo.replay_outbox_events(since=0.0, limit=2), ids[:2])


class InMemoryReplayFilterTests(ReplayFilterContract, unittest.TestCase):
    def make_repo(self):
        return InMemoryRepository()


class SqliteReplayFilterTests(ReplayFilterContract, unittest.TestCase):
    def make_repo(self):
        return SqliteRepository(":memory:")


class EventsFilterCliTests(unittest.TestCase):
    """The card writes `events replay --since`; run the real parser and tables."""

    def setUp(self):
        self.path = os.path.join(tempfile.mkdtemp(), "lares.db")

    def _run(self, argv):
        from lares import cli
        captured, errors = io.StringIO(), io.StringIO()
        with mock.patch.dict(os.environ, {"LARES_DATABASE_URL": "sqlite:///" + self.path}):
            with contextlib.redirect_stdout(captured), contextlib.redirect_stderr(errors):
                code = cli.main(argv)
        return code, captured.getvalue(), errors.getvalue()

    def _seed(self):
        repo = SqliteRepository(self.path)
        try:
            old = repo.append_outbox_event(
                event(tenant_id="a", occurred_at=100.0,
                      payload={"user_id": "ua", "event_id": "old"}))
            new = repo.append_outbox_event(
                event(tenant_id="a", occurred_at=200.0,
                      payload={"user_id": "ua", "event_id": "new"}))
            other = repo.append_outbox_event(
                event(tenant_id="b", occurred_at=200.0,
                      payload={"user_id": "ub", "event_id": "other"}))
        finally:
            repo.close()
        return old["id"], new["id"], other["id"]

    def test_list_and_replay_accept_tenant_type_and_since(self):
        old, new, other = self._seed()
        code, out, errors = self._run([
            "events", "list", "--tenant", "a", "--type", "webhook.deliver",
            "--since", "150", "--json",
        ])
        self.assertEqual(code, 0, errors)
        self.assertEqual([row["id"] for row in json.loads(out)], [new])

        code, out, errors = self._run([
            "events", "replay", "--tenant", "a", "--type", "webhook.deliver",
            "--since", "150", "--json",
        ])
        self.assertEqual(code, 0, errors)
        self.assertEqual(json.loads(out)["replayed"], [new])
        # The same command is safe to run twice and still selects only that row.
        code, out, errors = self._run([
            "events", "replay", "--tenant", "a", "--type", "webhook.deliver",
            "--since", "150", "--json",
        ])
        self.assertEqual((code, json.loads(out)["replayed"]), (0, [new]), errors)

        code, out, _ = self._run(["events", "list", "--tenant", "a", "--json"])
        self.assertEqual({row["id"] for row in json.loads(out)}, {old, new})

    def test_filtered_replay_is_idempotent_under_dispatch(self):
        repo = SqliteRepository(self.path)
        try:
            repo.append_outbox_event(
                event(tenant_id="a", occurred_at=100.0,
                      payload={"user_id": "ua", "event_id": "old"}))
            new = repo.append_outbox_event(
                event(tenant_id="a", occurred_at=200.0,
                      payload={"user_id": "ua", "event_id": "new"}))
        finally:
            repo.close()
        calls = []

        def handler(row):
            calls.append(row["id"])

        # Deliver both rows once so the (consumer, event) offsets exist.
        repo = SqliteRepository(self.path)
        try:
            Dispatcher(
                repo, {"webhook.deliver": handler}, consumer="sink",
                tenant_id="a").run_once()
        finally:
            repo.close()
        self.assertEqual(len(calls), 2)

        for _ in range(2):
            code, _, errors = self._run([
                "events", "replay", "--tenant", "a", "--type", "webhook.deliver",
                "--since", "150", "--json",
            ])
            self.assertEqual(code, 0, errors)
            repo = SqliteRepository(self.path)
            try:
                Dispatcher(
                    repo, {"webhook.deliver": handler}, consumer="sink",
                    tenant_id="a").run_once()
            finally:
                repo.close()
        # The offset, not the replay, is what prevents a second side effect.
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[-1], new["id"])

    def test_replay_filters_refuse_bad_input(self):
        code, _, errors = self._run(["events", "replay", "--since", "not-a-time"])
        self.assertEqual(code, 2)
        self.assertIn("invalid timestamp", errors)

        ids = self._seed()
        code, _, errors = self._run(["events", "replay", "--id", ids[0], "--since", "10"])
        self.assertEqual(code, 2)
        self.assertIn("not both", errors)


CRASH_WORKER = r"""
import os, sys
from lares.outbox import Dispatcher
from lares.repository import SqliteRepository

path, mode = sys.argv[1], sys.argv[2]
repo = SqliteRepository(path)
payload = {"type": "webhook.deliver", "tenant_id": "default", "occurred_at": 50.0,
           "payload": {"event_id": "evt_1", "user_id": "u1"}}

def seed():
    with repo.transaction():
        repo.append_event({"type": "domain.changed", "payload": {}})
        repo.append_outbox_event(payload)

def effect(event):
    repo.append_event({"type": "effect.applied", "payload": {"event_id": event["id"]}})
    if mode == "mid":
        os._exit(9)

if mode == "pre":
    with repo.transaction():
        repo.append_event({"type": "domain.changed", "payload": {}})
        repo.append_outbox_event(payload)
        os._exit(9)
elif mode == "commit":
    seed()
    os._exit(9)
else:
    seed()
    Dispatcher(repo, {"webhook.deliver": effect}, consumer="sink",
               tenant_id="default",
               atomic=True, lease_seconds=1.0).run_once()
"""


class AtomicDispatchCrashTests(unittest.TestCase):
    """The three crash points in #3: pre-commit, post-commit, mid-handler."""

    def setUp(self):
        self.path = os.path.join(tempfile.mkdtemp(), "crash.db")
        self.root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    def _crash(self, mode):
        done = subprocess.run(
            [sys.executable, "-c", CRASH_WORKER, self.path, mode],
            cwd=self.root, env=dict(os.environ, PYTHONPATH=self.root),
            capture_output=True, text=True, timeout=180)
        self.assertEqual(done.returncode, 9, done.stderr)
        return done

    def _open(self):
        repo = SqliteRepository(self.path)
        self.addCleanup(repo.close)
        return repo

    def _deliver(self, repo):
        def effect(event):
            repo.append_event(
                {"type": "effect.applied", "payload": {"event_id": event["id"]}})

        dispatcher = Dispatcher(
            repo, {"webhook.deliver": effect}, consumer="sink",
            tenant_id="default", atomic=True,
            lease_seconds=60.0, now=lambda: time.time() + 120.0)
        first = dispatcher.run_once()
        second = dispatcher.run_once()
        effects = repo.list_events(event_type="effect.applied", limit=10)
        return first, second, effects

    def test_crash_before_commit_leaves_neither_domain_nor_outbox_row(self):
        self._crash("pre")
        repo = self._open()
        self.assertEqual(repo.list_events(limit=10), [])
        self.assertEqual(repo.claim_outbox_events("sink", now=time.time() + 120.0), [])

    def test_crash_after_commit_before_dispatch_delivers_exactly_once(self):
        self._crash("commit")
        repo = self._open()
        self.assertEqual(len(repo.list_outbox_events(limit=5)), 1)
        first, second, effects = self._deliver(repo)
        self.assertEqual((first, second, len(effects)), (1, 0, 1))

    def test_crash_mid_handler_rolls_back_effect_and_delivers_once(self):
        self._crash("mid")
        repo = self._open()
        # The handler wrote its effect inside the transaction, then the process
        # died before commit: the effect is gone, the event is still pending.
        self.assertEqual(repo.list_events(event_type="effect.applied", limit=10), [])
        self.assertEqual(len(repo.list_outbox_events(limit=5)), 1)
        first, second, effects = self._deliver(repo)
        self.assertEqual((first, second, len(effects)), (1, 0, 1))

    def test_atomic_handler_exception_rolls_back_the_effect(self):
        repo = SqliteRepository(":memory:")
        self.addCleanup(repo.close)
        repo.append_outbox_event(event())

        def boom(row):
            repo.append_event(
                {"type": "effect.applied", "payload": {"event_id": row["id"]}})
            raise RuntimeError("boom")

        dispatcher = Dispatcher(
            repo, {"webhook.deliver": boom}, consumer="c",
            tenant_id="default", atomic=True,
            now=lambda: 100.0)
        self.assertEqual(dispatcher.run_once(), 0)
        self.assertEqual(repo.list_events(event_type="effect.applied", limit=10), [])
        row = repo.list_outbox_events(limit=5)[0]
        self.assertEqual((row["attempts"], row["last_error"]), (1, "boom"))
        self.assertIsNone(row["published_at"])


TWO_PROCESS_WORKER = r"""
import sys, time
from lares.outbox import Dispatcher
from lares.repository import SqliteRepository

path, tag = sys.argv[1], sys.argv[2]
repo = SqliteRepository(path, apply_migrations=False, read_only=False)

def effect(event):
    repo.append_event({"type": "effect.applied",
                       "payload": {"event_id": event["id"], "worker": tag}})

# A long lease keeps a sliver of load-induced scheduling delay from expiring
# the claim and redelivering a row this test wants to see exactly once; the
# property under test is claim exclusivity, not lease reclamation.
dispatcher = Dispatcher(repo, {"webhook.deliver": effect}, consumer="sink",
                        tenant_id="shared", lease_seconds=30.0, batch=5)
deadline = time.time() + 60
while time.time() < deadline:
    dispatcher.run_once()
    if not repo.list_outbox_events(limit=1, tenant_id="shared"):
        break
    time.sleep(0.01)
repo.close()
"""


class TwoProcessSqliteClaimTests(unittest.TestCase):
    """#3 AC: two dispatchers on one SQLite file share the queue safely."""

    def test_two_dispatchers_deliver_each_event_once(self):
        path = os.path.join(tempfile.mkdtemp(), "shared.db")
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        repo = SqliteRepository(path)
        try:
            ids = {
                repo.append_outbox_event(
                    event(tenant_id="shared",
                          payload={"user_id": "u1", "event_id": "e%d" % index}))["id"]
                for index in range(20)
            }
        finally:
            repo.close()

        workers = [
            subprocess.Popen(
                [sys.executable, "-c", TWO_PROCESS_WORKER, path, tag],
                cwd=root, env=dict(os.environ, PYTHONPATH=root),
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            for tag in ("a", "b")
        ]
        for worker in workers:
            _, errors = worker.communicate(timeout=180)
            self.assertEqual(worker.returncode, 0, errors)

        repo = SqliteRepository(path, apply_migrations=False, read_only=False)
        try:
            effects = repo.list_events(event_type="effect.applied", limit=100)
            delivered = [row["payload"]["event_id"] for row in effects]
            # Every event delivered, none delivered twice, and the queue drained.
            self.assertEqual(len(delivered), len(ids))
            self.assertEqual(set(delivered), ids)
            self.assertEqual(
                repo.list_outbox_events(limit=50, tenant_id="shared"), [])
        finally:
            repo.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
