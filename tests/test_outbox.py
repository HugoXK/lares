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

FORK_SUPPORTED = hasattr(os, "fork")


def cli_handlers():
    """Handler map for the ``--handlers MODULE:ATTRIBUTE`` CLI test."""

    return {event()["type"]: lambda _stored: None}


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
                                now=lambda: clock[0])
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
                                now=lambda: 106.0)
        self.assertEqual(dispatcher.run_once(), 1)
        self.assertFalse(repo.complete_outbox_event("a", stored["id"], now=106.0))

    def test_failures_back_off_then_dead_letter(self):
        repo, clock = InMemoryRepository(), [100.0]
        repo.append_outbox_event(event())
        dispatcher = Dispatcher(repo, {"webhook.deliver": self._boom}, consumer="c",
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

    @staticmethod
    def _boom(_event):
        raise RuntimeError("handler exploded")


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
        code, out, errors = self._run(["events", "dispatch", "--json"])
        self.assertEqual(code, 1)
        self.assertEqual(out.strip(), "")
        self.assertIn("no handlers registered", errors)
        code, out, _ = self._run([
            "events", "dispatch", "--json",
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

        code, out, errors = self._run(["events", "dispatch", "--json"])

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
            "events", "dispatch", "--json",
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


if __name__ == "__main__":
    unittest.main(verbosity=2)
