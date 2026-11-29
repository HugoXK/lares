"""#74: outbox append inside the caller's transaction + leased claim."""

import os
import tempfile
import unittest

from lares.errors import BadRequest
from lares.repository import InMemoryRepository, SqliteRepository

FORK_SUPPORTED = hasattr(os, "fork")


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
    def test_envelope_is_stamped_and_invalid_input_is_rejected(self):
        repo = InMemoryRepository()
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
    def test_lease_expiry_offset_and_completion(self):
        repo = SqliteRepository(os.path.join(tempfile.mkdtemp(), "lease.db"))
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
        memory = InMemoryRepository()
        stored = memory.append_outbox_event(event())
        self.assertEqual([row["id"] for row in memory.claim_outbox_events("sink", now=100.0)], [stored["id"]])
        self.assertTrue(memory.record_outbox_offset("sink", stored["id"], now=100.0))
        self.assertFalse(memory.record_outbox_offset("sink", stored["id"], now=100.0))
        self.assertTrue(memory.outbox_offset_recorded("sink", stored["id"]))
        self.assertFalse(memory.complete_outbox_event("other", stored["id"], now=100.0))
        self.assertTrue(memory.complete_outbox_event("sink", stored["id"], now=100.0))
        self.assertEqual(memory.claim_outbox_events("sink", now=1000.0), [])


class FencingTests(unittest.TestCase):
    def test_complete_is_fenced_to_the_live_lease_holder(self):
        repo = SqliteRepository(os.path.join(tempfile.mkdtemp(), "fence.db"))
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
        repo = SqliteRepository(os.path.join(tempfile.mkdtemp(), "steal.db"))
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


if __name__ == "__main__":
    unittest.main(verbosity=2)
