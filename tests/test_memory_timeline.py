"""P10a: temporal validity windows and as-of retrieval (#12)."""

import os
import sqlite3
import time
import unittest

from lares.memory import (
    new_memory,
    plan_writes,
    rank_candidates,
    retrieve_with_candidates,
)
from lares.migrations import SqliteMigrationConnection, _sqlite_up_v15
from lares.postgres import PostgresRepository
from lares.repository import InMemoryRepository, SqliteRepository

T1 = 1_700_000_000.0  # the keeper lives in Munich
DAY = 86_400.0
T2 = T1 + 90 * DAY  # ... and later in Berlin
T3 = time.time() + 30 * DAY  # an event still in the future

PG_DSN = os.getenv("LARES_TEST_POSTGRES_DSN")


def adapters():
    """Every durable adapter that ships with the package."""

    memory = InMemoryRepository()
    yield "inmemory", memory
    sqlite = SqliteRepository(":memory:")
    try:
        yield "sqlite", sqlite
    finally:
        sqlite.close()


class TimelineContractTests(unittest.TestCase):
    """The same window contract on every adapter."""

    def test_backfill_leaves_no_null_valid_from(self):
        sqlite = SqliteRepository(":memory:")
        try:
            zero = sqlite._fetchone(
                "SELECT COUNT(*) AS missing FROM memories WHERE valid_from IS NULL"
            )
            self.assertEqual(int(zero["missing"]), 0)
        finally:
            sqlite.close()

    def test_new_memory_window_defaults_to_created_at(self):
        memory = new_memory("fact", "The keeper lives in Munich.", created_at=T1)
        self.assertEqual(memory.valid_from, T1)
        self.assertIsNone(memory.valid_to)
        self.assertIsNone(memory.superseded_by)
        self.assertEqual(memory.temporal_confidence, 0.0)

    def test_event_time_starts_the_window(self):
        memory = new_memory(
            "event",
            "The keeper moved to Berlin.",
            created_at=T2,
            event_time=T1,
            temporal_confidence=0.9,
        )
        self.assertEqual(memory.valid_from, T1)

    def test_window_ends_before_it_starts_is_refused(self):
        with self.assertRaises(ValueError):
            new_memory(
                "fact", "impossible window", created_at=T1, valid_from=T2, valid_to=T1
            )

    def test_temporal_confidence_is_bounded(self):
        with self.assertRaises(ValueError):
            new_memory("fact", "too sure", created_at=T1, temporal_confidence=1.5)
        with self.assertRaises(ValueError):
            new_memory("fact", "negative", created_at=T1, temporal_confidence=-0.1)

    def test_address_roundtrip_preserves_the_window(self):
        for name, repo in adapters():
            with self.subTest(adapter=name):
                memory = new_memory(
                    "event",
                    "The keeper moved to Berlin.",
                    created_at=T2,
                    event_time=T1,
                    temporal_confidence=0.5,
                )
                repo.save_memory(memory)
                restored = repo.get_memory(memory.id, tenant_id=None)
                self.assertEqual(restored.valid_from, T1)
                self.assertEqual(restored.event_time, T1)
                self.assertEqual(restored.temporal_confidence, 0.5)

    def test_supersession_closes_the_old_window_on_every_adapter(self):
        for name, repo in adapters():
            with self.subTest(adapter=name):
                old = new_memory("fact", "The keeper lives in Munich.", created_at=T1)
                repo.save_memory(old)
                plan = plan_writes(
                    [old],
                    [
                        {
                            "kind": "fact",
                            "text": "The keeper lives in Berlin.",
                            "importance": 0.8,
                            "confidence": 0.9,
                            "event_time": T2,
                            "corrects_id": old.id,
                            "trust_tier": "user_confirmed",
                            "explicit_correction": True,
                        }
                    ],
                    created_at=T2,
                )
                self.assertEqual(len(plan.superseded), 1)
                for memory in plan.superseded + plan.writes:
                    repo.save_memory(memory)
                stored = repo.get_memory(old.id, tenant_id=None)
                self.assertEqual(stored.status, "superseded")
                self.assertEqual(stored.valid_to, T2)
                self.assertEqual(stored.superseded_by, plan.writes[0].id)

    def test_as_of_returns_the_historical_set(self):
        for name, repo in adapters():
            with self.subTest(adapter=name):
                munich = new_memory(
                    "fact", "The keeper lives in Munich.", created_at=T1
                )
                repo.save_memory(munich)
                berlin = new_memory(
                    "fact", "The keeper lives in Berlin.", created_at=T2
                )
                repo.save_memory(berlin)
                munich.close_window(at=T2, superseded_by=berlin.id)
                repo.save_memory(munich)

                before = repo.list_memories(as_of=T1 + DAY)
                after = repo.list_memories(as_of=T2 + DAY)
                self.assertEqual([row.id for row in before], [munich.id])
                self.assertEqual([row.id for row in after], [berlin.id])
                # The old fact must not be recallable once it is closed.
                current = repo.list_memories()
                self.assertEqual([row.id for row in current], [berlin.id])

    def test_repository_as_of_hides_a_tombstoned_relic(self):
        """The repository honours the same tombstone rule as the ranker."""

        from lares.memory import tombstone

        for name, repo in adapters():
            with self.subTest(adapter=name):
                forgotten = new_memory(
                    "fact", "The keeper lives in Munich.", created_at=T1
                )
                repo.save_memory(forgotten)
                tombstone(forgotten, reason="user correction", now=T1 + DAY)
                repo.save_memory(forgotten)

                # A refusal, not a window: excluded at every instant, before
                # the delete instants too, so history cannot resurrect it.
                self.assertEqual(repo.list_memories(as_of=T1 + 2 * DAY), [])
                early = repo.list_memories(as_of=T1 + 3600)
                self.assertEqual(early, [])
                # ``include_all`` is the explicit "every status" read.
                everything = repo.list_memories(
                    as_of=T1 + 2 * DAY, include_all=True
                )
                self.assertEqual([row.id for row in everything], [forgotten.id])

    def test_future_valid_from_is_excluded_from_current_retrieval(self):
        future = new_memory(
            "event",
            "The keeper flies to Lisbon next month.",
            created_at=T3,
            event_time=T3,
        )
        for name, repo in adapters():
            with self.subTest(adapter=name):
                repo.save_memory(future)
                # The repository's current view is status-only and clock-free;
                # the service evaluates the window at its own clock (``as_of``).
                self.assertEqual(len(repo.list_memories()), 1)
                self.assertEqual(repo.list_memories(as_of=T2), [])
                self.assertEqual(repo.list_memories(as_of=T3 + 1)[0].id, future.id)
                ranked = rank_candidates([future], "Lisbon", T2, k=2, as_of=T2)
                self.assertEqual(ranked, [])
                ranked_later = rank_candidates(
                    [future], "Lisbon", T3 + 1, k=2, as_of=T3 + 1
                )
                self.assertEqual(len(ranked_later), 1)

    def test_chat_retrieval_never_recalls_a_future_relic(self):
        from lares.service import App

        app = App(repository=InMemoryRepository(), clock=lambda: T2)
        character = app.create_character({"name": "Aurelia", "card": {"name": "Aurelia"}})
        future = new_memory(
            "event",
            "The keeper flies to Lisbon next month.",
            created_at=T3,
            event_time=T3,
            meta={"character_id": character["id"], "user_id": "keeper"},
        )
        app.repo.save_memory(future)
        self.assertEqual(
            app._retrieve_memories(character["id"], "main", "Lisbon", T2), []
        )
        now_used = app._retrieve_memories(character["id"], "main", "Lisbon", T3 + 1)
        self.assertEqual([memory.id for memory in now_used], [future.id])

    def test_supersede_chain_is_forward_only_and_acyclic(self):
        first = new_memory("preference", "I like tea.", created_at=T1)
        plan = plan_writes(
            [first],
            [{"kind": "preference", "text": "I hate tea.", "importance": 0.8}],
            created_at=T1 + 10,
        )
        second = plan.writes[0]
        self.assertEqual(first.superseded_by, second.id)
        self.assertEqual(first.valid_to, second.valid_from)
        self.assertGreater(second.valid_from, first.valid_from)
        self.assertIsNone(second.superseded_by)
        self.assertIsNone(second.valid_to)
        # A closed window is never reopened by a later flip: the third relic
        # closes the second, and the first keeps pointing at the second.
        plan2 = plan_writes(
            [second],
            [{"kind": "preference", "text": "I like tea again.", "importance": 0.8}],
            created_at=T1 + 20,
        )
        third = plan2.writes[0]
        self.assertEqual(second.superseded_by, third.id)
        self.assertEqual(second.valid_to, third.valid_from)
        self.assertEqual(first.superseded_by, second.id)
        self.assertNotEqual(first.superseded_by, first.id)
        self.assertNotEqual(second.superseded_by, second.id)

    def test_as_of_prevents_old_fact_from_being_recalled(self):
        munich = new_memory("fact", "The keeper lives in Munich.", created_at=T1)
        berlin = new_memory("fact", "The keeper lives in Berlin.", created_at=T2)
        munich.close_window(at=T2, superseded_by=berlin.id)
        selected, _ = retrieve_with_candidates(
            [munich, berlin], "where does the keeper live", T2 + DAY,
            k=2, as_of=T2 + DAY,
        )
        self.assertEqual([memory.id for memory in selected], [berlin.id])
        historical, _ = retrieve_with_candidates(
            [munich, berlin], "where does the keeper live", T1 + DAY,
            k=2, as_of=T1 + DAY,
        )
        self.assertEqual([memory.id for memory in historical], [munich.id])

    def test_tombstoned_relic_is_never_recalled_after_the_delete(self):
        """A deleted relic must not come back through current or as-of reads."""

        from lares.memory import tombstone
        from lares.service import App

        for name, repo in adapters():
            with self.subTest(adapter=name):
                forgotten = new_memory(
                    "fact", "The keeper lives in Munich.", created_at=T1
                )
                repo.save_memory(forgotten)
                tombstone(forgotten, reason="user correction", now=T1 + DAY)
                repo.save_memory(forgotten)
                self.assertEqual(forgotten.status, "tombstoned")

                ranked, _ = retrieve_with_candidates(
                    [forgotten], "where does the keeper live", T1 + 2 * DAY, k=2
                )
                self.assertEqual(ranked, [])
                ranked_as_of, _ = retrieve_with_candidates(
                    [forgotten],
                    "where does the keeper live",
                    T1 + 2 * DAY,
                    k=2,
                    as_of=T1 + 2 * DAY,
                )
                self.assertEqual(ranked_as_of, [])

        app = App(repository=InMemoryRepository(), clock=lambda: T1 + 2 * DAY)
        character = app.create_character(
            {"name": "Aurelia", "card": {"name": "Aurelia"}}
        )
        chat_forgotten = new_memory(
            "fact",
            "The keeper lives in Munich.",
            created_at=T1,
            meta={"character_id": character["id"], "user_id": "keeper"},
        )
        app.repo.save_memory(chat_forgotten)
        tombstone(chat_forgotten, reason="user correction", now=T1 + DAY)
        app.repo.save_memory(chat_forgotten)

        # Normal chat retrieves with ``as_of=now``; the tombstone must not
        # come back through that path.
        self.assertEqual(
            app._retrieve_memories(
                character["id"], "main", "where does the keeper live", T1 + 2 * DAY
            ),
            [],
        )
        self.assertEqual(
            app.retrieve_as_of(
                character["id"], "main", "where does the keeper live", T1 + 2 * DAY
            )["memories"],
            [],
        )

    def test_tombstoned_relic_is_never_recalled_at_any_instant(self):
        """A delete is a refusal everywhere: history cannot resurrect it."""

        from lares.memory import tombstone

        forgotten = new_memory("fact", "The keeper lives in Munich.", created_at=T1)
        tombstone(forgotten, reason="user correction", now=T2)
        for instant in (T1 + DAY, T2, T2 + DAY):
            with self.subTest(instant=instant):
                ranked, _ = retrieve_with_candidates(
                    [forgotten],
                    "where does the keeper live",
                    instant,
                    k=2,
                    as_of=instant,
                )
                self.assertEqual(ranked, [])

    def test_relic_superseded_after_the_instant_is_still_returned_there(self):
        """Excluding tombstones must not turn ``as_of`` into the current view."""

        munich = new_memory("fact", "The keeper lives in Munich.", created_at=T1)
        berlin = new_memory("fact", "The keeper lives in Berlin.", created_at=T2)
        munich.close_window(at=T2, superseded_by=berlin.id)

        at_t1, _ = retrieve_with_candidates(
            [munich, berlin],
            "where does the keeper live",
            T1 + DAY,
            k=2,
            as_of=T1 + DAY,
        )
        self.assertEqual([memory.id for memory in at_t1], [munich.id])

        at_t2, _ = retrieve_with_candidates(
            [munich, berlin],
            "where does the keeper live",
            T2 + DAY,
            k=2,
            as_of=T2 + DAY,
        )
        self.assertEqual([memory.id for memory in at_t2], [berlin.id])


class SqliteBackfillTests(unittest.TestCase):
    """The migration must give every pre-existing row an honest window."""

    def test_backfill_uses_created_at_and_leaves_valid_to_null(self):
        connection = sqlite3.connect(":memory:")
        connection.row_factory = sqlite3.Row
        connection.execute(
            "CREATE TABLE memories ("
            " id TEXT PRIMARY KEY, kind TEXT NOT NULL, text TEXT NOT NULL,"
            " importance REAL NOT NULL, confidence REAL NOT NULL,"
            " created_at REAL NOT NULL, last_accessed_at REAL NOT NULL,"
            " last_decayed_at REAL NOT NULL, branch_id TEXT NOT NULL,"
            " source_turn INTEGER NOT NULL, source_id TEXT, status TEXT NOT NULL,"
            " keywords TEXT NOT NULL, parent_id TEXT, meta TEXT NOT NULL,"
            " character_id TEXT, user_id TEXT)"
        )
        connection.execute(
            "INSERT INTO memories (id, kind, text, importance, confidence,"
            " created_at, last_accessed_at, last_decayed_at, branch_id,"
            " source_turn, status, keywords, meta) VALUES (?, ?, ?, ?, ?, ?, ?, ?,"
            " ?, ?, ?, ?, ?)",
            (
                "legacy", "fact", "A legacy row.", 0.5, 0.8, 1234.5, 1234.5,
                1234.5, "main", 1, "active", "[]", "{}",
            ),
        )
        _sqlite_up_v15(
            SqliteMigrationConnection(
                lambda sql: connection.execute(sql), connection.executescript
            )
        )
        row = connection.execute(
            "SELECT valid_from, valid_to, superseded_by, temporal_confidence,"
            " event_time FROM memories WHERE id = 'legacy'"
        ).fetchone()
        self.assertEqual(row["valid_from"], 1234.5)
        self.assertIsNone(row["valid_to"])
        self.assertIsNone(row["superseded_by"])
        self.assertEqual(row["temporal_confidence"], 0.0)
        self.assertIsNone(row["event_time"])


    def test_backfill_closes_a_legacy_supersession_from_meta(self):
        connection = sqlite3.connect(":memory:")
        connection.row_factory = sqlite3.Row
        connection.execute(
            "CREATE TABLE memories ("
            " id TEXT PRIMARY KEY, kind TEXT NOT NULL, text TEXT NOT NULL,"
            " importance REAL NOT NULL, confidence REAL NOT NULL,"
            " created_at REAL NOT NULL, last_accessed_at REAL NOT NULL,"
            " last_decayed_at REAL NOT NULL, branch_id TEXT NOT NULL,"
            " source_turn INTEGER NOT NULL, source_id TEXT, status TEXT NOT NULL,"
            " keywords TEXT NOT NULL, parent_id TEXT, meta TEXT NOT NULL,"
            " character_id TEXT, user_id TEXT)"
        )
        rows = (
            ("legacy-old", "superseded", 1_000.0,
             '{"superseded_by": "legacy-new"}'),
            ("legacy-new", "active", 2_000.0, "{}"),
        )
        for memory_id, status, created_at, meta in rows:
            connection.execute(
                "INSERT INTO memories (id, kind, text, importance, confidence,"
                " created_at, last_accessed_at, last_decayed_at, branch_id,"
                " source_turn, status, keywords, meta) VALUES (?, ?, ?, ?, ?, ?,"
                " ?, ?, ?, ?, ?, ?, ?)",
                (
                    memory_id, "preference", "I like tea.", 0.5, 0.8,
                    created_at, created_at, created_at, "main", 1, status,
                    "[]", meta,
                ),
            )
        _sqlite_up_v15(
            SqliteMigrationConnection(
                lambda sql: connection.execute(sql), connection.executescript
            )
        )
        old = connection.execute(
            "SELECT valid_from, valid_to, superseded_by FROM memories "
            "WHERE id = 'legacy-old'"
        ).fetchone()
        self.assertEqual(old["valid_from"], 1_000.0)
        self.assertEqual(old["valid_to"], 2_000.0)
        self.assertEqual(old["superseded_by"], "legacy-new")
        new = connection.execute(
            "SELECT valid_from, valid_to FROM memories WHERE id = 'legacy-new'"
        ).fetchone()
        self.assertEqual(new["valid_from"], 2_000.0)
        self.assertIsNone(new["valid_to"])


@unittest.skipUnless(PG_DSN, "set LARES_TEST_POSTGRES_DSN to run Postgres tests")
class PostgresTimelineTests(unittest.TestCase):
    def setUp(self):
        self.repo = PostgresRepository(PG_DSN)
        self.ids = []

    def tearDown(self):
        for memory_id in self.ids:
            self.repo.delete_memory(memory_id)
        self.repo.close()

    def test_as_of_reads_the_historical_set_on_postgres(self):
        munich = new_memory(
            "fact", "Postgres keeper lives in Munich.", created_at=T1
        )
        berlin = new_memory(
            "fact", "Postgres keeper lives in Berlin.", created_at=T2
        )
        for memory in (munich, berlin):
            self.repo.save_memory(memory)
            self.ids.append(memory.id)
        munich.close_window(at=T2, superseded_by=berlin.id)
        self.repo.save_memory(munich)

        self.assertEqual(
            [row.id for row in self.repo.list_memories(as_of=T1 + DAY)],
            [munich.id],
        )
        self.assertEqual(
            [row.id for row in self.repo.list_memories(as_of=T2 + DAY)],
            [berlin.id],
        )


if __name__ == "__main__":
    unittest.main()
