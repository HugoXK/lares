import os
import unittest

from test_outbox import (
    AdapterFailureContract,
    EnvelopeTests,
    FencingTests,
    LeaseTests,
    event,
)
from test_repository import RepositoryContract

from lares.postgres import upsert_sql
from lares.repository import InMemoryRepository

DSN = os.getenv("LARES_TEST_POSTGRES_DSN")


class UpsertSqlTests(unittest.TestCase):
    def test_single_column_conflict(self):
        sql = upsert_sql("characters", ("id", "name"), "id")
        self.assertIn("ON CONFLICT (id)", sql)
        self.assertIn("DO UPDATE SET name = EXCLUDED.name", sql)

    def test_composite_conflict_is_not_double_wrapped(self):
        sql = upsert_sql(
            "blocks",
            ("tenant_id", "user_id", "target_id", "created_at"),
            ("tenant_id", "user_id", "target_id"),
        )
        self.assertIn("ON CONFLICT (tenant_id, user_id, target_id)", sql)
        self.assertNotIn("((", sql)
        self.assertIn("created_at = EXCLUDED.created_at", sql)
        self.assertNotIn("tenant_id = EXCLUDED.tenant_id", sql)

    def test_parenthesized_conflict_string_is_normalized(self):
        sql = upsert_sql("pairs", ("a", "b", "c"), "(a, b)")
        self.assertIn("ON CONFLICT (a, b)", sql)
        self.assertNotIn("((", sql)

    def test_conflict_only_columns_do_nothing(self):
        sql = upsert_sql("pairs", ("a", "b"), ("a", "b"))
        self.assertTrue(sql.endswith("DO NOTHING"))


ERASED_TABLES = (
    "memory_embeddings",
    "events",
    "messages",
    "conversations",
    "memories",
    "relationships",
    "transactions",
    "moderation_logs",
    "subscriptions",
    "proactive_events",
)


class _FaultyCursor:
    """Cursor proxy that raises on one DELETE and delegates everything else."""

    def __init__(self, real, fail_on):
        self._real = real
        self._fail_on = fail_on

    def execute(self, sql, *args, **kwargs):
        if isinstance(sql, str) and self._fail_on in sql:
            raise RuntimeError("injected failure at messages delete")
        return self._real.execute(sql, *args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._real, name)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self._real.close()
        return False


class _FaultyConnection:
    """Connection proxy handing out faulty cursors while keeping transactions."""

    def __init__(self, real, fail_on):
        self._real = real
        self._fail_on = fail_on

    def cursor(self, *args, **kwargs):
        return _FaultyCursor(self._real.cursor(*args, **kwargs), self._fail_on)

    def __getattr__(self, name):
        return getattr(self._real, name)


@unittest.skipUnless(
    DSN, "set LARES_TEST_POSTGRES_DSN to run Postgres integration tests"
)
class PostgresRepositoryTests(RepositoryContract, unittest.TestCase):
    def make_repo(self):
        from lares.postgres import PostgresRepository

        repository = PostgresRepository(DSN)
        repository.reset()
        return repository

    def test_schema_version(self):
        self.assertEqual(self.repo.schema_version(), 7)

    def faulty_connection(self, real, fail_on):
        return _FaultyConnection(real, fail_on)

    def count_rows(self, table):
        row = self.repo._fetchone(f"SELECT COUNT(*) AS n FROM {table}")
        return int((row or {})["n"])

    # ------------------------------------------------------------------ DSAR
    def _table_counts(self):
        counts = {}
        for table in ERASED_TABLES:
            row = self.repo._fetchone(f"SELECT COUNT(*) AS n FROM {table}")
            counts[table] = int((row or {}).get("n") or 0)
        return counts

    def _seed_dsar_user(self, user_id):
        from lares.app import App

        app = App(repository=self.repo)
        character = app.create_character(
            {
                "name": "Aurelia", "description": "A quiet archivist.",
                "system_prompt": "You are Aurelia.", "greeting": "You're back.",
                "canon": ["Aurelia keeps the ledger."],
            }
        )
        conversation = app.create_conversation(
            {"character_id": character["id"], "user_id": user_id}
        )
        app.post_message(conversation["id"], {"text": "I prefer tea over coffee."})
        app.buy_coins({"user_id": user_id, "amount": 4.99})
        app.report(
            {
                "content_type": "message",
                "content_id": "m1",
                "reporter_id": user_id,
                "reason": "spam",
            }
        )
        return conversation

    @staticmethod
    def _marker(user_id):
        return {
            "type": "dsar.erased", "payload": {"user_id": user_id},
            "session_id": None, "created_at": 1.0,
        }

    def test_hard_delete_writes_marker_in_the_same_transaction(self):
        self._seed_dsar_user("u1")

        erased = self.repo.hard_delete_user_data("u1", marker=self._marker("u1"))

        counts = self._table_counts()
        for table in ERASED_TABLES:
            if table == "events":
                self.assertEqual(counts[table], 1, table)
            else:
                self.assertEqual(counts[table], 0, table)

        events = self.repo.list_events(limit=10)
        self.assertEqual([event["type"] for event in events], ["dsar.erased"])
        self.assertEqual(events[0]["payload"]["user_id"], "u1")
        self.assertEqual(events[0]["payload"]["erased"], erased)

    def test_hard_delete_rolls_back_when_a_delete_fails(self):
        self._seed_dsar_user("u1")
        before = self._table_counts()

        real_connection = self.repo._connection
        self.repo._connection = _FaultyConnection(
            real_connection, "DELETE FROM messages"
        )
        try:
            with self.assertRaises(RuntimeError):
                self.repo.hard_delete_user_data("u1", marker=self._marker("u1"))
        finally:
            self.repo._connection = real_connection

        self.assertEqual(self._table_counts(), before)
        self.assertFalse(
            any(
                event["type"] == "dsar.erased"
                for event in self.repo.list_events(limit=10)
            )
        )


def _postgres_repo():
    from lares.postgres import PostgresRepository

    repository = PostgresRepository(DSN)
    repository.reset()
    return repository


@unittest.skipUnless(
    DSN, "set LARES_TEST_POSTGRES_DSN to run Postgres integration tests"
)
class PostgresOutboxContract(
    EnvelopeTests, LeaseTests, FencingTests, AdapterFailureContract,
    unittest.TestCase,
):
    """The InMemory/SQLite outbox cases, widened by swapping the repo factory.

    No assertion is copied: every case above runs against Postgres through the
    same code path, with ``make_repo`` pointing at a reset Postgres repository.
    """

    make_repo = staticmethod(_postgres_repo)
    make_memory = staticmethod(InMemoryRepository)

    def test_append_rolls_back_with_the_caller_transaction(self):
        repo = _postgres_repo()
        try:
            with self.assertRaises(RuntimeError):
                with repo.transaction():
                    repo.append_outbox_event(event())
                    raise RuntimeError("caller failed")
            self.assertEqual(repo.list_outbox_events(limit=5), [])
        finally:
            repo.close()


if __name__ == "__main__":
    unittest.main()
