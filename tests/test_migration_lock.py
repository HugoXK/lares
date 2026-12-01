"""One migrator at a time: SQLite immediate transaction, Postgres advisory lock (#226)."""

import contextlib
import io
import os
import sqlite3
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from lares import cli
from lares.postgres import PostgresRepository
from lares.repository import (
    MIGRATION_LOCK_KEY,
    MIGRATION_STEPS,
    SCHEMA_VERSION,
    MigrationLockBusy,
    SqliteRepository,
    migration_checksum,
)

PG_DSN = os.getenv("LARES_TEST_POSTGRES_DSN") or os.getenv("LARES_TEST_POSTGRES")


class SqliteMigrationLockTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = os.path.join(tmp.name, "race.db")
        self.env = {"LARES_DATABASE_URL": "sqlite:///" + self.path}

    def _migrate_once(self):
        repository = SqliteRepository(self.path)
        repository.close()

    def _recorded(self):
        connection = sqlite3.connect(self.path)
        try:
            return [
                (int(row[0]), float(row[1]))
                for row in connection.execute(
                    "SELECT version, applied_at FROM schema_migrations "
                    "ORDER BY version"
                )
            ]
        finally:
            connection.close()

    def _hold_write_lock(self):
        """A second process that holds the write lock, as a migrator would."""

        connection = sqlite3.connect(self.path, timeout=0.5)
        connection.execute("BEGIN IMMEDIATE")
        self.addCleanup(connection.close)
        return connection

    def test_two_openers_apply_each_step_once(self):
        errors = []
        barrier = threading.Barrier(2)

        def open_repository():
            barrier.wait()
            try:
                SqliteRepository(self.path).close()
            except BaseException as error:  # noqa: BLE001 - reported below
                errors.append(error)

        threads = [
            threading.Thread(target=open_repository) for _ in range(2)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(30)

        self.assertEqual(errors, [])
        self.assertEqual(
            [version for version, _ in self._recorded()],
            list(range(1, SCHEMA_VERSION + 1)),
        )

    def test_migrator_skips_a_step_that_landed_while_it_waited(self):
        self._migrate_once()
        repository = SqliteRepository(self.path)
        self.addCleanup(repository.close)
        # Only the top row can be re-applied: ``current`` is MAX(version), so
        # a gap below the top stays a gap. Target the newest step (#235 = 10).
        repository._connection.execute(
            "DELETE FROM schema_migrations WHERE version = ?", (SCHEMA_VERSION,)
        )
        repository._connection.commit()
        holder = self._hold_write_lock()

        done = threading.Event()

        def migrate():
            try:
                repository.migrate()
            finally:
                done.set()

        thread = threading.Thread(target=migrate)
        thread.start()
        try:
            time.sleep(0.4)  # let the migrator reach its wait loop
            holder.execute(
                "INSERT INTO schema_migrations (version, applied_at, checksum) "
                "VALUES (?, 123.0, ?)",
                (SCHEMA_VERSION, migration_checksum(MIGRATION_STEPS[SCHEMA_VERSION])),
            )
            holder.commit()
        finally:
            holder.close()
        thread.join(30)

        self.assertTrue(done.is_set())
        rows = self._recorded()
        self.assertEqual(
            [version for version, _ in rows], list(range(1, SCHEMA_VERSION + 1))
        )
        # Our row is still the one recorded: the newest step was skipped, not
        # re-applied.
        self.assertEqual(dict(rows)[SCHEMA_VERSION], 123.0)

    def test_a_pending_step_is_applied_when_no_one_races(self):
        self._migrate_once()
        connection = sqlite3.connect(self.path)
        connection.execute(
            "DELETE FROM schema_migrations WHERE version = ?", (SCHEMA_VERSION,)
        )
        connection.commit()
        connection.close()

        repository = SqliteRepository(self.path)
        try:
            repository.migrate()
        finally:
            repository.close()

        rows = self._recorded()
        self.assertEqual(
            [version for version, _ in rows], list(range(1, SCHEMA_VERSION + 1))
        )
        self.assertNotEqual(dict(rows)[SCHEMA_VERSION], 123.0)

    def test_busy_lock_raises_instead_of_migrating_twice(self):
        self._migrate_once()
        repository = SqliteRepository(self.path)
        self.addCleanup(repository.close)
        self._hold_write_lock()

        with patch.dict(os.environ, {"LARES_MIGRATION_LOCK_WAIT": "0.2"}, clear=False):
            with self.assertRaises(MigrationLockBusy):
                repository.migrate()

        self.assertFalse(repository._connection.in_transaction)

    def test_cli_exits_75_with_one_stderr_line(self):
        self._hold_write_lock()
        out, err = io.StringIO(), io.StringIO()
        env = dict(self.env, LARES_MIGRATION_LOCK_WAIT="0.2")

        with patch.dict(os.environ, env, clear=False), contextlib.redirect_stdout(
            out
        ), contextlib.redirect_stderr(err):
            code = cli.main(["db", "migrate"])

        self.assertEqual(code, 75)
        self.assertEqual(out.getvalue(), "")
        self.assertEqual(
            err.getvalue(),
            "migration lock busy: another process is migrating\n",
        )


class PostgresMigrationLockStubTests(unittest.TestCase):
    """The advisory lock shape, without a server (#226 acceptance 3)."""

    def _stub(self, *answers):
        repository = object.__new__(PostgresRepository)
        repository._lock = threading.RLock()
        repository._connection = None
        calls = []
        pending = list(answers)

        def answer(_sql, _params=()):
            if len(pending) > 1:
                return {"locked": pending.pop(0)}
            return {"locked": pending[0]}

        def fetch_one(sql, params=()):
            calls.append((sql, tuple(params)))
            return answer(sql, params)

        def fetch_all(sql, params=()):
            calls.append((sql, tuple(params)))
            return []

        repository._fetchone = fetch_one
        repository._fetchall = fetch_all
        return repository, calls

    def test_retries_until_the_lock_is_granted(self):
        repository, calls = self._stub(False, False, True)

        self.assertTrue(repository._acquire_migration_lock(5.0))

        self.assertEqual(len(calls), 3)
        for sql, params in calls:
            self.assertIn("pg_try_advisory_lock", sql)
            self.assertEqual(params, (MIGRATION_LOCK_KEY,))

    def test_gives_up_when_the_wait_expires(self):
        repository, calls = self._stub(False)

        self.assertFalse(repository._acquire_migration_lock(0.0))

        self.assertEqual(len(calls), 1)

    def test_release_unlocks_the_same_key(self):
        repository, calls = self._stub(True)

        repository._release_migration_lock()

        self.assertEqual(len(calls), 1)
        self.assertIn("pg_advisory_unlock", calls[0][0])
        self.assertEqual(calls[0][1], (MIGRATION_LOCK_KEY,))

    def test_migrate_raises_when_the_lock_times_out(self):
        repository, _ = self._stub(False)

        with patch.dict(os.environ, {"LARES_MIGRATION_LOCK_WAIT": "0.1"}, clear=False):
            with self.assertRaises(MigrationLockBusy):
                repository._migrate()


@unittest.skipUnless(
    PG_DSN, "set LARES_TEST_POSTGRES_DSN to run Postgres integration tests"
)
class PostgresMigrationLockServerTests(unittest.TestCase):
    def test_only_one_session_holds_the_lock(self):
        holder = PostgresRepository(PG_DSN)
        waiter = PostgresRepository(PG_DSN)
        self.addCleanup(holder.close)
        self.addCleanup(waiter.close)

        self.assertTrue(holder._acquire_migration_lock(0.0))
        self.addCleanup(holder._release_migration_lock)
        self.assertFalse(waiter._acquire_migration_lock(0.2))

        holder._release_migration_lock()
        self.assertTrue(waiter._acquire_migration_lock(1.0))
        waiter._release_migration_lock()


if __name__ == "__main__":
    unittest.main()
