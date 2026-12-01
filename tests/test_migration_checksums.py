"""#224: every applied step records a checksum, and drift is loud but non-fatal."""

import contextlib
import io
import os
import sqlite3
import tempfile
import unittest
from unittest import mock

from lares import cli
from lares.repository import (
    MIGRATION_STEPS,
    SCHEMA_VERSION,
    SqliteRepository,
    migration_checksum,
)

DSN = os.getenv("LARES_TEST_POSTGRES_DSN")


class ChecksumMigrationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = os.path.join(self.tmp.name, "lares.db")

    def test_fresh_database_records_and_verifies_every_step(self):
        repo = SqliteRepository(self.path)
        self.addCleanup(repo.close)

        columns = [
            row[1]
            for row in repo._connection.execute(
                "PRAGMA table_info(schema_migrations)"
            )
        ]
        self.assertIn("checksum", columns)
        rows = repo._fetchall(
            "SELECT version, checksum FROM schema_migrations ORDER BY version"
        )
        self.assertEqual([int(row["version"]) for row in rows], list(range(1, 9)))
        self.assertEqual({len(row["checksum"]) for row in rows}, {64})
        self.assertEqual(
            [row["checksum"] for row in rows],
            [migration_checksum(MIGRATION_STEPS[n]) for n in range(1, 9)],
        )
        self.assertEqual(SCHEMA_VERSION, 8)

    def test_helper_hashes_the_executed_text_in_order(self):
        first = ("CREATE TABLE a (id INT);", "CREATE TABLE b (id INT);")
        self.assertEqual(
            migration_checksum(first),
            migration_checksum("\n".join(first)),
        )
        self.assertNotEqual(
            migration_checksum(("SELECT 1", "SELECT 2")),
            migration_checksum(("SELECT 2", "SELECT 1")),
        )
        self.assertNotEqual(
            migration_checksum((MIGRATION_STEPS[2][0],)),
            migration_checksum(MIGRATION_STEPS[2]),
        )

    def test_drift_is_loud_but_non_fatal(self):
        SqliteRepository(self.path).close()
        connection = sqlite3.connect(self.path)
        connection.execute(
            "UPDATE schema_migrations SET checksum = ? WHERE version = 1",
            ("0" * 64,),
        )
        connection.commit()
        connection.close()

        errors = io.StringIO()
        with contextlib.redirect_stderr(errors):
            repo = SqliteRepository(self.path)
        self.addCleanup(repo.close)

        lines = errors.getvalue().splitlines()
        self.assertEqual(len(lines), 1, errors.getvalue())
        self.assertEqual(
            lines[0],
            "schema drift: version 1 recorded {} expected {}".format(
                "0" * 64, migration_checksum(MIGRATION_STEPS[1])
            ),
        )
        verdicts = {
            row["version"]: row["checksum"]
            for row in repo.schema_status()["migrations"]
        }
        self.assertEqual(verdicts.pop(1), "drift")
        self.assertEqual(set(verdicts.values()), {"ok"})

        buffer = io.StringIO()
        with mock.patch.dict(
            os.environ,
            {"LARES_DATABASE_URL": "sqlite:///" + self.path},
            clear=False,
        ), contextlib.redirect_stdout(buffer):
            self.assertEqual(cli.main(["db", "check"]), 0)
        report = buffer.getvalue()
        self.assertIn("'schema_version': 8", report)
        self.assertIn("'latest_version': 8", report)
        self.assertIn("'pending_steps': 0", report)
        self.assertIn("'outbox_tables': ['outbox', 'outbox_consumers']", report)
        self.assertIn("'checksum': 'drift'", report)

    def test_legacy_null_rows_are_unverified_and_quiet(self):
        repo = SqliteRepository(self.path)
        repo._connection.execute("UPDATE schema_migrations SET checksum = NULL")
        repo._connection.commit()
        repo.close()

        errors = io.StringIO()
        with contextlib.redirect_stderr(errors):
            repo = SqliteRepository(self.path)
        self.addCleanup(repo.close)

        self.assertEqual(errors.getvalue(), "")
        self.assertEqual(
            [row["checksum"] for row in repo.schema_status()["migrations"]],
            ["unverified"] * 8,
        )

    def test_existing_checksum_column_is_not_re_added(self):
        # A database whose column already exists skips the guarded ALTER; the
        # reopen must not record or report anything, and every row stays ``ok``.
        SqliteRepository(self.path).close()
        errors = io.StringIO()
        with contextlib.redirect_stderr(errors):
            repo = SqliteRepository(self.path)
        self.addCleanup(repo.close)

        self.assertEqual(errors.getvalue(), "")
        columns = [
            row[1]
            for row in repo._connection.execute(
                "PRAGMA table_info(schema_migrations)"
            )
        ]
        self.assertEqual(columns.count("checksum"), 1)
        verdicts = [row["checksum"] for row in repo.schema_status()["migrations"]]
        self.assertEqual(verdicts, ["ok"] * 8)


@unittest.skipUnless(DSN, "set LARES_TEST_POSTGRES_DSN to run Postgres tests")
class PostgresChecksumTests(unittest.TestCase):
    def test_column_exists_and_fresh_rows_are_verified(self):
        from lares.postgres import PostgresRepository

        repo = PostgresRepository(DSN)
        repo.reset()
        self.addCleanup(repo.close)
        verdicts = [row["checksum"] for row in repo.schema_status()["migrations"]]
        self.assertIn("ok", verdicts)
        self.assertNotIn("drift", verdicts)
