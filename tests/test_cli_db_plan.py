"""``lares db plan`` and ``db check --json`` (#225)."""

import ast
import contextlib
import io
import json
import os
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from lares import cli
from lares.repository import (
    MIGRATION_NAMES,
    SCHEMA_VERSION,
    InMemoryRepository,
    SqliteRepository,
    pending_migration_steps,
)

PG_DSN = os.getenv("LARES_TEST_POSTGRES_DSN") or os.getenv("LARES_TEST_POSTGRES")


def all_pending():
    """Every step on the SQLite ladder, in order, with its label."""

    return [
        {"version": version, "name": MIGRATION_NAMES[version]}
        for version in range(1, SCHEMA_VERSION + 1)
    ]


class DbPlanCliTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = os.path.join(tmp.name, "lares.db")
        self.env = {"LARES_DATABASE_URL": "sqlite:///" + self.path}

    def _run(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with patch.dict(os.environ, self.env, clear=False), contextlib.redirect_stdout(
            out
        ), contextlib.redirect_stderr(err):
            code = cli.main(["db", *argv])
        return code, out.getvalue(), err.getvalue()

    def _migrate(self):
        repository = SqliteRepository(self.path)
        repository.close()

    def _drop_row(self, version):
        connection = sqlite3.connect(self.path)
        try:
            connection.execute(
                "DELETE FROM schema_migrations WHERE version = ?", (version,)
            )
            connection.commit()
        finally:
            connection.close()

    def _recorded_versions(self):
        connection = sqlite3.connect(self.path)
        try:
            return [
                int(row[0])
                for row in connection.execute(
                    "SELECT version FROM schema_migrations ORDER BY version"
                )
            ]
        finally:
            connection.close()

    def test_plan_does_not_create_the_database(self):
        code, out, err = self._run("plan", "--json")

        self.assertEqual(code, 3, err)
        self.assertFalse(os.path.exists(self.path))
        self.assertEqual(json.loads(out), {"current": 0, "pending": all_pending()})

    def test_plan_reports_a_clean_database(self):
        self._migrate()

        code, out, err = self._run("plan", "--json")

        self.assertEqual(code, 0, err)
        self.assertEqual(
            json.loads(out), {"current": SCHEMA_VERSION, "pending": []}
        )
        self.assertEqual(out.count("\n"), 1, "exactly one JSON document")

    def test_plan_exits_3_for_a_gap_and_leaves_it_alone(self):
        self._migrate()
        self._drop_row(5)

        code, out, err = self._run("plan", "--json")

        self.assertEqual(code, 3, err)
        plan = json.loads(out)
        self.assertEqual(plan["current"], SCHEMA_VERSION)
        self.assertEqual(
            plan["pending"], [{"version": 5, "name": MIGRATION_NAMES[5]}]
        )
        # plan read the rows; it did not re-apply the step it found missing.
        self.assertEqual(
            self._recorded_versions(),
            [v for v in range(1, SCHEMA_VERSION + 1) if v != 5],
        )

    def test_plan_on_an_empty_file_reports_every_step(self):
        sqlite3.connect(self.path).close()  # exists, but has no schema table

        code, out, err = self._run("plan", "--json")

        self.assertEqual(code, 3, err)
        self.assertEqual(json.loads(out), {"current": 0, "pending": all_pending()})

    def test_plan_does_not_report_an_unreadable_table_as_empty(self):
        # B1: only "no such table" is an empty database. A locked or damaged
        # table must fail loudly instead of printing a confident upgrade plan.
        self._migrate()

        with patch.object(
            SqliteRepository,
            "_fetchall",
            side_effect=sqlite3.OperationalError("database is locked"),
        ):
            code, out, err = self._run("plan", "--json")

        self.assertEqual(code, 1)
        self.assertEqual(out, "")
        self.assertIn("cannot read the database", err)
        self.assertIn("database is locked", err)
        self.assertNotIn("Traceback", err)

    def test_plan_on_a_directory_is_a_clear_error(self):
        # F7: a path that exists but is not a file used to escape as a bare
        # traceback; it is the same "cannot read" answer, not a plan.
        directory = os.path.join(tempfile.mkdtemp(), "not-a-database")
        self.addCleanup(lambda: os.rmdir(directory))
        os.makedirs(directory)
        self.env = {"LARES_DATABASE_URL": "sqlite:///" + directory}

        code, out, err = self._run("plan", "--json")

        self.assertEqual(code, 1)
        self.assertEqual(out, "")
        self.assertIn("cannot read the database", err)
        self.assertNotIn("Traceback", err)

    def test_plan_human_output(self):
        self._migrate()
        self._drop_row(5)

        code, out, err = self._run("plan")

        self.assertEqual(code, 3, err)
        self.assertIn(f"current {SCHEMA_VERSION}", out)
        self.assertIn(f"  5  {MIGRATION_NAMES[5]}", out)

    def test_plan_human_output_when_nothing_is_pending(self):
        self._migrate()

        code, out, err = self._run("plan")

        self.assertEqual(code, 0, err)
        self.assertEqual(out, f"current {SCHEMA_VERSION}\nnothing pending\n")

    def test_check_human_output_keeps_its_keys(self):
        self._migrate()

        code, out, err = self._run("check")

        self.assertEqual(code, 0, err)
        report = ast.literal_eval(out)
        self.assertEqual(
            sorted(report),
            [
                "database",
                "latest_version",
                "migrations",
                "outbox_tables",
                "pending_steps",
                "schema_version",
                "stats",
            ],
        )
        self.assertEqual(report["schema_version"], SCHEMA_VERSION)

    def test_check_json_is_one_document(self):
        self._migrate()

        code, out, err = self._run("check", "--json")

        self.assertEqual(code, 0, err)
        self.assertEqual(out.count("\n"), 1, "exactly one JSON document")
        report = json.loads(out)
        self.assertEqual(report["schema_version"], SCHEMA_VERSION)
        self.assertEqual(report["pending_steps"], 0)

    def test_migrate_rejects_json(self):
        code, out, err = self._run("migrate", "--json")

        self.assertEqual(code, 2)
        self.assertEqual(out, "")
        self.assertIn("--json", err)
        self.assertFalse(os.path.exists(self.path))


class PendingMigrationAdapterTests(unittest.TestCase):
    def test_pending_is_read_from_the_table_not_arithmetic(self):
        repository = SqliteRepository(":memory:")
        self.addCleanup(repository.close)
        repository._connection.execute(
            "DELETE FROM schema_migrations WHERE version = 5"
        )
        repository._connection.commit()

        self.assertEqual(repository.schema_version(), SCHEMA_VERSION)
        self.assertEqual(
            repository.pending_migrations(),
            [{"version": 5, "name": MIGRATION_NAMES[5]}],
        )

    def test_in_memory_adapter_reports_every_step(self):
        self.assertEqual(InMemoryRepository().pending_migrations(), all_pending())

    def test_sqlite_adapter_without_migrations_matches_in_memory(self):
        repository = SqliteRepository(":memory:", apply_migrations=False)
        self.addCleanup(repository.close)

        self.assertEqual(
            repository.pending_migrations(), InMemoryRepository().pending_migrations()
        )

    def test_names_cover_every_step(self):
        self.assertEqual(
            sorted(MIGRATION_NAMES), list(range(1, SCHEMA_VERSION + 1))
        )
        self.assertEqual(
            pending_migration_steps((), range(1, SCHEMA_VERSION + 1)), all_pending()
        )


@unittest.skipUnless(
    PG_DSN, "set LARES_TEST_POSTGRES_DSN to run Postgres integration tests"
)
class PostgresPlanTests(unittest.TestCase):
    def test_plan_matches_the_adapter_and_writes_nothing(self):
        from lares.postgres import PostgresRepository

        repository = PostgresRepository(PG_DSN)
        try:
            version = repository.schema_version()
            self.assertEqual(repository.pending_migrations(), [])
            self.assertTrue(repository._schema_table_exists())
        finally:
            repository.close()

        self.assertEqual(
            PostgresRepository.migration_plan(PG_DSN),
            {"current": version, "pending": []},
        )


if __name__ == "__main__":
    unittest.main()
