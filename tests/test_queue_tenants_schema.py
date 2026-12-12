"""v17: the per-tenant deficit table exists, and its post-check reads shape."""

import os
import sqlite3
import tempfile
import unittest
import uuid
from pathlib import Path

from lares.migrations import (
    POSTGRES_MIGRATION_STEPS,
    SCHEMA_VERSION,
    STEPS,
    _queue_tenants_exists,
    migration_checksum,
)
from lares.repository import SqliteRepository

DSN = os.getenv("LARES_TEST_POSTGRES_DSN")

SHIPPED_TABLE = (
    "CREATE TABLE queue_tenants (tenant_id TEXT PRIMARY KEY, "
    "deficit REAL NOT NULL DEFAULT 0, updated_at REAL NOT NULL DEFAULT 0)"
)


class QueueTenantSchemaTests(unittest.TestCase):
    def test_step_seventeen_ships_in_both_registries(self):
        step = {s.version: s for s in STEPS}[17]
        self.assertEqual(step.name, "queue tenant deficits")
        self.assertEqual(SCHEMA_VERSION, 26)
        self.assertIn(17, POSTGRES_MIGRATION_STEPS)
        self.assertIn("DOUBLE PRECISION", POSTGRES_MIGRATION_STEPS[17][0])
        self.assertIn("queue_tenants", POSTGRES_MIGRATION_STEPS[17][0])

    def test_fresh_database_has_the_table_and_its_columns(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = SqliteRepository(str(Path(tmp) / "lares.db"))
            self.addCleanup(repo.close)
            self.assertEqual(repo.schema_version(), SCHEMA_VERSION)
            columns = {
                row["name"]
                for row in repo._fetchall("PRAGMA table_info(queue_tenants)")
            }
        self.assertEqual(columns, {"tenant_id", "deficit", "updated_at"})

    def _post_check_refusal(self, ddl):
        conn = sqlite3.connect(":memory:")
        self.addCleanup(conn.close)
        conn.execute(ddl)
        with self.assertRaises(RuntimeError) as caught:
            _queue_tenants_exists(conn)
        return str(caught.exception)

    def test_post_check_refuses_a_table_missing_the_deficit_column(self):
        message = self._post_check_refusal(
            "CREATE TABLE queue_tenants (tenant_id TEXT PRIMARY KEY)"
        )
        self.assertIn("queue_tenants.deficit", message)

    def test_post_check_refuses_a_table_without_a_primary_key(self):
        message = self._post_check_refusal(
            "CREATE TABLE queue_tenants (tenant_id TEXT, "
            "deficit REAL NOT NULL DEFAULT 0, "
            "updated_at REAL NOT NULL DEFAULT 0)"
        )
        self.assertIn("primary key", message)
        self.assertIn("tenant_id", message)

    def test_post_check_refuses_a_text_deficit(self):
        message = self._post_check_refusal(
            "CREATE TABLE queue_tenants (tenant_id TEXT PRIMARY KEY, "
            "deficit TEXT NOT NULL DEFAULT 0, "
            "updated_at REAL NOT NULL DEFAULT 0)"
        )
        self.assertIn("queue_tenants.deficit", message)
        self.assertIn("expected 'REAL'", message)

    def test_post_check_refuses_a_nullable_deficit(self):
        message = self._post_check_refusal(
            "CREATE TABLE queue_tenants (tenant_id TEXT PRIMARY KEY, "
            "deficit REAL DEFAULT 0, updated_at REAL NOT NULL DEFAULT 0)"
        )
        self.assertIn("queue_tenants.deficit must be NOT NULL", message)

    def test_post_check_refuses_a_missing_default(self):
        message = self._post_check_refusal(
            "CREATE TABLE queue_tenants (tenant_id TEXT PRIMARY KEY, "
            "deficit REAL NOT NULL, updated_at REAL NOT NULL DEFAULT 0)"
        )
        self.assertIn("queue_tenants.deficit must default to 0", message)

    def test_post_check_refuses_an_unrelated_extra_column(self):
        message = self._post_check_refusal(
            "CREATE TABLE queue_tenants (tenant_id TEXT PRIMARY KEY, "
            "deficit REAL NOT NULL DEFAULT 0, "
            "updated_at REAL NOT NULL DEFAULT 0, note TEXT)"
        )
        self.assertIn("queue_tenants.note (unexpected column)", message)

    def test_post_check_accepts_the_shipped_table(self):
        conn = sqlite3.connect(":memory:")
        self.addCleanup(conn.close)
        conn.execute(SHIPPED_TABLE)
        _queue_tenants_exists(conn)

    def test_bad_preexisting_table_rolls_back_the_v17_registration(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "lares.db")
            SqliteRepository(path).close()
            connection = sqlite3.connect(path)
            connection.execute("DROP TABLE queue_tenants")
            connection.execute("DELETE FROM schema_migrations WHERE version >= 17")
            connection.execute(
                "CREATE TABLE queue_tenants (tenant_id TEXT PRIMARY KEY, "
                "deficit REAL, updated_at REAL NOT NULL DEFAULT 0)"
            )
            connection.commit()
            connection.close()

            with self.assertRaises(RuntimeError) as caught:
                SqliteRepository(path)
            self.assertIn("queue_tenants.deficit must be NOT NULL", str(caught.exception))

            with sqlite3.connect(path) as connection:
                versions = [
                    row[0]
                    for row in connection.execute(
                        "SELECT version FROM schema_migrations ORDER BY version"
                    )
                ]
        self.assertEqual(versions, list(range(1, 17)))


@unittest.skipUnless(DSN, "set LARES_TEST_POSTGRES_DSN to run Postgres tests")
class PostgresQueueTenantSchemaTests(unittest.TestCase):
    def _fresh_database(self):
        """A brand-new database, so a seeded one cannot hide the bad table."""

        from psycopg import connect
        from psycopg.conninfo import conninfo_to_dict, make_conninfo

        params = conninfo_to_dict(DSN)
        params["dbname"] = "lares_qt_" + uuid.uuid4().hex[:12]
        with connect(DSN, autocommit=True) as admin:
            admin.execute(f"CREATE DATABASE {params['dbname']}")
        self.addCleanup(self._drop_database, params["dbname"])
        return make_conninfo(**params)

    @staticmethod
    def _drop_database(name):
        from psycopg import connect

        with connect(DSN, autocommit=True) as admin:
            admin.execute(f"DROP DATABASE IF EXISTS {name} WITH (FORCE)")

    def _migrated_database(self):
        from lares.postgres import PostgresRepository

        dsn = self._fresh_database()
        repository = PostgresRepository(dsn)
        repository.close()
        return dsn

    def _replace_queue_tenants(self, dsn, ddl):
        from psycopg import connect

        with connect(dsn, autocommit=True) as admin:
            admin.execute("DROP TABLE queue_tenants")
            admin.execute("DELETE FROM schema_migrations WHERE version >= 17")
            admin.execute(ddl)

    def test_bad_table_is_refused_and_not_recorded_until_repaired(self):
        from psycopg import connect

        from lares.postgres import PostgresRepository

        dsn = self._migrated_database()
        self._replace_queue_tenants(
            dsn, "CREATE TABLE queue_tenants (tenant_id text primary key)"
        )

        # Both opens must fail. The first one proves the shape is refused; the
        # second proves the refusal did not leave a durable version 17 row that
        # would make the next open skip the check and report the table as ok.
        for attempt in (1, 2):
            with self.subTest(attempt=attempt):
                with self.assertRaises(RuntimeError) as caught:
                    PostgresRepository(dsn)
                self.assertIn("queue_tenants.deficit", str(caught.exception))

        with connect(dsn, autocommit=True) as check:
            version = check.execute(
                "SELECT MAX(version) FROM schema_migrations"
            ).fetchone()[0]
            self.assertEqual(version, 16)

        with connect(dsn, autocommit=True) as repair:
            repair.execute("DROP TABLE queue_tenants")
            repair.execute(POSTGRES_MIGRATION_STEPS[17][0])

        repository = PostgresRepository(dsn)
        self.addCleanup(repository.close)
        self.assertEqual(repository.schema_version(), SCHEMA_VERSION)
        self.assertEqual(
            {
                row["checksum"]
                for row in repository.schema_status()["migrations"]
            },
            {"ok"},
        )
        recorded = {
            row["version"]: row for row in repository.recorded_migrations()
        }
        self.assertEqual(
            recorded[17],
            {
                "version": 17,
                "checksum": migration_checksum(POSTGRES_MIGRATION_STEPS[17]),
            },
        )

    def test_post_check_refuses_a_text_deficit_on_postgres(self):
        from lares.postgres import PostgresRepository

        dsn = self._migrated_database()
        self._replace_queue_tenants(
            dsn,
            "CREATE TABLE queue_tenants (tenant_id text primary key, "
            "deficit text NOT NULL DEFAULT '0', "
            "updated_at double precision NOT NULL DEFAULT 0)",
        )

        with self.assertRaises(RuntimeError) as caught:
            PostgresRepository(dsn)
        message = str(caught.exception)
        self.assertIn("queue_tenants.deficit", message)
        self.assertIn("'double precision'", message)


if __name__ == "__main__":
    unittest.main()
