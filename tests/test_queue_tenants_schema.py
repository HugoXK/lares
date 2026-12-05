"""v17: the per-tenant deficit table exists, and its post-check reads shape."""

import sqlite3
import tempfile
import unittest
from pathlib import Path

from lares.migrations import (
    POSTGRES_MIGRATION_STEPS,
    SCHEMA_VERSION,
    STEPS,
    _queue_tenants_exists,
)
from lares.repository import SqliteRepository


class QueueTenantSchemaTests(unittest.TestCase):
    def test_step_seventeen_ships_in_both_registries(self):
        step = {s.version: s for s in STEPS}[17]
        self.assertEqual(step.name, "queue tenant deficits")
        self.assertEqual(SCHEMA_VERSION, 17)
        self.assertIn(17, POSTGRES_MIGRATION_STEPS)
        self.assertIn("DOUBLE PRECISION", POSTGRES_MIGRATION_STEPS[17][0])
        self.assertIn("queue_tenants", POSTGRES_MIGRATION_STEPS[17][0])

    def test_fresh_database_has_the_table_and_its_columns(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = SqliteRepository(str(Path(tmp) / "lares.db"))
            self.addCleanup(repo.close)
            self.assertEqual(repo.schema_version(), 17)
            columns = {
                row["name"]
                for row in repo._fetchall("PRAGMA table_info(queue_tenants)")
            }
        self.assertEqual(columns, {"tenant_id", "deficit", "updated_at"})

    def test_post_check_refuses_a_table_missing_the_deficit_column(self):
        conn = sqlite3.connect(":memory:")
        self.addCleanup(conn.close)
        conn.execute("CREATE TABLE queue_tenants (tenant_id TEXT PRIMARY KEY)")
        with self.assertRaises(RuntimeError) as caught:
            _queue_tenants_exists(conn)
        self.assertIn("queue_tenants.deficit", str(caught.exception))

    def test_post_check_accepts_the_shipped_table(self):
        conn = sqlite3.connect(":memory:")
        self.addCleanup(conn.close)
        conn.execute(
            "CREATE TABLE queue_tenants (tenant_id TEXT PRIMARY KEY, "
            "deficit REAL NOT NULL DEFAULT 0, updated_at REAL NOT NULL DEFAULT 0)"
        )
        _queue_tenants_exists(conn)


if __name__ == "__main__":
    unittest.main()
