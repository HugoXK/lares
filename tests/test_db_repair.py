"""``lares db repair`` (P06f / #8): report safe drift, repair only with --apply."""

import contextlib
import io
import json
import os
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from lares import cli
from lares.migrations import (
    MIGRATION_STEPS,
    POSTGRES_MIGRATION_STEPS,
    apply_schema_repair,
    migration_checksum,
    migration_location,
    schema_repair_plan,
)
from lares.repository import SCHEMA_VERSION, SqliteRepository

PG_DSN = os.getenv("LARES_TEST_POSTGRES_DSN") or os.getenv("LARES_TEST_POSTGRES")

# The head step is whatever the registry ships; these tests only care about
# the newest row, so they read it instead of pinning a number that moves.
HEAD = SCHEMA_VERSION


class RepairCliTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = os.path.join(tmp.name, "lares.db")
        self.env = {"LARES_DATABASE_URL": "sqlite:///" + self.path}
        SqliteRepository(self.path).close()

    def _run(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with patch.dict(os.environ, self.env, clear=False), contextlib.redirect_stdout(
            out
        ), contextlib.redirect_stderr(err):
            code = cli.main(["db", *argv])
        return code, out.getvalue(), err.getvalue()


    def _run_in(self, env, *argv):
        out, err = io.StringIO(), io.StringIO()
        with patch.dict(os.environ, env, clear=False), contextlib.redirect_stdout(
            out
        ), contextlib.redirect_stderr(err):
            code = cli.main(["db", *argv])
        return code, out.getvalue(), err.getvalue()

    def test_a_dry_run_refuses_an_absent_database_and_creates_no_file(self):
        absent = os.path.join(os.path.dirname(self.path), "absent.db")
        env = {"LARES_DATABASE_URL": "sqlite:///" + absent}

        code, out, err = self._run_in(env, "repair", "--json")

        self.assertEqual(code, 1, (out, err))
        self.assertIn("does not exist", err)
        self.assertFalse(os.path.exists(absent), "the dry run created a database")

    def test_an_in_memory_database_is_refused_not_reported_clean(self):
        code, out, err = self._run_in(
            {"LARES_DATABASE_URL": "memory"}, "repair", "--json"
        )

        self.assertEqual(code, 1, (out, err))
        self.assertIn("file-backed", err)

    def test_a_dry_run_does_not_reapply_a_lost_head_row(self):
        self._sql(f"DELETE FROM schema_migrations WHERE version = {HEAD}")

        code, out, err = self._run("repair", "--json")

        self.assertEqual(code, 3, (out, err))
        self.assertEqual(self._versions(), list(range(1, HEAD)))
        report = json.loads(out)
        self.assertEqual([item["version"] for item in report["drift"]], [])
        self.assertEqual([item["version"] for item in report["pending"]], [HEAD])

    def test_a_dry_run_does_not_migrate_an_older_ledger(self):
        self._sql(f"DELETE FROM schema_migrations WHERE version >= {HEAD - 2}")

        code, out, err = self._run("repair", "--json")

        self.assertEqual(code, 3, (out, err))
        self.assertEqual(self._versions(), list(range(1, HEAD - 2)))
        report = json.loads(out)
        self.assertEqual(
            {item["version"] for item in report["pending"]},
            set(range(HEAD - 2, HEAD + 1)),
        )
        self.assertEqual(report["drift"], [])

    def test_apply_repairs_the_middle_row_without_migrating(self):
        self._sql(f"DELETE FROM schema_migrations WHERE version IN (5, {HEAD})")

        code, out, err = self._run("repair", "--apply", "--json")

        self.assertEqual(code, 3, (out, err))
        self.assertIn(5, self._versions())
        self.assertNotIn(HEAD, self._versions(), "the apply path migrated")

    def _sql(self, statement, params=()):
        connection = sqlite3.connect(self.path)
        try:
            rows = connection.execute(statement, params).fetchall()
            connection.commit()
            return rows
        finally:
            connection.close()

    def _versions(self):
        return [int(row[0]) for row in self._sql("SELECT version FROM schema_migrations")]

    def _checksum(self, version):
        rows = self._sql(
            "SELECT checksum FROM schema_migrations WHERE version = ?", (version,)
        )
        return rows[0][0] if rows else None

    def test_dry_run_reports_and_writes_nothing(self):
        self._sql("DELETE FROM schema_migrations WHERE version = 5")

        code, out, err = self._run("repair", "--json")

        self.assertEqual(code, 3, err)
        report = json.loads(out)
        kinds = [(item["version"], item["kind"], item["repairable"]) for item in report["drift"]]
        self.assertIn((5, "missing_row", True), kinds)
        self.assertFalse(report["unrepairable"])
        self.assertNotIn(5, self._versions())

    def test_apply_restores_the_missing_row_and_check_is_clean(self):
        self._sql("DELETE FROM schema_migrations WHERE version = 5")

        code, out, err = self._run("repair", "--apply", "--json")

        self.assertEqual(code, 0, err)
        report = json.loads(out)
        self.assertFalse(report["drift"], report)
        self.assertIn(5, self._versions())
        self.assertEqual(self._checksum(5), migration_checksum(MIGRATION_STEPS[5]))

        code, out, err = self._run("check", "--json")
        self.assertEqual(code, 0, err)
        verdicts = {row["version"]: row["checksum"] for row in json.loads(out)["migrations"]}
        self.assertTrue(all(value == "ok" for value in verdicts.values()), verdicts)

    def test_a_shipped_stale_checksum_is_repairable(self):
        old = "a" * 64
        self._sql(
            "UPDATE schema_migrations SET checksum = ? WHERE version = 3", (old,)
        )
        with patch.dict(
            "lares.migrations.HISTORICAL_CHECKSUMS", {3: (old,)}, clear=False
        ):
            code, out, err = self._run("repair", "--apply", "--json")
        self.assertEqual(code, 0, err)
        self.assertEqual(self._checksum(3), migration_checksum(MIGRATION_STEPS[3]))

    def test_an_unknown_checksum_is_unrepairable_and_untouched(self):
        self._sql(
            "UPDATE schema_migrations SET checksum = ? WHERE version = 4",
            ("f" * 64,),
        )
        code, out, err = self._run("repair", "--apply", "--json")

        self.assertEqual(code, 1, err)
        report = json.loads(out)
        self.assertTrue(report["unrepairable"])
        finding = [item for item in report["drift"] if item["version"] == 4][0]
        self.assertIn("stale_checksum", finding["kind"])
        self.assertIn("migrations.py:", finding["location"])
        self.assertEqual(self._checksum(4), "f" * 64)

    def test_a_version_above_the_registry_is_unrepairable(self):
        self._sql(
            "INSERT INTO schema_migrations (version, applied_at, checksum) "
            "VALUES (99, 0, NULL)"
        )
        code, out, err = self._run("repair", "--json")

        self.assertEqual(code, 1, err)
        finding = [item for item in json.loads(out)["drift"] if item["version"] == 99][0]
        self.assertEqual(finding["kind"], "unknown_version")
        self.assertFalse(finding["repairable"])


class RepairFunctionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = os.path.join(tmp.name, "lares.db")
        self.repo = SqliteRepository(self.path)
        self.addCleanup(self.repo.close)

    def test_location_names_the_file_and_line(self):
        location = migration_location(HEAD)
        self.assertRegex(location, r"lares/migrations\.py:\d+")

    def test_apply_refuses_a_plan_with_unrepairable_drift(self):
        plan = {
            "drift": [
                {
                    "version": 4,
                    "kind": "stale_checksum",
                    "repairable": False,
                    "detail": "x",
                    "location": "lares/migrations.py:1",
                }
            ],
            "unrepairable": True,
        }
        before = self.repo.recorded_migrations()
        with self.assertRaises(RuntimeError):
            apply_schema_repair(self.repo, plan)
        self.assertEqual(self.repo.recorded_migrations(), before)


    def test_a_plan_reports_unrecorded_head_steps_as_pending(self):
        connection = sqlite3.connect(self.path)
        try:
            connection.execute(
                f"DELETE FROM schema_migrations WHERE version = {HEAD}"
            )
            connection.commit()
        finally:
            connection.close()

        plan = schema_repair_plan(self.repo)

        self.assertEqual(plan["drift"], [])
        self.assertEqual([item["version"] for item in plan["pending"]], [HEAD])
        self.assertFalse(plan["unrepairable"])

    def test_apply_leaves_pending_head_steps_for_migrate(self):
        connection = sqlite3.connect(self.path)
        try:
            connection.execute(
                f"DELETE FROM schema_migrations WHERE version = {HEAD}"
            )
            connection.commit()
        finally:
            connection.close()

        try:
            apply_schema_repair(self.repo)
        except RuntimeError:  # pragma: no cover - a pending step is not drift
            self.fail("a pending step must not refuse the repair")

        self.assertNotIn(
            HEAD, [int(row["version"]) for row in self.repo.recorded_migrations()]
        )

    def test_a_clean_database_has_no_drift(self):
        plan = schema_repair_plan(self.repo)
        self.assertEqual(plan["drift"], [])
        self.assertFalse(plan["repairable"])
        self.assertFalse(plan["unrepairable"])


@unittest.skipUnless(PG_DSN, "set LARES_TEST_POSTGRES_DSN to run Postgres tests")
class PostgresRepairContractTests(unittest.TestCase):
    """The same repair contract on the Postgres adapter."""

    def test_missing_row_repair(self):
        from lares.postgres import PostgresRepository

        repository = PostgresRepository(PG_DSN)
        self.addCleanup(repository.close)
        version = 5
        original = repository.recorded_migrations()
        self.assertTrue(original)
        try:
            # Postgres hashes its own SQL text, so the expected digest must come
            # from ``POSTGRES_MIGRATION_STEPS``: with the SQLite ladder the plan
            # reports stale checksums for versions ``db migrate`` had just called
            # ``ok`` (#8).
            plan = schema_repair_plan(repository, POSTGRES_MIGRATION_STEPS)
            self.assertEqual(plan["drift"], [])
            self.assertFalse(plan["unrepairable"])

            repository._execute(
                "DELETE FROM schema_migrations WHERE version = %s", (version,)
            )
            plan = schema_repair_plan(repository, POSTGRES_MIGRATION_STEPS)
            finding = [item for item in plan["drift"] if item["version"] == version][0]
            self.assertEqual(finding["kind"], "missing_row")
            self.assertTrue(finding["repairable"])
            result = apply_schema_repair(
                repository, plan, steps_map=POSTGRES_MIGRATION_STEPS
            )
            self.assertEqual(result["after"]["drift"], [])
        finally:
            repository._execute(
                "DELETE FROM schema_migrations WHERE version = %s", (version,)
            )
            for row in original:
                repository.record_migration_row(
                    row["version"], "", row["checksum"] or "", 0.0
                )


if __name__ == "__main__":
    unittest.main()
