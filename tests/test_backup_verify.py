"""Restore verification for SQLite snapshots (#64, third slice).

Every test here takes a real snapshot and then damages something about it or
about the database it would be restored into. The verifier is only trusted if
it names the table that broke, so the assertions look at the report, not just
at a boolean.
"""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
import tempfile
import unittest
import uuid
from unittest import mock

from lares.backup import (
    MANIFEST_NAME,
    BackupError,
    snapshot,
    verify,
)
from lares.repository import SCHEMA_VERSION, SqliteRepository

PG_DSN = os.getenv("LARES_TEST_POSTGRES_DSN") or os.getenv("LARES_TEST_POSTGRES")
PG_TOOLS = ("pg_dump", "psql", "pg_restore")
PG_READY = bool(PG_DSN) and all(shutil.which(tool) for tool in PG_TOOLS)


class BackupVerifyTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = tmp.name
        self.database = os.path.join(self.root, "lares.db")
        self.out = os.path.join(self.root, "snapshot")
        SqliteRepository(self.database).close()
        self._seed()

    def _seed(self, messages: int = 6) -> None:
        connection = sqlite3.connect(self.database)
        try:
            connection.execute(
                "INSERT INTO characters (id, name, card, created_at) "
                "VALUES (?, ?, ?, ?)",
                ("char-1", "Aurelia", "{}", 100.0),
            )
            connection.execute(
                "INSERT INTO conversations "
                "(id, character_id, user_id, branch_id, parent_id, turn, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                ("conv-1", "char-1", "user-1", "main", None, 0, 100.0),
            )
            connection.executemany(
                "INSERT INTO messages "
                "(id, conversation_id, role, text, turn, engine, created_at, meta) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    (
                        f"msg-{index:04d}",
                        "conv-1",
                        "user",
                        f"hello {index}",
                        index,
                        None,
                        100.0 + index,
                        "{}",
                    )
                    for index in range(messages)
                ],
            )
            connection.commit()
        finally:
            connection.close()

    def _take(self):
        return snapshot("sqlite:///" + self.database, self.out, now=1234.5)

    def _snapshot_db(self) -> str:
        # The blob is content-addressed, so the only authority on its name is
        # the manifest: a test that guessed ``snapshot.db`` would be testing a
        # layout this build does not write.
        default = os.path.join(self.out, MANIFEST_NAME)
        if not os.path.isfile(default):
            raise AssertionError(f"no snapshot manifest at {default}")
        with open(default, encoding="utf-8") as handle:
            manifest = json.load(handle)
        return os.path.join(self.out, manifest["data_file"])

    def _edit_copy(self, sql: str, parameters=()) -> None:
        connection = sqlite3.connect(self._snapshot_db())
        try:
            connection.execute(sql, parameters)
            connection.commit()
        finally:
            connection.close()

    def _snapshot_manifest(self):
        with open(os.path.join(self.out, MANIFEST_NAME), encoding="utf-8") as handle:
            return json.load(handle)

    def _rewrite_manifest(self, **changes) -> None:
        path = os.path.join(self.out, MANIFEST_NAME)
        with open(path, encoding="utf-8") as handle:
            manifest = json.load(handle)
        manifest.pop("manifest_hash", None)
        manifest.update(changes)
        from lares.backup import _manifest_hash

        manifest["manifest_hash"] = _manifest_hash(manifest)
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(manifest, handle, indent=2, sort_keys=True)

    def test_good_snapshot_passes_and_reports_rows(self):
        manifest = self._take()

        report = verify(self.out)

        self.assertTrue(report["ok"])
        self.assertEqual(report["kind"], "sqlite")
        self.assertEqual(report["schema_version"], SCHEMA_VERSION)
        self.assertEqual(report["mismatches"], [])
        self.assertEqual(report["tables_compared"], len(manifest["row_counts"]))
        self.assertEqual(report["rows_compared"], sum(manifest["row_counts"].values()))
        self.assertGreaterEqual(report["elapsed_seconds"], 0.0)
        # The restore happens into a scratch copy, so the snapshot stays put.
        self.assertTrue(os.path.isfile(self._snapshot_db()))

    def test_an_edited_text_column_names_the_table(self):
        self._take()
        self._edit_copy("UPDATE messages SET text = 'tampered' WHERE id = 'msg-0001'")

        with self.assertRaises(BackupError) as caught:
            verify(self.out)

        error = caught.exception
        self.assertIn("messages", str(error))
        fields = {(item["kind"], item.get("table"), item["field"]) for item in error.mismatches}
        self.assertIn(("table", "messages", "table_hash"), fields)
        self.assertIn(("data_file", None, "data_sha256"), fields)
        self.assertEqual(error.result["ok"], False)

    def test_a_truncated_table_names_the_table_and_both_counts(self):
        self._take()
        self._edit_copy("DELETE FROM messages WHERE id IN ('msg-0004', 'msg-0005')")

        with self.assertRaises(BackupError) as caught:
            verify(self.out)

        mismatches = caught.exception.mismatches
        counts = [item for item in mismatches if item["field"] == "row_count"]
        self.assertEqual(len(counts), 1)
        self.assertEqual(counts[0]["table"], "messages")
        self.assertEqual(counts[0]["expected"], 6)
        self.assertEqual(counts[0]["actual"], 4)
        self.assertIn("messages", str(caught.exception))

    def test_a_hand_edited_manifest_is_refused_before_the_data(self):
        self._take()
        path = os.path.join(self.out, MANIFEST_NAME)
        with open(path, encoding="utf-8") as handle:
            manifest = json.load(handle)
        manifest["created_at"] = 999.0
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(manifest, handle, indent=2, sort_keys=True)

        with self.assertRaises(BackupError) as caught:
            verify(self.out)

        self.assertIn("manifest", str(caught.exception))
        self.assertEqual(caught.exception.mismatches[0]["field"], "manifest_hash")

    def test_a_manifest_claiming_the_wrong_schema_version_fails(self):
        self._take()
        self._rewrite_manifest(schema_version=SCHEMA_VERSION - 3)

        with self.assertRaises(BackupError) as caught:
            verify(self.out)

        mismatch = caught.exception.mismatches[0]
        self.assertEqual(mismatch["kind"], "schema")
        self.assertEqual(mismatch["expected"], SCHEMA_VERSION - 3)
        self.assertEqual(mismatch["actual"], SCHEMA_VERSION)
        self.assertIn("schema", str(caught.exception))

    def test_a_target_at_another_schema_version_is_refused(self):
        self._take()
        target = os.path.join(self.root, "target.db")
        SqliteRepository(target).close()
        connection = sqlite3.connect(target)
        try:
            connection.execute("DELETE FROM schema_migrations WHERE version > ?", (7,))
            connection.commit()
        finally:
            connection.close()

        with self.assertRaises(BackupError) as caught:
            verify(self.out, target=target)

        mismatch = caught.exception.mismatches[0]
        self.assertEqual(mismatch["kind"], "target")
        self.assertEqual(mismatch["expected"], SCHEMA_VERSION)
        self.assertEqual(mismatch["actual"], 7)
        self.assertIn("target", str(caught.exception))

    def test_a_target_at_the_same_schema_version_passes(self):
        self._take()
        target = os.path.join(self.root, "target.db")
        SqliteRepository(target).close()

        report = verify(self.out, target=target)

        self.assertTrue(report["ok"])
        self.assertEqual(report["target"], os.path.abspath(target))

    def test_a_missing_or_unreadable_snapshot_is_a_clear_error(self):
        with self.assertRaises(BackupError) as absent:
            verify(self.out)
        self.assertIn("manifest", str(absent.exception))

        self._take()
        with open(self._snapshot_db(), "wb") as handle:
            handle.write(b"not a database")

        with self.assertRaises(BackupError) as broken:
            verify(self.out)
        self.assertIn("SQLite", str(broken.exception))

    def test_a_report_names_a_postgres_target_without_its_password(self):
        # The report is printed by the CLI and pasted into drills; a DSN target
        # must therefore never carry its password, and must not be run through
        # ``abspath`` into a path-shaped string either.
        from lares import backup

        dsn = "postgresql://user:supersecret@db.example:5432/lares?sslmode=require"
        label = backup._target_label(dsn)

        self.assertEqual(
            label, "postgresql://user:***@db.example:5432/lares?sslmode=require"
        )
        self.assertNotIn("supersecret", label)
        # A file target keeps being an absolute path: an operator needs it.
        self.assertEqual(
            backup._target_label("relative/target.db"),
            os.path.abspath("relative/target.db"),
        )

    def test_a_directory_from_an_older_build_still_verifies(self):
        # The blob is content-addressed in the current layout, but a directory
        # written before that upgrade holds ``snapshot.db``. The reader must
        # follow ``data_file`` rather than assume a name, or the upgrade would
        # orphan every snapshot an operator already has.
        self._take()
        legacy = os.path.join(self.out, "snapshot.db")
        os.replace(self._snapshot_db(), legacy)
        self._rewrite_manifest(data_file="snapshot.db")

        report = verify(self.out)

        self.assertTrue(report["ok"], report["mismatches"])
        self.assertEqual(report["data_sha256"], self._snapshot_manifest()["data_sha256"])

    def test_verify_leaves_no_scratch_copy_behind(self):
        self._take()
        before = set(os.listdir(tempfile.gettempdir()))

        verify(self.out)

        created = {
            name
            for name in set(os.listdir(tempfile.gettempdir())) - before
            if name.startswith("lares-verify-")
        }
        self.assertEqual(created, set())

    def _cli(self, argv):
        import contextlib
        import io
        import json as jsonlib

        from lares import cli

        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli.main(argv)
        return code, out.getvalue(), err.getvalue(), jsonlib

    def test_cli_verify_prints_the_report_as_json(self):
        self._take()

        code, out, err, jsonlib = self._cli(
            ["backup", "verify", "--snapshot", self.out, "--json"]
        )

        self.assertEqual(code, 0, err)
        payload = jsonlib.loads(out)
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["mismatches"], [])
        self.assertGreater(payload["rows_compared"], 0)

    def test_cli_verify_exits_one_and_names_the_table(self):
        self._take()
        self._edit_copy("DELETE FROM messages WHERE id = 'msg-0000'")

        code, _out, err, _json = self._cli(
            ["backup", "verify", "--snapshot", self.out]
        )

        self.assertEqual(code, 1)
        self.assertIn("messages", err)
        self.assertIn("row_count", err)

    def test_cli_verify_human_output_records_rows_and_time(self):
        self._take()

        code, out, err, _json = self._cli(["backup", "verify", "--snapshot", self.out])

        self.assertEqual(code, 0, err)
        self.assertIn("rows_compared", out)
        self.assertIn("elapsed_seconds", out)

    def test_cli_verify_refuses_a_non_sqlite_target_without_a_traceback(self):
        self._take()
        target = os.path.join(self.root, "not-a-database")
        with open(target, "w", encoding="utf-8") as handle:
            handle.write("this is not sqlite")

        code, out, err, _json = self._cli(
            [
                "backup",
                "verify",
                "--snapshot",
                self.out,
                "--target",
                target,
            ]
        )

        self.assertEqual(code, 1)
        self.assertEqual(out, "")
        self.assertIn("backup failed", err)
        self.assertIn("SQLite", err)
        self.assertNotIn("Traceback", err)

    def test_cli_verify_json_reports_mismatches_on_the_error_path(self):
        self._take()
        self._edit_copy("DELETE FROM messages WHERE id = 'msg-0000'")

        code, out, err, jsonlib = self._cli(
            ["backup", "verify", "--snapshot", self.out, "--json"]
        )

        self.assertEqual(code, 1)
        self.assertEqual(err, "")
        payload = jsonlib.loads(out)
        self.assertFalse(payload["ok"])
        self.assertTrue(payload["mismatches"])
        self.assertIn("messages", out)

    def test_cli_verify_json_reports_a_structural_error(self):
        self._take()
        target = os.path.join(self.root, "not-a-database")
        with open(target, "w", encoding="utf-8") as handle:
            handle.write("this is not sqlite")

        code, out, err, jsonlib = self._cli(
            [
                "backup",
                "verify",
                "--snapshot",
                self.out,
                "--target",
                target,
                "--json",
            ]
        )

        self.assertEqual(code, 1)
        self.assertEqual(err, "")
        payload = jsonlib.loads(out)
        self.assertFalse(payload["ok"])
        self.assertIn("not a readable SQLite database", payload["error"])
        self.assertEqual(payload["mismatches"], [])




@unittest.skipUnless(
    PG_READY,
    "set LARES_TEST_POSTGRES_DSN and install pg_dump/psql/pg_restore to run "
    "the Postgres verify test",
)
class PostgresVerifyTests(unittest.TestCase):
    """Prove the Postgres arm restores the dump and compares what it restored.

    The test uses only the PostgreSQL client tools, like the backup module
    itself. It needs a server where the DSN's role may create and drop a
    scratch database.
    """

    @classmethod
    def setUpClass(cls):
        try:
            from lares.backup import _pg_scalar

            _pg_scalar(PG_DSN, "SELECT 1")
        except Exception as exc:  # noqa: BLE001 - a missing server is a skip
            raise unittest.SkipTest(f"PostgreSQL test server is unreachable: {exc}")

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = tmp.name
        self.out = os.path.join(self.root, "pg-snapshot")
        from lares.backup import _pg_execute

        _pg_execute(
            PG_DSN,
            "TRUNCATE characters, conversations, messages CASCADE",
            "reset",
        )
        _pg_execute(
            PG_DSN,
            "INSERT INTO characters (id, name, card, created_at) "
            "VALUES ('char-1', 'Aurelia', '{}', 100.0)",
            "seed character",
        )
        _pg_execute(
            PG_DSN,
            "INSERT INTO conversations "
            "(id, character_id, user_id, branch_id, parent_id, turn, created_at) "
            "VALUES ('conv-1', 'char-1', 'user-1', 'main', NULL, 0, 100.0)",
            "seed conversation",
        )
        _pg_execute(
            PG_DSN,
            "INSERT INTO messages "
            "(id, conversation_id, role, text, turn, engine, created_at, meta) "
            "VALUES ('msg-0000', 'conv-1', 'user', 'hello 0', 0, NULL, 100.0, '{}'), "
            "('msg-0001', 'conv-1', 'user', 'hello 1', 1, NULL, 101.0, '{}')",
            "seed messages",
        )

    def _take(self):
        return snapshot(PG_DSN, self.out, now=1234.5)

    def _rewrite_manifest(self, **changes):
        path = os.path.join(self.out, MANIFEST_NAME)
        with open(path, encoding="utf-8") as handle:
            manifest = json.load(handle)
        manifest.pop("manifest_hash", None)
        manifest.update(changes)
        from lares.backup import _manifest_hash

        manifest["manifest_hash"] = _manifest_hash(manifest)
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(manifest, handle, indent=2, sort_keys=True)

    def _scratch_databases(self):
        from lares.backup import _pg_rows

        return {
            row[0]
            for row in _pg_rows(
                PG_DSN,
                "SELECT datname FROM pg_database "
                "WHERE datname LIKE 'lares_backup_%'",
            )
        }

    def _fresh_database(self) -> str:
        from lares.backup import (
            _pg_create_database,
            _pg_drop_database,
            _pg_with_database,
        )

        name = "lares_verify_" + uuid.uuid4().hex[:8]
        _pg_create_database(PG_DSN, name)
        self.addCleanup(_pg_drop_database, PG_DSN, name)
        return _pg_with_database(PG_DSN, name)

    def test_a_good_snapshot_restores_and_compares_every_row(self):
        manifest = self._take()
        before = self._scratch_databases()

        report = verify(self.out, target=PG_DSN)

        self.assertTrue(report["ok"], report["mismatches"])
        self.assertEqual(report["kind"], "postgres")
        self.assertTrue(report["restored"])
        self.assertEqual(report["mismatches"], [])
        self.assertEqual(report["tables_compared"], len(manifest["row_counts"]))
        self.assertEqual(report["rows_compared"], sum(manifest["row_counts"].values()))
        self.assertGreater(report["rows_compared"], 0)
        self.assertEqual(
            self._scratch_databases() - before,
            set(),
            "the scratch database leaked",
        )

    def test_a_postgres_target_at_the_same_schema_version_passes(self):
        from lares.backup import _redact_source

        self._take()

        report = verify(self.out, target=PG_DSN)

        self.assertTrue(report["ok"], report["mismatches"])
        self.assertEqual(report["target"], _redact_source(PG_DSN))
        self.assertNotIn(":lares@", json.dumps(report))

    def test_a_postgres_target_at_another_schema_version_is_refused(self):
        manifest = self._take()
        target = self._fresh_database()

        with self.assertRaises(BackupError) as caught:
            verify(self.out, target=target)

        mismatch = caught.exception.mismatches[0]
        self.assertEqual(mismatch["kind"], "target")
        self.assertEqual(mismatch["expected"], manifest["schema_version"])
        self.assertEqual(mismatch["actual"], 0)
        self.assertNotIn(":lares@", mismatch["target"])

    def test_a_manifest_claiming_more_rows_fails(self):
        manifest = self._take()
        counts = dict(manifest["row_counts"])
        counts["messages"] = counts["messages"] + 5
        self._rewrite_manifest(row_counts=counts)

        with self.assertRaises(BackupError) as caught:
            verify(self.out, target=PG_DSN)

        row_counts = [
            item for item in caught.exception.mismatches if item["field"] == "row_count"
        ]
        self.assertTrue(row_counts)
        self.assertEqual(row_counts[0]["table"], "messages")
        self.assertEqual(row_counts[0]["expected"], counts["messages"])
        self.assertEqual(row_counts[0]["actual"], manifest["row_counts"]["messages"])
        self.assertFalse(caught.exception.result["ok"])

    def test_a_manifest_claiming_a_wrong_table_hash_fails(self):
        manifest = self._take()
        hashes = dict(manifest["table_hashes"])
        hashes["messages"] = "deadbeef"
        self._rewrite_manifest(table_hashes=hashes)

        with self.assertRaises(BackupError) as caught:
            verify(self.out, target=PG_DSN)

        fields = {
            (item.get("table"), item["field"]) for item in caught.exception.mismatches
        }
        self.assertIn(("messages", "table_hash"), fields)

    def test_a_manifest_claiming_the_wrong_schema_version_fails(self):
        manifest = self._take()
        # Point --target at an empty database at schema 0 so the target guard
        # passes, while the restored dump still reports the real schema. This
        # exercises the schema comparison itself, not the target guard.
        self._rewrite_manifest(schema_version=0)
        target = self._fresh_database()

        with self.assertRaises(BackupError) as caught:
            verify(self.out, target=target)

        schema = [
            item for item in caught.exception.mismatches if item["kind"] == "schema"
        ]
        self.assertTrue(schema)
        self.assertEqual(schema[0]["expected"], 0)
        self.assertEqual(schema[0]["actual"], manifest["schema_version"])

    def test_a_missing_pg_restore_fails_closed(self):
        self._take()
        real_which = shutil.which
        with mock.patch(
            "lares.backup.shutil.which",
            side_effect=lambda name: None if name == "pg_restore" else real_which(name),
        ):
            with self.assertRaises(BackupError) as caught:
                verify(self.out, target=PG_DSN)

        report = caught.exception.result
        self.assertFalse(report["ok"])
        self.assertFalse(report["restored"])
        self.assertTrue(any(item["kind"] == "restore" for item in report["mismatches"]))
        self.assertIn("pg_restore", str(caught.exception))

    def test_without_a_target_the_dump_is_not_called_verified(self):
        self._take()

        with self.assertRaises(BackupError) as caught:
            verify(self.out)

        report = caught.exception.result
        self.assertFalse(report["ok"])
        self.assertFalse(report["restored"])
        self.assertEqual(report["rows_compared"], 0)
        self.assertTrue(
            any(item["field"] == "postgres_restore" for item in report["mismatches"])
        )

    def test_a_failed_restore_still_drops_the_scratch_database(self):
        self._take()
        data_path = os.path.join(self.out, "snapshot.dump")
        with open(data_path, "wb") as handle:
            handle.write(b"not a postgres custom dump")
        before = self._scratch_databases()

        with self.assertRaises(BackupError) as caught:
            verify(self.out, target=PG_DSN)

        self.assertTrue(any(item["kind"] == "restore" for item in caught.exception.mismatches))
        self.assertEqual(
            self._scratch_databases() - before,
            set(),
            "the scratch database leaked after a failed restore",
        )


if __name__ == "__main__":
    unittest.main()
