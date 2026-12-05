"""Backup, verify, and DR-drill behaviour (#64).

These tests do not mock the database. The interesting failure is a snapshot
taken while a second connection is writing, so the first test starts a real
writer thread and lets the SQLite online-backup API do its job. The verifier is
then pointed at the copy and has to prove the copy is internally consistent;
a file-copy implementation fails that test, which is the point.
"""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
import subprocess
import tempfile
import threading
import time
import unittest
from unittest import mock

from lares.backup import (
    MANIFEST_NAME,
    SQLITE_DATA_NAME,
    BackupError,
    drill,
    snapshot,
    verify,
)
from lares.repository import SCHEMA_VERSION, SqliteRepository

PG_DSN = os.getenv("LARES_TEST_POSTGRES_DSN") or os.getenv("LARES_TEST_POSTGRES")
PG_TOOLS = ("pg_dump", "psql", "createdb", "dropdb", "pg_restore")
PG_READY = bool(PG_DSN) and all(shutil.which(tool) for tool in PG_TOOLS)


class BackupTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = tmp.name
        self.database = os.path.join(self.root, "lares.db")
        self.out = os.path.join(self.root, "snapshot")
        SqliteRepository(self.database).close()

    def _seed(self, messages: int = 5, padding: int = 0) -> None:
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
                        f"hello {index} " + ("x" * padding),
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

    def _take(self, **kwargs):
        return snapshot("sqlite:///" + self.database, self.out, **kwargs)

    def _snapshot_db(self) -> str:
        return os.path.join(self.out, SQLITE_DATA_NAME)

    def test_snapshot_records_schema_counts_and_a_manifest_hash(self):
        self._seed(messages=7)

        manifest = self._take(now=1234.5)

        self.assertEqual(manifest["format"], 1)
        self.assertEqual(manifest["kind"], "sqlite")
        self.assertEqual(manifest["created_at"], 1234.5)
        self.assertEqual(manifest["schema_version"], SCHEMA_VERSION)
        self.assertEqual(manifest["row_counts"]["characters"], 1)
        self.assertEqual(manifest["row_counts"]["conversations"], 1)
        self.assertEqual(manifest["row_counts"]["messages"], 7)
        self.assertRegex(manifest["content_hash"], r"^[0-9a-f]{64}$")
        self.assertRegex(manifest["manifest_hash"], r"^[0-9a-f]{64}$")
        self.assertEqual(manifest["data_file"], SQLITE_DATA_NAME)
        self.assertTrue(os.path.isfile(self._snapshot_db()))
        with open(os.path.join(self.out, MANIFEST_NAME), encoding="utf-8") as handle:
            self.assertEqual(json.load(handle), manifest)

    def test_snapshot_from_a_second_writer_is_consistent(self):
        self._seed(messages=800, padding=200)
        first_insert = threading.Event()
        stop = threading.Event()
        failures = []
        inserted = []

        def writer():
            connection = sqlite3.connect(self.database, timeout=10.0)
            connection.execute("PRAGMA busy_timeout=10000")
            try:
                index = 0
                while not stop.is_set():
                    connection.execute(
                        "INSERT INTO messages "
                        "(id, conversation_id, role, text, turn, engine, "
                        "created_at, meta) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                        (
                            f"writer-{index:04d}",
                            "conv-1",
                            "user",
                            f"concurrent {index} " + ("y" * 200),
                            index,
                            None,
                            200.0 + index,
                            "{}",
                        ),
                    )
                    connection.commit()
                    inserted.append(index)
                    first_insert.set()
                    index += 1
                    time.sleep(0.002)
            except Exception as exc:  # noqa: BLE001 - reported in the test
                failures.append(exc)
            finally:
                connection.close()

        thread = threading.Thread(target=writer, daemon=True)
        thread.start()
        try:
            self.assertTrue(first_insert.wait(5.0), "writer never inserted a row")
            manifest = self._take(now=99.0)
        finally:
            stop.set()
            thread.join(5.0)

        self.assertFalse(thread.is_alive(), "writer thread did not stop")
        self.assertEqual(failures, [])
        self.assertGreater(len(inserted), 0)

        connection = sqlite3.connect(self._snapshot_db())
        try:
            self.assertEqual(
                connection.execute("PRAGMA integrity_check").fetchone()[0], "ok"
            )
            self.assertEqual(
                connection.execute("SELECT COUNT(*) FROM messages").fetchone()[0],
                manifest["row_counts"]["messages"],
            )
            texts = [row[0] for row in connection.execute("SELECT text FROM messages")]
        finally:
            connection.close()
        self.assertTrue(all("hello " in text or "concurrent " in text for text in texts))

        result = verify(self.out)
        self.assertTrue(result["ok"])
        self.assertEqual(result["mismatches"], [])
        self.assertEqual(
            result["rows_compared"], sum(manifest["row_counts"].values())
        )
        self.assertEqual(result["schema_version"], SCHEMA_VERSION)
        self.assertTrue(result["db_check"]["ok"])
        self.assertGreater(result["restore_elapsed_seconds"], 0.0)

        live = sqlite3.connect(self.database)
        try:
            live_count = live.execute("SELECT COUNT(*) FROM messages").fetchone()[0]
        finally:
            live.close()
        self.assertGreaterEqual(live_count, manifest["row_counts"]["messages"])

    def test_verify_names_a_table_whose_text_column_was_edited(self):
        self._seed(messages=5)
        manifest = self._take()
        connection = sqlite3.connect(self._snapshot_db())
        try:
            connection.execute(
                "UPDATE messages SET text = ? WHERE id = ?",
                ("tampered", "msg-0002"),
            )
            connection.commit()
        finally:
            connection.close()

        with self.assertRaises(BackupError) as caught:
            verify(self.out)

        message = str(caught.exception)
        self.assertIn("messages", message)
        self.assertIn("content hash differs", message)
        self.assertIn("5 rows", message)
        self.assertFalse(caught.exception.result["ok"])
        self.assertEqual(caught.exception.result["manifest_hash"], manifest["manifest_hash"])

    def test_verify_fails_a_truncated_snapshot_with_the_row_counts(self):
        self._seed(messages=5)
        self._take()
        connection = sqlite3.connect(self._snapshot_db())
        try:
            connection.execute("DELETE FROM messages WHERE id = ?", ("msg-0001",))
            connection.commit()
        finally:
            connection.close()

        with self.assertRaises(BackupError) as caught:
            verify(self.out)

        message = str(caught.exception)
        self.assertIn("table 'messages' row count differs", message)
        self.assertIn("manifest 5", message)
        self.assertIn("restored 4", message)
        self.assertTrue(
            any(
                item.get("kind") == "row_count" and item.get("table") == "messages"
                for item in caught.exception.mismatches
            )
        )

    def test_a_schema_version_mismatch_fails_clearly(self):
        self._seed()
        self._take()
        connection = sqlite3.connect(self._snapshot_db())
        try:
            head = connection.execute(
                "SELECT MAX(version) FROM schema_migrations"
            ).fetchone()[0]
            connection.execute(
                "UPDATE schema_migrations SET version = ? WHERE version = ?",
                (head + 1, head),
            )
            connection.commit()
        finally:
            connection.close()

        with self.assertRaises(BackupError) as caught:
            verify(self.out)

        message = str(caught.exception)
        self.assertIn("schema version mismatch", message)
        self.assertIn(f"manifest records {SCHEMA_VERSION}", message)
        self.assertIn(f"restored target has {SCHEMA_VERSION + 1}", message)

    def test_a_hand_edited_manifest_is_not_trusted(self):
        self._seed()
        self._take()
        path = os.path.join(self.out, MANIFEST_NAME)
        with open(path, encoding="utf-8") as handle:
            manifest = json.load(handle)
        manifest["row_counts"]["messages"] += 100
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(manifest, handle)

        with self.assertRaises(BackupError) as caught:
            verify(self.out)

        self.assertIn("manifest hash mismatch", str(caught.exception))

    def test_drill_writes_real_timings_and_the_without_keys_result(self):
        self._seed(messages=9)
        manifest = self._take(now=555.0)
        report_path = os.path.join(self.root, "reports", "drill.json")

        with mock.patch.dict(
            os.environ,
            {"LARES_AUTH_SECRET": "drill-secret", "LARES_TOKEN": "drill-token"},
            clear=False,
        ):
            report = drill(self.out, report_path)
            self.assertEqual(os.environ["LARES_AUTH_SECRET"], "drill-secret")
            self.assertEqual(os.environ["LARES_TOKEN"], "drill-token")

        self.assertTrue(report["ok"])
        self.assertGreater(report["restore_elapsed_seconds"], 0.0)
        self.assertGreater(report["verify_elapsed_seconds"], 0.0)
        self.assertGreater(report["total_elapsed_seconds"], 0.0)
        self.assertEqual(
            report["rows_compared"], sum(manifest["row_counts"].values())
        )
        self.assertEqual(report["tables_compared"], len(manifest["row_counts"]))
        self.assertEqual(report["mismatches"], [])
        self.assertEqual(report["manifest_hash"], manifest["manifest_hash"])
        self.assertTrue(report["restore_without_keys"]["ok"])
        self.assertEqual(
            report["restore_without_keys"]["keys_removed"],
            ["LARES_AUTH_SECRET", "LARES_TOKEN"],
        )
        self.assertEqual(report["rto_target_seconds"], 3600)
        self.assertEqual(report["rpo_target_seconds"], 300)
        self.assertTrue(os.path.isfile(report_path))
        with open(report_path, encoding="utf-8") as handle:
            on_disk = json.load(handle)
        self.assertEqual(on_disk, report)

    def test_drill_still_writes_a_report_for_a_bad_snapshot(self):
        self._seed()
        self._take()
        connection = sqlite3.connect(self._snapshot_db())
        try:
            connection.execute("UPDATE messages SET text = 'broken'")
            connection.commit()
        finally:
            connection.close()
        report_path = os.path.join(self.root, "failed-drill.json")

        report = drill(self.out, report_path)

        self.assertFalse(report["ok"])
        self.assertTrue(report["error"])
        self.assertTrue(report["mismatches"])
        self.assertTrue(os.path.isfile(report_path))

    def test_in_memory_and_absent_databases_are_refused(self):
        with self.assertRaises(BackupError) as memory:
            snapshot("memory", self.out)
        self.assertIn("in-memory", str(memory.exception))

        absent = os.path.join(self.root, "absent.db")
        with self.assertRaises(BackupError) as missing:
            snapshot(absent, self.out)
        self.assertIn("does not exist", str(missing.exception))

    def test_postgres_snapshot_without_pg_dump_says_which_tool_is_missing(self):
        dsn = "postgresql://user:supersecret@localhost:5432/lares"
        with mock.patch("lares.backup.shutil.which", return_value=None):
            with self.assertRaises(BackupError) as caught:
                snapshot(dsn, self.out)
        message = str(caught.exception)
        self.assertIn("pg_dump", message)
        self.assertNotIn("supersecret", message)

    def test_verify_rejects_a_snapshot_without_a_manifest(self):
        with self.assertRaises(BackupError) as caught:
            verify(self.out)
        self.assertIn("manifest not found", str(caught.exception))


@unittest.skipUnless(
    PG_READY,
    "pg_dump/psql/createdb/dropdb/pg_restore and LARES_TEST_POSTGRES_DSN are required",
)
class PostgresBackupTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # A developer laptop can have the client tools without a server; a
        # connection failure is a skip, not a red suite.
        try:
            probe = subprocess.run(
                [shutil.which("psql"), PG_DSN, "-X", "-t", "-A", "-c", "SELECT 1"],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
                env={**os.environ, "PGCONNECT_TIMEOUT": "5"},
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise unittest.SkipTest(f"PostgreSQL test server is unreachable: {exc}")
        if probe.returncode != 0:
            raise unittest.SkipTest(
                "PostgreSQL test server is unreachable: "
                + (probe.stderr or probe.stdout or "").strip()[:200]
            )

    def test_snapshot_records_wal_lsn_and_round_trips(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        out = os.path.join(tmp.name, "pg-snapshot")

        manifest = snapshot(PG_DSN, out)

        self.assertEqual(manifest["kind"], "postgres")
        self.assertEqual(manifest["data_file"], "snapshot.dump")
        self.assertTrue(manifest["wal_lsn"])
        self.assertTrue(manifest["wal_lsn_after"])
        self.assertTrue(manifest["source"].startswith("postgresql://"))

        # The manifest's source is redacted on purpose; in a live test the
        # operator supplies the real DSN for the scratch database.
        with mock.patch.dict(os.environ, {"LARES_RESTORE_DSN": PG_DSN}, clear=False):
            result = verify(out)
        self.assertTrue(result["ok"])
        self.assertEqual(result["schema_version"], manifest["schema_version"])
        self.assertEqual(
            result["rows_compared"], sum(manifest["row_counts"].values())
        )
