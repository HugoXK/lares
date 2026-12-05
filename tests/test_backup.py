"""SQLite snapshot behaviour (#64, first slice).

These tests do not mock the database. The interesting failure is a snapshot
taken while a second connection is writing, so the first test starts a real
writer thread and lets the SQLite online-backup API do its job. The verifier is
then pointed at the copy and has to prove the copy is internally consistent;
a file-copy implementation fails that test, which is the point.
"""

from __future__ import annotations

import json
import os
import sqlite3
import tempfile
import threading
import time
import unittest

from lares.backup import (
    MANIFEST_NAME,
    SQLITE_DATA_NAME,
    BackupError,
    snapshot,
)
from lares.repository import SCHEMA_VERSION, SqliteRepository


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


    def test_in_memory_and_absent_databases_are_refused(self):
        with self.assertRaises(BackupError) as memory:
            snapshot("memory", self.out)
        self.assertIn("in-memory", str(memory.exception))

        absent = os.path.join(self.root, "absent.db")
        with self.assertRaises(BackupError) as missing:
            snapshot(absent, self.out)
        self.assertIn("does not exist", str(missing.exception))
