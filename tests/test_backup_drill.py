"""Drill reports for SQLite snapshots (#64, fourth slice).

A drill is only worth running if its artifact tells the truth about a backup
that is actually broken, so every test below ends at the report on disk: real
timings, the mismatching table by name, and the outcome of the keys-free
restore. The concurrent-writer test takes the snapshot while a second
connection is mid-transaction, which is the state a real backup has to survive.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import sqlite3
import tempfile
import threading
import time
import unittest

from lares.backup import (
    DRILL_FORMAT,
    MANIFEST_NAME,
    RPO_TARGET_SECONDS,
    RTO_TARGET_SECONDS,
    BackupError,
    drill,
    snapshot,
)
from lares.repository import SqliteRepository


class _DrillFixture(unittest.TestCase):
    """Seeded SQLite database, snapshot directory and report path per test."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = tmp.name
        self.database = os.path.join(self.root, "lares.db")
        self.out = os.path.join(self.root, "snapshot")
        self.report = os.path.join(self.root, "drill.json")
        SqliteRepository(self.database).close()
        self._seed()

    def _seed(self, messages: int = 6, padding: int = 0) -> None:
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

    def _take(self) -> None:
        snapshot(self.database, self.out)

    def _snapshot_db(self) -> str:
        # The blob is content-addressed; the manifest is the only authority on
        # its name, so a test must ask it rather than assume a layout.
        with open(os.path.join(self.out, MANIFEST_NAME), encoding="utf-8") as handle:
            manifest = json.load(handle)
        return os.path.join(self.out, manifest["data_file"])

    def _drill(self, **kwargs):
        return drill(self.out, report_path=self.report, **kwargs)

    def _read_report(self):
        with open(self.report, encoding="utf-8") as handle:
            return json.load(handle)

    def _write_postgres_snapshot(self, data: bytes = b"not a dump at all") -> None:
        """A valid manifest around a dump this build cannot prove it restored."""

        from lares.backup import _write_manifest

        os.makedirs(self.out, mode=0o700, exist_ok=True)
        os.chmod(self.out, 0o700)
        data_path = os.path.join(self.out, "snapshot.dump")
        with open(data_path, "wb") as handle:
            handle.write(data)
        _write_manifest(
            self.out,
            {
                "format": 1,
                "kind": "postgres",
                "created_at": 100.0,
                "created_at_iso": "1970-01-01T00:01:40+00:00",
                "source": "postgresql://db.example/lares",
                "schema_version": 7,
                "row_counts": {},
                "content_hash": "",
                "table_hashes": {},
                "wal_lsn": "0/0",
                "wal_lsn_after": "0/0",
                "data_file": "snapshot.dump",
                "data_size": len(data),
                "data_sha256": hashlib.sha256(data).hexdigest(),
            },
        )

    # ------------------------------------------------------------ the artifact

class BackupDrillTests(_DrillFixture):
    def test_a_good_drill_records_real_timings_and_meets_both_targets(self):
        self._take()

        report = self._drill()

        self.assertEqual(report["format"], DRILL_FORMAT)
        self.assertTrue(report["ok"])
        self.assertEqual(report["mismatches"], [])
        self.assertGreater(report["restore_seconds"], 0.0)
        self.assertGreater(report["rows_compared"], 0)
        self.assertGreater(report["tables_compared"], 0)
        self.assertGreater(report["drill_seconds"], 0.0)
        self.assertLess(report["rpo_seconds"], RPO_TARGET_SECONDS)
        self.assertEqual(report["rto_target_seconds"], RTO_TARGET_SECONDS)
        self.assertTrue(report["restored"])
        # The scratch restore time is not the runbook's RTO.
        self.assertIsNone(report["rto_seconds"])
        self.assertFalse(report["rto_measured"])
        self.assertIsNone(report["within_rto"])
        self.assertTrue(report["within_rpo"])

    def test_the_artifact_on_disk_is_the_returned_report(self):
        self._take()

        report = self._drill()

        written = self._read_report()
        self.assertEqual(written, report)
        self.assertEqual(written["report"], os.path.abspath(self.report))

    def test_the_report_directory_is_created(self):
        self._take()
        nested = os.path.join(self.root, "reports", "q4", "drill.json")

        drill(self.out, report_path=nested)

        self.assertTrue(os.path.isfile(nested))

    def test_a_drill_can_take_the_snapshot_it_drills(self):
        fresh = os.path.join(self.root, "drilled-snapshot")

        report = drill(
            database=self.database, out_dir=fresh, report_path=self.report
        )

        self.assertTrue(os.path.isfile(os.path.join(fresh, "snapshot.json")))
        self.assertEqual(report["snapshot"], os.path.abspath(fresh))
        self.assertGreaterEqual(report["snapshot_seconds"], 0.0)
        self.assertGreater(report["restore_seconds"], 0.0)
        self.assertTrue(report["ok"])

    def test_a_drill_needs_one_source_and_only_one(self):
        with self.assertRaises(BackupError) as neither:
            drill(report_path=self.report)
        self.assertIn("--snapshot or --database", str(neither.exception))

        with self.assertRaises(BackupError) as both:
            drill(self.out, database=self.database, report_path=self.report)
        self.assertIn("not both", str(both.exception))

        with self.assertRaises(BackupError) as no_out:
            drill(database=self.database, report_path=self.report)
        self.assertIn("--out", str(no_out.exception))

    # ------------------------------------------------------------- a bad drill
    def test_a_damaged_snapshot_still_writes_the_report_and_names_the_table(self):
        self._take()
        connection = sqlite3.connect(self._snapshot_db())
        try:
            connection.execute("DELETE FROM messages WHERE id = 'msg-0000'")
            connection.commit()
        finally:
            connection.close()

        with self.assertRaises(BackupError) as failure:
            self._drill()

        self.assertIn("messages", str(failure.exception))
        report = self._read_report()
        self.assertFalse(report["ok"])
        self.assertTrue(
            any(item.get("table") == "messages" for item in report["mismatches"]),
            report["mismatches"],
        )
        self.assertFalse(report["restore_without_keys"]["ok"])
        self.assertTrue(report["restore_without_keys"]["error"])

    def test_a_missing_snapshot_raises_before_any_report_is_written(self):
        empty = os.path.join(self.root, "no-snapshot")

        with self.assertRaises(BackupError):
            drill(empty, report_path=self.report)

        self.assertFalse(os.path.exists(self.report))

    # ------------------------------------------------- the keys-free outcome
    def test_the_keys_free_restore_reports_what_it_removed(self):
        self._take()
        os.environ["LARES_EVIDENCE_KEY"] = "not-a-real-key"
        os.environ["LARES_DB_PASSWORD"] = "not-a-real-password"
        os.environ["LARES_DATABASE_URL"] = "postgresql://user:secret@db/lares"
        os.environ["PGPASSWORD"] = "not-a-real-pg-password"
        for name in (
            "LARES_EVIDENCE_KEY",
            "LARES_DB_PASSWORD",
            "LARES_DATABASE_URL",
            "PGPASSWORD",
        ):
            self.addCleanup(os.environ.pop, name, None)

        report = self._drill()

        outcome = report["restore_without_keys"]
        self.assertTrue(outcome["ok"])
        # Every credential-shaped name this process carries is reported, not only
        # the four planted here: the host adds its own (a CI runner exports
        # tokens too), so the property is "the planted ones are named and nothing
        # outside the marker set is", not a fixed list.
        scrubbed = outcome["scrubbed"]
        for name in (
            "LARES_DATABASE_URL",
            "LARES_DB_PASSWORD",
            "LARES_EVIDENCE_KEY",
            "PGPASSWORD",
        ):
            self.assertIn(name, scrubbed)
        self.assertEqual(scrubbed, sorted(set(scrubbed)))
        for name in scrubbed:
            self.assertTrue(
                any(
                    marker in name.upper()
                    for marker in ("URL", "DSN", "KEY", "SECRET", "TOKEN", "PASSWORD")
                ),
                f"{name} is not credential-shaped but was scrubbed",
            )
        self.assertGreater(outcome["rows_compared"], 0)
        # The child still needs its ordinary environment.
        self.assertNotIn("PATH", outcome["scrubbed"])
        self.assertNotIn("PYTHONPATH", outcome["scrubbed"])

    def test_a_postgres_snapshot_is_refused_instead_of_a_false_green(self):
        # No Postgres server and no pg_restore: this path used to return
        # ok=True, 0 rows compared and within_rto=True because it only listed
        # the dump. The drill must refuse and leave that fact in the artifact.
        self._write_postgres_snapshot()

        with self.assertRaises(BackupError) as failure:
            self._drill()

        message = str(failure.exception).lower()
        self.assertIn("postgres", message)
        self.assertIn("not drilled", message)
        report = self._read_report()
        self.assertFalse(report["ok"])
        self.assertFalse(report["restored"])
        self.assertIn("not drilled", report["note"].lower())
        self.assertEqual(report["tables_compared"], 0)
        self.assertEqual(report["rows_compared"], 0)
        self.assertIsNone(report["rto_seconds"])
        self.assertFalse(report["rto_measured"])
        self.assertIsNone(report["within_rto"])

    # ------------------------------------------------ the state a backup meets
    def test_a_drill_survives_a_snapshot_taken_under_concurrent_writes(self):
        # A bigger database on its own file: the writer has to race the copy.
        self.database = os.path.join(self.root, "concurrent.db")
        SqliteRepository(self.database).close()
        self._seed(messages=400, padding=100)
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
            self._take()
        finally:
            stop.set()
            thread.join(5.0)

        self.assertFalse(thread.is_alive(), "writer thread did not stop")
        self.assertEqual(failures, [])
        self.assertGreater(len(inserted), 0)

        report = self._drill()

        self.assertTrue(report["ok"], report["mismatches"])
        self.assertEqual(report["mismatches"], [])
        self.assertGreater(report["rows_compared"], len(inserted))


class BackupDrillCliTests(_DrillFixture):
    """The CLI writes the artifact and exits on the same facts as the API."""


    def _cli(self, argv):
        from lares import cli

        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli.main(argv)
        return code, out.getvalue(), err.getvalue()

    def test_cli_drill_prints_json_and_writes_the_report(self):
        self._take()

        code, out, err = self._cli(
            [
                "backup",
                "drill",
                "--snapshot",
                self.out,
                "--report",
                self.report,
                "--json",
            ]
        )

        self.assertEqual(code, 0, err)
        payload = json.loads(out)
        self.assertTrue(payload["ok"])
        self.assertTrue(os.path.isfile(self.report))
        self.assertEqual(self._read_report()["ok"], True)

    def test_cli_drill_exits_one_and_names_the_table(self):
        self._take()
        connection = sqlite3.connect(self._snapshot_db())
        try:
            connection.execute("DELETE FROM messages WHERE id = 'msg-0000'")
            connection.commit()
        finally:
            connection.close()

        code, _out, err = self._cli(
            ["backup", "drill", "--snapshot", self.out, "--report", self.report]
        )

        self.assertEqual(code, 1)
        self.assertIn("messages", err)
        self.assertTrue(os.path.isfile(self.report))

    def test_cli_drill_human_output_records_the_actuals(self):
        self._take()

        code, out, err = self._cli(
            ["backup", "drill", "--snapshot", self.out, "--report", self.report]
        )

        self.assertEqual(code, 0, err)
        self.assertIn("rto_seconds", out)
        self.assertIn("rto_measured", out)
        self.assertIn("rpo_seconds", out)
        self.assertIn("rows_compared", out)
        self.assertIn("within_rto", out)


if __name__ == "__main__":
    unittest.main()
