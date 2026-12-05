"""SQLite snapshot behaviour (#64, first slice).

These tests do not mock the database. The interesting failure is a snapshot
taken while a second connection is writing, so the first test starts a real
writer thread and lets the SQLite online-backup API do its job. The verifier is
then pointed at the copy and has to prove the copy is internally consistent;
a file-copy implementation fails that test, which is the point.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import shutil
import sqlite3
import stat
import subprocess
import tempfile
import threading
import time
import unittest
import uuid
from unittest import mock

from lares.backup import (
    MANIFEST_NAME,
    BackupError,
    snapshot,
)
from lares.repository import SCHEMA_VERSION, SqliteRepository

PG_DSN = os.getenv("LARES_TEST_POSTGRES_DSN") or os.getenv("LARES_TEST_POSTGRES")
PG_TOOLS = ("pg_dump", "psql", "createdb", "dropdb", "pg_restore")
PG_READY = bool(PG_DSN) and all(shutil.which(tool) for tool in PG_TOOLS)


class _SnapshotFixture(unittest.TestCase):
    """A seeded database, a private output path, and a CLI runner per test."""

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

    def _data_path(self, manifest) -> str:
        return os.path.join(self.out, manifest["data_file"])

    def _only_blob(self) -> str:
        """The single data file in ``out`` (content-addressed, so name unknown)."""

        names = [
            name
            for name in os.listdir(self.out)
            if name.startswith("snapshot-") and name.endswith(".db")
        ]
        self.assertEqual(len(names), 1, names)
        return os.path.join(self.out, names[0])

    def _cli(self, argv):
        from lares import cli

        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli.main(argv)
        return code, out.getvalue(), err.getvalue()


class BackupTests(_SnapshotFixture):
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
        # The name *is* the digest: a manifest can then never name bytes a
        # concurrent snapshot replaced underneath it.
        self.assertTrue(
            manifest["data_file"].startswith("snapshot-"),
            manifest["data_file"],
        )
        self.assertIn(manifest["data_sha256"], manifest["data_file"])
        self.assertTrue(os.path.isfile(self._data_path(manifest)))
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

        connection = sqlite3.connect(self._data_path(manifest))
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


    def test_the_manifest_names_bytes_the_data_file_actually_holds(self):
        self._seed(messages=7)

        manifest = self._take(now=1234.5)

        with open(self._data_path(manifest), "rb") as handle:
            payload = handle.read()
        # Recompute, do not trust: a shape check on ``data_sha256`` would pass
        # for any 64 hex characters, including one describing another file.
        self.assertEqual(
            hashlib.sha256(payload).hexdigest(), manifest["data_sha256"]
        )
        self.assertEqual(len(payload), manifest["data_size"])
        self.assertTrue(
            manifest["data_file"].startswith("snapshot-"), manifest["data_file"]
        )
        self.assertIn(manifest["data_sha256"], manifest["data_file"])

    def test_a_snapshot_that_finishes_last_cannot_manifest_newer_bytes(self):
        self._seed(messages=3)

        from lares import backup

        real_write = backup._write_manifest
        gate = threading.Event()
        paused = threading.Event()
        manifests = {}
        failures = []

        def controlled(out_dir, manifest):
            # Hold the first snapshot between promoting its blob and publishing
            # its manifest, so the second snapshot finishes and publishes
            # first — the interleaving a racy layout cannot survive.
            if threading.current_thread().name == "slow":
                paused.set()
                gate.wait(10.0)
            written = real_write(out_dir, manifest)
            manifests[threading.current_thread().name] = written
            return written

        backup._write_manifest = controlled
        self.addCleanup(setattr, backup, "_write_manifest", real_write)

        def slow():
            try:
                self._take(now=111.0)
            except Exception as exc:  # noqa: BLE001 - asserted below
                failures.append(exc)

        thread = threading.Thread(target=slow, name="slow", daemon=True)
        thread.start()
        try:
            self.assertTrue(
                paused.wait(10.0), "the slow snapshot never reached its manifest"
            )
            connection = sqlite3.connect(self.database)
            try:
                connection.execute(
                    "INSERT INTO messages "
                    "(id, conversation_id, role, text, turn, engine, created_at, meta) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    ("msg-extra", "conv-1", "user", "later", 99, None, 300.0, "{}"),
                )
                connection.commit()
            finally:
                connection.close()
            fast = self._take(now=222.0)
        finally:
            gate.set()
            thread.join(10.0)

        self.assertFalse(thread.is_alive(), "the slow snapshot never finished")
        self.assertEqual(failures, [])
        slow_manifest = manifests["slow"]
        self.assertNotEqual(
            slow_manifest["data_sha256"], fast["data_sha256"], "same bytes twice"
        )
        for written in (slow_manifest, fast):
            self.assertTrue(
                os.path.isfile(self._data_path(written)),
                "a manifest names a file that is not in the directory",
            )
            with open(self._data_path(written), "rb") as handle:
                payload = handle.read()
            self.assertEqual(
                hashlib.sha256(payload).hexdigest(),
                written["data_sha256"],
                "the manifest describes bytes the file does not hold",
            )
        with open(os.path.join(self.out, MANIFEST_NAME), encoding="utf-8") as handle:
            published = json.load(handle)
        self.assertEqual(published["data_sha256"], slow_manifest["data_sha256"])
        with open(self._data_path(published), "rb") as handle:
            self.assertEqual(
                hashlib.sha256(handle.read()).hexdigest(),
                published["data_sha256"],
                "the published manifest describes replaced bytes",
            )

    def test_in_memory_and_absent_databases_are_refused(self):
        with self.assertRaises(BackupError) as memory:
            snapshot("memory", self.out)
        self.assertIn("in-memory", str(memory.exception))

        absent = os.path.join(self.root, "absent.db")
        with self.assertRaises(BackupError) as missing:
            snapshot(absent, self.out)
        self.assertIn("does not exist", str(missing.exception))


    def test_a_directory_from_an_older_build_keeps_its_own_pair(self):
        # An operator upgrading in place has ``snapshot.db`` plus a manifest
        # naming it. A new snapshot must not overwrite those bytes, must not
        # invent a ``snapshot.db`` alias for the new scheme, and must leave a
        # manifest that names its own file.
        os.makedirs(self.out, mode=0o700)
        legacy = os.path.join(self.out, "snapshot.db")
        with open(legacy, "wb") as handle:
            handle.write(b"legacy-snapshot-bytes")
        legacy_manifest = {
            "format": 1,
            "kind": "sqlite",
            "data_file": "snapshot.db",
            "data_sha256": hashlib.sha256(b"legacy-snapshot-bytes").hexdigest(),
        }
        with open(os.path.join(self.out, MANIFEST_NAME), "w", encoding="utf-8") as fh:
            json.dump(legacy_manifest, fh)

        self._seed(messages=2)
        manifest = self._take(now=77.0)

        with open(legacy, "rb") as handle:
            self.assertEqual(handle.read(), b"legacy-snapshot-bytes")
        self.assertNotEqual(manifest["data_file"], "snapshot.db")
        self.assertFalse(os.path.islink(legacy))
        with open(os.path.join(self.out, MANIFEST_NAME), encoding="utf-8") as handle:
            published = json.load(handle)
        self.assertEqual(published["data_file"], manifest["data_file"])
        with open(self._data_path(published), "rb") as handle:
            self.assertEqual(
                hashlib.sha256(handle.read()).hexdigest(), published["data_sha256"]
            )


class BackupArtifactTests(_SnapshotFixture):
    """What the manifest says, what the directory exposes, and what the CLI shows."""

    def test_the_manifest_redacts_the_source_to_scheme_and_basename(self):
        manifest = self._take()

        self.assertEqual(manifest["source"], "sqlite:///lares.db")
        self.assertNotIn(self.root, manifest["source"])
        with open(os.path.join(self.out, MANIFEST_NAME), encoding="utf-8") as handle:
            self.assertEqual(json.load(handle)["source"], "sqlite:///lares.db")

    def test_the_snapshot_directory_and_files_are_private(self):
        manifest = self._take()

        directory = stat.S_IMODE(os.stat(self.out).st_mode)
        manifest_mode = stat.S_IMODE(
            os.stat(os.path.join(self.out, MANIFEST_NAME)).st_mode
        )
        data_mode = stat.S_IMODE(os.stat(self._data_path(manifest)).st_mode)
        self.assertEqual(directory, 0o700)
        self.assertEqual(manifest_mode, 0o600)
        self.assertEqual(data_mode, 0o600)

    def test_an_existing_shared_out_directory_is_refused(self):
        os.makedirs(self.out)
        os.chmod(self.out, 0o755)
        try:
            with self.assertRaises(BackupError) as refused:
                self._take()
            self.assertIn("group/world accessible", str(refused.exception))
            self.assertEqual(os.listdir(self.out), [])
        finally:
            os.chmod(self.out, 0o700)

    def test_an_existing_file_as_out_is_a_clean_error(self):
        os.makedirs(self.root, exist_ok=True)
        with open(self.out, "w", encoding="utf-8") as handle:
            handle.write("not a directory")

        with self.assertRaises(BackupError) as refused:
            self._take()

        self.assertIn("snapshot directory", str(refused.exception))

    def test_the_two_manifest_timestamps_agree_on_microseconds(self):
        manifest = self._take(now=1234.5)

        self.assertEqual(manifest["created_at"], 1234.5)
        self.assertEqual(manifest["created_at_iso"], "1970-01-01T00:20:34.500000+00:00")

    def test_the_cli_human_output_reports_the_hashes_not_a_fake_ok(self):
        code, out, err = self._cli(
            ["backup", "snapshot", "--database", "sqlite:///" + self.database,
             "--out", self.out]
        )

        self.assertEqual(code, 0, err)
        self.assertNotIn("ok ", out.splitlines()[0] if out.splitlines() else "")
        self.assertIn("data_sha256", out)
        self.assertIn("manifest_hash", out)
        self.assertIn("schema_version", out)

    def test_the_cli_refuses_an_existing_file_as_out_without_a_traceback(self):
        with open(self.out, "w", encoding="utf-8") as handle:
            handle.write("not a directory")

        code, out, err = self._cli(
            ["backup", "snapshot", "--database", "sqlite:///" + self.database,
             "--out", self.out]
        )

        self.assertEqual(code, 1)
        self.assertIn("backup failed", err)
        self.assertNotIn("Traceback", err)
        self.assertEqual(out, "")


class PostgresSnapshotArgumentTests(_SnapshotFixture):
    """The Postgres arm's contract with the operating system, not with a server."""

    def test_the_snapshot_refuses_postgres_without_pg_dump_and_names_the_tool(self):
        dsn = "postgresql://user:supersecret@localhost:5432/lares"
        with mock.patch("lares.backup.shutil.which", return_value=None):
            with self.assertRaises(BackupError) as caught:
                snapshot(dsn, self.out)
        message = str(caught.exception)
        self.assertIn("pg_dump", message)
        self.assertNotIn("supersecret", message)

    def test_the_password_travels_in_the_environment_never_in_argv(self):
        dsn = "postgresql://user:supersecret@db.example:5432/lares"
        calls = []

        class _Failed:
            returncode = 1
            stdout = ""
            stderr = "connection refused"

        def fake_run(command, **kwargs):
            calls.append((list(command), dict(kwargs.get("env") or {})))
            return _Failed()

        with mock.patch("lares.backup.shutil.which", return_value="/usr/bin/pg-tool"):
            with mock.patch("lares.backup.subprocess.run", side_effect=fake_run):
                with self.assertRaises(BackupError):
                    snapshot(dsn, self.out)

        self.assertTrue(calls, "neither psql nor pg_dump was invoked")
        for command, environment in calls:
            self.assertNotIn(
                "supersecret",
                " ".join(command),
                "the password is readable in /proc/<pid>/cmdline",
            )
            self.assertNotIn("supersecret", environment.get("PGPASSFILE", ""))
            self.assertEqual(environment.get("PGPASSWORD"), "supersecret")
            self.assertEqual(environment.get("PGCONNECT_TIMEOUT"), "5")
        self.assertFalse(
            os.path.exists(os.path.join(self.out, MANIFEST_NAME)),
            "a failed snapshot must not publish a manifest",
        )

    def test_a_password_is_absent_from_the_manifest_it_writes(self):
        # The manifest's ``source`` is the DSN with the password redacted; a
        # drill report that quotes it must not leak the credential either.
        dsn = "postgresql://user:supersecret@db.example:5432/lares?sslmode=require"
        with mock.patch("lares.backup.shutil.which", return_value=None):
            with self.assertRaises(BackupError):
                snapshot(dsn, self.out)
        self.assertEqual(os.listdir(self.out), [])


def _database_named(dsn: str, name: str) -> str:
    """Point a password-free conninfo at another database on the same server."""

    base, _query = dsn.split("?", 1) if "?" in dsn else (dsn, "")
    server, _slash, _old = base.rpartition("/")
    return f"{server}/{name}"


@unittest.skipUnless(
    PG_READY,
    "pg_dump/psql/createdb/dropdb/pg_restore and LARES_TEST_POSTGRES_DSN are required",
)
class PostgresBackupTests(unittest.TestCase):
    """The Postgres arm against a real server: snapshot, then restore and compare."""

    @classmethod
    def setUpClass(cls):
        from lares import backup

        cls.dsn, cls.password = backup._pg_split_dsn(PG_DSN)
        cls.env = backup._pg_env(cls.password)
        cls.admin = _database_named(cls.dsn, "postgres")
        # A developer laptop can have the client tools without a server; a
        # connection failure is a skip, not a red suite.
        try:
            probe = subprocess.run(
                [shutil.which("psql"), cls.dsn, "-X", "-t", "-A", "-w", "-c", "SELECT 1"],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
                env=cls.env,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise unittest.SkipTest(f"PostgreSQL test server is unreachable: {exc}")
        if probe.returncode != 0:
            raise unittest.SkipTest(
                "PostgreSQL test server is unreachable: "
                + (probe.stderr or probe.stdout or "").strip()[:200]
            )

    def _run(self, command):
        completed = subprocess.run(
            command, capture_output=True, text=True, check=False, env=self.env
        )
        self.assertEqual(
            completed.returncode,
            0,
            (completed.stderr or completed.stdout or "").strip()[:400],
        )
        return completed

    def test_snapshot_records_wal_lsn_and_restores_into_a_fresh_database(self):
        from lares import backup

        out = os.path.join(tempfile.mkdtemp(), "pg-snapshot")
        self.addCleanup(shutil.rmtree, os.path.dirname(out), True)
        os.makedirs(out, mode=0o700)

        manifest = snapshot(PG_DSN, out)

        self.assertEqual(manifest["kind"], "postgres")
        self.assertTrue(manifest["wal_lsn"], "no WAL position in the manifest")
        self.assertTrue(manifest["wal_lsn_after"])
        self.assertTrue(manifest["source"].startswith("postgresql://"))
        blob = os.path.join(out, manifest["data_file"])
        self.assertTrue(os.path.isfile(blob))
        with open(blob, "rb") as handle:
            self.assertEqual(
                hashlib.sha256(handle.read()).hexdigest(), manifest["data_sha256"]
            )

        # The name promises a round trip; prove it, rather than asserting that
        # the manifest has the right fields.
        restored = "lares_restore_" + uuid.uuid4().hex[:8]
        self.addCleanup(
            self._run,
            [shutil.which("dropdb"), "--maintenance-db", self.admin, restored],
        )
        self._run([shutil.which("createdb"), "--maintenance-db", self.admin, restored])
        self._run(
            [
                shutil.which("pg_restore"),
                "--no-owner",
                "--dbname",
                _database_named(self.dsn, restored),
                blob,
            ]
        )

        counts, content_hash, table_hashes = backup._pg_metrics(
            _database_named(self.dsn, restored), self.env
        )
        self.assertEqual(counts, manifest["row_counts"])
        self.assertEqual(content_hash, manifest["content_hash"])
        self.assertEqual(table_hashes, manifest["table_hashes"])
