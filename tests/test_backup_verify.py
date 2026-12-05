"""Restore verification for SQLite snapshots (#64, third slice).

Every test here takes a real snapshot and then damages something about it or
about the database it would be restored into. The verifier is only trusted if
it names the table that broke, so the assertions look at the report, not just
at a boolean.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sqlite3
import subprocess
import tempfile
import unittest
import uuid
from unittest import mock
from urllib.parse import unquote, urlsplit

from lares.backup import (
    MANIFEST_NAME,
    BackupError,
    snapshot,
    verify,
)
from lares.repository import SCHEMA_VERSION, SqliteRepository

PG_DSN = os.getenv("LARES_TEST_POSTGRES_DSN") or os.getenv("LARES_TEST_POSTGRES")
PG_READY = bool(PG_DSN) and shutil.which("psql") is not None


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

    def test_a_corrupt_copy_is_reported_not_raised_as_a_raw_database_error(self):
        # A flipped byte in page 2's header leaves the file openable, so the
        # restore copy succeeds, but ``PRAGMA integrity_check`` raises
        # ``sqlite3.DatabaseError`` instead of returning a message. The operator
        # must still get a report naming the integrity check and the recorded
        # data hash, not a traceback.
        self._take()
        path = self._snapshot_db()
        with open(path, "r+b") as handle:
            header = handle.read(100)
            page_size = int.from_bytes(header[16:18], "big") or 65536
            handle.seek(page_size)
            original = handle.read(1)
            handle.seek(page_size)
            handle.write(bytes([original[0] ^ 0xFF]))

        with self.assertRaises(BackupError) as caught:
            verify(self.out)

        error = caught.exception
        fields = {(item["kind"], item["field"]) for item in error.mismatches}
        self.assertIn(("data_file", "data_sha256"), fields)
        self.assertIn(("integrity", "integrity_check"), fields)
        self.assertIn("integrity_check", str(error))
        self.assertFalse(error.result["ok"])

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
        # A report that says ok True must also show what it measured: the
        # human output cannot claim success while hiding restored/note.
        self.assertIn("restored", out)


class PostgresVerifyWithoutClientTests(unittest.TestCase):
    """Without ``pg_restore`` the verifier must say so, not print a pass."""

    def setUp(self):
        from lares import backup

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.snapshot = os.path.join(tmp.name, "pg-snapshot")
        os.makedirs(self.snapshot, mode=0o700)
        payload = b"PGDMP fake dump bytes"
        digest = hashlib.sha256(payload).hexdigest()
        name = f"snapshot-postgres-{digest}.dump"
        with open(os.path.join(self.snapshot, name), "wb") as handle:
            handle.write(payload)
        manifest = {
            "format": backup.BACKUP_FORMAT,
            "kind": "postgres",
            "created_at": 1.0,
            "created_at_iso": backup._isoformat(1.0),
            "source": "postgresql://user:***@db.example:5432/lares",
            "schema_version": SCHEMA_VERSION,
            "row_counts": {},
            "content_hash": hashlib.sha256(b"").hexdigest(),
            "table_hashes": {},
            "wal_lsn": "0/1",
            "wal_lsn_after": "0/2",
            "data_file": name,
            "data_size": len(payload),
            "data_sha256": digest,
        }
        backup._write_manifest(self.snapshot, manifest)

    def test_a_missing_pg_restore_is_a_mismatch_not_a_pass(self):
        with mock.patch("lares.backup.shutil.which", return_value=None):
            with self.assertRaises(BackupError) as caught:
                verify(self.snapshot)

        report = caught.exception.result
        self.assertIsNotNone(report, "the failure carries no report to print")
        self.assertFalse(report["ok"])
        self.assertFalse(report["restored"])
        fields = [(item["kind"], item["field"]) for item in report["mismatches"]]
        self.assertIn(("restore", "pg_restore"), fields)
        self.assertIn("pg_restore", str(caught.exception))


def _database_named(dsn: str, name: str) -> str:
    """Point a conninfo at another database on the same server."""

    base, _query = dsn.split("?", 1) if "?" in dsn else (dsn, "")
    server, _slash, _old = base.rpartition("/")
    return f"{server}/{name}"


def _userinfo_name(dsn: str) -> str:
    """The user name in a DSN, without the password half."""

    userinfo = urlsplit(dsn).netloc.rpartition("@")[0]
    return unquote(userinfo.partition(":")[0]) if userinfo else ""


def _database_name(dsn: str) -> str:
    """The database name in a DSN."""

    return unquote(urlsplit(dsn).path.lstrip("/"))

@unittest.skipUnless(
    PG_READY,
    "psql and LARES_TEST_POSTGRES_DSN are required for the Postgres verify arm",
)
class PostgresVerifyTests(unittest.TestCase):
    """Verify a real ``pg_dump`` snapshot; runs in the CI postgres integration job.

    Nothing here mocks the client tools: a verifier that is only ever handed a
    fake ``pg_restore`` proves nothing about the dump an operator would restore.
    """

    @classmethod
    def setUpClass(cls):
        from lares import backup

        cls.dsn, cls.password = backup._pg_split_dsn(PG_DSN)
        cls.env = backup._pg_env(cls.password)
        cls.admin = _database_named(cls.dsn, "postgres")
        # A laptop can have the client tools without a server; that is a skip,
        # not a red suite.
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

    def setUp(self):
        from lares import backup

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = tmp.name
        self.out = os.path.join(self.root, "pg-snapshot")
        os.makedirs(self.out, mode=0o700)
        self.backup = backup
        self.manifest = backup.snapshot(PG_DSN, self.out)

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

    def _fresh_database(self) -> str:
        """An unmigrated database on the same server: schema_version 0."""

        name = "lares_verify_" + uuid.uuid4().hex[:8]
        self.addCleanup(
            self._run, [shutil.which("dropdb"), "--maintenance-db", self.admin, name]
        )
        self._run([shutil.which("createdb"), "--maintenance-db", self.admin, name])
        return _database_named(PG_DSN, name)

    def assert_the_credential_is_redacted(self, text: str) -> None:
        """The password must never be rendered in the userinfo slot.

        A DSN whose password happens to equal the user or the database name cannot
        be asserted absent as a bare substring — the username is legitimately in
        the report (``postgresql://lares:***@host:5432/lares``). What must hold on
        every DSN is that the credential position is redacted, so that is what is
        asserted; the stricter whole-string form is added when the password is not
        one of those names.
        """

        if not self.password:
            return
        self.assertNotIn(f":{self.password}@", text)
        self.assertIn(":***@", text)
        user = _userinfo_name(PG_DSN)
        database = _database_name(PG_DSN)
        if self.password not in (user, database):
            self.assertNotIn(self.password, text)

    def test_a_postgres_dump_verifies_and_lists_its_entries(self):
        report = verify(self.out)

        self.assertTrue(report["ok"], report["mismatches"])
        self.assertEqual(report["kind"], "postgres")
        self.assertTrue(report["restored"], "pg_restore could not read the dump")
        self.assertGreater(report["dump_entries"], 0)
        self.assertEqual(
            report["data_sha256"], self.manifest["data_sha256"]
        )

    def test_a_postgres_target_at_the_same_schema_version_passes(self):
        # The database the snapshot came from is at the manifest's version by
        # construction, so this is the passing side of the comparison below —
        # and it must not leak the password into the report.
        report = verify(self.out, target=PG_DSN)

        self.assertTrue(report["ok"], report["mismatches"])
        self.assertEqual(report["target"], self.backup._redact_source(PG_DSN))
        self.assert_the_credential_is_redacted(json.dumps(report))

    def test_a_postgres_target_at_another_schema_version_is_refused(self):
        target = self._fresh_database()

        with self.assertRaises(BackupError) as caught:
            verify(self.out, target=target)

        mismatch = caught.exception.mismatches[0]
        self.assertEqual(mismatch["kind"], "target")
        self.assertEqual(mismatch["expected"], self.manifest["schema_version"])
        self.assertEqual(mismatch["actual"], 0)
        # The location is reported with the password redacted.
        self.assert_the_credential_is_redacted(mismatch["target"])


if __name__ == "__main__":
    unittest.main()
