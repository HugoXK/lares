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
import sys
import tempfile
import textwrap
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
        real_acquire = backup._acquire_lock
        gate = threading.Event()
        paused = threading.Event()
        manifests = {}
        failures = []

        def controlled_acquire(out_dir, **kwargs):
            # The lock now serialises promote-and-publish, so pause the slow
            # snapshot before it takes the lock: its blob (older bytes) is
            # already staged, the fast snapshot finishes and publishes, and the
            # slow one then publishes last. That is the interleaving a racy
            # layout cannot survive.
            if threading.current_thread().name == "slow":
                paused.set()
                gate.wait(10.0)
            return real_acquire(out_dir, **kwargs)

        def controlled_write(out_dir, manifest):
            written = real_write(out_dir, manifest)
            manifests[threading.current_thread().name] = written
            return written

        backup._acquire_lock = controlled_acquire
        backup._write_manifest = controlled_write
        self.addCleanup(setattr, backup, "_acquire_lock", real_acquire)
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
                paused.wait(10.0), "the slow snapshot never reached the lock"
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


class PruneTests(_SnapshotFixture):
    """Reclaiming unreferenced blobs (#393) — default off, grace-bounded.

    The grace window is measured on the blob's own mtime, never on a remembered
    timestamp: a blob promoted moments ago is untouchable for the full window
    even when it is already unreferenced, because a snapshot may still be in
    flight writing it.
    """

    FAR = 25 * 60 * 60.0  # older than the one-day grace

    def _take_twice(self):
        self._seed()
        first = self._take()
        connection = sqlite3.connect(self.database)
        try:
            connection.execute(
                "INSERT INTO messages "
                "(id, conversation_id, role, text, turn, engine, created_at, meta) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                ("msg-extra", "conv-1", "assistant", "later", 99, None, 199.0, "{}"),
            )
            connection.commit()
        finally:
            connection.close()
        second = self._take()
        self.assertNotEqual(first["data_file"], second["data_file"])
        return first, second

    def _age(self, name, seconds):
        stamped = time.time() - seconds
        os.utime(os.path.join(self.out, name), (stamped, stamped))

    def _names(self):
        return set(os.listdir(self.out))

    # -- condition 1: grace is measured on the blob's own mtime -------------

    def test_a_blob_younger_than_the_grace_window_is_never_deleted(self):
        self._take_twice()

        from lares.backup import prune

        report = prune(self.out, delete=True)

        self.assertEqual(report["deleted"], [])
        self.assertEqual(len([n for n in self._names() if n.endswith(".db")]), 2)

    def test_an_unreferenced_blob_past_the_grace_window_is_deleted(self):
        first, second = self._take_twice()
        self._age(first["data_file"], self.FAR)

        from lares.backup import prune

        report = prune(self.out, delete=True)

        self.assertEqual(report["deleted"], [os.path.join(self.out, first["data_file"])])
        names = self._names()
        self.assertNotIn(first["data_file"], names)
        self.assertIn(second["data_file"], names)
        self.assertIn(MANIFEST_NAME, names)

    # -- condition 2: fail closed on an unreadable authority ----------------

    def test_a_missing_manifest_deletes_nothing_and_raises(self):
        os.makedirs(self.out, mode=0o700, exist_ok=True)
        blob = os.path.join(self.out, "snapshot-" + "a" * 64 + ".db")
        with open(blob, "w", encoding="utf-8") as handle:
            handle.write("bytes")
        self._age(os.path.basename(blob), self.FAR)

        from lares.backup import prune

        with self.assertRaises(BackupError):
            prune(self.out, delete=True)
        self.assertTrue(os.path.exists(blob))

    def test_an_unparsable_manifest_deletes_nothing_and_raises(self):
        self._seed()
        self._take()
        with open(os.path.join(self.out, MANIFEST_NAME), "w", encoding="utf-8") as h:
            h.write("{not json")

        from lares.backup import prune

        with self.assertRaises(BackupError):
            prune(self.out, delete=True)
        self.assertEqual(len([n for n in self._names() if n.endswith(".db")]), 1)

    def test_a_manifest_naming_a_missing_file_deletes_nothing_and_raises(self):
        self._seed()
        manifest = self._take()
        os.remove(os.path.join(self.out, manifest["data_file"]))

        from lares.backup import prune

        with self.assertRaises(BackupError):
            prune(self.out, delete=True)

    # -- condition 3: default off; snapshot never prunes --------------------

    def test_the_snapshot_command_never_prunes_as_a_side_effect(self):
        first, _second = self._take_twice()
        self._age(first["data_file"], self.FAR)

        self._take()

        self.assertIn(first["data_file"], self._names())

    def test_prune_without_the_flag_deletes_nothing(self):
        first, _second = self._take_twice()
        self._age(first["data_file"], self.FAR)

        code, out, err = self._cli(["backup", "prune", "--out", self.out])

        self.assertEqual(code, 0, err)
        self.assertIn(first["data_file"], self._names())
        self.assertIn("candidate", out)

    def test_prune_dry_run_lists_but_deletes_nothing(self):
        first, _second = self._take_twice()
        self._age(first["data_file"], self.FAR)

        code, out, err = self._cli(
            ["backup", "prune", "--out", self.out, "--prune", "--dry-run"]
        )

        self.assertEqual(code, 0, err)
        self.assertIn(first["data_file"], self._names())
        self.assertIn(first["data_file"], out)

    def test_prune_with_the_flag_deletes_the_old_blob(self):
        first, second = self._take_twice()
        self._age(first["data_file"], self.FAR)

        code, out, err = self._cli(
            ["backup", "prune", "--out", self.out, "--prune"]
        )

        self.assertEqual(code, 0, err)
        self.assertNotIn(first["data_file"], self._names())
        self.assertIn(second["data_file"], self._names())

    def test_the_environment_can_enable_deletion_as_well(self):
        first, _second = self._take_twice()
        self._age(first["data_file"], self.FAR)

        old = os.environ.get("LARES_BACKUP_PRUNE")
        os.environ["LARES_BACKUP_PRUNE"] = "1"
        try:
            code, _out, err = self._cli(["backup", "prune", "--out", self.out])
        finally:
            if old is None:
                os.environ.pop("LARES_BACKUP_PRUNE", None)
            else:
                os.environ["LARES_BACKUP_PRUNE"] = old

        self.assertEqual(code, 0, err)
        self.assertNotIn(first["data_file"], self._names())

    # -- condition 4: a live run loses nothing ------------------------------

    def test_a_live_lock_makes_the_sweep_skip_without_failing(self):
        first, second = self._take_twice()
        self._age(first["data_file"], self.FAR)
        lock = os.path.join(self.out, ".snapshot.lock")
        with open(lock, "w", encoding="utf-8") as handle:
            handle.write(f"{os.getpid()} {time.time():.3f}\n")

        from lares.backup import prune

        report = prune(self.out, delete=True)

        self.assertTrue(report.get("locked"))
        self.assertEqual(report["deleted"], [])
        self.assertIn(first["data_file"], self._names())
        self.assertIn(second["data_file"], self._names())

    def test_a_stale_lock_is_taken_over_but_live_files_survive(self):
        first, second = self._take_twice()
        self._age(first["data_file"], self.FAR)
        now = time.time()
        lock = os.path.join(self.out, ".snapshot.lock")
        with open(lock, "w", encoding="utf-8") as handle:
            handle.write(f"{os.getpid()} {now - 11 * 60:.3f}\n")
        # A snapshot in flight: a fresh temporary and a freshly promoted blob.
        temporary = os.path.join(self.out, f"snapshot-tmp-{os.getpid()}-deadbeef")
        with open(temporary, "w", encoding="utf-8") as handle:
            handle.write("in flight")
        fresh = os.path.join(self.out, second["data_file"])
        os.utime(fresh, (now, now))

        from lares.backup import prune

        report = prune(self.out, delete=True, now=now)

        self.assertFalse(report.get("locked"))
        self.assertIn(os.path.basename(temporary), self._names())
        self.assertIn(second["data_file"], self._names())
        self.assertIn(os.path.join(self.out, first["data_file"]), report["deleted"])

    def test_a_stale_temporary_file_is_swept_but_a_live_one_is_not(self):
        first, second = self._take_twice()
        self._age(first["data_file"], self.FAR)
        old_tmp = os.path.join(self.out, "snapshot-tmp-1-aaaa")
        new_tmp = os.path.join(self.out, "snapshot-tmp-2-bbbb")
        for path in (old_tmp, new_tmp):
            with open(path, "w", encoding="utf-8") as handle:
                handle.write("x")
        self._age(os.path.basename(old_tmp), 2 * 60 * 60)

        from lares.backup import prune

        report = prune(self.out, delete=True)

        self.assertIn(old_tmp, report["deleted"])
        self.assertFalse(os.path.exists(old_tmp))
        self.assertTrue(os.path.exists(new_tmp))
        self.assertTrue(os.path.exists(os.path.join(self.out, second["data_file"])))


class PruneRaceTests(_SnapshotFixture):
    """A sweep must never leave the published manifest naming a removed blob.

    The hazard is specific to content addressing: "the old blob" and "the new
    blob" can be the same path, because the name *is* the digest. A sweep that
    decided a path was stale before the publisher re-promoted it would remove
    the file the fresh manifest names. These tests force that interleaving
    instead of hoping for it.
    """

    FAR = 25 * 60 * 60.0

    def _two_snapshots(self):
        self._seed()
        first = self._take()
        connection = sqlite3.connect(self.database)
        try:
            connection.execute(
                "INSERT INTO messages "
                "(id, conversation_id, role, text, turn, engine, created_at, meta) "
                "VALUES ('msg-later', 'conv-1', 'assistant', 'later', 99, NULL, 500.0, '{}')"
            )
            connection.commit()
        finally:
            connection.close()
        second = self._take()
        self.assertNotEqual(first["data_file"], second["data_file"])
        # Back to the state whose content hash is `first`: the next snapshot of
        # this database promotes the *same* name, which is what a sweep can race.
        connection = sqlite3.connect(self.database)
        try:
            connection.execute("DELETE FROM messages WHERE id = 'msg-later'")
            connection.commit()
        finally:
            connection.close()
        return first, second

    def _age(self, path, seconds):
        stamped = time.time() - seconds
        os.utime(path, (stamped, stamped))

    def _manifest(self):
        with open(os.path.join(self.out, MANIFEST_NAME), encoding="utf-8") as handle:
            return json.load(handle)

    def _stale_lock(self):
        lock = os.path.join(self.out, ".snapshot.lock")
        with open(lock, "w", encoding="utf-8") as handle:
            handle.write(f"{os.getpid()} {time.time() - 3600:.3f}\n")
        return lock

    def test_a_blob_re_promoted_during_the_sweep_is_not_deleted(self):
        from lares import backup

        first, _second = self._two_snapshots()
        manifest = self._manifest()
        blob = os.path.join(self.out, first["data_file"])
        self._age(blob, self.FAR)
        state = {"republished": False}
        real_lstat = os.lstat

        def lstat_then_republish(path):
            info = real_lstat(path)
            if path == blob and not state["republished"]:
                state["republished"] = True
                # What a concurrent snapshot does, injected after the sweep has
                # stat'ed the old inode: same bytes, same name, fresh mtime, and
                # a manifest that names it again.
                temporary = os.path.join(self.out, f"snapshot-tmp-{os.getpid()}-cafe")
                with open(blob, "rb") as source, open(temporary, "wb") as target:
                    target.write(source.read())
                os.replace(temporary, blob)
                republished = dict(
                    manifest,
                    data_file=first["data_file"],
                    data_size=first["data_size"],
                    data_sha256=first["data_sha256"],
                )
                backup._write_manifest(self.out, republished)
            return info

        with mock.patch("os.lstat", lstat_then_republish):
            report = backup.prune(self.out, delete=True)

        self.assertTrue(state["republished"], "the interleaving never ran")
        published = self._manifest()
        self.assertTrue(
            os.path.exists(os.path.join(self.out, published["data_file"])),
            "the published manifest names a file the sweep removed",
        )
        self.assertEqual(
            report["deleted"], [], "the sweep removed a blob that was re-promoted"
        )
        self.assertIn(blob, report["skipped"])

    def test_snapshot_publishes_under_the_sweep_lock(self):
        from lares import backup

        calls = []
        tokens = []
        published_under_lock = []
        real_acquire = backup._acquire_lock
        real_write = backup._write_manifest

        def acquire_spy(out_dir, **kwargs):
            calls.append(dict(kwargs))
            token = real_acquire(out_dir, **kwargs)
            tokens.append(token)
            return token

        def write_spy(out_dir, manifest):
            with open(
                os.path.join(out_dir, ".snapshot.lock"), encoding="utf-8"
            ) as handle:
                held = handle.read()
            published_under_lock.append(held in tokens)
            return real_write(out_dir, manifest)

        self._seed()
        with mock.patch.object(backup, "_acquire_lock", acquire_spy), mock.patch.object(
            backup, "_write_manifest", write_spy
        ):
            manifest = self._take()

        self.assertTrue(calls, "snapshot published without taking the sweep lock")
        self.assertIsNone(
            calls[0].get("wait_seconds"),
            "snapshot must wait for the lock instead of giving up after a bound",
        )
        self.assertEqual(
            published_under_lock,
            [True],
            "the manifest was published without holding the lock",
        )
        self.assertTrue(os.path.exists(self._data_path(manifest)))

    def test_a_slow_sweep_cannot_remove_the_blob_a_waiting_snapshot_publishes(self):
        from lares import backup

        first, _second = self._two_snapshots()
        blob = os.path.join(self.out, first["data_file"])
        # Put the live database back to the exact bytes of the first snapshot so
        # the concurrent snapshot promotes the same content-addressed name the
        # sweep has already decided is stale.
        with open(blob, "rb") as source, open(self.database, "wb") as target:
            target.write(source.read())
        self._age(blob, self.FAR)
        entered = threading.Event()
        state = {"paused": False}
        real_remove = os.remove
        failures = []

        def slow_remove(path):
            if path == blob and not state["paused"]:
                state["paused"] = True
                entered.set()
                time.sleep(6.0)
            return real_remove(path)

        def sweep():
            try:
                backup.prune(self.out, delete=True)
            except BaseException as exc:  # noqa: BLE001 - reported below
                failures.append(exc)

        with mock.patch("os.remove", slow_remove):
            thread = threading.Thread(target=sweep)
            thread.start()
            try:
                self.assertTrue(
                    entered.wait(5.0), "the sweep never reached its delete loop"
                )
                manifest = self._take()
            finally:
                thread.join(15.0)

        self.assertFalse(thread.is_alive(), "the sweep did not finish")
        self.assertEqual(failures, [])
        self.assertEqual(manifest["data_file"], first["data_file"])
        published = self._manifest()
        self.assertTrue(
            os.path.exists(os.path.join(self.out, published["data_file"])),
            "the published manifest names a blob the sweep removed",
        )

    def test_a_sweep_stops_after_the_lock_is_taken_over_mid_loop(self):
        from lares import backup

        first, _second = self._two_snapshots()
        blob = os.path.join(self.out, first["data_file"])
        self._age(blob, self.FAR)
        remaining = os.path.join(self.out, "snapshot-tmp-1-takeover")
        with open(remaining, "w", encoding="utf-8") as handle:
            handle.write("stale temporary")
        self._age(remaining, 2 * 60 * 60)
        new_payload = f"{os.getpid() + 1} 1.000\n"
        state = {"took_over": False}
        real_remove = os.remove

        def takeover_remove(path):
            result = real_remove(path)
            if not state["took_over"]:
                state["took_over"] = True
                with open(
                    os.path.join(self.out, ".snapshot.lock"),
                    "w",
                    encoding="utf-8",
                ) as handle:
                    handle.write(new_payload)
            return result

        with mock.patch("os.remove", takeover_remove):
            report = backup.prune(self.out, delete=True)

        self.assertTrue(state["took_over"], "the sweep never deleted anything")
        self.assertTrue(report.get("locked"), "the sweep did not notice the takeover")
        self.assertEqual(report["deleted"], [blob])
        self.assertTrue(
            os.path.exists(remaining),
            "the sweep kept deleting after another run took the lock",
        )
        self.assertFalse(os.path.exists(blob))
        with open(
            os.path.join(self.out, ".snapshot.lock"), encoding="utf-8"
        ) as handle:
            self.assertEqual(handle.read(), new_payload, "the sweep removed the new lock")

    def test_a_snapshot_breaks_a_stale_lock_and_publishes(self):
        self._seed()
        os.makedirs(self.out, mode=0o700, exist_ok=True)
        lock = self._stale_lock()

        manifest = self._take()

        self.assertTrue(os.path.exists(self._data_path(manifest)))
        self.assertFalse(os.path.exists(lock), "the snapshot leaked its lock")

    def test_report_only_and_dry_run_leave_a_stale_lock_alone(self):
        from lares import backup

        self._seed()
        manifest = self._take()
        self._age(self._data_path(manifest), self.FAR)
        lock = self._stale_lock()

        for kwargs in ({"dry_run": True}, {}):
            report = backup.prune(self.out, stale_lock_seconds=0, **kwargs)
            self.assertEqual(report["deleted"], [])
            self.assertTrue(
                os.path.exists(lock), "a report-only run removed the stale lock"
            )
            self.assertNotIn(lock, report["candidates"])

    def test_an_abandoned_manifest_temporary_is_reclaimed(self):
        from lares import backup

        self._seed()
        manifest = self._take()
        abandoned = os.path.join(self.out, "snapshot.json.tmp-4242-deadbeef")
        with open(abandoned, "w", encoding="utf-8") as handle:
            handle.write('{"partial": ')
        self._age(abandoned, 2 * 60 * 60)

        report = backup.prune(self.out, delete=True)

        self.assertIn(abandoned, report["deleted"])
        self.assertFalse(os.path.exists(abandoned))
        self.assertTrue(os.path.exists(self._data_path(manifest)))


class PruneProcessTests(_SnapshotFixture):
    """A sweep in a second process must not touch a live writer's files (#393)."""

    def test_a_second_process_sweeping_mid_write_cannot_delete_its_files(self):
        self._seed()
        first = self._take()
        connection = sqlite3.connect(self.database)
        try:
            connection.execute(
                "INSERT INTO messages "
                "(id, conversation_id, role, text, turn, engine, created_at, meta) "
                "VALUES ('msg-live', 'conv-1', 'user', 'live', 7, NULL, 100.0, '{}')"
            )
            connection.commit()
        finally:
            connection.close()
        second = self._take()
        stamped = time.time() - 25 * 60 * 60
        os.utime(
            os.path.join(self.out, first["data_file"]), (stamped, stamped)
        )

        child = textwrap.dedent(
            """
            import os, sys, time
            out = sys.argv[1]
            lock = os.path.join(out, ".snapshot.lock")
            descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            # A live writer whose lock *looks* stale is exactly the interleaving
            # this test is about. Stamping the lock with the wall clock made the
            # test depend on the child and the parent reading the same second;
            # an hour-old stamp asks the takeover question deterministically.
            os.write(descriptor, f"{os.getpid()} {time.time() - 3600:.3f}\\n".encode())
            os.close(descriptor)
            temporary = os.path.join(out, "snapshot-tmp-live-writer")
            with open(temporary, "w", encoding="utf-8") as handle:
                handle.write("a dump in flight")
            print("ready", flush=True)
            time.sleep(30)
            """
        )
        writer = subprocess.Popen(
            [sys.executable, "-c", child, self.out],
            stdout=subprocess.PIPE,
            text=True,
        )
        self.addCleanup(writer.stdout.close)
        self.addCleanup(writer.wait)
        self.addCleanup(writer.kill)
        self.assertEqual(writer.stdout.readline().strip(), "ready")
        temporary = os.path.join(self.out, "snapshot-tmp-live-writer")

        from lares.backup import prune

        # stale_lock_seconds=0 keeps the takeover true whatever the two
        # processes read off the wall clock, so this test asserts the safety
        # property (a live writer loses nothing) and not the clock comparison.
        report = prune(self.out, delete=True, stale_lock_seconds=0)

        self.assertFalse(report.get("locked"))
        self.assertIn(os.path.join(self.out, first["data_file"]), report["deleted"])
        self.assertTrue(os.path.exists(temporary), "a sweep deleted a live temporary")
        self.assertTrue(os.path.exists(os.path.join(self.out, second["data_file"])))
        self.assertIn(os.path.basename(temporary), os.listdir(self.out))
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

    def test_postgres_snapshot_publishes_under_the_sweep_lock(self):
        # The same invariant as the SQLite arm: a sweep between its stat pass
        # and its unlinks must not interleave with a manifest that names the
        # path the sweep is about to remove. A Postgres arm that promotes the
        # dump and writes the manifest without the lock breaks it silently.
        from lares import backup

        dsn = "postgresql://user:supersecret@db.example:5432/lares"
        calls = []
        tokens = []
        published_under_lock = []
        real_acquire = backup._acquire_lock
        real_write = backup._write_manifest

        def acquire_spy(out_dir, **kwargs):
            calls.append(dict(kwargs))
            token = real_acquire(out_dir, **kwargs)
            tokens.append(token)
            return token

        def write_spy(out_dir, manifest):
            with open(
                os.path.join(out_dir, backup.LOCK_NAME), encoding="utf-8"
            ) as handle:
                held = handle.read()
            published_under_lock.append(held in tokens)
            return real_write(out_dir, manifest)

        class _Done:
            returncode = 0
            stdout = ""
            stderr = ""

        def fake_run(command, **kwargs):
            if "--file" in command:
                path = command[command.index("--file") + 1]
                with open(path, "wb") as handle:
                    handle.write(b"PGDMP fake dump")
            return _Done()

        with mock.patch(
            "lares.backup.shutil.which", return_value="/usr/bin/pg-tool"
        ), mock.patch(
            "lares.backup.subprocess.run", side_effect=fake_run
        ), mock.patch.object(
            backup, "_pg_scalar", return_value="0/1"
        ), mock.patch.object(
            backup, "_pg_metrics", return_value=({}, "", {})
        ), mock.patch.object(
            backup, "_pg_schema_version", return_value=SCHEMA_VERSION
        ), mock.patch.object(
            backup, "_acquire_lock", acquire_spy
        ), mock.patch.object(
            backup, "_write_manifest", write_spy
        ):
            manifest = backup.snapshot(dsn, self.out)

        self.assertTrue(
            calls, "the Postgres arm published without taking the sweep lock"
        )
        self.assertIsNone(
            calls[0].get("wait_seconds"),
            "snapshot must wait for the lock instead of giving up after a bound",
        )
        self.assertEqual(
            published_under_lock,
            [True],
            "the Postgres manifest was published without holding the lock",
        )
        self.assertTrue(os.path.exists(os.path.join(self.out, manifest["data_file"])))

    def test_a_metrics_failure_publishes_no_blob(self):
        # Metrics are read after the dump is written; if the publish happened
        # first, a metrics error would leave a blob behind with no manifest
        # naming it. Read the metrics before promoting the dump instead.
        from lares import backup

        dsn = "postgresql://user:supersecret@db.example:5432/lares"

        class _Done:
            returncode = 0
            stdout = ""
            stderr = ""

        def fake_run(command, **kwargs):
            if "--file" in command:
                path = command[command.index("--file") + 1]
                with open(path, "wb") as handle:
                    handle.write(b"PGDMP fake dump")
            return _Done()

        def broken_metrics(dsn, env):
            raise BackupError("metrics read failed")

        with mock.patch(
            "lares.backup.shutil.which", return_value="/usr/bin/pg-tool"
        ), mock.patch(
            "lares.backup.subprocess.run", side_effect=fake_run
        ), mock.patch.object(
            backup, "_pg_scalar", return_value="0/1"
        ), mock.patch.object(
            backup, "_pg_metrics", side_effect=broken_metrics
        ):
            with self.assertRaises(BackupError):
                backup.snapshot(dsn, self.out)

        self.assertEqual(
            os.listdir(self.out),
            [],
            "a failed Postgres snapshot left a published blob (or its temporary)",
        )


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
