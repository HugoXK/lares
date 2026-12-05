"""Point-in-time snapshots, restore verification, and DR drills (#64).

A backup only counts once someone has restored it. This module takes one
consistent copy, records enough facts to prove a restore later, puts the copy
through a scratch restore, and writes the quarterly-drill artifact. The three
rules behind the design:

* **Never copy a live database file.** A WAL writer can leave a page half
  committed between two ``read()`` calls. SQLite is copied through the
  ``sqlite3.Connection.backup`` API, which holds the right locks and restarts
  if a writer changes a page while the copy runs. Postgres is dumped through
  ``pg_dump --format=custom``.
* **A snapshot explains itself.** The manifest carries the schema version,
  per-table row counts, a content hash, and (Postgres) the WAL LSN. It is
  hashed in turn, so editing the manifest to make a bad restore look good is
  itself a visible failure.
* **Restore into a scratch target.** ``verify`` never trusts the source: it
  copies the snapshot into a temporary SQLite file (or a scratch Postgres
  database), runs ``PRAGMA integrity_check``, compares the schema the way
  ``lares db check`` does, then recomputes every count and hash. A mismatch is
  reported with the table name and both row counts.

``content_hash`` is the cheap identity hash the card asks for: SHA-256 over the
ordered ``(table, id, updated_at)`` rows, using the table's primary key and its
``updated_at``/``created_at`` column when it has one. That catches truncation.
A silent edit to a payload column leaves those triples unchanged, so each table
also gets a ``table_hashes`` entry over its full rows; that is what lets
``verify`` name the table whose ``text`` column was altered without scanning
the whole database twice.

The module is stdlib only. The Postgres path shells out to the client tools and
is exercised only when they and a server are present; every code path that
needs a tool raises :class:`BackupError` with the missing program's name.
"""

from __future__ import annotations

import csv
import datetime
import hashlib
import io
import json
import os
import shutil
import sqlite3
import subprocess
import tempfile
import threading
import time
import uuid
from contextlib import contextmanager
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple
from urllib.parse import urlsplit, urlunsplit

from .migrations import SCHEMA_VERSION
from .repository import SqliteRepository

BACKUP_FORMAT = 1
MANIFEST_NAME = "snapshot.json"
SQLITE_DATA_NAME = "snapshot.db"
POSTGRES_DATA_NAME = "snapshot.dump"

# The operations card's targets. They are duplicated in the runbook on purpose:
# a report that cannot be compared with the promise is just a log line.
RTO_TARGET_SECONDS = 3600
RPO_TARGET_SECONDS = 300

# The environment variables that are *not* in the database. The drill removes
# them for the "restore without keys" pass; the runbook documents the failure
# mode that follows.
KEY_ENV_VARS = ("LARES_AUTH_SECRET", "LARES_TOKEN")

# Columns that can stand in for ``updated_at`` in the identity hash. The order
# is preference, not schema: a table usually has exactly one of them.
_STAMP_COLUMNS = (
    "updated_at",
    "created_at",
    "last_accessed_at",
    "last_interaction_at",
    "occurred_at",
    "applied_at",
    "effective_at",
    "fatigue_updated_at",
)

TableSpec = Tuple[str, List[str], List[str]]
RowsFetcher = Callable[[str, Sequence[str]], Iterable[Sequence[Any]]]

_KEY_LOCK = threading.Lock()


class BackupError(Exception):
    """A snapshot could not be taken, restored, or proven.

    ``result`` is the partially built verification result when the failure is a
    content mismatch. The CLI can print it and the drill can record it without
    parsing the message; structural failures (missing file, absent ``pg_dump``)
    leave it ``None``.
    """

    def __init__(self, message: str, *, result: Optional[Dict[str, Any]] = None):
        super().__init__(message)
        self.result = result
        self.mismatches: List[Dict[str, Any]] = (
            list(result.get("mismatches", [])) if result else []
        )


# --------------------------------------------------------------------- public


def snapshot(database: str, out_dir: str, *, now: Optional[float] = None) -> Dict[str, Any]:
    """Take one consistent snapshot and return its manifest.

    Writes ``<out_dir>/snapshot.json`` plus either ``snapshot.db`` (SQLite) or
    ``snapshot.dump`` (Postgres). ``now`` pins ``created_at`` for tests and for
    a drill that wants a deterministic report; production callers omit it.
    """

    database = os.fspath(database)
    out_dir = os.fspath(out_dir)
    created_at = time.time() if now is None else float(now)
    os.makedirs(out_dir, mode=0o700, exist_ok=True)
    if _is_postgres(database):
        return _snapshot_postgres(database, out_dir, created_at)
    return _snapshot_sqlite(database, out_dir, created_at)


def verify(snapshot_path: str) -> Dict[str, Any]:
    """Restore a snapshot into a scratch target and prove it is complete.

    ``snapshot_path`` may be the snapshot directory or its ``snapshot.json``.
    Returns ``{"ok": True, "mismatches": [], ...}`` on success. Raises
    :class:`BackupError` on any mismatch; the exception's ``result`` attribute
    carries ``ok`` and the per-table ``mismatches`` list.
    """

    snapshot_path = os.fspath(snapshot_path)
    started = time.perf_counter()
    manifest_path, manifest, base_dir = _load_manifest(snapshot_path)
    _check_manifest_hash(manifest)

    data_path = _data_path(base_dir, manifest)
    data_sha256 = _file_sha256(data_path)
    data_sha256_ok = data_sha256 == manifest.get("data_sha256")

    kind = str(manifest.get("kind") or "")
    if kind == "sqlite":
        result = _verify_sqlite(manifest_path, manifest, data_path)
    elif kind == "postgres":
        result = _verify_postgres(manifest_path, manifest, data_path)
    else:
        raise BackupError(
            f"snapshot kind {kind!r} is not supported; expected 'sqlite' or 'postgres'"
        )

    result["data_sha256"] = data_sha256
    result["data_sha256_ok"] = data_sha256_ok
    if not data_sha256_ok:
        result["mismatches"].append(
            {
                "kind": "data_sha256",
                "detail": "snapshot data file sha256 differs from the manifest",
            }
        )

    result["verify_elapsed_seconds"] = time.perf_counter() - started
    if result["mismatches"]:
        result["ok"] = False
        raise BackupError(_mismatch_summary(result["mismatches"]), result=result)
    result["ok"] = True
    return result


def drill(snapshot_path: str, report_path: str) -> Dict[str, Any]:
    """Verify a snapshot twice and write the quarterly DR artifact.

    The first pass is the normal restore; the second removes ``LARES_TOKEN``
    and ``LARES_AUTH_SECRET`` so the report records whether the database is
    readable without the keys that live outside it. The report is written even
    when verification fails: a drill that quietly raises is a drill nobody can
    audit. The caller decides the exit code from ``report["ok"]``.
    """

    snapshot_path = os.fspath(snapshot_path)
    report_path = os.fspath(report_path)
    started = time.perf_counter()
    preview = _manifest_preview(snapshot_path)
    error: Optional[str] = None
    result: Dict[str, Any] = {}
    try:
        result = verify(snapshot_path)
    except BackupError as exc:
        error = str(exc)
        result = exc.result or {}

    without_keys: Dict[str, Any]
    with _KEY_LOCK:
        with _without_keys():
            try:
                second = verify(snapshot_path)
            except BackupError as exc:
                without_keys = {
                    "ok": False,
                    "keys_removed": list(KEY_ENV_VARS),
                    "error": str(exc),
                }
            else:
                without_keys = {
                    "ok": True,
                    "keys_removed": list(KEY_ENV_VARS),
                    "restore_elapsed_seconds": second.get(
                        "restore_elapsed_seconds", 0.0
                    ),
                    "detail": (
                        "database and content verified with LARES_AUTH_SECRET and "
                        "LARES_TOKEN removed; stored API key hashes and webhook "
                        "signing secrets remain, live HMAC sessions and the static "
                        "token do not"
                    ),
                }

    row_counts = result.get("row_counts") or preview.get("row_counts") or {}
    report: Dict[str, Any] = {
        "report_format": 1,
        "created_at": time.time(),
        "snapshot": _manifest_path(snapshot_path),
        "source": preview.get("source"),
        "manifest_hash": preview.get("manifest_hash"),
        "ok": error is None,
        "restore_elapsed_seconds": result.get("restore_elapsed_seconds", 0.0),
        "verify_elapsed_seconds": result.get("verify_elapsed_seconds", 0.0),
        "total_elapsed_seconds": time.perf_counter() - started,
        "rows_compared": result.get(
            "rows_compared", sum(int(value) for value in row_counts.values())
        ),
        "tables_compared": result.get(
            "tables_compared", len(row_counts)
        ),
        "mismatches": result.get("mismatches", []),
        "restore_without_keys": without_keys,
        "rto_target_seconds": RTO_TARGET_SECONDS,
        "rpo_target_seconds": RPO_TARGET_SECONDS,
    }
    if error is not None:
        report["error"] = error

    _write_json_atomic(report_path, report)
    return report


# ------------------------------------------------------------------- SQLite


def _snapshot_sqlite(database: str, out_dir: str, created_at: float) -> Dict[str, Any]:
    path = _sqlite_path(database)
    if path == ":memory:":
        raise BackupError(
            "cannot snapshot an in-memory database: there is no file for a "
            "later restore to open; run the service on a file-backed SQLite "
            "database or Postgres"
        )
    if not os.path.exists(path):
        raise BackupError(f"SQLite database does not exist: {path}")
    if not os.path.isfile(path):
        raise BackupError(f"SQLite database path is not a file: {path}")

    out_dir = os.path.abspath(out_dir)
    data_path = os.path.join(out_dir, SQLITE_DATA_NAME)
    temporary = data_path + f".tmp-{os.getpid()}-{uuid.uuid4().hex[:8]}"

    source: Optional[sqlite3.Connection] = None
    destination: Optional[sqlite3.Connection] = None
    try:
        source = sqlite3.connect(path, timeout=10.0)
        destination = sqlite3.connect(temporary)
        source.execute("PRAGMA busy_timeout=10000")
        # ``pages`` keeps each locked step short; ``sleep`` lets a concurrent
        # writer finish instead of starving it. The API restarts the copy if
        # the source changes, which is the whole point of not using copyfile().
        source.backup(destination, pages=256, sleep=0.01)
        integrity = _sqlite_integrity(destination)
        if integrity != "ok":
            raise BackupError(
                "SQLite backup failed PRAGMA integrity_check: " + integrity
            )
        schema_version = _sqlite_schema_version(destination)
        row_counts, content_hash, table_hashes, _total = _sqlite_metrics(destination)
    except BackupError:
        _remove_quietly(temporary)
        raise
    except sqlite3.Error as exc:
        _remove_quietly(temporary)
        raise BackupError(f"cannot take a consistent SQLite backup: {exc}") from exc
    finally:
        if destination is not None:
            destination.close()
        if source is not None:
            source.close()

    os.replace(temporary, data_path)
    os.chmod(data_path, 0o600)
    manifest = {
        "format": BACKUP_FORMAT,
        "kind": "sqlite",
        "created_at": created_at,
        "created_at_iso": _isoformat(created_at),
        "source": "sqlite:///" + os.path.abspath(path),
        "schema_version": schema_version,
        "row_counts": row_counts,
        "content_hash": content_hash,
        "table_hashes": table_hashes,
        "wal_lsn": None,
        "data_file": SQLITE_DATA_NAME,
        "data_size": os.path.getsize(data_path),
        "data_sha256": _file_sha256(data_path),
    }
    return _write_manifest(out_dir, manifest)


def _verify_sqlite(
    manifest_path: str,
    manifest: Dict[str, Any],
    data_path: str,
) -> Dict[str, Any]:
    expected_version = int(manifest.get("schema_version", 0))
    scratch_dir = tempfile.mkdtemp(prefix="lares-verify-")
    scratch = os.path.join(scratch_dir, "restore.db")
    restore_started = time.perf_counter()
    try:
        try:
            shutil.copyfile(data_path, scratch)
        except OSError as exc:
            raise BackupError(f"cannot copy snapshot into the scratch target: {exc}")

        try:
            connection = sqlite3.connect(scratch)
        except sqlite3.Error as exc:
            raise BackupError(
                f"cannot open the restored scratch database: {exc}"
            ) from exc
        try:
            try:
                integrity = _sqlite_integrity(connection)
                actual_version = _sqlite_schema_version(connection)
            except sqlite3.Error as exc:
                raise BackupError(
                    f"cannot inspect the restored database: {exc}"
                ) from exc
            if integrity != "ok":
                result = _build_result(
                    manifest_path,
                    manifest,
                    "sqlite",
                    actual_version,
                    {},
                    [],
                    restore_started,
                )
                result["mismatches"].append(
                    {
                        "kind": "integrity_check",
                        "detail": (
                            "restored database failed PRAGMA integrity_check: "
                            + integrity
                        ),
                    }
                )
                return result
            if actual_version != expected_version:
                mismatches = _compare(
                    manifest, actual_version, {}, "", {}
                )
                return _build_result(
                    manifest_path,
                    manifest,
                    "sqlite",
                    actual_version,
                    {},
                    mismatches,
                    restore_started,
                )

            row_counts, content_hash, table_hashes, _total = _sqlite_metrics(
                connection
            )
        finally:
            connection.close()

        restore_elapsed = time.perf_counter() - restore_started

        # The adapter is opened without migrations so this is exactly the
        # report ``lares db check`` would print for the restored file -- not a
        # second, hand-rolled definition of "the schema is fine".
        try:
            repository = SqliteRepository(
                scratch, apply_migrations=False, read_only=False
            )
            try:
                status = repository.schema_status()
            finally:
                repository.close()
        except sqlite3.Error as exc:
            # A snapshot of a bare SQLite file (no migration registry) is
            # still a valid file-level backup; there is no db-check report to
            # make for it, but the counts and hashes above already prove it.
            if actual_version == 0 and "no such table" in str(exc).lower():
                status = {
                    "schema_version": 0,
                    "latest_version": SCHEMA_VERSION,
                    "pending_steps": SCHEMA_VERSION,
                }
            else:
                raise BackupError(
                    f"cannot run the db check on the restored database: {exc}"
                ) from exc

        mismatches = _compare(
            manifest,
            int(status.get("schema_version", 0)),
            row_counts,
            content_hash,
            table_hashes,
        )
        result = _build_result(
            manifest_path,
            manifest,
            "sqlite",
            int(status.get("schema_version", 0)),
            row_counts,
            mismatches,
            restore_started,
            restore_elapsed=restore_elapsed,
        )
        result["db_check"] = {
            "ok": not any(
                item.get("kind") == "schema_version" for item in mismatches
            ),
            "schema_version": int(status.get("schema_version", 0)),
            "latest_version": int(status.get("latest_version", SCHEMA_VERSION)),
            "pending_steps": int(status.get("pending_steps", 0)),
        }
        return result
    finally:
        shutil.rmtree(scratch_dir, ignore_errors=True)


def _sqlite_path(database: str) -> str:
    """Resolve the URL forms the CLI accepts to a filesystem path."""

    value = database.strip()
    if value in ("memory", ":memory:", "sqlite:///:memory:"):
        return ":memory:"
    if value.startswith("sqlite:///"):
        return value[len("sqlite:///") :]
    return value


def _sqlite_integrity(connection: sqlite3.Connection) -> str:
    rows = [str(row[0]) for row in connection.execute("PRAGMA integrity_check")]
    return "ok" if rows == ["ok"] else "; ".join(rows)


def _sqlite_schema_version(connection: sqlite3.Connection) -> int:
    try:
        row = connection.execute(
            "SELECT MAX(version) AS version FROM schema_migrations"
        ).fetchone()
    except sqlite3.OperationalError as exc:
        if "no such table" in str(exc).lower():
            return 0
        raise
    return int(row[0] or 0) if row else 0


def _sqlite_metrics(
    connection: sqlite3.Connection,
) -> Tuple[Dict[str, int], str, Dict[str, str], int]:
    specs: List[TableSpec] = []
    names = [
        str(row[0])
        for row in connection.execute(
            "SELECT name FROM sqlite_master "
            "WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
        )
    ]
    for name in names:
        info = connection.execute(
            "PRAGMA table_info(" + _quote_sqlite(name) + ")"
        ).fetchall()
        columns = [str(row[1]) for row in info]
        primary_key = [
            str(row[1])
            for row in sorted(
                (row for row in info if int(row[5]) > 0),
                key=lambda row: int(row[5]),
            )
        ]
        specs.append((name, columns, primary_key))

    def fetch(table: str, order: Sequence[str]) -> Iterable[Sequence[Any]]:
        sql = "SELECT * FROM " + _quote_sqlite(table)
        if order:
            sql += " ORDER BY " + ", ".join(_quote_sqlite(name) for name in order)
        return connection.execute(sql)

    return _metrics(specs, fetch)


# ----------------------------------------------------------------- Postgres


def _snapshot_postgres(database: str, out_dir: str, created_at: float) -> Dict[str, Any]:
    pg_dump = shutil.which("pg_dump")
    if pg_dump is None:
        raise BackupError(
            "pg_dump not found: install the PostgreSQL client tools to snapshot "
            "a postgresql:// database"
        )

    out_dir = os.path.abspath(out_dir)
    data_path = os.path.join(out_dir, POSTGRES_DATA_NAME)
    temporary = data_path + f".tmp-{os.getpid()}-{uuid.uuid4().hex[:8]}"

    try:
        wal_lsn = _pg_scalar(database, "SELECT pg_current_wal_lsn()::text")
        command = [pg_dump, "--format=custom", "--file", temporary, database]
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            check=False,
            env=_pg_env(),
        )
        if completed.returncode != 0:
            detail = (completed.stderr or completed.stdout or "").strip()
            raise BackupError(
                "pg_dump failed: " + (detail or f"exit {completed.returncode}")
            )
        # The LSN after the dump bounds the window the dump can be replayed to;
        # the first one is the safe PITR floor for a physical base backup that
        # started before this snapshot.
        wal_lsn_after = _pg_scalar(database, "SELECT pg_current_wal_lsn()::text")
        os.replace(temporary, data_path)
        os.chmod(data_path, 0o600)

        row_counts, content_hash, table_hashes = _pg_metrics(database)
        schema_version = _pg_schema_version(database)
    except Exception:
        _remove_quietly(temporary)
        raise

    manifest = {
        "format": BACKUP_FORMAT,
        "kind": "postgres",
        "created_at": created_at,
        "created_at_iso": _isoformat(created_at),
        "source": _redact_source(database),
        "schema_version": schema_version,
        "row_counts": row_counts,
        "content_hash": content_hash,
        "table_hashes": table_hashes,
        # Named exactly as the card asks: a PITR target is only known if the
        # operator can read one LSN out of the manifest.
        "wal_lsn": wal_lsn,
        "wal_lsn_after": wal_lsn_after,
        "data_file": POSTGRES_DATA_NAME,
        "data_size": os.path.getsize(data_path),
        "data_sha256": _file_sha256(data_path),
    }
    return _write_manifest(out_dir, manifest)


def _verify_postgres(
    manifest_path: str,
    manifest: Dict[str, Any],
    data_path: str,
) -> Dict[str, Any]:
    required = ("createdb", "dropdb", "pg_restore", "psql")
    missing = [tool for tool in required if shutil.which(tool) is None]
    if missing:
        raise BackupError(
            "PostgreSQL verify needs the client tools; missing: "
            + ", ".join(missing)
        )

    source = _restore_dsn(manifest)
    scratch = "lares_restore_" + uuid.uuid4().hex[:12]
    scratch_dsn = _dsn_with_database(source, scratch)
    created = False
    restore_started = time.perf_counter()
    restore_elapsed = 0.0
    try:
        createdb = shutil.which("createdb")
        pg_restore = shutil.which("pg_restore")
        dropdb = shutil.which("dropdb")
        assert createdb is not None and pg_restore is not None and dropdb is not None

        completed = subprocess.run(
            [createdb, "--maintenance-db", source, scratch],
            capture_output=True,
            text=True,
            check=False,
            env=_pg_env(),
        )
        if completed.returncode != 0:
            raise BackupError(
                "cannot create the scratch database: "
                + (completed.stderr or completed.stdout or "").strip()
            )
        created = True

        completed = subprocess.run(
            [
                pg_restore,
                "--no-owner",
                "--no-privileges",
                "--dbname",
                scratch_dsn,
                data_path,
            ],
            capture_output=True,
            text=True,
            check=False,
            env=_pg_env(),
        )
        if completed.returncode != 0:
            raise BackupError(
                "pg_restore failed: "
                + (completed.stderr or completed.stdout or "").strip()
            )
        restore_elapsed = time.perf_counter() - restore_started

        actual_version = _pg_schema_version(scratch_dsn)
        row_counts, content_hash, table_hashes = _pg_metrics(scratch_dsn)
    finally:
        if created:
            dropdb = shutil.which("dropdb")
            if dropdb is not None:
                subprocess.run(
                    [dropdb, "--if-exists", "--maintenance-db", source, scratch],
                    capture_output=True,
                    text=True,
                    check=False,
                    env=_pg_env(),
                )

    mismatches = _compare(
        manifest, actual_version, row_counts, content_hash, table_hashes
    )
    result = _build_result(
        manifest_path,
        manifest,
        "postgres",
        actual_version,
        row_counts,
        mismatches,
        restore_started,
        restore_elapsed=restore_elapsed,
    )
    result["db_check"] = {
        "ok": not any(item.get("kind") == "schema_version" for item in mismatches),
        "schema_version": actual_version,
        "latest_version": actual_version,
        "pending_steps": 0,
    }
    return result


def _pg_env() -> Dict[str, str]:
    env = dict(os.environ)
    # psql can otherwise sit on a password prompt forever; a CI or cron drill
    # must fail with an error instead of hanging until the RTO is missed.
    env.setdefault("PGCONNECT_TIMEOUT", "5")
    return env


def _pg_rows(database: str, sql: str) -> List[List[str]]:
    psql = shutil.which("psql")
    if psql is None:
        raise BackupError("psql not found: install the PostgreSQL client tools")
    completed = subprocess.run(
        [
            psql,
            "--csv",
            "-X",
            "-t",
            "-w",
            "-v",
            "ON_ERROR_STOP=1",
            "--null=\\N",
            database,
            "-c",
            sql,
        ],
        capture_output=True,
        text=True,
        check=False,
        env=_pg_env(),
    )
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout or "").strip()
        raise BackupError("psql query failed: " + (detail or f"exit {completed.returncode}"))
    reader = csv.reader(io.StringIO(completed.stdout))
    return [list(row) for row in reader if row]


def _pg_scalar(database: str, sql: str) -> str:
    rows = _pg_rows(database, sql)
    if not rows or not rows[0]:
        return ""
    return rows[0][0]


def _pg_schema_version(database: str) -> int:
    exists = _pg_scalar(
        database, "SELECT to_regclass('schema_migrations') IS NOT NULL"
    )
    if exists not in ("t", "true"):
        return 0
    value = _pg_scalar(
        database,
        "SELECT COALESCE(MAX(version), 0) FROM schema_migrations",
    )
    return int(value or 0)


def _pg_metrics(database: str) -> Tuple[Dict[str, int], str, Dict[str, str]]:
    specs: List[TableSpec] = []
    tables = [
        row[0]
        for row in _pg_rows(
            database,
            "SELECT table_name FROM information_schema.tables "
            "WHERE table_schema = current_schema() AND table_type = 'BASE TABLE' "
            "ORDER BY table_name",
        )
    ]
    for table in tables:
        literal = _pg_literal(table)
        columns = [
            row[0]
            for row in _pg_rows(
                database,
                "SELECT column_name FROM information_schema.columns "
                "WHERE table_schema = current_schema() "
                f"AND table_name = {literal} ORDER BY ordinal_position",
            )
        ]
        primary_key = [
            row[0]
            for row in _pg_rows(
                database,
                "SELECT kcu.column_name FROM information_schema.table_constraints tc "
                "JOIN information_schema.key_column_usage kcu "
                "ON tc.constraint_name = kcu.constraint_name "
                "AND tc.table_schema = kcu.table_schema "
                "AND tc.table_name = kcu.table_name "
                "WHERE tc.table_schema = current_schema() "
                f"AND tc.table_name = {literal} "
                "AND tc.constraint_type = 'PRIMARY KEY' "
                "ORDER BY kcu.ordinal_position",
            )
        ]
        specs.append((table, columns, primary_key))

    def fetch(table: str, order: Sequence[str]) -> Iterable[Sequence[Any]]:
        sql = "SELECT * FROM " + _quote_pg(table)
        if order:
            sql += " ORDER BY " + ", ".join(_quote_pg(name) for name in order)
        return _pg_rows(database, sql)

    counts, content_hash, table_hashes, _total = _metrics(specs, fetch)
    return counts, content_hash, table_hashes


def _restore_dsn(manifest: Dict[str, Any]) -> str:
    override = os.getenv("LARES_RESTORE_DSN")
    if override:
        return override
    source = str(manifest.get("source") or "")
    if "***" in source or not source.startswith(("postgresql://", "postgres://")):
        raise BackupError(
            "PostgreSQL verify needs a usable DSN; set LARES_RESTORE_DSN because "
            "the manifest stores only a redacted source"
        )
    return source


def _dsn_with_database(dsn: str, database: str) -> str:
    parsed = urlsplit(dsn)
    if parsed.scheme not in ("postgresql", "postgres"):
        raise BackupError(
            "PostgreSQL verify needs a postgresql:// URL to derive the scratch "
            "database; set LARES_RESTORE_DSN"
        )
    return urlunsplit(parsed._replace(path="/" + database))


# ------------------------------------------------------------------- metrics


def _metrics(
    specs: Sequence[TableSpec], fetch: RowsFetcher
) -> Tuple[Dict[str, int], str, Dict[str, str], int]:
    """Hash the ordered rows of every table once.

    ``content_hash`` follows the card's cheap triple. ``table_hashes`` hashes
    the full row so an edit to a payload column is still attributable to one
    table. Both are computed from the restored copy, never from the live
    database, so a concurrent writer cannot make a good snapshot look bad.
    """

    content = hashlib.sha256()
    counts: Dict[str, int] = {}
    table_hashes: Dict[str, str] = {}
    total = 0

    for table, columns, primary_key in specs:
        identity = _identity_columns(columns, primary_key)
        stamp = next((name for name in _STAMP_COLUMNS if name in columns), None)
        index = {name: position for position, name in enumerate(columns)}
        table_hash = hashlib.sha256()
        count = 0
        for row in fetch(table, identity):
            values = list(row)
            content.update(
                _hash_line(
                    [
                        table,
                        [values[index[name]] for name in identity],
                        values[index[stamp]] if stamp is not None else None,
                    ]
                )
            )
            table_hash.update(_hash_line(values))
            count += 1
        counts[table] = count
        table_hashes[table] = table_hash.hexdigest()
        total += count

    return counts, content.hexdigest(), table_hashes, total


def _identity_columns(columns: Sequence[str], primary_key: Sequence[str]) -> List[str]:
    if primary_key:
        return list(primary_key)
    if "id" in columns:
        return ["id"]
    # A table with no key at all still has to hash deterministically; using
    # every column as its own identity is the only honest fallback.
    return list(columns)


def _hash_line(parts: Sequence[Any]) -> bytes:
    return (
        json.dumps(
            parts,
            default=str,
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
        + b"\n"
    )


def _compare(
    manifest: Dict[str, Any],
    actual_version: int,
    row_counts: Dict[str, int],
    content_hash: str,
    table_hashes: Dict[str, str],
) -> List[Dict[str, Any]]:
    expected_version = int(manifest.get("schema_version", 0))
    if actual_version != expected_version:
        return [
            {
                "kind": "schema_version",
                "expected": expected_version,
                "actual": actual_version,
                "detail": (
                    "schema version mismatch: manifest records "
                    f"{expected_version}, restored target has {actual_version}"
                ),
            }
        ]

    mismatches: List[Dict[str, Any]] = []
    expected_counts = {
        str(table): int(count)
        for table, count in (manifest.get("row_counts") or {}).items()
    }
    for table in sorted(set(expected_counts) | set(row_counts)):
        if table not in row_counts:
            mismatches.append(
                {
                    "kind": "missing_table",
                    "table": table,
                    "expected": expected_counts.get(table, 0),
                    "actual": 0,
                    "detail": (
                        f"table '{table}' is missing from the restored target "
                        f"(manifest records {expected_counts.get(table, 0)} rows)"
                    ),
                }
            )
            continue
        if table not in expected_counts:
            mismatches.append(
                {
                    "kind": "extra_table",
                    "table": table,
                    "expected": 0,
                    "actual": row_counts[table],
                    "detail": (
                        f"table '{table}' is not in the manifest "
                        f"(restored {row_counts[table]} rows)"
                    ),
                }
            )
            continue
        if expected_counts[table] != row_counts[table]:
            mismatches.append(
                {
                    "kind": "row_count",
                    "table": table,
                    "expected": expected_counts[table],
                    "actual": row_counts[table],
                    "detail": (
                        f"table '{table}' row count differs: "
                        f"manifest {expected_counts[table]}, "
                        f"restored {row_counts[table]}"
                    ),
                }
            )

    # Table hashes are checked even when the cheap identity hash still
    # matches: editing a message body does not change (table, id, timestamp),
    # which is exactly the silent corruption this pass exists to catch.
    expected_hashes = {
        str(table): str(value)
        for table, value in (manifest.get("table_hashes") or {}).items()
    }
    named: List[Tuple[str, int, int]] = []
    for table, expected in sorted(expected_hashes.items()):
        if table_hashes.get(table) != expected:
            named.append(
                (
                    table,
                    expected_counts.get(table, 0),
                    row_counts.get(table, 0),
                )
            )
    if named:
        for table, expected_count, actual_count in named:
            mismatches.append(
                {
                    "kind": "content",
                    "table": table,
                    "expected": expected_count,
                    "actual": actual_count,
                    "detail": (
                        f"table '{table}' content hash differs "
                        f"(manifest {expected_count} rows, "
                        f"restored {actual_count} rows)"
                    ),
                }
            )
    elif content_hash != manifest.get("content_hash") and not any(
        item["kind"] == "row_count" for item in mismatches
    ):
        mismatches.append(
            {
                "kind": "content",
                "detail": "snapshot content hash differs from the manifest",
            }
        )

    return mismatches


def _build_result(
    manifest_path: str,
    manifest: Dict[str, Any],
    kind: str,
    schema_version: int,
    row_counts: Dict[str, int],
    mismatches: List[Dict[str, Any]],
    restore_started: float,
    *,
    restore_elapsed: Optional[float] = None,
) -> Dict[str, Any]:
    elapsed = (
        restore_elapsed
        if restore_elapsed is not None
        else time.perf_counter() - restore_started
    )
    return {
        "ok": not mismatches,
        "snapshot": manifest_path,
        "kind": kind,
        "manifest_hash": manifest.get("manifest_hash"),
        "source": manifest.get("source"),
        "schema_version": schema_version,
        "rows_compared": sum(row_counts.values()),
        "tables_compared": len(row_counts),
        "row_counts": row_counts,
        "mismatches": mismatches,
        "restore_elapsed_seconds": elapsed,
    }


# ------------------------------------------------------------------ manifest


def _write_manifest(out_dir: str, manifest: Dict[str, Any]) -> Dict[str, Any]:
    manifest = dict(manifest)
    manifest["manifest_hash"] = _manifest_hash(manifest)
    _write_json_atomic(os.path.join(out_dir, MANIFEST_NAME), manifest)
    return manifest


def _load_manifest(snapshot_path: str) -> Tuple[str, Dict[str, Any], str]:
    manifest_path = _manifest_path(snapshot_path)
    if not os.path.isfile(manifest_path):
        raise BackupError(f"snapshot manifest not found: {manifest_path}")
    try:
        with open(manifest_path, encoding="utf-8") as handle:
            manifest = json.load(handle)
    except (OSError, ValueError) as exc:
        raise BackupError(f"cannot read snapshot manifest {manifest_path}: {exc}")
    if not isinstance(manifest, dict):
        raise BackupError(f"snapshot manifest {manifest_path} is not an object")
    try:
        format_value = int(manifest.get("format", 0))
    except (TypeError, ValueError):
        raise BackupError(
            f"snapshot manifest {manifest_path} has a non-numeric format "
            f"{manifest.get('format')!r}"
        )
    if format_value != BACKUP_FORMAT:
        raise BackupError(
            f"snapshot manifest {manifest_path} has unsupported format "
            f"{manifest.get('format')!r}; expected {BACKUP_FORMAT}"
        )
    for field in ("kind", "schema_version", "row_counts", "content_hash", "data_file"):
        if field not in manifest:
            raise BackupError(
                f"snapshot manifest {manifest_path} is missing field {field!r}"
            )
    return manifest_path, manifest, os.path.dirname(os.path.abspath(manifest_path))


def _manifest_path(snapshot_path: str) -> str:
    path = os.path.abspath(snapshot_path)
    if os.path.isdir(path):
        return os.path.join(path, MANIFEST_NAME)
    return path


def _manifest_preview(snapshot_path: str) -> Dict[str, Any]:
    try:
        _path, manifest, _base = _load_manifest(snapshot_path)
    except BackupError:
        return {}
    return manifest


def _check_manifest_hash(manifest: Dict[str, Any]) -> None:
    recorded = manifest.get("manifest_hash")
    if not isinstance(recorded, str) or not recorded:
        raise BackupError(
            "manifest has no manifest_hash; it was not written by lares backup"
        )
    body = {key: value for key, value in manifest.items() if key != "manifest_hash"}
    if _manifest_hash(body) != recorded:
        raise BackupError(
            "manifest hash mismatch: snapshot.json was edited after it was "
            "written; take a new snapshot instead of trusting this one"
        )


def _manifest_hash(manifest: Dict[str, Any]) -> str:
    payload = json.dumps(
        manifest,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _data_path(base_dir: str, manifest: Dict[str, Any]) -> str:
    name = str(manifest.get("data_file") or "")
    if not name or os.path.basename(name) != name:
        raise BackupError(
            f"manifest data_file {name!r} must be a plain file name inside the "
            "snapshot directory"
        )
    path = os.path.join(base_dir, name)
    if not os.path.isfile(path):
        raise BackupError(f"snapshot data file not found: {path}")
    return path


def _remove_quietly(path: str) -> None:
    try:
        os.remove(path)
    except OSError:
        pass


def _write_json_atomic(path: str, payload: Dict[str, Any]) -> None:
    path = os.path.abspath(path)
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    temporary = path + f".tmp-{os.getpid()}-{uuid.uuid4().hex[:8]}"
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.chmod(temporary, 0o600)
    os.replace(temporary, path)


# -------------------------------------------------------------------- misc


def _is_postgres(database: str) -> bool:
    return database.strip().startswith(("postgresql://", "postgres://"))


def _redact_source(database: str) -> str:
    """Keep the manifest useful without writing a password into it."""

    parsed = urlsplit(database)
    if parsed.scheme not in ("postgresql", "postgres"):
        return database
    netloc = parsed.netloc
    if "@" in netloc:
        userinfo, _, host = netloc.rpartition("@")
        if ":" in userinfo:
            user, _, _password = userinfo.partition(":")
            netloc = f"{user}:***@{host}"
    pairs = []
    for part in parsed.query.split("&"):
        if not part:
            continue
        name = part.partition("=")[0]
        if "password" in name.lower():
            part = name + "=***"
        pairs.append(part)
    query = "&".join(pairs)
    # ``urlunsplit`` collapses ``scheme:///db`` to ``scheme:/db``; keep the
    # empty authority so the redacted DSN is still a DSN the client accepts.
    url = f"{parsed.scheme}://{netloc}{parsed.path}"
    if query:
        url += "?" + query
    if parsed.fragment:
        url += "#" + parsed.fragment
    return url


def _file_sha256(path: str) -> str:
    digest = hashlib.sha256()
    try:
        with open(path, "rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
    except OSError as exc:
        raise BackupError(f"cannot hash {path}: {exc}")
    return digest.hexdigest()


def _isoformat(timestamp: float) -> str:
    return (
        datetime.datetime.fromtimestamp(timestamp, datetime.timezone.utc)
        .replace(microsecond=0)
        .isoformat()
    )


def _quote_sqlite(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _quote_pg(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _pg_literal(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def _mismatch_summary(mismatches: Sequence[Dict[str, Any]]) -> str:
    details = [str(item.get("detail") or item.get("kind") or "mismatch") for item in mismatches]
    return "; ".join(details)


@contextmanager
def _without_keys() -> Iterator[None]:
    saved = {name: os.environ.pop(name, None) for name in KEY_ENV_VARS}
    try:
        yield
    finally:
        for name, value in saved.items():
            if value is not None:
                os.environ[name] = value

