"""Consistent SQLite and Postgres snapshots of a Lares database, and their
verifier (#64 / P60).

A snapshot is one directory: ``snapshot.json`` (the manifest) plus one data
file, copied through SQLite's online-backup API so a concurrent writer cannot
tear the copy. The manifest records the format version, the source redacted
down to scheme and basename, the schema version, per-table row counts and the
SHA-256 of the data file — the facts a later ``verify`` needs to prove the copy
rather than trust it.

The data file is **content-addressed** (``snapshot-<sha256>.db``) and the
manifest is written **after** it: a manifest can therefore never name bytes a
concurrent snapshot replaced underneath it, because the name *is* the digest
and an existing name is never overwritten with different content. Two snapshots
taken into the same ``--out`` leave two blobs and one manifest that describes
the later one; the earlier blob stays readable for whoever already holds its
manifest. A crash between the two renames leaves an unreferenced blob, never a
manifest pointing at a missing or wrong file.

A directory written by an older build still holds ``snapshot.db`` and a
manifest whose ``data_file`` names it; that pair keeps working because every
reader resolves the file through ``data_file`` rather than guessing a name, so
the upgrade creates no second naming scheme and no ``snapshot.db`` alias. A new
snapshot into that same directory adds its own ``snapshot-<sha256>.db``,
repoints ``snapshot.json`` at it, and leaves the old blob in place untouched —
delete it when its manifest is no longer needed.

For Postgres, every count and hash in the manifest is measured from a scratch
database restored from the dump that is shipped, not from the live database.

``verify`` never trusts the manifest: it restores the copy into a scratch
database — a temporary SQLite file, or a scratch Postgres database on the
server named by ``--target`` — recomputes every recorded number, and names the
table that differs. A Postgres dump that cannot be restored, or a missing
Postgres target/client tool, is a failed verification, never a pass.

The module is stdlib only at import time; the Postgres arm shells out to the
standard ``pg_dump``/``pg_restore``/``psql`` client tools.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import os
import shutil
import sqlite3
import stat
import subprocess
import tempfile
import time
import uuid
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple
from urllib.parse import quote, unquote, urlsplit

BACKUP_FORMAT = 1

MANIFEST_NAME = "snapshot.json"

SQLITE_DATA_PREFIX = "snapshot-"
SQLITE_DATA_SUFFIX = ".db"

POSTGRES_DATA_NAME = "snapshot.dump"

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

def sqlite_data_name(digest: str) -> str:
    """The content-addressed file name of a SQLite snapshot blob."""

    return f"{SQLITE_DATA_PREFIX}{digest}{SQLITE_DATA_SUFFIX}"


def snapshot(database: str, out_dir: str, *, now: Optional[float] = None) -> Dict[str, Any]:
    """Take one consistent snapshot and return its manifest.

    Writes ``<out_dir>/snapshot.json`` plus one content-addressed data file
    (``snapshot-<sha256>.db`` for SQLite; the Postgres arm names its own).
    ``now`` pins ``created_at`` for tests and for a drill that wants a
    deterministic report; production callers omit it.
    """

    database = os.fspath(database)
    out_dir = os.fspath(out_dir)
    created_at = time.time() if now is None else float(now)
    try:
        os.makedirs(out_dir, mode=0o700, exist_ok=True)
    except OSError as exc:
        raise BackupError(f"cannot use {out_dir} as a snapshot directory: {exc}")
    mode = stat.S_IMODE(os.stat(out_dir).st_mode)
    if mode & 0o077:
        # The copy inside is private, but a group/world-traversable directory
        # would still expose its name and its metadata; refuse instead of
        # silently re-permissioning a directory the operator chose.
        raise BackupError(
            f"snapshot directory {out_dir} is group/world accessible "
            f"(mode {mode:04o}); choose a private directory or chmod 700 it"
        )
    if _is_postgres(database):
        return _snapshot_postgres(database, out_dir, created_at)
    return _snapshot_sqlite(database, out_dir, created_at)

def verify(
    snapshot_dir: str,
    *,
    target: Optional[str] = None,
    now: Optional[float] = None,
) -> Dict[str, Any]:
    """Prove a snapshot restores, and that the restore matches its manifest.

    The copy is restored into a scratch database, never over the source, and
    every recorded number is recomputed from the restored rows. ``target`` is
    the database an operator intends to restore into: its schema version is
    compared before any restore starts, so a v7 snapshot handed to a v16
    database fails here instead of halfway through a restore. For a Postgres
    snapshot, ``target`` is the ``postgresql://`` DSN whose server hosts the
    scratch restore; without one the dump cannot be restored and the result is a
    failure, never a green with zero rows compared.

    Raises :class:`BackupError` with ``result`` set to the report when anything
    does not match; returns the report when everything does.
    """

    started = time.monotonic() if now is None else float(now)
    snapshot_dir = os.path.abspath(os.fspath(snapshot_dir))
    manifest = _load_manifest(snapshot_dir)
    report: Dict[str, Any] = {
        "ok": True,
        "snapshot": snapshot_dir,
        "kind": manifest.get("kind"),
        "format": manifest.get("format"),
        "schema_version": None,
        # A DSN target must not go through ``abspath``: it garbles it, and prints the password.
        "target": None,
        "tables_compared": 0,
        "rows_compared": 0,
        "pending_steps": 0,
        "restored": False,
        "mismatches": [],
        "manifest_hash": manifest.get("manifest_hash"),
        "data_sha256": None,
        "elapsed_seconds": 0.0,
    }
    if target is not None:
        report["target"] = _target_label(target)

    data_path = _snapshot_data_path(snapshot_dir, manifest, report)
    # The target is checked before the copy is restored: a snapshot for another
    # schema version must not start a restore, and a non-database target must
    # fail as a normal error rather than from inside the restore path.
    _verify_target(manifest, report, target)
    if manifest.get("kind") == "postgres":
        _verify_postgres_dump(data_path, manifest, report, target)
    else:
        _verify_sqlite_copy(data_path, manifest, report)

    if report["mismatches"]:
        report["ok"] = False
        raise BackupError(_verify_message(report), result=report)

    if now is None:
        report["elapsed_seconds"] = round(time.monotonic() - started, 6)
    else:
        report["elapsed_seconds"] = 0.0
    return report


def _target_label(target: Any) -> str:
    """Name a restore target in a report: a path in full, a DSN with no secret."""

    label = os.fspath(target)
    return _redact_source(label) if _is_postgres(label) else os.path.abspath(label)


def describe_mismatch(mismatch: Dict[str, Any]) -> str:
    """One line an operator can act on: which table, which fact, which way."""

    table = mismatch.get("table")
    field = mismatch.get("field")
    where = f"{table}.{field}" if table else field
    if mismatch.get("kind") == "restore":
        return f"{where}: {mismatch.get('actual')}"
    return (
        f"{where}: manifest says {mismatch.get('expected')!r}, "
        f"the restored copy says {mismatch.get('actual')!r}"
    )


def _record_mismatch(
    report: Dict[str, Any],
    kind: str,
    field: str,
    expected: Any,
    actual: Any,
    *,
    table: Optional[str] = None,
) -> Dict[str, Any]:
    mismatch = {
        "kind": kind,
        "field": field,
        "table": table,
        "expected": expected,
        "actual": actual,
    }
    report["mismatches"].append(mismatch)
    return mismatch


def _verify_message(report: Dict[str, Any]) -> str:
    shown = [describe_mismatch(item) for item in report["mismatches"][:3]]
    rest = len(report["mismatches"]) - len(shown)
    message = "verify failed: " + "; ".join(shown)
    return message + (f" (+{rest} more)" if rest > 0 else "")


def _load_manifest(snapshot_dir: str) -> Dict[str, Any]:
    path = os.path.join(snapshot_dir, MANIFEST_NAME)
    if not os.path.isfile(path):
        raise BackupError(f"no snapshot manifest at {path}")
    try:
        with open(path, encoding="utf-8") as handle:
            manifest = json.load(handle)
    except (OSError, ValueError) as exc:
        raise BackupError(f"cannot read the snapshot manifest at {path}: {exc}")
    if not isinstance(manifest, dict):
        raise BackupError(f"the snapshot manifest at {path} is not an object")
    stored = manifest.get("manifest_hash")
    if not isinstance(stored, str):
        raise BackupError(f"the snapshot manifest at {path} carries no manifest_hash")
    actual = _manifest_hash({key: value for key, value in manifest.items() if key != "manifest_hash"})
    if actual != stored:
        # A hand-edited manifest makes every other number untrustworthy, so this
        # is the one mismatch that stops the check instead of accumulating.
        raise BackupError(
            "verify failed: snapshot.json.manifest_hash: the manifest was edited "
            f"after it was written (recorded {stored[:12]}…, content {actual[:12]}…)",
            result={
                "ok": False,
                "snapshot": snapshot_dir,
                "mismatches": [
                    {
                        "kind": "manifest",
                        "field": "manifest_hash",
                        "table": None,
                        "expected": stored,
                        "actual": actual,
                    }
                ],
            },
        )
    if manifest.get("format") != BACKUP_FORMAT:
        raise BackupError(
            "snapshot format "
            f"{manifest.get('format')!r} is not supported by this build "
            f"(format {BACKUP_FORMAT})"
        )
    return manifest


def _snapshot_data_path(
    snapshot_dir: str, manifest: Dict[str, Any], report: Dict[str, Any]
) -> str:
    name = manifest.get("data_file")
    if not isinstance(name, str) or not name or os.path.basename(name) != name:
        raise BackupError(f"the snapshot manifest names an unusable data file: {name!r}")
    path = os.path.join(snapshot_dir, name)
    if not os.path.isfile(path):
        raise BackupError(f"the snapshot manifest names {name} but it is not there")
    report["data_sha256"] = _file_sha256(path)
    size = os.path.getsize(path)
    if report["data_sha256"] != manifest.get("data_sha256"):
        _record_mismatch(
            report, "data_file", "data_sha256", manifest.get("data_sha256"), report["data_sha256"]
        )
    if size != manifest.get("data_size"):
        _record_mismatch(report, "data_file", "data_size", manifest.get("data_size"), size)
    return path


def _verify_sqlite_copy(
    data_path: str, manifest: Dict[str, Any], report: Dict[str, Any]
) -> None:
    scratch_dir = tempfile.mkdtemp(prefix="lares-verify-")
    try:
        restored_path = os.path.join(scratch_dir, "restore.db")
        _restore_sqlite(data_path, restored_path)
        report["restored"] = True
        connection = sqlite3.connect(restored_path)
        try:
            integrity = _sqlite_integrity(connection)
            if integrity != "ok":
                _record_mismatch(report, "integrity", "integrity_check", "ok", integrity)
            restored_version = _sqlite_schema_version(connection)
            report["schema_version"] = restored_version
            counts, content_hash, table_hashes, _total = _sqlite_metrics(connection)
        finally:
            connection.close()
        _verify_schema(manifest, report, restored_version)
        _verify_migrations(restored_path, report)
        _verify_metrics(manifest, report, counts, content_hash, table_hashes)
    finally:
        shutil.rmtree(scratch_dir, ignore_errors=True)


def _restore_sqlite(data_path: str, restored_path: str) -> None:
    """Copy the snapshot into a scratch database through SQLite itself.

    Opening the file and copying it is the restore we actually want to prove:
    a truncated or hand-edited file fails here, before any table is compared.
    """

    source: Optional[sqlite3.Connection] = None
    destination: Optional[sqlite3.Connection] = None
    try:
        source = sqlite3.connect(
            "file:" + data_path + "?mode=ro", uri=True, timeout=10.0
        )
        destination = sqlite3.connect(restored_path)
        source.backup(destination, pages=256, sleep=0.01)
    except sqlite3.Error as exc:
        raise BackupError(
            f"the snapshot data file is not a readable SQLite database: {exc}"
        ) from exc
    finally:
        if destination is not None:
            destination.close()
        if source is not None:
            source.close()


def _verify_schema(
    manifest: Dict[str, Any], report: Dict[str, Any], restored_version: int
) -> None:
    claimed = manifest.get("schema_version")
    if claimed != restored_version:
        _record_mismatch(
            report, "schema", "schema_version", claimed, restored_version
        )
    from .migrations import SCHEMA_VERSION

    if restored_version > SCHEMA_VERSION:
        _record_mismatch(
            report,
            "schema",
            "schema_version",
            SCHEMA_VERSION,
            restored_version,
        )
    report["pending_steps"] = max(0, SCHEMA_VERSION - restored_version)


def _verify_migrations(restored_path: str, report: Dict[str, Any]) -> None:
    """Run the schema half of ``lares db check`` against the restored copy."""

    from .repository import SqliteRepository

    opened = SqliteRepository(restored_path, apply_migrations=False)
    try:
        status = opened.schema_status()
    finally:
        opened.close()
    drifted = [
        int(row["version"])
        for row in status.get("migrations", [])
        if row.get("checksum") == "drift"
    ]
    if drifted:
        _record_mismatch(
            report,
            "migration",
            "checksum",
            "recorded digests match this build",
            "drifted versions " + ",".join(str(version) for version in drifted),
        )


def _verify_metrics(
    manifest: Dict[str, Any],
    report: Dict[str, Any],
    counts: Dict[str, int],
    content_hash: str,
    table_hashes: Dict[str, str],
) -> None:
    expected_counts = manifest.get("row_counts") or {}
    expected_hashes = manifest.get("table_hashes") or {}
    tables = sorted(set(expected_counts) | set(counts))
    for table in tables:
        if expected_counts.get(table) != counts.get(table):
            _record_mismatch(
                report,
                "table",
                "row_count",
                expected_counts.get(table),
                counts.get(table),
                table=table,
            )
    for table in tables:
        if expected_hashes.get(table) != table_hashes.get(table):
            _record_mismatch(
                report,
                "table",
                "table_hash",
                expected_hashes.get(table),
                table_hashes.get(table),
                table=table,
            )
    if manifest.get("content_hash") != content_hash:
        _record_mismatch(
            report, "table", "content_hash", manifest.get("content_hash"), content_hash
        )
    report["tables_compared"] = len(tables)
    report["rows_compared"] = sum(counts.values())


def _verify_postgres_dump(
    data_path: str,
    manifest: Dict[str, Any],
    report: Dict[str, Any],
    target: Optional[str],
) -> None:
    """Restore the dump into a scratch database and compare the restore.

    ``pg_restore --list`` is not verification: it proves the archive parses,
    not that a row survives. The only honest check is the one the SQLite arm
    makes too — restore the bytes and recompute every number from the result.
    The scratch database is created on the server named by ``target`` and is
    dropped in a ``finally`` block on every path.
    """

    report["restored"] = False
    missing = [
        tool for tool in ("pg_restore", "psql") if shutil.which(tool) is None
    ]
    if missing:
        reason = "missing PostgreSQL client tool(s): " + ", ".join(missing)
        _record_mismatch(
            report,
            "restore",
            "postgres_restore",
            "a scratch restore of the dump",
            reason,
        )
        report["note"] = reason
        return
    if not target or not _is_postgres(target):
        reason = (
            "a postgresql:// --target is required to restore the dump into a "
            "scratch database"
        )
        _record_mismatch(
            report,
            "restore",
            "postgres_restore",
            "a postgresql:// target for the scratch restore",
            reason,
        )
        report["note"] = reason
        return
    try:
        counts, content_hash, table_hashes, restored_version = (
            _pg_metrics_from_dump(data_path, target)
        )
    except Exception as exc:  # any restore failure is a failed verification
        reason = f"the dump could not be restored: {exc}"
        _record_mismatch(
            report,
            "restore",
            "postgres_restore",
            "the dump restores into a scratch database",
            reason,
        )
        report["note"] = reason
        return
    report["restored"] = True
    report["schema_version"] = restored_version
    _verify_schema(manifest, report, restored_version)
    _verify_metrics(manifest, report, counts, content_hash, table_hashes)


def _verify_target(
    manifest: Dict[str, Any], report: Dict[str, Any], target: Optional[str]
) -> None:
    """Refuse a target whose schema does not match the snapshot.

    This runs before the copy is restored. A mismatched target therefore never
    starts a restore, and opening a non-database target produces a normal
    :class:`BackupError` instead of an uncaught ``sqlite3`` exception.
    """

    if not target:
        return
    target = os.fspath(target)
    expected = manifest.get("schema_version")
    label = _target_label(target)
    report["target"] = label

    if _is_postgres(target):
        if manifest.get("kind") != "postgres":
            raise BackupError(
                "a Postgres target cannot receive a SQLite snapshot; point "
                "--target at the restored SQLite file instead"
            )
        # Read through the arm the previous slice added; it moves the password
        # into the child environment, never into argv.
        try:
            version = _pg_schema_version(target)
        except Exception as exc:  # connection and client-tool failures
            raise BackupError(f"cannot read the Postgres target: {exc}") from exc
    else:
        if manifest.get("kind") == "postgres":
            raise BackupError(
                "a Postgres snapshot needs a postgresql:// --target for the "
                "scratch restore, not a SQLite file"
            )
        from .repository import SqliteRepository

        path = _sqlite_path(target)
        if not os.path.exists(path):
            raise BackupError(f"the restore target does not exist: {path}")
        opened = None
        try:
            opened = SqliteRepository(path, apply_migrations=False)
            version = int(opened.schema_version())
        except (sqlite3.Error, OSError) as exc:
            raise BackupError(
                f"the restore target is not a readable SQLite database: {exc}"
            ) from exc
        finally:
            if opened is not None:
                opened.close()

    if version != expected:
        mismatch = _record_mismatch(
            report, "target", "target.schema_version", expected, version
        )
        mismatch["target"] = label
        report["ok"] = False
        raise BackupError(_verify_message(report), result=report)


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
    temporary = os.path.join(
        out_dir, f"{SQLITE_DATA_PREFIX}tmp-{os.getpid()}-{uuid.uuid4().hex[:8]}"
    )
    # ``sqlite3.connect`` would create the file with the process umask (0644 on
    # most hosts), so the copy would be readable for the whole backup on a
    # shared filesystem. Create it private first; SQLite opens the empty file.
    descriptor = os.open(
        temporary, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600
    )
    os.close(descriptor)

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

    # The digest is read from the temporary this call wrote, and it *names* the
    # promoted file, so no later snapshot can make the manifest describe
    # someone else's bytes: the same name always means the same content.
    data_size = os.path.getsize(temporary)
    data_sha256 = _file_sha256(temporary)
    data_name = sqlite_data_name(data_sha256)
    data_path = os.path.join(out_dir, data_name)
    os.replace(temporary, data_path)
    os.chmod(data_path, 0o600)
    manifest = {
        "format": BACKUP_FORMAT,
        "kind": "sqlite",
        "created_at": created_at,
        "created_at_iso": _isoformat(created_at),
        "source": _redact_source(database),
        "schema_version": schema_version,
        "row_counts": row_counts,
        "content_hash": content_hash,
        "table_hashes": table_hashes,
        "wal_lsn": None,
        "data_file": data_name,
        "data_size": data_size,
        "data_sha256": data_sha256,
    }
    return _write_manifest(out_dir, manifest)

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

def _write_manifest(out_dir: str, manifest: Dict[str, Any]) -> Dict[str, Any]:
    manifest = dict(manifest)
    manifest["manifest_hash"] = _manifest_hash(manifest)
    _write_json_atomic(os.path.join(out_dir, MANIFEST_NAME), manifest)
    return manifest

def _manifest_hash(manifest: Dict[str, Any]) -> str:
    payload = json.dumps(
        manifest,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()

def _remove_quietly(path: str) -> None:
    try:
        os.remove(path)
    except OSError:
        pass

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


def _snapshot_postgres(database: str, out_dir: str, created_at: float) -> Dict[str, Any]:
    """Dump the database, then measure the bytes that will be shipped.

    ``pg_dump`` runs against the live database, but ``row_counts``,
    ``content_hash``, ``table_hashes`` and ``schema_version`` are measured
    after restoring that dump into a throw-away database. A write that lands
    between the dump and the manifest therefore cannot make the manifest
    describe rows the dump does not contain. ``wal_lsn``/``wal_lsn_after`` are
    read from the source immediately before and after the dump; they bound the
    dump's WAL window, not the scratch restore.
    """

    pg_dump = shutil.which("pg_dump")
    if pg_dump is None:
        raise BackupError(
            "pg_dump not found: install the PostgreSQL client tools to snapshot "
            "a postgresql:// database"
        )

    out_dir = os.path.abspath(out_dir)
    data_path = os.path.join(out_dir, POSTGRES_DATA_NAME)
    temporary = data_path + f".tmp-{os.getpid()}-{uuid.uuid4().hex[:8]}"
    dsn, env = _pg_connection(database)

    try:
        wal_lsn = _pg_scalar(database, "SELECT pg_current_wal_lsn()::text")
        _pg_run(
            [pg_dump, "-w", "--format=custom", "--file", temporary, dsn],
            env=env,
            what="pg_dump",
        )
        # The LSN after the dump bounds the window the dump can be replayed to;
        # the first one is the safe PITR floor for a physical base backup that
        # started before this snapshot.
        wal_lsn_after = _pg_scalar(database, "SELECT pg_current_wal_lsn()::text")
        row_counts, content_hash, table_hashes, schema_version = (
            _pg_metrics_from_dump(temporary, database)
        )
        # Read the digest from the temporary this call wrote: after the rename a
        # concurrent snapshot into the same --out could have replaced it, and the
        # manifest must describe *this* copy.
        data_size = os.path.getsize(temporary)
        data_sha256 = _file_sha256(temporary)
        os.replace(temporary, data_path)
        os.chmod(data_path, 0o600)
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
        "data_size": data_size,
        "data_sha256": data_sha256,
    }
    return _write_manifest(out_dir, manifest)

def _pg_env() -> Dict[str, str]:
    env = dict(os.environ)
    # libpq can otherwise sit on a password prompt or a stalled TCP connect.
    # Every client invocation also passes -w and a subprocess timeout so a CI
    # or cron drill fails with an error instead of hanging until the RTO fails.
    env.setdefault("PGCONNECT_TIMEOUT", "5")
    return env

def _pg_timeout() -> float:
    raw = os.environ.get("LARES_BACKUP_PG_TIMEOUT", "300")
    try:
        value = float(raw)
    except ValueError:
        value = 300.0
    return value if value > 0 else 300.0

def _pg_run(
    command: Sequence[str], *, env: Dict[str, str], what: str
) -> subprocess.CompletedProcess:
    timeout = _pg_timeout()
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            check=False,
            env=env,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as exc:
        raise BackupError(f"{what} timed out after {timeout:g}s") from exc
    except OSError as exc:
        raise BackupError(f"cannot run {what}: {exc}") from exc
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout or "").strip()
        raise BackupError(f"{what} failed: " + (detail or f"exit {completed.returncode}"))
    return completed

def _pg_connection(database: str) -> Tuple[str, Dict[str, str]]:
    """Return a DSN with the password removed and an env carrying PGPASSWORD.

    libpq reads the password from the environment, so it never appears in
    ``/proc/<pid>/cmdline``. Query-string passwords and percent-encoded
    userinfo passwords are both moved out of argv.
    """

    env = _pg_env()
    parsed = urlsplit(database)
    if parsed.scheme not in ("postgresql", "postgres"):
        return database, env
    netloc = parsed.netloc
    password: Optional[str] = None
    if "@" in netloc:
        userinfo, _, host = netloc.rpartition("@")
        if ":" in userinfo:
            user, _, encoded = userinfo.partition(":")
            password = unquote(encoded)
            userinfo = user
        netloc = f"{userinfo}@{host}" if userinfo else host
    query: List[str] = []
    for part in parsed.query.split("&"):
        if not part:
            continue
        name, separator, value = part.partition("=")
        if name.lower() == "password":
            password = unquote(value) if separator else ""
            continue
        query.append(part)
    if password is not None:
        env["PGPASSWORD"] = password
    dsn = f"{parsed.scheme}://{netloc}{parsed.path}"
    if query:
        dsn += "?" + "&".join(query)
    if parsed.fragment:
        dsn += "#" + parsed.fragment
    return dsn, env

def _pg_with_database(database: str, name: str) -> str:
    parsed = urlsplit(database)
    dsn = f"{parsed.scheme}://{parsed.netloc}/" + quote(name, safe="")
    if parsed.query:
        dsn += "?" + parsed.query
    if parsed.fragment:
        dsn += "#" + parsed.fragment
    return dsn

def _pg_execute(database: str, sql: str, what: str) -> subprocess.CompletedProcess:
    psql = shutil.which("psql")
    if psql is None:
        raise BackupError("psql not found: install the PostgreSQL client tools")
    dsn, env = _pg_connection(database)
    return _pg_run(
        [
            psql,
            "-X",
            "-q",
            "-A",
            "-t",
            "-w",
            "-v",
            "ON_ERROR_STOP=1",
            dsn,
            "-c",
            sql,
        ],
        env=env,
        what=what,
    )

def _pg_create_database(database: str, name: str) -> None:
    _pg_execute(
        _pg_with_database(database, "postgres"),
        f"CREATE DATABASE {_quote_pg(name)}",
        "createdb",
    )

def _pg_drop_database(database: str, name: str) -> None:
    _pg_execute(
        _pg_with_database(database, "postgres"),
        f"DROP DATABASE IF EXISTS {_quote_pg(name)} WITH (FORCE)",
        "dropdb",
    )

def _pg_restore_dump(dump_path: str, database: str) -> None:
    pg_restore = shutil.which("pg_restore")
    if pg_restore is None:
        raise BackupError("pg_restore not found: install the PostgreSQL client tools")
    dsn, env = _pg_connection(database)
    _pg_run(
        [
            pg_restore,
            "-w",
            "--no-owner",
            "--no-privileges",
            "--exit-on-error",
            "--dbname",
            dsn,
            os.fspath(dump_path),
        ],
        env=env,
        what="pg_restore",
    )

def _pg_metrics_from_dump(
    dump_path: str, database: str
) -> Tuple[Dict[str, int], str, Dict[str, str], int]:
    """Measure a dump by restoring it into a scratch database, then drop it."""

    name = "lares_backup_" + uuid.uuid4().hex[:24]
    _pg_create_database(database, name)
    scratch = _pg_with_database(database, name)
    try:
        _pg_restore_dump(dump_path, scratch)
        row_counts, content_hash, table_hashes = _pg_metrics(scratch)
        schema_version = _pg_schema_version(scratch)
        return row_counts, content_hash, table_hashes, schema_version
    finally:
        try:
            _pg_drop_database(database, name)
        except BackupError:
            # Never hide the restore/metrics failure behind cleanup; a leaked
            # empty scratch database is visible in pg_database.
            pass

def _pg_rows(database: str, sql: str) -> List[List[Any]]:
    psql = shutil.which("psql")
    if psql is None:
        raise BackupError("psql not found: install the PostgreSQL client tools")
    dsn, env = _pg_connection(database)
    completed = _pg_run(
        [
            psql,
            "-X",
            "-q",
            "-A",
            "-t",
            "-F",
            "\t",
            "-P",
            "null=\\N",
            "-w",
            "-v",
            "ON_ERROR_STOP=1",
            dsn,
            "-c",
            sql,
        ],
        env=env,
        what="psql query",
    )
    rows: List[List[Any]] = []
    for line in completed.stdout.splitlines():
        if line == "":
            continue
        rows.append(
            [None if value == "\\N" else value for value in line.split("\t")]
        )
    return rows

def _pg_scalar(database: str, sql: str) -> str:
    rows = _pg_rows(database, sql)
    if not rows or not rows[0]:
        return ""
    value = rows[0][0]
    return "" if value is None else value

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
    column_names: Dict[str, List[str]] = {}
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
        column_names[table] = columns
        specs.append((table, columns, primary_key))

    def fetch(table: str, order: Sequence[str]) -> Iterable[Sequence[Any]]:
        # ``row_to_json`` escapes tabs and newlines inside values, so the
        # one-row-per-line psql output survives any payload. JSON null is
        # distinct from the empty string, which plain CSV/un-aligned output
        # cannot promise.
        sql = "SELECT row_to_json(t)::text FROM " + _quote_pg(table) + " AS t"
        if order:
            sql += " ORDER BY " + ", ".join(_quote_pg(name) for name in order)
        rows = []
        for line in _pg_rows(database, sql):
            payload = json.loads(line[0])
            rows.append([payload.get(name) for name in column_names[table]])
        return rows

    counts, content_hash, table_hashes, _total = _metrics(specs, fetch)
    return counts, content_hash, table_hashes


def _quote_pg(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'

def _pg_literal(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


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

def _is_postgres(database: str) -> bool:
    return database.strip().startswith(("postgresql://", "postgres://"))

def _redact_source(database: str) -> str:
    """Keep the manifest useful without a host path or a password in it."""

    if not _is_postgres(database):
        return "sqlite:///" + os.path.basename(_sqlite_path(database))
    parsed = urlsplit(database)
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
    return datetime.datetime.fromtimestamp(
        timestamp, datetime.timezone.utc
    ).isoformat()

def _quote_sqlite(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'
