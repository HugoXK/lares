"""Consistent SQLite snapshots of a Lares database and their verifier (#64 / P60).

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

``prune`` is the only thing that removes a file from a snapshot directory.
It is off unless asked for (``lares backup prune --prune`` or
``LARES_BACKUP_PRUNE=1``) and never runs as a side effect of ``snapshot``.
Its grace window is measured on the blob's **own mtime**, not on a timestamp
remembered from the promote: a blob promoted five minutes ago is still
untouchable for the full window even when the manifest no longer names it,
because the snapshot that wrote it may be the one in flight. It refuses to
run at all when the authority — ``snapshot.json`` — is missing, unparsable,
or names a file that is not there, so a prune can never run blind.

``verify`` never trusts the manifest: it restores the copy into a scratch
database and recomputes every recorded number, naming the table that differs.

The module is stdlib only.
"""

from __future__ import annotations

import csv
import datetime
import hashlib
import io
import json
import os
import re
import shutil
import sqlite3
import stat
import subprocess
import sys
import tempfile
import time
import uuid
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple
from urllib.parse import unquote, urlsplit

BACKUP_FORMAT = 1

MANIFEST_NAME = "snapshot.json"

SQLITE_DATA_PREFIX = "snapshot-"
SQLITE_DATA_SUFFIX = ".db"

POSTGRES_DATA_PREFIX = "snapshot-"
POSTGRES_DATA_SUFFIX = ".dump"

LOCK_NAME = ".snapshot.lock"

#: A demoted blob is untouchable for one day after the promote that made it
#: unreferenced; the window covers an operator who still holds its manifest and
#: a verify that is already running against that manifest.
DEFAULT_BLOB_GRACE_SECONDS = 24 * 60 * 60.0
#: A crash before the rename leaves a temporary behind; one hour is far longer
#: than any snapshot this module takes and short enough to reclaim disk soon.
DEFAULT_TMP_GRACE_SECONDS = 60 * 60.0
#: A lock older than this is considered abandoned and may be broken.
DEFAULT_LOCK_STALE_SECONDS = 10 * 60.0

_BLOB_NAME = re.compile(r"^snapshot-[0-9a-f]{64}\.(?:db|dump)$")
_TMP_NAME = re.compile(r"^snapshot(?:-|\.dump\.)tmp-[^/]*$")
_MANIFEST_TMP_NAME = re.compile(r"^snapshot\.json\.tmp-[^/]*$")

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
    compared, so a v7 snapshot handed to a v16 database fails here instead of
    halfway through a restore. A Postgres target is read through the arm that
    took the snapshot, password in the environment; a Postgres dump is proven by
    its digest plus ``pg_restore --list``, which needs no server.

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
    if manifest.get("kind") == "postgres":
        _verify_postgres_dump(data_path, report)
    else:
        _verify_sqlite_copy(data_path, manifest, report)
    _verify_target(manifest, report, target)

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
    return (
        f"{where}: manifest says {mismatch.get('expected')!r}, "
        f"the restored copy says {mismatch.get('actual')!r}"
    )


DRILL_FORMAT = 1

#: Targets from the roadmap card (P60): a drill reports the actuals against them.
RTO_TARGET_SECONDS = 3600.0

RPO_TARGET_SECONDS = 300.0

#: Environment names carrying credentials. ``PGPASSWORD`` is the concrete
#: non-``LARES_`` name the Postgres client reads, so it is covered by PASSWORD;
#: URL/DSN catch connection strings that embed a password.
_SECRET_MARKERS = ("URL", "DSN", "KEY", "SECRET", "TOKEN", "PASSWORD")

#: A keys-free restore that hangs is a failure, not a slow success.
RESTORE_TIMEOUT_SECONDS = 300.0


def drill(
    snapshot_dir: Optional[str] = None,
    *,
    database: Optional[str] = None,
    out_dir: Optional[str] = None,
    target: Optional[str] = None,
    report_path: Optional[str] = None,
    now: Optional[float] = None,
) -> Dict[str, Any]:
    """Prove one SQLite snapshot restores, on the clock, and write the artifact.

    ``snapshot_dir`` drills an existing snapshot; ``database`` plus ``out_dir``
    takes a fresh one first and drills that, which is the shape a scheduled
    drill uses. The report is the quarterly artifact the card asks for: restore
    elapsed, rows compared, every mismatch, the RPO actual against the card's
    target, and the outcome of restoring with no key material in the environment
    (this build stores plaintext, so the outcome records the fact instead of
    assuming it; #49's encryption is what will make it a real test).

    ``restore_seconds`` is the scratch restore and comparison, not the runbook's
    RTO; RTO runs from starting a real restore to a clean ``lares db check`` and
    is recorded by the exercise (``rto_measured`` is false here). A Postgres
    snapshot is refused because the verifier only lists the dump and cannot
    prove a restore yet.

    A mismatch does not stop the artifact from being written — the report is
    what the next drill is compared against — but the call still raises
    :class:`BackupError` so a machine check fails on the same fact.
    """

    started = time.monotonic() if now is None else float(now)
    started_wall = time.time() if now is None else float(now)
    if snapshot_dir is None and database is None:
        raise BackupError("a drill needs --snapshot or --database with --out")
    if snapshot_dir is not None and database is not None:
        raise BackupError("a drill takes either --snapshot or --database, not both")
    if database is not None and out_dir is None:
        raise BackupError("a drill from --database also needs --out")

    snapshot_seconds = 0.0
    if database is not None:
        snapshot_started = time.monotonic()
        snapshot(database, out_dir)
        if now is None:
            snapshot_seconds = time.monotonic() - snapshot_started
        snapshot_dir = out_dir
    snapshot_dir = os.path.abspath(os.fspath(snapshot_dir))

    report: Dict[str, Any] = {
        "format": DRILL_FORMAT,
        "ok": False,
        "snapshot": snapshot_dir,
        "kind": None,
        "created_at": None,
        "schema_version": None,
        "manifest_hash": None,
        "data_sha256": None,
        "snapshot_seconds": round(snapshot_seconds, 6),
        "restore_seconds": 0.0,
        "drill_seconds": 0.0,
        # The runbook defines RTO as "start restoring" to "the service serves
        # with lares db check clean". This drill times only the scratch restore
        # and comparison, so it must not report that number as RTO.
        "rto_seconds": None,
        "rto_measured": False,
        "rto_note": (
            "not measured: restore_seconds is the scratch restore and "
            "comparison; RTO runs from starting the real restore to a clean "
            "`lares db check`"
        ),
        "rpo_seconds": 0.0,
        "rto_target_seconds": RTO_TARGET_SECONDS,
        "rpo_target_seconds": RPO_TARGET_SECONDS,
        "within_rto": None,
        "within_rpo": False,
        "restored": False,
        "note": None,
        "tables_compared": 0,
        "rows_compared": 0,
        "pending_steps": 0,
        "restore_without_keys": None,
        "mismatches": [],
        "error": None,
        "report": os.path.abspath(os.fspath(report_path)) if report_path else None,
    }

    manifest = _load_manifest(snapshot_dir)
    report["kind"] = manifest.get("kind") or "sqlite"
    report["created_at"] = manifest.get("created_at")
    report["manifest_hash"] = manifest.get("manifest_hash")

    if report["kind"] == "postgres":
        # #388's verifier only runs ``pg_restore --list`` for a Postgres dump:
        # it never restores into a scratch database or compares rows. A drill
        # built on it would write a green quarterly artifact for a backup that
        # was never restored, so refuse until the verifier proves a restore
        # (``restored`` true and a non-zero row/table comparison).
        reason = (
            "the postgres arm is not drilled in this build: the verifier only "
            "lists the dump, so it cannot prove a restore or compare rows; "
            "drill a SQLite snapshot, or use the physical-backup PITR path in "
            "docs/RUNBOOK-BACKUP.md"
        )
        report["ok"] = False
        report["restored"] = False
        report["note"] = reason
        report["error"] = reason
        created_at = report.get("created_at")
        if isinstance(created_at, (int, float)):
            report["rpo_seconds"] = round(max(0.0, started_wall - float(created_at)), 6)
        report["within_rpo"] = report["rpo_seconds"] <= RPO_TARGET_SECONDS
        if now is None:
            report["drill_seconds"] = round(time.monotonic() - started, 6)
        if report_path:
            _write_report(report_path, report)
        raise BackupError(reason, result=report)

    restore_started = time.monotonic()
    failure_message: Optional[str] = None
    try:
        verification = verify(snapshot_dir, target=target)
    except BackupError as failure:
        verification = failure.result or {
            "ok": False,
            "mismatches": [],
            "rows_compared": 0,
            "tables_compared": 0,
            "restored": False,
            "note": None,
        }
        failure_message = str(failure)
    if now is None:
        report["restore_seconds"] = round(time.monotonic() - restore_started, 6)
    report["schema_version"] = verification.get("schema_version")
    report["data_sha256"] = verification.get("data_sha256")
    report["restored"] = bool(verification.get("restored", False))
    report["note"] = verification.get("note")
    report["tables_compared"] = verification.get("tables_compared", 0)
    report["rows_compared"] = verification.get("rows_compared", 0)
    report["pending_steps"] = verification.get("pending_steps", 0)
    report["mismatches"] = list(verification.get("mismatches", []))
    report["error"] = failure_message
    report["ok"] = (
        bool(verification.get("ok", True))
        and report["restored"]
        and not report["mismatches"]
    )
    report["restore_without_keys"] = _restore_without_keys(snapshot_dir, target)
    report["ok"] = report["ok"] and bool(report["restore_without_keys"]["ok"])

    created_at = report.get("created_at")
    if isinstance(created_at, (int, float)):
        report["rpo_seconds"] = round(max(0.0, started_wall - float(created_at)), 6)
    report["within_rpo"] = report["rpo_seconds"] <= RPO_TARGET_SECONDS
    if now is None:
        report["drill_seconds"] = round(time.monotonic() - started, 6)

    if report_path:
        _write_report(report_path, report)
    if not report["ok"]:
        raise BackupError(
            failure_message or _drill_message(report), result=report
        )
    return report


def _drill_message(report: Dict[str, Any]) -> str:
    """Why the drill failed when verify itself was clean (the keys-free leg)."""

    keys = report.get("restore_without_keys") or {}
    if keys.get("ok"):
        return "drill failed"
    detail = keys.get("error") or "an unknown error"
    return f"drill failed: restoring with no key material failed: {detail}"


def _is_secret_name(name: str) -> bool:
    """True for environment names that can carry a credential.

    The match is deliberately broader than ``LARES_*``: the Postgres client
    reads ``PGPASSWORD``, and connection strings may live in ``DATABASE_URL``.
    Names without URL/DSN/key/secret/token/password are left alone so the child
    still has PATH, PYTHONPATH and the rest of the environment it needs.
    """

    upper = name.upper()
    return any(marker in upper for marker in _SECRET_MARKERS)


def _restore_without_keys(
    snapshot_dir: str, target: Optional[str]
) -> Dict[str, Any]:
    """Restore the snapshot in a subprocess whose environment has no secrets.

    That is a real check, not a slogan: the child process is this build's own
    verifier, so it only passes if the restore path never reads key material.
    The scrubbed names are reported, because "it worked" is worthless unless
    the operator can see what was removed.
    """

    kept = {
        name: value
        for name, value in os.environ.items()
        if not _is_secret_name(name)
    }
    scrubbed = sorted(set(os.environ) - set(kept))
    env = dict(kept)
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env["PYTHONPATH"] = root + (
        os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
    )
    script = (
        "import json, sys\n"
        "from lares.backup import verify\n"
        "report = verify(sys.argv[1], target=(sys.argv[2] or None))\n"
        "print(json.dumps({'ok': bool(report.get('ok')), "
        "'rows_compared': report.get('rows_compared', 0)}))\n"
    )
    try:
        completed = subprocess.run(
            [sys.executable, "-c", script, snapshot_dir, target or ""],
            check=False,
            capture_output=True,
            text=True,
            env=env,
            timeout=RESTORE_TIMEOUT_SECONDS,
        )
    except subprocess.TimeoutExpired:
        return {
            "ok": False,
            "scrubbed": scrubbed,
            "rows_compared": 0,
            "error": f"the keys-free restore did not finish within {RESTORE_TIMEOUT_SECONDS}s",
        }
    if completed.returncode != 0:
        detail = " ".join((completed.stderr or "").split())[-300:]
        return {
            "ok": False,
            "scrubbed": scrubbed,
            "rows_compared": 0,
            "error": detail or f"the keys-free restore exited {completed.returncode}",
        }
    lines = [line for line in completed.stdout.splitlines() if line.strip()]
    try:
        payload = json.loads(lines[-1]) if lines else {}
    except ValueError:
        payload = {}
    return {
        "ok": bool(payload.get("ok")),
        "scrubbed": scrubbed,
        "rows_compared": int(payload.get("rows_compared", 0)),
        "error": None,
    }


def _write_report(report_path: str, report: Dict[str, Any]) -> None:
    """Write the artifact atomically: a half-written report is worse than none."""

    destination = os.path.abspath(os.fspath(report_path))
    directory = os.path.dirname(destination)
    if directory:
        os.makedirs(directory, exist_ok=True)
    temporary = destination + ".tmp"
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(temporary, destination)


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
        # A corrupt copy can raise from the integrity check itself
        # (``database disk image is malformed``) rather than return that text,
        # and one bad page also makes the row walk raise. Both are recorded as
        # the integrity mismatch: the report already carries the recorded
        # ``data_sha256`` that sent the operator here, and a raw traceback would
        # lose it.
        readable = True
        metrics: Optional[Tuple[Any, ...]] = None
        restored_version: Optional[int] = None
        try:
            try:
                integrity = _sqlite_integrity(connection)
                if integrity != "ok":
                    _record_mismatch(
                        report, "integrity", "integrity_check", "ok", integrity
                    )
                restored_version = _sqlite_schema_version(connection)
                report["schema_version"] = restored_version
                metrics = _sqlite_metrics(connection)
            except sqlite3.Error as exc:
                readable = False
                _record_mismatch(
                    report,
                    "integrity",
                    "integrity_check",
                    "ok",
                    f"unreadable: {exc}",
                )
        finally:
            connection.close()
        if readable and restored_version is not None:
            _verify_schema(manifest, report, restored_version)
            _verify_migrations(restored_path, report)
        if metrics is not None:
            counts, content_hash, table_hashes, _total = metrics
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


def _verify_postgres_dump(data_path: str, report: Dict[str, Any]) -> None:
    """A Postgres snapshot is a custom-format dump; prove it is listable."""

    pg_restore = shutil.which("pg_restore")
    if pg_restore is None:
        # "Nothing failed, but nothing was restored either" is not a pass: a
        # report that says ok must rest on a check that actually ran. Record it
        # as a mismatch so verify() raises the documented BackupError and the
        # CLI exits non-zero instead of printing a green it never measured.
        report["restored"] = False
        report["note"] = "pg_restore is not installed; the dump was not listed"
        _record_mismatch(
            report,
            "restore",
            "pg_restore",
            "pg_restore on PATH",
            "not installed",
        )
        return
    listing = subprocess.run(
        [pg_restore, "--list", data_path],
        check=False,
        capture_output=True,
        text=True,
    )
    if listing.returncode != 0:
        detail = " ".join((listing.stderr or "").split())[:200]
        raise BackupError(f"pg_restore cannot read the snapshot dump: {detail}")
    report["restored"] = True
    report["dump_entries"] = sum(
        1 for line in listing.stdout.splitlines() if line and line[0].isdigit()
    )


def _verify_target(
    manifest: Dict[str, Any], report: Dict[str, Any], target: Optional[str]
) -> None:
    """Refuse a snapshot whose schema does not match the database it targets."""

    if not target:
        return
    target = os.fspath(target)
    expected = report.get("schema_version")
    if expected is None:
        expected = manifest.get("schema_version")
    if _is_postgres(target):
        # Read through the arm the previous slice added; password in env only.
        conninfo, password = _pg_split_dsn(target)
        version = _pg_schema_version(conninfo, _pg_env(password))
        if version != expected:
            mismatch = _record_mismatch(
                report, "target", "target.schema_version", expected, version
            )
            mismatch["target"] = _redact_source(target)
        return
    from .repository import SqliteRepository

    path = _sqlite_path(target)
    if not os.path.exists(path):
        raise BackupError(f"the restore target does not exist: {path}")
    opened = SqliteRepository(path, apply_migrations=False)
    try:
        version = int(opened.schema_version())
    finally:
        opened.close()
    if version != expected:
        mismatch = _record_mismatch(
            report, "target", "target.schema_version", expected, version
        )
        mismatch["target"] = os.path.abspath(path)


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
    # Promote and publish under the same lock the sweep deletes under: a sweep
    # that is between its stat pass and its unlinks cannot be interleaved with a
    # manifest that names the path it is about to remove. There is no bounded
    # fallback: a snapshot that cannot get the lock waits, breaking only a
    # stale one, because publishing without it is what lets a sweep remove the
    # blob that ``snapshot.json`` is about to name.
    token = _acquire_lock(
        out_dir,
        now=None,
        stale_seconds=DEFAULT_LOCK_STALE_SECONDS,
        wait_seconds=None,
    )
    if token is None:  # pragma: no cover - ``wait_seconds=None`` cannot time out
        raise BackupError(f"cannot acquire the snapshot lock in {out_dir}")
    try:
        os.replace(temporary, data_path)
        os.chmod(data_path, 0o600)
        return _write_manifest(out_dir, manifest)
    finally:
        _release_lock(out_dir, token)

def postgres_data_name(digest: str) -> str:
    """The content-addressed file name of a Postgres dump blob."""

    return f"{POSTGRES_DATA_PREFIX}{digest}{POSTGRES_DATA_SUFFIX}"


def _pg_split_dsn(database: str) -> Tuple[str, Optional[str]]:
    """Split a libpq URI into a password-free conninfo and the password.

    ``pg_dump``/``psql`` read the password from ``PGPASSWORD``; passing the full
    DSN as an argument would leave ``user:password@host`` readable in
    ``/proc/<pid>/cmdline`` for the lifetime of the child, which is the one
    place a backup tool must not put a credential.
    """

    parsed = urlsplit(database)
    password: Optional[str] = None
    netloc = parsed.netloc
    if "@" in netloc:
        userinfo, _, host = netloc.rpartition("@")
        if ":" in userinfo:
            user, _, raw = userinfo.partition(":")
            password = unquote(raw)
            userinfo = user
        netloc = f"{userinfo}@{host}"
    else:
        netloc = parsed.netloc
    query = parsed.query
    if query:
        pairs = [part for part in query.split("&") if part]
        pairs = [
            part
            for part in pairs
            if part.partition("=")[0].lower() not in ("password", "passfile")
        ]
        query = "&".join(pairs)
    safe = f"{parsed.scheme}://{netloc}{parsed.path}"
    if query:
        safe += "?" + query
    return safe, password


def _pg_env(password: Optional[str] = None) -> Dict[str, str]:
    env = dict(os.environ)
    # psql can otherwise sit on a password prompt forever; a CI or cron drill
    # must fail with an error instead of hanging until the RTO is missed.
    env.setdefault("PGCONNECT_TIMEOUT", "5")
    if password is not None:
        env["PGPASSWORD"] = password
    return env


def _snapshot_postgres(
    database: str, out_dir: str, created_at: float
) -> Dict[str, Any]:
    pg_dump = shutil.which("pg_dump")
    if pg_dump is None:
        raise BackupError(
            "pg_dump not found: install the PostgreSQL client tools to snapshot "
            "a postgresql:// database"
        )

    out_dir = os.path.abspath(out_dir)
    temporary = os.path.join(
        out_dir, f"{POSTGRES_DATA_PREFIX}tmp-{os.getpid()}-{uuid.uuid4().hex[:8]}"
    )
    dsn, password = _pg_split_dsn(database)
    env = _pg_env(password)

    try:
        wal_lsn = _pg_scalar(dsn, "SELECT pg_current_wal_lsn()::text", env)
        completed = subprocess.run(
            [pg_dump, "--format=custom", "--file", temporary, dsn],
            capture_output=True,
            text=True,
            check=False,
            env=env,
        )
        if completed.returncode != 0:
            detail = (completed.stderr or completed.stdout or "").strip()
            raise BackupError(
                "pg_dump failed: " + (detail or f"exit {completed.returncode}")
            )
        # Both LSNs label where the logical dump sits in the WAL stream. They
        # are not a PITR base: a pg_dump archive has no backup_label/control
        # file, so WAL cannot be replayed onto it. Point-in-time recovery needs
        # a physical base backup (pg_basebackup/pgBackRest) plus the WAL archive.
        wal_lsn_after = _pg_scalar(dsn, "SELECT pg_current_wal_lsn()::text", env)
        data_size = os.path.getsize(temporary)
        data_sha256 = _file_sha256(temporary)
        data_name = postgres_data_name(data_sha256)
        data_path = os.path.join(out_dir, data_name)
        # Metrics are read before the dump is promoted: they are database
        # queries that can fail, and a failure here must not leave a published
        # blob that no manifest names. Promotion happens under the sweep lock,
        # below, so the window it holds the lock stays as small as the two
        # filesystem calls it actually covers.
        row_counts, content_hash, table_hashes = _pg_metrics(dsn, env)
        schema_version = _pg_schema_version(dsn, env)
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
        # Named exactly as the card asks: the dump's starting WAL position is
        # recorded for reference. It does not make this logical dump a base for
        # WAL replay; see the PITR section in docs/RUNBOOK-BACKUP.md.
        "wal_lsn": wal_lsn,
        "wal_lsn_after": wal_lsn_after,
        "data_file": data_name,
        "data_size": data_size,
        "data_sha256": data_sha256,
    }
    # Promote and publish under the same lock the sweep deletes under, exactly
    # as the SQLite arm does: a sweep that is between its stat pass and its
    # unlinks cannot be interleaved with a manifest that names the path it is
    # about to remove. There is no bounded fallback — a snapshot that cannot
    # get the lock waits, breaking only a stale one.
    token = _acquire_lock(
        out_dir,
        now=None,
        stale_seconds=DEFAULT_LOCK_STALE_SECONDS,
        wait_seconds=None,
    )
    if token is None:  # pragma: no cover - ``wait_seconds=None`` cannot time out
        _remove_quietly(temporary)
        raise BackupError(f"cannot acquire the snapshot lock in {out_dir}")
    try:
        try:
            os.replace(temporary, data_path)
            os.chmod(data_path, 0o600)
        except Exception:
            _remove_quietly(temporary)
            raise
        return _write_manifest(out_dir, manifest)
    finally:
        _release_lock(out_dir, token)


def _pg_rows(dsn: str, sql: str, env: Dict[str, str]) -> List[List[str]]:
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
            "-P",
            "null=\\N",
            dsn,
            "-c",
            sql,
        ],
        capture_output=True,
        text=True,
        check=False,
        env=env,
    )
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout or "").strip()
        raise BackupError(
            "psql query failed: " + (detail or f"exit {completed.returncode}")
        )
    reader = csv.reader(io.StringIO(completed.stdout))
    return [list(row) for row in reader if row]


def _pg_scalar(dsn: str, sql: str, env: Dict[str, str]) -> str:
    rows = _pg_rows(dsn, sql, env)
    if not rows or not rows[0]:
        return ""
    return rows[0][0]


def _pg_schema_version(dsn: str, env: Dict[str, str]) -> int:
    exists = _pg_scalar(dsn, "SELECT to_regclass('schema_migrations') IS NOT NULL", env)
    if exists not in ("t", "true"):
        return 0
    value = _pg_scalar(
        dsn, "SELECT COALESCE(MAX(version), 0) FROM schema_migrations", env
    )
    return int(value or 0)


def _pg_metrics(
    dsn: str, env: Dict[str, str]
) -> Tuple[Dict[str, int], str, Dict[str, str]]:
    specs: List[TableSpec] = []
    tables = [
        row[0]
        for row in _pg_rows(
            dsn,
            "SELECT table_name FROM information_schema.tables "
            "WHERE table_schema = current_schema() AND table_type = 'BASE TABLE' "
            "ORDER BY table_name",
            env,
        )
    ]
    for table in tables:
        literal = _pg_literal(table)
        columns = [
            row[0]
            for row in _pg_rows(
                dsn,
                "SELECT column_name FROM information_schema.columns "
                "WHERE table_schema = current_schema() "
                f"AND table_name = {literal} ORDER BY ordinal_position",
                env,
            )
        ]
        primary_key = [
            row[0]
            for row in _pg_rows(
                dsn,
                "SELECT kcu.column_name FROM information_schema.table_constraints tc "
                "JOIN information_schema.key_column_usage kcu "
                "ON tc.constraint_name = kcu.constraint_name "
                "AND tc.table_schema = kcu.table_schema "
                "AND tc.table_name = kcu.table_name "
                "WHERE tc.table_schema = current_schema() "
                f"AND tc.table_name = {literal} "
                "AND tc.constraint_type = 'PRIMARY KEY' "
                "ORDER BY kcu.ordinal_position",
                env,
            )
        ]
        specs.append((table, columns, primary_key))

    def fetch(table: str, order: Sequence[str]) -> Iterable[Sequence[Any]]:
        sql = "SELECT * FROM " + _quote_pg(table)
        if order:
            sql += " ORDER BY " + ", ".join(_quote_pg(name) for name in order)
        return _pg_rows(dsn, sql, env)

    counts, content_hash, table_hashes, _total = _metrics(specs, fetch)
    return counts, content_hash, table_hashes


def _quote_pg(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _pg_literal(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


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

def prune(
    out_dir: str,
    *,
    delete: bool = False,
    dry_run: bool = False,
    grace_seconds: Optional[float] = None,
    tmp_grace_seconds: Optional[float] = None,
    stale_lock_seconds: Optional[float] = None,
    now: Optional[float] = None,
) -> Dict[str, Any]:
    """List, and only on request remove, files no manifest can still need.

    ``delete`` is the explicit switch; when it is false this is a report. A
    ``dry_run`` report never unlinks, whatever ``delete`` says. ``out_dir`` is
    resolved and its authority is read **first**: a missing, unparsable, or
    dangling ``snapshot.json`` raises :class:`BackupError` and deletes nothing.

    The grace window is measured from the file's own ``st_mtime``, not from any
    timestamp remembered at promote time. That is deliberate: a snapshot that
    is still being written has a fresh temporary and a freshly promoted blob,
    both younger than the window, so a concurrent sweep cannot delete the dump a
    live run is about to publish even if it has taken the lock over as stale.

    Deleting holds the sweep lock that :func:`snapshot` publishes under, and
    every candidate is re-checked immediately before it is unlinked
    (:func:`_still_reclaimable`): the name is compared with the authority as it
    reads *then*, and the file's mtime is read again, so a blob re-promoted
    after the stat pass is kept. Report-only and ``dry_run`` never take the lock
    over and never remove one: they unlink nothing at all, including a stale
    lock left by a crashed run.

    Only regular files whose names match ``snapshot-<64 hex>.db|.dump`` (blobs),
    ``snapshot[-.]tmp-...`` and ``snapshot.json.tmp-...`` (crash temporaries) are
    ever considered; the manifest, the lock, and the blob the manifest names are
    always kept.
    """

    out_dir = os.path.abspath(os.fspath(out_dir))
    now_value = time.time() if now is None else float(now)
    grace = (
        DEFAULT_BLOB_GRACE_SECONDS
        if grace_seconds is None
        else max(0.0, float(grace_seconds))
    )
    tmp_grace = (
        DEFAULT_TMP_GRACE_SECONDS
        if tmp_grace_seconds is None
        else max(0.0, float(tmp_grace_seconds))
    )
    stale_after = (
        DEFAULT_LOCK_STALE_SECONDS
        if stale_lock_seconds is None
        else float(stale_lock_seconds)
    )

    manifest = _read_authority(out_dir)
    data_file = manifest["data_file"]
    if not os.path.isfile(os.path.join(out_dir, data_file)):
        raise BackupError(
            f"{MANIFEST_NAME} names {data_file}, which is not in {out_dir}; "
            "refusing to prune while the authority is broken"
        )

    report: Dict[str, Any] = {
        "ok": True,
        "dry_run": bool(dry_run),
        "locked": False,
        "candidates": [],
        "deleted": [],
        "skipped": [],
        "grace_seconds": grace,
        "tmp_grace_seconds": tmp_grace,
    }

    # A report must not change the directory, and a stale lock is part of the
    # directory: only a run that deletes takes (or breaks) the lock.
    token: Optional[str] = None
    if delete and not dry_run:
        token = _acquire_lock(
            out_dir, now=now_value, stale_seconds=stale_after, wait_seconds=0.0
        )
        if token is None:
            # A live run owns the directory. Skipping is the safe answer and the
            # caller must not see a failure for a busy backup; the next sweep
            # gets it.
            report["locked"] = True
            return report

    try:
        try:
            names = sorted(os.listdir(out_dir))
        except OSError as exc:
            raise BackupError(f"cannot list {out_dir}: {exc}") from exc
        candidates: List[str] = []
        for name in names:
            if name in (MANIFEST_NAME, LOCK_NAME, data_file):
                continue
            path = os.path.join(out_dir, name)
            try:
                info = os.lstat(path)
            except OSError:
                continue
            if not stat.S_ISREG(info.st_mode):
                continue
            age = now_value - info.st_mtime
            if _BLOB_NAME.match(name):
                if age < grace:
                    continue
            elif _TMP_NAME.match(name) or _MANIFEST_TMP_NAME.match(name):
                if age < tmp_grace:
                    continue
            else:
                continue
            candidates.append(path)
        report["candidates"] = candidates
        if token is not None:
            for path in candidates:
                if not _lock_owned(out_dir, token):
                    # A newer run replaced the lock while this sweep was in its
                    # delete loop: this run is older than the stale threshold and
                    # has been taken over. Stop immediately, keep what is left,
                    # and leave the new owner's lock alone (``_release_lock``
                    # sees it is not ours).
                    report["locked"] = True
                    break
                if not _still_reclaimable(
                    out_dir, path, now=now_value, grace=grace, tmp_grace=tmp_grace
                ):
                    report["skipped"].append(path)
                    continue
                try:
                    os.remove(path)
                except FileNotFoundError:
                    # Another sweep got there first; a sweep is idempotent.
                    continue
                except OSError as exc:
                    raise BackupError(f"cannot remove {path}: {exc}") from exc
                report["deleted"].append(path)
    finally:
        if token is not None:
            _release_lock(out_dir, token)
    return report


def _still_reclaimable(
    out_dir: str, path: str, *, now: float, grace: float, tmp_grace: float
) -> bool:
    """Re-check one candidate immediately before unlinking it.

    The candidate list is a snapshot of the directory taken before the lock was
    held for the whole loop, so it can be wrong by the time a path is reached: a
    snapshot may have re-promoted the same content-addressed name (same bytes,
    fresh mtime) and published a manifest that names it. Both sides of that race
    are closed here — the authority is read again, and the file is measured
    again — and a broken authority keeps the file rather than widening the sweep.
    """

    name = os.path.basename(path)
    if name in (MANIFEST_NAME, LOCK_NAME):
        return False
    window = (
        grace
        if _BLOB_NAME.match(name)
        else tmp_grace
        if _TMP_NAME.match(name) or _MANIFEST_TMP_NAME.match(name)
        else None
    )
    if window is None:
        return False
    try:
        info = os.lstat(path)
    except OSError:
        return False
    if not stat.S_ISREG(info.st_mode):
        return False
    try:
        if _read_authority(out_dir)["data_file"] == name:
            return False
    except BackupError:
        return False
    return (now - info.st_mtime) >= window


def _read_authority(out_dir: str) -> Dict[str, Any]:
    """Read ``snapshot.json``; anything but a usable manifest is an error."""

    path = os.path.join(out_dir, MANIFEST_NAME)
    try:
        with open(path, "r", encoding="utf-8") as handle:
            manifest = json.load(handle)
    except FileNotFoundError:
        raise BackupError(
            f"no {MANIFEST_NAME} in {out_dir}: refusing to prune blind"
        )
    except (OSError, ValueError) as exc:
        raise BackupError(f"cannot read {MANIFEST_NAME} in {out_dir}: {exc}") from exc
    if not isinstance(manifest, dict):
        raise BackupError(f"{MANIFEST_NAME} in {out_dir} is not an object")
    data_file = manifest.get("data_file")
    if not isinstance(data_file, str) or not data_file:
        raise BackupError(f"{MANIFEST_NAME} in {out_dir} names no data_file")
    if os.path.basename(data_file) != data_file:
        raise BackupError(
            f"{MANIFEST_NAME} in {out_dir} names a path, not a file: {data_file!r}"
        )
    return manifest


def _lock_path(out_dir: str) -> str:
    return os.path.join(out_dir, LOCK_NAME)


def _lock_owned(out_dir: str, token: str) -> bool:
    """True while the lock file still holds exactly this run's payload."""

    try:
        with open(_lock_path(out_dir), "r", encoding="utf-8") as handle:
            return handle.read() == token
    except OSError:
        return False


def _acquire_lock(
    out_dir: str,
    *,
    now: Optional[float] = None,
    stale_seconds: float = DEFAULT_LOCK_STALE_SECONDS,
    wait_seconds: Optional[float] = 0.0,
) -> Optional[str]:
    """Create the sweep lock, breaking one only when it is demonstrably stale.

    ``wait_seconds`` is how long to keep retrying against a live holder: zero
    means "give up at once" and ``None`` means "retry until acquired". A
    publisher uses ``None`` because publishing without the lock is worse than
    waiting for a sweep. Returns the payload we wrote (used to release only our
    own lock), or ``None`` when a finite wait elapsed with another run holding
    it.
    """

    path = _lock_path(out_dir)
    deadline = (
        None
        if wait_seconds is None
        else time.monotonic() + max(0.0, float(wait_seconds))
    )
    while True:
        moment = time.time() if now is None else now
        payload = f"{os.getpid()} {moment:.3f}\n"
        try:
            descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError:
            if _lock_is_stale(path, now=moment, stale_seconds=stale_seconds):
                try:
                    os.unlink(path)
                except FileNotFoundError:
                    continue
                except OSError:
                    pass
                else:
                    continue
            if deadline is not None and time.monotonic() >= deadline:
                return None
            time.sleep(0.02)
            continue
        except OSError as exc:
            raise BackupError(f"cannot take the prune lock in {out_dir}: {exc}") from exc
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(payload)
        return payload


def _lock_is_stale(path: str, *, now: float, stale_seconds: float) -> bool:
    """The lock's own timestamp decides; its mtime is only a fallback."""

    try:
        with open(path, "r", encoding="utf-8") as handle:
            parts = handle.read().split()
        stamp = float(parts[1])
    except (OSError, IndexError, ValueError):
        try:
            stamp = os.stat(path).st_mtime
        except OSError:
            return False
    return (now - stamp) >= stale_seconds


def _release_lock(out_dir: str, payload: str) -> None:
    """Remove the lock only when it is still ours (a takeover may have replaced it)."""

    path = _lock_path(out_dir)
    try:
        with open(path, "r", encoding="utf-8") as handle:
            if handle.read() != payload:
                return
        os.unlink(path)
    except OSError:
        pass
