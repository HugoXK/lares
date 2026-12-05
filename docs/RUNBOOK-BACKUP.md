# Backup and disaster-recovery runbook

What to do before, during and after a restore: how to take a backup, how to
prove it, how a drill is recorded, and what is different when the keys are gone.
The commands here are the ones in this repository; nothing in this file needs a
service provider.

**Targets.** RTO ≤ 1 hour and RPO ≤ 5 minutes. RTO is the time from "we start
restoring" to "the service serves with `lares db check` clean". RPO is how much
recent data the newest verified backup can lose, i.e. the age of the snapshot at
the moment of the incident, not the schedule you meant to keep.

**Owner and cadence.** A quarterly drill, with a named owner for the quarter.
The drill writes the artifact that the restore time and RPO actual come from; a
quarter with no artifact is a quarter with no evidence. RTO itself is measured
by the exercise (or the incident) from the start of the real restore to a clean
`lares db check`, because the drill only times a scratch restore.

## What a backup is

A snapshot is one directory: `snapshot.json` (the manifest) plus the data file.

- SQLite: `snapshot-<sha256>.db`, copied through SQLite's online-backup API —
  never a file copy of a live database.
- Postgres: `snapshot-<sha256>.dump`, a `pg_dump --format=custom` logical dump,
  with the current WAL position recorded as `wal_lsn` for reference. This dump
  restores to dump time only; it is not a physical base backup and WAL cannot be
  replayed onto it (see PITR below).

The data file is content-addressed: the digest in its name is the `data_sha256`
the manifest records, and the manifest is written after the blob, so a manifest
can never name bytes another snapshot replaced underneath it. Read the name from
`snapshot.json`'s `data_file` rather than assuming one — a directory written by
an older build still holds `snapshot.db`, and it stays valid.

The manifest records the format, the source redacted to scheme and basename, the
schema version, per-table row counts, a per-table row hash, a content hash over
`(table, id, timestamp)` and the SHA-256 of the data file. The manifest itself is
hashed too, so a hand-edited manifest shows up instead of being trusted.

A snapshot carries what the database carries: outbound webhook signing secrets
live in `webhook_endpoints.secret` and are stored in the clear because signing
needs the key, not a verifier (ADR 0006). Encrypt the backup medium and treat a
restore target with the same care as the token store.

## Taking a backup

SQLite:

```bash
lares backup snapshot --database sqlite:////var/lib/lares/lares.db \
  --out /backups/$(date -u +%Y-%m-%dT%H%M)
```

Postgres (the arm that produces the `.dump` blob and the `wal_lsn`):

```bash
lares backup snapshot --database "$LARES_DATABASE_URL" --out /backups/2026-12-05
```

Keep the snapshot directories off the host that runs the database. The backup
schedule, retention and offsite copies are deliberately not automated here: the
card that owns them is separate, and a runbook that half-does them is worse than
one that says so.

## Proving a backup restores

```bash
lares backup verify --snapshot /backups/2026-12-05 --target /var/lib/lares/lares.db
```

For a SQLite snapshot, `verify` restores the copy into a scratch database (a
temp SQLite file), never over the source, and then:

1. runs `PRAGMA integrity_check` on the restored copy;
2. compares the recorded schema version and the migration digests against this
   build (`lares db check`'s schema half);
3. recomputes every manifest number from the restored rows — per-table row
   counts, per-table hashes, the content hash — and names the table that differs.

For a Postgres snapshot this build only runs `pg_restore --list` and checks the
dump's digest; it does not restore into a scratch database or compare rows. Do
not read `restored` as a restore proof for Postgres until that arm lands.

A `--target` whose schema version is not the snapshot's is refused before a
restore starts. To move a snapshot to a newer build: restore it, run the
migrations with `lares db migrate`, then verify again. A Postgres target is
checked for its schema version only (through `psql`); it does not make the dump a
restore proof. Use `lares db check` against the restored instance for the full
check.

A verify that fails is an incident, not a warning: take a fresh snapshot,
verify it, and record both.

## The quarterly drill

```bash
lares backup drill --snapshot /backups/2026-12-05 \
  --report /var/lib/lares/reports/2026-Q4-drill.json
```

or, taking the snapshot as part of the drill:

```bash
lares backup drill --database sqlite:////var/lib/lares/lares.db \
  --out /backups/drill-2026-Q4 --report /var/lib/lares/reports/2026-Q4-drill.json
```

The drill certifies SQLite snapshots. A `kind: postgres` snapshot is refused in
this build with `BackupError`, because the Postgres verifier only lists the dump
and cannot prove a restore; if `--report` is given, the artifact still lands with
`ok: false`, `restored: false` and a `note` saying the Postgres arm is not
drilled.

The artifact is the quarterly input. It records:

- `restore_seconds` (the scratch restore and comparison, on the clock) and
  `snapshot_seconds` when the drill took the snapshot itself;
- `restored` and `note`, copied from the verifier: for SQLite this says the
  scratch restore happened, and why it did not when the leg failed;
- `rto_seconds` is `null` with `rto_measured: false` and an `rto_note`: the
  drill does not measure the runbook's RTO (start the real restore → the service
  serves with `lares db check` clean). `restore_seconds` is a lower bound;
  record the real RTO from the exercise;
- `rpo_seconds` and `within_rpo` against the 300 s target;
- `rows_compared`, `tables_compared`, `schema_version`, `pending_steps`;
- `mismatches`, each naming the table and the fact that differs;
- `restore_without_keys`: the result of restoring the snapshot in a subprocess
  whose environment has every URL/DSN/key/secret/token/password variable removed
  (`LARES_DATABASE_URL` and `PGPASSWORD` included, not only `LARES_*`), plus the
  list of names that were removed. This build stores plaintext, so today it
  succeeds — that is the recorded fact, not an assumption. #49's encryption is
  what makes the same field a real key-custody test.

A drill that fails still writes the artifact (the next drill is compared against
it) and exits non-zero. Treat `ok: false` as a broken backup: do not wait for
the quarterly report to start fixing it.

The SQLite drill is safe to run against production only because it restores into
a scratch copy; still run it from an isolated host so a full disk or a stray
`rm` cannot reach the live database.

## Point-in-time recovery (Postgres)

A snapshot taken by this repository is **logical only**: `snapshot.dump` is a
`pg_dump --format=custom` archive. Restoring it reproduces the database as of the
dump, not the WAL history around it. It carries no cluster control file,
`backup_label` or system identifier, so WAL from the source cluster cannot be
replayed onto it. `wal_lsn` records where the dump started; it is a label, not a
PITR base.

PITR therefore needs a separate physical base backup plus a WAL archive. Use the
provider's managed backup/PITR, or take a base backup with `pg_basebackup` (or
pgBackRest) and configure `archive_command` (or the equivalent) on the primary.
See the Postgres section of [OPERATIONS.md](OPERATIONS.md#postgres) for where
this deployment's physical backup and PITR policy is configured; confirm the
archive is moving segments before you rely on it.

To restore the logical snapshot to its dump time (a consistent restore point,
not a PITR):

1. Stop the service. Take the failed instance out of the pool; do not restart it
   "to see".
2. Create an empty database on a running target server and restore the dump into
   it: `createdb "$RESTORE_DB"` then
   `pg_restore --clean --if-exists --no-owner -d "$RESTORE_DSN" "$BLOB"` where
   `BLOB=$(python -c 'import json,sys;print(json.load(open(sys.argv[1]))["data_file"])' snapshot.json)`.
   That populates a database, not `PGDATA`, and does not enable WAL replay.
3. Run `lares db migrate` if the restored copy predates this build, then
   `lares db check` against the restored instance before pointing traffic at it.
   Spot-check row counts for the busiest tables.
4. Take a fresh snapshot immediately after the restore: this restore becomes the
   next recovery point.

For a real point-in-time restore, follow the physical-backup procedure of your
provider/tool: restore the base backup into `PGDATA`, set `restore_command` and
`recovery_target_time` (with `recovery_target_action = 'promote'` on PG12+),
start the instance, and watch for `recovery stopping before ...` / `database
system is ready to accept connections`. A missing WAL segment in the log is an
archiving gap: record it, restore to the last available point, and note the
shortened RPO in the incident. After either kind of restore, run `lares db
check` before traffic reaches the instance.

## Keys

- `LARES_EVIDENCE_KEY` signs evidence bundles. It is not needed to read or
  restore the database; the drill's keys-free leg proves that today.
- Database credentials are deployment secrets, never inside a snapshot.
- Webhook signing secrets are inside the database (`webhook_endpoints.secret`),
  so a restored database can sign again without an external key — which is also
  why the backup medium must be encrypted.
- Key custody — split storage, rotation, and the recovery test — is #49 and is a
  hard dependency of encrypting backups. Back the keys up through that path, not
  through the database backup.

## Restoring without keys (documented failure mode)

Today, a data restore without any key material succeeds: the store is plaintext,
and `restore_without_keys.ok` in the drill artifact says so. Once #49 lands,
that same field must turn `false` with a message that names the missing key, and
the service must refuse to serve rather than start with unreadable rows. The
runbook is written for that world now so the drill is already asking the
question: **a backup you cannot decrypt without a key you also did not back up
is not a backup.**

## Failure modes

| Symptom | Cause | Action |
| --- | --- | --- |
| `verify` names one table and a row count | snapshot was truncated or edited after it was taken | take a fresh snapshot; treat the old one as unusable |
| `manifest_hash` mismatch | `snapshot.json` was edited by hand | do not trust any number in it; take a fresh snapshot |
| `no pg_restore is installed` | the Postgres arm was checked without `pg_restore` | only the dump digest was checked; install the client tools if you need to inspect the dump |
| `backup drill` refuses a `kind: postgres` snapshot | this build has no Postgres restore-and-compare proof | drill SQLite; use the physical-backup/PITR path for Postgres |
| `restore_seconds` is close to or over 1 h | restore path has grown / cold cache / slow disk | fix the slow half; record the real RTO from the exercise |
| WAL segment missing | archiving gap | restore to the last available point and record the shortened RPO |
| keys-free restore fails after #49 | key custody gap | stop; recover the key through #49's path; do not restore a target you cannot decrypt |
