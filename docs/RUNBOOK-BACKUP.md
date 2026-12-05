# Runbook: backup, point-in-time recovery, and DR drills

This is the operator procedure for #64. The executable parts live in
`lares/backup.py`; this page is the part a human follows at 03:00, when the
database is down and nobody wants to read Python.

**Targets**

| Measure | Target | How it is met |
| --- | --- | --- |
| RTO (restore to serving) | **<= 1 hour** | verified snapshot + scratch restore + smoke test; the drill records the measured restore time |
| RPO (acceptable data loss) | **<= 5 minutes** | Postgres: continuous WAL archiving with `archive_timeout = 60s`. SQLite: a snapshot every 5 minutes |
| Drill cadence | quarterly, and after any schema or restore-tool change | `lares backup drill` writes the artifact |

RPO is a property of the *schedule*, not of the snapshot command. A SQLite
snapshot taken once a day has a one-day RPO even though `verify` passes.

## What a snapshot contains

`lares backup snapshot` writes a directory:

```
<out>/
  snapshot.json      # manifest, mode 0600
  snapshot.db        # SQLite only, mode 0600
  snapshot.dump      # Postgres only (pg_dump custom format), mode 0600
```

The manifest records:

- `created_at` (epoch seconds) and `created_at_iso`;
- `source` (a Postgres password is replaced with `***`);
- `schema_version` read from the copy, not from the live database;
- `row_counts` for every base table, including `schema_migrations`;
- `content_hash`: SHA-256 over the ordered `(table, id, updated_at)` rows,
  using the primary key and the table's `updated_at` (or `created_at`) column;
- `table_hashes`: per-table SHA-256 over the full ordered rows. This is the
  extension that lets `verify` name a table whose `text` column was edited but
  whose id/timestamp did not change;
- `wal_lsn` and `wal_lsn_after` (Postgres only);
- `data_file`, `data_size`, `data_sha256`;
- `manifest_hash`, SHA-256 over the canonical manifest JSON excluding itself.

`verify` recomputes `manifest_hash` first. Editing `row_counts` in
`snapshot.json` to hide a truncated restore is therefore a failure, not a
workaround. Keep the manifest with the data file; a data file without its
manifest cannot be verified.

### Postgres snapshots are logical, not PITR base backups

`lares backup snapshot --database postgresql://...` runs
`pg_dump --format=custom`. It is a consistent logical copy for DR and
row-level recovery, and it can be restored with `pg_restore`. It is **not** a
physical base backup and WAL cannot be replayed onto it.

PITR uses `pg_basebackup` plus the WAL archive, as described below. The
manifest's `wal_lsn` is sampled immediately before `pg_dump` and
`wal_lsn_after` immediately after; they bracket the dump. Use them as a
lower/upper bound when choosing a recovery target, not as proof that the
logical dump contains every transaction through that LSN.

## Taking snapshots

### SQLite

```bash
install -d -m 0700 /srv/lares/backups
lares backup snapshot \
  --database "sqlite:///srv/lares/lares.db" \
  --out "/srv/lares/backups/$(date -u +%Y%m%dT%H%M%SZ)"
```

The command uses `sqlite3.Connection.backup`, never `cp`. A raw copy of a live
WAL database can capture a half-written page; the online-backup API holds the
right locks and restarts if a writer changes a page while it copies.

Cron every five minutes (adjust the path and retention):

```cron
*/5 * * * * /usr/local/bin/lares backup snapshot --database "sqlite:///srv/lares/lares.db" --out "/srv/lares/backups/$(date -u +\%Y\%m\%dT\%H\%M\%SZ)" >>/var/log/lares-backup.log 2>&1
```

Prune only after the newest snapshot verifies. Keep at least 48 hours locally
and copy encrypted snapshots off the host; a backup on the same disk as the
database is not a backup.

### Postgres

```bash
lares backup snapshot \
  --database "$LARES_DATABASE_URL" \
  --out "/srv/lares/backups/pg-$(date -u +%Y%m%dT%H%M%SZ)"
```

Requirements: `pg_dump` and `psql` on `PATH` (matching or newer than the
server), and a DSN whose password is available to the process (in the URL,
`PGPASSWORD`, or `.pgpass`). The command fails if `pg_current_wal_lsn()` cannot
be read; without an LSN the snapshot cannot be tied to a PITR window.

Run logical snapshots at a quiet point when practical. The dump is consistent,
but `row_counts` and `content_hash` are sampled after the dump; a busy database
can make the manifest's counts differ from the dump and cause `verify` to fail
honestly. If that happens, retry at a quiet point or during a maintenance
window; do not loosen the comparison.

## Verify a snapshot

`verify` never trusts the source directory. For SQLite it copies the data file
to a temporary scratch database, runs `PRAGMA integrity_check`, opens the
scratch file through `SqliteRepository` with migrations disabled (the same
schema report `lares db check` prints), then recomputes every count and hash.
For Postgres it creates a scratch database with `createdb`, restores the dump
with `pg_restore`, compares, and drops the scratch database.

```bash
lares backup verify --snapshot /srv/lares/backups/20261205T080000Z
```

Successful output is a JSON object with `"ok": true`, `"mismatches": []`,
`"rows_compared"`, `"tables_compared"`, `"schema_version"`, and timings. A
failure exits non-zero and names the table and both row counts, for example:

```
table 'messages' row count differs: manifest 18422, restored 18421
table 'messages' content hash differs (manifest 18422 rows, restored 18421 rows)
```

A manifest-hash failure means the manifest was edited; discard that directory
and restore an older snapshot. A schema-version failure means the snapshot and
the code (or the scratch target) disagree; do not "fix" it by deleting rows.

### Postgres scratch target

The stored `source` is redacted, so `verify` needs a usable DSN for the
scratch database. Set `LARES_RESTORE_DSN` to a DSN with `CREATEDB` (or use the
same DSN and let `createdb` create a temporary database):

```bash
LARES_RESTORE_DSN="$LARES_DATABASE_URL" \
  lares backup verify --snapshot /srv/lares/backups/pg-20261205T080000Z
```

`verify` creates a database named `lares_restore_<random>`, restores with
`--no-owner --no-privileges`, compares, and drops it. It never restores over
the live database. If `createdb`/`pg_restore` are absent it fails with the
missing tool name rather than claiming success.

## Restore: SQLite

1. Stop the service so nothing writes during the swap.
2. Verify the chosen snapshot (this only writes a temp file):

   ```bash
   lares backup verify --snapshot /srv/lares/backups/20261205T080000Z
   ```

3. Preserve the damaged database for forensics; do not delete it:

   ```bash
   mv /srv/lares/lares.db      /srv/lares/lares.db.broken.$(date -u +%s)
   rm -f /srv/lares/lares.db-wal /srv/lares/lares.db-shm
   ```

4. Install the snapshot data file as the live database:

   ```bash
   install -m 0600 \
     /srv/lares/backups/20261205T080000Z/snapshot.db \
     /srv/lares/lares.db
   ```

5. Run the schema check and a read smoke test, then start the service:

   ```bash
   LARES_DATABASE_URL="sqlite:///srv/lares/lares.db" lares db check
   LARES_DATABASE_URL="sqlite:///srv/lares/lares.db" lares db stats
   ```

6. Immediately take a fresh snapshot and verify it. The restored database is
   the new baseline; the old chain ends at the restore point.

If the chosen snapshot is older than five minutes, the gap is unrecoverable in
SQLite: there is no WAL archive to replay. Record the actual loss window in the
incident and adjust the snapshot schedule if it exceeded the RPO.

## Restore: Postgres PITR (base backup + WAL replay)

PITR is physical. It needs a base backup taken **before** the target time and a
continuous archive of WAL segments covering the interval. A logical
`snapshot.dump` cannot be used for this; it is for the verified-DR path.

### One-time archive configuration

In `postgresql.conf` (or a drop-in):

```conf
wal_level = replica
archive_mode = on
archive_command = 'test ! -f /srv/lares/wal/%f && cp %p /srv/lares/wal/%f'
archive_timeout = 60s
```

`archive_timeout = 60s` bounds the RPO when the write rate is low: a segment is
archived at least once a minute even if it is not full. Keep
`synchronous_commit = on` (the default) unless the application has explicitly
accepted loss on a primary crash.

Reload, then confirm archiving works:

```bash
psql -c "SELECT pg_reload_conf();"
psql -c "SELECT pg_switch_wal();"
ls -l /srv/lares/wal/
```

Monitor `pg_stat_archiver.failed_count` and `last_failed_time`; a silently
broken archive turns the RPO promise into a lie. Managed Postgres (RDS,
Cloud SQL, etc.) exposes the same concept under "point-in-time recovery"; use
the provider's console and skip the shell commands, but still run the restore
drill against a restored instance.

### Base backup

```bash
install -d -m 0700 /srv/lares/basebackups
pg_basebackup \
  -h "$PGHOST" -p "${PGPORT:-5432}" -U "$PGUSER" \
  -D "/srv/lares/basebackups/$(date -u +%Y%m%dT%H%M%SZ)" \
  -Fp -Xs -P
```

Take one at least daily, and immediately before any planned migration. The
backup directory must be on storage that survives the database host.

### Restore to a point in time

The following is destructive to `$PGDATA`. Confirm the path three times.

1. Stop the server and preserve the old data directory:

   ```bash
   systemctl stop postgresql
   mv "$PGDATA" "$PGDATA.broken.$(date -u +%s)"
   install -d -o postgres -g postgres -m 0700 "$PGDATA"
   ```

2. Copy the newest base backup that predates the target:

   ```bash
   cp -a /srv/lares/basebackups/20261205T000000Z/. "$PGDATA"/
   chown -R postgres:postgres "$PGDATA"
   chmod 0700 "$PGDATA"
   ```

3. Tell Postgres where the WAL is and where to stop. Create
   `recovery.signal` (its presence makes this a recovery, not a standby):

   ```bash
   touch "$PGDATA/recovery.signal"
   cat >> "$PGDATA/postgresql.auto.conf" <<'EOF'
restore_command = 'cp /srv/lares/wal/%f %p'
recovery_target_lsn = '0/16B3748'
recovery_target_action = 'promote'
EOF
   ```

   Use `recovery_target_time = '2026-12-05 08:00:00+08'` instead of
   `recovery_target_lsn` when the incident is described in wall-clock time.
   `recovery_target_inclusive` defaults to `on`; leave it unless you have a
   reason to exclude the target record. If the target is in a timeline that
   forked, add `recovery_target_timeline = 'latest'`.

4. Start and watch the log:

   ```bash
   pg_ctl -D "$PGDATA" -l /var/log/postgresql/restore.log start
   tail -f /var/log/postgresql/restore.log
   ```

5. Confirm recovery finished and the server promoted:

   ```bash
   psql -c "SELECT pg_is_in_recovery();"          # must be f
   psql -c "SELECT timeline_id FROM pg_control_checkpoint();"
   psql -c "SELECT pg_last_wal_replay_lsn();"
   ```

   `pg_last_wal_replay_lsn()` must be at least the target LSN (or the target
   time must be inside the replayed range). If the log says
   `recovery stopping before ...`, the archive is short: do not promote and
   pretend; find the missing segment or accept a later, worse RPO.

6. Run the application checks, then take a fresh base backup and a fresh
   logical snapshot:

   ```bash
   LARES_DATABASE_URL="$LARES_DATABASE_URL" lares db check
   lares backup snapshot --database "$LARES_DATABASE_URL" --out /srv/lares/backups/pg-post-restore-$(date -u +%s)
   lares backup verify --snapshot /srv/lares/backups/pg-post-restore-<stamp>
   ```

Do not replay WAL onto a data directory that was already promoted; start from
a base backup again. If you must reuse the old directory, run `pg_rewind`
first and understand its timeline requirements.

## Where the keys live

The database is not the only state. A restore that ignores this section will
come up "healthy" and then reject every session or call every provider with a
missing key.

| Secret | Where it lives | Effect of a restore |
| --- | --- | --- |
| `LARES_TOKEN` | environment / secret manager | static bearer token; absent means those clients get 401 (or auth is disabled if nothing else is configured) |
| `LARES_AUTH_SECRET` | environment / secret manager | HMAC key for `v1.*` session tokens; absent invalidates every existing session |
| `LARES_MODEL_API_KEY`, `LARES_MODEL_FALLBACK_API_KEY`, `LARES_EMBEDDING_API_KEY` | environment / secret manager | provider and embedding calls fail until re-injected |
| `LARES_STRIPE_WEBHOOK_SECRET` | environment / secret manager | Stripe webhook signatures fail until re-injected |
| `LARES_OTLP_HEADERS` | environment / secret manager | trace export may carry a bearer token; re-inject it |
| `api_keys.key_hash` | **database** | hashes keep verifying after restore; no env secret is needed for that check |
| `webhook_endpoints.secret` | **database**, plaintext | outbound webhook signing keeps working; this is why backups are sensitive (ADR 0006) |
| message text, memories, events, idempotency responses | **database** | personal data; encrypt backups and treat a restored copy as production data |

`api_keys.key_hash` is a verifier, not the key: a database leak does not hand
an attacker usable API keys, but a backup still carries webhook signing
secrets and personal data.

### Documented failure mode: restore without keys

`lares backup drill` deliberately performs a second verification with
`LARES_AUTH_SECRET` and `LARES_TOKEN` removed and records the outcome under
`restore_without_keys`. That pass proves the *data* is readable without the
external keys. It does not prove the service is safe to expose in that state.

What happens on a real keyless restore:

- The database opens; `PRAGMA integrity_check`, schema check, counts, and
  hashes all pass. Data is not encrypted with those keys.
- Existing `v1.*` session tokens fail HMAC verification -> users must
  re-authenticate (OIDC or API key).
- API keys whose hashes are in `api_keys` still verify against the stored
  hash; that check does not need an environment secret. Whether a deployment
  has the API-key store wired into its auth path is a separate configuration
  question.
- Outbound webhook signing still works from `webhook_endpoints.secret`.
- Model, embedding, and Stripe calls fail until their keys are re-injected.
- **Danger:** if neither `LARES_TOKEN` nor `LARES_AUTH_SECRET` is set and no
  OIDC verifier is configured, authentication is disabled. The server serves
  the `local`/`default` principal and refuses a non-loopback bind unless
  `--allow-unauthenticated-public` is passed. Never pass that flag on a
  restored instance. Start it on loopback, inject the keys, then bind
  publicly.

If `LARES_AUTH_SECRET` is permanently lost, rotate it: all sessions become
invalid, but the data is intact and API-key hashes still verify. If a webhook
signing secret is lost, rotate it at the endpoint and accept that in-flight
signatures fail verification. Losing a provider key is an availability
incident, not a data-loss incident; restore it from the secret manager, never
from the backup.

## DR drills

Run quarterly, and after any schema migration or change to the restore tooling:

```bash
lares backup drill \
  --snapshot /srv/lares/backups/20261205T080000Z \
  --report /srv/lares/drills/2026-Q4.json
```

The report contains:

- `ok`, `error`, `mismatches`;
- `restore_elapsed_seconds`, `verify_elapsed_seconds`,
  `total_elapsed_seconds`;
- `rows_compared`, `tables_compared`;
- `manifest_hash` (ties the report to the exact manifest that was tested);
- `restore_without_keys` with `ok`, `keys_removed`, and a detail string;
- `rto_target_seconds` (3600) and `rpo_target_seconds` (300).

The CLI must exit non-zero when `report["ok"]` is false. A drill that only
prints a warning is not a gate. Keep the reports for at least a year; trend
`restore_elapsed_seconds` against the one-hour RTO and investigate a jump
before it becomes an outage.

A useful drill also restores into an isolated host and performs one real read
(`lares db stats`, a `/v1/...` health request, or a read-only query). The
scratch restore proves the bytes; the smoke test proves the service can use
them.

## Encryption and retention

- Encrypt snapshots before they leave the host, for example:

  ```bash
  tar -C /srv/lares/backups -czf - 20261205T080000Z \
    | age -r "$BACKUP_AGE_RECIPIENT" \
    > /srv/lares/offsite/20261205T080000Z.tar.gz.age
  ```

- Keep the decryption identity in the secret manager, never beside the
  backups.
- Use object-lock/immutability where available; ransomware that can rewrite
  the backup server defeats the RPO.
- Test decryption during the drill. An encrypted backup nobody can open is a
  deletion with extra steps.
- Retain at least 48 hours of five-minute snapshots, daily base backups for 30
  days, and monthly archives for a year, unless a stricter policy applies.
- Delete expired snapshots only after a newer snapshot verifies.

## Failure modes and first response

| Symptom | Meaning | First action |
| --- | --- | --- |
| `pg_dump not found` | client tools absent | install `postgresql-client` on the backup host |
| `psql query failed` / auth error | DSN or `PGPASSWORD`/`.pgpass` wrong | fix credentials; do not put the password in the manifest |
| `manifest hash mismatch` | manifest edited or corrupted | discard the directory, restore the previous snapshot, investigate |
| `schema version mismatch` | snapshot and code/target disagree | deploy the matching release or use the snapshot's release; never delete migration rows |
| `table '...' row count differs` | truncated/corrupted restore | try another snapshot; do not serve this one |
| `table '...' content hash differs` | payload changed after snapshot | treat as corruption/tamper; restore another snapshot |
| `data_sha256` mismatch | data file changed or truncated | do not use; compare with the offsite copy |
| `recovery stopping before ...` | WAL archive gap | find the missing segment; if none, accept the older recovery point and record the RPO breach |
| `pg_is_in_recovery()` stays `t` | recovery target not reached / archive short | read the restore log; do not promote a server that has not reached the target |

RTO starts when the incident is declared, not when the restore command starts.
The measured `restore_elapsed_seconds` is the database portion; add service
startup, DNS/traffic cutover, and smoke-test time when judging the one-hour
target.

## CLI wiring contract

The functions are deliberately CLI-agnostic so the command surface can be
wired without importing a parser from this module:

- `snapshot(database, out_dir, *, now=None) -> dict` ->
  `lares backup snapshot --database <url|path> --out <dir>`
- `verify(snapshot_path) -> dict` ->
  `lares backup verify --snapshot <dir|snapshot.json>`
- `drill(snapshot_path, report_path) -> dict` ->
  `lares backup drill --snapshot <dir> --report <file>`
- `BackupError` -> print `str(exc)` on stderr and exit `1`; `verify` attaches
  `.result` for `--json` output. For `drill`, exit `0` only when
  `report["ok"]` is true, `1` otherwise.
