# ADR 0001 — checksum every applied migration, report drift, never repair

- Status: accepted (lares#224, slice P06a of #8)
- Date: 2026-12-01
- Deciders: Lares Dev Lead (owner), Lares Dev 4 (implementer)
- Reviewed by: both T3 seats on lares#224 (advisory — reviewers record
  findings, they do not decide the ADR)

## Context

`schema_migrations` recorded **when** a step ran, never **what** it ran. A
hand-edited database, a half-applied step and a changed SQL constant all looked
identical to a clean install, and nothing on open told them apart. `#8` owns the
migration engine; this ADR records only the first slice it depends on.

## Decision

1. **Nullable column, added on open.** `schema_migrations` gains
   `checksum TEXT`, added with `ALTER TABLE schema_migrations ADD COLUMN
   checksum TEXT` after a column-inspection guard (`PRAGMA table_info` on
   SQLite, `information_schema.columns` on Postgres). It is additive and
   nullable, so a database created before this change keeps opening.
2. **No `SCHEMA_VERSION` bump.** The column is not a numbered step: `#105`
   owns the version tip and a version number is a forward-only contract. A bump
   here would need SQL text for a `v9` step that does not exist, and would make
   `pending_steps` lie on databases already at the tip.
3. **The hash covers the executed SQL, not the step name or a comment.** Each
   step's statements live in one module constant (`MIGRATION_STEPS`,
   `POSTGRES_MIGRATION_STEPS`); the runner executes that constant and the
   verifier hashes the same constant, so the digest is reproducible. A step
   assembled from several statements hashes their text joined with `"\n"` in
   execution order. The constants are frozen: editing whitespace changes the
   digest and must be treated as a schema change.
4. **Forward-only, no repair.** On open, every row with a non-`NULL` checksum
   is recomputed and compared. A mismatch prints exactly one stderr line —
   `schema drift: version <n> recorded <stored> expected <computed>` — and the
   repository still opens and serves. Nothing is rewritten, no exception is
   raised, and `db check` exits 0.
5. **`NULL` means "applied before this change".** Every row written by v1-v8
   before this slice stays `NULL`; those rows report `unverified`, never
   `drift`, and are never backfilled by opening the database. A version this
   code does not know (a newer tip opened by older code) is `unverified` too,
   because its SQL text cannot be recomputed here.
6. **Guard-skipped statements stay stable.** The `checksum` column's own ALTER
   is guarded, so reopening a database that already has the column skips it and
   must not record or report anything; per-step digests are taken from the step
   constants regardless of which guarded `ALTER` branches ran, so a partially
   migrated database stays `ok` after the guard skips.
7. **Execute first, record second.** The runner executes a step's statements
   and only then inserts its `schema_migrations` row, so a recorded digest
   always describes SQL that actually ran on that database. This is not
   cosmetic: `#224` shipped v5/v6 recording rows without executing their DDL on
   a fresh database, which is why older databases carried digests of DDL they
   never ran. A failure between execute and record leaves the step pending and
   is retried on the next open; a step is never recorded on faith.
8. **`db check` grows one key.** The report keeps `schema_version`,
   `latest_version`, `pending_steps` and `outbox_tables` byte-for-byte and adds
   `"migrations": [{"version": n, "checksum": "ok"|"drift"|"unverified"}]`.

## Consequences

- Drift is visible in logs and in `db check` without changing availability; a
  later slice (`#226`, locking) and `#225` (`plan`/`--json`) build on this.
- The step SQL constants become a de-facto contract: a typo in a constant is a
  schema change that every checksummed database will report as drift.
- Postgres shares the hashing rule and the verdict wording through
  `migration_checksum` / `migration_checksum_verdict` in `lares/repository.py`.

## Alternatives rejected

- **Bump to `SCHEMA_VERSION 9`.** No `v9` step exists, `#105` owns the tip, and
  older databases would see a phantom pending step.
- **Hash the step name or a comment.** A renamed step or a reworded comment
  would produce drift that no database can match; the hash must describe the
  SQL that actually ran.
- **Repair on open.** Auto-healing makes an edited database look clean, destroys
  the only evidence of the edit, and needs a write on a read path.
- **Record the whole SQL blob per row.** Duplicates every step's text in the
  database and makes a one-character fix a data migration.
