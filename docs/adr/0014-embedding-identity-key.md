# 14. A stored vector carries its identity: tenant, relic, model

Date: 2026-12-10 · Card: #16 / #623 · Status: accepted

## The problem

`memory_embeddings` was keyed by `memory_id` alone, with `model` as an
attribute. Two consequences, both silent:

- Swapping the embedding provider overwrote the old vector with a vector from
  an incompatible space, or the dimension guard refused the write and the relic
  kept a stale vector forever. Either way one relic held one vector, and the
  vector's `model` column described whatever wrote it last.
- Retrieval joined the vector to every relic by id, so a query embedded by the
  current provider was compared with vectors produced by a previous one. Cosine
  across two spaces is a number, not a similarity, and it moved the reported
  relevance of a stale relic (0.5 vs 1.0 in the review probe).
- The data also had no tenant on the vector itself: the tenant of a relic is
  derived from `memories.meta.character_id` -> `characters.tenant_id`, so a
  tenant-scoped scan either read every tenant's rows and filtered in Python, or
  trusted the caller.

## The decision

The primary key is `(tenant_id, memory_id, model)` (schema v25). A relic holds
one vector per model, and the tenant is a column the scan filters in SQL.

- The tenant column is derived once, at write time, from the same path the
  runtime uses (`_meta_tenant`): an owned relic inherits its character's
  tenant, a relic with no character gets `default`, and a vector whose relic is
  gone keeps the `''` sentinel so no scan can attribute it to a tenant that
  merely asked. It is frozen at write time; that is the cost of filtering in
  SQL, and it is documented in `docs/MEMORY.md`.
- The migration derives the tenant from `memories.character_id` (the column
  `save_memory` writes from the same `meta`), so a migrated row and a re-saved
  row agree. A hand-written row that sets the two differently freezes the
  column value; the migration comment says so.
- Every production reader passes the active provider's model:
  chat retrieval, forget-topic matching, the fork copy, and the maintenance
  backfill. The backfill asks for missing `(relic, model)` pairs, not missing
  relic ids, so a provider swap fills the new space instead of counting a stale
  relic as embedded.
- The fork copy reads the parent's vector in the active model only. A parent
  that holds only another model's vector yields nothing and nothing is copied -
  the previous behaviour, now explicit instead of an exception swallowed by a
  blanket `except`.
- SQLite cannot alter a primary key, so the step rebuilds the table
  (`memory_embeddings_v25`, `INSERT OR REPLACE ... SELECT`, drop, rename) and is
  replay-safe; Postgres adds the column, derives it with the same join, and
  swaps the constraint in place. Both are migration v25.

## Alternatives considered

- **Delete the old vector on a provider swap.** Simple, but loses the ability
  to answer with the old space while a backfill runs, and makes a swap a slow
  outage instead of a gradual migration.
- **Keep `memory_id` alone and filter `model` in the query.** The row still
  overwrites, so the filter can only ever see the newest model.
- **A separate table per model.** The schema would need a migration per provider
  and the scan would need one query per model.
- **Leave the readers unscoped for one slice and narrow the docs instead.** It
  was offered and rejected: the CHANGELOG claim would then be false on every
  turn, and the fork path would keep writing a vector labelled with a model
  that did not produce it.

## Consequences and rollback

- A stale relic degrades to its keyword score until the backfill runs; it is
  never silently scored in another model's space.
- A vector's model label can be trusted, which is what lets a future pgvector
  index be built per model.
- The schema cannot be rolled back in place (the SQLite rebuild drops the old
  table). Rolling the code back is safe: pre-v25 code reads `memory_id, vector`
  and ignores `tenant_id`, and an insert leaves the default `''` tenant. Rolling
  the schema back means restoring the pre-v25 backup.
- Out of scope: an ADR for the tenancy model itself (the tenant column is
  derived, not owned by this table), and a per-model index in the pgvector
  adapter.
