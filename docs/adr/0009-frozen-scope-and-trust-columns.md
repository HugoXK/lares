# ADR 0009: freeze scope and provenance into columns at write time

Status: accepted

## Context

`memory_scope` (`lares/memory.py`) derives a relic's scope from `meta` on every
read: a declared `meta["scope"]` wins, then `conversation_id`, then world
provenance, else `character`. That derivation cannot be indexed, cannot be
`NOT NULL`, and changes when `meta` is edited — so a relic's *history* is
rewritten by a later write to the same row. `#403` freezes the derivation into
`memories(scope, scope_id, source_trust, provenance_ref)` plus
`memory_embeddings(embedding_dim, index_version)` in migration step 19.

## Decision

1. **Columns, populated on both sides of the migration.** The backfill derives
   the value for rows that existed before step 19; `save_memory` derives it for
   every row written after. A write-time derivation that disagreed with the
   backfill would be worse than no column at all, so both call the same
   `memory_scope`/`memory_scope_id`/`memory_trust_tier` helpers rather than
   re-implementing the ladder in SQL for new rows.
2. **A default of `character` rather than `NULL`.** `NULL` would make the
   column a tri-state (absent, derived, declared) that every filter has to
   handle; the backfill sets every row to the value its `meta` already implied,
   so `NULL` would only ever mean "step 19 has not run", which the migration
   version already says.
3. **A frozen column, not a materialised cache.** Readers that need to filter
   or index use the column; readers that already hold the `Memory` may keep
   deriving. The two agree by construction because the backfill *is* the
   derivation: step 19's DDL is SQL, its data migration is Python calling
   `memory_scope`/`memory_scope_id`/`memory_trust_tier`, so there is no second
   copy of the ladder to drift. The test asserts the column equals
   `memory_scope` on the same object **and** equals what a fresh write of the
   same `meta` stores, rather than a hand-written table of expectations.
4. **Embedding identity at the same step.** `embedding_dim` is the stored
   vector's length, measured in Python from the parsed JSON (`NULL` when the
   stored value is not an array — a `0` there would be a dimension a reader
   could divide by), and `index_version` names the read path that wrote it,
   because a vector is only comparable to a query vector from the same model at
   the same dimension.

## Consequences

- A filter on `scope` is indexable (`idx_memories_scope`) and the trust column
  is indexable (`idx_memories_trust`); the derivation stays for callers that
  hold a `Memory` but never runs on the query path.
- Editing `meta["scope"]` no longer changes what a stored relic *was*; the
  column is the record and `meta` is the input.
- `scope_id` is `''` for a character-scoped relic with no `character_id` in
  `meta`; a reader must treat `''` as "unnamed", not as a missing row.

## Revisit

- Rolling back means dropping six columns and two indexes; nothing reads them
  until the reader slice (#404's scope filter) lands, so the rollback cost is
  one migration step with no data loss beyond the frozen values.
- If a later slice admits writes that must **not** freeze their current scope
  (an import that re-scopes old relics), the column becomes derivable-once and
  that write needs an explicit override rather than a silent re-derive.

Written-by: HugoXK · Session: lares/wt/dev-lead · Role: Dev Lead
