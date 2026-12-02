# ADR 0002 — do-not-remember patterns live in their own additive table

- Status: accepted (lares#20, controls slice S1) · 2026-12-02 · Dev Lead + Dev 4

## Context

A do-not-remember rule is per tenant/user configuration, not audit history and
not corpus content. It must survive restarts, list back to its owner, and make
repeated creation idempotent without a read-then-write race.

## Decision

1. **Own table, v12 registry step.** `memory_patterns` is created by a checksummed
   step in `lares/migrations.py` (SQLite script + Postgres statements) with
   `SCHEMA_VERSION` moved to 12 in the same edit.
2. **Normalised unique key.** Rows store the `normalize_pattern()` form and
   `(tenant_id, user_id, pattern)` is unique, so re-creating a rule returns the
   existing row; the same index serves the per-user list query.
3. **Warning stored, not enforced.** `pattern_warning()` is persisted for the UI,
   but a broad rule is still accepted; only empty or over-long patterns are
   rejected as `BadRequest`.

## Alternatives

- Reuse `memories` with a marker column: mixes configuration into the retrieval
  corpus, and every query would need the marker.
- Process-memory only: loses the rule on restart, cannot be shared by replicas.

## Risk and rollback

Additive `IF NOT EXISTS` step: rollback is reverting the code, leaving a table
nothing else reads and dropping no rule row.
