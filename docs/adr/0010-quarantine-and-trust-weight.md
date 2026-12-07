# ADR 0010: quarantine untrusted writes and weight retrieval by provenance

Status: accepted

## Context

`#423` (ADR 0009) froze `scope`, `scope_id`, `source_trust` and
`provenance_ref` into columns at write time, but nothing yet acted on the tier:
a relic from an `imported` card or an `external` page ranked exactly like a
fact the user said, and `meta.source_trust` was informational in the citation.
`#21` P18a owes the other half — a write that nobody watched the user produce
must not join retrieval on its own, and the tier must move the score instead of
being decoration.

The engine already has a status state machine (`active`, `superseded`,
`tombstoned`) and every default read filters on it, including the SQL branch
that reads the store `as_of` an instant. A quarantine flag in `meta` would be
invisible to the SQL read path and to the `as_of` window, so the state has to
live in the column the readers already filter.

## Decision

1. **`quarantined` is a fourth `Memory.status`, not a column and not a
   `meta` flag.** No DDL: the frozen column already exists and its readers
   (`status = 'active'` for the live store, the validity window for `as_of`)
   already exclude everything else. The `as_of` branch of
   `SqliteRepository.list_memories` (inherited by `PostgresRepository`) and the
   `rank_candidates` pool guard additionally exclude `quarantined` explicitly —
   a tombstone and a quarantine are both refusals, not windows, so no historical
   instant may resurrect either.
2. **Admission resolves the tier once and freezes it before the row exists.**
   `admit_write()` (`lares/memory.py`) reads `meta.source_trust` (or the
   extractor's `meta.trust_tier`) through `memory_trust_tier()`, writes the
   result back to `meta["source_trust"]`, and only then does `plan_writes` /
   `_apply_plan` save. The repository freezes the same key into the
   `source_trust` column and the ranker reads the same key through `trust()`, so
   the column, the ranker, and the admission decision cannot disagree, and
   there is no second tier reader to drift.
3. **Quarantine runs before reconciliation.** A candidate that lands
   `quarantined` is appended to the plan and neither dedupes into, refreshes,
   nor supersedes an `active` relic: text nobody vouched for cannot change what
   the user already said. An evidence-less candidate from an untrusted source is
   quarantined and stored for review instead of being rejected outright; a
   candidate whose evidence *contradicts* its span is still rejected, because a
   false claim is not the same as a missing one.
4. **The tier is one multiplier on the score, applied in the shared path.**
   `trust_factor(memory) = min(1, TRUST_SCORES[tier] / 0.8)`, so `extracted`,
   `user_confirmed` and `user_authored` are `1.0` (the extractor baseline is the
   unit), `imported` is `0.625` and `external` is `0.375`. It is applied inside
   `_components_from_tokens`, which both `score()` and the ranked snapshot use,
   and published as the `trust_factor` component; `score()` delegates to the
   same function rather than repeating the arithmetic. `trust()` stays the
   numeric tier for the citation. Applying it in `rank_candidates` after the
   snapshot would have made `score()` and the stored row disagree, which is the
   failure mode the cosine comment already forbids.
5. **Release keeps the tier.** `Memory.release(confirmed_by=...)` flips
   `quarantined` to `active` and records `confirmed_by`/`confirmed_at` under
   `meta.quarantine`. It does not rewrite `source_trust`: confirming that a relic
   may be shown does not turn it into words the user said, so the weight still
   applies. A relic that is not quarantined refuses to release.

## Consequences

- A quarantined row appears in none of the default `list_memories`, the live or
  `as_of` `rank_candidates` path, or the serving retrieval path; it is still
  returned by `include_all=True` (the audit read) and by `get_memory` for the
  id the caller already holds.
- A default store (every relic `active`/`extracted`) ranks byte-for-byte as it
  did before: the factor is exactly `1.0` for the baseline tier. CompanionBench
  v0/v1 output is unchanged.
- The status is a value of an existing column, so the rollback is a revert plus
  `UPDATE memories SET status = 'active' WHERE status = 'quarantined'`; there is
  no migration step and no data loss. An older binary that predates the fourth
  status refuses to load a `quarantined` row (`Memory.__post_init__` validates
  the value), so the statement must run before the old build does.

## Revisit

- `extraction_payload()` (P18a-2, `lares/untrusted.py`) still has no caller:
  wiring it into the extractor input is slice 21c, together with the red-team
  behaviour test. Admission here is deliberately data-layer only.
- An admin review queue, `lares audit security --poisoning` and a trust-tier UI
  are follow-ups on `#21`; this slice exposes only the state, the release
  primitive, and the audit read.
- If confirmation should ever raise a relic above the extractor baseline, that
  is a product decision about what `user_confirmed` means, not a change to this
  multiplier.

Written-by: Lares Dev 3 · Session: session-07c83043-b9a3-4ff7-b53f-b85328464a88 · Role: Developer
