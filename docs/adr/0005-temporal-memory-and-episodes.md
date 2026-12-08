# ADR 0005 — temporal memory, the write log, and episodes share schema v15

- Status: accepted (lares#10, #11, #12, #14; PR #334) · 2026-12-04 · Dev 2 + Dev Lead

## Context

Three slices of the memory rewrite need durable storage at the same time:

- a user says "I live in Munich", then later "I live in Berlin" — the old fact
  must stay in history but must not be recalled as current (#12);
- the engine must be able to explain why a candidate was written, skipped,
  superseded or rejected, with the scores that decided it (#11);
- turns must group into deterministic episodes so "what happened last week"
  is answerable without a model deciding where one episode ends (#14).

Handlers, the retrieval ranker and the adapters (InMemory, SQLite, Postgres)
are shared by all three. Splitting them across two schema steps would either
produce two consecutive versions in the same PR or leave a database half
migrated between related features.

## Decision

1. **One additive step, v15.** `SCHEMA_VERSION` moves 14 → 15 with a single
   registry entry (v14 is the webhook delivery step from ADR 0006). The registry must stay exactly `1..SCHEMA_VERSION`
   (`validate_steps`), so no number is skipped or reserved.
2. **Six columns on `memories`.** `event_time` (when the fact happened),
   `valid_from` / `valid_to` (the half-open window `valid_from <= t <
   valid_to`), `superseded_by` (the relic that replaced it),
   `temporal_confidence` (0 for backfilled rows: nobody asserted when it
   happened) and `tombstoned_at` (see point 3). Backfill is `valid_from =
   COALESCE(event_time, created_at)`, `temporal_confidence = 0`, a legacy
   pointer in `meta` is promoted into `superseded_by`, and a superseded row
   with no `valid_to` is closed at its successor's `valid_from` — otherwise a
   historical read after both statements would return both. The read path is
   indexed by `(character_id, branch_id, valid_from, valid_to)`.
3. **A window is history; a tombstone is a refusal at every instant.** A flip
   sets the old relic's `valid_to` to the new relic's `valid_from` and links
   `superseded_by`, so a relic superseded *after* the requested instant is
   still returned there. A tombstone has no window at all: the row is excluded
   at every instant by both the repository and the ranker, so a historical
   read cannot resurrect what the user asked to delete, and legacy tombstoned
   rows behave the same. `tombstoned_at` records *when* the relic went, not how
   far recall reaches. So the `as_of` pool filter is `status != "tombstoned"
   and is_valid_at(as_of)` while the current view stays status-led (`status ==
   "active"`, window starts at or before the caller's clock); `include_all` is
   the explicit every-status read.
4. **`write_decisions` is append-only evidence, not a source of truth.** One
   row per candidate with `action` in `written | skipped | superseded |
   rejected`, a machine-readable `reason_code`, the text, `scores_json`,
   optional `supersedes`, `source_turn`, and `conversation_id`/`user_id` so a
   rejected row (which has no memory) can still be erased with its subject.
   Two admission rules keep a bad date out of the write path: a candidate
   explicitly dated before the window of the relic it contradicts is rejected
   with `event_time_before_window` instead of raising — as is a candidate that
   would have to re-close a window this same batch already closed at another
   instant — and a now-dated contradiction of a future-dated relic closes an
   empty window (`clamped` in the supersede score). Retrieval never reads the
   table.
5. **Episodes are deterministic.** Boundaries come from a turn gap
   (`DEFAULT_GAP_SECONDS = 6h`), a turn count (`DEFAULT_MAX_TURNS = 40`) or a
   topic drift over a fixed window; the id is
   `sha1(tenant:conversation:ordinal)` and `(tenant_id, conversation_id,
   ordinal)` is unique, so a rebuild on the same fixture reproduces the same
   rows. `episode_memories` links relics to the episode they were said in.
6. **Tenancy and erasure apply from day one.** The two top-level tables,
   `episodes` and `write_decisions`, carry `tenant_id`; `episode_memories` is
   keyed by its episode and memory and is reached through its episode. DSAR
   erasure reaches episodes through the conversation,
   `episode_memories` through the episode, and `write_decisions` through the
   memory it judged. A rejected decision was judged before any write, so it
   has no memory to reach it by: it carries `conversation_id` and `user_id`
   and is erased by those keys too (all three backends). All tables are listed
   as export exemptions with a reason.

## Alternatives

- **Two steps (temporal columns, then tables).** Leaves a window where the code
  writes decisions into a database that has no table for them, and the
  registry check would have to tolerate a half-applied feature.
- **Delete superseded relics instead of closing windows.** Loses the
  historical read the card exists for and makes "what did we believe last
  week" unanswerable.
- **Reuse `meta` JSON for temporal fields.** No index for the window query, no
  constraint on the supersede chain, and the column semantics stay undocumented.
- **Segment episodes with a model.** Non-deterministic across runs, untestable
  with a golden fixture, and it would put a model call in the write path.

## Risk and rollback

The step is additive: six columns (one `NOT NULL DEFAULT 0`), three
`CREATE TABLE IF NOT EXISTS` and six indexes (`idx_memories_valid_window`,
`idx_write_decisions_tenant`, `idx_write_decisions_memory`,
`idx_write_decisions_conversation`, `idx_episodes_conversation`,
`idx_episode_memories_memory`). A pre-v15 build reading a v15
database ignores the columns; rollback is reverting the code and dropping the
three tables, which removes the write log and episode index but no memory row.
The backfill is idempotent (`WHERE valid_from IS NULL`) and the step tolerates
a database that already carries some of the columns, so a replayed fixture
does not fail on "duplicate column name".

## Forward path, inspection and the pinned digest

A v14 database moves to v15 on its next open by v15 code: one step under the
migration lock, then `_memory_timeline_exists` runs as the step's post-check and
raises unless `memories.valid_from` and the three tables exist, so a half-applied
step fails on first use instead of being recorded as applied. The read-only
paths never perform that migration: `db repair`'s dry run opens with
`apply_migrations=False` (`query_only=ON` on SQLite), so version 15 appears as a
`pending` entry of kind `pending_step` and the command exits 3, and `--apply`
leaves it to `db migrate`; `db plan` (same flag) prints `15  memory timeline,
write decisions, episodes` and exits 3.

Rolling the code back is not a data-loss step: a build older than v15 opens a
v15 database, applies nothing (`step.version <= current`), and serves, because
the columns and tables it does not know are unread. That build reports version
15 as `unknown_version` (non-repairable) in `db repair plan` and `unverified`,
never `drift`, in the checksum verdict. Undoing the step locally is
`DELETE FROM schema_migrations WHERE version = 15`; the next open re-runs it,
which the replay-safe behaviour above makes harmless.

Step 15's SQL is frozen like every other step: its digest is pinned in
`tests/test_migration_registry.py` (SQLite and Postgres maps), so a reworded
statement is a schema change, not a comment fix.

## Amendment (P12b, #14) — a summary lives under `episodes.meta`

An episode summary is extractive: each line is `[turn N]` followed by the body
of a relic linked to that episode, so nothing is generated and every sentence
is traceable to a source turn by construction (no model call, no judge). It
spends at most `SUMMARY_MAX_TOKENS` (60) tokens; only the first line is
shortened when that line alone does not fit, and later lines are never cut.

It is stored as `meta["summary"]` — `text`, `turns`, `relic_ids`,
`content_hash`, `token_count` — deliberately not as new columns:

- no schema step for a value that is written and read together with the row it
  describes, so the table keeps one row per episode;
- the digest of `(id, status, text)` across the linked relics **is** the
  staleness signal. A correction supersedes the old relic in place, the digest
  stops matching, and `lares episodes list` reports `stale` without a reverse
  index from memory to episode;
- a rebuild re-links relics by `memory.source_id` and rewrites the summary, so
  the stored text cannot drift from the episode it describes.

The in-memory adapter now decodes `meta` on `save_episode` the way SQLite and
Postgres already did; before this slice it handed back the serialised string,
which a summary could not be stored in. Rollback is deleting the one JSON key:
readers treat a missing summary as absent, never as stale, and no data
migration is involved.
