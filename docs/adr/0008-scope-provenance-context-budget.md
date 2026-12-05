# ADR 0008 — memory scope, provenance, and a token budget share schema v17

- Status: accepted (lares#21, #22, #23; PR pending) · 2026-12-05 · Dev Lead

## Context

Three slices of the memory rewrite need the same durable step and the same
retrieval path:

- a relic has no owner beyond its character and branch, so a user-profile fact
  cannot be shared with a second character without copying text, and a
  conversation-private fact has nowhere to live (#22);
- a relic's provenance is a number in `meta` that nothing acts on: an
  `imported` or `external` sentence is retrievable exactly like something the
  user said, and its text reaches the prompt as if the prompt had said it (#21);
- every prompt section has its own character cap and the persona has none, so
  "how much window did this turn use" is only answerable after the provider
  bills it, and history is trimmed by characters while the persona is never
  trimmed at all (#23).

All three are read by the same ranker (`memory.rank_candidates`), written by the
same admission path (`App._apply_plan`), and assembled by the same gateway
(`llm.assemble_messages`). Splitting them would mean three schema steps for one
read path.

## Decision

1. **One additive step, v17.** `SCHEMA_VERSION` moves 16 → 17 with one registry
   entry. Four columns on `memories` — `scope` (`NOT NULL DEFAULT
   'character'`), `scope_id` (`NOT NULL DEFAULT ''`), `source_trust` (`NOT
   NULL DEFAULT 'extracted'`) and `provenance_ref` (nullable) — and two on
   `memory_embeddings` — `embedding_dim` (nullable `INTEGER`) and
   `index_version` (nullable `TEXT`, backfilled to `'json'`). The step was
   written as v16 while it was in flight; the queue step (#58) took 16 first and
   landed as `d1448f5`, so this one ships as 17. Backfill derives `scope` from
   the *declared* legacy `meta` keys (`scope`, `world_id`, otherwise
   `character`), copies `meta.source_trust` into the column, and sets
   `scope_id` from the owner the scope implies. `meta.conversation_id` is
   provenance and is not promoted (see decision 3), so existing rows migrate
   to `character` with their current character id and behave exactly as
   before. Two indexes (`idx_memories_scope`, `idx_memories_trust`) make the
   new predicates cheap. Review round 5 removed the provenance promotion from
   this step's SQL; that is why the digests pinned in
   `tests/test_migration_registry.py` moved for step 17 (nothing had shipped
   this step yet).
2. **A relic has exactly one scope and one scope id.** `normalize_scope`
   returns the pair for storage and refuses a row whose `meta` declares a
   different scope than its column (`ValueError: scope drift`), and the column
   is `NOT NULL`, so the pair cannot be half-written. The repository asserts
   the pair on save (both adapters), and `Memory.to_dict` reports the resolved
   values.
3. **Retrieval resolves scopes in a fixed order with a weight per scope.**
   `conversation` (1.0) → `character` (0.9) → `user_profile` (0.8) → `world`
   (0.6), multiplied into the score as `rank_score = raw × scope_weight ×
   trust_weight`; ties break on `created_at` exactly as before. Every existing
   row is `character`/`extracted`, so a default store ranks byte-identically.
   The pool is the character's own rows plus `user_profile` and `world` rows
   owned by the same user (`list_memories(shared_user_id=…)`). That is the
   consent boundary until `memory_shares` lands: private facts do not cross a
   character or a user, shared facts do.

   `conversation` is enforced, not decorative: the retrieval pool is read with
   `include_conversations=False` and the turn's conversation id, and both
   adapters drop a `conversation` row whose scope id names another
   conversation. A caller that names no conversation — `POST /v1/retrieve`,
   which has no conversation in its request — therefore sees no
   conversation-private row at all (fail-closed), while export, erase,
   retention and the write planner keep `include_conversations` and still
   cover every row. The weight only applies once the row is already inside its
   own conversation's pool.

   A scope is a *declaration*, never an inference from provenance:
   `meta.conversation_id` says which conversation the source turn belongs to,
   and a relic learned there is character knowledge — that is the product's
   job (a persistent self recalls across conversations), and `relic_write`
   documents exactly that by writing the turn and then searching without a
   conversation (`tests/test_mcp.py`). The first implementation enforced the
   dimension by treating that provenance as `conversation` scope, which pinned
   every API write to the conversation it came from and broke that documented
   round trip; review round 5 therefore moved the derivation to the declared
   `meta.scope` only. Rows that *do* declare `conversation` are enforced the
   way this decision describes, and no route lets a client declare one yet:
   the conversation-bound write is the follow-up that gives this scope a
   writer.

4. **A conflict between scopes is a note, not a merge.** Two relics from
   different scopes whose subject tokens overlap by Jaccard ≥ 0.5 are reported
   in `scope_conflicts` (with `polarity_mismatch` when one negation flips the
   claim) and the note travels on the candidate payload as `scope_conflict`.
   Both rows still rank; the reader is told instead of being given a silent
   choice.
5. **Trust is an admission rule and a ranking multiplier.** `source_trust ∈
   {imported, external}` is quarantined on write: the row is stored with
   `status = "quarantined"` and `meta.quarantine`, so the default retrieval
   path (which selects `active`) excludes it without a second predicate, while
   the memory API and `include_all` reads still see it. `PATCH
   /v1/memories/{id}` with `confirm: true` promotes it to `active` /
   `user_confirmed` and emits `memory.confirmed`; no new route and no SDK
   regeneration. `trust_weight = 0.7 + 0.3 × trust` is a multiplier, never a
   filter: a low-trust relic still ranks, below a first-party one, and its
   citation says why. Untrusted text that does reach a prompt is delimited by
   `wrap_untrusted` with a digest nonce, and instruction-shaped lines are
   prefixed so the words stay but their framing as instructions does not.
6. **One token budget per turn.** `context_budget.plan` keeps the persona and
   canon whole at any budget, spends what is left by marginal utility per
   token, truncates compressible sections (summaries) instead of dropping them,
   and records dropped ids, `over_budget`, and the calibration in an
   `Allocation`. `llm.assemble_messages(..., context_budget=…)` routes the
   persona, relics, history and user message through it, and `last_allocation`
   exposes the plan for the turn trace and `ask --trace`. With no budget the
   assembly is the old one; `LARES_CONTEXT_BUDGET_TOKENS=0` keeps it off and
   `LARES_CONTEXT_CALIBRATION` scales the local estimate. The estimator is not
   the billing estimator on purpose; the per-turn prompt records
   `prompt_estimate_error` so the two can be compared.

## Alternatives considered

- **Copy the fact into each character.** Duplicated text diverges on edit, and
  a DSAR erase would have to find every copy. Derived visibility keeps one row.
- **A `memory_shares` table in this step.** The table without a consent UI, a
  revocation event and a DSAR report would be a schema no caller uses; the card
  lists it as the follow-up, so this step ships the boundary that table will
  replace.
- **Quarantine as a `meta` flag.** A flag would need every read path to remember
  it; a status reuses the filter that already excludes tombstones and
  superseded rows.
- **A provider tokenizer for the budget.** A tokenizer per provider is a
  dependency and a lock-in. A char-based estimate plus a published error is
  weaker per turn and honest across turns.
- **Trim history by characters only (status quo).** The persona has no cap, so
  a long canon plus a long history can overflow exactly when the model is
  closest to the limit.

## Risk and rollback

The step is additive. A pre-v17 build reading a v17 database ignores the six
columns and both indexes, and serves; a v16 row read by v17 code resolves its
legacy `meta` keys through `memory_scope` even before the backfill. Rollback is
reverting the code and dropping the columns (or leaving them: they are
unread). Quarantined rows are the one behaviour change that survives rollback
as data: a pre-v17 build reads `status = 'quarantined'` as an unknown status and
excludes it from retrieval, which is the same refusal. `confirm_memory` is the
only exit, so a rollback does not silently promote anything.

The budget is opt-in (`0` off), so a deployment that upgrades without setting
the env var keeps its exact prompt.

## Inspection and the pinned digest

`python3 -m lares ask --trace --budget N` prints the allocation. `lares db
check` stays clean on a v16 and a v17 database. Step 17's SQL is frozen like
every other step: the SQLite and Postgres digests are pinned in
`tests/test_migration_registry.py`.
