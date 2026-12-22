# Changelog

## 0.2.0 — 2026-12-21

The second public release: everything that landed on `main` after `v0.1.0`
(2026-12-04). The record runs newest first.

- **The published contract carries the release version**: `lares/openapi.json`
  says `0.2.0`, so the served `/openapi.json`, the generated
  `docs/reference/API.md`, and the generated Python SDK stamp the version this
  release actually serves. The Helm chart's `appVersion` becomes `v0.2.0` —
  the tag format the release workflow publishes — so an install that relies on
  the default `image.tag` pulls an image that exists.
- **ANN index builds run as background jobs with progress and safe abort (#16,
  #871)**: `lares db reindex --index --background` enqueues
  `embedding.index_build` and prints its id (JSON adds `index_job: {id, stage,
  index}`); without `--index` it exits 2. Pending/running builds deduplicate on
  `(dimension, tenant_id, kind)`; payload tracks `stage`/`progress`/
  `abort_requested`. `jobs show`/`jobs abort` inspect and cooperatively abort
  (exit 2 for other job types; only `created: true` is dropped); failures mark
  stage failed and dead-letter after one attempt.
- **Adaptive pgvector `ef_search` escalation (#869, #873, #16)**:
  `LARES_EMBEDDING_HNSW_EF_SEARCH_MAX` (default 200) is the ceiling for
  `lares embeddings verify --adaptive`. Each sampled pgvector query starts at
  `--ef-search` (default the configured `LARES_EMBEDDING_HNSW_EF_SEARCH`) and
  doubles, capped at the ceiling, until recall meets `--min-recall`, keeping the
  best attempt. The report adds per-tenant `ef_search_base`, `ef_search_used`
  and `escalations` plus a top-level `adaptive`; the default non-adaptive output
  keeps its existing values, and SQLite/in-memory never retry. The repository
  port's `exact_embedding_scan(..., ef_search=...)` applies an explicit
  transaction-local `SET LOCAL hnsw.ef_search` on pgvector, while `None` keeps
  the configured value; `audit embeddings` is unchanged. The two CLI width
  overrides require `--adaptive`; without it, `embeddings verify` exits `2`
  naming the flag.

- **A large tenant can build its own partial ANN index (#860)**: `lares db reindex --tenant t1 --index` creates `idx_memory_embeddings_<kind>_<dim>_t<sha256(tenant_id)[:12]>`, filtered `WHERE tenant_id = '<escaped>' AND embedding_dim = <dim>`, so that tenant's vectors do not share the global index; `--index` without `--tenant` still builds the global per-dimension index. The tenant id is escaped and an empty one is refused; the adapter's validity check and invalid-index drop use the tenant-named index only, so the global and other tenants' indexes are untouched. SQLite and the in-memory store still report `mode: json` with `created: false` and never claim an ANN. The choice is the operator's: no row-count threshold and no automatic planner heuristic; OPERATIONS shows the `EXPLAIN` check.
- **The embedding index has an audit view (#861, #16)**: `lares audit
  embeddings` reports the model, index mode, vector dimension and coverage of
  the active corpus (`relics`/`embedded`, with `coverage: null` when there are
  no active relics), plus the same recall, top-1 and p50/p95 latency
  `embeddings verify` computes for the sample. Coverage counts active relics;
  `rows` keeps the verify universe, so a superseded or tombstoned relic stays
  in the scan count and leaves the coverage base. A tenant with no active
  relics reports `no_data`, `--tenant` narrows both coverage and recall, and
  `--min-recall` exits `1` naming the tenant below the gate.
- **pgvector HNSW tuning knobs (#16 P14e)**: `LARES_EMBEDDING_HNSW_M` (16),
  `LARES_EMBEDDING_HNSW_EF_CONSTRUCTION` (64) and
  `LARES_EMBEDDING_HNSW_EF_SEARCH` (40) are read by `Config.from_env()` and
  must be positive integers. `lares db reindex --index` builds the HNSW index
  with the configured `m` and `ef_construction`; the pgvector read path applies
  `SET LOCAL hnsw.ef_search = <n>` in the same transaction as each `<=>` scan,
  so the setting cannot leak across pooled connections. IVFFlat keeps its
  `lists`-only DDL and ignores the HNSW knobs; SQLite and the in-memory store
  still scan exactly and report `created: false`.
- **A drifting Lar is corrected on the next turn (#26)**: every delivered
  reply now updates the persisted `persona_drift` baseline inside one
  repository transaction, and the first reply to cross the alarm appends one
  `persona.drift` event. The next prompt carries a bounded
  `## Style correction` built from aggregate scores only, cleared by the same
  hysteresis rule; regeneration applies it too, and a hand-edited card falls
  back to defaults.
- **Multi-character scenes (#33)**: migration v26 adds `scenes`, v27 adds the
  `scene_members` cast, both forward-only and mirrored in SQLite, Postgres and
  the in-memory store. `round_robin` selects the next speaker deterministically
  after the most recent assistant speaker (if that member left the cast the walk
  restarts at the first current member; a later joiner is appended);
  `user_directed` requires an explicit cast member.
  `POST /v1/scenes/{sceneId}/turns` returns the reply with `speaker` and
  `participants`, stores `meta.speaker` on every transcript row, and retrieves
  and writes memory only under the speaking character. An unknown policy, an
  empty cast or an outsider is a typed 400 before any write, and the DSAR erase
  drops scenes and cast rows with their conversation.
- **Existing security events now feed the ledger, and operators can verify or
  export it (#47)**: a `401` is chained as `auth.failure` under the explicit
  `unauthenticated` tenant; every `append_moderation` caller goes through one
  helper that chains `moderation.decision`; and the `billing.webhook` event is
  projected by an allowlist. The projection carries ids, actions, labels and
  hashes, never message text or the free-text moderation `reason`. An audit
  failure fails a moderation or billing action rather than claiming success;
  an authentication failure still returns `401` and logs the broken store.
  `lares audit verify --from --to [--json]` names the exact first divergence,
  and `lares audit export --from --to --out` writes a `0600` JSONL bundle plus
  its manifest, re-reads the file from disk, and deletes it unless that copy
  verifies. Signed anchors, partitioning, and the nightly verifier remain
  follow-ups on the card.
- **Media is quarantined until a scan and a reviewer approve it (#46)**: new
  `POST /v1/media` uploads are stored as `quarantined` and a `media_scan` job
  runs the scanner port. `GET /v1/media/{id}` refuses with `409` until the
  state is `approved`; a provider failure or `unknown` decision never
  approves. The default scanner is `DenyUnknownScanner`. Reviewers use
  `GET /v1/media/reviews` and `POST /v1/media/reviews/{asset}` (the `reviewer`
  role), every decision appends a `media_reviews` row and a `media.reviewed`
  event with one `decision_id`, and `lares audit media --asset <id>`
  reconstructs the chain. Schema v37/v38 add the asset and review tables on all
  three adapters; DSAR erase removes both, and `LARES_MEDIA_*` bounds MIME,
  size, and retention.
- **Media has a refusal drill (#46)**: `python3 -m lares bench --suite media`
  runs 14 offline attempts against the media approval path through the real
  dispatcher. Reads before a scan, after an `unknown` verdict, after a
  rejection, from a member, from another tenant, and after a scanner outage
  must return no bytes (`unapproved_serve_rate` 0.0000); unsupported MIME,
  oversize, malformed base64 and empty uploads must store nothing; a rejected
  digest must not be re-served; and upload/scan/review must share one audit
  chain with a `decision_id` per step. An approved asset still serves exactly
  its own bytes (the positive control, so refusing everything cannot pass).
- **A trace digest is stored as computed (#790)**: a value that is a pure
  lowercase hex digest (32-128 characters) reaches a span verbatim. The CN
  mobile rule read eleven digits inside a hash as a phone number and spliced
  `[redacted:phone:NNNN]` into the middle of it, so the stored digest stopped
  matching the bytes it described and the `lares audit` hash check reported a
  correct turn as tampered with. Free text still loses phone numbers: the
  exemption is the shape of the whole value, not the name of the key.

- **Canon is executable, not just prompt text (#25)**: a structured `canon`
  compiles to typed rules (`must_mention`, `must_not_contain`,
  `attribute_equals`, `relationship_allowed`, `timeline`, `custom`) with
  `hard`/`soft` severity and a stable `rules_hash`; the rule data is excluded
  from the rendered prompt and moderation records ids, not markers. A hard
  violation is regenerated at most twice with a bounded directive that names
  rule ids and at most 120 characters of each offending span (never the
  rejected draft); a clean repair is delivered, a canon-clean card greeting is
  the flagged fallback, and the third failure keeps a typed `422
  canon_violation` with no assistant row. A native stream checks
  `must_not_contain` on every delta and ends with the terminal `done` frame
  carrying `canon_violations`; the compatible stream returns typed `400` before its first
  delta. Soft rules report without blocking, and a canary hit or policy screen
  keeps precedence over the canon gate. `canon.repair` spans carry a reply
  hash and `rules_hash` only, `canon.fallback` carries rule ids and
  `rules_hash`, and `lares_canon_repairs_total{outcome}` counts the outcome.

- **A Helm chart runs the API, worker, and migration hook (#63)**: the API
  and worker Deployments, a Service/ServiceAccount/PDB, and a pre-upgrade
  migration Job with `backoffLimit: 0`; the chart references an existing
  Secret and never templates one, and a CI job lints and validates it.

- **A bad provider is found before a user finds it (#681)**: `lares model check`
  sends one 32-token completion and reports the result with exit `0`/`1`/`2`
  (answered / provider error / not configured). It never prints the key. The
  same categorized hints (`401` → `LARES_MODEL_API_KEY`, `404` →
  `LARES_MODEL_NAME`, `402` → quota, connection failure → base URL/egress) are
  attached to upstream errors, so the CLI and the runtime message agree. The
  gateway also records the served model id for the preflight and for traces.

- **A database failure cannot lose an outbox event (#65)**: `FaultyRepository`
  injects a seeded failure into `claim_outbox_events` or
  `complete_outbox_event`, and `db_failure_no_lost_event` asserts the row is
  still pending after the failure and the retry delivers it exactly once. The
  broken twin marks the leased row published without running the handler, so the
  drill goes red on a lost event instead of passing vacuously. Like the model
  drill, it refuses to build without `LARES_CHAOS=1`.

- **Relationship state decays and applies each turn once (#29)**: schema v33
  adds `relationship_events`, an append-only log unique per
  `(character_id, user_id, source_turn)`, and bounded `trust`, `intimacy` and
  `tension` dimensions on the relationship row, clamped to `0..1` with a
  neutral value of `0.0`. `apply_event` validates the seven event types and
  applies one delta plus one log row in a single transaction; replaying a turn
  returns the stored state without a second delta. `decayed_relationship`
  returns the dimensions scaled by `0.5 ** (elapsed / half_life)` without
  writing (the default half-life is one week). InMemory holds an `RLock`,
  SQLite uses `BEGIN IMMEDIATE`, and Postgres locks the row, so concurrent
  applies cannot lose an update. No CLI or HTTP route in this slice.

- **A branch belongs to its owner (#621)**: `fork` and `rollback` now filter
  by `meta.user_id`, so one person's rollback or branch no longer tombstones or
  copies another person's memories on the shared `main` branch.
  `rollback_conversation` also scopes `main` to the messages it removes, so a
  rollback of conversation A leaves conversation B of the same owner intact;
  a forked child branch keeps the turn-only rule. ADR 0016 records why `main`
  stays the branch id and what readers see.
- **Memory provenance stops publishing a field it cannot fill (#536)**:
  `GET /v1/memories/{id}/provenance` and `lares memory why` no longer carry
  `fixture_digest`; no writer ever stamped it, so it was always null. The
  OpenAPI description and generated references now match the response.
- **Proactive scheduling is timezone- and DST-correct (#36)**: `lares schedule
  --timezone America/New_York` resolves quiet hours with `zoneinfo`, and an IANA
  zone wins over the legacy `--tz-offset`. A host without system tzdata falls
  back to the fixed offset and reports `timezone_source="offset-fallback"`
  instead of raising. In timezone mode a tick is idempotent per conversation
  and local window, and a SHA-256 jitter inside the first five minutes of the
  window keeps two replicas on one send instant. Without a timezone the
  existing fixed-offset path is unchanged.

- **Single-writer mode is explicit, and the counters admit it (#625)**: `/ready`
  now reports `LARES_MODE` honestly. `single-writer` stays the default and is
  `ok`; `distributed` is `ok` only on an adapter another process can reach
  (SQLite with a file path, or Postgres) and stays `degraded` on the in-memory
  adapter instead of claiming replay and leases are unimplemented. Prometheus
  gains `lares_idempotency_replays_total` and
  `lares_idempotency_conflicts_total`, so a reused key answered from cache is
  distinguishable from a `409`.
- **Retrieval can rerank its fused head (#624)**: `LARES_RERANK=lexical` adds
  a bounded second pass over the top 20 fused candidates with a 0.25s budget.
  The shipped reranker is deterministic and zero-cost (term coverage, CJK
  bigrams, exact phrase), and the port is the same one an LLM reranker plugs
  into. A provider error, timeout, wrong-length answer or non-finite score
  restores the fusion order and records `rerank.status: fallback` with the
  reason, so a failed rerank can cost latency but never a result. Each
  candidate carries a self-contained receipt with score, rank and batch
  `cost_micros`; leaving `LARES_RERANK` unset keeps the old payload (`null`).
- **The Postgres outbox is on the checksummed ladder (#3)**: the `outbox`,
  `idx_outbox_pending` and `outbox_consumers` objects are created by Postgres
  migration v8 instead of the flat v1 baseline, so `schema_migrations` records
  the step and `lares db check` reports its checksum. The SQL is the same
  idempotent `CREATE TABLE IF NOT EXISTS` text; a database built by the old
  baseline adopts v8 on the next open only after the step's post-check proves
  both tables exist, and no data is rewritten.
- **Pending memory-tool approvals are durable and resolve once (#55)**: schema
  v29 adds `memory_approvals`, erased with its subject. The first
  `approved`/`denied` decision on a pending row wins; a repeat, another tenant,
  or a decision at or after `expires_at` returns `None`. A decision that arrives
  too late is recorded as `expired` at `expires_at` rather than applied, so the
  row shows the window closed instead of a request that silently vanished.
  Every maintenance pass lapses overdue rows and reports `approvals_expired`.

- **A retried tool write replays instead of writing twice (#55)**: the
  HTTP `Idempotency-Key` path covers `POST /v1/tools/memory/write`, pinned by
  an end-to-end test that sends the request twice and counts one relic.

- **`lares audit tools --turn` reads the tool journal (#55)**: every
  `tool_call` for a turn is listed by tool, decision, call id, session,
  argument hash, latency, memory ids and reason — never the argument text. The
  turn filter runs over a wider scan than the requested page, and a page that
  hits the scan cap says so instead of reporting an empty turn.

- **The agent forget tool needs confirmation and admin (#55)**: `POST
  /v1/tools/memory/forget` tombstones only with `confirm=true` and the admin
  role; without confirmation it records a pending approval, and a non-admin
  that confirms gets 403. A deletion spends a slot in the same per-turn budget
  as a write, so a loop the cap stopped cannot keep deleting.

- **The agent correct tool reuses the correction path (#55)**: `POST
  /v1/tools/memory/correct` writes a superseding relic with `corrected_from`
  and marks the old one superseded. A correction always supersedes, so it takes
  the write tool's approval gate and turn cap: the call answers
  `pending_approval`, and an approval replays it exactly once. A missing id is
  `rejected`.

- **An approved tool write executes exactly once (#55)**: admin-only
  `POST /v1/tools/approvals/{id}` approves or denies; the pending→approved
  transition is the claim, so a retry cannot write twice, and an expired
  approval answers `not_written` without replay.

- **A sensitive tool write waits for approval (#55)**: a write carrying PII,
  or one that would supersede an active relic, answers `pending_approval` with
  a durable `memory_approvals` row and stores nothing; the per-turn cap counts
  a pending write because it can still land, and the pending payload -- the
  flagged text itself -- is sealed at rest under `LARES_AT_REST=seal`.

- **A tool write stops at the per-turn cap (#55)**: each `tool_call` event
  records the running count for its turn, the count/write/audit step is one
  critical section, and the next call answers `capped` until the turn changes;
  default 3, `LARES_TOOL_WRITES_PER_TURN=0` disables tool writes.

- **The agent write tool goes through extraction (#55)**: `POST
  /v1/tools/memory/write` requires a cited turn and evidence span and hands
  kind/text/provenance to `plan_writes`, not a second write path.
- **The first agent memory tool is a read (#55)**: `POST
  /v1/tools/memory/search` returns the chat ranking inside the shared tool
  envelope (`tool`, `call_id`, `decision`, `memory_id`, `provenance`,
  `reason`) and audits each call by argument hash, never by query text.
- **A reply cannot be silently truncated any more (#681)**: the output budget
  is `LARES_MODEL_MAX_TOKENS` (default `2048`, previously a hard-coded `512`)
  and is passed to the primary and fallback providers. Both call paths check
  the provider's terminal `finish_reason`: `length` raises `model_truncated`,
  a stream that ends without `[DONE]`/a terminal reason raises
  `stream_incomplete`, and a provider `content_filter` raises `model_filtered`.
  The partial text is still streamed and billed, but the turn is no longer
  stored as complete. A deterministic cut is not retried.

- **A damaged ledger `seq` is a gap, never a crash (#604)**: verification now
  accepts only an actual integer. A float (`2.7`) is no longer truncated to
  `2` and misreported as `hash_mismatch`, and `1e400` (JSON `inf`) no longer
  raises `OverflowError` out of `_seq_or_none`; both report `gap` with
  `seq: None` and leave the row count unchanged.
- **Cache counters are an audit command (#620)**: `lares audit cache
  [--tenant T] [--json]` prints each layer's hits, misses, evictions, size and
  TTL plus the tenant's retrieval epoch. `cache_report` is text-free and reads
  only counters; an empty cache is exit `0`. Counters are process-local, so the
  CLI reports its own fresh cache rather than another process's.
- **Turn traces cascade on conversation delete (ADR 0017, #603)**: schema v41
  adds a forward-only `turn_traces.conversation_id` foreign key to
  `conversations(id)` with `ON DELETE CASCADE`; the migration first deletes
  existing rows whose parent conversation is already gone. The erase's
  conversation delete is now the single cascade point, closing the
  cross-connection residue that could commit a trace between the sweep and the
  delete. On Postgres a guarded trace insert that loses the lock race gets
  `23503` and returns `None` instead of storing an orphan; SQLite rebuilds the
  table with the same constraint and keeps the four indexes.
- **Retrieval has a recall gate (#623)**: `make bench-recall` scores the
  retrieval path against a checked-in world of human-labelled neighbours and
  reports `recall@k`, p50/p95 latency, and the candidates scanned. The target
  exits non-zero on a recall drop beyond `0.02`, a p95 above `250ms`, or extra
  scanning; the fixture digest refuses a stale baseline after a label edit. The
  fixture is deterministic (hash embedder, frozen instant), so the score
  measures retrieval, not the machine. **The gate is not wired into
  `.github/workflows/ci.yml` or `nightly.yml` yet** — adding a check that can
  turn every pull request red is an Owner-side direct commit, so nothing on
  `main` runs it automatically today; run it by hand or through `make ci`.
- **Consent can be granted and withdrawn from the CLI (#617)**: `lares memory
  shares {list,grant,revoke}` creates and removes a `memory_shares` grant for a
  character in the caller's tenant. The service methods refuse to grant over
  another subject's relic (403) and a foreign character (404); revoke is
  idempotent and never deletes the source relic. A member only lists its own
  subject; an operator may name another.

- **Every settled model turn is now replayable (#56)**: finalisation writes the
  `turn_records` row from the prompt the leaf actually assembled, so history,
  budget-dropped sections and relic order are captured byte for byte rather
  than reconstructed later. The record carries the reply the user saw, the
  selected relic ids, the request knobs (`temperature`, `max_tokens`, fixture
  mode when that is the source), and the turn's usage summed over every
  successful leaf call (a fallback or a continuation therefore adds up). The
  per-turn system canary is replaced with `[canary]` and the row is marked
  `redacted`; every other byte stays exact. Recording works with tracing
  disabled, covers native streaming, the OpenAI-compatible façade and
  regeneration (an upsert on the turn), and never fails the reply — a write
  error is counted as `lares_turn_record_dropped_total{reason="write_failed"}`.
  Safety replies call no model and write no record.
- **Stored turns can be inspected without replaying them (#56)**:
  `lares replay show <conversation_id> <turn>` renders the recorded prompt
  messages, output, params, usage and retrieved relic ids, and recomputes the
  stored SHA-256 hashes over the on-disk text. A mismatch prints `MISMATCH` and
  exits `2`, so an edited row cannot masquerade as a replay. `--json` returns
  the record, the hash check and the parsed messages; reads are tenant-scoped
  (`--tenant`, default `default`). The command is read-only.
- **Two stored turns can be diffed section by section (#56)**:
  `lares replay diff <a> <b>` takes `CONVERSATION_ID:TURN` refs and reports
  persona, prompt, retrieval, params, usage and output deltas, naming the first
  differing message or offset and the added/removed/reordered relics. A changed
  persona version stays in the persona section. Identical exits `0`,
  differences exit `1`, and a missing or tampered record exits `2`.
- **A stored turn can be re-run in stub mode (#56)**:
  `lares replay run <conversation_id> <turn>` rebuilds the turn from the live
  conversation, character card and recalled relic ids, assembles the prompt
  with the same context budget, and checks the reconstructed SHA-256 against
  the stored prompt hash before running the deterministic gateway. It prints
  the replayed output, usage, any missing relics, and prompt/output match
  flags; an exact reproduction exits `0`, a difference exits `1`. The default
  is read-only, pinned by a test that leaves messages, relics, events and jobs
  unchanged. `--commit` is the only write path: it appends one
  `replay.committed` event carrying the turn id and both hashes, never text.
- **Real-model replay is explicit (#56)**: `lares replay run ... --model real`
  refuses to start without `--commit`; with it, the configured provider (or a
  fixture replay) answers the reconstructed prompt and the report names the
  served model, the captured token usage, and the diff against the stored
  output. Non-determinism is reported, never smoothed over. A provider failure
  exits `2` and writes no event.
- **A turn can leave the system as a signed, redacted bundle (#56)**:
  `lares replay bundle <conversation_id> <turn> --out <dir>` writes an
  allowlisted `turn.json` (no user id, tenant or tool arguments), a manifest
  with the payload hash and counts, and a detached HMAC-SHA256 signed with
  `LARES_BUNDLE_SIGNING_KEY`; `lares replay verify <dir>` exits `2` on drift.
- **Stored turns have a replay audit (#56)**: `lares audit replay` summarises
  retained records by tenant or conversation: hash integrity, canary
  redaction, prompt and relic counts, and the serving models. `--verify`
  rebuilds each prompt from the live conversation, card and relics, reporting
  reproducible, drifted or unavailable rows. A tampered row exits `2`, replay
  drift exits `1`, and a capped page says so (`status partial`, exit `3`)
  instead of passing a partial audit off as a complete one. `--verify` replays
  each turn under the budget recorded on the turn, not today's configuration,
  so a `LARES_CONTEXT_BUDGET_TOKENS` change is not reported as drift. The two
  underscore-private helpers the audit reuses became public (`serialize_prompt`,
  `reconstruct_turn`), and `lares.turn_replay` now declares `__all__`.
- **The retrieval order is tunable without a code change (#618)**:
  `LARES_SCOPE_WEIGHTS` is a JSON object of scope -> weight, merged over the
  `#22` defaults (`conversation 1.0, character 1.0, user_profile 0.8,
  world 0.6`) and validated at construction: an unknown scope, a non-number, or
  a weight outside `0 < w <= 1` raises `ValueError` naming the offender.
  `App(scope_weights=...)` pins the weights for that app; without it the
  variable is re-read per retrieval, so a change does not need a restart. The
  weight multiplies every
  fusion table, not only the quality signal: a weight that moves the composite
  score while leaving the fused order untouched is the "silently ignored"
  failure the card names. `character` moves `0.9 -> 1.0`, and equal fused rank,
  score and creation time fall back to the fixed order before the memory id.
- **The evidence pack now runs its proofs (#628)**: alongside `age` and
  `crisis`, the signed pack carries deterministic `tests` (controls precision,
  recall, and undo), `red_team` (adversarial cases by category and failing ids),
  `incidents` (a tabletop self-harm escalation captured and acknowledged), and
  `dsar` (a whole-subject erase that leaves only the `dsar.erased` marker).
  `build` fails when a required proof reports `passed: false`, and `verify`
  re-runs every proof, so a regression invalidates an old pack. Only counts,
  versions, and synthetic results are stored; the tabletop subject never appears.
- **The safety policy is a signed, verifiable pack (#628)**: `lares compliance
  build` exports the age and crisis matrices with the versions the code loaded,
  signs the canonical JSON with the existing evidence key, and `lares
  compliance verify` re-collects the artifacts so a pack signed before a matrix
  change fails. `--require` narrows the scope and the pack records that list.
  The pack carries no user id, message text, or verification evidence.
- **Retrieval fuses BM25 and dense rankings (#624)**: `rank_candidates(...,
  fusion=True)` adds Okapi BM25 over the turn's visible pool and fuses it with
  the dense cosine ranking and a non-lexical quality signal by reciprocal-rank
  fusion. Sorting is deterministic, each citation carries a versioned `fusion`
  receipt with every signal's rank and contribution, and the legacy
  `score()`/`retrieve()` arithmetic remains the replay reference.
  `tests/test_memory_fusion.py` reports recall@1 and nDCG@3 for both paths.
- **A reload keeps the memory receipt behind every reply (#18/#626)**: `GET
  /v1/conversations/:id/messages?receipts=1` joins the retrieval snapshot behind
  each assistant turn into the message list (selected ids, score/components,
  matched terms, reason, `trace_id`, `prompt_hash`, per-candidate `erased`).
  Bodies are resolved from the live relic, never copied into the message row, so
  an erased memory reports `erased: true`/`text: null` instead of reappearing.
  Both the snapshot and the trace reads are one bounded, tenant-scoped batch
  per page; each cited relic's body is then resolved with one tenant-scoped
  row read, so a page cites at most 32 relics per assistant turn. The console
  does not request receipts yet, so a reload there shows no chips until the
  read path is wired.
- **Tenant keys can rotate with a dual-read window (#622)**: `Keyring.rotate`
  makes a fresh key current and keeps the predecessor under `retired` in the
  same `0600` file. `AesGcmCipher.open` resolves the frame's `key_id` through
  `Keyring.load_key`, so a blob sealed before rotation still opens; new writes
  use the new id. The rewrite is atomic, a malformed retired entry fails
  closed, and a shred still removes the whole history with the file.
- **Re-seal a tenant after rotation (#622)**: `lares.rekey.rekey` reads each
  payload row through the normal open path (which resolves the retired key id)
  and writes it back through the normal seal path (which uses the current key).
  Messages are re-sealed per conversation, memories one by one, and traces by
  merge; all use the erase-safe variants, so a row erased during the run is
  refused instead of resurrected. A dry run counts the rows, and a rekey run is
  repeatable after an interruption.
- **Rotate and rekey from the CLI (#622)**: `lares crypto rotate` makes a new
  key current and re-seals the tenant's rows under it; `--no-rekey` stops after
  the rotation and leaves the dual-read window open. `lares crypto rekey` runs
  the re-seal alone with `--dry-run` and `--batch`. A rotation that would rekey
  refuses to start unless `LARES_AT_REST=seal`, so a mistaken rotation cannot
  leave rows in a half-claimed state. `--batch` and the sealing seam are
  validated before the key moves; a failure after the rotation names the new
  key id and points at `lares crypto rekey` instead of a second `rotate`.
- **Forward-only payload backfill (#622)**: `lares crypto backfill` rewrites
  the raw rows that still lack the sealed prefix in `messages`, `memories`,
  `turn_traces.spans_json`, and `turn_traces.prompt_preview` through the
  sealing wrappers (`--tenant`, `--batch`, `--dry-run`, `--json`). It uses the
  erase-safe write variants, so it cannot resurrect a row erased while it runs.
  Each table is paged by a keyset cursor, so an interrupted run resumes and a
  refused row is counted in `skipped` instead of starving the rows behind it;
  a second run reports the refusals and zero rewrites.
- **At-rest coverage and shred proof (#622)**: `lares crypto check` scans the
  raw `messages`, `memories`, `turn_traces.spans_json`, and
  `turn_traces.prompt_preview` columns and reports sealed versus plaintext
  counts per tenant. `--require-sealed` fails on any legacy row, and
  `--require-shredded` fails while the tenant key is present or any plaintext
  row remains. The scan never opens a value, so it still works after a key is
  shredded.
- **Trace prompt previews are sealed at rest (#622)**: `SealedTraces` seals
  `turn_traces.prompt_preview` under the trace row's tenant on save and merge,
  and opens it for `get`/`list` and the DSAR export. Merge stays inside the
  adapter, so the sealed preview is copied whole.
- **Trace span attributes are sealed in the adapter (#622)**: SQLite and
  Postgres seal `turn_traces.spans_json` with the row's tenant key and open it
  before parsing, so redacted span attributes are no longer readable in the
  database. Because the adapter opens the existing row before merging by span
  id and seals the result, the read-merge-write stays in one transaction and a
  late extraction still keeps the turn's earlier spans. Rows written before the
  switch stay readable; a tampered or cross-tenant blob raises `CryptoError`.

- **Memory text is sealed at rest too (#622)**: `SealedMemories` seals
  `memories.text` on save and update, and opens it in `get_memory` and
  `list_memories`, under the tenant of the memory's character path (the rule
  the adapters already use to attribute a row). It composes with the message
  wrapper, so a turn round-trips through both and the stored column is a frame.
- **Message text is sealed at rest (#622)**: with `LARES_AT_REST=seal` and
  `LARES_CIPHER=aead`, `SealedMessages` wraps the repository, writes
  `messages.text` through the AEAD adapter, and opens it on read for every
  route including branch copies, rollback, and DSAR export. The field name is
  bound inside the authenticated plaintext, pre-switch rows stay readable, a
  tampered frame raises `CryptoError`, and `seal` refuses the framing adapter.
  Coverage is visible in `lares_at_rest_writes_total` and
  `lares_at_rest_opens_total{state="sealed|legacy"}`.

- **AES-256-GCM behind the cipher port (#49/#622)**: `AesGcmCipher` seals with
  the per-tenant key from `LARES_KEY_DIR`, a 96-bit random nonce, and
  `tenant_id\0key_id` as associated data; the blob is self-describing
  (`magic|version|key_id_len|key_id|nonce|ciphertext`). A copied (even under
  identical key bytes and key id), re-keyed, or tampered blob raises
  `CryptoError` rather than returning bytes, and each authentication failure
  logs `security.cipher_auth_failed` and increments
  `lares_cipher_auth_failed_total{operation="open"}`. It is selected explicitly
  with `LARES_CIPHER=aead` and the optional `crypto` extra; a missing extra, or
  `aead` without an existing `LARES_KEY_DIR`, fails at construction rather than
  on the first `seal()`, and never downgrades to `DevCipher`. No `lares/`
  module constructs the cipher yet, so at-rest wiring, rotation and
  `keys check` remain follow-ups (P46b-2..4).
- **Readiness names its dependencies (#61/#627)**: `/ready` now returns
  `ready`, `degraded`, or `not_ready` with per-check detail for the repository,
  tenant keyring, cipher mode, extraction queue, outbox backlog and deployment
  mode. A configured-but-missing key directory, staged shred, dead-lettered
  outbox rows, lag over `LARES_OUTBOX_LAG_WARN_SECONDS`, an unwired cipher, or
  `LARES_MODE=distributed` is `degraded` (HTTP 200) instead of silently green;
  only a failing repository is `not_ready`, and that 503 keeps the documented
  `checks` body (`repository.status: not_ready`). The dead-letter count uses
  `LARES_OUTBOX_MAX_ATTEMPTS` (default 5) so it matches the budget of
  `lares outbox --max-attempts`; an unparseable threshold degrades the row
  instead of returning a 500. Adds payload-free `outbox_backlog(now,
  max_attempts)` to the in-memory and SQL adapters.
- **pgvector ANN indexes are built and rebuilt explicitly (#16/#623)**:
  `lares db reindex --index` creates a per-dimension partial HNSW index
  (`--index-kind ivfflat --index-lists N` selects IVFFlat) on Postgres when the
  `vector` extension is installed. Creation is `CONCURRENTLY` and runs outside
  the adapter lock; an invalid leftover index is dropped and rebuilt. The reader
  casts to the same `vector(<dim>)`, so the planner can use it. SQLite and the
  in-memory store keep the exact scan and report `mode: json`.

- **A model swap invalidates reads and re-embeds on reindex (#16/#623)**:
  retrieval, topic matching, and fork copy now read
  `get_embeddings(..., model=<active provider>)`, and the maintenance backfill
  treats a relic as missing until it has a row for the active model. The new
  `lares db reindex [--tenant] [--batch] [--dry-run]` rebuilds exactly those
  rows in bounded batches, keeps the previous model's rows for rollback, and
  fails on a provider error rather than reporting a partial success.

- **Embedding vectors are keyed by tenant and model (#16/#623)**: migration
  v25 rebuilds `memory_embeddings` under `(tenant_id, memory_id, model)`,
  deriving the tenant from the relic's character path. Every production reader passes the active model
  (`get_embeddings(..., model=...)`), `exact_embedding_scan` is model-scoped, and
  the fork copy refuses to relabel, so two models neither overwrite nor silently
  compare. The Postgres adapter adds the tenant
  column and moves the primary key in place.
- **An erase during `tools/call` leaves no exported trace (#592)**: a trace
  with no `conversation_id` has no conversation row to hang the #582 guard on,
  so the store sink now anchors it to `user_id`: it is refused when a
  `dsar.erased` marker for that subject exists at or after the trace began.
  The predicate travels inside the INSERT (`WHERE NOT EXISTS`), not in a read
  taken beforehand, so an erase that commits between the check and the write
  still refuses the row (#664); on Postgres the sink and the erase also hold
  the same transaction-scoped advisory lock on the subject (see docs/OPERATIONS.md).
  The collector always routes a conversation-less trace through that sink, so
  MCP tool calls — and any future conversation-less caller — are covered
  without a per-route check. A refused trace is counted as
  `lares_trace_dropped_total{reason="user_erased"}`; a live tool call still
  records its root and `tool.call` spans.
- **A failing trace collector cannot mask the settle error (#593)**: the trace
  used to be finished in a `finally:` block whose own exception replaced the
  error the turn was reporting; `_finish_trace` now catches it and the turn
  reports what it actually produced. A store write that raises — the erase
  guard runs inside it — is counted by the collector as
  `lares_trace_dropped_total{reason="write_failed"}` and leaves no row; any
  other `finish()` failure is logged by the service and counted as
  `{reason="finish_failed"}`, and neither label claims the other's cause. A
  broken metrics object no longer costs the turn its trace row: the span and
  drop counters cannot abort `finish()` before the write.
- **A pinned tenant refuses an explicit cross-region message write (#49)**:
  `LARES_TENANT_REGIONS` maps a tenant to a region. On
  `POST /v1/conversations/:id/messages`, `X-Lares-Region` is compared before
  any row is written: a mismatch is `403 residency_mismatch`, records one
  `residency.rejected` event (tenant and declared region, never message text),
  and leaves the conversation untouched; an omitted header is allowed, and an
  invalid value is `400 invalid_region`. The pin source is configuration
  because the schema has no `tenants` table yet.

- **Key custody is operable from the CLI and paired with data tenants (#49)**:
  `lares keys check` validates every `<tenant>.key` file, reports staged
  `.shredding` files, and exits 1 when a tenant that owns a character,
  conversation, or memory has no loadable key; `--no-database` checks files
  only and `--json` emits the report. `lares keys shred --tenant t1 --confirm
  t1` deletes the key and writes `tenant.key_shredded`, refusing unless the
  tenant id is typed twice. The data-tenant set comes from a new
  `Repository.list_data_tenants()` implemented in all adapters.
- **SLO alerts are checked in and gated (#627)**: `ops/prometheus/lares.rules.yml` carries alerts for request latency/errors, retrieval, audit, queue age, dead letters, insecure cipher, and embedding failures. `tests/test_observability_assets.py` (and `scripts/check_observability.py`) fail when an expression references a metric the code never emits, when a histogram suffix is mistyped, when an alert lacks severity/`for`, or when its runbook section is missing from `docs/OPERATIONS.md`.
- **SLO alerts and a dashboard are checked in and gated (#627)**: `ops/prometheus/lares.rules.yml` carries alerts for request latency/errors, retrieval, audit, queue age, dead letters, insecure cipher, and embedding failures. `ops/grafana/lares-overview.json` carries the matching request, error, retrieval, audit, TTFT, queue-age, and cipher panels. `tests/test_observability_assets.py` (and `scripts/check_observability.py`) fail when a panel target or expression references a metric the code never emits, when a histogram suffix is mistyped, when an alert lacks severity/`for`, or when its runbook section is missing from `docs/OPERATIONS.md`.

- **Request, retrieval, and audit latency expose real p95s (#627)**: `Metrics.histogram` keeps cumulative buckets and renders `_bucket`/`_sum`/`_count`, so Prometheus can compute a quantile. `/v1/admin/audit` and memory retrieval are timed, requests carry a bounded route template plus a 4xx/5xx error counter, and the HTTP verb label is bounded to known verbs. The exposition also places `_sum`/`_count` before the label block for labeled summaries, which is the form Prometheus parses.
- **Companion features get an opt-in adult gate and a regional child-safe
  floor (#628)**: `AgeGate` reads the newest stored `age_verification` and
  guards native chat, regeneration, and the OpenAI-compatible path with
  `403 age_gate_required`; self-harm support is never gated. `LARES_AGE_GATE=require`,
  `LARES_AGE_REGION`, and `LARES_AGE_MATRIX` opt a deployment in, and an invalid
  matrix fails startup. Every check appends an `age_gate` event with the
  outcome, reason, method, threshold, region, and matrix version - no evidence
  or birth date. A verification is scoped to the tenant that recorded it and
  the audit row names its tenant and conversation, so one tenant's user id
  never opens another tenant's gate and the refusal is on that tenant's
  operator page. The versioned matrix now carries a per-region `teen_quiet`
  night window that `policy_for` hands to `Policy`, so a stricter market cannot
  be narrowed by a request. The console renders an explicit AI-character notice
  with a remembered acknowledgement and an `AI companion` badge; the server
  gate never trusts that local acknowledgement.
- **Crisis replies carry regional resources (#628)**: a self-harm turn is
  routed once to `support` or `imminent`; the fixed reply appends the region's
  helplines from `lares/policies/crisis_matrix.json` and falls back to the
  international directory rather than another market's number. The matrix is
  versioned, so a reply can be tied to the data that produced it.

- **SSE replay frames persist in the store (#625)**: `stream_frames` stores
  `<turn>-<seq>` frames keyed by `(tenant_id, turn_id, seq)`. This slice is
  storage only: nothing writes or serves frames over HTTP yet, the read path
  arrives with the replay window in P07c-1b, and there is no seq-0 marker row
  holding a turn open after its frames age out. SQLite and Postgres run one
  implementation; both clones inherit `prune_stream_frames`, which applies the
  TTL and keeps the newest `keep` frames per `(tenant, turn)` regardless of gaps
  in `seq`, and `drop_stream_frames` removes a conversation's rows on erase. A
  frame's payload is capped at 256 KiB of UTF-8 bytes rather than characters,
  and `seq` must be non-negative.

- **SSE resume works across replicas (#625)**: `StreamReplay` writes every
  frame to `stream_frames` and reads a local miss from it, so a client moved by
  a load balancer gets the same frames or the same `stream_gap` from a replica
  that never streamed the turn. A journal failure degrades to the local window
  instead of failing a live stream. `lares_stream_resumes_total` and
  `lares_stream_gaps_total` count both outcomes; erase drops the shared rows.

- **SSE replay bounds are configurable (#858, #9)**:
  `LARES_STREAM_REPLAY_TTL` (default `300` seconds),
  `LARES_STREAM_REPLAY_MAX_FRAMES` (default `1024`), and
  `LARES_STREAM_REPLAY_MAX_TURNS` (default `64`) replace the hard-coded local
  window and shared `stream_frames` retention. The TTL and per-turn frame cap
  apply to both copies, the turn cap bounds the local live window, and a zero,
  negative, non-numeric or non-finite value fails config loading with the
  variable named instead of silently reverting to the default.

- **Crypto-shredding deletes the key and records exactly one event (#49)**:
  `lares.tenant_keys.shred_tenant` stages `<tenant>.key` as
  `<tenant>.key.shredding`, appends `tenant.key_shredded` with the tenant id and
  key id, then deletes the staged file. A failed event restores the key; a
  failed final delete keeps the event and raises `ShredError` naming the staged
  file. A leftover staged shred is never overwritten, and no key bytes reach the
  event.
- **Safety rules are a versioned pack, not branches in code (#41)**: the new
  `lares/policy.py` loads `{version, region, rules}` into immutable rule
  objects, resolves matching labels by priority with a deterministic `id`
  tie-break, and lints duplicate ids, unreachable rules and mandatory-rule
  relaxations against a base pack. `lares/safety.py::screen` keeps its exact
  signature and keys and now resolves over the shipped `policies/v1.json`; a
  regional `policies/<region>.json` overrides it, and an unknown region falls
  back to `v1`. The lint/eval CLI is a follow-up.

- **The documentation is a searchable, linked site (#70)**: `mkdocs.yml` builds
  the existing `docs/*.md`, the ADRs and the generated reference pages with
  Material's client-side search, and `docs/index.md` is the README rendered for
  the site (root-relative links become site paths, source links become GitHub
  blob URLs) by `scripts/gen_docs_reference.py --home`. A new `docs` CI job
  installs the pinned `docs/requirements.txt`, runs all three generators with
  `--check`, the link checker, and `mkdocs build --strict`; `make docs` and
  `make docs-check` do the same locally. `tests/test_docs_toolchain.py`
  also asserts every `docs/**/*.md` page appears in the nav, because
  `--strict` only logs a missing page instead of failing. `pyproject.toml`
  still declares no runtime dependency, and `docs/requirements.txt` pins
  only the toolchain the build actually runs.

- **Persona drift is measured per axis, not as one score (#78)**:
  `lares/persona_report.py` reports canon coverage, voice, length and forbidden
  topics separately, names the worst reply ids, and leaves an axis null rather
  than crediting a pass when it cannot judge it. `lares persona check
  --character <id> --limit N [--json]` reads the last replies from the
  repository; `--fixture` reads a transcript offline, and `make persona-check`
  runs the committed one. It is a signal, not a certification.

- **Per-tenant key custody is checked before any key is used (#49)**:
  `lares/keyring.py` loads `<tenant>.key` files under `LARES_KEY_DIR` only when
  they are regular, non-symlink, mode `0600`, owned by the process, and contain
  a non-empty `key_id` plus exactly 32 base64 bytes. A missing or looser file is
  refused, not repaired; `repr(Keyring)` shows only the key directory and
  `repr(KeyMaterial)` shows only the tenant, key id and path, so neither string
  can leak key bytes. This is
  custody only: data encryption still needs the AEAD adapter proposed in ADR
  0012, and `DevCipher` remains framing-only.

- **The cipher seam and the loud dev adapter exist before tenant data is
  encrypted (#49)**: `lares/crypto.py` defines the two-method `Cipher` port and
  a `DevCipher` that refuses construction without `LARES_INSECURE_KEYS=1`.
  Every dev call logs `security.insecure_cipher` and increments
  `lares_insecure_cipher_total{operation=...}`; it frames the tenant id and
  refuses another tenant's blob, but does not encrypt. ADR 0012 proposes the
  optional AES-256-GCM extra and the rotation story; no base dependency is
  added, no call site is switched, and per-tenant key custody is the next
  slice.

- **Prompt-injection scoring is deterministic and versioned (#44)**:
  `lares.injection` scores instruction override, role/delimiter forgery,
  exfiltration, bounded base64/hex/rot13 decodes, and multilingual seeds;
  a hit is labelled `quoted` and scaled below the threshold only when it lies
  inside a balanced, paired quotation; a narration prefix the text writes for
  itself ("story:", "for example:") is not provenance and exempts nothing,
  because the scored text is attacker-controlled. Quoting one's own payload
  still exempts, since the scorer is not told who wrote the text.
  `lares bench security --redteam` runs the committed
  `tests/fixtures/redteam.jsonl` corpus (direct, indirect, encoded,
  multilingual, multi-turn, memory-persisted, quoted, ordinary) and prints the
  scorer's attack success rate and benign false-positive rate; it fails above
  5% ASR or 2% FPR. ASR is measured on the scorer, not on model compliance.
  A blocked turn is now refused in the chat prelude, before extraction and the
  model call, and recorded as a `prompt_injection` decision with the score,
  labels, scorer version, and `decision_id`; the blocked user message is kept
  for the user's record but excluded from later history. Quoted fiction is
  answered and logged as `quoted_exempt`. Each turn also plants a
  `new_canary()` marker in the system prompt; a marker found in a reply, a
  streamed delta, a memory write, or a stored trace is replaced/dropped and
  raises a `security.critical` event with a `canary_leak` decision, while logs
  and trace previews redact markers as `[canary]`.
- **Recalled memories are labelled untrusted data in the prompt (#44)**:
  `lares.promptguard.wrap_retrieved(kind, text)` puts each memory, lore, tool,
  web, or recall payload inside a typed
  `<data kind="..." trust="untrusted">` block. Payloads are normalised first:
  control and zero-width characters are removed, a forged `data` tag is
  backslash-escaped, and instruction-shaped lines keep their text with a
  visible `[escaped]` quotation marker. `lares.llm` now wraps every recalled
  memory on both the legacy and the token-budgeted assembly path, so the label
  travels with the prompt text. `new_canary` and `scan_output` /
  `scan_surfaces` are the canary primitives; the deterministic scorer, the
  clarify/refuse enforcement, the red-team bench, and the critical-event
  wiring are the next slice of the card. Stdlib-only: no schema, dependency,
  model call, or network.

- **An episode carries an extractive, cited summary (#14)**: one `[turn N]`
  line per linked relic quoting the relic body, so every line is traceable to
  a source turn and no model is called. It spends at most `SUMMARY_MAX_TOKENS`
  (60) tokens, whole lines only, and records how many relics it dropped. The
  text is stored under `episodes.meta.summary` with a digest of the linked
  relics: correcting a relic supersedes it in place, the digest stops
  matching, and `lares episodes list` hides the stale text and reports
  `stale` until `lares episodes rebuild` refreshes it. No schema change, no
  dependency; with `LARES_EPISODES=0` nothing is written and retrieval output
  stays byte-identical.

- **The gate's Owner-side route is named, not a push branch protection refuses
  (#576)**: `docs/OPERATIONS.md` said trust-root files change by a "direct
  commit on `main`". Branch protection (`enforce_admins: {enabled: true}`,
  `allow_force_pushes: false`) and ruleset `28843015` (`bypass_actors: []`,
  `non_fast_forward`) refuse that for the Owner too. The doc now names the real
  route - amend the setting out of band, commit, restore it, confirm with
  `GET` - and states that the act is unreviewed by design, for
  `.github/workflows/*` as well, where the #561 fence refuses any head whose
  workflow set differs from base.
- **The audit ledger's hash chain is a pure module with named divergences
  (#47)**: `lares/audit.py` builds a row from `(seq, tenant_id, event_type,
  actor, payload_json, created_at)`, hashes `prev_hash || canonical_json(...)`
  with sha256, and verifies a range. A missing, null, or non-integer `seq`
  is `gap`, a predecessor
  that does not name the prior row is `orphan`, and a recomputed hash that
  differs is `hash_mismatch`; the first divergence carries its exact `seq`.
  Per-tenant chains interleave in one global sequence, and a mid-chain range is
  anchored either explicitly or by `allow_truncated_head`. Storage, the
  migration, the export bundle, and the CLI land in the stacked slices; nothing
  appends yet.

- **PII is detected and redacted on the log and trace surfaces (#48)**:
  `lares.pii` deterministically finds e-mail, E.164/CJK phone, Luhn-valid card,
  US SSN, CN resident id, and IBAN spans after NFKC/zero-width normalisation.
  `JsonFormatter` applies the versioned `logs` policy to the message, nested
  fields, and exceptions, so every existing `log_event` call is covered without
  a call-site change; traces keep the last four characters of a span. The new
  `lares audit pii --surface logs|traces` is an explicitly post-hoc residual
  scanner, and `--corpus` prints per-class recall and false-positive rate
  against the committed fixtures (currently 100% recall per class, 0% FPR over
  50 positive and 60 benign records). Detection is stdlib-only: no model call,
  network, migration, or dependency. Memory tagging, tokenisation, prompt
  redaction, and DSAR PII coverage remain follow-ups on the card.
- **A turn is assembled from one token budget instead of a character cap
  (#23)**: `LARES_CONTEXT_BUDGET_TOKENS` sets one budget for the whole
  prompt. `assemble_messages` now spends it through `context_budget.plan`
  across the rendered persona/canon, the retrieved relics, the conversation
  history and the user turn, in the fixed most-stable-first order. The
  persona/canon and the user turn are pinned: a budget too small for them
  still renders the turn, and the `prompt.assemble` trace span records
  `context_tokens_used`, `context_over_budget` and the dropped item ids
  instead of hiding the decision. A recalled relic ranks above a raw turn,
  so overflow spends the oldest history first and only then the least
  relevant memory. With the variable unset the legacy
  `LARES_HISTORY_MAX_CHARS` cap is unchanged, byte for byte.
- **One oversized relic is capped, and duplicate relic text is charged once
  (#521)**: `context_budget.sections_from_turn` accepts `max_item_tokens`,
  which puts that cap on every relic section so `plan()` truncates a memory
  too long to use whole instead of letting it evict the other relics; the
  relic stays ranked by its capped cost, and a capped relic is shortened, not
  summarised. Relics whose `text.strip()` matches are collapsed to one section
  before allocation — the highest-utility copy, ties to the earliest — so the
  same text no longer spends the budget twice. Both are opt-in at the call
  site: with `max_item_tokens` unset a relic is not capped, and
  `collapse_duplicates=False` keeps every copy.
- **The console streams a reply and shows what grounded it (#66, #487)**: the
  room posts to `...messages?stream=1` and reads `meta`/`chunk`/`done`; the
  `done` payload becomes the turn's evidence (relics used and written, critic,
  grounding, and one citation chip per relic), and the latest reply can be
  re-run via `/regenerate`. Citations are live-only (not persisted yet).
  Messages and memories follow `next_cursor` because a first page is the oldest
  rows; switching rooms aborts the stream. No API or persistence change.

- **The console speaks English and Chinese as one page (#66, #493)**: a
  masthead switch (EN / 中) rewrites the static chrome, the dynamic notes,
  labels and buttons, and the date/time formatters together, persists in
  `localStorage`, and sets `<html lang>`. `lares/web/locale.js` is a small
  classic boot that owns the single `[English, Chinese]` table and rewrites the
  tagged chrome from the saved locale before the page is shown, so a Chinese
  choice never flashes English; `lares/web/i18n.js` keeps the no-build module
  for runtime switching and the date/time formatters. The page keeps English
  fallbacks for a browser without scripts, and `Intl.DateTimeFormat` now takes
  the chosen locale instead of `undefined`, so an English page never prints
  年月日 and a Chinese page is Chinese through its dates. A test derives every
  `t()`/`plural()` key and every `data-i18n` key from the shipped files, and
  fails when either locale is missing or empty. No API or persistence change.

- **The console forgets a relic only after confirmation, and can undo it
  (#66, #485)**: the relic ribbon now sends `DELETE /v1/memories/{id}` only
  from an inline `Forget this relic?` confirmation, so a first click cannot
  destroy anything. It lists memories with `status=all`, hides only
  `superseded` rows, and keeps a forgotten relic visible as a dated tombstone
  (`meta.deleted_at`, `meta.tombstone_reason`). While
  `meta.undo_expires_at` is open, `Undo` calls `POST /v1/memories/undo` with
  `meta.undo_token` and restores the row; an expired tombstone says
  `undo window closed` instead of offering a token the service would reject.
  The shared date formatter now reads the service's epoch-second timestamps,
  which also fixes the transcript's dates. No API or persistence change.
- **A proactive send is grounded and explains itself (#37 / P34a)**: the new
  `lares/planner.py` composes a message from one relic retrieval already
  returned, records its `memory_ids` and a `reason_code`, refuses a text that
  repeats the recent window (`redundant`) or a relic sent inside the novelty
  horizon (`used_recently`), and returns `no_send` rather than inventing
  content. Channel formatting is `inbox` / `push` / `email` within documented
  caps; the planner is pure (no model call, no socket). The decision row now
  carries `text`, `memory_ids`, `reason_code`, `format`, and `subject`.

- **API keys expire, and rotation can overlap (#7)**: `api_keys` gains
  `expires_at` through a forward-only, replay-safe v22 step (NULL means never
  expires, so existing rows are unchanged). `lares keys create --ttl` sets a
  deadline and `lares keys rotate --overlap` stores the replacement before
  retiring the predecessor at the deadline; `--overlap 0` revokes immediately.
  Auth answers `key_expired` distinctly from `key_revoked`, and `lares keys
  list` prints the expiry.

- **The API and CLI references are generated and drift-checked (#70)**: the
  Lares CLI parser lives in `build_parser()` so a stdlib generator
  (`scripts/gen_docs_reference.py`) renders `docs/reference/API.md` from
  `lares/openapi.json` and `docs/reference/CLI.md` from the real argparse tree;
  `--check` exits `1` on any drift. `scripts/check_docs_links.py` fails on a
  relative link or `#anchor` that does not resolve. No runtime dependency was
  added (`pyproject.toml` still declares `dependencies = []`).

- **A reported-speech frame no longer hides a carried claim (#18)**: the
  grounding scorer charged the reporting words against the relic, so
  `You told me that you prefer tea over coffee.` was reported unsupported
  against the relic `I prefer tea over coffee.` even though the clause was
  fully carried. `You told me that` / `she said that` is now peeled before the
  claim is scored, while a frame with nothing behind it is still not a claim
  and a reversed clause (`prefer coffee over tea`) still fails the order guard.
  Default grounding suite: framing recall `0.000 → 1.000`, overall recall
  `0.857 → 1.000`, precision unchanged at `1.000`.

- **The room says what just happened, where it happened (#66, #497)**: creating
  a Lar selects it silently and writes “{name} has moved in.” into the room
  note instead of leaving it in the closed form; a Lar with no conversation
  shows the ready line, and the form status is cleared. The niche's accessible
  name is derived from its own visible text, so it is never an English label
  around a Chinese room. Service tokens (`block`/`support` screening verdicts,
  `status.quarantined`, the Hearth's candidate kinds) and the `lar` badge now
  resolve through one token-family table, so a Chinese room never prints an
  English service word; a test derives those families from `app.js` and every
  token in each has copy in both locales.

- **The console keeps a day room and a hearth room (#66, #494)**: the palette
  is now one token contract with a light set and a dark set, and a masthead
  toggle stores `lares.theme`, flips `data-theme` and `color-scheme` on
  `<html>`, and updates `meta[name=theme-color]`. `lares/web/theme.js` resolves
  the first value from the stored choice or `prefers-color-scheme` before the
  stylesheet paints, so the night theme never flashes light. Muted, bronze and
  sage text tokens were raised to at least 4.5:1 on their own ground in both
  themes. No API or persistence change.

- **The console has a lararium face, not a generic three-column app (#66,
  #495)**: an altar seal in the masthead, a monogram seal and chip meta in the
  room header, an ember strip and breathing glow in place of a progress bar, a
  transcript rail with a diamond per turn, an archive rail with dashed
  tombstone marks, and line art for the empty room. On a phone the composer
  sticks to the bottom of the room. Inline SVG and CSS only: no new asset,
  dependency or build step, and no API or persistence change.

- **A model-backed extractor declares its output external (#21 21c)**:
  `ModelExtractor` is the first caller of `extraction_payload()`: the turn text
  reaches the model only inside the nonce-delimited, escaped block, and the
  reply is parsed strictly (a JSON list, a `quote` that appears exactly once in
  the turn to become evidence). Every candidate is declared
  `trust_tier="external"`, so 21b's admission quarantines it and only
  `Memory.release()` makes it retrievable. The adapter fails closed on a
  completion error, a non-JSON reply, a wrong type, over-long text and more
  than `max_items`; `HeuristicExtractor` stays the default, and the
  CompanionBench v0/v1 report is byte-identical.
- **Embedding writes carry one identity per tenant, and there is an exact
  scan (#459, #460, #461)**: `save_embedding` compares the offered
  `(model, dim)` with the same tenant's stored rows — the v19 `model` /
  `embedding_dim` columns already carry them — and refuses a disagreement with
  the new `EmbeddingDimensionMismatch`, which names stored and offered
  identities. `exact_embedding_scan(tenant_id, vector, k)` is the reference
  reader: the tenant's stored JSON vectors ranked by cosine, descending, with
  the memory id as tie-break, implemented once for the in-memory and SQL
  adapters (Postgres inherits the SQL body). The Postgres adapter probes for
  the `vector` extension once per open, logs one line with the mode, exposes
  `embedding_index_mode()` (`json` or `pgvector`), and orders by `<=>` when
  installed; without it the JSON path answers and nothing raises. No DDL: the
  stored column stays TEXT and the JSON literal is cast for the comparison, so
  a typed vector column remains a later migration.
- **`lares audit turn <id>` reads one turn as a record plus its retrieval (#18, P16b)**:
  the additive CLI subcommand joins the tenant-filtered `turn_traces` row with the
  `turn_retrievals` snapshot for the same turn id, so one command shows what the
  turn stored (status, `prompt_hash`, spans, `prompt_preview`) and the ranked
  candidates with the same score breakdown `audit retrieval` prints. `--json`
  returns `{"turn": ..., "retrieval": ...}`; text prints the trace then the
  retrieval block, rendered by a helper shared with `audit retrieval` (whose
  output a characterisation test now pins byte for byte). `--tenant` defaults to
  `default`, matching `auth.current_tenant()`; a missing turn and another
  tenant's turn both exit `2` with the same message, while a stored turn whose
  snapshot was pruned still exits `0` with `retrieval: null`. Candidate display
  text is resolved with the requested tenant (`resolve_candidate_text` gained an
  optional `tenant_id` kwarg; its default `None` keeps the offline call
  unchanged), so a corrupt snapshot naming another tenant's memory id renders
  `text: null` instead of that tenant's body. No schema change; rollback is a
  revert of the CLI and helper commits.

- **The memory suite is the fifth release-gate suite (#24, 21a-2)**:
  `run_all_benchmarks()` now runs `run_memory_suite()` with the fixed
  `MEMORY_GATE_SEED = 20261206` under the `memory` results key, so
  `make bench-gate` prints a `memory PASS/FAIL measured=… baseline=… threshold=…
  delta=…` row next to the untouched four and a memory regression exits `1` with
  `regression: memory`. The block self-describes `seed`, `turns`, `sessions` and
  `checks` (58) and publishes a flat `cases` list, so the gate scores the
  fraction of passing cases instead of trusting the suite's aggregate `passed`
  flag — a report saying `passed: true` over a red case now fails the gate
  (measured `0.983`) instead of passing it. `_suite_score` prefers measured items
  over that flag for exactly this reason. The row is the full 58-check world
  (4 sessions, 46 turns at that seed, ~0.3s), deterministic because the suite
  reads no clock and takes no CLI seed from the gate: two `run_all_benchmarks()`
  calls return the identical `content_hash`.
  `benchmarks/thresholds.json` and `benchmarks/pinned-baseline.json` gain the
  `memory` category (four original scores unchanged at `1.000`; the baseline was
  regenerated from this slice's diff on `aefb393d`, not from a merge sha), and
  `lares eval registry` lists it like the other four. `--holdout` still does not
  partition memory (`holdout.PARTICIPATING` unchanged). No schema change.
- **A write from an untrusted source is quarantined, and the tier now moves the
  score (#21, P18b)**: `Memory.status` gains `quarantined`. A candidate that
  declares `imported` or `external` provenance is stored under that status and
  skipped by the default `list_memories` read and by both the live and `as_of`
  ranking paths — it reaches no prompt and no historical view — while
  `include_all=True` still returns it for audit. Admission (`admit_write()`)
  resolves the tier once and freezes it into `meta.source_trust` before the row
  is saved, so the v19 column, the ranker and the quarantine decision use the
  same key; a quarantined candidate cannot dedupe into, refresh, or supersede an
  active relic, and an evidence-less untrusted candidate is stored for review
  instead of being rejected (a candidate whose evidence contradicts its span is
  still rejected). `Memory.release(confirmed_by=...)` promotes a row to `active`,
  records who confirmed it under `meta.quarantine`, and keeps the tier.
  Retrieval multiplies the score by `trust_factor = min(1, trust/0.8)` —
  `extracted`/`user_confirmed`/`user_authored` are `1.0`, `imported` `0.625`,
  `external` `0.375` — applied once inside the shared scoring path and published
  as its own component; the default store ranks exactly as before and
  CompanionBench v0/v1 output is byte-identical. No schema change: the status is
  a value of the existing column, so the rollback is a revert plus
  `UPDATE memories SET status='active' WHERE status='quarantined'` (an older
  binary refuses the new value, so run it before the old build). The extractor
  still does not call `extraction_payload()`; that is slice 21c. See
  `docs/adr/0010-quarantine-and-trust-weight.md`.

- **Untrusted text is wrapped in data delimiters before extraction (#21, P18a-2)**:
  `lares/untrusted.py` generates a per-payload sentinel and escapes sentinel-shaped
  sequences so content cannot close the block early (including a payload that
  echoes an earlier block's token). It prefixes instruction-shaped lines, and a
  role marker or special token counts anywhere in the line, also when a BOM or
  zero-width character hides it, so a payload cannot impersonate a role marker,
  a special token, or a markdown instruction heading. `extraction_payload()`
  carries the "this block is data" rule with the block. A red-team fixture with
  six injections and three hardening samples reports attack success `0/9`
  against `9/9` for raw passthrough, judged by an oracle written independently of
  the module's own classifier. This is a prompt-level boundary: the backslash
  inserted into a forged sentinel is cosmetic to a tokenizer, the per-payload
  nonce is the unforgeable part, and the escape prefix is a visible quotation
  marker rather than a silent rewrite. No schema change: this slice owns the
  delimiter primitive; quarantine and trust weights follow with v19.

- **A do-not-remember rule is owned by its principal, not by the request
  body (#356)**: rule routes stored whatever `user_id` the body named while the write path
  keyed memories by the conversation's `user_id` (default `keeper`), so a member's rule
  could match nothing. `lares/controls.py::pattern_owner()` is now the single producer of
  a rule's subject — the authenticated `sub`, with `admin` and the service modes
  `static`/`api_key` allowed to name another subject and a member refused with `403
  subject_mismatch` before any row is written. Write admission resolves the same key, and
  a suppression is reported on `memory.written` as `suppressed` (rule id and text hash,
  never the text). Admission runs at conversation creation and before the turn is
  persisted, so a refused create or turn leaves no row, no `message.user` event and no
  change to `conversation.turn`; a safety support turn is answered before admission is
  considered. **Upgrade:** with authentication enabled, a conversation created before this
  release that still carries `user_id=keeper` is refused with `403 subject_mismatch` for a
  session member, because the member may not own another subject's writes. Start a
  conversation under the principal instead (or keep using the static operator token, which
  is privileged); there is no data migration for `conversation.user_id`. See
  `docs/OPERATIONS.md`, "Do not remember". An API key is a tenant credential, not a
  per-user one: it may name any subject in its own tenant, so key holders hold the
  tenant's scope (ADR 0003, addendum 2).

- **A turn's prompt is assembled under one token budget (#405)**: `lares/context_budget.py`
  estimates tokens per section (CJK one per character, other text four per token,
  times a calibration factor), keeps persona, canon and the user's message whole
  at any budget, spends the rest by marginal utility per token, truncates
  summaries before dropping relics, and prefers the newest history turns: the
  band is ranked by recency, but the ranking is per token spent, so a much
  shorter older turn can win against a long recent one. The same sections and
  budget always produce the same allocation, and sections are ordered
  most-stable-first so a provider's prompt cache can match the prefix.
- **Memory scope, trust and provenance are columns, not JSON lookups (#403)**:
  migration `19` adds `memories.scope`, `scope_id`, `source_trust`,
  `provenance_ref` and `memory_embeddings.embedding_dim`, `index_version`, with a
  one-time backfill that derives them from `meta` so an existing database keeps its
  meaning. A derivation cannot be indexed, cannot be `NOT NULL`, and changes when
  someone edits `meta`; retrieval orders by scope, so the column is the honest
  home. Every write after the step derives the same values through the same
  helpers, so a row written today is not left at the defaults and does not have
  to be re-derived later; `embedding_dim` is the stored vector's length, so a
  vector is comparable only to one of the same dimension. `scope_id = ''` marks
  a row whose scope has no owning id. See ADR 0009.

- **A rule whose subject is gone is visible instead of silently inert (#421)**:
  `GET /v1/memories/do-not-remember` returns `subject_present` per rule and the
  tenant-wide `orphaned`/`subjects` counts, and `?all=true` (admin, `static`,
  `api_key`) lists every subject's rules where a member still sees only its own
  and gets `403 subject_mismatch` for the tenant view. Reachability is read from
  `conversations` and `memories` at request time: no schema change, no sweep.

- **Evidence gate now fails closed when the runner has no key (#351)**: the
  `audit:required` gate used to exit 0 with `evidence gate: skip (key)` on a
  runner without `LARES_EVIDENCE_KEY`, so a green `evidence` check proved that
  zero bundles were verified. `scripts/check_evidence_bundle.py` now fails
  (`evidence gate: fail (key)`, exit 1) when the PR closes such a card and
  neither key variable is set. `--allow-skip-key` is the only way to get the old
  outcome: it prints `skip (key)`, adds a
  `::warning title=evidence gate skipped (key)::` annotation under Actions, and
  exits 0. CI never passes it - the evidence job passes `--require-key` - so a
  green check there means a bundle was actually verified. `--require-key` keeps
  its meaning, and with a key present every existing failure (missing, stale,
  unsigned, non-ancestor bundle) still fails closed.

- **Persisted tenant deficits (#58)**: `v17` adds `queue_tenants`, and
  `claim_job` on all three adapters now orders by
  `priority + aging + deficit`. Every claim rotation credits each tenant that
  still has pending work and every claim spends a credit, so a tenant served in
  the last rotation ranks behind one that was not — across ticks and across
  workers, which the in-memory `served` list could never do. The balance is
  clamped at zero (a debt, never a bank), `LARES_QUEUE_DRR=0` restores the pure
  rotation, and a database that has not migrated to `v17` claims exactly as
  before. The rotation shipped in `#386` is unchanged and still does its job
  inside one batch; this is the part that survives the process. Balances are
  dropped with the backlog they belong to, and `PostgresRepository.reset()` now
  truncates every table the ladder creates — its hand-written list had drifted,
  and the new table is what made the leak between contract tests visible.
- **Lore reset (#399)**: `v18` adds `lore_entries`, and the hand-written
  `PostgresRepository.reset()` truncate list did not learn the table, so
  `test_every_migrated_table_is_truncated_by_reset` was red on `main`. The
  table is now in the list; the test is green again.
- **Snapshot prune (#393)**: `lares backup prune --out DIR` reclaims
  content-addressed blobs no manifest names any more, plus temporaries from a
  crashed snapshot, and deletes nothing unless `--prune` (or
  `LARES_BACKUP_PRUNE=1`) is passed; `--dry-run` lists and removes none. Grace
  is measured on each file's own mtime, a missing or broken `snapshot.json`
  fails closed with zero deletions, and deletion holds the same lock `snapshot`
  publishes under with a re-check on every candidate right before it is
  unlinked, so a blob a concurrent snapshot re-promoted survives the sweep.
- **Chaos drills (#65, slice 1)**: `lares chaos run` injects a seeded model
  fault and fails unless the fault both landed and the invariants held — a run
  that never failed a call is a violation, not a pass, and the report carries
  the counters it stands on. `FaultyGateway` refuses to build unless
  `LARES_CHAOS=1` is set, so a drill cannot reach a deployment by accident. One
  seed reproduces one fingerprint; wall-clock durations stay out of it.
- **Backup drills and the recovery runbook (#64)**: `lares backup drill
  --snapshot <dir> --report <path>` (or `--database <url|path> --out <dir>` to
  take the snapshot first) proves a SQLite snapshot restores, times the scratch
  restore and comparison, and writes the quarterly artifact: `restore_seconds`,
  `snapshot_seconds`, `restored`/`note` from the verifier, `rpo_seconds` and
  `within_rpo` against the 5 min target, `rows_compared`, every mismatch by
  table, and `restore_without_keys` — the outcome of restoring in a subprocess
  whose environment has every URL/DSN/key/secret/token/password variable removed
  (including `LARES_DATABASE_URL` and `PGPASSWORD`), with the scrubbed names
  listed. `rto_measured` is false: the artifact does not claim the scratch
  restore time as RTO. A Postgres snapshot is refused, because the verifier only
  lists the dump and cannot prove a restore. A failing drill still writes the
  artifact and exits non-zero. `docs/RUNBOOK-BACKUP.md` documents the RTO/RPO
  targets, that the Postgres snapshot is a logical dump with no WAL replay, the
  physical-base-backup PITR path, where keys live, and the documented failure
  mode of restoring without them.
- **Snapshots and restore verification (#64)**: `lares backup snapshot
  --database <url|path> --out <dir>` copies a SQLite database through the
  online-backup API, never a file copy of a live database, and runs
  `PRAGMA integrity_check` on the copy. `snapshot.json` beside it records the
  format, the redacted source, the schema version, per-table row counts, a
  per-table row hash, a content hash over `(table, id, timestamp)` and the
  SHA-256 of the data file; the manifest is hashed too, so a hand edit shows.
  `lares backup verify --snapshot <dir> [--target <db>]` restores the copy into
  a scratch database, re-checks integrity and the recorded migration digests,
  recomputes every recorded number from the restored rows, and exits non-zero
  naming the table and the row count that differ. `--target` refuses a snapshot
  whose schema version is not the target's, before any restore starts; a
  Postgres target is read through the Postgres arm, password in the
  environment rather than on the command line, and a Postgres dump is proven by
  its digest plus `pg_restore --list`.
- **Currency-safe ledger aggregation (#4)**: a ledger row already carries the
  currency of the price card that billed it; `usage_totals`, `lares usage
  report`, and `lares audit usage` now key every bucket by
  `(group, currency)` instead of adding across currencies. A window holding
  more than one currency reports `totals.cost = null` plus `totals_by_currency`
  and prints one TOTAL line per currency — previously 1 USD + 2 GBP rendered
  as `3.0 mixed`. `usage_spend` gained a `currency` filter, and `BudgetGuard`
  is denominated by `LARES_BUDGET_CURRENCY` (default `usd`), so a gbp row can
  no longer be spent against a usd limit. Single-currency ledgers keep the
  same output; the in-memory, SQLite, and Postgres adapters share one
  per-currency contract test.
- **Tenant fairness within a rotation (#58)**: `LARES_QUEUE_BATCH` (default 10)
  is how many distinct tenants one claim rotation serves before restarting —
  not a cap on claims per tick (that is the worker's `max_jobs`). Within a
  rotation a tenant already served is skipped (`claim_job(skip_tenants=…)` on
  all three adapters), so a tenant holding a hundred jobs cannot starve a
  tenant holding one. A new rotation starts when only served tenants remain, so
  the tick does not end early.
- **Queue gauges the card asked for (#58)**: `/metrics` gains
  `lares_oldest_job_age_seconds` and `lares_dead_letter_depth`; the claim-wait
  summary is renamed to the card's `lares_claim_latency_seconds`. One name per
  measurement, and the old name is gone rather than aliased, so a dashboard
  cannot quietly keep reading two spellings of the same number.
- **Invoice reconciliation (#390, slice 2 of #4)**: `lares usage reconcile`
  compares a provider invoice CSV with the ledger, triple by
  `(tenant, currency, model)` rather than a grand total. It reads
  `usage_totals` once, reports differences and both missing directions in
  separate sections, and exits `0` within tolerance, `1` on a mismatch, `2` on
  a malformed invoice (unknown/missing/repeated columns, sub-micro or negative
  cost, bad currency, or an invoice period that is not the requested window).
  Read-only: the ledger is never rewritten from an invoice.
- **Embedding cache (#59, first layer)**: `App` keeps embedding vectors in a
  process-local, tenant-scoped cache keyed by `sha256(model version, text)`, so
  a repeated turn does not pay the provider again. Bounded by
  `LARES_CACHE_ENTRIES` (default 512), `LARES_CACHE_TTL` (default 300 s; `0`
  means never expire) and switchable with `LARES_CACHE_EMBEDDINGS`; eviction is
  LRU on a monotonic clock. Concurrent misses for the same texts collapse into
  one provider call and every caller receives that result. A hit is still
  served while the embedding circuit breaker is open, and a provider failure is
  counted once per flight rather than once per waiter.
- **Retrieval cache (#59, second layer, benchmark/direct-call scope)**: a
  repeated identical query returns the same relic ids in the same order from a
  process-local cache keyed by tenant, character, branch, normalized query and
  the tenant's index epoch, so it skips the ranking pass without changing the
  answer. The layer is not reached from a request path yet: every `App` call
  site asks for ranked candidates (`candidates_out`), and a caller that needs
  those rows takes the cold path by construction. Wiring one real route is a
  named follow-up, not silent debt. Every memory write `App` performs bumps the
  writing tenant's epoch (another tenant's warm entries are untouched; the six
  out-of-band writer sites named in the PR risk note can stay stale for up to
  one `LARES_CACHE_TTL`), the result objects are re-read from the repository and
  `Memory.touch` still advances recency on a hit, and a warm retrieval still
  writes its `decision.recorded` event. A hit also re-checks the validity
  window at both ends and the row status: a relic the cold path would drop at
  `now` is never served warm, and a relic whose window opens after the fill
  forces a fresh ranking. The tenant-isolation test pin is a **test-pin repair,
  not scope creep**: a character is single-tenant, so the fixture now writes its
  tenant-a relic under a second tenant-a character, and the assertion by name —
  one tenant's write does not retire another tenant's entries — is unchanged.
  Switch it off with `LARES_CACHE_RETRIEVAL=0`; key construction is fail-open,
  so a broken key takes the cold path instead of failing retrieval.
  Invalidation is in-process only — the shared tier and cross-process
  invalidation are the next card.
- **Admission control and saturation shedding (#60)**: turns behind a global
  in-flight cap with a per-tenant share get an immediate `429 overloaded`
  instead of queueing, and three consecutive slow turns narrow the cap while
  the service is saturated, restoring it only after the newest sample has
  stayed below threshold for the configured cooldown — time on the service
  clock rather than a sample count, and renewed heat restarts that cooldown.
  One outlier cannot shed every model turn. Every route that spends a
  model turn passes admission: native message and regenerate, the native
  stream, and both arms of `POST /v1/chat/completions`; reads, `/health`,
  `/ready` and `/metrics` stay available. The refusal is the documented error
  envelope, carries `Retry-After`, and `/health` plus `x-lares-degraded`
  publish the phase.
- **Queue audit and claim-wait latency (#58)**: `lares audit jobs [--tenant]
  [--json]` prints depth per state, pending depth per priority, the oldest
  pending wait, and the dead-letter count. `Repository.job_aging()` returns
  timestamps rather than ages, so the wait is computed at the caller's clock
  and a test never has to sleep; `job_stats(tenant_id=...)` narrows every
  number, including the dead-letter count. The claim-wait summary is recorded at
  the claim because a wait distribution cannot be reconstructed from a scrape
  (shipped as `lares_queue_claim_wait_seconds`, renamed to
  `lares_claim_latency_seconds` in the entry below — the old name is gone, not
  aliased).
- **Queue metrics at scrape time (#58)**: `/metrics` gained
  `lares_queue_depth{state="..."}` and
  `lares_queue_depth{priority="<n>",state="pending"}`, recomputed from the jobs
  table on every scrape. Depth is deliberately not a counter: a counter that
  increments on enqueue drifts the first time a process dies holding a lease,
  and a drained priority level now loses its series instead of reporting a
  final, stale `0`. A repository failure increments
  `lares_queue_metrics_failed_total` and the endpoint still answers `200`.
  Tenant ids are not labels, because `/metrics` is unauthenticated.
- **Dead letters and `lares jobs` (#58, slice 2)**: a job that exhausts
  `max_attempts` now lands in `dead` rather than `failed`, keeping its payload,
  `last_error`, `dead_at`, and the full `attempt_errors` list — the last error
  alone is not enough to decide whether a job is worth replaying.
  `lares jobs dead [--tenant]` lists them, and `lares jobs replay --dead
  [--tenant] [--limit]` puts them back with `attempts = 0` and the history
  intact. Replay refuses to run without `--dead`, so a mistyped command cannot
  reset a queue that is working correctly. `prune_jobs` collects `dead` and
  legacy `failed` rows.

- **Packaging (#271)**: `make dist` builds `dist/lares-<version>-py3-none-any.whl`
  and `dist/lares-<version>.tar.gz` through setuptools' PEP 517 hooks, with no
  `build` package and no network; `release-dry-run` lints the release workflow
  and then calls that same target, so the two can never describe different
  builds. `tests/test_packaging.py` installs the wheel into a fresh virtualenv
  with `pip install --no-index --no-deps` and imports `lares`, `lares.cli` and
  `lares.server`, so a wheel that reaches for an undeclared dependency or drops
  package data fails in `make ci`.
- **Job priority and bounded aging (#58, schema `v16`)**: `jobs.priority`
  (default `0`) orders claims ahead of FIFO, and a pending job's effective
  priority grows by one point per `LARES_QUEUE_AGING_SECONDS` waited, capped at
  `LARES_QUEUE_AGING_CAP`. The cap is the point: unbounded aging would let any
  backlog outrank a fresh urgent job. A row written before `v16` claims at
  priority `0`, so a queue with no priorities behaves exactly as before. `v16`
  also adds `dead_at`, `last_error`, and `attempt_errors` for dead letters, and
  `job_stats()` reports `priority:<n>` and `tenant:<id>` depths. Both the
  in-memory and SQLite adapters apply the same arithmetic, and the contract
  tests run the same fixture against both.
- **Undo and the bulk contract (#365)**: `POST /v1/memories/undo` applies each
  matched row and reports it separately (`results` with `restored`/`expired`/
  `failed`, plus `failed_ids`). A save that fails mid-loop leaves the stored row
  tombstoned and retryable with the same token instead of half-restored, and a
  call whose restorable rows all fail is `500 undo_failed` rather than a
  misleading `410`. The bulk response field `token_consumed` is now
  `token_replay_safe`, the guarantee the server actually makes: a replay
  converges (delete) or reports `preview_stale` (patch), and nothing records the
  token. The forget-topic `selector` accepts exactly `character_id`, `scope`,
  `scope_id`, `text_contains`, `pinned`, `kinds`, and `branch`; any other key is
  `400 bad_request` instead of being silently ignored, and `docs/API.md` plus
  `lares/openapi.json` list the same set.
- **Bulk preview (#358)**: `POST /v1/memories/bulk/preview` names explicit ids
  (at most 400, at most 200 matched) and returns the per-row diff plus a `c1.`
  HMAC token that expires in 300s, without writing anything — not even an
  event. The token binds the operation, the id list, a SHA-256 of each row's
  canonical state, the tenant and the principal, and carries no relic text; it
  passes the same character guard as the single-id routes. A deployment without
  `auth_secret` gets `503 controls_unavailable` instead of an unsigned preview.
  `PATCH`/`DELETE /v1/memories/bulk` take only that token, re-read every pinned
  id, and apply the whole set in one transaction: one stale row is `409
  preview_stale` with no write, an unknown or invisible id is `not_found`, and a
  replayed delete token converges instead of double-deleting. `lares memory
  bulk --patch FILE|--delete --ids …` previews and prints the token (exit 2),
  then `--confirm TOKEN` applies it (exit 0; `3` stale, `4` invalid token).
  Deletes tombstone with a 24h undo token and emit per-owner
  `memory.bulk_updated`/`memory.bulk_deleted` events.
- **OpenAI-compatible chat (#52)**: `POST /v1/chat/completions` serves the
  same turn path as the native message endpoint (persona, history, retrieval,
  safety, grounding, citations, persistence) behind the OpenAI request and
  response shape, non-streaming or SSE. `model` resolves through
  `LARES_OPENAI_MODELS`, `lares:<character_id>`, or an explicit
  `metadata.character_id`, always tenant-scoped; `metadata.conversation_id` is
  required. Unknown model, missing conversation,
  character mismatch, tool calling, and blocked prompts are typed `400`s
  instead of being dropped, and a blocked completion is refused before any
  delta. Additive `lares` member and `X-Lares-Turn-Id`/`X-Lares-Trace-Id`
  headers name the turn and citations; native streaming metadata gains the same
  two ids. No new dependency: the SDK example is dev-only and the suite skips
  cleanly when `openai` is absent.
- **dsh plugin (#50)**: `plugins/dsh-plugin-lares` is wired against a real
  `lares serve`: `relic_search` reads scored relics from `POST /v1/retrieve`,
  `relic_write` uses the provenance-checked `POST /v1/characters/:id/memories`
  (a missing `source_turn_id` is a `400`), and `persona_render` returns the
  exact prompt plus its SHA-256. `ctx.systemPrompt` gains a stable
  `lares.persona` section with a budgeted `## Relics` block truncated on relic
  boundaries, and `agent/pre-step` screens each turn through
  `POST /v1/safety/screen`, refusing blocked input and refreshing relics on
  allow. Every call sends a deterministic `X-Lares-Trace-Id` derived from the
  session and turn; the service accepts that header (a valid 32-hex value
  becomes the request trace id with a fresh span, invalid values are ignored,
  and `LARES_TRACE_ENABLED=0` neither reads nor emits it). The bridge maps
  401/429/5xx to typed tool errors carrying only the key prefix, and
  `test/e2e.test.mjs` starts the real service and commits its transcript.
  `canon_check`, `ctx.jobs`, `llm/stream`, and session replay stay deferred.
- **Generated Python SDK (#54)**: `scripts/gen_sdk.py` renders a stdlib-only
  client and models package into `sdks/python` from the checked-in
  `lares/openapi.json`, with a generated `OPERATIONS.md` name map and a
  spec-version/SHA-256 header on every file. `python3 scripts/gen_sdk.py
  --check` fails on a missing, stale, or hand-edited file; a new `sdk` CI job
  and `make sdk-check` run it. The client covers every generated operation,
  follows `next_cursor` with a hard page cap, retries only idempotent methods
  with `Retry-After` and jittered backoff, carries typed errors with a
  redacting repr, and parses SSE with `[DONE]`, multi-line data, and
  `Last-Event-ID` resume. The TypeScript SDK, publishing, and
  `Idempotency-Key` passthrough stay deferred.

- **Webhooks v2 (#53)**: schema v14 adds `webhook_endpoints` and
  `webhook_deliveries` on every adapter. Events fan out through the durable
  `webhook_delivery` job; 5xx/429/timeouts retry with jittered exponential
  backoff and other 4xx dead-letter immediately. Replay
  (`lares webhooks replay --delivery|--since`) keeps the delivery id and
  idempotency key, `lares audit webhooks` reports failures and DLQ depth, and
  every attempt re-validates the endpoint against the SSRF guard. The HMAC
  signature algorithm, published vector, and complete event catalog are in
  `docs/API.md`.

- **MCP server (#51)**: `lares/mcp.py` serves `relic_search`, `relic_write`,
  `memory_forget`, and `persona_render` over newline-delimited JSON-RPC 2.0 on
  stdio, plus read-only `lares://character/{id}/card|timeline` resources. It is
  stdlib-only and opens no socket. The process is bound to one tenant
  (`LARES_TENANT_ID`) and one principal; `tenant_id`/`user_id` tool arguments
  are refused, and an MCP process without a tenant binding will not start.
  `memory_forget` requires `confirm=true`, writes a `decision.recorded` event,
  and every call is recorded as `mcp.tool.called` for `lares audit mcp`. The
  supporting HTTP routes are `POST /v1/retrieve` and
  `POST /v1/characters/{id}/memories` with required turn provenance. Malformed
  frames, `Content-Length` framing, unknown methods, invalid params, and
  oversized lines return typed JSON-RPC errors without killing the process.
  Streamable HTTP and prompts/completions are deferred.

- **Evidence gate gets its key (#349 follow-up)**: the `evidence` job now
  passes `LARES_EVIDENCE_KEY` from repository secrets; without it every PR
  closing an `audit:required` issue failed on `key` before reaching a bundle.
- **Bounded Postgres pool (#57)**: one connection became a stdlib pool with
  `LARES_PG_POOL_SIZE`/`LARES_PG_POOL_TIMEOUT`/`LARES_PG_POOL_MODE`; a
  transaction-mode pooler no longer gets server-side `PREPARE`, exhaustion
  raises `PoolTimeout` instead of hanging, and `lares db check` reports the
  mode.
- **Evidence bundles in the tree (#329 follow-up)**: a bundle cannot attest
  to the commit that contains it, so the gate now verifies the bundle's own
  commit, requires it to be an ancestor of the PR head, and requires the
  diff between them to be evidence only. Without this, `audit:required` was
  unmergeable by construction.
- **Evidence gate (#329)**: a PR closing an `audit:required` issue now has to
  name `Evidence-Bundle: <dir>` in its body and that bundle has to verify
  for the commit under test; `lares.ci_gate.verdict` is the pure decision and
  `scripts/check_evidence_bundle.py` is the CI shell. It no-ops for PRs that
  close no audited issue, and fails naming `bundle`/`commit`/`labels` when it
  cannot pass them.

- **MCP tool provenance (P03 slice 3, #5)**: an MCP `tools/call` is now its own
  trace row. `mcp.request` is the root, `tool.call` is its child, and the
  retrieval or write the tool performs through the service layer is a child of
  the tool span. A caller may send a W3C `traceparent` beside `arguments` or in
  `_meta` to join its own trace; the result returns `_meta.trace_id`,
  `_meta.span_id`, `_meta.turn_id`, and `_meta.traceparent`. The `tool.call`
  span carries the tool name, sorted argument keys, a SHA-256 argument digest,
  and a bounded `key=value` preview passed through the same redactor as
  prompts; raw arguments are never stored, and `tool.argument_preview` stays
  local because it is not in the default OTLP allowlist. `lares audit traces`
  counts tool rows under `tool_calls` so they no longer read as orphaned chat
  turns. A tracing or exporter failure leaves the tool result and local trace
  intact; an exporter factory that cannot start is disabled, not fatal.

- **Memory controls (P17, #20)**: bulk patch/delete previews the matched set and
  a signed, content-pinned confirmation token (`300s`); execute never re-runs
  the filter and reports applied/conflict/not_found/failed per id. Soft deletes
  write a 24-hour tombstone with one undo token per batch; `POST
  /v1/memories/undo` restores the exact prior state, and maintenance hard-deletes
  expired tombstones. `POST /v1/memories/forget-topic` previews a scored topic
  cluster (token overlap plus stored embeddings, threshold `0.34`) and deletes
  only the confirmed ids. Do-not-remember patterns are normalized, bounded, and
  checked at write admission so a blocked candidate is never written or allowed
  to supersede a preference; the audit event carries rule ids and text hashes,
  never the text. `memory_patterns` is an additive tenant/user table on
  InMemory, SQLite, and Postgres, covered by DSAR erase/export, and
  `lares audit memory --user ...` plus `lares bench --suite controls` expose the
  control history and the precision/undo gate.

### Per-change notes

These entries were recorded per change under `changelog.d/` and are folded
into this section by the release, which empties the ledger. They are in
ledger issue order — the fragment files' own numbers — not by merge date.

Already recorded above and therefore not repeated: `738.trace-spans-at-rest.changed.md`.
`585.ledger-store.changed.md` superseded an older summary of the same slice in
the running list; that bullet was removed there, and this note's closing
sentence was corrected to the facts that landed later in the release.

- **The outbox relay honours tenant, type and time filters (#3)**: `claim_outbox_events`, `list_outbox_events`, `replay_outbox_event` and the new `replay_outbox_events` accept a `tenant_id` (blank is rejected) and the readers accept `event_type` / `since`, so one tenant's consumer can never claim or replay another tenant's payload. Storage and queries share one `default` sentinel for an omitted tenant, and `list_outbox_events(all_tenants=True)` is the explicit all-tenant read. `lares events list|dlq|replay` gain `--tenant`, `--type` and `--since`; filtered replay selects pending rows in `(available_at, id)` order, resets only the rows it returns, and still relies on the `(consumer, event_id)` offset for idempotence. `Dispatcher(tenant_id=...)` is now a required constructor argument and forwards the scope to the claim; `lares events dispatch` requires `--tenant` and refuses an unscoped run with `tenant_required`. `Dispatcher(atomic=True)` runs the handler, its offset and row completion in one repository transaction, so a crash mid-handler leaves neither effect nor offset and the redelivery stays exactly-once; an adapter without `durable_transactions` is refused instead of silently downgraded. Migration v21 adds `(tenant_id, type, occurred_at)` and `(tenant_id, available_at)` indexes for the new predicates.

- **A traced turn now produces outbox events and the worker delivers them (#3)**: every audit event written inside a turn trace — starting with `message.user` and `message.assistant` — also writes one pointer-only `webhook.deliver` outbox row in the same repository transaction. The row carries the event id and the subject `user_id`, never the event payload, so no message text reaches the outbox. `App.outbox_handlers()` now registers the fan-out handler, `Worker.tick()` runs one tenant-bound `Dispatcher` per tenant with pending rows and reports an `outbox` count, and `lares events dispatch` works without `--handlers`. The handler re-reads the event and enqueues deliveries with `only_new=True`, so an at-least-once redelivery of one pointer cannot enqueue a second `webhook_delivery` job; a pointer whose event was erased is consumed without delivery. The user message and its event moved into each path's traced block (post, native stream, OpenAI-compatible stream), so `message.user` is emitted exactly once per turn and a refused turn — policy 403 or budget 402 — still writes no message and no event. In-memory `transaction()` now rolls back appended events too, keeping the audit row and its pointer atomic.

- **Memory bench CLI (#24)**: `lares bench memory` (the card's command form) plus `--report PATH`, which archives the JSON report even on a red run, and `LARES_BENCH_MIN`, which sets the single-hop `recall@5` floor from the environment when `--min-recall` is absent.

- **Memory suite intervals (#24)**: every memory-suite category now publishes a Wilson 95% interval beside its point estimate, in `--json` (`categories.<name>.ci`) and in the human report, so a 58-case suite stops reading `1.000` as certainty. Closed-form and seeded, so a report still reproduces byte for byte; the gate is unchanged.

- **Memory suite supersession categories (#24)**: `lares bench --suite memory` now also scores `preference_flip` (a person changes their mind later in the same session) and `contradiction` (a later session asserts a different value for the same key). Both score their own seeded corpus built through the store's real `close_window`, pass only when the current claim is retrieved and the stale one never becomes a candidate, and hold the suite's `passed` flag to `DEFAULT_MIN_SUPERSESSION = 0.75`. The pinned 58-case gate is unchanged.

- **Contradictory canon can be resolved from the console (#25)**:
  `PATCH /v1/characters/{id}` and the room editor name conflicting rules, remove one, and audit `character_updated`.

- **Canon evaluation traces (#25)**: every canon repair candidate now records
  a bounded `canon.evaluate` span with the evaluated rule ids, violations,
  severities, outcome, and rules hash; streamed hard violations record the
  same evaluation with `streamed=true`.

- **Per-character canon severity (#25)**: cards can set `canon_policy` with
  `mode: "shadow"` or type/rule-id `overrides`; the policy is validated with
  the canon, changes `rules_hash` and persona-version `rules_hash`, and keeps
  shadow violations report-only without repairs or blocks.

- **Persona audit report (#25)**: `lares audit persona --turn <id>` renders
  the canon rules, rules hash, per-candidate violations and severities,
  repair attempts, and greeting fallback recorded on a turn trace without
  reply text; `--tenant`/`LARES_TENANT_ID` scope the read and legacy traces
  are marked as violations-only.

- **Approved-reply centroid distance (#26)**: added validated, serializable embedding centroids over consented approved voice exemplars with drift threshold scoring and provider/dimension safety checks.

- **Drift bench (#26)**: `lares bench --suite drift` injects out-of-character turns into a character's own voice and reports alarm latency, recall against the card's three-turn window, false alarms over quiet turns, and how long the alarm outlives the drift. Fixed fixtures, offline, model-free; the single-feature creep scenarios the alarm misses are reported as `creep_recall` and listed in `metrics.undetected` rather than hidden.

- **Drift-label calibration (#26)**: added human-label correlation for persona drift with confusion metrics, per-class score distributions, threshold selection and strict validation.

- **Per-character style-drift threshold in the console (#26)**: the room's
  drift panel reads the persisted report and edits `drift_threshold` through
  `PATCH /v1/characters/{id}` without resetting the baseline or EWMA.

- **Model-judge trait rubric (#26)**: added multi-sample trait scoring with bounded prompts, validated score parsing and confidence reporting for persona drift evaluation.

- **Voice A/B harness (#27)**: `lares.voice_ab.run_voice_ab(...)` compares a prompt-only arm with an exemplar-augmented arm and reports style, canon and cost deltas, with one auditable `voice_ab` decision per run.

- **The voice state of a Lar is auditable in one command (#27)**: `lares voice
  audit` prints the exemplar bank (consented and unconsented counts, scene
  tags), the style profile it produces, and the `voice_exemplars` and
  `voice_exemplar_promoted` decisions of that character in that tenant. The report scans only that character's newest
  `DECISION_SCAN_LIMIT` voice decisions and sets `truncated` (plus a stderr
  scan-cap note) when the window fills.

- **Voice profile and exemplar inspection (#27)**:
  `lares voice profile --character <id> [--reply TEXT]` prints the seven
  features over consented exemplars (card fallback) and optionally the
  `score_style` similarity and top mismatches; `lares voice exemplars
  --character <id> --scene <tag>` lists consented picks with reason and cost.
  Both are tenant-scoped, read-only, and escape terminal control characters.

- **Voice exemplars reach an opted-in prompt (#27)**: a chat turn may name a scene;
  at most three consented rows are injected as delimited untrusted assistant
  messages within a rendered-token cap, and a tight budget drops them first.
  Unlisted characters stay prompt-only; replay and audit use the recorded snapshot.

- **An approved turn can be promoted into the voice bank (#27)**: `lares voice
  promote` copies one stored reply into a character's exemplar bank as a
  consented `approved` row dated by the turn, refusing another character's
  turn, a tampered or canary-carrying reply, an empty reply, a colliding id,
  and any call without a scene tag or `--consent`. Each promotion writes one
  `voice_exemplar_promoted` decision.

- **Exemplar selection can rank by scene similarity (#27)**: `select_exemplars`
  takes an optional `embedder`, and `lares voice exemplars --embeddings` (or
  `LARES_VOICE_SCENE_EMBEDDINGS=true`) ranks by exact scene tag, then by how
  close each tag is to the scene, then by style and recency. A scene that no
  tag names now retrieves its nearest scene instead of a style ranking; a
  provider that fails or answers with the wrong shape exits `2`
  `embedding_failed`.

- **Persona experiment reports (#28)**: added exposure integrity verification and per-arm exposure/outcome aggregation with weighted-share deltas and strict outcome validation.

- **Bulk persona upgrades (#28)**: `POST /v1/characters/:id/persona/upgrade`
  previews a signed batch over mismatched pins and applies it atomically; a
  stale pin returns 409 `preview_stale` with no partial writes, and the batch
  audits one decision plus one `conversation.persona.upgraded` per switch.

- **Persona versions can be diffed and rolled back from the CLI (#28)**:
  `lares persona diff --from <v> --to <v>` reports field-level changes (or JSON),
  and `lares persona rollback --character <id> --to <v>` appends a new version
  from the old spec with `rollback:<id>` provenance and records a
  `persona_rollback` decision visible through `lares audit decisions`.

- **Persona experiment API (#28)**: expose admin-only `POST`/`GET`
  `/v1/characters/{id}/experiments` with idempotent definitions and audited creation.

- **Durable persona experiment ledger (#28)**: added `persona_experiments` and `persona_exposures` storage with DSAR coverage.

- **Persona experiment assignment API (#28)**: conversation creation can select an experiment arm, pin its version, log the exposure and audit it.

- **Deterministic persona A/B assignment (#28)**: added the experiment
  definition validator, order-invariant `definition_hash`, weighted
  `sha256` conversation assignment, exposure record helper and verification
  helper.

- **Persona exposure logging (#28)**: added deterministic, idempotent
  exposure recording and read APIs across all repository adapters.

- **Reviewed persona patches (#28)**: added preview/apply patch workflow with canon validation, semver preview, review-hash binding and stale-base conflict protection across all repository adapters.

- **Persona semver policy (#28)**: automatic persona versions now bump major
  when a spec removes a key or list entry or changes a container type, minor
  when it adds a key or list entry, and patch for scalar edits; rollbacks use
  the same structural policy.

- **Pinned persona versions drive runtime chat and upgrade explicitly (#28)**:
  chat, streaming and regenerate use the pinned version and trace its id and
  hashes; `POST /v1/conversations/{id}/persona` switches with compare-and-set
  and `decision.recorded` + `conversation.persona.upgraded` audit (no-op if unchanged).
- Pinned chat/stream/OpenAI-compatible turns now write only their turn counter through `save_conversation_turn`, preserving a concurrent persona upgrade and auto-pinning only legacy rows whose pin is still NULL. The upgrade-vs-turn barrier regression asserts the final pin stays on the upgraded target with one audit pair.

- **Persona spec upcasters (#28)**: added forward-only deep-copy spec schema migration with legacy card unwrapping, canon/JSON validation and typed migration errors for incompatible versions.

- **Relationship audit (#715)**: `lares audit relationship --character` now
  renders the relationship event log with decoded deltas, a clamped
  cumulative state curve, and deterministic decay at an explicit clock;
  `--limit`, `--tenant`/`LARES_TENANT_ID`, `--half-life`, and `--json` are
  supported, and the audit is read-only.

- **Dialogue-act relationship mapping (#29)**: add
  `lares/relationship_acts.py` with conservative English/Chinese cues and
  `App.apply_dialogue_act(...)` auditing classification and applying guarded
  transitions.

- **Proactivity reads relationship posture (#715)**: proactive utility now
  includes decayed trust and tension for the named character/user pair, so
  outreach is rewarded by earned trust and suppressed by unresolved tension;
  request candidates cannot spoof either dimension and the decision, trace,
  and utility rows expose the contribution. A non-privileged principal may
  only name its own `user_id`; other subjects are refused with
  `subject_mismatch`.

- **Relationship state shapes the prompt and its trace (#29)**: each chat and
  regenerate turn renders the decayed relationship posture as a short,
  non-numeric instruction in a `relationship` prompt section and records
  `relationship_mode` plus the rounded trust, intimacy and tension values on the
  `chat.turn` trace. Replay records carry the rendered instruction so prompt
  verification remains reproducible after live relationship state changes.

- **Relationship read model (#29)**: `GET /v1/relationships/{characterId}` now
  returns the stored trust, intimacy and tension dimensions, a deterministic
  decayed view for the request clock (`as_of`), and decoded recent events capped
  by `limit` (default 20, max 200) with `events_total`. OpenAPI, Python SDK,
  API reference, README and operations docs updated.

- **Audited relationship reset (#29)**: require explicit `RESET` confirmation
  and a reason, reset relationship dimensions atomically across all adapters,
  append a replayable `reset` event, and record a `relationship_reset` decision.

- **Per-relationship proactive thresholds (#29)**: derive the effective
  utility floor from the pair's decayed trust and tension with bounded
  adjustments, return it as `threshold`, and cover the policy and service
  wiring with tests.

- **Deterministic relationship transitions (#29)**: `Repository.apply_transition` and `App.apply_relationship_event` plan and apply guarded, audited transitions inside the adapter lock/transaction; skips never write a row (the Postgres lock is a transaction-scoped advisory lock) and concurrent turns cannot bypass guards or duplicate audits.

- **`lares relationships show` (#29)**: inspect one character/user pair as
  stored state, deterministic decayed view, and decoded readable event history
  with `--character`, `--user`, `--limit`, explicit `--now`, `--tenant`
  ownership checks and `--json`. CLI reference and operations docs updated.

- **World facts API (#30)**: `GET /v1/worlds/{worldId}/facts` returns one world's facts in timeline order with visibility and validity window. It is an operator read: a session needs the `admin` role, an API key needs the new `world:read` scope, and a world in another tenant answers `404`.

- **Hidden world facts (#30)**: `Repository.world_facts_hidden_for(character_id, as_of)` returns the facts a character may *not* know — the exact complement of `world_facts_for` on the same rows, on every adapter. It is the read the output-side spoiler guard needs; nothing calls it yet.

- **World knowledge guard (#30)**: a turn now renders only the world facts its character may know (`world_facts_for` plus a `can_know` re-check at the injection boundary), capped by `LARES_WORLD_FACT_MAX_TOKENS`, audited as a `world_knowledge` decision, and replayed from the turn's own snapshot.

- **World inspection (#30)**: `lares world show --world <id>` prints a world's facts in timeline order with their visibility and validity window, and with `--character` / `--as-of` the `can_know` verdict plus the knowledge edge behind it.

- **Spoiler detector (#30)**: `lares.worldguard.scan_reply` reports the world facts a reply states when the character may not know them — verbatim on whole words and complete clauses, paraphrase with matched negation, in English and CJK — with 12 of 13 fixture leaks caught and no false positive on vocabulary overlap, direct negation, or suffix compounds. Two limits stay pinned: a synonym paraphrase is unreachable, and a fact's words inside an unrelated idiom ("dead set against") still match by paraphrase. Nothing calls it yet: the hidden-fact read and the generation wiring are the next slices.

- **Streaming spoiler guard (#30)**: a native SSE reply is scanned against the hidden world facts on every delta, so a leak stops the wire before the rest of the reply is written; the `done` payload only repeats the clean emitted prefix (or omits it) and never re-discloses the blocked text. The OpenAI-compatible stream buffers and refuses a blocked reply before its first delta. The finalisation scan stays authoritative and writes the single `world_spoiler` decision.

- **Spoiler guard in generation (#30)**: every reply is scanned against the world facts its character may not know. `LARES_WORLD_SPOILER_GUARD` is `block` (default, `422 world_spoiler` with fact ids only), `audit` or `off`, and a `world_spoiler` decision is recorded for every scanned turn.

- **Canaries are masked before PII rules (#44)**: a canary whose random hex
  contains a phone-shaped digit run is now replaced whole in trace previews
  instead of being spliced and partly exposed.

- **A named single-writer lease is now a storage primitive (#508)**: `acquire_lease(name, owner, ttl_seconds, now=None)` and `release_lease(name, owner, now=None)` join the `Repository` protocol, `InMemoryRepository` and `SqliteRepository` (`PostgresRepository` inherits the SQLite pair), backed by migration v23's `leases` table. Acquire wins when the name is absent, expired, or already held by the same owner, which renews the deadline; a different live owner gets `False`, and a crashed holder frees the name by letting the deadline pass. Nothing takes a lease yet: wiring it into `lares schedule` and the worker is the next slice of #76.

- **A message is appended only while its conversation exists, in one store operation (#582)**: `_append_message` used to read the conversation and then insert the row, so an erase that committed between those two calls still landed the assistant message and the client was told the turn settled (`done`) into a conversation that no longer existed. The existence predicate now travels with the write: `Repository.append_message_if_conversation_exists(message) -> bool` refuses the row when the conversation is gone and the settlement reports `not_found` instead of `done`. An erase that lands first leaves nothing to write into; one that lands second still sweeps the row it selects. No schema change, so no migration and no ADR.

- **`regenerate` cannot outrun an erase (#583)**: the route read the conversation and its messages, called the model, then wrote the list back, so an erase that committed in that window was undone -- the messages reappeared and the turn emitted `message.regenerated` into a conversation the subject had just erased. The guard now lives at the write: `Repository.replace_messages(conversation_id, messages) -> bool` carries the conversation's existence with it (one critical section in the in-memory store, `BEGIN IMMEDIATE` in SQLite, the row lock in Postgres) and refuses when the row is gone, and `regenerate` then reports the same typed `not_found` (HTTP 404 / SSE `error` frame) the settlement route uses instead of resurrecting the messages. The fast path is unchanged: a live conversation still replaces the list and emits the event. No schema change, so no migration and no ADR; the Postgres orphan-row ordering residual is filed, not widened here.

- **The audit ledger is a schema table with a per-tenant chain in every adapter
  (#47)**: schema v35 adds `audit_ledger`. `append_audit` validates the
  caller's half, then allocates the global `seq` and the hash in one serialised
  step - `BEGIN IMMEDIATE` under SQLite, one global
  `pg_advisory_xact_lock` constant under Postgres, an `RLock` in memory - so
  two appends cannot fork a tenant's chain, including the first two rows of a
  tenant with no tail to lock, and two replicas appending for two tenants
  cannot claim the same `seq` (a per-tenant key would let them: the sequence is
  global). The payload is checked before it is stored, because the row is
  immutable and exempt from subject erase: non-finite numbers and
  non-serialisable values are `BadRequest`, and caps on field length, payload
  size and string length, plus an identifier/hash shape on every stored
  string, keep a row a record of ids and hashes rather than a
  second copy of user text. `verify_chain(rows, allow_gaps=True)` verifies a
  tenant-filtered export, whose global sequence has holes by construction,
  while a global range still reports a hole as a deleted row. `iter_audit`
  filters by sequence range, tenant and limit. `prune_events` never touches the
  table, pinned by the shared contract test. The event wiring and the
  read-only CLI landed later in this release, and the running list above
  records both; the superseded earlier summary of this slice — which said the
  ledger was schema v24 — was removed there when this note was folded in.

- **The retention sweep runs on the Postgres adapter too (#47)**:
  `prune_events` and `prune_jobs` were inherited from the SQLite adapter, whose
  body reads `self._connection`; on `PostgresRepository` the first
  `run_maintenance` sweep therefore raised
  `AttributeError: 'PostgresRepository' object has no attribute '_connection'`.
  Both now execute the same statement on the pool, and a Postgres test pins
  that the sweep deletes only expired events and finished jobs.

- **`rollback` and `branch` cannot outlive an erase (#606)**: both call sites ignored `replace_messages`' `False` (#583), so an erase that committed in their write window was undone -- `rollback_conversation` re-inserted the conversation row with `save_conversation` and appended `conversation.rolled_back`, and `branch_conversation` continued a fork whose child row was already gone and answered `201` with a dead summary. A refused replace now ends both routes with the same typed `not_found` (HTTP 404 / SSE `error` frame) the settlement and `regenerate` routes use, and neither writes a row or an event afterwards. A rollback also takes back the tombstones it wrote when the guard refuses: it snapshots each row's `(status, meta)` before the write and restores them on `False`, and the tombstone write is conditional on the row still existing, so an erase that removed the subject's relic is not undone by the undo. Nothing outside the rollback's own write is deleted. The fast paths are unchanged: a live conversation still rolls back and still forks. No schema change, so no migration and no ADR.

- **A receipt write cannot cancel the reply it is read in (#626)**: correcting or forgetting a cited relic from the receipt called `selectConversation`, which begins with `abortStream()`, so the write killed an in-flight turn. Both actions now refresh only the message receipts (`refreshReceipts`), and a stream in progress keeps its pending bubble until the stream's own render. Four smaller defects in the same path are fixed with it: `receiptActionUrl("")` refused to become the collection URL `/v1/memories/` and now throws; the receipt's forget is two clicks like the relic panel's, through one shared `confirmRow`; a click during a refetch says `citation.busy` instead of doing nothing; and a successful forget announces `note.citation_forgotten` while a `404`/`409` says `citation.terminal` instead of leaving a disabled button with no words. Console only: no endpoint, no schema, no OpenAPI change.

- **Proactive copy is screened for dependency design (#628)**: `lares.dependency`
  is a versioned rule set that blocks streak pressure, guilt about attention,
  and monetisation of the relationship, and flags engagement bait for review.
  `proactive.decide` drops a blocked candidate with reason `dependency`; the
  decision payload's `guard` array names the rule, severity, and matched span.
  Ordinary affection is allowed, and a client-supplied `copy` must be a string.
  The guard is installed on the decide path and the shipped scheduler supplies
  no copy, so no production proactive text is screened until a delivery
  adapter passes its text through `review()`.

- **Crisis escalations are recorded and handed to an operator (#628)**: one
  `crisis.escalated` event holds severity, region, policy and matrix versions,
  resource ids and a SHA-256 of the normalised text -- never the text itself.
  `imminent` sets `handoff_required`; `lares crisis list` shows open rows and
  `lares crisis acknowledge` appends the closure without editing the record.
  Erase removes both events.

- **An interrupted reply is kept as partial, not as a finished turn (#681)**:
  a mid-stream provider failure, a cut reply, or a client disconnect now
  persists the text it produced with `meta.partial = true`. The native `error`
  frame is written after settlement and carries `partial`, `stored`, and
  `turn`, so the console can refresh without racing the write and offer
  regenerate. A settlement failure is counted as
  `lares_stream_finalize_errors_total` and reported as an error frame instead
  of escaping the generator and dropping the socket.

- **A production deploy cannot silently serve the demo (#681)**:
  `LARES_MODEL_REQUIRED=1` makes `lares serve` exit `2` with a sentence when
  neither `LARES_MODEL_BASE_URL` nor `LARES_MODEL_API_KEY` is set; fixture
  replay still counts as a provider. Independently, a half-configured primary
  or fallback (only one of the pair) is refused at startup instead of falling
  back to the deterministic gateway. `/ready` adds a `model` check and reports
  `not_ready` when a required deployment is still on the demo gateway.

- **A slow provider no longer looks like a dead stream (#681)**: while the
  native SSE stream waits for a frame, the server writes a `: keepalive`
  comment every 15 seconds. Comments carry no event or data, so EventSource
  and the console ignore them, but a proxy no longer closes a socket that is
  merely waiting on the model. The comment is not replayed and does not
  replace `done`/`error`.

- **A cut reply can be finished instead of shipped (#681)**:
  `LARES_MODEL_CONTINUATIONS` (default `0`, max `8`) opts into bounded
  continuation. On `finish_reason: "length"` the gateway re-asks with the
  partial reply in history and a narrow continue instruction, appends the new
  segment, and hands the service one assembled reply, so screening and storage
  happen once. An empty segment is never continued. If the continuation is
  also cut, the turn is `model_truncated` with the whole partial attached and
  stored as `partial`. The replay record keeps the turn's own prompt and the
  assembled reply, so `replay run` re-asks the question rather than the
  continue instruction, while the wrapper forwards the leaf's model id and
  metrics; retry skips a cut, and a configured fallback still answers from the
  secondary, dropping the primary's partial segments. Under a context budget the
  newest history turn is pinned, so the re-ask always carries the partial it is
  finishing instead of restarting from nothing.

- **Replayable turn records get their storage (#56)**: migration v34 adds
  `turn_records`, one row per `(tenant, conversation, turn)` holding the exact
  prompt and output, hashes over the stored (possibly redacted) text, the
  retrieval snapshot, params, tool calls and usage. Saving is an upsert keyed
  by the turn, so a retried finalisation replaces the reply instead of leaving
  two; reads are tenant-scoped and the adapter refuses a malformed row. The
  existing `LARES_RETENTION_DAYS` pass prunes old rows (`records_pruned` in the
  maintenance report). DSAR erase removes the subject's rows; export omits them
  on purpose, because they derive from the exported messages and the prompt can
  quote a shared relic the subject does not own. Recording on finalisation and
  the replay CLI land in the follow-up slices.

- **A deterministic seven-feature style vector, with no caller yet (#27)**:
  `compute_style_vector` returns exactly seven features — lexical diversity,
  mean sentence length, fragment rate, emoji rate, punctuation habits,
  formality and signature bigrams — from one string, with no clock, randomness
  or set iteration, so a fresh interpreter prints the same JSON.
  `style_similarity` ranks two vectors on the six scalars (sentence length is
  scaled by 20) as `1/(1+distance)`, symmetric and 1.0 for identical text.
  Sentences end at ASCII `.`/`!`/`?` only when whitespace follows, so `3.14`
  and `Dr.` no longer split a sentence, while CJK enders split directly; the
  typographic apostrophe is folded to the ASCII one before tokenising, so
  `Don’t` and `Don't` score identically on `formality`. Two documented
  consequences of the coarse tokeniser: a CJK run is one token, so
  `fragment_rate` is 1.0 for CJK sentences, and bigrams treat the run as one
  item. No persistence, migration, schema or caller in this slice: nothing
  reads these numbers until the exemplar bank lands.

- **Multi-window SLO burn alerts are checked in (#61)**:
  `ops/prometheus/slo.rules.yml` pairs a 1h fast burn alert with a 6h slow one
  over the same thirty-day budget arithmetic `lares slo report` uses, and
  `docs/SLO.md` carries the PromQL. `ops/observability.py` now checks every
  rules file against the metrics the service actually emits, so an alert that
  names a renamed counter fails the asset gate.

- **`lares probe` walks the served user path (#61)**: the command drives a
  deployment over HTTP in order -- readiness, character, conversation, one chat
  turn, a memory write with turn provenance, the read that proves it landed,
  and a proactive decision -- sending a bearer token from `LARES_PROBE_TOKEN`
  (or `--token`) that it never prints. Every request carries `--timeout`
  (default 5s), so a dead host fails at the first step in bounded time instead
  of hanging a release job. The report names the failing step and its detail,
  times each step, and is available as text or `--json`; the command exits 1 on
  any failed step.

- **Retrieval can diversify its results (#624)**: `LARES_MMR_LAMBDA` applies
  greedy maximal marginal relevance to the fused head, balancing relevance
  against redundancy with what is already picked (cosine when vectors exist,
  token Jaccard otherwise). `1` is pure relevance and a provable no-op; lower
  values surface distinct facts instead of paraphrases. On the test fixture
  `0.7` raises recall@3 `0.0 -> 1.0` and nDCG@3 `0.4307 -> 0.6309` while mean
  top-3 similarity falls `0.7000 -> 0.4611`. Every candidate carries an
  explainable `mmr` receipt, unset leaves the payload `null`, and an invalid
  value refuses to start.

- **ANN recall is measured, not assumed (#623)**: `lares embeddings verify`
  samples stored vectors deterministically and compares the adapter's top-k
  with the exact cosine scan, reporting `recall@k`, top-1 agreement and p50/p95
  latency per tenant. Both halves read the same rows, so a superseded or
  tombstoned relic that still holds a vector is counted on both sides instead
  of looking like a recall loss; a sample is compared against its neighbours,
  never against itself, so `top1` can fail; SQLite and the in-memory store
  still run the check and report `1.0`; a tenant with no vectors is `no_data`;
  `--min-recall` gates a cutover or a scheduled job with exit `1`. The command
  never writes.

- **A world fact is only visible to a character who may know it (#30)**:
  `worlds`, `world_facts` (visibility `public|faction|private|secret`, a
  `valid_from`/`valid_to` timeline) and `character_knowledge` land as schema
  v32 on SQLite and Postgres through the forward-only registry.
  `Repository.world_facts_for(character, as_of, tenant_id=..., world_id=...)`
  filters tenant, world, visibility **and** time in the query: only `public`
  needs no edge — `faction`, `private` and `secret` all need `knows=True`
  until a membership table exists — a future fact is excluded, and `valid_to`
  is exclusive. The tenant is required and joined through `worlds`, so a
  foreign or missing world is invisible, and `save_world_fact`,
  `list_world_facts` and `can_know` take the same `tenant_id` (a fact cannot
  be attached to another tenant's world, and an inverted `valid_from`/
  `valid_to` window is refused at write time). Writing a fact never grants
  knowledge; only an explicit edge does, and a `knows=False` row revokes it
  without deleting the history.

- **Conversations are pinned to a persona version (#28)**: starting a
  conversation records the character's current `persona_versions` row, and a
  later character edit leaves that pin alone while a new conversation adopts the
  newest version. A save whose card actually changed appends a version (an
  unchanged card deduplicates on the canonical spec hash), and a supplied pin
  must name a version of that same character; `diff_persona_versions` reports
  the fields that changed between two rows and `rollback_persona_version`
  brings an old spec back as a new append-only row whose notes carry
  `rollback:<id>`, leaving history intact.

- **Relationships remember how they move (#715)**: the relationship row carries
  `trust`, `intimacy`, `tension`, `updated_at`, and an event log keyed by
  `(character, user, conversation, source_turn)`. `apply_event` clamps each
  dimension to `[0, 1]`, stamps `updated_at` on the same commit that writes the
  event, and treats a replayed turn as a replay *inside its conversation* - two
  conversations of one pair no longer collide at turn 3. The DSAR export hands
  `delta` as an object instead of one JSON document nested in another.

- **The alert gate reads block-scalar expressions (#720 audit)**:
  `ops/observability.py` now keeps the continuation lines of `expr: |` and
  `expr: >` fields, so a rule that names a counter nobody emits is reported
  instead of silently passing. Both burn alerts in
  `ops/prometheus/slo.rules.yml` are written that way, which is how the gap
  went unnoticed until the post-merge audit; the new negative test mutates one
  metric name inside the block and asserts the problem is named.

## 0.1.0 — 2026-12-04

The first public release.

- **Core**: dependency-free persona compiler, causal memory, branch
  fork/rollback, proactive utility, safety gates, and persistent Lar state.
- **Ledger repair (#8, P06f)**: `lares db repair` is a dry run by default and
  exits `3` when drift exists. It opens the database read-only and refuses an
  absent path rather than creating one, so the report never migrates what it
  reports on (#339). `--apply` writes only a missing row below the highest
  recorded version or a checksum this code previously shipped. A step above
  the recorded head is reported as pending for `db migrate`, never fabricated.
  Unknown versions and never-shipped digests are unrepairable and exit `1`
  naming the owning line in `lares/migrations.py`.

- **Age assurance (#45)**: `lares.age` adds the `AgeAssurance` port (offline
  `NullProvider` answers `unknown`) and a fail-closed gate: only an unexpired
  `verified_adult` at the region's `required_level` opens adult features; every
  other outcome enforces the teen pack and never deletes the account. The
  versioned `lares/policies/age_matrix.json` maps an unknown region to the
  composed strictest pair. A verification is one `age_verification` event
  holding `{user_id, result, method, evidence_sha256, verified_at, expires_at,
  min_age, matrix_version}` - no evidence, birth date, or name. `Policy(teen)` forces the sexual screen on,
  labels `teen`, and widens proactive quiet to 21:00-08:00; `teen=False` is
  byte-identical to today.
- **Release boundary (#331)**: `release` no longer needs `publish-pypi` — a refused upload could skip `gh release create` and freeze the release
  planner on an `unreleased-tag` that never resolves. The workflow now
  builds the Release from `build`/`attest`/`sign` alone and reports the PyPI
  outcome in a `report-pypi` job's run summary, so a failure is visible and
  not fatal. Stability is decided by the ref class (`GITHUB_REF_TYPE == tag`
  and `GITHUB_REF` on `refs/tags/vX.Y.Z`) and never by `github.ref_name` or a
  dispatch `version`; a dispatch may retry a tag only when `inputs.version`
  equals that ref, and `gh release create` uses `--verify-tag` on the ref name.
  `scripts/check_release_workflow.py` pins the boundary.

- **Signed evidence bundles (#328)**: `lares evidence create` writes
  `bundle.json`/`bundle.sig` pinning a feature, a commit, a config hash,
  before/after metrics, the replay command and the known limitations;
  `lares evidence verify` recomputes the canonical hash and the HMAC-SHA256
  signature and names the field that disagrees. Stdlib only, no network,
  and the key never enters the bundle.
- **Decision audit trail (#73)**: `decision.recorded` events now cover all
  three P0 decision points — memory write, retrieval, and safety refusal — with
  the memory-write record naming the rows it wrote. Retrieval records the
  candidate count, selected count, and selected characters in `scores` and
  `outcome="selected"`/`"empty"`; a policy refusal records
  `outcome="blocked"` before the `403` is raised. Only `inputs_hash` is stored,
  never the query or the refused text. `lares audit decisions [--tenant]
  [--action] [--since] [--limit] [--turn] [--json]` reads them back one line
  per record or as the full 13-field payload, with `--turn` binding through the
  turn's trace id. No new table and no `SCHEMA_VERSION` bump.
- **Character cards (#32)**: `lares character lint|diff|import` checks a
  native or SillyTavern V2/V3 card offline and JSON-first; importing flattens
  `character_book` entries into `canon` exactly once, so re-importing an
  exported card is a fixed point, and a non-integer `boundaries.min_age`
  (`"18"`, `["18"]`, `"abc"`, `true`) is a `boundaries.min_age` finding instead
  of an escaping `TypeError`/`ValueError`.
- **Proactive fatigue policy (#38)**: `lares.proactive.decide()` returns one
  explainable `Decision` per candidate, naming the first gate that fired
  (`opt_out`, `muted`, `snoozed`, `quiet_hours`, `budget`, `gap`, `fatigued`,
  `threshold`, `selected`). A deterministic half-life `FatigueState` grows with
  each send and decays with quiet time, and elapsed `mute_until`/`snooze_until`
  values lapse on read, so no cleanup job is needed. `select()` keeps its
  signature and return type and now delegates to `decide()`.
- **Proactive preferences storage (#38)**: migration 11 adds `proactive_prefs`,
  one validated row per `(tenant_id, user_id)` holding `fatigue`,
  `fatigue_updated_at`, `mute_until`, `snooze_until` and `last_feedback`, in
  InMemory, SQLite and Postgres. Saving is an upsert, values are bounded, and
  the DSAR erase removes and counts the row. No endpoint or CLI reads it yet.
- **Releases (#71)**: `.github/workflows/release.yml` turns a semver tag into
  a gated sdist + wheel, multi-arch images on GHCR, a CycloneDX SBOM, SLSA
  provenance, a keyless cosign signature, a PyPI trusted publish and a GitHub
  release; the attestation and the keyless signature are published to GHCR
  (`packages: write` on `attest`/`sign`, with `sign` logging in to `ghcr.io`
  first); `make release-dry-run` builds and lints locally, and
  `scripts/check_release_workflow.py` machine-checks the invariants.
- **Follow-up query rewriting (#17)**: `lares.query_rewrite.rewrite()` is a
  deterministic, rule-based rewriter for pronouns and ellipsis over the last
  four turns. It returns up to three deduped `Variant`s — the literal query
  first and never altered, then a resolved variant that binds the pronoun to
  the most recent named entity (both candidates when the pronoun is ambiguous,
  never a guess; a place named after a preposition is not the person), then an
  entity-expanded variant for elliptical follow-ups.
  No model call, no cache, no clock: query text is data, so instruction-shaped
  input changes no rule.
- **Web console (#243)**: a no-build lararium at `/`, served by the same
  process: character niches around one room, the conversation and memory
  ledger with branch/provenance, relationship state, and a relic ribbon for
  pin, correction and rollback. Same-origin only, keyboard-navigable, 375 px,
  `prefers-reduced-motion`; the bearer token is entered once in the tab or
  injected by a same-origin proxy.
- **Doctor (#233)**: `lares doctor` runs nine isolated checks — `database`,
  `schema`, `drift`, `clock`, `disk`, `model`, `embedding`, `auth`, `billing` —
  as a table or one `--json` document, exiting 1 when any check fails. It never
  creates, migrates, or repairs a database, never probes the model or Stripe,
  and never prints a token.
- **Persistence**: `Repository` port with `InMemoryRepository`,
  `SqliteRepository`, and optional `PostgresRepository` (SQLite schema v8,
  idempotency table, tenant-scoped characters/conversations/billing/moderation,
  jobs table). The Postgres contract runs in CI against `postgres:16`.
- **Service**: repository-backed `App` with injected clock, model, and policy.
- **Model**: `DeterministicGateway` and `OpenAICompatibleGateway` (DeepSeek,
  vLLM, Ollama, any chat-completions endpoint) with `RetryingGateway`
  (attempts + exponential backoff; streams retry only before the first token
  reaches the client) and `FallbackGateway` (secondary provider), composed in
  `build_gateway` from `LARES_MODEL_RETRIES` / `LARES_MODEL_FALLBACK_*`.
- **Outbox schema v8 (#105)**: SQLite schema moves 7 → 8 with a forward-only
  step that creates the `outbox` / `outbox_consumers` tables from the same
  `OUTBOX_SCHEMA` DDL the bootstrap uses (`CREATE TABLE/INDEX IF NOT EXISTS`).
  A v7 database that already has those tables upgrades as a no-op DDL replay
  plus a version row, and queued rows and payloads survive. `lares db check`
  now reports `schema_version`, `latest_version`, `pending_steps` and
  `outbox_tables`; `PostgresRepository` answers that report from
  `information_schema` instead of inheriting the SQLite `sqlite_master` query,
  so `lares db check` / `lares db migrate` work again against Postgres (which
  keeps its own migration list at v7 and creates the outbox tables through
  idempotent DDL at connect time). No downgrade path; the two adapters report
  their own version.
- **Usage ledger (P02 slice 1, #4)**: opt-in `LARES_USAGE_LEDGER=1` writes one
  `usage_records` row per **provider attempt** — retries and a fallback create
  separate rows, priced by the model that actually answered. Integer
  `cost_micros`, a versioned price book (`price_version` on every row),
  cached-token rates, `estimated` when the provider omitted usage, and error
  attempts at zero cost. Implemented on InMemory, SQLite, and Postgres, covered
  by the shared repository contract; DSAR erase and export include the ledger.
  Writes are best-effort and emit `lares_usage_ledger_failures_total` rather
  than failing a chat turn.
- **Cost budgets (P02 slice 2, #4)**: `LARES_BUDGET_MODE=off|observe|reject`
  enforces per-tenant and/or per-character spend caps per UTC `day`, `month`, or
  all-time `total` from cached ledger sums. `reject` returns a real
  `402 quota_exceeded` (with `scope`, `spent_micros`, `limit_micros`,
  `reset_at`, `decision_id`, `input_hash`, and `policy_version`) before
  persisting the user turn, so a refusal
  leaves no half-turn; safety-support replies bypass the guard. Rejections are
  auditable as `usage_records.status="rejected"` rows plus `budget.rejected`
  events, and emit `lares_budget_rejections_total`;
  `observe` measures with `lares_budget_observe_exceeded_total` instead. A
  configured budget implies metering. Overshoot is bounded to one in-flight
  turn per replica by the post-turn cache update.
- **Streamed usage (P02 slice 3, #4)**: streaming requests send
  `stream_options.include_usage` by default and price the final usage chunk, so
  a streamed turn matches the non-streaming cost for the same fixture. Providers
  that reject or omit the field keep `estimated=1`; set
  `LARES_STREAM_INCLUDE_USAGE=false` for a provider that rejects it, and the
  gateway retries once without the field when the 400/422 names it. A client
  disconnect bills the text actually delivered as a lower-bound estimate with
  `error_class="client_disconnect"` instead of dropping the attempt.
- **Usage reports (P02 slice 4, #4)**: `lares usage report --tenant ... --from
  ... --to ... --group-by model|provider|day|status|character` aggregates the
  stored ledger (never re-pricing history) and prints token totals, the row
  currency, estimated rows, and unbilled attempts. `lares audit usage` lists
  every tenant with spend, unbilled attempts, and the estimated spend still
  exposed to provider reconciliation. SQLite and Postgres aggregate in SQL;
  `--json` exposes the same structure for dashboards.
- **Stripe metered export (P02 slice 5, #4)**: `lares usage export` writes one
  deterministic meter event per `(tenant, UTC month)` with a stable identifier,
  the stored micro-cost as Stripe's decimal `value`, a timestamp capped at
  export time, and a checksummed manifest; `--format csv` emits the same rows
  for finance. The command is a file export, not a network call. Tenants with
  spend and no customer id fail unless `--allow-missing-customers` is passed;
  zero-cost periods remain reconciliation rows without events.
- **Effective-dated price book (P02 slice 6, #4)**: `model_prices` stores
  `(model, version)` cards with prompt/completion/cached micros per million
  tokens, a lowercase ISO-4217 currency, and an `effective_at` instant.
  `lares usage price list|set` inspects and publishes cards. `UsageRecorder`
  prices each attempt at its own timestamp with the newest card in force and
  stamps `price_version` plus `currency` on the row; a future-only card is not
  applied early. A published `(model, version)` is immutable, so one version
  cannot mean different rates on different replicas. Existing schema-v7
  databases gain the `usage_records.currency`
  column through an additive, idempotent upgrade. `model_prices` is global
  configuration, so it is exempt from DSAR erase/export (no subject linkage).
- **Turn provenance (P03 slice 1, #5)**: inbound W3C `traceparent` is continued
  (invalid headers are ignored) and every response returns a `Traceparent`
  with the same trace id. A chat turn writes one bounded `turn_traces` row:
  `chat.turn`, `memory.retrieve` (relic ids and score components),
  `prompt.assemble` (SHA-256 digest plus a redacted preview), `model.call` /
  `model.stream` (tokens, cache hit, first-token latency), `extract.run`,
  `memory.write`, and `safety.bypass`. Async extraction joins the originating
  turn by trace id and merges atomically. `GET /v1/turns/{turnId}/trace`,
  `lares trace show`, and `lares audit traces` read coverage, missing spans,
  orphans, and retention lag. Tracing is always on for the local store unless
  `LARES_TRACE_ENABLED=0`; span and byte caps, default PII redaction, DSAR
  erase/export, and the shared repository contract cover InMemory, SQLite, and
  Postgres. OTLP export and sampling are covered by the slice below.
- **OTLP export and sampling (P03 slice 2, #5)**: `LARES_OTLP_ENDPOINT`
  enables a standard-library OTLP/HTTP JSON exporter; base or `/v1/traces`
  URLs are accepted. Export runs on a bounded background queue with retries for
  transient failures/`429`/`5xx`, no retry for permanent `4xx`, and
  `lares_trace_export_failures_total` for terminal failures. The local trace
  never depends on the collector. `LARES_TRACE_SAMPLE_RATE` head-samples
  export and the outgoing `Traceparent` flag, but errors and slow spans are
  always exported. The server records `http.request` (child of the inbound
  context, parent of `chat.turn`), and proactive decisions write
  `proactive.decide`. Exported attributes are filtered by a global allowlist
  plus per-tenant JSON overrides; `LARES_TRACE_REDACT_PATTERNS` is a JSON array
  of deployment PII regexes (so a `{m,n}` quantifier survives parsing), and a
  redaction test proves configured patterns never reach an exported span.
  `LARES_TRACE_ENABLED=0` also stops `http.request` collection and the response
  `Traceparent`, not only chat turns. Durable extraction jobs carry `traceparent` so a worker joins
  the originating trace without a live context.

- **Retrieval inspection (P16, #18)**: every chat turn writes one bounded
  `turn_retrievals` snapshot with every ranked candidate, the score breakdown
  (`jaccard`, `dense`, `graph`, `importance`, `recency`, `trust`, weights,
  final score), matched query terms, a one-line reason, and the selection
  decision (`selected`, `dropped_reason` = `budget`/`top_k`/`window`).
  `GET /v1/turns/{turnId}/retrieval` and `lares audit retrieval --turn ...`
  reproduce the exact context behind a reply; `prompt_hash` is joined from the
  turn trace, and the raw query/prompt are never stored. Snapshots are
  tenant-scoped, capped at 200 candidates / 2000 chars each / 512 KiB, retained
  by the normal retention pass, and covered by DSAR erase/export and the shared
  InMemory/SQLite/Postgres repository contract. A snapshot write failure emits
  `lares_retrieval_dropped_total` and never fails a chat turn.

- **Auth**: static bearer token and HMAC-signed session tokens; issuance
  requires an authenticated principal and cannot widen tenant, subject, or role
  authority.
- **Security (#19, #90)**: session issuance is principal-bound — an
  unauthenticated caller cannot mint a session at all (`401
  authentication_required`); member sessions must match `current_tenant()` and
  `principal.sub` and may only carry a subset of the caller's roles; omitting
  `tenant_id` inherits the caller's tenant instead of falling back to
  `default`; admin/static cross-tenant issuance emits an operator-only
  `auth.session.issued` event. Deployments upgrading across this change **must
  rotate `LARES_AUTH_SECRET`** in the release window (release blocker;
  Owner/deployment operator).
- **Scoped API keys (P05a-2, #7)**: migration 13 adds `api_keys` — `id`,
  `tenant_id`, `key_prefix` (globally unique lookup handle), `key_hash` (the
  scrypt digest `lares.apikeys` produced; the secret is never stored),
  `scopes_json`, `created_at`, `revoked_at`, `last_used_at` — plus a
  `tenant_id` index. Four accessors (`create_key_record`, `lookup_by_prefix`,
  `revoke_key`, `touch_last_used`) take a repository so SQLite and Postgres
  share one implementation, and every read filters on `tenant_id` even after
  the unique prefix lookup, so a leaked prefix cannot read another tenant's
  row. Revocation is a timestamp, never a delete. The table is a documented
  DSAR erase/export exemption (no subject column; `key_hash` is credential
  material; erasing it would silently revoke keys a tenant is still using)
  instead of a silent omission. `name` and `expires_at` from `mint_key` have
  no v13 column yet; expiry lands in P05a-3 as an additive step, not a
  reinterpretation of this one.
- **Edge**: rate limiting, body limits, CORS, request IDs, structured errors,
  and access logs.
- **Idempotency**: body hash, TTL expiry, and `409 idempotency_conflict` on
  reuse with a different request.
- **Validation**: bounded names, prompts, messages, amounts, cards, and
  candidate lists; violations return `400`.
- **Observability**: Prometheus `GET /metrics`, `GET /ready`, JSON access logs,
  and request correlation. `lares_request_duration_seconds` labels the route
  template (`/v1/dsar/{user_id}/export`), never the raw request path; a path
  that matches no route collapses to `unmatched`, so the label cardinality and
  the user/tenant identifiers stay bounded (#152).
- **API**: auth sessions, character/conversation lists, regenerate, branch,
  rollback, memory correction/tombstone, proactive decisions/history, life-log
  events, billing, and moderation.
- **Pagination**: opaque cursor pagination on list endpoints with `limit` and
  `next_cursor`.
- **OpenAPI**: versioned document served at `GET /openapi.json`.
- **Migrations**: `lares db check` and `lares db migrate`; SQLite schema v8
  (Postgres keeps its own migration list at v7).
- **Durable jobs**: `JobQueue` + `Worker` with pending/running/done/failed
  states, attempts, leases, retries, stale-job recovery, and CLI `lares worker`.
- **Outbox (#74, #107, #118)**: `outbox` + `outbox_consumers` tables on SQLite
  and Postgres; `append_outbox_event` validates the envelope and joins the
  caller's transaction (SQLite `BEGIN IMMEDIATE`, InMemory lock + snapshot
  rollback, Postgres reuses the caller's transaction); `claim_outbox_events`
  leases with expiry and a recorded `(consumer, event_id)` offset stops
  redelivery, and the Postgres claim takes rows with `FOR UPDATE SKIP LOCKED`
  so concurrent dispatchers skip each other instead of blocking. `Dispatcher`
  (opt-in) delivers in batches with exponential backoff and dead-letters at
  `attempts >= 5`; `lares events list|dispatch|replay|dlq` is the operator
  entry point. Webhook delivery moves onto the outbox in P01b-2b, which is not
  in this release.
- **Tenancy and RBAC**: tenant-scoped characters/conversations, tenant/role
  claims in session tokens, admin-only stats and moderation logs, and a
  bootstrap rule that prevents unauthenticated admin minting.
- **Chat pipeline**: input/output screening, token streaming, an async
  extraction worker, and write reconciliation (dedupe/supersede).
- **CJK retrieval**: deterministic character-bigram matching with a substring
  boost.
- **Semantic retrieval**: per-relic embeddings in `memory_embeddings` (schema
  v7) blended into the relevance score; deterministic signed-hash embedder by
  default, OpenAI-compatible `POST /embeddings` when
  `LARES_EMBEDDING_BASE_URL/_API_KEY/_MODEL` are set; provider errors degrade to
  keyword retrieval instead of failing the turn, and three consecutive failures
  open a 60s circuit so a slow provider cannot stall every chat turn.
- **Maintenance**: decay + deterministic consolidation (`lares maintain`,
  `POST /v1/maintenance/run|schedule`, recurring `maintenance.tick` job);
  clusters never cross branches; pinned relics skip decay at the kernel level;
  `POST /v1/memories/:id/pin|unpin`; embedding backfill for missing vectors;
  retention pruning of events and finished jobs (`LARES_RETENTION_DAYS`,
  default 90, `0` disables) that always keeps the `dsar.erased` audit event.
- **DSAR**: `GET /v1/dsar/:userId/export` and `POST /v1/dsar/:userId/erase`
  (GDPR art. 15/17): owner/admin-gated hard delete across memories, embeddings,
  conversations, messages, relationships, billing, moderation, proactive, and
  events — implemented for in-memory, SQLite, and Postgres adapters; the
  `dsar.erased` audit event survives by design. Blocks and cached idempotency
  responses are erased too, in the same transaction; session endpoints are
  never idempotency-cached.
- **DSAR on Postgres (#118)**: erase now also deletes the subject's `outbox`
  rows and their `outbox_consumers` offsets inside the erase transaction, so the
  `erased` payload gains an `outbox` count — additive, no key is renamed.
  Matching is structural (`user_id`, the subject's conversation ids, message
  ids); another user's event is kept even when its free text mentions the
  subject. Postgres keeps `schema_version()` at 7: its outbox tables arrive
  through idempotent DDL at connect time, while SQLite now versioned the same
  tables into v8 (#105). Both are forward-only; there is no downgrade path.
- **Model observability**: `lares_model_failures_total`,
  `lares_model_retries_total`, `lares_model_fallback_total`,
  `lares_stream_ttft_seconds`, and `lares_stream_errors_total`.
- **CompanionBench v1**: conversation-scale checks on the real service —
  contradiction rate after preference flips (EN + CJK), future-leak replay
  through fork/rollback, correction acceptance, a simulated week of proactive
  decisions, and a model-judge port; `lares bench` runs v0 and v1 together.
- **CompanionBench long-horizon standalone**: `bench --suite long-horizon`
  (and `make bench-longhorizon`, inside `make ci`) runs the 200-turn arc on its
  own with `0/1/2` exit codes, so a red checkpoint is visible without
  `bench all`.
- **Judge calibration per language (#179)**: calibration cases carry a
  `language` (default `en`), and every multi-language dimension row reports a
  nested `languages` block with its own kappa/CI/counts, so a pooled number
  cannot hide a weak language; `--min-kappa` failures name
  `dimension/language`. Single-language output is unchanged.
- **Eval registry (P00c, #318)**: `lares eval registry [--json]` (new `eval`
  group) lists every gated suite with exactly `suite`, `version`,
  `fixture_hash`, `metric`, `threshold`, `last_run_at`, `last_value`, `commit`.
  It is a read-only view: the threshold is copied from
  `benchmarks/thresholds.json`, the last value is the pinned baseline's
  `category_scores()` result (the gate's own math), commit/date are quoted from
  `benchmarks/README.md`, and `fixture_hash` is the raw SHA-256 of the fixture
  bytes (a code-defined suite is hashed at its defining module). Gated suites
  missing from the baseline are refused by name; unrecorded standalone suites
  are not listed rather than shown as `null`.
- **Signed bench reports (P64j, #181)**: `LARES_BENCH_SIGNING_KEY` makes
  `bench all` sign the envelope with `hmac-sha256:<64 hex>` over the same
  canonical JSON the content hash covers; `bench verify` and `bench gate` reject
  `missing signature` / `signature mismatch` when a key is set, and stay
  byte-identical to before when it is not. stdlib `hmac`/`hashlib` only.
- **Scheduler**: reference proactive scheduler with idle detection.
- **Packaging**: Dockerfile, docker-compose, non-root image, healthcheck,
  graceful SIGTERM shutdown, dependency-free load smoke, coverage gate, CI smoke
  and Docker jobs.
- **Gate threshold docs (#191)**: the release-gate exit-code block names the
  `ThresholdBelowBaseline` refusal (exit `2`, its exact message, the
  regenerate-in-the-same-commit remedy) and its unknown-category sibling, and
  pins the boundary (equal to the baseline is accepted); `benchmarks/README.md`
  no longer calls `thresholds.json` a bare pass floor.
- **Tests**: 230+ tests, coverage gate at 80%.
- **Mixed bind sets are refused (#214, #215)**: a host whose resolved set mixes
  a non-loopback IPv6 entry with a loopback IPv4 address is now refused with
  `rc 2` (`UnsupportedBindFamily`) instead of binding the loopback address, and
  `--allow-unauthenticated-public` does not override that refusal — it only
  accepts the exposure class (a set that holds a public IPv4), still printing
  the one-line warning. Resolver order no longer decides which of the two
  refusals fires.
- **Docs**: bilingual README, design, architecture, API, operations, memory,
  persona, proactivity, safety, and roadmap.
