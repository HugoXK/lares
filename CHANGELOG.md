# Changelog

## 0.1.0 — in development

The first public release will be `0.1.0`. Until then this section is the working
record.

- **Core**: dependency-free persona compiler, causal memory, branch
  fork/rollback, proactive utility, safety gates, and persistent Lar state.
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
  than failing a chat turn. Budget enforcement remains in P02.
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
  Postgres. OTLP export and sampling are the next P03 slice.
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
- **Citations and grounding (P16 slice 2, #18)**: chat responses gain additive
  `citations[]` (only prompt-selected relics, with the full score breakdown)
  and `grounding` (sentence-level claims, `supported`, primary/supporting roles,
  and a one-line reason). Deterministic token coverage supports a claim at
  >= 60%; < 30% is unsupported; the 30–60% band accepts an injected judge and
  rejects any judged id outside the candidate set. The attribution is stored in
  the assistant message `meta` so it moves with the message through DSAR and
  retention; `GET /v1/turns/{turnId}/retrieval` now also returns the reply and
  grounding (recomputing for slice-1 turns). `lares audit turn` renders the
  reply, citations, scores, and unsupported flags, and `lares bench --suite
  grounding` gates unsupported-claim precision at >= 0.8.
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
- **Inbox (P37, #40)**: a proactive decision that selects at least one candidate
  now also writes an `inbox_items` row (unread, one per decision; a redelivery
  updates content without resetting the user's state). `GET /v1/inbox` pages
  newest-first by `(created_at, id)` with an opaque cursor and an unread count;
  `read`, `dismiss`, `snooze`, and `convert` are explicit transitions, each
  audited with a `decision_id`, `policy`, and `policy_version`. An expired
  snooze returns to unread before the page is read, conversion creates exactly
  one conversation and pins its id, and a missing character is surfaced as
  `character_unavailable` instead of stranding the item. The table is covered
  by DSAR export/erase on InMemory, SQLite, and Postgres, and `lares bench
  --suite inbox` gates dedupe, snooze, convert, ordering, and cursors.
  `lares audit inbox --user` lists the transition ledger.
- **Auth**: static bearer token and HMAC-signed session tokens.
- **Security (#19)**: session issuance is principal-bound — anonymous sessions
  are fixed to the `default` tenant/`anonymous` subject, member sessions must
  match `current_tenant()` and `principal.sub`, admin/static cross-tenant
  issuance emits an operator-only `auth.session.issued` event; members renewing
  without `tenant_id` on a non-default tenant now get `403`. Deployments
  upgrading across this change **must rotate `LARES_AUTH_SECRET`** in the
  release window (release blocker; Owner/deployment operator).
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
- **Docs**: bilingual README, design, architecture, API, operations, memory,
  persona, proactivity, safety, and roadmap.
