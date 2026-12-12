# Architecture

## 1. Two paths

The most important architectural decision is the split between the chat path and
the agent path.

### Chat path (latency-critical)

```text
message -> retrieve -> assemble persona + relics + history -> stream -> persist
```

- No tool loop.
- No memory extraction before the first token: with
  `LARES_ASYNC_EXTRACTION=1` the write pipeline runs on a background worker
  after the stream settles.
- No moderation call that can stall the stream; pre-checks are fast classifiers,
  and the model output is screened before it is delivered or persisted.

### Agent path (correctness-critical)

```text
turn settled -> extract memories -> dedupe/reconcile -> write relics -> update relationship
idle -> decay -> consolidate -> schedule proactive -> evaluate
```

- Runs asynchronously.
- Can use stronger, slower models.
- Owns all writes that change long-term state.

## 2. Components

| Component | Reference | Production |
| --- | --- | --- |
| Card compiler | `PersonaSpec.from_card` | same |
| Prompt assembly | `render_system_prompt` | dsh `ctx.systemPrompt` |
| Critic | `score_reply` | model judge + rubric |
| Memory | `Memory`, `retrieve`, `fork`, `rollback` | Postgres + pgvector + graph |
| Persistence | `Repository` (in-memory / SQLite) | Postgres adapter |
| Model | `ModelGateway` (deterministic / OpenAI-compatible) | routed providers |
| Runtime | `LarState`, `tick`, `interact` | scheduler + worker |
| Proactivity | `select` + decision log | job queue + push |
| Safety | `screen` + moderation log | classifier cascade |
| Auth | static token / HMAC session | OIDC / OAuth |
| Edge | `LaresServer` (limits, IDs, metrics) | API gateway |

### Service layer

`App` is repository-backed and dependency-injected:

```text
App(repository=..., gateway=..., policy=..., token=..., auth_secret=...)
```

- `Repository` is the storage port; `InMemoryRepository` for tests,
  `SqliteRepository` for durable local runs, Postgres later.
- `ModelGateway` is the model port; `DeterministicGateway` offline,
  `OpenAICompatibleGateway` for DeepSeek / vLLM / Ollama.
- `LaresServer` is the edge adapter: request IDs, auth, rate limiting, body
  limits, CORS, idempotency, SSE, metrics.
- `errors.LaresError` is the single error taxonomy; the HTTP layer renders
  `{error: {code, message, ...}}`.
- `auth` carries a request principal (`tenant_id`, `roles`) through a
  `ContextVar`; `App` scopes characters/conversations/billing/moderation by
  tenant and gates admin routes by role.
- `jobs.JobQueue` + `worker.Worker` provide a durable queue for proactive ticks
  and extraction jobs, with leases, retries, and recovery of stale work.

## 3. DeepSeek Harness mapping

| dsh seam | Lares use |
| --- | --- |
| `ctx.llm` | not wired in the first slice; the host keeps model routing |
| `ctx.systemPrompt` | `lares.persona`: the compiled `PersonaSpec` prefix + a budgeted relic block, ordered at `DEPLOYMENT_PERSONA_PREFIX` |
| `ctx.tools` | `relic_search` (`POST /v1/retrieve`), `relic_write` (`POST /v1/characters/:id/memories`), `persona_render` |
| `agent/pre-step` | `POST /v1/safety/screen`; a blocked turn returns `{kind: "reject"}`, an allowed turn refreshes relics |
| `llm/stream` | deferred: mid-stream repair needs the streaming contract |
| `ctx.jobs` | deferred: proactive scheduling stays on the service scheduler |
| session log | deferred: provenance exists, replay/CompanionBench does not |

Deferred on purpose in this slice: `canon_check` (the critic endpoint it needs
is not part of the frozen interface), `ctx.jobs`, `llm/stream`, session replay,
and registry publishing. The plugin is thin by design. dsh owns the loop; Lares
owns the semantics. If the harness changes, the contracts survive.

The bridge speaks HTTP, not an in-process import: it uses a scoped bearer key,
sends `X-Lares-Trace-Id` on every call, and maps 401/429/5xx to typed tool
errors that carry only the key prefix. It never reimplements ranking, persona
compilation, or the safety markers; those stay in `lares/memory.py`,
`lares/persona.py`, and `lares/safety.py`. The executable contract is
`plugins/dsh-plugin-lares/test/e2e.test.mjs`, which starts a real service.

## 4. Storage

Reference: SQLite via `SqliteRepository`, schema version 8 (the outbox tables
`outbox`/`outbox_consumers` became a versioned step in #105). The Postgres
adapter keeps its own migration list; its own v8 step creates the same outbox
tables with `CREATE TABLE IF NOT EXISTS` semantics.

Tables: `characters`, `conversations`, `messages`, `memories`, `relationships`,
`lar_state`, `events`, `proactive_events`, `subscriptions`, `transactions`,
`moderation_logs`, `blocks`, `idempotency_keys`, `jobs`, `webhook_events`,
`memory_embeddings`, `schema_migrations`.

Production:

- Postgres for users, tenants, characters, conversations, subscriptions.
- pgvector (or Milvus) for embeddings; `memory_embeddings` is the portable
  seam today (see `lares/embeddings.py`). It is keyed by
  `(tenant_id, memory_id, model)`, so two models coexist as separate rows. The
  Postgres adapter probes for the `vector` extension once per open and reports
  `json`/`pgvector` through `embedding_index_mode()`; the JSON path stays the
  default without it.
- `memory_edges` for temporal/causal/contradiction links.
- Redis for hot retrieval, rate limits, and idempotency.
- Object storage for audio and avatars.
- ClickHouse (optional) for analytics.

## 5. Sequence

```mermaid
sequenceDiagram
    participant U as Keeper
    participant A as BFF
    participant M as Memory
    participant P as Persona
    participant D as dsh
    participant S as Store
    U->>A: message
    A->>M: retrieve(query, branch, budget)
    M-->>A: relics
    A->>P: assemble(spec, relics)
    P-->>A: prompt
    A->>D: stream(prompt)
    D-->>A: tokens
    A->>S: persist message
    A->>M: async extract + write
    M->>S: relic + provenance
```

## 6. Deployment

- **Reference**: local Python, SQLite, no external services.
- **Container**: `Dockerfile` + `docker-compose.yml`; data in `/data`, non-root
  user, healthcheck.
- **Beta**: one region, managed Postgres/Redis, cloud TTS, one model provider
  with a fallback, API gateway in front.
- **Scale**: multi-region, read replicas, queue workers, per-character budgets,
  model cascade, Redis-backed limits and idempotency.

## 7. Non-negotiables

1. The chat path never blocks on the agent path (async extraction worker).
2. Every memory write is attributable to a turn (`source_turn`, `source_id`).
3. Branch isolation is enforced in storage, not only in prompts.
4. Safety is enforced before and after generation (input screen + output screen).
5. The model provider is a seam, not a dependency.
6. Authentication and rate limits are enforced at the edge.
7. Payment writes require an idempotency key.
8. Every response carries a request ID; every error is structured.
9. The prompt carries budgeted conversation history; a character never forgets
   the session it is in.
10. Retrieval works in the user's language: CJK text is tokenized (character
    bigrams), extracted (CJK first-person patterns), and reconciled (CJK
    preference flips) like English.
