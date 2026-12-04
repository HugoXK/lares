# API

Lares exposes one HTTP contract. The reference server is dependency-free and
ships with SQLite persistence, optional authentication, rate limiting,
idempotency, SSE, and Prometheus metrics. A production deployment keeps the same
contract and swaps the storage and model adapters.

## Run

```bash
# durable SQLite (default: sqlite:///lares.db)
python3 -m lares serve --port 8787

# in-memory, no files
LARES_DATABASE_URL=memory python3 -m lares serve --port 8787

# static bearer token
python3 -m lares serve --port 8787 --token dev-secret

# signed sessions
LARES_AUTH_SECRET=change-me python3 -m lares serve --port 8787
```

Environment variables are documented in [`OPERATIONS.md`](OPERATIONS.md).

## Endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/health` | liveness, version, counts |
| GET | `/ready` | readiness (repository check) |
| GET | `/metrics` | Prometheus text exposition |
| GET | `/openapi.json` | OpenAPI 3 document |
| POST | `/v1/auth/session` | exchange an authenticated principal for a signed token |
| GET | `/v1/auth/me` | current principal (tenant, roles) |
| GET | `/v1/admin/stats` | admin-only repository stats |
| GET | `/v1/characters` | list Lares |
| POST | `/v1/characters` | create a Lar (native card or `card`) |
| GET | `/v1/characters/:id` | character summary |
| GET | `/v1/characters/:id/memories` | relics; `branch=`, `status=all` |
| GET | `/v1/conversations` | list conversations; `character_id=` |
| POST | `/v1/conversations` | start a conversation |
| GET | `/v1/conversations/:id` | conversation summary |
| GET | `/v1/conversations/:id/messages` | message history |
| POST | `/v1/conversations/:id/messages` | memory-grounded reply + extraction |
| POST | `/v1/conversations/:id/regenerate` | regenerate the last assistant reply |
| POST | `/v1/conversations/:id/branch` | fork a branch (copy-on-write) |
| POST | `/v1/conversations/:id/rollback` | rollback to a turn (tombstone) |
| PATCH | `/v1/memories/:id` | correct a relic (supersede) |
| DELETE | `/v1/memories/:id` | tombstone a relic |
| POST | `/v1/memories/:id/pin` | pin a relic (pinned relics never decay) |
| POST | `/v1/memories/:id/unpin` | unpin a relic |
| GET | `/v1/relationships/:characterId` | affinity and level |
| POST | `/v1/proactive/decide` | run the proactive policy |
| GET | `/v1/proactive` | proactive decision history; `character_id=` |
| GET | `/v1/events` | life-log events; `session_id=`, `limit=` |
| POST | `/v1/billing/subscribe` | set a subscription + ledger entry |
| POST | `/v1/billing/coins` | record a coin purchase |
| GET | `/v1/billing/subscription/:userId` | subscription + transactions |
| POST | `/v1/moderation/report` | report content |
| POST | `/v1/moderation/block` | block a user/target |
| GET | `/v1/moderation/logs` | moderation log; `limit=` |
| GET | `/v1/dsar/:userId/export` | export all stored data for a user (owner/admin) |
| POST | `/v1/dsar/:userId/erase` | hard-delete all stored data for a user (owner/admin) |
| POST | `/v1/maintenance/run` | run one decay + consolidation pass (admin) |
| POST | `/v1/maintenance/schedule` | enqueue maintenance on the job queue (admin) |

## Authentication

Authentication is disabled when neither `LARES_TOKEN` nor `LARES_AUTH_SECRET` is
set (local development). Otherwise every `/v1` request needs a bearer token.

Static token:

```bash
curl -H 'Authorization: Bearer dev-secret' http://127.0.0.1:8787/v1/characters
```

Signed session:

```bash
# Operator issuance: an authenticated caller is required and there is no
# anonymous session; a static operator mints the subject in its own tenant.
curl -s -X POST http://127.0.0.1:8787/v1/auth/session \
  -H 'Authorization: Bearer dev-secret' \
  -H 'Content-Type: application/json' \
  -d '{"user_id":"u1","ttl":86400}'

# Member renewal: must match the caller's tenant and user_id.
curl -s -X POST http://127.0.0.1:8787/v1/auth/session \
  -H 'Authorization: Bearer <member-token>' \
  -H 'Content-Type: application/json' \
  -d '{"user_id":"u1","tenant_id":"acme","roles":["member"]}'

# Operator cross-tenant issuance: audited as auth.session.issued.
curl -s -X POST http://127.0.0.1:8787/v1/auth/session \
  -H 'Authorization: Bearer dev-secret' \
  -H 'Content-Type: application/json' \
  -d '{"user_id":"u1","tenant_id":"acme","roles":["member"]}'
```

Scoped API key (integrations, `lares apikey create`): a `lares_<prefix>_<secret>`
token is sent the same way. The row is read on every request, so a revoke takes
effect on the next call. A key carries `tenant_id` and `scopes`; `memory:read`
serves memory reads and returns `403` on chat, while unknown, expired and
revoked keys answer `401 invalid_key`, `401 key_expired`, `401 key_revoked`.
Plaintext is never stored, logged or returned again.

The token is `v1.<base64url(payload)>.<base64url(hmac)>` and is stateless. It
carries `tenant_id` and `roles` (for example `["member"]` or `["admin"]`). In
production, call this endpoint from your trusted backend after a real identity
check (OAuth, OIDC, SIWE, etc.), using the static operator token or an admin
session. The endpoint is not an anonymous login form.

- Every issuance requires an authenticated principal: a static operator token,
  a valid session, or a verified OIDC token.
- A member may only reissue for its own `sub` in its current tenant and only
  with roles it already holds. A member cannot switch tenants, choose another
  user, or mint an `admin` session.
- The static operator and admin principals may issue for another tenant or
  subject. Every such cross-tenant/cross-user issuance writes an
  `auth.session.issued` audit event with the actor and target.
- Omitting `tenant_id` inherits the caller's tenant; it never silently falls
  back to `default`.
- Characters and conversations are tenant-scoped. A cross-tenant read returns
  `404`, not `403`, so existence is not leaked.
- `GET /v1/admin/stats` and `GET /v1/moderation/logs` require the `admin` role.
- `GET /v1/events` requires `session_id` (tenant-checked) or the `admin` role;
  the `auth.session.issued` class is operator-only.

## Pagination

List endpoints accept `limit` (1–100, default varies) and an opaque `cursor`.
Responses include `next_cursor`; pass it back as `cursor` for the next page. A
cursor is bound to one list and cannot be replayed against another endpoint.

```bash
curl -s 'http://127.0.0.1:8787/v1/characters?limit=20'
curl -s 'http://127.0.0.1:8787/v1/characters?limit=20&cursor=...'
```

## Migrations

```bash
lares db check      # schema version + counts
lares db migrate    # apply pending migrations (idempotent)
```

Schema version 8 on SQLite (#105 moved the outbox tables
`outbox`/`outbox_consumers` into a versioned step); Postgres keeps its own
migration list at version 7 and creates the same outbox tables through
idempotent DDL at connect time. `db check` also reports `latest_version`,
`pending_steps` and `outbox_tables`. Migrations are applied at startup and can
be run explicitly in deployment jobs.

## Streaming

Add `?stream=1` to the message endpoint:

```bash
curl -N -X POST \
  'http://127.0.0.1:8787/v1/conversations/conv_.../messages?stream=1' \
  -H 'Content-Type: application/json' \
  -d '{"text":"I prefer tea over coffee."}'
```

Events: `meta` (turn, engine), `chunk` (token deltas from the model gateway),
`error` (mid-stream failure; the turn is still persisted), and `done` (the
final payload with `memories_used`, `extraction`, `critic`, `relationship`).
The reference gateway chunks the deterministic reply; a configured
OpenAI-compatible provider streams real tokens.

Streaming requests are not idempotency-cached; send them without an
`Idempotency-Key`.

## Memory extraction

Extraction runs on the agent path. The response carries an `extraction`
summary:

```json
{"extraction": {"written": 1, "skipped": 1, "superseded": 0, "status": "applied"}}
```

- `written`: new relics for this turn;
- `skipped`: duplicates of already-active relics (importance refreshed instead);
- `superseded`: relics replaced by a contradiction (e.g. a preference flip);
- `status`: `applied` (inline) or `queued` (background worker).

Set `LARES_ASYNC_EXTRACTION=1` to run extraction on a background worker: the
reply returns immediately with `{"status": "queued"}` and `memory_written` is
empty; the relics appear once the worker settles the turn. The SQLite adapter
is thread-safe; the in-process worker drains on shutdown.

## Idempotency

Send `Idempotency-Key` on `POST`, `PATCH`, or `DELETE`. A replay returns the
stored status, body and `Content-Type` with `Idempotent-Replayed: true`. A
reused key with a different body or path returns `409` with
`error.code = "idempotency_conflict"`.
The first request reserves the key; a duplicate that arrives while it is still
running returns `409` with `error.code = "idempotency_in_progress"` and
`Retry-After` (seconds) and never runs the handler a second time. Both 409s use
the error envelope described under [Request IDs and errors](#request-ids-and-errors).
If that request dies, its lease
(`LARES_IDEMPOTENCY_LEASE`, default 60s) expires and the next retry takes the
reservation over. Keys expire after `LARES_IDEMPOTENCY_TTL` seconds (default
24h). `POST /v1/auth/session` is never cached: a replayed bearer token would
outlive the DSAR erase that removed the user.

```bash
curl -X POST http://127.0.0.1:8787/v1/billing/coins \
  -H 'Content-Type: application/json' \
  -H 'Idempotency-Key: purchase-123' \
  -d '{"user_id":"u1","amount":4.99,"sku":"coins.small"}'
```

## Limits

| Field | Limit |
| --- | --- |
| character name | 120 chars |
| description / prompt | 8,000 chars |
| message text | 8,000 chars |
| report reason | 2,000 chars |
| character card | 200 KB |
| coin amount | 0.01–10,000 |
| proactive candidates | 100 |
| canon entries | 200 |

Counts, lengths, types, and enum values are validated at the boundary and return
`400` with a stable message.

## Request IDs and errors

Every response includes `X-Request-Id` (incoming or generated). Errors use:

```json
{"error": {"code": "not_found", "message": "character not found"}}
```

Status codes: `400` bad request, `401` unauthenticated, `403` policy blocked,
`404` not found, `409` conflict, `413` body too large, `429` rate limited,
`500` internal, `502` model provider error.

A `429` adds the rate-limit decision to the envelope and mirrors `retry_after`
in the `Retry-After` header:

```json
{"error": {"code": "rate_limited", "message": "too many requests",
  "bucket": "…", "limit": 120, "remaining": 0, "cost": 5, "retry_after": 3}}
```

Route costs: chat `5`, stream `4`, memory read `3`, health `1`, other `1`; a
tenant policy from `LARES_RATE_LIMIT_POLICIES` can override them.

## Example flow

```bash
# 1. create a Lar
curl -s -X POST http://127.0.0.1:8787/v1/characters \
  -H 'Content-Type: application/json' \
  -d '{
    "name": "Aurelia",
    "description": "A quiet archivist who keeps the household stories.",
    "personality": "Warm, observant, a little wry.",
    "system_prompt": "You are Aurelia. Stay in character.",
    "greeting": "You are back.",
    "canon": ["Aurelia keeps the household ledger."]
  }'

# 2. start a conversation
curl -s -X POST http://127.0.0.1:8787/v1/conversations \
  -H 'Content-Type: application/json' \
  -d '{"character_id": "lar_..."}'

# 3. talk
curl -s -X POST http://127.0.0.1:8787/v1/conversations/conv_.../messages \
  -H 'Content-Type: application/json' \
  -d '{"text": "I prefer tea over coffee."}'
```

Response:

```json
{
  "reply": "You are back. I remember: I prefer tea over coffee.",
  "engine": "reference",
  "memories_used": [],
  "critic": {"score": 95, "reasons": [], "pass": true},
  "memory_written": [
    {
      "kind": "preference",
      "text": "I prefer tea over coffee.",
      "importance": 0.7,
      "confidence": 0.8,
      "branch_id": "main",
      "source_turn": 1,
      "status": "active"
    }
  ],
  "relationship": {"affinity": 0.01, "level": 0, "interactions": 1},
  "turn": 1
}
```

## Metrics

`GET /metrics` returns Prometheus text:

```text
# TYPE lares_requests_total counter
lares_requests_total{method="POST",status="200"} 3
# TYPE lares_request_duration_seconds summary
lares_request_duration_seconds_sum 0.12
lares_request_duration_seconds_count 3
```

Use them for request rate, error rate, latency, and saturation alerts.

## Production notes

- Storage: SQLite and Postgres adapters are implemented; add pgvector/graph
  retrieval behind the same `Repository` port.
- Auth: replace session issuance with a real identity provider.
- Rate limits: move the token buckets to Redis for multi-instance deployments.
- Idempotency: keep the table durable and TTL it.
- Streaming: SSE for text, WebSocket for full-duplex voice.
- Model: configure `LARES_MODEL_BASE_URL` and `LARES_MODEL_API_KEY` for an
  OpenAI-compatible provider; otherwise the deterministic gateway is used.
  Resilience: `LARES_MODEL_RETRIES` (default 2) retries transient upstream
  failures with exponential backoff (`LARES_MODEL_RETRY_BACKOFF`, default
  0.2s); `LARES_MODEL_FALLBACK_BASE_URL`/`_API_KEY`/`_NAME` route to a
  secondary provider when the primary fails. Streams retry only before the
  first token reaches the client, so a reply is never duplicated.
  Semantic retrieval: `LARES_EMBEDDING_BASE_URL`/`_API_KEY`/`_MODEL` enable an
  OpenAI-compatible embeddings endpoint; otherwise a deterministic hash
  embedder runs offline. Vectors live in `memory_embeddings` and blend into the
  relevance score; missing vectors fall back to keyword scoring.
- Maintenance: run `lares maintain` (inline) or `lares maintain --enqueue`
  (durable, recurring on the job queue) to apply decay and consolidation,
  backfill missing embeddings, and prune events/finished jobs past
  `LARES_RETENTION_DAYS` (default 90; `0` disables; `dsar.erased` is kept);
  the `maintenance.tick` job reschedules itself while `recurring_interval`
  is set.
- DSAR: `GET /v1/dsar/:userId/export` and `POST /v1/dsar/:userId/erase`
  implement GDPR art. 15/17. Erasure is a hard delete across memories,
  stored embeddings, conversations, messages, relationships, transactions,
  moderation reports, blocks, cached idempotency responses, subscriptions,
  proactive decisions, outbox events, and events, in one transaction; the
  `dsar.erased` audit event survives by design.
- DSAR export shape: the envelope carries `memories`, `conversations` (each with
  its `messages`), `relationships`, `transactions`, `moderation`, `events`,
  `outbox`, `subscriptions`, and `proactive`, plus an `exemptions` map naming
  every table the export does not return and why. Only rows the subject owns are
  exported: erase also sweeps outbox rows that merely *reference* the subject,
  and those stay out of the export so another user's content is never handed
  over. Sections and exemptions come from the same inventory the erase guard
  checks (`lares/dsar.py`), so a new table without an export decision fails
  `tests/test_dsar_coverage.py`. `events` are attributed with the same
  predicate erase uses: a row belongs to the subject when its `session_id` is
  one of the subject's conversations **or** its `payload.user_id` names the
  subject, so session-less rows (for example `billing.coins`) are exported
  too, and a row matching both sides appears exactly once.
  Envelope `truncated` is always present and carries one boolean per capped
  section: `transactions`, `moderation`, `events`, `outbox`, `proactive`. It is
  `false` for a section that returned fewer rows than the cap; a section is
  `true` once the adapter returned the full cap (1000 rows), because more rows
  may exist behind the window. The rule is deliberately conservative — a
  section holding exactly the cap is reported even when nothing was withheld.
  `moderation` and `outbox` are measured **before** the ownership filter, so a
  subject whose own rows fall outside the window sees `truncated: true` with a
  short (or empty) section instead of a silent under-export. Delivered outbox
  rows (`published_at` set) are not returned by `list_outbox_events`; that
  row-level omission is named as `outbox.published` in `exemptions` rather than
  left implicit.
- Scheduler: run `lares schedule --interval 300` as a separate worker; it uses
  the same repository and policy.
- Multi-tenancy: characters and conversations are tenant-scoped today; extend
  the same `tenant_id` scope to shared billing/moderation tables before a
  multi-tenant B2B launch.
