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
| GET | `/ready` | readiness: `ready`/`degraded` with repository, keyring, cipher, extraction, outbox and mode checks |
| GET | `/metrics` | Prometheus text exposition |
| GET | `/openapi.json` | OpenAPI 3 document |
| POST | `/v1/auth/session` | exchange an authenticated principal for a signed token |
| GET | `/v1/auth/me` | current principal (tenant, roles) |
| GET | `/v1/admin/stats` | admin-only repository stats |
| GET | `/v1/characters` | list Lares |
| POST | `/v1/characters` | create a Lar (native card or `card`) |
| GET | `/v1/characters/:id` | character summary + persona detail |
| PATCH | `/v1/characters/:id` | edit a Lar or its `drift_threshold`; contradictory canon returns 422 `canon_conflict` with `rule_ids` |
| GET | `/v1/characters/:id/experiments` | admin: list immutable persona experiment definitions (paginated) |
| POST | `/v1/characters/:id/experiments` | admin: define a persona experiment (idempotent; audited) |
| GET | `/v1/characters/:id/experiments/:name/exposures` | admin: list one experiment's exposure ledger (paginated) |
| GET | `/v1/characters/:id/memories` | relics; `branch=`, `status=all` |
| POST | `/v1/characters/:id/memories` | write one relic; requires turn provenance (`source_turn_id`: turn number, `<conversation>:<turn>`, or a user-message id) |
| POST | `/v1/retrieve` | scored relics + citations for a query (read-only); `top_k`, `budget_tokens` |
| POST | `/v1/tools/memory/search` | agent tool: the same ranked read, in the P52 envelope |
| POST | `/v1/tools/memory/write` | agent tool: write a relic from a cited turn + evidence span |
| POST | `/v1/tools/memory/correct` | agent tool: supersede a relic, keeping `corrected_from` |
| POST | `/v1/tools/memory/forget` | agent tool: destructive; needs `confirm=true` + admin, else `pending_approval` |
| POST | `/v1/tools/approvals/:id` | admin: resolve a pending tool approval (`approved`/`denied`) |
| POST | `/v1/safety/screen` | run the active policy against text |
| GET | `/v1/conversations` | list conversations; `character_id=` |
| POST | `/v1/conversations` | start a conversation; optional `experiment` pins the assigned arm and logs an exposure |
| GET | `/v1/conversations/:id` | conversation summary |
| GET | `/v1/conversations/:id/messages` | message history; `receipts=1` attaches the retrieval receipt behind each assistant turn |
| POST | `/v1/conversations/:id/messages` | memory-grounded reply + extraction; optional `scene` tag selects voice exemplars |
| POST | `/v1/chat/completions` | OpenAI-compatible chat completion (streaming optional) |
| POST | `/v1/conversations/:id/regenerate` | regenerate the last assistant reply |
| POST | `/v1/conversations/:id/branch` | fork a branch (copy-on-write) |
| POST | `/v1/conversations/:id/rollback` | rollback to a turn (tombstone) |
| POST | `/v1/conversations/:id/persona` | switch persona version (compare-and-set, audited) |
| POST | `/v1/characters/:id/persona/upgrade` | preview or apply a bulk persona upgrade with a signed token |
| PATCH | `/v1/memories/:id` | correct a relic (supersede) |
| DELETE | `/v1/memories/:id` | tombstone a relic |
| POST | `/v1/memories/:id/pin` | pin a relic (pinned relics never decay) |
| POST | `/v1/memories/:id/unpin` | unpin a relic |
| POST | `/v1/memories/bulk/preview` | preview a bulk patch/delete, sign a token |
| PATCH | `/v1/memories/bulk` | apply a previewed bulk patch with its token |
| DELETE | `/v1/memories/bulk` | apply a previewed bulk delete; returns a 24h undo token |
| POST | `/v1/memories/forget-topic/preview` | cluster relics around a topic, sign a token |
| POST | `/v1/memories/forget-topic` | tombstone exactly the confirmed ids |
| POST | `/v1/memories/undo` | restore a tombstone set inside the 24h window |
| GET | `/v1/memories/do-not-remember` | list do-not-remember admission rules |
| POST | `/v1/memories/do-not-remember` | add an admission rule |
| DELETE | `/v1/memories/do-not-remember/:patternId` | remove an admission rule |
| GET | `/v1/relationships/:characterId` | state, decayed view, recent events (`user_id=`, `limit=`) |
| GET | `/v1/worlds/:worldId/facts` | operator read: one world's facts in timeline order with visibility and validity window |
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
| GET | `/v1/media/reviews` | review queue: quarantined assets, or `state=rejected`; `queue=`, `limit=` |
| POST | `/v1/media/reviews/:assetId` | reviewer decision (`approved`/`rejected`); the loser of a race gets 409 |


### Media review

Uploads land in `quarantined` and only an `approved` asset serves bytes. A
decision is a **human override of the scanner verdict**, not a second opinion on
it: an asset the scanner quarantined can be approved, and a rejected asset stays
reviewable (`GET /v1/media/reviews?state=rejected` lists them). The scanner's
`scan_labels` remain on the asset as the record of what was overridden, and each
decision appends one immutable `media_reviews` row carrying its `decision_id`;
the queue never returns `content_base64`.

The decision is applied by a conditional store transition rather than by writing
back the row that was read: of two interleaved decisions exactly one moves the
asset out of `quarantined`/`rejected`, the other answers `409` and writes no
review row. A single asset therefore never accumulates two contradictory
decisions.

## Memory writes and retrieval

`POST /v1/characters/:id/memories` writes one explicit relic. Provenance is
required and must resolve to a real user turn of the same character in the
caller's tenant; a missing or foreign turn is `400` and writes nothing. Two
forms are accepted: a stored turn number (`source_turn_id: 7`, optional
`source_id`), or a reference that is resolved against stored messages
(`"conv_...:1"` or a user-message id).

```bash
curl -s -X POST http://127.0.0.1:8787/v1/characters/lar_.../memories \
  -H 'Content-Type: application/json' \
  -d '{"kind":"preference","text":"I prefer jasmine tea.","source_turn_id":1,"source_id":"msg_1"}'
```

The response is `201` with `{memory, citation, decision, decision_id}`: the
`memory_write` decision document is the same audit record the extraction path
emits, and `citation` is the public projection of the written relic.

`POST /v1/retrieve` returns the same scored, tenant-scoped relics the chat path
uses, plus a citation per relic. `branch` defaults to `main`.

```bash
curl -s -X POST http://127.0.0.1:8787/v1/retrieve \
  -H 'Content-Type: application/json' \
  -H 'X-Lares-Trace-Id: 0123456789abcdef0123456789abcdef' \
  -d '{"character_id":"lar_...","query":"jasmine tea","top_k":4,"budget_tokens":200}'
```

- `top_k` is 1–50 (default 8) and `budget_tokens` is 1–20,000 (default 800),
  converted at 4 characters per token. The budget is a cap, not a promise:
  selection always keeps the first memory even when it alone exceeds
  `max_chars`.
- `items` carry the memory plus `score`, `components`, `matched_terms`,
  `reason` and a 1-based `rank`. `relics` is the same list under the name the
  MCP tools expose. `citations` is the stable public projection
  (`memory_id`, `kind`, `text`, `status`, `branch_id`, `source_turn`,
  `source_id`, `rank`, `score`, `components`, `matched_terms`, `reason`).
- Retrieval here is read-only: it writes no `turn_retrievals` row, because an
  HTTP call has no turn to attribute. The chat path still records its own.
- `POST /v1/retrieve` and the write route are also the HTTP surface behind the
  MCP tools; see [`MCP.md`](MCP.md).

### Agent memory tools

`POST /v1/tools/memory/write` takes `character_id`, `kind`, `text`,
`source_turn` and an `evidence` span (`turn`, `start`, `end`, `text`) of that
turn. A missing or unknown turn, a bad span, or blocked text is `rejected` and
writes nothing. It runs the extraction pipeline, so the caller cannot set
`status`, `importance` or `branch_id`. Like every non-streaming `POST`, it honors
`Idempotency-Key`: a retried call returns the first result instead of writing
twice. Text carrying PII, or a write that would
supersede an active relic, is `pending_approval` with an `approval_id`: nothing
is stored until an admin resolves it, and the pending payload -- the request
text the detector just flagged -- is sealed at rest when
`LARES_AT_REST=seal`.

The span is checked structurally: same turn, and `end - start == len(text)`.
The text is not compared against the cited turn's words — that is the
extractor's job and it has the same limit, so the tool proves which turn the
relic came from, not that the sentence paraphrases it.

`POST /v1/tools/memory/correct` writes a superseding relic with
`corrected_from` and marks the old one `superseded`; it calls the same
correction path as `PATCH /v1/memories/:id`, so the new relic inherits the
original turn provenance. Because a correction always supersedes and can carry
PII, it is approval-gated like the write tool: the call answers
`pending_approval` with a durable row, the turn's write cap is charged, and an
approval replays the correction through the same path. A missing id is
`rejected`.

`POST /v1/tools/memory/forget` is destructive and needs `confirm=true` **and**
the admin role. Without `confirm=true` it returns `pending_approval` and leaves
the relic untouched; a caller that passes `confirm=true` without the admin role
gets `403`. An admin can resolve the pending request, which runs the same
tombstone path. A deletion spends the same per-turn budget as a write: at the
cap the tool answers `capped` and deletes nothing, and the tombstone it did
perform is charged to the turn of the relic, so a loop that is capped for
writes cannot keep deleting.

`POST /v1/tools/approvals/:id` is admin-only. `approved` replays the stored
write through the same pipeline exactly once — the pending→approved store
transition is the claim, so a retry or a second admin gets `not_written` and
does not write twice. `denied` writes nothing, and an approval past
`expires_at` is marked `expired` and answers `not_written` without replay.

`POST /v1/tools/memory/search` is the same read as `/v1/retrieve`, wrapped in
the envelope every P52 tool shares: `tool`, `call_id` (echoed when supplied),
`decision` (`not_written` for a read), `memory_id`, `provenance` and `reason`,
plus `memories`, `citations` and `conflicts`. It accepts the `/v1/retrieve`
body verbatim. Every call appends one `tool_call` event with the SHA-256 of
the canonical arguments, latency, decision and memory ids — never the query
or the relic text.

`POST /v1/safety/screen` runs the same baseline policy as the chat path and is
read-only: it records no moderation log. `action` is `allow`, `support`
(self-harm: answer with resources instead of roleplay) or `block`, and
`allowed` is `action == "allow"`.

### Message receipts

`GET /v1/conversations/:id/messages?receipts=1` attaches a compact `receipt`
to each assistant message whose turn recorded a retrieval snapshot; it is
opt-in and omitted when no snapshot exists (for example, the greeting).

```json
{"turn_id":"conv_...:2","trace_id":"...","prompt_hash":"...","erased":false,
 "candidates":[{"memory_id":"mem_...","kind":"preference","branch_id":"main",
   "source_turn":1,"score":0.71,"components":{"jaccard":0.5,"dense":0.0},
   "matched_terms":["tea"],"reason":"...","text":"I prefer jasmine tea.",
   "text_truncated":false,"erased":false,"corrected_to":null}]}
```

Only the selected candidates are included, capped at 32. The snapshot and trace
are read in one bounded, tenant-scoped batch per page (no N+1). The body is
resolved from the live relic and is **not** copied into the message row: once a
relic is deleted, tombstoned or no longer active its candidate reports `erased:
true` and `text: null`, and the receipt flag says a cited relic is gone. A relic
that was *corrected* is not erased: it reports `erased: false` together with
`corrected_to: <successor memory id>`, so the console can open the body that
replaced it instead of claiming the memory was deleted. This is
the evidence `GET /v1/turns/:id/retrieval` returns, joined into the transcript
so a reload keeps the citations the live reply carried.

Every response may carry `X-Lares-Trace-Id`; a valid inbound 32-hex value
becomes the request trace id (with a fresh span) and is echoed, and the turn
trace inherits it. Invalid values are ignored. When `LARES_TRACE_ENABLED=0`
the header is neither read nor emitted.

### Bulk preview

`POST /v1/memories/bulk/preview` names explicit ids and returns what a bulk
patch or delete would change, without writing anything. An optional `scope`
(`conversation`, `character`, `user_profile`, `world`) or `scope_id` narrows
the ids: one outside the requested scope is reported in `skipped` exactly like
an invisible id, so the filter can never widen what the caller may read, and an
unknown `scope` is a `400`. `scope_id` must be a non-empty, unpadded string of at
most 256 characters: a padded or over-long id is a `400`, never stripped or
truncated. The signed token attests only the ids that
survived, and the execute call replays them without re-running the filter:

```bash
curl -s -X POST http://127.0.0.1:8787/v1/memories/bulk/preview \
  -H 'Content-Type: application/json' \
  -d '{"operation":"patch","ids":["mem_a","mem_b"],"patch":{"pinned":true}}'
```

- `ids` are at most 400 entries; at most 200 matched relics are previewed and
  the rest is reported with `"truncated": true`. Ids that are missing, not
  `active`, owned by a character the caller cannot see, or outside the
  requested `scope`/`scope_id` are listed in `skipped` and never disclosed
  further.
- `patch` accepts `text`, `importance` (0-1) and `pinned`; any other key is
  `400 invalid_request`.
- The response carries `operation`, `matched`, `samples` (at most 20), `diffs`
  (at most 50, each with `before`/`after`), `skipped`, `patch`, and a signed
  `token` that expires in 300 seconds. The token binds the operation, the
  id list, a SHA-256 of each row's canonical state, the tenant and the
  principal; it carries ids and hashes, never relic text.
- The preview writes nothing at all, not even an event row, so calling it twice
  is free and cannot change what the second call shows.

Control tokens sign with the service's `auth_secret`, and a deployment without
one answers `503 controls_unavailable` rather than running an unsigned preview.

### Bulk apply

`PATCH /v1/memories/bulk` and `DELETE /v1/memories/bulk` take only the token
(`{"token":"c1.…"}`): the preview already resolved and pinned the id list, so
nothing can widen the set after the user saw it.

- The token must have been minted for the same operation, tenant and principal;
  otherwise `400 invalid_token` (another operation) or `403 invalid_token`.
  An expired token is `410 preview_expired`.
- Every id is re-read before the first write. One row that is no longer
  `active` or whose canonical state hash moved aborts the whole call with
  `409 preview_stale` and `ids` naming the stale rows: no row is written.
- Ids that are missing or invisible are reported as `not_found` and skipped.
  Replaying a delete token converges on `not_found` for rows already gone.
- The write happens in one repository transaction. A patch sets `text`,
  `importance` and/or `pinned` and bumps `revision`; a delete tombstones each
  row and returns an `undo_token`.
- Response: `operation`, `results` (`updated` or `deleted`/`not_found`, in the
  token's id order), `token_replay_safe`, `decision_id`, and for a delete
  `undo_token`/`undo_expires_at`. Each row's owner gets one
  `memory.bulk_updated` or `memory.bulk_deleted` event naming the actor, the
  ids, and the decision.

### Forget a topic

`POST /v1/memories/forget-topic/preview` clusters a character's active relics
around `topic` (lexical plus embedding match, `threshold` in `(0,1]`) and
returns `matched`, `missing_ids`, `excluded_ids`, up to 20 `samples`, up to 50
`diffs`, and a signed `confirmation_token` bound to the request hash and to a
per-row state hash.

`selector` accepts exactly these keys; any other key is `400 bad_request`
rather than silently ignored, because a key the server ignores would make a
caller believe it filtered:

- `character_id` (string): restrict the pool to one character's relics.
- `scope` (string): one of `user_profile`, `character`, `conversation`, `world`.
- `scope_id` (string): the owner id inside that scope.
- `text_contains` (string, max 200 chars): case-insensitive substring filter.
- `pinned` (boolean): only pinned (or only unpinned) relics.
- `kinds` (array of strings): only these memory kinds.
- `branch` (string): only relics on this branch.

The status is always forced to `active`, so `status` is not a selector key.

`exclude_ids` keeps named relics out of the plan;
`exclude_ids` is part of the request hash, so an exclusion cannot be dropped at
execute time.

`POST /v1/memories/forget-topic` requires that token and tombstones only the
confirmed ids. A relic written after the preview is never swept in; a confirmed
relic whose state moved is reported as `conflict` and left alone. The response
carries `applied`, `results`, `undo_token` and `decision_id`.

### Undo

`POST /v1/memories/undo` with an `undo_token` restores every tombstone carrying
it, exactly as it was (`previous_meta`), while it is inside the 24-hour window.
Rows are applied and reported one by one: `results` says `restored`, `expired`
or `failed` per id, and `failed_ids` names rows a mid-loop failure left
tombstoned — they stay retryable with the same token. Past the window, or with
no matching tombstone, the answer is `410 undo_expired` with `expired_ids` and
a `memory.undo_failed` event; when every restorable row failed it is `500
undo_failed` with `failed_ids` and the per-row results. A replay of a token that
was already undone is also `410`. A successful undo emits `memory.undo` with
`restored_ids`, `failed_ids`, and the `decision_id`.

### Do not remember

`POST /v1/memories/do-not-remember` adds an admission rule (`pattern`,
optional `reason`). Matching write candidates are rejected before they become
relics: the turn still answers, the memory is not stored, and the rejection is
audited as `memory.rejected` with `reason: "do_not_remember"` and only text
hashes, never the text. `GET` lists the rules (pattern, id, warning for a
pattern that is too broad) and `DELETE /v1/memories/do-not-remember/:patternId`
removes one; adding and removing both emit a decision-bearing event. Erasing a
user's data also erases their rules.

## MCP (stdio)

`lares mcp serve --stdio` exposes `relic_search`, `relic_write`,
`memory_forget`, and `persona_render` to an MCP client over newline-delimited
JSON-RPC 2.0 on stdin/stdout. The server is process-bound to one tenant
(`LARES_TENANT_ID`) and one authenticated principal; it opens no port. See
[`MCP.md`](MCP.md) for the protocol, tool schemas, resources, and audit command.


## Python SDK

The checked-in Python client in `sdks/python` is generated from this document,
uses only the standard library, and covers every method below. See
[`SDK.md`](SDK.md) for install, pagination, retries, streaming, and errors.

```bash
export PYTHONPATH="$PWD/sdks/python:$PYTHONPATH"
```

```python
from lares_sdk import LaresClient

client = LaresClient("http://127.0.0.1:8787", token="dev-secret")
print(client.get_health()["status"])
```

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
- `GET /v1/worlds/:worldId/facts` is an operator read: a session needs the
  `admin` role and an API key needs the `world:read` scope (or `admin`). It
  returns `private` and `secret` fact text, and a world in another tenant is
  `404`, not `403`, so existence is not leaked.
- `GET /v1/events` requires `session_id` (tenant-checked) or the `admin` role;
  the `auth.session.issued` class is operator-only.

### Data residency

`LARES_TENANT_REGIONS` pins tenants to a region with a JSON object, for example
`{"t1": "eu", "t2": "us"}`. A tenant with no entry is unpinned. The pin is
enforced on the one route that carries conversation text,
`POST /v1/conversations/:id/messages`:

```bash
# t1 is pinned to us: this is refused with 403 residency_mismatch
curl -s -X POST http://127.0.0.1:8787/v1/conversations/conv_1/messages \
  -H 'Authorization: Bearer <token>' \
  -H 'X-Lares-Region: eu' \
  -H 'Content-Type: application/json' \
  -d '{"text":"hello"}'
```

- A request that omits `X-Lares-Region` is allowed, so existing clients are not
  forced to add a header.
- A declared region is lowercased and trimmed; an invalid token is
  `400 invalid_region`.
- A declared region that differs from the pin is `403 residency_mismatch`, and
  no message row is written. The refusal appends one `residency.rejected` event
  with the tenant and declared region; it does not copy the message text.
- The pin source is configuration in this build. There is no `tenants` table
  yet; a database-backed region source is a follow-up on #49 and must keep the
  same `assert_region` seam.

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

Events: `meta` (turn, turn_id, trace_id, engine), `chunk` (token deltas from
the model gateway), `error` (mid-stream failure; the partial turn is persisted
and marked `meta.partial`), and `done` (the final payload with `memories_used`,
`extraction`, `critic`, `relationship`).
An `error` frame carries `code`, `message`, `partial`, `stored`, and `turn`.
It is written after settlement, so a client that refreshes on it sees the
stored turn rather than racing the finalisation; `stored: false` means the
text could not be persisted. No `done` frame follows an `error`.
While the provider is silent the server writes an SSE comment
(`: keepalive`) about every 15 seconds. Comments carry no event or data and
are ignored by EventSource and by the console; they exist so a proxy does not
treat a slow first token as a dead connection.
The reference gateway chunks the deterministic reply; a configured
OpenAI-compatible provider streams real tokens.

Streaming requests are not idempotency-cached; send them without an
`Idempotency-Key`.

## OpenAI-compatible chat completions

`POST /v1/chat/completions` accepts the OpenAI chat-completions request shape
and answers with a completion object or an SSE stream. It is a façade over the
native turn: persona assembly, the conversation's stored history, memory
retrieval, safety screening, grounding and citations all come from the same
code as `POST /v1/conversations/{id}/messages`.

```bash
LARES_OPENAI_MODELS='{"companion":"char_..."}' python3 -m lares serve

curl -X POST http://127.0.0.1:8787/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"companion",
       "messages":[{"role":"user","content":"What do you remember?"}],
       "metadata":{"conversation_id":"conv_..."}}'
```

`model` resolves to a character through a key in `LARES_OPENAI_MODELS` (a JSON
object of model name to character id) or the explicit `lares:<character_id>`
form. An explicit `metadata.character_id` takes precedence over both; like
every other route it is resolved inside the caller's tenant, and an unknown or
foreign id is `400 unknown_model` with `param = "metadata.character_id"`.
Anything else is `400` with `error.code = "unknown_model"` and
`error.param = "model"`. Model-name mapping itself is never taken from client
metadata.

`metadata.conversation_id` is required: missing is `400 missing_conversation`,
unknown or another tenant's is `404 not_found`. The
conversation's character is authoritative; a `model` that resolves to a
different character is `400 character_mismatch`.

Earlier `messages` entries (and `system` messages) are accepted so stock
clients work, but they are **not replayed**: the server-side conversation is
the single history source and the character card owns the system prompt. Send
the current user message as the last entry.

The completion echoes `model`, uses `object: "chat.completion"`, and carries a
non-standard `lares` member with `turn_id`, the same `citations` array as the
native reply, and `usage`. `usage.estimated` is `true` when no metered ledger
row exists and the counts were estimated from text. Response headers
`X-Lares-Turn-Id` and `X-Lares-Trace-Id` identify the turn and its trace; both
are also sent by the native message endpoint.

With `"stream": true` the body is SSE: a `data:` chunk whose delta sets
`role: "assistant"`, `data:` content deltas, one finish chunk with
`finish_reason: "stop"` and the `lares` member, an optional usage-only chunk
(`"choices": []`) when `stream_options.include_usage` is true, then
`data: [DONE]`. Streaming is never idempotency-cached.

The assembled reply is screened before the first delta is written, so
generation is buffered. That buys a typed `400 policy_blocked` for a blocked
completion (never an apology mid-stream) at the cost of incremental generation
on the wire and of not being able to abort the provider after the first delta.
A client that disconnects while the reply is still buffered is detected
between chunks: the partial turn is finalised exactly once, the trace is marked
`error`, and the connection is dropped.

Rejected rather than silently dropped: `tools`, `functions`, `tool_choice`,
`role: "tool"`/`"function"`, non-string `content`, `n != 1`, and
`stream_options.include_usage` without `stream: true` (all `400`). A blocked
prompt is `400 policy_blocked` here; the native route keeps its historical
`403`. Errors include OpenAI's `type` and `param` members alongside `code` and
`message`, for example:

```json
{"error": {"code": "unknown_model", "message": "...", "type": "invalid_request_error", "param": "model"}}
```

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
| retrieval query | 8,000 chars |
| retrieval `top_k` | 1–50 |
| retrieval `budget_tokens` | 1–4,000 (4 chars per token) |

Counts, lengths, types, and enum values are validated at the boundary and return
`400` with a stable message.

## Request IDs and errors

Every response includes `X-Request-Id` (incoming or generated). Errors use:

```json
{"error": {"code": "not_found", "message": "character not found"}}
```

Status codes: `400` bad request, `401` unauthenticated, `403` policy blocked,
`404` not found, `409` conflict, `413` body too large, `422` canon violation,
`429` rate limited, `500` internal, `502` model provider error.

A `429` with `code: "overloaded"` comes from admission control, not the rate
limiter: `reason` names the bound (`global`, `tenant`, or `saturated` when the
shed ceiling refused it) and `retry_after` is inside the error object, mirrored
on the `Retry-After` header. It covers every route that spends a model turn —
`POST /v1/conversations/{id}/messages`, `.../regenerate`, the native stream
(`?stream=1`) and both arms of `POST /v1/chat/completions` — while read routes
stay available.

A `422` with `code: "canon_violation"` means the reply broke a hard canon
rule after the constrained regeneration budget was spent (`docs/PERSONA.md`
section 6). `violations` lists each `rule_id`, `severity`, and a bounded
`evidence_span`; no assistant message is stored. A reply delivered from the
validated card greeting after a failed repair is stored with
`meta.canon_fallback: true`. A native stream ends with a `done` frame
whose payload carries `stored: false` and `canon_violations`, and
`POST /v1/chat/completions` returns `400 canon_violation` before its first
delta when the verdict is known. Soft-rule violations are delivered and listed
in `canon_violations`; they never raise.

Successful message and completion responses also carry `X-Lares-Turn-Id`
(`<conversation_id>:<turn>`) and `X-Lares-Trace-Id`. Errors on the
OpenAI-compatible route additionally carry `type` and `param` members.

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

## Webhooks

Lares emits every catalogued audit event to the tenant's active webhook
endpoints. Endpoints must be `https`; the guard runs on every send attempt and
refuses loopback, private, link-local, multicast, reserved and cloud-metadata
targets, including IPv4-mapped and NAT64/6to4 IPv6 spellings, accepts only
`https` on port 443 or 8443 (for literal and resolved hosts alike), and does
not follow redirects. It resolves the name once per attempt, validates every
answer, and connects to that pinned numeric address with `Host`/SNI from the
name; a retry of the same delivery reuses the pin, so a second DNS answer cannot
move the socket ([#345](https://github.com/HugoXK/lares/issues/345)). Endpoints receive at most
one delivery row per
`(endpoint, event)` pair. Delivery jobs live on the durable job queue as
`webhook_delivery`; the worker retries 5xx/timeouts/429 with jittered
exponential backoff and dead-letters other 4xx responses.

### Signature

Each request is `POST`ed with:

```
X-Lares-Signature: t=<unix-seconds>,v1=<hex>
X-Lares-Delivery: <delivery id>
X-Idempotency-Key: <stable key>
Content-Type: application/json
```

The signed bytes are exactly:

```
<unix-seconds> + "." + <raw request body>
```

and `v1` is the lowercase hex HMAC-SHA256 of those bytes keyed by the endpoint
signing secret. Implement verification without decoding the body first:

```python
timestamp, signature = parse_header(request.headers["X-Lares-Signature"])
expected = hmac.new(
    secret.encode("utf-8"),
    f"{timestamp}.".encode("ascii") + raw_body,
    hashlib.sha256,
).hexdigest()
if not hmac.compare_digest(expected, signature):
    return 400
if abs(now - timestamp) > 300:
    return 400
```

Published vector: secret `whsec_test`, timestamp `1700000000`, body
`{"hello":"world"}` (UTF-8, no trailing newline), header
`t=1700000000,v1=f592bbf3951cfc94e560eecfb5d9dd4da6b0fff2e626235f8ab4b54860925d0b`.
Changing any byte of the body changes the digest, so the receiver must verify
before parsing JSON.

### Event catalog

| Event | Meaning |
| --- | --- |
| `admin.job.replayed` | An operator replayed a dead job. An audit row, never delivered. |
| `admin.flag.changed` | An operator changed a feature flag. An audit row, never delivered. |
| `admin.moderation.resolved` | An operator resolved a moderation item. An audit row, never delivered. |
| `age_gate` | An age gate decision. An audit row, never delivered. |
| `age_verification` | Age verification completed or failed. |
| `auth.session.issued` | An authenticated session token was issued. |
| `billing.coins` | A coin purchase was recorded. |
| `billing.subscribed` | A subscription was created or changed. |
| `billing.webhook` | A provider billing webhook was processed. |
| `budget.rejected` | A turn was rejected by a budget policy. |
| `conversation.branched` | A conversation was branched. |
| `conversation.persona.upgraded` | A conversation switched persona version. |
| `conversation.rolled_back` | A conversation was rolled back to an earlier turn. |
| `crisis.acknowledged` | An operator marked a crisis escalation handled. |
| `crisis.escalated` | A self-harm turn was routed to crisis resources. |
| `decision.recorded` | An explicit decision was recorded. |
| `dsar.erased` | A data-subject erasure request completed. |
| `extraction.applied` | An extraction plan was applied to memory. |
| `maintenance.applied` | A scheduled maintenance run completed. |
| `mcp.tool.called` | An MCP tool call was served. |
| `media.scanned` | A scanner verdict was stored for a media asset. |
| `media.reviewed` | A reviewer approved or rejected a media asset. |
| `media.uploaded` | Media bytes were stored in quarantine. |
| `memory.bulk_deleted` | A confirmed bulk delete tombstoned (or purged) memories. |
| `memory.bulk_updated` | A signed bulk token updated memories. |
| `memory.forget_topic_previewed` | A forget-topic preview issued a confirmation token. |
| `memory.pattern_added` | A do-not-remember rule was added. |
| `memory.pattern_removed` | A do-not-remember rule was removed. |
| `memory.rejected` | A write candidate was rejected by an admission rule. |
| `memory.undo` | A tombstoned memory was restored inside the undo window. |
| `memory.undo_failed` | An undo was refused, for example after the window expired. |
| `memory.consolidated` | Memories were consolidated. |
| `memory.corrected` | A memory was corrected and its predecessor superseded. |
| `memory.pinned` | A memory was pinned. |
| `memory.superseded` | A memory was superseded by a newer write. |
| `memory.tombstoned` | A memory was tombstoned. |
| `memory.undone` | A memory mutation was undone. |
| `memory.unpinned` | A memory was unpinned. |
| `memory.written` | Memories were written from a turn. |
| `message.assistant` | An assistant message was generated. |
| `message.regenerated` | An assistant message was regenerated. |
| `message.user` | A user message was accepted. |
| `persona.drift` | A character's reply style crossed the drift alarm threshold. |
| `replay.committed` | An operator committed a stored-turn replay. |
| `residency.rejected` | An explicit cross-region write was refused. |
| `security.critical` | A security invariant, such as canary secrecy, was violated. |
| `tool_call` | An agent memory tool call was answered. |

Subscription patterns are `*`, an exact event name, or a prefix ending in
`.*` (for example `memory.*`). Endpoints registered before the SSRF guard
existed are still validated on every attempt, and a URL that stops resolving
to a public address is dead-lettered instead of being sent.

### Delivery and replay

Delivery rows keep their `id` and `idempotency_key` across attempts, so a
receiver can deduplicate retries and operator replays with one key. A
dead-lettered row is re-queued with:

```
lares webhooks replay --delivery <delivery-id>
lares webhooks replay --since 2026-12-01T00:00:00Z
```

Replay resets the attempt counter and keeps the same delivery id and
idempotency key. `lares audit webhooks --json` reports the endpoint count,
delivery counts by status, dead-letter depth, failures, and replay count.
