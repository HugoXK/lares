# Operations

Lares is a single Python process with a local SQLite database by default. The
same contract scales to Postgres and Redis behind an API gateway.

## Requirements

- Python 3.11+ (3.12 recommended)
- No third-party runtime dependencies
- A writable directory for the SQLite file (or `LARES_DATABASE_URL=memory`)
- Optional: an OpenAI-compatible model endpoint

## Configuration

| Variable | Default | Meaning |
| --- | --- | --- |
| `LARES_HOST` | `127.0.0.1` | bind address |
| `LARES_PORT` | `8787` | bind port |
| `LARES_DATABASE_URL` | `sqlite:///lares.db` | `memory`, a path, `sqlite:///path`, or `postgresql://...` |
| `LARES_TOKEN` | unset | static bearer token (also the MCP bearer token) |
| `LARES_REQUIRE_API_KEYS` | unset | `1` refuses every authenticated route while `api_keys` is empty (401); any unrecognised value is treated as `1` so a typo fails closed |
| `LARES_TENANT_ID` | unset | required tenant binding for `lares mcp serve`; never a tool argument |
| `LARES_AUTH_SECRET` | unset | HMAC secret for session tokens. GitHub login requires at least 32 random characters. |
| `LARES_GITHUB_ORIGIN` | unset | Public HTTPS origin without path. HTTP allowed on loopback for development. |
| `LARES_GITHUB_CLIENT_ID` | unset | GitHub OAuth App client ID |
| `LARES_GITHUB_CLIENT_SECRET` | unset | GitHub OAuth App secret, server only |
| `LARES_SCOPE_WEIGHTS` | unset | JSON object of retrieval scope -> weight, merged over `conversation 1.0, character 1.0, user_profile 0.8, world 0.6`. Every key must be a scope and every weight must satisfy `0 < w <= 1`; anything else raises at startup, so a typo cannot silently rank with the defaults. The ceiling is deliberate: a weight is relative emphasis between scopes, not an absolute score, so raising one scope above 1.0 would mean nothing while making the other three look de-emphasised; lower the scopes you want to demote instead. `App(scope_weights=...)` wins over the variable for that app and is fixed for its lifetime; without it the variable is re-read on each retrieval, so an operator can change the knob without a restart (an invalid value then raises on the read rather than at startup). Ties at equal fused rank, score and creation time fall back to the fixed order conversation > character > user_profile > world, and only then to the memory id. |
| `LARES_RERANK` | `off` | `off` or `lexical`; reranks only the fused top 20 with a 0.25s budget and falls back to fusion order on any failure |
| `LARES_MMR_LAMBDA` | unset | `off` or a number in `[0, 1]`; greedy MMR over the fused top 32, where `1` is pure relevance and `0` pure diversity |
| `LARES_WORLD_SPOILER_GUARD` | `block` | output-side knowledge guard (#30). `off` never reads the hidden world facts, `audit` records a `world_spoiler` decision and delivers, `block` withholds a reply that states a fact this character may not know (`422 world_spoiler`, fact ids only). Any other value raises at startup, so a typo cannot silently disable the guard. Inert — no read, no scan, no decision — when the tenant has no hidden facts. The scan is lexical: a paraphrase that replaces every content word with a synonym is not caught. On the native SSE streaming path `block` also scans every delta and stops the wire before a leaking delta is emitted, but text already emitted cannot be un-sent, so the turn is left unstored, the `done` frame reports the hits and its `reply` carries only the clean prefix that reached the wire. The OpenAI-compatible stream buffers the whole reply and refuses a blocked one (422 `world_spoiler`) before its first delta. |
| `LARES_WORLD_SPOILER_MAX_FACTS` | `500` | upper bound on the hidden facts one reply is scanned against; must be at least `1`. A truncation is recorded as `hidden_count` vs `scanned_count` in the decision, never silent. |
| `LARES_LOG_LEVEL` | `INFO` | log level |
| `LARES_LOG_JSON` | `true` | JSON logs |
| `LARES_RATE_LIMIT_PER_MINUTE` | `120` | per-key rate; `0` disables |
| `LARES_RATE_LIMIT_BURST` | `40` | token bucket burst |
| `LARES_MAX_BODY_BYTES` | `1000000` | request body limit |
| `LARES_IDEMPOTENCY_TTL` | `86400` | idempotency key lifetime (seconds) |
| `LARES_IDEMPOTENCY_LEASE` | `60` | in-flight reservation lease before a retry may take over (seconds) |
| `LARES_STREAM_REPLAY_TTL` | `300` | seconds an SSE turn's frames stay replayable; applies to the local and shared `stream_frames` windows; must be greater than `0` |
| `LARES_STREAM_REPLAY_MAX_FRAMES` | `1024` | frames kept per turn in the local window and shared `stream_frames` retention; must be at least `1` |
| `LARES_STREAM_REPLAY_MAX_TURNS` | `64` | live turns the local SSE window holds before evicting the oldest; must be at least `1` |
| `LARES_MODE` | `single-writer` | writer mode; `distributed` requires a repository another process can reach |
| `LARES_ALLOWED_ORIGINS` | empty | comma-separated CORS origins; `*` allows all |
| `LARES_OIDC_ISSUER` | unset | OIDC issuer; with `_AUDIENCE`, enables JWT auth |
| `LARES_OIDC_AUDIENCE` | unset | expected `aud` |
| `LARES_OIDC_JWKS_URL` | unset | JWKS endpoint (or use discovery) |
| `LARES_OIDC_DISCOVERY_URL` | unset | OIDC discovery document |
| `LARES_OIDC_TENANT_CLAIM` | `tenant_id` | claim used for tenancy |
| `LARES_OIDC_ROLES_CLAIM` | `roles` | claim used for RBAC |
| `LARES_OIDC_DEFAULT_TENANT` | `default` | fallback tenant |
| `LARES_OIDC_DEFAULT_ROLES` | `member` | fallback roles |
| `LARES_OIDC_ALGORITHMS` | `RS256` | accepted JWT algorithms |
| `LARES_OIDC_TIMEOUT` | `5` | discovery/JWKS timeout, seconds |
| `LARES_STRIPE_WEBHOOK_SECRET` | unset | verify Stripe webhook signatures |
| `LARES_WEBHOOK_TOLERANCE` | `300` | webhook timestamp tolerance, seconds |
| `LARES_MODEL_BASE_URL` | unset | OpenAI-compatible base URL |
| `LARES_MODEL_API_KEY` | unset | model API key |
| `LARES_MODEL_NAME` | `deepseek-chat` | model id |
| `LARES_MODEL_TIMEOUT` | `30` | model timeout in seconds |
| `LARES_MODEL_MAX_TOKENS` | `2048` | output budget for one reply; a cut reply fails loudly |
| `LARES_MODEL_CONTINUATIONS` | `0` | extra provider calls that finish a cut reply (`0..8`); each call costs tokens |
| `LARES_MODEL_REQUIRED` | `false` | `1` refuses to start without a provider instead of serving the deterministic demo |
| `LARES_MODEL_RETRIES` | `2` | retries on upstream failure (0 disables) |
| `LARES_MODEL_RETRY_BACKOFF` | `0.2` | exponential backoff base, seconds |
| `LARES_MODEL_FALLBACK_BASE_URL` | unset | secondary provider base URL |
| `LARES_MODEL_FALLBACK_API_KEY` | unset | secondary provider API key |
| `LARES_MODEL_FALLBACK_NAME` | unset | secondary model id (defaults to primary) |
| `LARES_STREAM_INCLUDE_USAGE` | `true` | ask streaming providers for the final usage chunk |
| `LARES_OPENAI_MODELS` | `{}` | JSON object mapping OpenAI model names to character ids |
| `LARES_USAGE_LEDGER` | `false` | record one usage/cost row per provider attempt |
| `LARES_BUDGET_MODE` | `off` | `off`, `observe` (measure only), or `reject` (402 at the limit) |
| `LARES_BUDGET_PERIOD` | `month` | window for spend: `day`, `month`, or `total` (UTC boundaries) |
| `LARES_BUDGET_TENANT_MICROS` | `0` | per-tenant spend cap in integer micros; `0` disables |
| `LARES_BUDGET_CHARACTER_MICROS` | `0` | per-character spend cap in integer micros; `0` disables |
| `LARES_BUDGET_CACHE_SECONDS` | `2` | TTL for the cached spend read used before a turn |
| `LARES_BUDGET_CURRENCY` | `usd` | ISO-4217 code a budget limit is denominated in; only rows in that currency count |
| `LARES_ASYNC_EXTRACTION` | `false` | extraction runs on a background worker |
| `LARES_TRACE_ENABLED` | `true` | write bounded local turn-provenance traces |
| `LARES_TRACE_SAMPLE_RATE` | `1.0` | head-sampling rate for OTLP export (`0..1`) |
| `LARES_OTLP_ENDPOINT` | unset | OTLP/HTTP collector; empty disables export |
| `LARES_OTLP_SERVICE_NAME` | `lares` | `service.name` in exported resources |
| `LARES_OTLP_TIMEOUT` | `5` | exporter POST timeout (seconds) |
| `LARES_OTLP_HEADERS` | unset | JSON object of extra exporter headers |
| `LARES_TRACE_ATTRIBUTE_ALLOWLIST` | safe set | comma-separated exported attributes |
| `LARES_TRACE_TENANT_ATTRIBUTE_ALLOWLIST` | unset | JSON tenant -> attribute list overrides |
| `LARES_TRACE_REDACT_PATTERNS` | unset | JSON array of extra PII regexes |
| `LARES_HISTORY_MAX_CHARS` | `2400` | conversation history budget |
| `LARES_VOICE_EXEMPLAR_CHARACTERS` | unset | character ids reviewed for prompt voice exemplars; empty is prompt-only |
| `LARES_VOICE_EXEMPLAR_MAX_TOKENS` | `256` | cap for the rendered exemplar blocks of one turn |
| `LARES_WORLD_FACT_MAX_TOKENS` | `512` | token budget for a turn's world-knowledge section; `0` keeps the section off |
| `LARES_EMBEDDING_BASE_URL` | unset | OpenAI-compatible embeddings base URL |
| `LARES_EMBEDDING_API_KEY` | unset | embeddings API key |
| `LARES_EMBEDDING_MODEL` | unset | embeddings model id |
| `LARES_EMBEDDING_DIM` | `256` | dimension for the deterministic fallback embedder |
| `LARES_EMBEDDING_TIMEOUT` | `5` | embeddings request timeout, seconds |
| `LARES_EMBEDDING_HNSW_M` | `16` | pgvector HNSW build `m`; integer, used by `db reindex --index` (2..100) |
| `LARES_EMBEDDING_HNSW_EF_CONSTRUCTION` | `64` | pgvector HNSW build `ef_construction`; integer (4..1000) |
| `LARES_EMBEDDING_HNSW_EF_SEARCH` | `40` | pgvector query `ef_search`; applied per scan in the query transaction |
| `LARES_EMBEDDING_HNSW_EF_SEARCH_MAX` | `200` | ceiling for adaptive escalation in `embeddings verify --adaptive`; must be >= `EF_SEARCH` |
| `LARES_MAINTENANCE_INTERVAL` | `21600` | recurring maintenance interval, seconds |
| `LARES_CONSOLIDATION_MIN_AGE_DAYS` | `14` | minimum relic age before consolidation |
| `LARES_RETENTION_DAYS` | `90` | prune events/finished jobs older than this; `0` disables |
| `LARES_TOOL_WRITES_PER_TURN` | `3` | accepted `POST /v1/tools/memory/write` calls per turn before `capped`; `0` disables tool writes |
| `LARES_AGE_GATE` | `off` | `require` enforces the adult gate on companion chat/regeneration; `off` (default) does not enforce it |
| `LARES_AGE_REGION` | `US` | ISO country used to pick the age matrix row; an unknown code composes the strictest row |
| `LARES_AGE_MATRIX` | bundled | path to a versioned age matrix JSON; an invalid file fails startup |
| `LARES_MAX_INFLIGHT` | `32` | global cap on turns running at once; the rest get `429 overloaded` |
| `LARES_TENANT_SHARE` | `0.5` | one tenant's fraction of the cap |
| `LARES_SHED_LATENCY` | `2.5` | turn latency (seconds) at or above which the gate sheds; `0` disables |
| `LARES_SHED_COOLDOWN` | `60` | seconds the newest sample must stay below the threshold before the cap is restored; entry needs three consecutive at-or-above samples |
| `LARES_SHED_FRACTION` | `0.5` | fraction of the cap admitted while shedding |

`LARES_TOOL_WRITES_PER_TURN` is enforced inside one service process: the
count-and-write lock is a `threading.Lock` on the `App`, and the count is read
from the conversation's own `tool_call` events, so a restart keeps the budget
but a second worker does not. With Postgres and several API workers the cap is
advisory per process — it bounds a looping agent, not a distributed client.

When neither `LARES_TOKEN` nor `LARES_AUTH_SECRET` is set, authentication is
disabled. `lares serve` then refuses to bind any non-loopback host: the DSAR
endpoints (`/v1/dsar/{user_id}/export|erase`) accept an arbitrary `user_id` with
no credentials, so a wildcard bind would be an unauthenticated export and erase
of every user's data over the network. See [Binding](#binding).

## MCP server (stdio)

`lares mcp serve --stdio` speaks newline-delimited JSON-RPC 2.0 on stdin and
stdout; stdout carries protocol frames only, so diagnostics go to stderr. It
does not open a network port.

```bash
LARES_TENANT_ID=default LARES_DATABASE_URL=sqlite:///lares.db \
LARES_TOKEN=dev-secret lares mcp serve --stdio
```

The process refuses to start without a non-empty `LARES_TENANT_ID`. When
authentication is configured it also refuses without `LARES_TOKEN`, and the
token must belong to the bound tenant; the static token can only bind
`default`. An unauthenticated deployment (no `LARES_TOKEN`, no
`LARES_AUTH_SECRET`) only permits `default`, because the fallback principal is
the local admin.

Run one process per tenant and pass a token scoped to that tenant. Do not wrap
the command in a shell that prints a banner to stdout, and do not share one
process between users: the principal (`sub`) is fixed at startup and recorded
on every `mcp.tool.called` audit event. `memory_forget` requires
`confirm=true`; a confirmed call writes a `decision.recorded` event with
`action=memory_forget` and the returned `decision_id`.

`lares audit mcp [--limit N] [--json]` reads those events and prints tool,
tenant, user, latency, result count, outcome, and decision id. It is read-only
and uses the configured repository, so point it at the same database as the
MCP process.

## Local run

```bash
python3 -m pip install -e ".[dev]"
LARES_DATABASE_URL=memory python3 -m lares serve --port 8787
curl -s http://127.0.0.1:8787/health
```

Durable SQLite (default):

```bash
python3 -m lares serve --port 8787
# creates ./lares.db
```

## Generated Python SDK

`sdks/python` is generated from `lares/openapi.json` and checked in. The
generator uses only the standard library; the client it emits does too.

```bash
python3 scripts/gen_sdk.py          # regenerate after a spec change
python3 scripts/gen_sdk.py --check  # fail on missing, stale, or hand-edited files
make sdk-check                      # the same check through make
```

CI's `sdk` job runs `--check` on Python 3.12, and `make ci` includes
`sdk-check`, so a route added without regenerating fails the build. See
[`SDK.md`](SDK.md) for client usage.

## Docker

```bash
docker build -t lares:local .
docker run --rm -p 8787:8787 \
  -e LARES_HOST=0.0.0.0 \
  -e LARES_DATABASE_URL=sqlite:////data/lares.db \
  -e LARES_TOKEN=change-me \
  -v lares-data:/data \
  lares:local
```

Or:

```bash
docker compose up --build
```

The image sets `LARES_HOST=0.0.0.0` in the `Dockerfile` so a published port is
reachable from the host. That variable is now effective, so an unauthenticated
container refuses to start (rc 2): pass `LARES_TOKEN`/`LARES_AUTH_SECRET`, or
opt in with `--allow-unauthenticated-public` on a trusted network. The compose
service sets the same host, so uncomment its `LARES_TOKEN` line before
`docker compose up --build`.

The image runs as a non-root user, stores data in `/data`, and has a healthcheck
against `/health`.

## Postgres

```bash
python3 -m pip install -e ".[postgres]"
export LARES_DATABASE_URL=postgresql://lares:lares@127.0.0.1:5432/lares
lares db migrate
lares serve
```

Or start the bundled profile:

```bash
docker compose --profile postgres up
```

Set `LARES_DATABASE_URL=postgresql://lares:lares@postgres:5432/lares` on the
Lares service when using the compose network. The repository contract tests run
in CI against `postgres:16`.

### Connection pool

The Postgres adapter keeps a bounded pool (`lares/postgres.py`), stdlib only:

| Variable | Default | Meaning |
| --- | --- | --- |
| `LARES_PG_POOL_SIZE` | `5` | maximum open connections in this process; at least 1 |
| `LARES_PG_POOL_TIMEOUT` | `5` | seconds to wait for a free connection before raising `PoolTimeout` |
| `LARES_PG_POOL_MODE` | `session` | `session` or `transaction`; anything else is refused |

A value that does not parse, or a size below 1, is refused at construction with
`BadRequest` naming the variable. The adapter does not fall back to a default,
because a silent fallback to session mode is the failure the knob exists to
prevent: psycopg would emit server-side `PREPARE` statements that a
transaction-mode pooler cannot keep, and the error would surface much later as
an unrelated `prepared statement does not exist`.

```bash
# A transaction-mode pooler (pgbouncer pool_mode=transaction) in front of Lares:
LARES_PG_POOL_MODE=transaction LARES_PG_POOL_SIZE=8 lares serve
```

The resolved mode is printed once at startup and appears in `lares db check`
under `pool` (`size`, `timeout`, `mode`, and live `in_use`/`created`), so a
deployment cannot believe it is on a transaction pooler while the process
opened session connections. Exhaustion raises `PoolTimeout` naming the size and
the two variables instead of blocking forever.

A single request never holds two connections: inside `transaction()` the thread
pins one connection and every helper reuses it, so `LARES_PG_POOL_SIZE=1` still
works (it is what the tests use).

## Kubernetes (Helm)

`deploy/helm/lares` runs the API Deployment, a worker Deployment
(`lares worker --interval`), and a migration Job. It never renders a Secret:
you create one and pass its name.

```bash
kubectl create secret generic lares-secrets \
  --from-literal=database-url='postgresql://lares:...' \
  --from-literal=auth-secret="$(openssl rand -hex 32)"
helm upgrade --install lares deploy/helm/lares \
  --set existingSecret=lares-secrets \
  --set image.tag=v0.2.0
kubectl rollout status deployment/lares-api
```

Values that must be set or reviewed:

| Value | Default | Meaning |
| --- | --- | --- |
| `existingSecret` | `lares-secrets` | Secret holding the database URL and auth key; blanking it fails the render |
| `existingSecretKeys.databaseUrl` | `database-url` | key for `LARES_DATABASE_URL` |
| `existingSecretKeys.authSecret` | `auth-secret` | key for `LARES_AUTH_SECRET` |
| `existingSecretKeys.modelApiKey` | empty | set to a key name to inject `LARES_MODEL_API_KEY` |
| `image.repository` / `image.tag` / `image.digest` | `ghcr.io/hugoxk/lares` / chart appVersion / empty | a digest wins over the tag |
| `api.replicas` / `worker.replicas` | `2` / `1` | workload sizes |
| `service.port` / `service.targetPort` | `80` / `8787` | Service port and container port |
| `probes.*.path` | `/health`, `/ready` | liveness/readiness/startup paths; blanking one fails the render |

The release workflow tags images with the tag's own `v`-prefixed name
(`v0.2.0`), so the chart's `appVersion` — the default `image.tag` — is
`v0.2.0`, not `0.2.0`.

The liveness probe is `/health`, readiness and startup are `/ready`; the
startup `failureThreshold` is 60 so a slow first migration does not restart the
pod. The PDB keeps `podDisruptionBudget.minAvailable` API pods during a drain.
The migration Job runs before install/upgrade (`helm.sh/hook`), has
`backoffLimit: 0` and a stable name (`<release>-migrate`), and is deleted on
success, so a second run is not blocked by a finished job.

Upgrade with the same Secret and a new tag, then roll back the release if the
workload does not become ready:

```bash
helm upgrade lares deploy/helm/lares --reuse-values --set image.tag=v0.2.1
helm rollback lares 1
```

The chart sets `runAsNonRoot`, a read-only root filesystem, and drops all
capabilities; a `/tmp` emptyDir is mounted for the interpreter. The CI `helm`
job pins helm and kubeconform, runs `helm lint --strict`, renders defaults and
an existing secret, validates the output with `kubeconform -strict`, and runs
`tests/test_helm_chart.py`.

## Binding

The bind host resolves as **`--host` > `LARES_HOST` > `127.0.0.1`**. `--host`
has no default, so an absent flag defers to the environment; when neither is set
the loopback default applies. An explicit `--host ""` still falls back to
`LARES_HOST` (then `127.0.0.1`), but `LARES_HOST=""` on its own is not replaced
by the default: it resolves to the empty host and is refused by the guard.

The bind host is decided on the **resolved** addresses, never on the string.
Loopback requires every address to be inside `127.0.0.0/8`; `::ffff:127.0.0.1`
is normalised to `127.0.0.1` and allowed (`localhost` is judged by its resolved
set). Two sets are refused as `UnsupportedBindFamily` with rc 2: one whose
resolved set has no IPv4 address at all — `::1`, `::`, or a name that resolves
only to IPv6 — and one that holds a non-loopback IPv6 entry even when an IPv4
loopback address is also present, because the listener is `AF_INET` and skipping
that entry would accept a set it cannot bind. The remedy is an IPv4 loopback
address such as `127.0.0.1`, or a name that resolves to one. A resolved set that
also holds a public IPv4 address (`8.8.8.8`, `::ffff:8.8.8.8`) is refused as
exposure instead — it is not loopback, so the DSAR endpoints would be reachable
without credentials — whatever order the resolver returns those entries in, and
that class is the only one `--allow-unauthenticated-public` can override: it
never turns an `UnsupportedBindFamily` refusal into a start.
`0.0.0.0` and any name that resolves off-box are not loopback, and a resolution
failure fails closed. `""` and `None` are refused **before** resolution: they
reach `bind()` as the wildcard, and `getaddrinfo("")` fails on its own.

Loopback without auth starts silently. A non-loopback host with no
authentication exits nonzero with the exposure on stderr (`--token`,
`LARES_TOKEN` or `LARES_AUTH_SECRET` configure auth);
`--allow-unauthenticated-public` opts in and prints one warning line naming the
flag, the host and the open endpoints. The guard runs where the bind is decided,
so library callers and the CLI hit the same check. IPv6 binds are out of scope:
`address_family` stays `AF_INET`, so an IPv6-only host (`::1`, `::`) is refused
explicitly with rc 2 and a message naming the host and the family, and IPv4-mapped
addresses are normalised to their IPv4 form before the bind.

## Authentication

- Static token: set `LARES_TOKEN`, send `Authorization: Bearer <token>`. It is
  an admin principal.
- GitHub console login is opt-in. Any GitHub account that can reach the site
  can provision a tenant and spend model budget. Restrict access at the edge
  before enabling a private deployment. Register a lowercase callback host
  without the default port. Configure all three GitHub settings and the
  signing secret above. Register `<origin>/auth/github/callback` with GitHub.
  Exclude OAuth query strings from logs. Preserve Origin, Cookie and
  X-Lares-Session, disable proxy caching and avoid injected bearer credentials.
  Reserve `gh_<numeric GitHub ID>` tenants for private member accounts.
  Use one process. Login flows and sessions live in memory and expire on
  restart, after ten minutes for pending flows or eight hours for sessions.
  A shared session store is required before scaling to multiple processes.
- Sessions: set `LARES_AUTH_SECRET`, then call `POST /v1/auth/session` with an
  already authenticated principal (the static operator token, a valid session,
  or an OIDC token) after your real identity check. The returned token is sent
  as `Authorization: Bearer <token>`.
- Session claims include `tenant_id` and `roles`. A member may only reissue for
  its own subject, in its own tenant, with roles it already holds. The static
  operator and admin principals may cross tenants or subjects; every privileged
  issuance is recorded as `auth.session.issued` with the actor and target.
- An unauthenticated caller cannot mint a session, including a default-tenant
  one.
- Characters and conversations are tenant-scoped; cross-tenant reads return
  `404`.

### Scoped API keys

`lares keys create --scopes memory:read --ttl 86400` mints a key shown once and
stored only as a scrypt digest; after the deadline auth answers `401 key_expired`
(distinct from `invalid_key` and `key_revoked`). `lares keys rotate --prefix <p>
--overlap 3600` stores the replacement first, then keeps the predecessor valid
for one hour (`--overlap 0` revokes immediately).

`world:read` is the scope for `GET /v1/worlds/:worldId/facts` (#30): a key that
may chat does not inherit the operator's view of a world bible, whose rows
include `private` and `secret` fact text. A session principal needs the `admin`
role for the same route, and a world in another tenant answers `404`.

**Who may mint keys: the CLI, and that is admin by construction.** There is no
separate admin principal in v1 — `lares keys …` runs in the operator's own shell
with the database credentials, so a `--user`-style check would be an `if` that
cannot be enforced. Treat shell access to the database as key-management access,
and give it only to people who may already read every memory in the tenant. The
HTTP surface intentionally exposes no key-management route; a guard test fails
if one appears before its caller auth is decided (`tests/test_serve_auth.py`,
`test_the_http_surface_has_no_key_management_route`).

**Keys travel in one place: `Authorization: Bearer lares_…`.** A key in the query
string (`?token=`, `?api_key=`, `?key=`) is refused with `400
key_in_query_string` rather than accepted, because URLs are logged by proxies,
kept in shell history and shared in bug reports. A deployment that cannot
authenticate keys at all (an in-memory repository keeps no `api_keys` table)
refuses a presented `lares_` key with a named `401` instead of serving it as the
local admin: a credential that is shown must never buy less identity than no
credential. Non-key bearer tokens (the OpenAI SDK's `api_key=…` string) stay on
the local-admin path.

> **Upgrade note (#19) — release blocker.** Deployments upgrading across the
> principal-bound session fix MUST rotate `LARES_AUTH_SECRET` (and any
> previously exposed `LARES_TOKEN`) in the same release window. Pre-fix
> stateless tokens stay valid until rotation; the code cannot revoke them.
> Owner: deployment operator (Owner). No team-side rotation.

Rotate secrets by restarting with the new value; old session tokens expire.

## Rate limits and idempotency

- The in-process token bucket is per bearer token or client IP.
- Payment writes should always send `Idempotency-Key`.
- For multiple instances, move both to Redis before scaling horizontally.

## Admission control (shedding)

`#60` bounds the work a saturated service accepts instead of queueing it. Two
halves answer the same question on the same path — the model turn:

- a global in-flight cap (`LARES_MAX_INFLIGHT`) with a per-tenant share
  (`LARES_TENANT_SHARE`); a turn that cannot take a slot is refused at once,
  because one that waits for a slot has already failed slowly;
- a saturation gate: three consecutive turns at or above `LARES_SHED_LATENCY`
  narrow the cap to `LARES_SHED_FRACTION` of itself, so one cold start or one
  large prompt is an outlier rather than an outage. It is restored only after
  the newest observation has stayed below the threshold for
  `LARES_SHED_COOLDOWN` seconds on the service clock. The cooldown is time,
  not sample count: a quiet tenant reopens once the seconds pass, however few
  turns it records. Any at-or-above sample restarts that cooldown, so a gate
  cannot reopen on a clock that started before the last slow turn.

Every route that spends a model turn passes admission: `POST
/v1/conversations/{id}/messages`, `.../regenerate`, the native stream
(`?stream=1`), and both arms of `POST /v1/chat/completions`. Read routes,
`/health`, `/ready` and `/metrics` do not, because shedding a read would hide
data instead of protecting the expensive path.

A refused turn is `429` with `code: "overloaded"`, a `reason` (`global`,
`tenant` or `saturated`), and `retry_after` seconds; the same number is on the
`Retry-After` header. While shedding, the gate's remaining cooldown is the
advice, because a retry before it is refused again by design. Every response
carries `x-lares-degraded: ok|shedding`, and `GET /health` reports
`"degraded": "ok"|"shedding"`, so a dashboard can see the service holding
itself back even while its own request succeeded.

The values are read once at `App` construction. Garbage falls back to the
default, but `inf` and `nan` are refused with `AdmissionConfigError`: `inf`
cannot be an integer cap and `nan >= threshold` is always false, so accepting
them would silently disable the rung.

## Load smoke

```bash
make load
# or against a running server:
python3 scripts/load_test.py --port 8787 --requests 1000 --concurrency 25
```

The default rate limit will produce `429`; set
`LARES_RATE_LIMIT_PER_MINUTE=0` for a capacity-oriented run. This is a smoke, not
a benchmark; use k6, Locust, or vegeta for capacity planning.

## Snapshot backups

```bash
lares backup snapshot --database ./lares.db --out /var/backups/lares
lares backup prune --out /var/backups/lares            # report only
lares backup prune --out /var/backups/lares --prune    # delete
```

A snapshot writes `snapshot.json` and one content-addressed data file
(`snapshot-<sha256>.db`), so the same bytes always land on the same name and a
repeated snapshot costs no new disk. `snapshot.json` is the sole authority.

Pruning is **off by default**; `--prune` or `LARES_BACKUP_PRUNE=1` is required,
and `--dry-run` lists the exact paths it would remove and removes none. A
report-only run (and `--dry-run`) never takes or removes the sweep lock, so it
cannot change the directory at all. A prune refuses to run blind: a missing,
unparsable, or dangling manifest exits non-zero and deletes nothing.

Grace is measured on each file's own mtime, not on a timestamp remembered at
promote time, so a blob promoted moments ago is untouchable for the full window
even when it is already unreferenced. Deletion holds the same lock `snapshot`
publishes under, and each candidate is re-checked immediately before it is
unlinked — the manifest is read again and the file measured again — so a blob a
concurrent snapshot re-promoted after the stat pass is kept.
## Chaos drills

`lares chaos` injects seeded model and repository faults and proves the engine's
invariants hold under them. The outbox drill fails the claim or the commit, then
asserts the event is still pending and the retry delivers it exactly once; a row
marked published without a handler is a lost event. A fault cannot be installed
unless `LARES_CHAOS=1` is set, so a drill cannot run against a deployment by
accident.

```bash
LARES_CHAOS=1 lares chaos run --seed 4
LARES_CHAOS=1 lares chaos run --scenario model_timeout_no_duplicate_turn \
    --seed 13 --json --report chaos.json
LARES_CHAOS=1 lares chaos run --scenario db_failure_no_lost_event --seed 1
```

`--report PATH` also writes the JSON document to `PATH`. An existing file is
overwritten without prompting, so point it at a scratch path unless you mean to
replace the previous artifact; a missing parent directory is an error (`exit 1`)
because the drill never creates directories.

A drill exits `0` only when every scenario passed *and* the fault was actually
exercised: the report carries counters (`model_calls`, `model_errors`,
`assistant_rows`, `db_calls`, `db_errors`, `pending_after_failure`, ...) and a
run that never failed a call is a violation, not a pass. With a fixed seed the
parameters and counters, and therefore the report
fingerprint, are identical between runs; wall-clock durations are the only part
allowed to move.

`model_timeout_no_duplicate_turn` times out the model call and asserts the retry
leaves one user row per turn and exactly one assistant row, on the successful
user turn, with the returned reply identical to the persisted text. No assistant
row may sit on a timed-out turn, and the drill never streams, so no partial
chunk can be persisted. Its broken twin writes the assistant row before the
model answers; the negative tests also move the assistant row onto the timed-out
turn and duplicate a user turn, and each mutant must turn the verdict red.

## Database checks and migrations

```bash
lares db check
lares db repair            # dry run: prints the plan, writes nothing
lares db repair --apply    # writes only the repairable rows
lares db migrate
```

`db check` prints a report: `schema_version` (the version recorded in the
database), `latest_version` (the newest version the running code knows), and
`pending_steps` (`latest_version - schema_version`, never negative), plus
`outbox_tables` — the outbox tables that exist — and the table counts in
`stats`. `migrations` lists one `{version, checksum}` per recorded step with a
verdict: `ok` (the digest matches the SQL this code would run), `drift` (the
digest differs, or the value is empty) or `unverified` (a row recorded before
the checksum column existed, so its digest is `NULL`). Drift prints one stderr
line per row and never repairs or aborts. `db migrate` is idempotent and also
runs at startup. Back up before a migration in production.

`db repair` never opens through the auto-migrating factory: the dry run opens
the database read-only (`PRAGMA query_only=ON`) and refuses a path that does
not exist instead of creating one, so a report can never alter the database it
reports on. It fixes exactly two things and never guesses: a *missing row* for
a step below the highest recorded version, and a *stale checksum* when the
stored digest is one this code shipped before (the frozen `HISTORICAL_CHECKSUMS`
table). Anything else — an unknown version, or a checksum that was never
shipped — is reported with the file and line that owns the rule and exits `1`.
A step above the highest recorded version is reported as `pending_step` and is
never repaired: recording a ledger row without running its SQL would make
`db check` claim a schema the database does not have, so `db migrate` owns it
(this also covers a lost highest row, which the ledger cannot tell apart from a
step that was never applied). The dry run exits `3` when drift exists or a
step is pending, so a monitoring gate can alert on it. `--apply` is opt-in,
opens writable without migrating, and never rewrites the schema — only the
ledger rows.

SQLite moved the outbox tables into a versioned step in v8 (#105). Postgres
keeps its own forward-only migration list, and its v8 step now creates the same
`outbox`, `idx_outbox_pending` and `outbox_consumers` objects with the same
`CREATE TABLE IF NOT EXISTS` semantics. A database built by the old flat
baseline already has those tables and no v8 row; the next open records v8 only
after the step's post-check proves both tables exist. Both adapters are
forward-only; there is no downgrade path.

## Doctor

`lares doctor` answers "is this deployment healthy" in one command. It runs
nine checks, one line each, and never creates, migrates, or repairs anything:

```
ok    database   sqlite reachable
ok    schema     version 8 of 8, nothing pending
ok    drift      8 applied steps match their recorded digests
ok    clock      within 0.2s of the database clock
ok    disk       728.6 GiB free under /srv/lares
warn  model      not configured: LARES_MODEL_BASE_URL unset, no call made
ok    embedding  dimension 256, provider unset (lexical fallback)
ok    auth       open: no token, auth secret, or oidc issuer configured
ok    billing    no stripe key configured, billing disabled
```

Line format is `ok|warn|fail  <check>  <detail>`. `--json` prints one document
instead, `{"checks": [{"name", "status", "detail"}], "ok": bool}`.

| check | what it proves |
| --- | --- |
| `database` | the store opens and answers `SELECT 1`; a missing SQLite file is `warn not initialised`, not a fail and not a side effect |
| `schema` | recorded version against the version this code knows, with the pending steps named |
| `drift` | the `#224` verdict per recorded step: any `drift` fails, a legacy `unverified` row warns |
| `clock` | local clock against the database clock; `> 2 s` warns, `> 30 s` fails (token-bucket refill and lease expiry both assume the two agree) |
| `disk` | free space under the database path; under 1 GiB warns |
| `model` | a provider is configured — never a network call |
| `embedding` | the dimension is positive; the provider is optional, lexical fallback when unset |
| `auth` | which mode is on: token, auth secret, OIDC, or explicitly open. Never prints a token, prefix, or hash |
| `billing` | when a Stripe key is configured, the price book loads |

Exit code is `0` when no check failed, `1` when any check is `fail`, and `2` on
a usage error. `warn` never changes the exit code. Each check is isolated: point
`LARES_DATABASE_URL` at a directory and only the `database` line fails, the
other eight still print. Use it before an upgrade and after a restore.

## Scheduler

The proactive scheduler is a separate worker:

```bash
lares schedule --once
lares schedule --interval 300 --min-idle 86400
```

It scans conversations, finds ones idle longer than `--min-idle`, evaluates a
`check_in` candidate through the normal policy, and records the decision in
`proactive_events`. Delivery is a separate adapter.

Pass `--timezone America/New_York` (or any IANA name) to evaluate quiet hours in
the user's local time; it wins over `--tz-offset`. A host without system tzdata
falls back to the fixed offset and the tick reports
`timezone_source="offset-fallback"` rather than failing. In timezone mode a tick
is idempotent per `(conversation, local window)` and jitters within the first
five minutes of the allowed window, so a restart or a second replica does not
double-send. An unknown zone exits `2` and names the rejected zone.

## Worker

The durable worker processes the `jobs` table:

```bash
lares worker --once
lares worker --interval 5 --lease 300 --retry-delay 60
```

Handlers: `proactive.tick` and `extraction.apply`. Jobs have `pending`,
`running`, `done`, and `dead` states, an attempt counter, a lease, and a
retry delay. `dead` is terminal: the job exhausted `max_attempts`, and it keeps
its payload, its `last_error`, the full `attempt_errors` list, and `dead_at`.
Inspect and replay them deliberately:

```
lares jobs dead [--tenant <id>] [--limit 50] [--json]
lares jobs replay --dead [--tenant <id>] [--limit 50]
```

`replay` refuses to run without `--dead`: a verb that silently accepted live
jobs would let one mistyped command reset a queue that is working. A replay
resets `attempts` to `0` and keeps `attempt_errors`, so the history that
justified the replay survives it. Run one worker per queue; with multiple workers use Postgres and
short leases.

`v16` adds a declared `priority` (default `0`) and **bounded aging**: a pending
job's effective priority is its declared value plus one point per
`LARES_QUEUE_AGING_SECONDS` it has waited, capped at `LARES_QUEUE_AGING_CAP`.
`LARES_QUEUE_BATCH` (default 10) is how many **distinct tenants** one claim
rotation serves before it restarts — not how many jobs a tick may claim, which
is the worker's `max_jobs` (default 100) and is unchanged by this knob. Inside
one rotation a tenant that has already been served is skipped, so a tenant
holding a hundred jobs cannot fill it while another tenant's single job waits;
with a single-tenant backlog a rotation is therefore one claim, and the tick
keeps going to `max_jobs`. When only served tenants remain, a new rotation
starts rather than the tick ending early.

`LARES_QUEUE_DRR` (default on, and only once the database is at `v17`) layers
persisted tenant deficits under that rotation: `queue_tenants` holds one row per
tenant, each rotation hands every tenant with pending work one credit, and each
claim spends one. A tenant that has just been served therefore ranks behind a
tenant that has not, across tick boundaries and across processes — the rotation
only remembers one batch, the table remembers the debt. The balance is clamped
at zero and never banks past it, and a tenant's row is dropped as soon as it has
no pending work — the debt belongs to the backlog, not to the tenant forever. So
this is fairness (a tenant cannot be starved by another's backlog) and not a
throughput mechanism: it buys no extra claims, and `max_jobs` still bounds the
tick. Set `LARES_QUEUE_DRR=0` to fall back to
the pure rotation; dropping the table loses fairness, never work.
The cap is what keeps priority meaningful — without it every backlog eventually
outranks a fresh urgent job. Queue a job with
`JobQueue.enqueue(..., priority=5)`; an empty or default priority reproduces
the pre-`v16` FIFO order exactly. `job_stats()` reports `pending`, `running`,
`done`, `failed`, plus `priority:<n>` and `tenant:<id>` depths.

Compose profile:

```bash
docker compose --profile postgres --profile worker up
```

## Age assurance

- A verification is one `age_verification` event holding `{user_id, result,
  method, evidence_sha256, verified_at, expires_at, min_age, matrix_version}`;
  raw evidence, a birth date, a document, and a name are never stored. A record
  written before `min_age` existed still reads but can never open adult features.
- Bump the packaged matrix `version` when a row changes; unknown countries take
  the composed strictest pair (highest `min_age`, highest `required_level`). Teen
  deployments build `Policy(teen=True)`: the sexual screen stays on, and `quiet`
  widens to 21:00-08:00 - a window that cannot be widened into one is replaced
  by it.
- Rollback: revert the commit - no migration, no schema change, existing rows
  stay readable. Change a requirement as a new matrix `version`, never in place.

## Metrics and logs

- `GET /health` is liveness; `GET /ready` returns `ready`, `degraded`, or
  `not_ready` with a per-check object: `repository`, `keyring`, `cipher`,
  `extraction`, `outbox`, and `mode`. A configured-but-missing key directory, a
  staged shred, dead-lettered outbox rows, outbox lag over
  `LARES_OUTBOX_LAG_WARN_SECONDS` (default 300), an unwired `LARES_CIPHER`, or
  `LARES_MODE=distributed` on a process-local repository marks the process
  `degraded` rather than hiding the gap; on SQLite with a file path or on
  Postgres the `mode` check is `ok`, because replay frames and idempotency
  leases live where another process can reach them. Only a failing repository
  is `not_ready`, and that 503 carries the same `checks` object with
  `repository.status: not_ready` (the `outbox` row is `not_ready` as well,
  because it cannot be evaluated without the repository).
  `LARES_OUTBOX_MAX_ATTEMPTS` is the dispatcher budget `/ready` counts dead
  letters against: set it to the same value as
  `lares outbox --max-attempts` (default 5), or a row the worker will never
  claim again reads as merely pending. A non-numeric
  `LARES_OUTBOX_LAG_WARN_SECONDS` / `LARES_OUTBOX_MAX_ATTEMPTS` falls back to
  the default and marks the `outbox` row `degraded`; it never turns `/ready`
  into a 500.
- `GET /metrics` returns Prometheus text. It needs no credential (it is answered
  before routing), so the queue aggregates are read through a **one-second
  snapshot** (#380): two scrapes inside that window answer from the same read,
  which caps what an anonymous `curl` loop can cost. Counters written by real
  requests are not cached, so traffic still shows up immediately; depth and
  pending age can be up to one second old, which is inside every standard
  scrape interval. `LARES_QUEUE_DRR` and the rest of the payload are unchanged.
- `lares audit jobs [--tenant <id>] [--json]` is the human form of the queue:
  depth per state, pending depth per priority, the oldest pending wait, and the
  dead-letter count. `--tenant` narrows every number, including the dead-letter
  count; `--json` is key-sorted so two runs can be diffed.
- Logs are JSON lines with `request_id`, `level`, `logger`, and `message`.
- Access logs include method, path, status, duration, and remote address; they
  do not include message bodies or tokens.
- Correlate with the `X-Request-Id` response header.
- Model health series:
  - `lares_model_failures_total` — failed upstream attempts;
  - `lares_model_retries_total` — retries scheduled by the retrying gateway;
  - `lares_model_fallback_total` — requests handed to the secondary provider;
  - `lares_stream_ttft_seconds` — time to first streamed token, labelled by
    engine;
  - `lares_stream_errors_total` — streams that failed before completion;
  - `lares_stream_finalize_errors_total` — a stream that failed and whose
    settlement also failed, so the partial turn was not stored;
  - `lares_embedding_failures_total` — embedding provider errors; three
    consecutive failures open a 60s circuit and retrieval falls back to
    keywords.
- Latency histograms (`#627`): every series below renders `_bucket`, `_sum`,
  and `_count`, so `histogram_quantile(0.95, ...)` is a real quantile rather
  than an average of a summary.
  - `lares_request_latency_seconds{method,route}` — one request, labelled by
    the bounded route template (`unmatched` for an unknown shape), so a client
    cannot mint a series with an id;
  - `lares_retrieval_latency_seconds` — one memory retrieval, including the
    warm-cache path;
  - `lares_audit_query_latency_seconds` — one `/v1/admin/audit` page;
  - `lares_request_errors_total{route,status_class="4xx|5xx"}` — failed
    requests by route class. The `method` label is also bounded to the known
    HTTP verbs (`other` otherwise), so neither label is caller-mintable.
- Stream resume series (`#625`):
  - `lares_stream_resumes_total` — resume requests answered by the local or
    shared replay window;
  - `lares_stream_gaps_total` — resumes answered with `stream_gap` because the
    frames were evicted or trimmed; the reply itself is still fetchable from
    the conversation messages route, so this is a UX counter, not data loss.
- Idempotency series (`#625`):
  - `lares_idempotency_replays_total` — requests answered from a stored
    response instead of running again;
  - `lares_idempotency_conflicts_total` — requests refused with `409` because
    the key was reused for a different request or its lease is still held;
    a sustained rise means clients are not reusing one key per operation.
- Crisis series (`#628`):
  - `lares_crisis_escalations_total{severity="support|imminent"}` — self-harm
    turns routed to the fixed crisis reply. A sustained rise is a product and
    staffing signal, not an error. Page on `handoff_required` via the
    `crisis.escalated` webhook, not on this counter: the counter has no
    per-incident identity and is not durable across restarts.
- Usage ledger series (only with `LARES_USAGE_LEDGER=1`):
  - `lares_tokens_total` — prompt/completion tokens, labelled `kind` and
    `model`; `model` is bounded to the price book's keys and any unpriced
    provider name collapses to `*`, so an upstream cannot mint label values;
  - `lares_cost_micros_total` — integer micro-cost, labelled `model` on the same
    bounded values. Tenant identity is **not** a metric label: `/metrics` is
    unauthenticated, so per-tenant spend is read from the ledger rows (`tenant_id`
    there), never scraped from this series;
  - `lares_usage_estimated_total` — rows priced from a local estimate because
    the provider omitted usage or the client disconnected before the final
    usage chunk;
  - `lares_usage_ledger_failures_total` — best-effort writes that did not land;
    alert on any sustained increase, since the turn itself still succeeds.
- Queue series (`#58`, computed from the jobs table at each scrape):
  - `lares_queue_depth{state="..."}` — rows per state (`pending`, `running`,
    `done`, and `dead` once dead letters are present). Only `pending` is
    backlog; a `running` job is being worked and a `done` one is history, so
    summing all four is not a queue length;
  - `lares_queue_depth{priority="<n>",state="pending"}` — pending depth per
    priority level. A level that drains loses its series entirely rather than
    reporting a final `0`, so a missing series means "nothing waiting" and a
    stale `0` cannot be mistaken for a live queue;
  - `lares_oldest_job_age_seconds` — age of the oldest pending job, `0` when
    the queue is empty. An age, not a timestamp: a dashboard cannot subtract.
    Kept as its own series because a deep queue that is moving and a shallow
    queue that is stuck look identical on depth alone;
  - `lares_dead_letter_depth` — rows that exhausted their attempts and wait for
    `lares jobs replay --dead`. Anything above `0` is work that will never
    finish on its own;
  - `lares_claim_latency_seconds` — how long a claimed job waited between
    enqueue and claim, as a summary (`_sum` and `_count`, so a rate and a mean
    are derivable). A gauge would keep only the last job's wait and hide the
    distribution, which is the number that tells a slow queue from a deep one;
  - `lares_queue_metrics_failed_total` — scrapes that could not read the
    repository. `/metrics` answers `200` regardless: a database hiccup must not
    take down the collector's view of the whole process. Alert on a sustained
    increase, because while it rises the queue series are the previous scrape.
  - Tenant identity is **not** a label here either, for the same reason as the
    usage ledger: `/metrics` is unauthenticated and `tenant_id` is caller-chosen,
    so per-tenant depth is asked for with `lares jobs dead --tenant <id>` (or
    `lares jobs replay --dead --tenant <id>`), never enumerated by a scrape.
- Budget series (only with a configured limit):
  - `lares_budget_rejections_total` — turns refused with `402 quota_exceeded`,
    labelled `scope` (`tenant` or `character`);
  - `lares_budget_observe_exceeded_total` — over-limit turns that were allowed
    in `observe` mode, labelled `scope`; use this to size limits before
    switching to `reject`.

- Turn-provenance series (local store):
  - `lares_trace_spans_total` — spans recorded, labelled by the bounded span
    name;
  - `lares_trace_dropped_total` — spans or rows dropped by `span_cap`,
    `size_cap`, `usage_summary`, `write_failed` (the store write raised, which
    includes a raising erase guard), `conversation_erased` (the conversation
    was erased during the turn), `user_erased` (a conversation-less trace
    began under a subject erased before it was written), `export_queue` (the exporter's queue was
    full), `export_failed` (the export raised), or `finish_failed` (the
    collector could not finish for a reason other than its store write);
    sustained drops mean the trace is losing evidence. A broken counter is
    swallowed and loses no row.
- The alert rules and dashboard are checked in:
  - `ops/prometheus/lares.rules.yml` — the SLO alerts;
  - `ops/grafana/lares-overview.json` — request, error, retrieval, audit,
    TTFT, queue-age, and cipher panels.
  `tests/test_observability_assets.py` fails when a panel target or alert
  expression references a metric the code never emits, when an alert has no
  severity/`for`, or when an alert has no runbook section below.

## SLO reports (P58, #61)

`lares slo report` evaluates one `/metrics` snapshot against
`lares/policies/slo.json`; `lares slo check --fail-on-burn` exits 1 when an SLI
is burning or has no data, so a release job cannot pass on a blank scrape. The
tier objectives and the PromQL are in `docs/SLO.md`.

`lares probe [--base-url URL] [--json]` runs a scripted readiness, character,
conversation, chat, memory write/read and proactive decision against the served
deployment, timing each step. It uses `LARES_PROBE_TOKEN` (or `--token`) from a
dedicated probe tenant and never prints the token. Every request is bounded by
`--timeout` (default 5s), so a dead host fails at the first step and names it
instead of hanging a release job. A 2xx whose body is missing an expected key
fails the step that read it (`character`, `conversation`, `chat`,
`memory-write`, `memory-read`) with the exception and the missing key in the
detail, so a version-skewed deployment reports a name, not a traceback. Any
userinfo in `--base-url` is stripped before the URL is echoed, in text and in
`--json`. The probe does not clean up: every run leaves one character, one
conversation, one memory and one proactive decision in the probe tenant, so
that tenant is expected to grow.

The burn alerts are `ops/prometheus/slo.rules.yml`: a fast 1h burn at 14.4x the
standard budget and a slow 6h burn at 6x, the latter reported only while the
1h rate is below the fast threshold. The enterprise objective overrides the
expressions with its own rule file.

## Alert runbook

Each alert names the operator action. A missing section fails the
observability test, so an alert cannot be added without its step.

### LaresHighRequestLatency

Read the `route` label. A single slow route is a code or query problem; every
route is capacity, a slow model, or a slow database. Compare with
`lares_retrieval_latency_seconds` before shedding traffic; if the service is
already shedding (`lares_shed_total`), add capacity or reduce the per-tenant
rate limit instead of raising the timeout.

### LaresHighErrorRate

Read `status_class`. A 5xx spike points at the service, the model gateway, or
the store; a 4xx spike points at clients or a bad deploy of the contract. Check
the `X-Request-Id` in the access log, then the model failure and fallback
series. This is an error-budget burn: page the on-call.

### LaresRetrievalSlow

Retrieval is over the SLO while requests may still be inside theirs. Check the
embedding provider and its circuit (`lares_embedding_failures_total`), then
the memory store. If the provider is open, retrieval falls back to keywords;
the turn stays correct but slower, so fix the provider rather than the timeout.

### LaresAuditSlow

The audit page is a read on the ledger. Check for a missing index after a
migration, a long-running transaction holding locks, or an export sharing the
database. Do not widen the page size to make p95 look better; the admin UI
already pages.

### LaresQueueBacklog

The oldest pending job is more than five minutes old. Check
`lares_queue_depth{state="pending"}` by priority and whether the worker is
alive. Scale workers for a deep, moving queue; for a shallow, stuck one inspect
the claim path and the model provider instead.

### LaresDeadLetters

Any dead-letter row needs a human. Run `lares jobs dead` to read the failures,
fix the cause, then `lares jobs replay --dead`. A dead-letter row is not retried
automatically, so silence here means the queue is lying about progress.

### LaresSloFastBurn

The one-hour error ratio is above 14.4x the standard budget (2% of the 30-day
budget in one hour). Read `status_class`: a 5xx spike points at the service,
the model gateway, or the store. Check the deploy and the request ids, then
shed traffic only if the error is capacity-driven.

### LaresSloSlowBurn

The six-hour error ratio is above 6x the budget (5% in six hours) while the
one-hour rate is quiet. This is a sustained leak rather than a spike: compare
the failing route with `lares_request_errors_total{route=...}`, then fix the
provider or the query before the budget is gone.

### LaresInsecureCipher

`DevCipher` handled traffic. It frames values but does not encrypt them; treat
the deployment as plaintext until it is fixed. Set `LARES_CIPHER=aead` with the
`crypto` extra and a provisioned `LARES_KEY_DIR`, then restart. Do not silence
the alert.

### LaresEmbeddingFailures

The embedding call failed at least once in the window. Check credentials,
quota, and the upstream status. Three consecutive failures open the circuit and
retrieval falls back to keywords, so a sustained alert means recall is running
degraded even though requests succeed.


## PII redaction (P45)

`lares.pii` is a stdlib-only, deterministic detector for five classes: `email`,
`phone` (E.164 and CJK), `card` (Luhn-validated), `gov_id` (US SSN and CN
resident id with checksum), and `iban`. Input is NFKC-normalised and zero-width
characters are stripped before matching, so full-width and obfuscated variants
are caught; every span is mapped back to the original string.

The versioned policy is `lares/policies/pii.json`:

| Surface | Mode | Result |
|---|---|---|
| `logs` | drop | `[redacted:email]` |
| `traces` | tail | `[redacted:card:1111]` (last four characters) |
| `exports` | keep | original value plus the detected classes for consent handling |

`lares.observability.JsonFormatter` applies the `logs` policy to the message,
every nested log field, and the formatted exception before the JSON line is
serialised. Call sites do not change: every existing `log_event(...)` is
covered. `lares.tracing` applies the `traces` policy to span names and
attributes, on top of the older secret/e-mail/phone rules, so a span attribute
keeps at most the last four characters of a card, government id, or IBAN.

`lares audit pii` is a **post-hoc scanner, not a guarantee**. It runs the same
detectors over data that was already emitted and prints residual counts per
class; the exit status is `1` when anything remains.

```sh
# Scan a JSONL access/application log (stdin is the default).
lares audit pii --surface logs --input /var/log/lares.jsonl --since 2026-12-01

# Scan stored turn traces (span attributes and prompt previews).
lares audit pii --surface traces --since 2026-12-01 --json

# Re-measure the committed corpora: recall per class and false-positive rate.
lares audit pii --corpus
```

The scanner never prints the matched value or the field that contained it, only
the class and a count, so an audit run does not become a new place PII is
printed. The committed corpora are
`tests/fixtures/pii_positive.jsonl` (per-class recall) and
`tests/fixtures/pii_benign.jsonl` (order numbers, fictional 555 numbers,
timestamps, ISO dates, and near-miss checksums); `--corpus` fails below 95%
recall for any class or at 2% false positives or above.

Detection is regular-expression and checksum work only: no model call, no
network, and no new dependency. It is layered detection, not a guarantee.
Memory `pii_classes` tagging, proactive exclusion, per-tenant HMAC tokenisation
with break-glass access, outbound prompt redaction, and DSAR coverage of PII
classes are the follow-ups on the same card; this slice does not change the
schema.

## Model provider

The deterministic gateway is used unless `LARES_MODEL_BASE_URL` and
`LARES_MODEL_API_KEY` are set. The gateway speaks the OpenAI chat-completions
shape, so DeepSeek, vLLM, Ollama, MiniMax-compatible endpoints, and others work.

### Output budget and truncation

`LARES_MODEL_MAX_TOKENS` (default `2048`) is the output budget for one reply.
The old hard-coded 512-token cap cut long answers without a signal; the budget
is now configurable and passed to both the primary and fallback providers.

Every call is checked for a terminal `finish_reason`. A provider that stops
with `finish_reason: "length"` is reported as `model_truncated` (HTTP 502 on the
blocking route, `event: error` on the native stream) and is never stored as a
finished turn. A stream that ends without `[DONE]` or a terminal
`finish_reason` is `stream_incomplete`; a provider-side `content_filter` is
`model_filtered`. The partial text is still streamed and billed, so a client
can show it and offer a retry instead of pretending the answer is complete.

Raise the budget for a persona that legitimately writes long answers. Do not
suppress the code: a truncated turn is a content defect, not a transport
hiccup, and retrying it with the same budget produces the same cut.

### Finishing a cut reply: `LARES_MODEL_CONTINUATIONS`

`LARES_MODEL_CONTINUATIONS` (default `0`, maximum `8`) opts into bounded
continuation. When a provider stops with `finish_reason: "length"`, the
gateway sends one more request with the partial reply in history and a narrow
“continue from exactly here” instruction, and appends the new segment. The
assembled text is returned to the service as one reply, so screening,
attribution, persistence, and the usage ledger are unchanged. Each unit is one
extra provider call and the total output can reach `(n + 1) ×
LARES_MODEL_MAX_TOKENS`; the default is off so a deployment pays only when it
asks for this.

If the continuation is still cut, the turn fails as `model_truncated` with the
whole partial answer attached and is stored as `partial` (P07d-2). An empty
segment is never continued: a provider that ignores the instruction would
otherwise spend the budget in a loop.

The replay record describes the turn, not the helper call: `prompt_text` keeps
the prompt the user's turn assembled and `output_text` is the assembled reply,
so `replay run` reconstructs the question that produced the answer rather than
the “continue” instruction. Token usage is summed across every call that
answered, and `model` is the id of the call that answered last.

Under `LARES_CONTEXT_BUDGET_TOKENS`, the partial reply is the newest history
turn and the allocator never spends it: the re-ask always carries the text it is
finishing, even when that turn alone exceeds the budget (`context_over_budget`
records the overflow the way it does for the persona). Dropping it would send
“continue from where you stopped” with nothing to continue, and the model would
start over — `partial` followed by a whole second answer, worse than the
truncation this feature replaces.

Retry skips a cut (`ModelTruncated.retryable = False`), because the same
provider with the same budget cuts in the same place. A configured fallback is
still tried: a different provider may not cut at all, so the turn answers from
the secondary with the original prompt and the primary's partial segments are
dropped. The `model_truncated` error is only reported when no provider answers.

### Preflight: `lares model check`

`lares doctor` reports whether a provider is configured, not whether it answers.
`lares model check` sends one 32-token completion and reports the result, so a
wrong key, an unknown model id, a blocked egress path, or an exhausted quota is
found before a user does:

```bash
lares model check          # ok  model  deepseek-chat -> deepseek-chat  312ms
lares model check --json   # the same facts, machine-readable
```

Exit codes: `0` the provider answered, `1` it answered with an error, `2` no
provider is configured. The result names the likely cause without printing the
key: a `401`/`403` points at `LARES_MODEL_API_KEY`, a `404` at
`LARES_MODEL_NAME`, a `402` at quota, and a connection failure at
`LARES_MODEL_BASE_URL` and outbound connectivity. The same hints are attached
to upstream errors, so the runbook and the message agree.

### Production: refuse the demo

The deterministic gateway is a local plaything, not a companion: it answers
from a template with no provider. Set `LARES_MODEL_REQUIRED=1` in a production
environment so `lares serve` exits `2` with a sentence instead of serving the
demo when `LARES_MODEL_BASE_URL`/`LARES_MODEL_API_KEY` are missing. Fixture
replay (`LARES_FIXTURE_MODE=replay`) counts as a provider for this check, so an
offline drill still starts. `/ready` reports the same condition as
`checks.model: not_ready` when an app is constructed directly with the demo
gateway, so a health probe cannot call a demo healthy.

A *partial* provider configuration always fails, required or not: setting only
one of `LARES_MODEL_BASE_URL`/`LARES_MODEL_API_KEY`, or only one of the
`LARES_MODEL_FALLBACK_*` pair, is treated as a typo rather than a request for
the deterministic path.

### Stream liveness

A provider can think for longer than a proxy's idle timeout. While the native
stream waits for a frame, the server writes an SSE comment
(`: keepalive`) every 15 seconds. Comments carry no event or data, so the
console and every SSE client ignore them, but the socket is never silent long
enough for an intermediary to close it as dead. The comment is not replayed on
reconnect and is not a substitute for the `done` frame: a client still needs
`done` or `error` to know the turn ended.

Semantic retrieval is independent: without `LARES_EMBEDDING_*` the deterministic
hash embedder keeps vectors offline; with them the service calls
`POST {base}/embeddings`. Provider failures never break chat or retrieval —
scores fall back to keyword relevance. The maintenance pass backfills vectors
for relics written before the provider was configured.

### Embedding model lifecycle

Vectors are stored per `(tenant_id, memory_id, model)`, so a model change
occupies a new row instead of overwriting the old one. Reads — retrieval,
topic matching, and fork copy — pass the active provider's name and only
compare against that model's rows; a vector from an old model is never used as
if it belonged to the new one. The maintenance backfill uses the same rule, so
a swap is repaired on the next pass even without an explicit rebuild.

`lares db reindex` builds the new model's vectors in bounded batches:

```bash
lares db reindex --dry-run          # model, current, and would-reindex counts
lares db reindex --batch 64         # one embedding call and commit per batch
lares db reindex --tenant t1        # one tenant only
```

Reindex is additive and idempotent: it embeds only relics with no row for the
active model, keeps the previous model's rows for rollback, and can be re-run
after an interruption. `--dry-run` writes nothing and exits 0. A provider
error or a response with the wrong number of vectors fails the command; the
relics already embedded stay, so the next run resumes where this one stopped.

The SQLite and in-memory stores scan exactly. Postgres probes for the
`vector` extension once at startup and orders by `<=>` when it is present;
without it the adapter keeps the JSON exact scan and never raises.

Index lifecycle (pgvector only). The stored vector stays JSON text, so the
index is a partial expression index per embedding dimension:

```sql
CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_memory_embeddings_hnsw_1536
ON memory_embeddings USING hnsw (("vector"::vector(1536)) vector_cosine_ops)
WITH (m = 16, ef_construction = 64) WHERE embedding_dim = 1536;
```

`lares db reindex --index` creates it after the rebuild; the read casts to the
same `vector(<dim>)`, so the planner can use the index for that dimension and
model. Knobs:

```bash
lares db reindex --index                      # HNSW, configured dimension
lares db reindex --index --index-kind ivfflat --index-lists 200
```

The DDL above uses the default build knobs. `LARES_EMBEDDING_HNSW_M` and
`LARES_EMBEDDING_HNSW_EF_CONSTRUCTION` change the `WITH (...)` clause on the
next `--index` run; IVFFlat ignores both. `LARES_EMBEDDING_HNSW_EF_SEARCH` is
applied as `SET LOCAL hnsw.ef_search = <n>` in the same transaction as each
pgvector `<=>` scan, so it is transaction-scoped and cannot leak to the next
query on a pooled connection. `LARES_EMBEDDING_HNSW_EF_SEARCH_MAX` is the
adaptive ceiling used by `embeddings verify --adaptive` below; it must be at
least `LARES_EMBEDDING_HNSW_EF_SEARCH`. All four must be positive integers;
`Config.from_env()` fails startup naming the variable otherwise. The HNSW
builder also refuses `m` outside 2..100 and `ef_construction` outside 4..1000.

That is the global index. A large tenant can instead build a tenant-scoped
partial index so its vectors do not share one index with every other tenant.
`--tenant` with `--index` both narrows the reindex and names the index:

```bash
lares db reindex --tenant t1 --index
```

The name is `idx_memory_embeddings_<kind>_<dim>_t<sha256(tenant_id)[:12]>` and
the predicate is `WHERE tenant_id = '<escaped>' AND embedding_dim = <dim>`; the
id is escaped and an empty one is refused. The validity check, the drop of an
invalid build and the report all use that tenant-named index, so building or
retrying one tenant never touches the global index or another tenant's.
Without `--tenant`, `--index` is the global index exactly as before. Whether a
tenant uses its own index is an operator choice: there is no automatic
row-count threshold and no planner heuristic that switches between them.

Check with `EXPLAIN` that the plan can use the index for the tenant (tiny
tables may still choose a sequential scan until they grow):

```sql
EXPLAIN (ANALYZE, BUFFERS)
SELECT memory_id
FROM memory_embeddings e
WHERE e.tenant_id = 't1' AND e.model = 'text-embedding-3-small'
  AND e.embedding_dim = 1536
ORDER BY e.vector::vector(1536) <=> '<query vector>'::vector(1536)
LIMIT 8;
```

Index creation runs outside the adapter lock, and `CONCURRENTLY` keeps reads
available while Postgres builds. A failed or interrupted build leaves an
invalid index; the next `--index` run drops and rebuilds it. A plain Postgres
server (no `vector` extension), SQLite, and the in-memory store report
`mode: json` with `created: false` — they never pretend an ANN index exists.

Rollback is the index alone: `DROP INDEX CONCURRENTLY
idx_memory_embeddings_hnsw_<dim>` (or `_ivfflat_`; add `_t<digest>` for a
tenant index) and stop passing `--index`. Vectors, reads, and the other model's
rows are untouched.

#### Background index build, progress, and abort

`lares db reindex --index --background` reindexes in bounded batches and queues
the ANN build as an `embedding.index_build` job instead of building inline,
printing the job id (`--json` adds `index_job: {id, stage, index}`); without
`--index` it exits 2. `jobs show <id>` reports status and stage/progress/abort;
`jobs abort <id>` requests cooperative abort.

The payload tracks knobs, `index`, `stage`, `progress`, and `abort_requested`
(`queued` 0 -> `building` 10 -> `done` 100, or `aborted`/`failed`). Enqueue
locks on `(dimension, tenant_id, kind)`: pending/running returns the existing
job; the lease keeps two workers apart, and after completion a new job starts.

Abort is cooperative (`jobs abort` exits 2 for non-index jobs): a flag set
before the build writes `stage: aborted`, `progress: 100` untouched; set while
building with `created: true`, the fresh index is dropped (`DROP INDEX
CONCURRENTLY IF EXISTS ...`), payload `stage: aborted`, `dropped: true`;
pre-existing/JSON (`created: false`) is never dropped. Exceptions write `stage:
failed` and re-raise (dead-lettered after one attempt, `jobs replay --dead`);
mid-DDL backend kills are out of scope.

### Retrieval recall gate (P14b-3)

A fast vector store can still be wrong. `make bench-recall` (not wired into a
workflow yet, so run it by hand or through `make ci`) scores the retrieval path
against `tests/fixtures/recall_labels.json`,
a small household world whose neighbours were labelled by a person, not by the
retriever:

```bash
make bench-recall
lares bench recall --baseline benchmarks/recall-baseline.json --json
```

It reports `recall@k`, p50/p95 latency for one query, and the work done
(`candidates_scored_total`, `embedding_calls_total`), then compares them with
`benchmarks/recall-baseline.json`. The gate fails when recall drops by more than
`0.02`, when p95 exceeds `250ms`, or when a query scans more candidates than the
baseline; the ceilings live in the fixture. The fixture runs the deterministic
hash embedder at one frozen instant, so a rerun is byte-identical on any
machine: a failure is a retrieval change, not machine noise.

A label edit changes the fixture digest, and an old baseline is refused instead
of being compared against a different question. Regenerate deliberately with
`lares bench recall --write-baseline benchmarks/recall-baseline.json`, and commit
the fixture, baseline, and code change together so the reviewer can see what
moved.

`lares embeddings verify` proves what the index gave up. It samples stored
vectors evenly and deterministically, asks the adapter for top-k and compares
it with the exact scan (cosine over every row of that tenant and model), and
reports `recall@k`, top-1 agreement and p50/p95 query latency:

```bash
lares embeddings verify                       # every tenant, sample 100, k 10
lares embeddings verify --tenant t1 --sample 500 --k 20
lares embeddings verify --json                # machine-readable report
lares embeddings verify --min-recall 0.98     # exit 1 below the gate
lares embeddings verify --adaptive            # raise ef_search until recall meets the target
lares embeddings verify --adaptive --ef-search 20 --ef-search-max 160
```

`--adaptive` changes the measurement into a search for the smallest query
width that reaches `--min-recall`: each sampled query starts at `--ef-search`
(default `LARES_EMBEDDING_HNSW_EF_SEARCH`) and doubles, capped at
`--ef-search-max` (default `LARES_EMBEDDING_HNSW_EF_SEARCH_MAX`), retrying until
the target is met or the ceiling is reached and keeping the best attempt. A
report adds per-tenant `ef_search_base`, `ef_search_used` (the highest value
any sampled query needed) and `escalations` (sampled queries retried at least
once), plus a top-level `adaptive` flag. Non-pgvector adapters never retry, and
the default non-adaptive mode leaves the existing metrics unchanged. Passing
`--ef-search-max` at or below `--ef-search` exits `2`; supplying `--ef-search`
or `--ef-search-max` without `--adaptive` also exits `2`. The audit view keeps
its current fixed-query behavior.

On SQLite and the in-memory store both paths are the same scan by
construction, and the report still runs and returns `recall: 1.0`, so parity is
measured rather than assumed. Both halves read the same universe: a superseded
or tombstoned relic keeps its vector until the store prunes it, so it is
counted on both sides and `rows` includes it — a soft delete does not move
this number, a prune does. A sampled vector is never its own neighbour: the
report asks for `k + 1` rows and drops the query row, so `top1` is `1.0` only
when the scan agrees about a different row. A tenant with no vectors is
reported as `no_data` and does not fail the gate; run `lares db reindex` first.
A tenant whose only vector is the sampled row itself is `no_data` for the same
reason: there is no neighbour to recall, and reporting `1.0` would hide a
store that can only ever return itself. A reported recall below `--min-recall`
exits `1` and names the tenant, so this is usable as a pre-cutover or scheduled
check. The command never writes.

`lares audit embeddings` is the inventory view beside that gate: it reports the
index mode, vector dimension and embedding model, and how much of the active
corpus actually has a vector for the configured model. Coverage is counted over
active relics (`list_memories(include_all=False)`) while `rows` stays the verify
universe, so a soft-deleted row counts in `rows` and not in `relics`. A tenant
with no active relics is `no_data` with `coverage: null` and never fails
`--min-recall`; a tenant whose coverage is short prints it and the missing
vectors are an operator `lares db reindex`, not a backfill in this command:

```bash
lares audit embeddings                       # every tenant
lares audit embeddings --tenant t1 --sample 500 --k 20
lares audit embeddings --json                # model, index_mode, dim, coverage, recall
lares audit embeddings --min-recall 0.98     # exit 1 below the gate
```

Recall, top-1 and latency reuse `embeddings verify` for the same sample, and
`--tenant` narrows both coverage and recall: the audit resolves ownership
through `get_memories`, because the local adapters treat `list_memories`'
`tenant_id` as a share-binding hint rather than a row filter. Invalid
`--sample`/`--k` exit `2`.


The chat path is synchronous in the reference. Production should stream tokens
from the provider and keep memory extraction asynchronous.

### Usage ledger

Set `LARES_USAGE_LEDGER=1` to record one `usage_records` row per provider
attempt. A retry is a second row; a fallback is priced against the secondary
model that answered. Rows carry integer `cost_micros`, `price_version`,
`estimated`, tenant/user/conversation/turn join keys, and `status`. Unknown
models are still recorded at zero cost so an unpriced model is visible rather
than silently dropped. When a provider reports both cached-token shapes,
`prompt_tokens_details.cached_tokens` wins over `prompt_cache_hit_tokens`; the
two are never summed, so a cache hit is priced once.

Streaming requests ask for `stream_options.include_usage` by default and price
the final usage chunk, so a streamed turn costs the same as the non-streaming
call over the same fixture. Set `LARES_STREAM_INCLUDE_USAGE=false` only for a
provider that rejects the field; those rows stay `estimated=1`. When a provider
hard-rejects only that field with a 400/422, the gateway retries the stream once
without it and remembers the capability for that process. When the client
disconnects mid-stream the provider's final chunk never arrives, so the row
bills the text actually delivered as a documented lower bound (`status="ok"`,
`error_class="client_disconnect"`) instead of dropping the attempt.
A streaming generator belongs to the context that created it. Resuming a
`stream_reply()` generator from another thread -- the next `next()`, or a
`close()` once it has started -- raises `ValueError: ... was created in a
different Context`. That is a `contextvars` limitation of the suspend/resume
machinery, not usage accounting: the attempt is still recorded, as an
`estimated` row with `status = error`, so its spend shows up as an estimate
rather than being silently dropped or billed to another call.

SSE resume (`Last-Event-ID`) works across replicas. The writer keeps a local
window and also writes every frame to `stream_frames`; a replica that never saw
the turn reads it from there and returns the same frames or the same
`stream_gap`. The shared copy applies the same TTL and per-turn cap, pruning on
write, so a gap is a gap on every replica rather than one process disagreeing
with another. A journal write never fails a live stream: the local window still
serves the frame, and the next cross-replica resume reports the truth (404 for
an unknown turn, `stream_gap` for an evicted one). Erasing a subject removes
their frames in the same operation because a frame carries the reply text.

The bounds are deployment settings: `LARES_STREAM_REPLAY_TTL` (default
`300` seconds), `LARES_STREAM_REPLAY_MAX_FRAMES` (default `1024`), and
`LARES_STREAM_REPLAY_MAX_TURNS` (default `64`). The TTL and frame cap also
apply to the shared copy; the turn cap bounds the local window. A TTL at or
below zero, a cap below one, or a non-numeric value fails config loading with
the variable named instead of silently reverting to the default.

Ledger writes are best-effort: a database error increments
`lares_usage_ledger_failures_total` and never fails the user's turn. Reports
read the stored `cost_micros`; a later price-book change never re-prices
history.

Every row also stores the `currency` of the card that priced it. A price card
is keyed by `(model, version)` and carries integer micros per million prompt,
completion, and cached tokens, a lowercase ISO-4217 currency, and an
`effective_at` instant:

```bash
# Publish a card that takes effect at a future instant. Long-running replicas
# load cards at startup; a card already loaded activates at its timestamp
# without another restart.
lares usage price set --model deepseek-chat --version 2026-12-01 \
  --input-per-mtok 300000 --output-per-mtok 1200000 \
  --cached-per-mtok 30000 --currency usd --effective-at 2026-12-01

# Inspect stored cards. Built-in defaults remain the baseline for models with
# no database card, and for instants before a card's effective_at.
lares usage price list
lares usage price list --json
```

Aggregation is per currency: `usage report` and `audit usage` return one row
per `(group, currency)` and one TOTAL line per currency. A window that mixes
currencies has `totals.cost = null` and `totals.currencies` listing them, because
adding 1 USD to 2 GBP is not 3 of anything; use `totals_by_currency` (or the
per-currency TOTAL lines) for real figures. The Stripe export refuses a window
that mixes currencies for the same reason.

A ledger row is priced at its own `created_at` with the newest card at or
before that instant. A card that is only future-dated is not applied early: the
row is zero-priced and stays visible as unpriced. `version` is stamped on the
row, so a report never has to consult today's book.

A published `(model, version)` is immutable: re-writing it with different rates
is refused, because a version label must keep one meaning across replicas and
past reports. Publish a new version to change a rate.

```bash
# One tenant, grouped by model (default), day, provider, status, or character.
lares usage report --tenant acme --from 2026-11-01 --to 2026-11-30 \
  --group-by model

# Machine-readable output for dashboards and invoice checks.
lares usage report --tenant acme --from 2026-11-01 --to 2026-11-30 \
  --group-by character --json

# Every tenant: spend, unbilled (error/rejected) attempts, and the spend that
# still rests on local estimates. Until a provider invoice is reconciled,
# unreconciled_estimated is the amount that can still move. A tenant whose
# ledger holds two currencies prints one row per currency.
lares audit usage --from 2026-11-01 --to 2026-11-30

# Stripe metered export: one event per tenant and UTC month. The identifier is
# stable, so posting the same file twice is deduplicated by Stripe.
lares usage export --from 2026-11-01 --to 2026-11-30 \
  --customers stripe-customers.json --out usage-stripe.json

# Finance CSV with the same rows (and the same totals).
lares usage export --from 2026-11-01 --to 2026-11-30 \
  --customers stripe-customers.json --format csv --out usage.csv
```

The export is a file, not a network call: post each `events` entry to Stripe's
`/v1/billing/meter_events`. `stripe-customers.json` maps tenant id to
`cus_...`; a tenant with spend and no mapping is an error unless
`--allow-missing-customers` is passed, in which case its reconciliation row is
still written without an event. Zero-cost periods are rows without events. The
document checksum covers every field except the checksum itself — `rows`,
`events`, `totals`, the window, `currency`, and `provider` — so an edited file
fails `verify_stripe_export`, including an edited `events[].payload.value` or a
dropped event.

`--from`/`--to` accept `YYYY-MM-DD` (UTC), ISO-8601 timestamps, or epoch
seconds. A date-only `--to` includes that whole UTC day. The export window must
cover whole UTC months: a partial-month `--from`/`--to` is refused (exit 2),
because a meter identifier is keyed on `(tenant, UTC month)` and a partial total
would share that key with the full month, so Stripe would deduplicate the
correct amount away. A month that has not ended yet is never billed: the running
total appears as a reconciliation row with no customer and no identifier, is
listed in the document's `unfinished_periods`, and the CLI prints one warning
line on stderr (exit 0). The whole-month identifier only ever carries a finished
total, so re-running an export for the same window sends the same events.
Aggregation runs in SQL for SQLite and Postgres, so a report never loads the
ledger into the process.

### Invoice reconciliation

`lares usage reconcile` compares a provider invoice with the same ledger
aggregation `usage report` prints. It is read-only and advisory: the ledger is
never rewritten from an invoice, because that would destroy the record of what
was actually billed at the time.

```bash
lares usage reconcile --tenant acme --invoice 2026-11-invoice.csv   --from 2026-11-01 --to 2026-11-30 --tolerance-micros 0
```

The unit of comparison is `(tenant, currency, model)`, never a grand total, so
two errors of opposite sign in two models cannot cancel into a pass. The ledger
side is exactly one `usage_totals(..., group_by="model")` read.

A date-only `--to` names a whole UTC day, so the reconciled period is half-open:
`--from 2026-11-01 --to 2026-11-30` is
`[2026-11-01T00:00:00Z, 2026-12-01T00:00:00Z)`, and a monthly invoice that
writes `period_end` as `2026-12-01T00:00:00Z` matches it. An explicit timestamp
bound is used as the exact instant it names. When the invoice period does not
match, the error states which rule was applied and the boundary it expected.

The invoice is a strict CSV: UTF-8 with an optional BOM, CRLF or LF, blank lines
skipped, and exactly the columns
`model,prompt_tokens,completion_tokens,cost,currency,period_start,period_end`.
An unknown or missing column, a repeat, a wrong field count, a negative or
sub-micro `cost`, an unknown currency code, a period that changes mid-file, or
a stated period that is not the requested half-open date range (or exact
timestamp pair) is refused (exit `2`) instead of being coerced or ignored.
Timestamps are UTC instants, so an invoice written with an offset passes only
when it names the same instants.

Exit codes are distinct: `0` within tolerance, `1` differences found (including
a ledger triple with no invoice line and an invoice line with no ledger row,
reported in separate sections), `2` malformed invoice or bad arguments. A
mismatch is a report for an operator, not a gate on any request.

DSAR erase deletes the subject's ledger rows and export includes them, so the
ledger is part of the data subject contract, not an operator-only side table.

### Cost budgets

Budgets reuse the ledger as the source of truth, so they require metering:
setting a limit turns metering on even when `LARES_USAGE_LEDGER` is unset.
Rollout is explicit and two-phase:

1. `LARES_BUDGET_MODE=observe` with limits set measures over-limit turns, logs
   them, and increments `lares_budget_observe_exceeded_total` without blocking.
2. Switch to `reject` to return `402 quota_exceeded` once the scope is at or
   above its limit.

```bash
LARES_BUDGET_MODE=reject
LARES_BUDGET_PERIOD=month
LARES_BUDGET_TENANT_MICROS=50000000      # $50 per tenant per month
LARES_BUDGET_CHARACTER_MICROS=5000000    # $5 per character per month
```

`LARES_BUDGET_PERIOD=day|month` uses UTC boundaries so replicas agree on the
reset instant; `total` is an all-time cap. Limits are integer micros
(1 USD = 1,000,000 micros) to match the ledger's `cost_micros`, in the currency
named by `LARES_BUDGET_CURRENCY` (default `usd`). A limit is never compared
against a sum of mixed currencies: rows priced in another currency are not
counted, so a ledger with a gbp card cannot quietly exhaust a usd budget.

"Not counted" is not the same as "zero", though. A ledger billed only in `gbp`
would read `0` for every `usd` window, and a tenant far over its limit would
never be stopped, so a guard in `reject` mode refuses instead: when its own
currency has no spend in the window but the window holds money in another, it
raises `budget_currency_mismatch` naming both currencies and writes no
rejection row -- no limit was compared. `observe` mode keeps its promise not to
block a turn and logs a warning plus `lares_budget_currency_mismatch_total`
instead, which is also how a typo'd `LARES_BUDGET_CURRENCY` (`xyz`) surfaces
instead of guarding an empty currency forever. The cross-check follows the scope
being checked, so a character that has spent nothing is not refused because a
*different* character was billed in another currency; the tenant scope still
sees every character's rows.

Enforcement is a cached `SUM(cost_micros)` over the current window
(`LARES_BUDGET_CACHE_SECONDS`, default 2s), taken *before* the user turn is
persisted and before the provider call. A rejected turn writes no user message,
so a `402` leaves the conversation untouched. The turn's own cost lands after it
completes and updates the cache, which bounds overshoot to one in-flight turn
per replica; make limits headroom-tolerant and keep the cache TTL short if that
matters. Safety-support replies bypass the guard by design.

Every rejection is auditable: a `usage_records` row with `status="rejected"`,
`provider="budget"`, zero cost, and the same `turn_id`, plus a
`budget.rejected` event carrying `scope`, `spent_micros`, `limit_micros`,
`period`, `reset_at`, a `decision_id`, an `input_hash`, and
`policy_version="budget.v1"`; the `402` envelope carries the same fields. The ledger write and event are best-effort so a metering outage cannot
turn a quota response into a 500; failures are logged under `lares.budget`.
A failed *read* is different: it propagates and fails the turn, because silently
allowing unmetered traffic would defeat the cap.
Because spend is derived from the ledger, a DSAR erase also removes those rows
from future budget totals.

## Turn provenance (P03)

Local provenance is on by default: every chat turn writes one `turn_traces`
row with a bounded span chain. Set `LARES_TRACE_ENABLED=0` to stop writing;
chat never depends on tracing, so a disabled or failing collector changes only
what operators can see. Disabled means disabled for every span, not just chat
turns: HTTP requests are not collected or exported either, and the response
does not carry a `Traceparent` header, because advertising a span that is
never recorded would be misleading. An inbound `Traceparent` is ignored in
that state.

Inbound W3C `traceparent` is continued when valid and ignored when malformed;
when absent the server generates a trace id. Responses carry a `Traceparent`
header with the same trace id and a fresh span id, so a caller can join the
turn to its own trace. The header is accepted on CORS preflight.

Spans are `http.request`, `chat.turn`, `memory.retrieve` (candidate/selected
counts, relic ids, score components), `prompt.assemble` (message count and
prompt digest), `model.call` / `model.stream` (model, provider, token counts,
cache hit, first-token latency), `extract.run`, `memory.write`,
`proactive.decide`, and `safety.bypass`. The server span is the parent of
`chat.turn`, so a turn and the request that caused it share one trace.
Attributes are capped (24 keys, 256-char strings, 48 spans, 128 KiB per turn);
errors and slow spans survive the cap first. The prompt itself is never stored:
`prompt_hash` is SHA-256 over the exact message list, and `prompt_preview` is a
redacted, 200-character summary. Emails, bearer tokens, provider/API keys, AWS
access keys, and phone-shaped numbers are redacted by default. Add deployment
specific expressions with `LARES_TRACE_REDACT_PATTERNS`, a JSON array of
regular expressions, e.g. `["\\bZYX-\\d{4}\\b", "\\b\\d{2,3}\\b"]`; they are applied to
every span attribute and preview. A JSON array (rather than a comma-separated
string) keeps a pattern such as `\\d{2,3}` in one piece; invalid JSON or an
invalid regex fails startup instead of redacting nothing.

An MCP `tools/call` is its own provenance row: `mcp.request` is the root,
`tool.call` is its child, and the tool's retrieval or write is a child of the
tool span. A caller may send a `traceparent` beside `arguments` or in `_meta`
to join its own trace, and the result returns `_meta.trace_id`, `span_id`,
`turn_id`, and `traceparent`. The tool span stores the tool name, argument key
names, a SHA-256 argument digest, and a bounded redacted `key=value` preview;
raw arguments are never stored. The preview is local-only: it is not in the
default OTLP allowlist. See `docs/MCP.md`.

Async extraction runs after the HTTP span closed. It starts a linked collector
with the recorded trace id and the same `<conversation_id>:<turn>` id, then
merges by span id inside the adapter's lock or transaction, so the extraction
joins the originating turn without a live context. A durable worker job carries
the same `traceparent` in its payload; `apply_extraction_job` parses it when no
live context exists.

### OTLP export and sampling

The local store is always the source of truth. Set `LARES_OTLP_ENDPOINT` to
mirror traces into an OpenTelemetry collector:

```bash
LARES_OTLP_ENDPOINT=http://collector:4318   # /v1/traces is appended
# or the full signal URL:
LARES_OTLP_ENDPOINT=http://collector:4318/v1/traces

# Optional
LARES_OTLP_SERVICE_NAME=lares-api
LARES_OTLP_TIMEOUT=5
LARES_OTLP_HEADERS='{"Authorization": "Bearer collector-token"}'
```

OTLP/HTTP JSON is built with the standard library; no collector, SDK, or
protobuf dependency is required. Export runs on a bounded background queue
(1000 traces, oldest dropped with `lares_trace_dropped_total{reason="export_queue"}`),
so the request thread never waits on the network. Transient failures and
`429`/`5xx` are retried twice with exponential backoff; a permanent `4xx` is
not retried. Every terminal failure increments
`lares_trace_export_failures_total{reason=...}` and leaves the local trace
intact. `App.shutdown()` drains the queue on server exit.

Head sampling is controlled by `LARES_TRACE_SAMPLE_RATE` (default `1.0`, range
`0..1`). Sampling affects export and the `Traceparent` sampled flag; it never
affects the local store. A trace with `status="error"` or any `slow` span is
always exported even when the head decision was "do not sample", so a 10%
sample still keeps 100% of errors and slow turns. Inbound `Traceparent` flags
are honoured; malformed headers are ignored.

The exported attribute set is allowlisted. `LARES_TRACE_ATTRIBUTE_ALLOWLIST`
is a comma-separated global list (default is the bounded set of identifiers,
scores, token/cost counters, and HTTP fields documented above).
`LARES_TRACE_TENANT_ATTRIBUTE_ALLOWLIST` is a JSON object for per-tenant
overrides, e.g. `{"acme": ["tenant_id", "model", "cost_micros"]}`. The tenant
override replaces the global list, so one tenant cannot widen another's
export. Unknown attributes are dropped before the payload is sent; raw prompt
text is never in a span, and `prompt_preview` is not exported by default.


```bash
# One turn; the id is the composite the service has always used.
lares trace show conv_abc:3
lares trace show conv_abc:3 --json

# Coverage, missing spans, orphaned extraction rows, retention lag.
lares audit traces
lares audit traces --json
```

The HTTP API exposes the same row:

```bash
curl -H "Authorization: Bearer $TOKEN" \
  "$BASE_URL/v1/turns/conv_abc:3/trace"
```

Reads are tenant-scoped and return `404` for another tenant's turn. Retention
uses the existing `LARES_RETENTION_DAYS` maintenance pass (`traces_pruned` in
the maintenance report). Tracing adds `lares_trace_spans_total` (labelled by
span name), `lares_trace_dropped_total` (labelled by `span_cap`, `size_cap`,
`usage_summary`, `write_failed`, `conversation_erased`, `user_erased`,
`finish_failed`,
`export_queue`, or `export_failed`), and `lares_trace_export_failures_total`
(labelled by `reason`); alert on sustained drops or export failures. DSAR erase
removes the subject's traces,
and DSAR export includes a `traces` section with the same ownership rule as
usage rows.

A trace with no `conversation_id` — an MCP tool call — is attributable through
its `user_id` instead. It is stored only while no `dsar.erased` marker for that
user exists at or after the trace began; an erase that lands after the tool
call started therefore refuses the row, and neither the trace list nor the
export returns it. The predicate is evaluated by the INSERT that stores the
row, not by a read taken before it, so an erase that commits between the check
and the write is still observed; on Postgres the sink and the erase also hold
the same transaction-scoped advisory lock on the subject id. The rule is
enforced in the shared store sink, so every conversation-less caller is
covered, not just the MCP route.

`turn_records` (schema v34) is the replay store behind #56: one row per settled
turn holding the exact prompt and output, hashes over the stored (possibly
redacted) text, and the retrieval, parameter, tool-call and usage snapshots.
Finalisation writes it from the prompt the leaf gateway actually assembled, so
history and budget-dropped sections are captured as sent; tracing being off
does not disable it. The prompt is stored as a compact JSON message list, the
per-turn system canary is replaced with `[canary]` and the row is marked
`redacted`, and `usage` sums every successful leaf call with the model that
answered last. Safety replies call no model and write no row. A write failure
is counted as `lares_turn_record_dropped_total{reason="write_failed"}` and never
fails the reply. Pruning shares the same `LARES_RETENTION_DAYS` pass
(`records_pruned` in the maintenance report). DSAR erase removes the subject's
rows; export omits them on purpose, because they derive from the exported
messages and a prompt can quote a shared relic the subject does not own.

`lares replay show <conversation_id> <turn> [--tenant <id>] [--json]` renders
one row — prompt messages, output, params, usage and retrieved relic ids — and
recomputes both SHA-256 hashes over the stored text. A mismatch prints
`MISMATCH` and exits `2`; the command never writes. `lares replay diff <a> <b>`
compares two `CONVERSATION_ID:TURN` refs per section (persona, prompt,
retrieval, params, usage, output); a difference exits `1`, a missing or
tampered record exits `2`.

`lares replay run <conversation_id> <turn> [--commit] [--tenant <id>] [--json]`
reconstructs the turn from the live conversation, character card and recalled
relic ids, verifies the reconstructed prompt hash, then runs the deterministic
gateway. It is read-only by default (messages, relics, events and jobs are
untouched); `--commit` appends one `replay.committed` event with the turn id
and both hashes, never text. `--model real` additionally requires `--commit`
and a configured provider (or fixture replay); it reports the served model and
captured usage, and any output difference stays visible as a diff.

`lares replay bundle <conversation_id> <turn> --out <dir>` writes a signed,
redacted copy: an allowlisted `turn.json` (no user id, tenant or tool
arguments), a manifest with the payload SHA-256 and counts, and a detached
HMAC-SHA256 using `LARES_BUNDLE_SIGNING_KEY`. Long text is marked `truncated`;
`lares replay verify <dir>` exits `2` on any signature, hash, count or
field-allowlist drift.

`lares audit replay [--tenant <id>] [--conversation <id>] [--limit N]
[--verify]` summarises retained turn records: hash integrity, canary
redaction, prompt and relic counts and serving models. `--verify` rebuilds each
prompt from the live conversation, character card and relics, separating
reproducible, drifted and unavailable rows. A failing integrity check exits
`2`; `--verify` drift exits `1`.

The read is one page, so the report has to say when it is not the whole table:
with more rows than `--limit` it prints `truncated at N (more exist)`, reports
`status partial` and exits `3`. `--limit` defaults to `1000` and is capped at
`10000`, because `--verify` reconstructs one prompt per row. `--tenant` defaults
to all tenants, unlike the sibling `audit` subcommands.

`--verify` buys reproducibility by rebuilding each prompt under the budget and
history cap the turn was assembled with, read from the record's own `params`.
Today's `LARES_CONTEXT_BUDGET_TOKENS` is never substituted -- a routine budget
change would otherwise surface as replay drift that no data change explains. A
record written before those knobs were stored is reported as `unavailable` with
the reason `assembly_not_recorded`, because nothing in it says how its prompt
was built. `lares replay run` applies the same rule to a single turn.

## Retrieval inspection (P16)

Every chat turn also writes one bounded `turn_retrievals` row: the ranked
candidates behind that turn, the score breakdown that produced the order, and
why each candidate was selected or dropped. It is the evidence behind
citations, not a second copy of the memory corpus: the stored candidate keeps
`memory_id`, rank, score components, `matched_terms`, and the select/drop
decision, but not the memory body. Display text is resolved at read time from
`memories` by `memory_id`, so a memory erased through DSAR also disappears from
older snapshots (`text: null`) instead of surviving as a copy. The raw query and
prompt are never stored — only a SHA-256 `query_hash`; `prompt_hash` is read
from the turn trace when the snapshot is served.

Components are `jaccard`, `dense` (null without embeddings), `graph` (null
until a graph signal exists), `importance`, `recency`, `trust` (from
`meta.source_trust`, default `extracted`), and `trust_factor`, plus the weights
and the final `score`. `trust_factor` is the multiplier the ranker actually
applies — `min(1, trust / 0.8)`, so `extracted`/`user_confirmed`/`user_authored`
are `1.0`, `imported` is `0.625`, and `external` is `0.375` — and `score_raw`
carries the unrounded value `score()` returns for the same relic. `matched_terms`
lists the query tokens that occurred in the relic; `reason` is a one-line
summary. `selected` and `dropped_reason` (`budget`, `top_k`, `window`) explain
the context budget.

A write from an `imported` or `external` source is stored with status
`quarantined`, not `active`: the default store read and both the live and
`as_of` ranking paths skip it, so it cannot reach a prompt or a historical
view. `include_all=True` still returns it for audit, and `Memory.release()`
promotes it to `active` while keeping its tier (and therefore its weight) and
recording `confirmed_by` under `meta.quarantine`. Rolling back the feature means
reverting the code and running `UPDATE memories SET status = 'active' WHERE
status = 'quarantined'`: the status is a value of the existing column, so no
schema step and no data loss are involved. An older binary that does not know
the value refuses to load such a row, which is why the rollback statement runs
before the old build does.

Snapshots are capped at 200 candidates and 512 KiB per turn; a larger pool is
marked `truncated`. Display text longer than 2000 characters is truncated at
read time and flagged with `text_truncated`. Retention uses the same
`LARES_RETENTION_DAYS` pass (`retrievals_pruned` in the maintenance report),
DSAR erase sweeps the subject's snapshots, and DSAR export includes a
`retrievals` section.

```bash
# The candidates, scores, and drops behind one turn.
lares audit retrieval --turn conv_abc:3
lares audit retrieval --turn conv_abc:3 --json

curl -H "Authorization: Bearer $TOKEN" \
  "$BASE_URL/v1/turns/conv_abc:3/retrieval"
```

Reads are tenant-scoped and return `404` for another tenant's turn. A snapshot
write failure emits `lares_retrieval_dropped_total{reason="write_failed"}` and
never fails the chat turn.

`lares audit turn <id>` joins the same two rows for one turn: the stored trace
record (status, `prompt_hash`, spans, `prompt_preview`) and the retrieval
snapshot, with `prompt_hash`/`trace_id` read from the trace. It is the single
command that answers "what did this turn store, and what did retrieval put in
front of the model". `--tenant` defaults to `default`, matching
`auth.current_tenant()`; a missing turn and another tenant's turn both exit `2`
with the same message, and candidate display text is resolved inside the
requested tenant only. A turn whose snapshot was pruned or never written still
prints its record: text says `retrieval   none stored`, `--json` reports
`"retrieval": null`, and the exit code stays `0`.

```bash
lares audit turn conv_abc:3
lares audit turn conv_abc:3 --tenant acme --json
```

### Persona

`lares audit persona --turn <id> [--tenant T] [--json]` explains the canon
gate for one turn from its stored trace: the rules evaluated, the rules hash,
each candidate's outcome, violations and severities, regeneration attempts,
and whether a greeting fallback was used. Only rule ids, hashes and counts are
printed; reply text never appears. Traces predating `canon.evaluate` spans are
marked `[legacy trace: violated rules only]` rather than claiming full rule
coverage. `--tenant` defaults to `LARES_TENANT_ID` then `default`; a missing
turn and another tenant's turn both exit `2` with the same message.

```bash
lares audit persona --turn conv_abc:3
lares audit persona --turn conv_abc:3 --tenant acme --json
```

### Cache

`lares audit cache [--tenant T] [--json]` prints the embedding and retrieval
counter table: hits, misses, evictions, current size and the configured TTL,
followed by the tenant's retrieval epoch (`index_version`). It is read-only and
text-free — no cached value, key digest or memory body is printed. Counters are
process-local to the `Cache` the command builds from `LARES_CACHE_*`, so a
fresh CLI process honestly reports zeros; use the Prometheus counters for a
running server's live numbers. An empty cache is exit `0`.

```bash
lares audit cache
lares audit cache --tenant acme --json
```

### Decisions

`decision.recorded` events are the audit trail the application logs are not: one
13-field record per consequential action, appended to the existing `events`
journal, so no table and no `SCHEMA_VERSION` bump are involved. Actions
include `memory_write`, `retrieval`, and `safety_refusal`; `voice_exemplars`
records which consented exemplars an opted-in turn may see, and at what cost.

Each record carries `tenant_id`, `actor`, `action`, `subject`, `inputs_hash`,
`policy_version`, `model_version`, `scores`, `outcome`, `trace_id`,
`created_at`, `decision_id`, and `version`. Inputs are hashed with the same
canonical JSON as `ChatRequest.canonical()`, and **the input document itself is
never stored**: a record proves "same query, same policy" without keeping the
user's text, which is what makes it safe to keep for the audit window. Two
equivalent decisions share an `inputs_hash` and get different `decision_id`s —
provenance, not deduplication.

```bash
# One line per record: time, action, tenant, outcome, subject, inputs, trace.
lares audit decisions
lares audit decisions --action voice_exemplar_promoted --json
lares voice audit --character lar_abc --json
lares audit decisions --action retrieval --since 2026-12-01
lares audit decisions --action voice_exemplars --json
lares audit decisions --tenant default --limit 50 --json
# Every decision of one turn: binds through the turn's trace id, not the key.
lares audit decisions --turn conv_abc:3
```

`--since` accepts the same forms as `audit usage`; `--json` prints the full
13-field payloads. A filter runs over the newest `DECISION_SCAN_LIMIT` journal
rows (5000) and the footer reports how many were scanned, so a capped scan is
visible instead of silently truncating the answer. A lost audit append is
counted (`decision_event_failures`) and logged, and never fails the action it
describes.

### Audit chain verification and export

`lares audit verify [--from N] [--to N] [--json]` walks the audit ledger over a
global sequence range and checks each tenant's hash chain. Exit `0` means the
requested range verifies, `1` means the chain is broken or the requested first
row is missing (`first_divergence` names `gap`, `orphan`, or `hash_mismatch`),
and `2` is a usage error (`--from` below 1 or `--to` before `--from`). `--json`
prints one report object: `ok`, `count`, `first_seq`, `last_seq`, `last_hash`,
`tenants`, and `first_divergence`.

`lares audit export [--from N] [--to N] --out PATH [--json]` writes JSONL rows
to `PATH` plus an adjacent `PATH.manifest.json`, both mode `0600`. The manifest
pins `first_seq`, `last_seq`, `last_hash`, and `count`; a mid-chain bundle
starts at a non-genesis `first_seq` and carries that anchor in place of the
full history, so verification checks the bundle against the manifest rather
than expecting `GENESIS`. A deletion at the requested `--from` boundary is
rejected with exit `1` before any output is created, and a bundle that does not
verify is removed rather than left behind. Write failures exit `2`. Rows after
the last returned row (a truncated tail) cannot be detected from the range
alone without an external anchor; signed anchors remain the separate #47
follow-up.

### Persona version operations

`lares persona diff --from <version> --to <version> [--json]` prints the
field-level changes between two immutable `persona_versions` rows.
`lares persona rollback --character <id> --to <version> [--actor ACTOR]
[--notes TEXT] [--tenant TENANT] [--json]` copies the target spec into a new
append-only row (`notes=rollback:<source>`) and records a `persona_rollback`
decision retrievable with `lares audit decisions --action persona_rollback`.
`--tenant` (or `LARES_TENANT_ID`) pins the character lookup to that tenant and
refuses a character outside it with `character_not_found`; without either the
character's own tenant is used and recorded on the decision. Rollback never
rewrites history; ongoing conversations keep their pins until explicitly
upgraded.

### Drift alarm bench (P23c)

`lares bench drift` injects out-of-character turns into a character's own voice
and reports alarm latency, recall against the card's three-turn window, false
alarms over scored quiet turns (stable turns after the baseline), and the creep
the alarm misses. Offline, model-free.

### World knowledge inspection

`lares world show --world <id> [--character <id>] [--as-of EPOCH] [--tenant
TENANT] [--json]` prints one world and its facts in timeline order, with each
fact's `visibility` and `valid_from`/`valid_to`. With `--character` it also
resolves that character's knowledge at `--as-of` (default: now) through the
same `can_know` rule the prompt guard uses, and prints the `character_knowledge`
edge — `knows` or `revoked`, with its `source` — beside the verdict. A world in
another tenant is reported as `world_not_found` and an unknown character as
`character_not_found` (exit `2`), so an id can neither probe across tenants nor
read as "knows nothing".

The output carries the fact text itself, including `private` and `secret` rows:
it is an operator read of the local store, so do not pipe it into shared logs or
tickets.

### Voice profile and exemplars

`lares voice profile --character <id> [--reply TEXT] [--tenant T] [--json]`
prints the seven-feature vector over consented exemplars (card voice fields
when empty) and, with `--reply`, the `score_style` similarity and top
mismatches. `lares voice exemplars --character <id> --scene <tag> [--k N]
[--token-budget N] [--tenant T] [--json]` lists consented picks with reason,
cost and text. Both resolve the character in `--tenant`/`LARES_TENANT_ID`,
exit `2` `character_not_found` otherwise, escape control characters, and read
only.

`lares voice exemplars ... --embeddings` additionally ranks by scene-embedding
similarity through the configured embedding provider, and
`LARES_VOICE_SCENE_EMBEDDINGS=true` makes that the default for the command.
The listing names the provider it used; a provider that fails or answers with
the wrong shape exits `2` `embedding_failed` instead of falling back silently.

### Persona experiments

Admins define immutable A/B definitions with `POST /v1/characters/:id/experiments`
(2-20 weighted arms naming versions owned by that character) and list them with
`GET` at the same path. Identical replays return the stored row; changing arms or
salt under an existing name is a 409. The first definition appends one
`persona_experiment_created` `decision.recorded` event, visible through
`lares audit decisions --action persona_experiment_created`. Start a
conversation with `"experiment": "<name>"` to pin its assigned arm version and
record one exposure plus a `persona_exposure_recorded` decision record; admins
read the ledger through `GET /v1/characters/:id/experiments/:name/exposures`.

## Multi-character scenes (P30a, #33)

A scene is a conversation with a cast. `scenes` holds the conversation, an
optional world id and a `round_robin` or `user_directed` policy; `scene_members`
holds the cast in join order. Both tables arrive through the forward-only
migration and are mirrored by the SQLite, Postgres and in-memory adapters.

`POST /v1/scenes/{sceneId}/turns` takes `text` and, for a `user_directed` scene,
an explicit `character_id`:

```
$ curl -s -X POST localhost:8787/v1/scenes/scene_1/turns \
    -H 'authorization: Bearer ...' -H 'content-type: application/json' \
    -d '{"text": "Good evening."}' | jq '{speaker, participants, turn_policy}'
{
  "speaker": {"character_id": "lar_a", "name": "Aurelia", "role": "lead"},
  "participants": [
    {"character_id": "lar_a", "name": "Aurelia", "role": "lead"},
    {"character_id": "lar_b", "name": "Bram", "role": "cast"}
  ],
  "turn_policy": "round_robin"
}
```

`round_robin` starts after the most recent assistant speaker named by
`meta.speaker`; if that member is no longer in the cast, it restarts at the
first current member. A later joiner is appended in join order. `user_directed`
requires `character_id` and refuses an outsider with 400. Every stored message
carries `meta.speaker`, so attribution survives a restart and the next
deterministic turn is unchanged.

Only the speaker's persona and memory scope are retrieved and written; another
cast member's retrieval does not see the private relic, which the contract test
asserts by running two characters through retrieve. The scene's
`conversation_id` is the shared transcript, so the existing conversation export
still carries it and the DSAR erase drops scenes and cast rows with the
conversation.

## Tamper-evident audit ledger

`audit_ledger` (schema v24) is an append-only hash chain over security-relevant
events. It is not a second event log: the events and moderation rows remain the
records operators query, and the ledger is the evidence that a record was not
deleted or edited afterwards.

A row is `(seq, tenant_id, event_type, actor, payload_json, prev_hash, hash,
created_at)`. `seq` is global and adapter-native, while each tenant has its own
chain: `prev_hash` is that tenant's previous `hash`, or `GENESIS` for its first
row. The hash binds `prev_hash` and the canonical JSON of the other fields, so
changing a payload, actor, or timestamp changes the hash and every later hash
that follows it.

Three existing security paths are chained:

| event_type | Source | Actor | Payload |
| --- | --- | --- | --- |
| `auth.failure` | a `401` from `_authenticate` | `anonymous` | `code` only |
| `moderation.decision` | every `append_moderation` caller: report, block, output screening, self-harm support | the report's `reporter_id` (identifier-shaped, otherwise a `sha256:` digest) | `moderation_id`, `action`, `content_type`, `content_id`, `labels` |
| `billing.webhook` | the stored `billing.webhook` event | the provider, e.g. `stripe` | `record_id`, provider `event_id`, type, `duplicate` |

The projections are allowlists. Message text, request bodies, headers, tokens,
and the free-text moderation `reason` never enter the ledger. An authentication
failure has no verified tenant, so it is chained under the explicit
`unauthenticated` sentinel rather than guessed from the rejected token.

Every projected string is identifier-shaped or a digest. Identifier-shaped means
one run of `[A-Za-z0-9._:+-]` starting with a letter or digit: digests, UUIDs,
timestamps, opaque ids and already-tokenized `sha256:<hex>` values pass unchanged.
Anything else -- caller `reporter_id` prose or a display name, an email address
or URL in a `label`, free-text `content_id`, a provider field containing spaces
-- is stored as `sha256:<hex>` of its UTF-8 text. The raw value stays in the
erasable `moderation_logs` row (or webhook event) and only the id or digest
reaches the immortal ledger; an already-hashed token is never hashed twice.
The repository rejects a non-identifier `actor` as a second line of defence, so
no caller can write prose into that column by bypassing the projection.

Moderation and block writes commit together with their ledger row, as do a
payment webhook's subscription/transaction state, its `billing.webhook` event
and the ledger row, and a traced event's event, outbox pointer and ledger row.
Either both halves land or neither does: SQLite and Postgres reuse the caller's
transaction for the audit append, and the in-memory adapter snapshots the same
collections. The `401` path is the exception by design: the request is already
refused, so a broken ledger is logged at error level and the denial is still
returned.

The `401` path also has an accepted cost: every failed authentication appends
one `auth.failure` row to the shared `unauthenticated` chain, with no sampling
or in-process rate limit. An unauthenticated attacker can therefore grow that
chain and contend for the global `seq`; operators should rate-limit `401`
responses at the gateway. Dropping rows would lose evidence of a probe, so
sampling or partitioning the unauthenticated chain is a follow-up on #47.

```bash
# Verify the whole chain, or a range. Exit 0 is clean, 1 is broken, 2 is usage.
lares audit verify
lares audit verify --from 1200 --to 1300 --json

# Write JSONL rows plus `<path>.manifest.json`; both are 0600.
lares audit export --out /secure/audit-2026-12-08.jsonl
lares audit export --from 1200 --to 1300 --out /secure/audit-range.jsonl --json
```

`verify` reports the first divergence as `seq`, `reason`, and detail. The
reasons are ordered and precise: `gap` (a sequence number is missing), `orphan`
(the row's `prev_hash` does not name the previous row in its tenant chain), and
`hash_mismatch` (the stored row no longer hashes to its `hash`). A range that
starts at `--from > 1` is anchored by its first row; a whole-chain check starts
at `GENESIS`.

`export` re-reads the file it wrote and verifies that copy before printing
success. A bundle that does not verify is removed, including its manifest. The
manifest (`first_seq`, `last_seq`, `last_hash`, `count`, `generated_at`) lets an
auditor re-verify a mid-chain range from the files alone, without the service or
its database.

Retention never prunes the ledger: `prune_events` is pinned by a test to leave
it untouched. The DSAR inventory records `audit_ledger` as a reasoned erase and
export exemption (append-only evidence carrying ids and hashes, not subject
text). Signed daily anchors, external object-store copies, monthly
partitioning, and the nightly verification job are follow-ups on #47, not part
of this slice.

## Evidence bundles

A claim about a finished feature is only checkable if it pins what was measured
and where. `lares evidence create` writes two files — `bundle.json` and
`bundle.sig` — into a directory, and `lares evidence verify` recomputes the
hash and the signature from what is on disk. Bundles are referenced from a PR
by path and are **not** committed to the repo.

```sh
export LARES_EVIDENCE_KEY=<hex>            # or LARES_EVIDENCE_KEY_FILE=/path/to/key
lares evidence create --feature P00 --commit "$(git rev-parse HEAD)" \
  --metric 'recall@5=0.72:0.91' --replay 'make bench' \
  --limitation 'judge labels are calibrated on 120 cases' --out /tmp/ev
lares evidence verify /tmp/ev                # verified P00 @ <sha>
```

The payload carries `version`, `feature`, `commit`, `config_hash`, `metrics`,
`replay`, `known_limitations` and `created_at`. The signature is
`hmac-sha256:<hex>` over `lares.decision.canonical_json` of that payload — the
same canonicalisation the decision journal uses, so a reader can recompute what
was signed. Only the standard library is involved: no third-party signing
stack, no network call, and the key never enters the bundle.

`verify` checks in a fixed order and always names the field that disagreed:

| failure | message names |
| --- | --- |
| directory absent or unreadable | `directory` |
| `bundle.json` is not JSON | `bundle` |
| a field is missing, or an unsigned field was added | that field |
| `commit` differs from `git rev-parse HEAD` (or `--commit`) | `commit` |
| there is no checkout and no `--commit` | `commit` (fails closed) |
| `config_hash` differs from `--config` | `config_hash` |
| the payload was edited after signing | `signature` |
| no key is configured | `key` |

Exit status is `1` on any failure and `0` on success, which is what a CI gate
reads. `--json` prints the verified payload instead of the one-line summary.

The tree binding fails closed: outside a git checkout with no `--commit` there
is nothing to compare the bundle against, so `verify` exits `1` rather than
printing `verified` for a check it never ran. `--signature-only` is the
explicit opt-out for the case where the tree really is out of scope.

Two limits are worth stating plainly. This is **integrity, not identity**: the
MAC proves the payload was not edited after signing, and since signer and
checker hold the same key, anyone who can verify can also sign — it stops
tampering, not a dishonest signer. And the key must be at least 16 bytes, so a
one-character `LARES_EVIDENCE_KEY` is refused instead of signing with it.
The `commit` check runs before the signature check on purpose: a bundle edited
only in its `commit` field is more usefully reported as "built for a different
tree" than as "bad signature".

## The `audit:required` evidence gate

A PR that closes an issue labelled `audit:required` must prove it: CI runs
`scripts/check_evidence_bundle.py` in its own `evidence` job, and the PR body
must carry one line naming the directory that holds a bundle:

```
Fixes #329
Evidence-Bundle: scratch/evidence/329
```

The job needs `LARES_EVIDENCE_KEY` as a repository secret: the bundle is signed
with HMAC, so verification without the key is impossible by construction. The key
is created with `gh secret set LARES_EVIDENCE_KEY` and held by whoever builds
bundles; sharing it is what lets a reviewer verify a bundle at all.

Without that secret the gate fails closed. When neither `LARES_EVIDENCE_KEY` nor
`LARES_EVIDENCE_KEY_FILE` is set and the PR closes an `audit:required` card, it
prints

```
evidence gate: fail (key)
neither LARES_EVIDENCE_KEY nor LARES_EVIDENCE_KEY_FILE is set in this
environment, so the bundle at `scratch/evidence/329` cannot be verified - #329
stay unverified. The gate fails closed because a check that verified nothing
must not be green; rerun where the key is available, or pass --allow-skip-key
to record an explicit skip instead of a verdict.
```

and exits 1. A red check is the honest outcome: the runner proved nothing, so it
must not report success. `--allow-skip-key` is the only way to get the third
outcome (`evidence gate: skip (key)`, exit 0, and a
`::warning title=evidence gate skipped (key)::` annotation under Actions); it
exists for an operator on a laptop who wants the unverified issues named without
turning the run red, and **CI never passes it**. The evidence job in
`.github/workflows/ci.yml` passes `--require-key`, so a green evidence check
there means a bundle was actually verified. With a key present, a missing, stale,
unsigned or non-ancestor bundle fails exactly as before, and
`tests/test_evidence_gate_skip.py` pins both the fail-closed default and the
explicit skip as its safety case.

A bundle cannot attest to the commit that contains it: adding the bundle
changes the commit it names. So the rule is one step wider and still
fail-closed - the bundle names a **code** commit, and everything between that
commit and the PR head must be the bundle itself:

1. the `commit` field inside the bundle is the one `lares evidence verify
   --commit` checks, so signature, config hash and the claim are all verified
   against the same value;
2. that commit must be an ancestor of the PR head;
3. every path in `git diff --name-only <commit>..<head>` must live under the
   bundle directory.

CI must therefore check out the full history *and* the PR head:
`actions/checkout` with `fetch-depth: 0` and
`ref: ${{ github.event.pull_request.head.sha }}`. With the default depth the
runner holds a single commit (the merge ref), the attested commit is not in its
object database, and the gate fails closed on every legitimate bundle - which is
how `#357` first shipped and what its review blocked.

Step 3 is the one that matters: a stale bundle cannot be reused, because
whatever changed after it is code, not evidence. The gate names `evidence`
when it fails there and `commit` when the attested commit is not in this
history or is not an ancestor.

The job is a no-op for every other PR - if none of the closed issues carries
`audit:required`, it prints `evidence gate: pass` / `... skipped` and exits 0
without looking for a bundle, which is why it can be required from day one.

The decision itself is `lares.ci_gate.verdict(body, required_numbers, verify)`,
a pure function: the script only reads the PR body (`PR_BODY`, `PR_BODY_FILE`,
or `GITHUB_EVENT_PATH`), asks GitHub which closed issues carry the label
(`gh issue view --json labels`, with the job's token), and shells out to
`lares evidence verify --commit <the bundle's own commit>`, then asks `git`
whether that commit is an ancestor of `$GITHUB_SHA` and whether the diff is
evidence only. Nothing in the decision needs
the network, which is why `tests/test_ci_gate.py` covers it with fixtures only.

Failure is always pointed: the headline is `evidence gate: fail (<field>)` and
the field is what disagreed - `bundle` when the `Evidence-Bundle:` line is
missing, `evidence` when code changed after the attested commit, otherwise the field
`lares evidence verify` named (`commit`, `config_hash`, `signature`, `key`, ...).
If the labels cannot be read at all (no token, no `gh`), the gate fails naming
`labels` rather than assuming it does not apply.

Run it locally:

```sh
PR_BODY="$(cat body.md)" python3 scripts/check_evidence_bundle.py --required 329
```

## The `merge-gate` status check

`.github/workflows/merge-gate.yml` runs `scripts/merge_gate.py` on every event
that can change a merge verdict: a push, a review submitted or dismissed, a
label change, a draft toggle, and a comment created, edited or deleted (`R2`
and `R3` read comments, so a later `Security: void` must invalidate the earlier
green). It reads the PR through the REST API and prints one `PASS`/`FAIL` line
per rule, then `MERGE-GATE PASS|FAIL at <sha>`:

The gate script and the tier policy that run are the ones at the pull request's
**base** commit, never the pull request's own copies: a PR that rewrites
`scripts/merge_gate.py` or `.github/agent/review-policy.json` must change
nothing about the run that gates it, or the required check certifies itself.
This job closes that script-and-policy copy gap by resolving the PR's base
commit through the API (`id: base`, `.../pulls/<n>` → `.base.sha`), checks that commit out
with `ref: ${{ steps.base.outputs.sha }}`, and runs only the
copies it contains. If the commit cannot be resolved, or the gate is absent
there, the run fails closed with `FAIL R0 input:` and the check stays red; it
never falls back to the merge ref.

The **workflow body itself is closed by a fence, not by the base checkout**:
`.github/workflows/merge-gate-fence.yml` runs the same comparison from
`pull_request_target`, where the platform supplies the workflow body from the
**base** branch, so a pull request cannot edit the check that inspects it. That
matters because the platform hands the `pull_request` job the pull request's own
copy: a PR that keeps the `merge-gate` job and the file name and replaces the
steps with `run: exit 0` still reports the required context green, and the base
checkout never runs to disagree (#550, PoC #548). The fence compares the whole
set of `.github/workflows/*.yml` bodies at the head with the set at the base -
the directory, not one enumerated path, because the fence is itself a workflow
and comparing a single file let a T2 head edit the fence out of existence while
that file stayed byte-identical (#561) - and when they differ, when a workflow
is added or removed, or when the fence cannot read the set at all, it writes a
**failing** `merge-gate`
status at the head: the rollup then carries a red row on the required context and
`gh pr checks` reports it, so the merge path refuses instead of certifying a gate
that never executed. A head that does not touch the gate gets one `FENCE OK`
line and no status at all, which is exactly how the gate behaved before.
`R0 workflow` applies the same rule inside the gate, so an evaluation that does
run cannot pass such a head either, and a `Security:` clearance does not
authorise a workflow rewrite: a clearance is a comment any account with write
access can post, including the pull request's own author. Every path under
`.github/workflows/` is trust root for `R2` as well, so a workflow that does not
exist yet cannot be added in a lane PR either. Changing any workflow body is
therefore an Owner-side act, never something a PR certifies about itself; that
includes ordinary CI edits, which is the price of closing the class rather than
one path.

There is no direct-commit route to `main` for the Owner to take. At the commit
this was measured, `GET /branches/main/protection` reported
`enforce_admins: {enabled: true}`, `required_approving_review_count: 1`,
`allow_force_pushes: false`, and `allow_deletions: false`, and ruleset
`28843015` reported `bypass_actors: []`, `non_fast_forward`, `deletion`, and
`required_status_checks: [chief-merge-authorization]` on `refs/heads/main`.
Every account, the Owner included, is refused a push, a force-push, and a
web-UI edit. The real route is to amend one of those settings out of band: add
the Owner's login to `bypass_actors` on ruleset `28843015`, or set
`enforce_admins: false` and allow the force push in the branch protection, make
the commit, then restore the setting and confirm it with `GET`. That act is
unreviewed by design - it leaves no pull request, no approval, and no required
check - and it is the same act for `.github/workflows/*`: after #561 the fence
refuses a head whose workflow set differs from base, so the workflow body has to
arrive by that route too.

The same out-of-band act is the only route for `scripts/merge_gate.py` and
`.github/agent/review-policy.json` that does not rest on a comment. Both are
`R2` trust root, so a pull request that changes either needs a `Security:`
clearance, and a clearance is a comment any account with write access can post,
including the pull request's own author. When the change must be independent of
that comment, the Owner lifts the configuration as above, commits, and restores
it. The fence is fail-closed on its own failures too (#561): if it cannot
read the set, cannot start, or crashes, it posts the failing `merge-gate` status
and exits non-zero instead of reporting silence, so a broken fence and a
satisfied fence never look the same on the rollup.

Two of the trust-root paths are **Owner-side acts**, not clearance questions
(#568): `scripts/merge_gate.py` and `.github/agent/review-policy.json`. A head
that touches either is refused by `R0 gate script` / `R2 policy` whatever any
comment says, because the clearance that was supposed to authorise the rewrite
is itself a comment, and a comment can be posted by any account with write
access. The account classes that may clear `R2` at all are `OWNER`, `MEMBER`
and `COLLABORATOR` (`MERGE_GATE_ALLOWLIST` and the policy's `seatLogins` may
name further logins) - and here the author is also the only write identity,
`HugoXK` both opening the pull request and posting Security's `Security: CLEAR`
rows, so "cleared by a distinct login" is not a rule this repo can enforce.
These two paths therefore change by a direct commit on `main` (or the ruleset
pin to `refs/heads/main` below), never by a pull request certifying itself. The
clearance route still governs a sensitive area and a one-seat T3; it no longer
governs the judge or the policy that sets its seats.

The rule for which run decides is stated here once, because two live runs at one
head is how a verdict goes wrong in both directions. A verdict belongs to one
head and one definition of the gate: a red row at a *superseded* head is not
consulted, so a stale red cannot block a correct head, and when a maintainer
reruns a head the latest run per context at that head is the one that counts.
The fence's red row is not a guarantee, and the honest mechanism matters here
(#561). A commit status is **latest-wins per context**: the red row the fence
posts at a head is the current `merge-gate` row only while nothing newer posts
on that context, and a head that declares `permissions: statuses: write` can
post `merge-gate: success` **after** the fence's red, because workflow-level
write grants are honoured under the repo's `read` default (CodeQL does exactly
that with `security-events: write`). So on an ordering race the fence's refusal
can be overwritten rather than standing forever, and a green row produced by a
workflow body that differs from base is still not a run of this gate.

The durable closure is the ruleset pin that makes the required workflow come
from `refs/heads/main` (Owner-side, tracked in #550). Until that pin exists, the
fence turns a forged green into a contested one — the rollup carries both rows
and any reader that refuses on a red row refuses the head — but it does not make
the context unpickable, and this file must not claim more than that.

The base checkout also supplies the tier policy
(`.github/agent/review-policy.json`; `MERGE_GATE_POLICY` overrides the path):
when the file is absent the documented defaults below apply, and when it is
malformed or unreadable the job fails closed with `FAIL R0 config:` before the
script runs (running the script directly reports the same file as
`FAIL R0 input: policy …`).

- `R1 seats` - the tier is exactly one of the documented, case-sensitive
  labels `risk:T1`, `risk:T2`, `risk:T3`; no risk label, an unknown one or two
  of them fails closed as undecidable. Every tier needs at least one
  `APPROVED` review at the head sha from a repo owner, member or collaborator
  (`MERGE_GATE_ALLOWLIST` or the policy's `seatLogins` may name further
  logins); missing or unknown associations never count. `risk:T3` needs two
  declared seats: two distinct accounts, or one account (this repo's review
  seats share `HugoXK-bot`) declaring distinct seats in the verdict body
  (`Seat: 1 of 2` and `Seat: 2 of 2`; a differing `Reviewer:` line also
  separates seats). The base policy's `t3Seats` overrides the default of two.
- `R2 security` - fails in two ways that do not depend on tier or area.
  (a) The `security-block` label fails it unconditionally: a clearance line
  cannot outvote the label and only removing it clears this route. (b) A
  head-bound veto fails it: an authorised `Security:` comment naming the
  head in any form other than the clearance forms below - `Security:
  BLOCKED at <sha>` included - so a veto already blocks in the window
  before the label is applied. Otherwise `risk:T3` plus
  `area:security|auth|secrets|deploy` needs an explicit clearance from an
  authorised account naming the full head sha: `Security: no blocker at
  <sha>` or `Security: CLEAR at <sha>`; every other tier and area prints
  `n/a`. A later `Security:` comment about the same head supersedes an
  earlier one, `Security: void` clears it back to unset, and a comment
  about another sha is ignored.
- `R3 owner` - `risk:T3` needs an Owner row naming the head sha from the repo
  owner (`author_association: OWNER`) or a login in `MERGE_GATE_OWNER_LOGINS`,
  in either documented form: the delegated `Owner approval — <head sha> — by
  ...` and the canonical `Owner approval — <head sha> at <ISO>`. A member with
  write access cannot write it, and short prefixes or other shas do not count.
- `R4 ordering` - a `CHANGES_REQUESTED` at the head sha after the newest
  `APPROVED` at that sha fails. Only an authorised reviewer's change request
  counts, so an outside account cannot pin a PR red.
- `R5 state` - not draft, has `state:merge-ready`, lacks `state:hold`.

Every rule that reads a review requires it to bind the head: its `commit_id`
equals the head, its body's `Verdict: ... at <sha>` line (when present) names
the same sha, and its `submitted_at` is not before the head commit's committer
date. `commit_id` is mutable - a review can be retargeted to a newer commit -
while the body claim and the submission date are not.

Every payload is validated before the rules run: a missing or unparseable
required field (review state, commit id, `submitted_at` - reviews have no
fallback to `created_at` - login, label name, the `draft`/`merged` flags, the
head commit payload) prints `FAIL R0 input:` and exits non-zero, on a merged PR
too. An API error prints `FAIL R0 api:`, and a run that cannot start (no
`GITHUB_TOKEN`) prints `FAIL R0 config:`; both exit non-zero. There is no path
that treats unreadable data as a pass.

A merged PR has no labels left to gate, so `R5 state` prints
`n/a (merged; nothing left to gate)` and the run exits 0 when `R1`-`R4` pass;
an open PR keeps the draft/`state:merge-ready`/`state:hold` rule. Exit status
is 0 only when all five pass. The check is inert until the
repository ruleset adds `merge-gate` as a required status check; adding it to the
required list before this workflow exists on `main` blocks every PR with
"Expected — Waiting for status to be reported", so promote the workflow first.

Run it locally:

```sh
GITHUB_TOKEN=... python3 scripts/merge_gate.py --repo HugoXK/lares --pr 123
```

## Memory controls (P17)

Users need to correct memory in bulk, forget a topic, and stop a fact from being
written in the first place. Every destructive path previews first and executes
against a signed, short-lived token so the confirmed set cannot drift.

### Bulk patch and delete

`POST /v1/memories/bulk/preview` names explicit ids (at most 400 ids, at most
200 matched) and returns the matched count, bounded samples/diffs, and a
confirmation token (`BULK_CONFIRM_TTL=300s`). `scope` and `scope_id` may narrow
the ids to one scope: an id outside it is skipped exactly like an invisible one,
and an unknown `scope` is `400`. `scope_id` must be a non-empty, unpadded string
of at most 256 characters; a padded or over-long value is a `400`. The token
pins the exact ids and a content hash per row, so nothing can widen the set
after the user saw it and a relic written between preview and confirmation is
not swept in. `PATCH`/`DELETE /v1/memories/bulk` take only that token and apply
the whole set in one repository transaction: a row whose state moved is `409
preview_stale` with `ids` naming it and zero writes, a missing or invisible id
is `not_found` and skipped, and replaying a delete token converges on
`not_found`. The response is per-id `results` in the token's id order plus
`token_replay_safe` and `decision_id`.

Delete tombstones with `deleted_at`, `deleted_by`, the exact `previous_meta`,
and one `undo_token` for the whole batch. `POST /v1/memories/undo` restores
every row carrying that token within 24 hours, applying and reporting each row
one at a time (`results` with `restored`/`expired`/`failed`): a save that fails
mid-loop leaves the row tombstoned and retryable, an all-expired batch is `410
undo_expired`, and an all-failed batch is `500 undo_failed`. Hard delete is not
a user-facing bulk option:
DSAR erase and retention are the only hard-delete paths.

Patch fields are `text`, `importance`, and `pinned`. A patch that changes text
re-embeds the relic; every patch bumps `revision` and records `updated_by`.
Bulk events are attributed to the relic owner and carry the acting principal in
`actor`, so the subject's activity feed and DSAR erase both see them.

The CLI calls the same service path: `lares memory bulk --patch FILE` or
`--delete --ids 1,2,3` previews and prints the token (exit 2), and
`--confirm TOKEN` applies it (exit 0; `3` preview stale, `4` invalid token).

### Forget topic

`POST /v1/memories/forget-topic/preview` scores active relics against the topic
with token Jaccard plus containment, and dense cosine when stored embeddings
exist. The score is the maximum component; `FORGET_TOPIC_THRESHOLD=0.34` and the
candidate pool is capped at 200. The preview returns each match's component
breakdown and signs the exact id list. A caller can pass `exclude_ids` for a
per-item opt-out; the exclusions are part of the signed request hash, so the
execute call must repeat them. Execute deletes only the confirmed ids, so a
newly written relic about the same topic survives until the next preview.

### Do not remember

`POST /v1/memories/do-not-remember` stores a normalized token pattern for the
caller (200 characters / 16 content tokens). Rules are checked at **write
admission**, before reconciliation: a blocked candidate is neither written nor
allowed to supersede an existing preference. The reply still succeeds. The
`memory.rejected` audit event carries the rule ids and SHA-256 hashes of the
blocked text, never the text itself, and increments
`lares_memory_rejected_total{reason="do_not_remember"}`. Patterns are matched on
token boundaries, so `tea` does not match `teapot`. Broad rules (common words,
very short tokens, or no searchable words) are accepted with a warning rather
than silently ignored.

```bash
# Preview, then apply a patch of explicit ids.
TOKEN_JSON="$(curl -s -X POST "$BASE_URL/v1/memories/bulk/preview" \
  -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' \
  -d '{"operation":"patch","ids":["mem_a","mem_b"],"patch":{"pinned":true}}')"
CONFIRM="$(printf '%s' "$TOKEN_JSON" | python3 -c 'import json,sys; print(json.load(sys.stdin)["token"])')"
curl -s -X PATCH "$BASE_URL/v1/memories/bulk" \
  -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' \
  -d "{\"token\":\"$CONFIRM\"}"

# Audit one subject's memory edits.
lares audit memory --user u1
lares audit memory --user u1 --json

# Labelled-set gate: topic precision, undo, and pattern accuracy.
lares bench --suite controls

# Memory suite: seeded recall/abstention world; --report archives the JSON.
lares bench memory --seed 7 --report /tmp/mem.json
```

`memory_patterns` is a tenant/user row with a unique `(tenant_id, user_id,
pattern)` constraint, so re-adding a rule is idempotent. DSAR erase removes the
subject's rules and DSAR export includes a `patterns` section.

### Relationship audit

`lares audit relationship --character <id> [--user keeper] [--tenant <id>]`
renders the event log with each decoded delta and cumulative state after it (a
replayed state curve from neutral, clamped to `[0, 1]` like `apply_event`),
plus stored state and deterministic decay at `--now` / `--half-life`. `--limit`
keeps newest rows (default 200, 0–5000) and reports `truncated`; `--json`
returns the same structure. `--tenant` (or `LARES_TENANT_ID`) pins the lookup
and refuses other tenants with `character_not_found`; the audit is read-only.

```sh
lares audit relationship --character chr_aurelia --user keeper --now 1700000000
lares audit relationship --character chr_aurelia --limit 20 --json
```

A rule is enforced against the subject that wrote it, so a rule whose subject no
longer stores anything is inert: stored, listed, and unable to match. The listing
says so. `GET /v1/memories/do-not-remember` returns `subject_present` per rule -
true when the tenant still stores a conversation or a memory for that subject, or
when it is the caller's own subject - and the tenant-wide `orphaned` and
`subjects` counts. An operator who needs the whole tenant passes `all=true`
(admin, `static` or `api_key`; a member gets `403 subject_mismatch`), which is
the only way to see another subject's rules:

```bash
curl -s "$BASE_URL/v1/memories/do-not-remember?all=true" -H "Authorization: Bearer $TOKEN"
# {"patterns":[{"id":"pat_...","user_id":"bob","subject_present":false,...}],
#  "count":1,"subjects":1,"orphaned":1}
```

Reachability is computed at read time from `conversations` and `memories`, with no
schema change and no background sweep: a rule flips back to `subject_present: true`
as soon as its subject writes again.

Admission runs at conversation creation and on every turn, before anything is
stored: a principal that may not speak for the conversation's `user_id` gets
`403 subject_mismatch` and nothing is written - no conversation row, no
`message.user` event, no message row, no memory row, no rule row, and
`conversation.turn` is unchanged. On the turn path the check runs after the
safety verdict, so a self-harm turn still gets its support reply. The
write path runs the same admission for extraction work that builds no turn
(an async worker), so a rule and the memories it governs cannot disagree about
their subject.

**Upgrade note (authentication enabled).** Before this change a rule was keyed
by the `user_id` in the request body while memories were keyed by the
conversation's `user_id` (default `keeper`). Conversations created under that
behaviour can still carry `user_id=keeper`; a session or OIDC principal
(`member`) may not own `keeper`, so each turn on such a conversation now fails
with `403 subject_mismatch` instead of writing to another subject. There is no
migration and none is planned: create the conversation under the principal
(omit `user_id`, which now follows it) and the rule it creates will match. The
static operator token (`LARES_TOKEN`, an admin principal) may still name another
subject, so operator scripts are unaffected, and turning authentication off
restores the old body-named behaviour.

## Tenant key custody

`lares/keyring.py` is the custody half of the #49 cipher work. Keys live in one
file per tenant under `LARES_KEY_DIR`:

```bash
install -d -m 0700 /var/lib/lares/keys
# Provision the file out of band; do not paste key bytes into a shell history.
#   <tenant>.key  mode 0600, owned by the lares process
# LARES_KEY_DIR=/var/lib/lares/keys
```

A key file is JSON with a non-empty `key_id`, a base64 32-byte `key`, and
`created_at`. `Keyring.load` refuses a key that is missing, a symlink, not a
regular file, owned by another uid, or not exactly `0600`; it does not repair
the mode, because a silently loosened key is how one becomes world-readable.
The `key_id` travels with the bytes so a later rotation can decrypt with the id
recorded on a row instead of whichever key is current. `Keyring.list_tenants`
ignores files that are not `<tenant>.key`. Key bytes stay out of logs:
`repr(Keyring)` shows only the key directory, and `repr(KeyMaterial)` shows the
tenant, key id and path with the bytes replaced by a redacted marker, so either
string is safe to log.

`Keyring.rotate(tenant)` generates a new current key and moves the predecessor
into a `retired` list in the same `0600` file. New writes seal under the new
`key_id`; `Keyring.load_key(tenant, key_id)` still returns the retired key, so a
blob framed before the rotation keeps opening during the dual-read window. The
rewrite is a same-directory temp file plus `os.replace`, and a malformed retired
entry is refused rather than skipped. The temp name is unique per attempt, and
`shred` refuses while any `.tmp*` sibling of the key remains, so a crashed
rewrite neither wedges the next rotation nor survives a shred. Shredding the
tenant removes the whole history with the file, so no retired key survives a
shred. `rotate` refuses an id that is current or retired, since the read path
resolves the current id first. Two processes must not rotate the same tenant
concurrently: the rewrite is not locked, so the later writer would replace the
earlier one's `retired` list.

The production cipher is `AesGcmCipher` (P46b-1): AES-256-GCM with a 96-bit
random nonce, a self-describing
`magic|version|key_id_len|key_id|nonce|ciphertext` frame, and
`tenant_id\0key_id` as associated data. A blob copied to another tenant (even
one whose key file holds the same bytes under the same key id), opened with
another key, or edited in transit raises `CryptoError`; it never returns bytes,
and every authentication failure logs `security.cipher_auth_failed` and
increments `lares_cipher_auth_failed_total{operation="open"}`. Select it
explicitly and install the extra:

```bash
pip install 'lares[crypto]'
# LARES_CIPHER=aead LARES_KEY_DIR=/var/lib/lares/keys
```

An unavailable `cryptography` install is a construction error, and selecting
`aead` without `LARES_KEY_DIR` pointing at an existing directory is refused at
construction rather than on the first `seal()`; neither is a fallback to
`DevCipher`. `DevCipher` remains framing-only and refuses to start unless
`LARES_INSECURE_KEYS=1`; it logs `security.insecure_cipher` and increments
`lares_insecure_cipher_total{operation=...}` on every call.

Selecting the adapter alone does not seal anything. Message text is sealed
when `LARES_AT_REST=seal` and `LARES_CIPHER=aead` are both set:

```bash
# LARES_CIPHER=aead LARES_KEY_DIR=/var/lib/lares/keys LARES_AT_REST=seal
```

At that point `messages.text` and `memories.text` are written as prefixed,
authenticated frames and opened at the repository boundary, so every route (a
branch copy, a rollback, a DSAR export) sees plaintext and stores ciphertext. A
memory has no tenant column: it is sealed under the tenant of its character
path, the same rule the adapters use to attribute the row. Rows written before
the switch are still readable plaintext until `lares crypto backfill` rewrites
them. A prefix that fails to authenticate raises `CryptoError` instead of
returning the blob. `seal` refuses `DevCipher`, so the framing adapter cannot
be mistaken for encryption. `lares_at_rest_writes_total{kind}` and
`lares_at_rest_opens_total{kind,state="sealed|legacy"}` show coverage; a
sustained `legacy` series means rows still predate the switch.

A pending tool approval (`memory_approvals.payload_json`) is sealed the same
way: the payload is the request the PII detector just flagged, so it is framed
under the row's tenant and opened for `get`/`list`/resolve and the DSAR export.
A row written before the switch keeps its plain object until it is rewritten.

`turn_traces.prompt_preview` is sealed the same way, under the trace row's own
tenant. It is a redacted summary rather than the prompt, but it still quotes the
caller, so it is treated as payload: the wrapper seals it on write, keeps the
adapter's merge inside the transaction, and opens it for `get`/`list` and the
DSAR export. The `spans_json` blob is sealed by the durable adapters
themselves: they open the existing row before merging by span id and seal the
result in the same transaction, so a late extraction keeps the turn's earlier
spans and the stored column holds no readable attributes. A row moved to
another tenant, or a blob edited in place, raises `CryptoError` on read.

Media uploads are **not** sealed yet: `media_assets.content` is a raw column
with no seam wrapper, and `lares crypto check` does not scan it, so the report
cannot see the gap. A deployment running `LARES_AT_REST=seal` therefore refuses
`POST /v1/media` with `503 media_sealing_unavailable` instead of storing bytes in
clear behind a report that says the store is sealed. Sealing that column is its
own slice; until it lands, keep uploads on a deployment that does not set
`seal`, or accept the refusal there.

### Sealing rows written before the switch

`lares crypto backfill` rewrites the legacy plaintext rows through the same
wrappers the traffic path uses, so nothing is re-implemented for the migration:

```bash
# whole store, one page at a time; --dry-run counts without writing
lares crypto backfill --dry-run --json
lares crypto backfill --batch 500
# one tenant only
lares crypto backfill --tenant acme
```

Each table is paged by a keyset cursor (`id > last_seen`, `turn_id > last_seen`),
so a run is safe to interrupt and start again, and a row the write refuses —
its conversation was erased while the store held it — is counted in `skipped`
instead of being re-fetched forever. A second run reports the refusals and zero
rewritten rows; `lares crypto check` stays the authority on whether any
plaintext remains. Rotation and the residency matrix remain follow-ups tracked
by ADR 0012.

### Proving coverage and a shred

`lares crypto check` counts the sealed and still-plaintext payload rows from
the raw columns, without decrypting anything:

```bash
lares crypto check --tenant acme --json
lares crypto check --require-sealed          # exit 1 if any plaintext remains
lares crypto check --tenant acme --require-shredded
```

`--require-shredded` fails if the tenant key is still present or if any
plaintext row remains. Sealed rows with an absent key are the proof: the bytes
are still stored and cannot be opened. The same report is what makes a
forward-only migration honest — a nonzero `legacy` count means rows written
before the switch are still readable.

### Rotating a tenant key

`lares crypto rotate` makes a new key current and then re-seals the tenant's
payload rows under it:

```bash
lares crypto rotate --tenant acme                 # rotate, then rekey
lares crypto rotate --tenant acme --no-rekey      # rotate only
lares crypto rotate --tenant acme --key-id kid-7  # choose the new id
lares crypto rekey --tenant acme --dry-run        # count rows only
```

The rotation itself never rewrites stored bytes. It moves the predecessor into
the file's `retired` list, so old frames still open while the new key is
current. Rekeying reads each row through the normal open path (which resolves
the frame's `key_id`, retired or current) and writes it back through the normal
seal path (which uses the current key). Messages are re-sealed per conversation
with `replace_messages`, memories with `save_memory_if_present`, and traces with
`merge_turn_trace_if_conversation_exists`; all three refuse a row whose
conversation or character was erased while the rekey ran. A rekey run is
repeatable: it re-seals every row of the tenant and reports what it rewrote, so
an interrupted run can simply be started again.

A default `rotate` validates `--batch` and builds the sealing seam *before* it
touches the key file, so a non-positive batch or a missing/insecure cipher
returns 2 with the current key unchanged. If the rotation itself succeeds but
the re-seal then fails, the command exits 1 and names the new key id; finish
with `lares crypto rekey --tenant acme` rather than rerunning `rotate`, which
would retire another generation.

Recycling the retired key is a separate, deliberate step: after a successful
`crypto rekey`, `crypto check --tenant acme --require-sealed` should report no
legacy plaintext, and only then should the retired entry be removed from the
`0600` file. A shred deletes the whole file, including every retired
generation.

Crypto-shredding is the one destructive key action that is implemented:
`shred_tenant` stages `<tenant>.key` as `<tenant>.key.shredding`, appends one
`tenant.key_shredded` event carrying the tenant id and key id, and only then
deletes the staged file. If the event write fails, the key is restored; if the
final delete fails, the event is already durable and the call raises
`ShredError` naming the staged file. A leftover `.shredding` file is not a
loadable tenant key and is reported by `Keyring.list_staged`; it is never
silently overwritten by a later shred. No key bytes appear in the event.

The operator commands are in the existing `lares keys` group (the same group
that mints scoped API keys):

```bash
lares keys check --no-database   # key files only
lares keys check                 # also list data tenants with no key
lares keys check --json
lares keys shred --tenant t1 --confirm t1
```

`keys check` exits 1 for a key that is not regular, `0600`, process-owned and
valid, for a staged `.shredding` file, and for a tenant that owns a character,
conversation, or memory but has no loadable key. It exits 0 on a clean
directory. `keys shred` requires the tenant id twice — once in `--tenant`, once
in `--confirm` — and refuses any other confirmation before touching the key.
It prints the `tenant.key_shredded` event id and key id on success.

## Data and backups

SQLite with WAL is the local store. Back up by stopping writes or using the
SQLite backup API, then copy the database plus `-wal` and `-shm` files.

```bash
sqlite3 lares.db ".backup 'lares-backup.db'"
```

`lares` can take and prove that copy itself:

```bash
lares backup snapshot --database sqlite:////var/lib/lares/lares.db --out /backups/2026-12-05
lares backup verify --snapshot /backups/2026-12-05 --target /var/lib/lares/lares.db
```

`snapshot` copies through the SQLite backup API and writes a manifest beside the
copy. `verify` restores the copy into a scratch database, so it never touches the
live one, and fails with the table and row count that differ when the copy does
not match its manifest. A snapshot whose `schema_version` is not the target's is
refused before a restore starts: migrate the target to that version, or take a
fresh snapshot. A Postgres snapshot is verified by its digest plus
`pg_restore --list`; a Postgres `--target` is compared through the same arm,
with the password supplied in `PGPASSWORD` rather than on the command line.

`lares backup drill --snapshot <dir> --report <file>` restores a SQLite snapshot,
times the scratch restore and comparison, and records the RPO actual plus the
keys-free restore outcome; the artifact is the input to the quarterly drill. It
does not measure the runbook's RTO (start the real restore, then a clean `lares db
check`), so `rto_measured` is false and `restore_seconds` is only a lower bound.
A Postgres snapshot is refused by the drill in this build because the verifier
only lists the dump. The full procedure — targets, Postgres logical-dump limits
and the physical-backup PITR path, key location, and the restore-without-keys
failure mode — is in [RUNBOOK-BACKUP.md](RUNBOOK-BACKUP.md).

For Postgres, use your managed backup/PITR. Test restore regularly.

A backup carries what the database carries: outbound webhook signing secrets
(`webhook_endpoints.secret`) are stored in the clear because signing needs the
key, not a verifier (ADR 0006). Encrypt backups and treat a restore target with
the same care as the token store.

## Relationship inspection

`GET /v1/relationships/{characterId}?user_id=<id>&limit=<n>` returns the stored
`trust`, `intimacy`, `tension`, and legacy affinity fields plus a deterministic
`decayed` view computed at the server clock `as_of` and the newest decoded
events (`events_total` counts the full log, `limit` defaults to 20 and is bounded
to 0–200). The same read model is available to operators offline:

```sh
lares relationships show --character <id> [--user keeper] [--limit 20]
lares relationships show --character <id> --now 1700000000 --json
```

`--tenant` verifies that the character belongs to the named tenant. The CLI
reads without writing a relationship row; `--json` emits the exact API payload.

## Data subject requests (DSAR)

`GET /v1/dsar/:userId/export` and `POST /v1/dsar/:userId/erase` are
owner/admin-gated. Erase is a hard delete inside a single transaction; the
`dsar.erased` marker (subject id plus counts) is the only record the erase itself
writes. Operator-only `auth.session.issued` rows also survive erasure — they
carry `subject_user_id`, which the structural matcher deliberately does not
treat as `user_id` — and neither record carries message text.

Export returns memories, conversations with their messages, relationships,
transactions, and moderation logs, while erase also clears embeddings, events,
proactive records, blocks, subscriptions, idempotency keys, and outbox rows;
#120 (slice G4) converges export and erase onto one inventory.

`lar_state` was audited for the DSAR inventory in #611. The persisted payload
is exactly `lar_id, mood, energy, affinity, last_interaction_at, last_tick_at,
pending`; no key names a user. The audit classifies `lar_id`, `mood`, `energy`
and `last_tick_at` as not user-derived, `affinity` and `last_interaction_at` as
user-derived (interaction sentiment and timing), and `pending` as unknown
(free text, today only `life-event:<epoch>` stamps). Seeded rows carry no
user-id or email shape, and `tests/test_dsar_lar_state_audit.py` fails if
`LarState` grows an unclassified key or if a positive control goes undetected.
[ADR 0018](adr/0018-lar-state-dsar-scope.md) records the decision: `lar_state`
is out of DSAR subject erase/export scope and is retained per character. There
is no subject linkage to select on, the two user-derived values are aggregates
with no user-id or email shape, and deleting the row would reset shared
character state for every user of that character. Both exemption maps cite it,
`erased["lar_state"]` stays 0, and `tests/test_dsar_lar_state_audit.py` remains
the drift guard.

On Postgres (#118) the `erased` payload has an `outbox` key (an
integer) alongside the keys it already returned. Erase deletes the subject's
`outbox` rows and the matching `outbox_consumers` offsets in the same
transaction. Matching is structural: a `user_id` equal to the subject, or an
`id` / `*_id` / `ids` / `*_ids` value equal to one of the subject's conversation
or message ids — those keys are compared to the conversation and message ids,
never to the user id, which is why an event carrying only `subject_user_id`
survives. An event that belongs to another user is kept even when its free
text mentions the subject — a row like `{"user_id":"u2","note":"u1 said hello"}`
survives, and `tests/test_postgres.py` asserts exactly that. SQLite and
in-memory erase already behaved this way (#97).

On SQLite the outbox tables are part of schema v8 (#105): a v7 file upgrades
through `migrate()` at startup, the DDL is idempotent, and queued rows survive
the upgrade. On Postgres the same tables still come from idempotent
`CREATE TABLE IF NOT EXISTS` DDL replayed on connect — that adapter keeps its
own migration list and reports version 7. Both paths are forward-only; there is
no downgrade path.

The outbox has a live producer since P01b-2b. Every audit event written inside
a turn trace also writes one pointer-only row (`webhook.deliver`) in the same
repository transaction: the row names the event id and the subject (`user_id`),
never the event payload, so no message text reaches the outbox. An event
emitted outside a trace — or while tracing is disabled, because then no
`turn_traces` row can make it traceable — keeps the direct webhook fan-out
instead, so exactly one active path delivers each event. The turn's
`message.user` event is written after its user message and inside the traced
block, so a refused turn (policy 403 or budget 402) writes neither a message
nor an event.

A `Dispatcher` with registered handlers must run to turn those rows into
deliveries: `Worker.tick()` delivers one batch per tenant with pending rows,
and `lares events dispatch --tenant <id>` does one batch on demand. The
registered handler re-reads the event and enqueues its deliveries through the
durable job queue (`webhook_delivery`), so retries stay on that queue and a
pointer whose event was erased is consumed without delivery. If nothing runs,
undelivered rows accumulate (and DSAR erase still removes the subject's rows
and offsets).
`lares events list|dlq|replay` inspect and requeue. `list` and `dlq` accept
`--tenant`, `--type` and `--since`; without `--tenant` they inspect every
tenant, and with it they read that tenant only. `replay` accepts the same
filters alone or one or more explicit ids (never both). A filtered replay
selects pending rows in `(available_at, id)` order, resets only those rows, and
stops at `--limit`. The repository API treats an omitted `tenant_id` as the
same `default` sentinel storage stamps on an envelope that names no tenant;
only `list_outbox_events(all_tenants=True)` reads every tenant, which is what
DSAR export uses. `--tenant` keeps one tenant's consumer from claiming or
replaying another tenant's payload. `lares events dispatch --tenant <id>`
delivers one batch with the handler map the server registers
(`App.outbox_handlers()`); the tenant is required, and an unscoped dispatch is
refused with exit 2 and `tenant_required` before anything is claimed. The
default map contains the `webhook.deliver` fan-out handler, so dispatch works
with no flags; pass `--handlers module:attribute` to supply a different map.
When the resolved map is empty it refuses before claiming anything — exit 1,
`no handlers registered; refusing to claim outbox events`, no row touched and
no dead-letter movement — so it can never burn the queue into failures.

## Media quarantine

Media is served only after an explicit approval. `POST /v1/media` accepts
`{content_base64, mime}`, refuses a MIME or size outside `MediaPolicy` before
storing, writes the row as `quarantined`, and enqueues a `media_scan` job. The
worker runs the scanner port and stores its verdict. `GET /v1/media/{id}`
answers `409 media_not_ready` for anything that is not `approved`.

- The shipped scanner is `DenyUnknownScanner`: every upload is quarantined for
  a human. A provider exception, a malformed payload, or an `unknown` decision
  also quarantines; no failure path approves.
- `GET /v1/media/reviews` lists quarantined assets without their bytes;
  `?state=rejected` lists the rejects. `POST /v1/media/reviews/{asset}` takes
  `approved` or `rejected` and a note. The `reviewer` role (admins may act) and
  the `media:review` key scope are required. A decision is claimed once, so two
  overlapping reviews give one `200` and one `409`.
- `LARES_MEDIA_MIME_TYPES`, `LARES_MEDIA_MAX_BYTES`, and
  `LARES_MEDIA_RETENTION_DAYS` set the policy; `retention_until` is stamped at
  upload. A retention sweep is a follow-up on #46.
- Dedupe is per tenant: the same SHA-256 returns the existing asset inside one
  tenant and creates a separate row for another. A cross-tenant read is `404`.
- DSAR erase removes the uploader's assets and their review chain. The JSON
  export does not carry binary payloads; the owner reads the chain instead.
- Inspect one asset with `python3 -m lares audit media --asset <id>`; the output
  lists the asset's tenant, state, uploader, digest, size, scan labels and
  retention deadline, then upload, scan and review events in time order, each
  with its `decision_id`, reviewer and note. `--json` carries the same without
  the bytes, `--tenant` narrows the lookup, and an unknown asset exits `1`.
  Each media event type is read on its own so unrelated traffic cannot push an
  old chain out of view; `--limit N` (default 1000) bounds that read per type,
  and a full page is reported (`truncated   yes`, `"truncated": true`) rather
  than silently showing a shorter trail.
- Run the refusal drill with `python3 -m lares bench --suite media`; a clean run
  ends `14/14 cases, 0 unapproved read(s) served, positive control served`.

## Outbound webhooks

Schema v14 (#53) adds `webhook_endpoints` and `webhook_deliveries` on SQLite
and Postgres; a v13 database upgrades forward through `migrate()` at startup
and reopen is idempotent. Endpoints store a tenant URL, an event subscription
list, and a `secret_hash` plus the signing secret; lists never return the
secret. Each event fans out one delivery row per matching active endpoint, and
the worker's `webhook_delivery` handler sends it.

Retries use jittered exponential backoff (base 2s, cap 1h): 5xx, 429, and
timeouts retry; every other 4xx dead-letters on the first attempt. Response
snippets are truncated to 256 bytes and credentials are redacted before
storage. The endpoint URL is re-validated on every attempt, so an endpoint
registered before the SSRF guard that now resolves to loopback/private space
is dead-lettered, not sent. Only `https` on port 443 or 8443 is accepted, and a
`30x` is answered as an error rather than followed.

Rotating an endpoint's secret takes effect immediately: `save_webhook_endpoint`
overwrites `secret` and `secret_hash` in place, so a receiver that has not
switched to the new secret starts failing verification on the next delivery.
There is no grace window — rotate by registering the new secret with the
consumer first, then saving it here.

Operate it with:

```
lares webhooks list --json
lares audit webhooks --json
lares webhooks replay --delivery <delivery-id>
lares webhooks replay --since 2026-12-01T00:00:00Z
```

Replay keeps the delivery id and idempotency key, resets the attempt counter,
and enqueues one fresh job. Delivery rows for a subject's events are removed by
DSAR erase; endpoints are tenant configuration and are exempt.

## Runbook

| Symptom | Check | Action |
| --- | --- | --- |
| readiness fails | `GET /ready` | repository check is `not_ready`: inspect path, disk, migrations; `degraded`: read the failing check (keyring, cipher, outbox, mode) |
| 500s | logs by `request_id` | inspect traceback; roll back the last deploy |
| 502s | provider status, key, quota | rotate key or fall back to deterministic |
| 429s | `lares_requests_total{status="429"}` | raise limits or fix a hot client |
| slow p95 | model latency, SQLite lock | stream, index, move to Postgres |
| disk full | `/data` usage | rotate logs, prune events, expand volume |
| auth failures | token expiry, secret drift | re-issue session, restart with one secret |

## Scaling

1. Run the Postgres adapter (`LARES_DATABASE_URL=postgresql://...`).
2. Move rate limits and idempotency to Redis.
3. Run multiple API replicas behind a load balancer.
4. Move memory extraction and proactive jobs to a queue worker.
5. Add a model router with per-character budgets and fallback.

## Security checklist

- [ ] Authentication enabled outside loopback.
- [ ] TLS terminated at the gateway.
- [ ] Secrets from the environment or a secret manager.
- [ ] Database backups encrypted.
- [ ] Rate limits and body limits configured.
- [ ] Logs do not contain message bodies or tokens.
- [ ] Moderation and DSAR flows verified.
- [ ] Dependency and container images scanned.