<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/lares-wordmark-dark.svg">
    <img src="docs/images/lares-wordmark.svg" alt="Lares · 家灵" width="620">
  </picture>
</p>

<h3 align="center">Lares · 家灵</h3>

<p align="center">
  <b>Companions that remember, live, and stay themselves.</b><br>
  An agent-native companion engine: causal memory, a persistent self, and
  proactive care that respects the person on the other side.
</p>

<p align="center">
  <a href="https://github.com/HugoXK/lares/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/HugoXK/lares/actions/workflows/ci.yml/badge.svg?branch=main"></a>
  <img alt="Python" src="https://img.shields.io/badge/python-%E2%89%A53.11-3776AB?logo=python&logoColor=white">
  <img alt="Runtime dependencies" src="https://img.shields.io/badge/runtime%20deps-0-success">
  <img alt="Tests" src="https://img.shields.io/badge/tests-5001-brightgreen">
  <img alt="Coverage" src="https://img.shields.io/badge/coverage-91%25-green">
  <a href="LICENSE"><img alt="License" src="https://img.shields.io/badge/license-Apache_2.0-green"></a>
  <img alt="Status" src="https://img.shields.io/badge/status-v0.2.0-blue">
</p>

<p align="center">
  English | <a href="README.zh.md">中文</a> ·
  <a href="docs/ARCHITECTURE.md">Docs</a> ·
  <a href="docs/COMPANIONBENCH.md">Benchmark</a>
</p>

---

> **Status:** `v0.2.0` (2026-12-21). The engine, the HTTP service, the operator
> CLI, and the reference adapters are implemented and tested: **5,001 tests**,
> **91% branch coverage**, CompanionBench v0 + v1 plus the memory, drift, media,
> controls, multilingual, adversarial and long-horizon suites passing, `ruff`
> clean. The mobile client, the hosted product, and a classifier-based safety
> cascade are next. This is a production-shaped reference, not a finished
> consumer app.

Lares is an **agent-native companion engine**. It gives a character the three
things most chat products cannot keep at once:

1. **Memory with a causal shape.** Facts, events, promises, and corrections are
   stored with provenance, decay, and branch isolation. A rollback never leaks a
   future the user did not choose.
2. **A life of its own.** A persistent runtime tracks mood, energy, and affinity,
   and a proactive policy decides when a message is worth the interruption.
3. **A stable self.** A character card compiles into a reviewable `PersonaSpec`
   plus a deterministic critic, so the voice survives long conversations and
   model swaps.

The reference core is deliberately **dependency-free**: it runs on the Python
standard library so the mechanics can be read, replayed, and ported. The product
agent layer is designed around **DeepSeek Harness (`dsh`)** and its plugin
ecosystem; the bridge lives in
[`plugins/dsh-plugin-lares`](plugins/dsh-plugin-lares).

## Table of contents

- [Why Lares](#why-lares)
- [What it is](#what-it-is)
- [What it is not](#what-it-is-not)
- [Features](#features)
- [Core concepts](#core-concepts)
- [How it works](#how-it-works)
- [Architecture](#architecture)
- [Quick start](#quick-start)
- [The web console](#the-web-console)
- [Command line](#command-line)
- [Configuration](#configuration)
- [HTTP API](#http-api)
- [Memory model](#memory-model)
- [CompanionBench](#companionbench)
- [Security and privacy](#security-and-privacy)
- [Deployment](#deployment)
- [Development](#development)
- [Project layout](#project-layout)
- [Documentation](#documentation)
- [Roadmap](#roadmap)
- [FAQ](#faq)
- [Contributing](#contributing)
- [License](#license)
- [Built with](#built-with)
- [Related projects](#related-projects)

## Why Lares

In ancient Rome, every household had its **Lares** — guardian spirits of the
hearth, the family, and its memory. They were not gods of war or commerce. They
were the small, local presence that made a house a home.

That is the product thesis. Most AI companions are **sessions**: you open a chat,
the character forgets, you close it. Lares is built around **presence**:

> She remembers your story. She has a life while you are gone. She is still
> herself after the model changes.

The name also gives the product a vocabulary instead of a feature list:

| Term | Meaning |
| --- | --- |
| **Lar** | one character (singular) |
| **Lares** | your collection of characters |
| **Lararium** | the home/shelf where your Lares live |
| **Keeper** | the user — the person whose story is being kept |
| **Relic** | a memory with provenance |
| **Canon** | the fixed facts of a character |
| **Hearth** | the proactive scheduler and its quiet hours |

## What it is

- **A companion engine**, not just a prompt. It owns state, memory, persona,
  proactivity, and safety as separate, testable mechanics.
- **A reference implementation** of the design in [`docs/DESIGN.md`](docs/DESIGN.md),
  written in the Python standard library so the mechanics are auditable.
- **A bridge to DeepSeek Harness (`dsh`)**: the agent loop, model adapters, tools,
  and plugin ecosystem live on dsh; Lares supplies the companion semantics.
- **Local-first by default**: no telemetry, no hidden network calls, no provider
  lock-in. A model is optional.
- **A benchmark**: CompanionBench v0 checks memory recall, branch isolation,
  persona critique, quiet hours, and the safety gate on every run; v1 adds
  contradiction, future-leak, correction, and proactive simulation rates.

## What it is not

- **Not a model.** Lares routes to models; it does not train one.
- **Not a character marketplace.** The first product ships curated characters,
  not an open UGC economy.
- **Not an NSFW product.** The default policy is `nsfw: false`, age-gated, and
  designed to pass app-store review.
- **Not a finished mobile app.** The client and BFF are on the roadmap; this
  repository starts with the engine and its reference service.
- **Not a single-provider wrapper.** The model layer is a seam, not a dependency.

## Features

### Memory with a causal shape

- **Relics, not strings.** Every memory has a kind (`fact`, `event`,
  `preference`, `promise`, `relationship`), importance, confidence, provenance
  (turn and message), a branch, and a status (`active`, `superseded`,
  `tombstoned`, `quarantined`). See [`lares/memory.py`](lares/memory.py).
- **A write pipeline, not blind insertion.** Extracted candidates are deduplicated
  and contradictory preferences are superseded, so "I prefer tea" replaces
  "I prefer coffee" instead of living beside it (`plan_writes`).
- **Hybrid retrieval.** Relevance combines keyword overlap, CJK character
  bigrams, and optional embeddings; the final score also weighs importance and
  recency, under a hard context budget (`max_chars`).
- **Branch isolation.** Fork copies active memories copy-on-write; rollback
  tombstones everything written after the chosen turn. The abandoned future is
  unreachable, not merely hidden by a prompt.
- **Idle maintenance.** Decay, deterministic consolidation (never across
  branches), embedding backfill, and retention pruning run inline or on the job
  queue. Pinned relics skip decay at the kernel level.

### A self that persists

- **Card to spec to prompt.** SillyTavern V2/V3 and native cards compile into a
  `PersonaSpec` with identity, traits, voice, boundaries, relationships, canon,
  and examples. Prompt sections render under a character budget.
- **A deterministic critic.** Replies are scored for OOC markers, blocked topics,
  length, and canon references; a model-backed judge plugs into the same port.
- **Versions, not edits.** Every card save appends a `persona_versions` row under
  a structural semver policy, and a conversation pins the version it started on.
  `lares persona diff` reports what changed between two versions, `lares persona
  rollback` appends the old spec back with `rollback:<id>` provenance, and a bulk
  upgrade previews a signed batch over mismatched pins before applying it.
- **A voice you can measure.** A deterministic seven-feature style vector scores
  a reply against a character's consented exemplar bank. An approved turn is
  promoted with an explicit consent flag, at most three exemplars are injected as
  delimited few-shot data under a rendered-token cap, and `lares voice audit`
  prints the bank, the profile, and the decisions behind them.
- **Canon is executable.** Structured rules compile to typed checks with
  `hard`/`soft` severity and a per-character policy, where `shadow` keeps a
  violation report-only. Every repair candidate records a `canon.evaluate` span,
  and `lares audit persona --turn` renders the rules, the violations, and the
  repairs without the reply text.
- **Persona experiments.** Weighted, order-invariant A/B assignment pins an arm's
  version when a conversation starts, logs the exposure, and reports per-arm
  outcomes with an integrity check over the exposure ledger.
- **A runtime with a life.** `LarState` tracks mood, energy, and affinity across
  sessions, and advances between interactions (`tick`, `interact`).

### Proactivity with a conscience

- **Utility before volume.** Candidates are scored for relationship gain and
  event value, minus interruption cost and generation cost.
- **Consent by construction.** Opt-in, quiet hours, a daily cap, a minimum gap,
  and a threshold are enforced in code. No message is sent just because the model
  can generate one.
- **A real scheduler.** `lares schedule` and the durable worker produce proactive
  ticks; decisions and outcomes are logged for audit.

### Safety and privacy

- **Pre-generation gates.** Age, explicit content, configured topics, and
  self-harm are screened before generation; self-harm routes to a support reply,
  never roleplay.
- **Post-generation screening.** Assistant output passes the same policy before it
  is returned or stored.
- **Tenant isolation and RBAC.** Session claims carry `tenant_id` and `roles`;
  cross-tenant reads return `404`, admin routes require the `admin` role, and
  session issuance requires an authenticated principal. A member can only
  reissue for its own subject and tenant; cross-tenant or cross-user issuance is
  admin-only and audited.
- **DSAR and retention.** Export and hard-delete per user across every table,
  including stored embeddings; the `dsar.erased` audit event survives by design.
  Events and finished jobs are pruned past a configurable retention window.

### World knowledge with a spoiler guard

- **Facts have an audience and a timeline.** `worlds`, `world_facts`
  (`public|faction|private|secret`, `valid_from`/`valid_to`) and
  `character_knowledge` are schema v32 on every adapter. A character sees a fact
  only when the tenant, world, visibility, time, and an explicit `knows` edge
  agree; writing a fact never grants knowledge, and a `knows=False` row revokes
  it without deleting the history.
- **The prompt carries only what the character may know.** Each turn renders the
  allowed facts under `LARES_WORLD_FACT_MAX_TOKENS`, re-checks every candidate at
  the injection boundary, and records one `world_knowledge` decision that
  replays from the turn's own snapshot.
- **Replies are scanned for what they should not know.** `lares.worldguard`
  matches verbatim and paraphrased leaks in English and CJK.
  `LARES_WORLD_SPOILER_GUARD` is `block` (the default: `422 world_spoiler` with
  fact ids only), `audit`, or `off`. A streamed reply is rescanned on every
  delta, so a leak stops the wire before the rest of the reply is written.
- **Operators can read the world.** `lares world show --world <id> [--character]
  [--as-of]` prints the facts with their visibility, validity window, and
  `can_know` verdict; `GET /v1/worlds/{worldId}/facts` serves the same rows to an
  admin session or a `world:read` API key.

### Relationships that remember

- **Three dimensions and an event log.** Trust, intimacy, and tension are clamped
  to `[0, 1]`, stamped on the commit that writes the event, and decayed
  deterministically at an explicit clock. A replayed turn is a replay inside its
  own conversation, so two conversations of one pair cannot collide.
- **The posture reaches the prompt and the policy.** Each turn renders the decayed
  posture as a short non-numeric instruction and records `relationship_mode` on
  the `chat.turn` trace. Proactive utility adds earned trust and subtracts
  unresolved tension, and a pair's effective threshold follows from both.
- **Audited and reversible.** `GET /v1/relationships/{id}` returns the stored
  state, the decayed view for the request clock, and recent events. `lares
  relationships show` and `lares audit relationship` render the same history,
  and a reset requires an explicit `RESET` confirmation plus a reason.

### Media, encryption at rest, and a verifiable audit trail

- **Media is quarantined until a reviewer approves it.** Uploads land as
  `quarantined`, a scanner port decides, and `GET /v1/media/{id}` refuses with
  `409` until the state is `approved`. A provider failure or an `unknown` verdict
  never approves, and every review appends one `media_reviews` row.
- **Payloads can be sealed at rest.** The optional `crypto` extra seals stored
  payloads and trace spans with a tenant-bound AEAD key. `lares crypto check`
  reports coverage, `lares crypto backfill` seals legacy rows, and a tampered or
  cross-tenant blob raises instead of parsing.
- **The audit ledger is a hash chain.** Schema v35 stores one immutable row per
  audit event with a global sequence and a per-tenant chain, allocated under a
  lock so two appends cannot fork it. `lares audit verify` re-walks a range,
  `lares audit export` writes a tenant-filtered export, and retention pruning
  never touches the table.
- **Evidence bundles attest to a commit.** `lares evidence create` writes a
  signed bundle pinning a feature, a commit, a config hash, and before/after
  metrics; `lares evidence verify` names the field that disagrees.

### Operability

- **SLOs with burn alerts.** `lares slo report` and `lares slo check` compute the
  thirty-day budget, `ops/prometheus/slo.rules.yml` pairs a 1h fast burn with a
  6h slow one, and the asset gate fails when a rule names a counter the service
  does not emit.
- **Probe, chaos, and backups.** `lares probe` walks the served user path over
  HTTP with a token it never prints and exits non-zero on the failing step,
  `lares chaos run` injects seeded failures, and `lares backup
  snapshot|verify|drill` restores a snapshot into a scratch database.
- **Keys, jobs, and the outbox.** `lares keys` mints, rotates, revokes, and
  shreds scoped API keys, `lares jobs dead|replay` drains the dead-letter queue,
  and `lares events` plus `lares webhooks` drive the tenant-scoped outbox and its
  deliveries.

### A production-shaped service

- **One HTTP contract.** Health, readiness, OpenAPI, Prometheus metrics, cursor
  pagination, boundary validation, structured errors, and request IDs.
- **Truthful streaming.** SSE emits `meta`, `chunk`, and `done`; retries happen
  only before the first token, so a reply is never duplicated.
- **Auth that can grow up.** Static bearer token, HMAC sessions, and optional
  OIDC discovery/JWKS with tenant and role claims.
- **Durable work.** A SQLite/Postgres-backed job queue, a worker runtime, a
  proactive scheduler, and idempotent writes.
- **Adapters, not assumptions.** In-memory, SQLite, and Postgres repositories
  share one contract; CI runs the contract against `postgres:16`.
- **Operable by default.** Non-root Docker image, `/data` volume, healthcheck,
  JSON logs, metrics, backups, and a dependency-free load smoke.

### Agent-native and model-agnostic

- **A clean seam for dsh.** The dialect plugin maps persona, memory, tools,
  proactivity, moderation, and replay onto DeepSeek Harness extension points.
- **Deterministic by default.** `demo`, `ask`, and `bench` need no API key and
  make no network calls.
- **OpenAI-compatible when configured.** Any chat-completions endpoint works
  (DeepSeek, vLLM, Ollama); retries and a secondary provider are built in.
- **Embeddings are optional.** A deterministic signed-hash embedder runs offline;
  an OpenAI-compatible `/embeddings` endpoint upgrades retrieval when available.
  Provider errors degrade to keyword scoring instead of failing the turn.

### At a glance

| Metric | Value |
| --- | --- |
| Runtime dependencies | 0 (stdlib only); `postgres`, `crypto`, `oidc`, and `dev` are optional extras |
| Test suite | 5,001 tests, 298 skipped without a Postgres database or an optional extra |
| Coverage | 91% branch coverage on `lares` (gate: 80%) |
| Schema | v41 on SQLite and Postgres through one forward-only, checksummed registry |
| HTTP API | 80 operations over 71 paths, generated into [`docs/reference/API.md`](docs/reference/API.md) and the Python SDK |
| Command line | 39 top-level commands (131 command paths with subcommands), generated into [`docs/reference/CLI.md`](docs/reference/CLI.md) |
| CompanionBench | v0 + v1 PASS, plus memory, drift, media, controls, multilingual, adversarial, and long-horizon suites |
| Lint | `ruff check .` clean |

## Core concepts

### Relics: memory with provenance

A memory is not a string in a vector store. It has:

- a **kind** — `fact`, `event`, `preference`, `promise`, `relationship`;
- **importance** and **confidence**;
- a **source** — the turn and message that produced it;
- a **branch** — the timeline it belongs to;
- a **status** — `active`, `superseded`, `tombstoned`, or `quarantined`. A
  relic from an untrusted source (`imported`, `external`) is written
  `quarantined`: stored for inspection, never retrieved, until a person
  releases it.

Retrieval is a hybrid score:

```text
relevance = 0.5 × keyword_or_bigram_overlap
          + 0.5 × cosine(query, relic)        # only when vectors exist

score     = (0.60 × relevance
          + 0.25 × importance
          + 0.15 × recency) × trust_factor

trust_factor = min(1, trust tier score / 0.8)   # extracted is the unit
```

The retrieval step enforces a **context budget** (`max_chars`) and touches the
memories it returns, so recency reflects use rather than mere existence.

### Branches: no future leaks

When the user regenerates a reply or edits history, the product must not carry
memories from a future that no longer happened. Lares forks active memories into
a child branch (copy-on-write) and tombstones any memory written after the
rollback turn. The original branch is untouched, and vectors are copied with the
relics.

### Canon: persona consistency

A character card is compiled into a `PersonaSpec` with `identity`, `traits`,
`voice`, `boundaries`, `relationships`, `canon`, and `examples`. The spec renders
prompt sections under a character budget. A deterministic critic scores replies
against OOC markers, blocked topics, length, and canon keywords. The reference
critic is deliberately small; a model-backed critic plugs in at the same seam.

### Hearth: proactivity with a conscience

A character that messages first must understand the cost of interrupting. The
policy scores candidates with:

```text
utility = 1.0 × relationship_gain
        + 1.0 × event_value
        - 1.5 × interruption_cost
        - 0.5 × cost
```

It then enforces **opt-in**, **quiet hours**, a **daily cap**, a **minimum gap**,
and a **threshold**.

## How it works

```mermaid
sequenceDiagram
    participant K as Keeper
    participant A as App / BFF
    participant E as Lares engine
    participant D as DeepSeek Harness
    K->>A: sends a message
    A->>E: retrieve(query, branch, budget)
    E-->>A: ranked relics (touched, budgeted)
    A->>D: persona + relics + message
    D-->>A: streamed in-character reply
    A->>E: async extract + write (source_turn)
    E-->>A: relic written with provenance
    Note over E: idle → decay, consolidate, schedule
```

The important split is **chat path vs. agent path**:

- The **chat path** is low-latency: screen, retrieve, assemble, stream. It does
  not run a tool loop.
- The **agent path** is asynchronous: memory extraction, write reconciliation,
  consolidation, proactive scheduling, moderation, and evaluation. It never
  blocks the first token.

## Architecture

```mermaid
flowchart TB
    subgraph Client
        APP[Lares app<br/>Flutter / Web]
    end
    subgraph Product
        BFF[API / BFF]
        ADMIN[Admin + moderation]
    end
    subgraph Engine
        PERSONA[Persona compiler + critic]
        MEMORY[Causal memory + branches]
        PROACTIVE[Proactive runtime]
        SAFETY[Safety gate]
    end
    subgraph Agent
        DSH[DeepSeek Harness<br/>agent loop + plugins]
        LLM[Model router]
        VOICE[TTS / ASR]
    end
    DATA[(Postgres + pgvector)]
    APP --> BFF
    BFF --> PERSONA
    BFF --> MEMORY
    BFF --> PROACTIVE
    BFF --> SAFETY
    BFF --> DSH
    DSH --> LLM
    DSH --> VOICE
    MEMORY --> DATA
    PERSONA --> DATA
    ADMIN --> BFF
```

| Layer | Reference core (this repo) | Production target |
| --- | --- | --- |
| Client | CLI | Flutter (iOS/Android) + Next.js (web) |
| API | in-process | NestJS BFF, auth, billing, push |
| Persona | `lares/persona.py` | same contracts, model-backed critic |
| Memory | SQLite + hybrid scoring | Postgres + pgvector + graph edges |
| Proactivity | utility + quiet hours | scheduler + push + feedback loop |
| Safety | deterministic baseline | classifier cascade + policy engine |
| Agent | dsh plugin (`relic_search`, `relic_write`, `persona_render`) | DeepSeek Harness (`dsh`) headless |
| Models | deterministic / OpenAI-compatible | DeepSeek + roleplay model via router |
| Voice | none | cloud TTS/ASR (ElevenLabs/Azure/Volcano) |

Detailed design: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) · memory:
[`docs/MEMORY.md`](docs/MEMORY.md) · persona: [`docs/PERSONA.md`](docs/PERSONA.md) ·
proactivity: [`docs/PROACTIVITY.md`](docs/PROACTIVITY.md) · safety:
[`docs/SAFETY.md`](docs/SAFETY.md).

## Quick start

Requirements: **Python 3.11+**. No third-party runtime packages.

```bash
git clone https://github.com/HugoXK/lares.git
cd lares

python3 -m lares demo
python3 -m lares ask "Do you remember Miso?"
python3 -m lares bench
make test
```

`demo` runs the end-to-end reference flow: compile a card, retrieve memories,
compose a grounded draft, critique it, select proactive candidates, and advance
the Lar's state. Everything is deterministic and offline.

Install the `lares` command:

```bash
python3 -m pip install -e .
lares demo
lares serve --port 8787
```

Start the HTTP service without installing:

```bash
LARES_DATABASE_URL=memory python3 -m lares serve --port 8787
curl -s http://127.0.0.1:8787/health
```

### Docker

```bash
docker compose up --build
# http://localhost:8787/health
```

The image runs as a non-root user, stores data in `/data`, and healthchecks
`/health`.

### Postgres

```bash
python3 -m pip install -e ".[postgres]"
export LARES_DATABASE_URL=postgresql://lares:lares@127.0.0.1:5432/lares
python3 -m lares db migrate
python3 -m lares serve --port 8787
```

Or start the bundled profile:

```bash
docker compose --profile postgres up
```

### Connect a model

The deterministic gateway is the default. Point Lares at any OpenAI-compatible
chat-completions endpoint to generate real prose:

```bash
LARES_MODEL_BASE_URL=https://api.deepseek.com/v1 \
LARES_MODEL_API_KEY=... \
LARES_MODEL_NAME=deepseek-chat \
python3 -m lares serve --port 8787
```

Retries, a secondary provider, and embeddings are configured separately; see
[Configuration](#configuration).

## The web console

`lares/web/` is a no-build console served by the service itself:

```bash
python3 -m lares serve --port 8787
# open http://127.0.0.1:8787/
```

The design is a lararium: characters sit in wall niches around one room, and
opening a niche turns it into the room for that character — the conversation,
the memories with their branch and provenance, the relationship state, and a
relic ribbon where a memory can be pinned, corrected, rolled back, or forgotten
behind an inline confirmation; a forgotten relic stays as a dated tombstone
with a 24-hour undo while the service's window is open. The room streams a
reply over SSE, shows the relics it used, the critic score and the citations
behind the reply, and can regenerate the latest turn; the transcript and the
ribbon page through the whole history instead of stopping at the first page. It
uses the same `/v1` routes the CLI uses, including branch, rollback, pin and
proactive decisions.

The console is bilingual: a masthead switch (EN / 中) changes the chrome, the
labels and every date and timestamp together, remembers the choice, and sets
`<html lang>`. `lares/web/i18n.js` is the only dictionary; there is still no
build step and no external request.

It also has two rooms: a day palette and a warm hearth palette. The masthead
toggle follows the system preference until you choose, remembers the choice,
and sets `data-theme` before the stylesheet paints so the night page does not
flash light.

The lararium is drawn, not just labelled: an altar seal in the masthead, a
monogram seal and meta chips in the room header, an ember strip instead of a
plain progress bar, a turn rail down the transcript, diamonds and status marks
in the relic archive, and line art for an empty room. On a phone the composer
stays pinned to the bottom of the room so the conversation is always one
gesture away. All of it is CSS and inline SVG inside the existing static
files; there is no new asset, dependency or build step.

When `LARES_TOKEN` is set, a same-origin deployment can inject the bearer token
at its proxy and the browser never sees it; otherwise the page asks once and
keeps the token in the tab, with an opt-in to remember it on the device. The
console sends `default-src 'self'`, loads nothing from another origin, is
keyboard-navigable, holds at 375 px and respects `prefers-reduced-motion`.

## Command line

| Command | What it does |
| --- | --- |
| `lares demo` | end-to-end reference flow, no model required |
| `lares ask "<query>"` | show the relics and draft a query would receive |
| `lares bench [--suite <name>]` | CompanionBench v0 + v1, or one suite (`memory`, `drift`, `media`, `controls`, `multilingual`, `adversarial`, `long-horizon`); non-zero on regression |
| `lares serve` | run the HTTP API (SQLite by default, loopback by default) |
| `lares mcp serve --stdio` | serve newline-delimited JSON-RPC 2.0 to an MCP client |
| `lares schedule --once` / `--interval 300` | one proactive scheduling pass, or the scheduler as a loop |
| `lares proactive audit` | why each proactive candidate was sent or suppressed |
| `lares worker --interval 5` | process durable jobs (extraction, maintenance) |
| `lares maintain` | decay, consolidate, backfill embeddings, prune retention |
| `lares doctor` | the nine isolated health checks; exit 1 on any failure |
| `lares probe` | exercise a served deployment with one synthetic turn |
| `lares model check` | probe the configured provider with one tiny call |
| `lares embeddings verify` | ANN top-k against the exact vector scan |
| `lares db check\|plan\|migrate\|repair\|reindex` | schema facts, pending steps, migrations, drift repair, re-embedding |
| `lares backup snapshot\|prune\|verify\|drill` | consistent snapshot, blob pruning, restore proof, timed drill report |
| `lares slo report\|check` | each SLI with its budget consumed and burn rate; fail on a burn |
| `lares chaos run` | exercise the seeded fault scenarios and report their invariants |
| `lares keys create\|list\|rotate\|revoke\|check\|shred` | scoped API keys, plus tenant encryption-key checks and shredding |
| `lares crypto check\|backfill\|rekey\|rotate` | sealing coverage, legacy backfill, re-seal, and key rotation — never a decryption |
| `lares persona check\|diff\|rollback` | canon/voice/length drift, version diff, append-only rollback |
| `lares character lint\|diff\|import` | validate, diff, and import a character card, offline |
| `lares voice profile\|exemplars\|promote\|audit` | style vector, consented exemplars, promotion, and the decisions behind them |
| `lares world show` | one world, its facts, and who may know them |
| `lares lore test\|export\|import` | lorebook activation trace and portable lore, offline |
| `lares relationships show` | state, decayed dimensions, and recent events for one pair |
| `lares memory undo\|bulk\|why\|shares` | undo a write, signed bulk patch/delete, where a relic came from, relic shares |
| `lares usage report\|export\|reconcile\|price` | ledger totals, Stripe export, invoice reconciliation, price cards |
| `lares events list\|dlq\|dispatch\|replay` | the tenant-scoped outbox, its dead letters, and replay |
| `lares webhooks list\|replay` | endpoints, delivery counts, DLQ depth, and re-send |
| `lares jobs dead\|replay` | dead-letter jobs, and putting them back on the queue |
| `lares crisis list\|acknowledge` | open crisis escalations, and marking one handled |
| `lares compliance build\|verify` | the signed safety-policy evidence pack |
| `lares evidence create\|verify` | a signed bundle pinning a feature, commit, config hash, and metrics |
| `lares episodes list\|rebuild` | deterministic episode boundaries, and relinking relics |
| `lares eval registry` | per gated suite: fixture hash, threshold, last value |
| `lares drift report` | style features, baseline, z-scores, EWMA, and the alarm |
| `lares replay show\|diff\|run\|bundle\|verify` | stored turn records, their diffs, a re-run, and a signed bundle |
| `lares trace show <conversation>:<turn>` | one turn's redacted provenance spans |
| `lares audit <subcommand>` | 20 operator audits — usage, traces, PII, retrieval, turn, persona, cache, replay, tools, memory, relationship, media, embeddings, MCP, jobs, webhooks, writes — plus `verify`, `export`, and `decisions` |

`make help` lists every target. `make ci` runs lint, tests, CompanionBench, and
the coverage gate. All 131 command paths, with their flags, are generated from
the parser into [`docs/reference/CLI.md`](docs/reference/CLI.md).

## Configuration

All settings are environment variables with safe defaults. The service is
loopback-first and only reaches a model provider when `LARES_MODEL_BASE_URL` is
set. A commented template for the common settings lives in
[`.env.example`](.env.example); every variable the service reads, with its
default and its failure mode, is tabulated in
[`docs/OPERATIONS.md`](docs/OPERATIONS.md#configuration).

### Core

| Variable | Default | Meaning |
| --- | --- | --- |
| `LARES_HOST` | `127.0.0.1` | bind address; a non-loopback host requires auth or `--allow-unauthenticated-public` |
| `LARES_PORT` | `8787` | bind port |
| `LARES_DATABASE_URL` | `sqlite:///lares.db` | `memory`, a path, `sqlite:///path`, or `postgresql://...` |
| `LARES_LOG_LEVEL` | `INFO` | log level |
| `LARES_LOG_JSON` | `true` | structured JSON logs |
| `LARES_ALLOWED_ORIGINS` | empty | comma-separated CORS origins; `*` allows all |
| `LARES_MODE` | `single-writer` | writer mode reported by `/ready`; `distributed` needs a repository another process can reach |

### Auth, tenancy, and the edge

| Variable | Default | Meaning |
| --- | --- | --- |
| `LARES_TOKEN` | unset | static bearer token (admin principal) |
| `LARES_AUTH_SECRET` | unset | HMAC secret for signed sessions |
| `LARES_RATE_LIMIT_PER_MINUTE` | `120` | per-key rate; `0` disables |
| `LARES_RATE_LIMIT_BURST` | `40` | token-bucket burst |
| `LARES_MAX_BODY_BYTES` | `1000000` | request body limit |
| `LARES_IDEMPOTENCY_TTL` | `86400` | idempotency-key lifetime, seconds |
| `LARES_OIDC_ISSUER` | unset | OIDC issuer; enables JWT auth with `_AUDIENCE` |
| `LARES_OIDC_AUDIENCE` | unset | expected `aud` |
| `LARES_OIDC_JWKS_URL` | unset | JWKS endpoint (or use discovery) |
| `LARES_OIDC_DISCOVERY_URL` | unset | OIDC discovery document |
| `LARES_OIDC_INSECURE_HTTP` | `false` | allow plaintext `http` JWKS endpoints that resolve only to loopback or private addresses (local development); link-local, public, `file:` and `data:` stay rejected |
| `LARES_OIDC_TENANT_CLAIM` | `tenant_id` | claim used for tenancy |
| `LARES_OIDC_ROLES_CLAIM` | `roles` | claim used for RBAC |
| `LARES_STRIPE_WEBHOOK_SECRET` | unset | verify Stripe webhook signatures |
| `LARES_WEBHOOK_TOLERANCE` | `300` | webhook timestamp tolerance, seconds |

### Model and embeddings

| Variable | Default | Meaning |
| --- | --- | --- |
| `LARES_MODEL_BASE_URL` | unset | OpenAI-compatible base URL |
| `LARES_MODEL_API_KEY` | unset | model API key |
| `LARES_MODEL_NAME` | `deepseek-chat` | model id |
| `LARES_MODEL_TIMEOUT` | `30` | request timeout, seconds |
| `LARES_MODEL_MAX_TOKENS` | `2048` | output budget; a cut reply fails as `model_truncated` |
| `LARES_MODEL_CONTINUATIONS` | `0` | extra calls that finish a cut reply (`0..8`), opt-in |
| `LARES_MODEL_REQUIRED` | `false` | `1` refuses to start without a provider instead of serving the demo |
| `LARES_MODEL_RETRIES` | `2` | retries on transient upstream failure |
| `LARES_MODEL_RETRY_BACKOFF` | `0.2` | exponential backoff base, seconds |
| `LARES_MODEL_FALLBACK_BASE_URL` | unset | secondary provider base URL |
| `LARES_MODEL_FALLBACK_API_KEY` | unset | secondary provider key |
| `LARES_MODEL_FALLBACK_NAME` | unset | secondary model id |
| `LARES_STREAM_INCLUDE_USAGE` | `true` | ask streaming providers for the final usage chunk |
| `LARES_OPENAI_MODELS` | `{}` | JSON object mapping OpenAI model names to character ids |
| `LARES_USAGE_LEDGER` | `false` | record one usage/cost row per provider attempt |
| `LARES_EMBEDDING_BASE_URL` | unset | OpenAI-compatible embeddings endpoint |
| `LARES_EMBEDDING_API_KEY` | unset | embeddings API key |
| `LARES_EMBEDDING_MODEL` | unset | embeddings model id |
| `LARES_EMBEDDING_DIM` | `256` | dimension for the deterministic embedder |
| `LARES_EMBEDDING_TIMEOUT` | `5` | embeddings timeout, seconds |
| `LARES_EMBEDDING_HNSW_M` | `16` | pgvector HNSW build `m` (2..100, used by `db reindex --index`) |
| `LARES_EMBEDDING_HNSW_EF_CONSTRUCTION` | `64` | pgvector HNSW build `ef_construction` (4..1000) |
| `LARES_EMBEDDING_HNSW_EF_SEARCH` | `40` | per-query pgvector `hnsw.ef_search` |

### Memory and maintenance

| Variable | Default | Meaning |
| --- | --- | --- |
| `LARES_ASYNC_EXTRACTION` | `false` | extraction runs on a background worker |
| `LARES_TRACE_ENABLED` | `true` | write bounded local turn-provenance traces |
| `LARES_OTLP_ENDPOINT` | unset | mirror traces to an OTLP/HTTP collector |
| `LARES_TRACE_SAMPLE_RATE` | `1.0` | export/sample rate; errors and slow spans always export |
| `LARES_TRACE_REDACT_PATTERNS` | unset | extra PII regexes for span attributes |
| `LARES_HISTORY_MAX_CHARS` | `2400` | conversation history budget |
| `LARES_VOICE_EXEMPLAR_CHARACTERS` | unset | character ids reviewed for prompt voice exemplars; empty is prompt-only |
| `LARES_VOICE_EXEMPLAR_MAX_TOKENS` | `256` | cap for the rendered exemplar blocks of one turn |
| `LARES_MAINTENANCE_INTERVAL` | `21600` | recurring maintenance interval, seconds |
| `LARES_CONSOLIDATION_MIN_AGE_DAYS` | `14` | minimum relic age before consolidation |
| `LARES_RETENTION_DAYS` | `90` | prune old events/jobs; `0` disables |

### Worlds, media, sealing, and spend

| Variable | Default | Meaning |
| --- | --- | --- |
| `LARES_WORLD_FACT_MAX_TOKENS` | `512` | token budget for a turn's world-knowledge section; `0` keeps the section off |
| `LARES_WORLD_SPOILER_GUARD` | `block` | `block` withholds a reply that states a fact the character may not know (`422 world_spoiler`, fact ids only), `audit` records the decision and delivers, `off` never scans |
| `LARES_WORLD_SPOILER_MAX_FACTS` | `500` | upper bound on the hidden facts one reply is scanned against; a truncation is recorded, never silent |
| `LARES_AT_REST` | `off` | `seal` seals stored payloads and trace spans at the repository boundary |
| `LARES_CIPHER` / `LARES_KEY_DIR` | `dev` / unset | `aead` selects the tenant-bound AEAD cipher and requires a directory holding one key file per tenant; the framing-only `dev` adapter refuses to seal |
| `LARES_MEDIA_MAX_BYTES` / `LARES_MEDIA_RETENTION_DAYS` | `26214400` / `30` | upload size limit and retention for quarantined and approved media |
| `LARES_BUDGET_MODE` | `off` | `observe` measures over-limit turns, `reject` answers `402` at the limit |
| `LARES_BUDGET_TENANT_MICROS` / `LARES_BUDGET_CHARACTER_MICROS` | `0` | spend caps in integer micros over `LARES_BUDGET_PERIOD` (`month`); `0` disables |
| `LARES_PG_POOL_MODE` / `LARES_PG_POOL_SIZE` / `LARES_PG_POOL_TIMEOUT` | `session` / `5` / `5` | bounded Postgres pool; `transaction` is for a transaction-mode pooler, anything else is refused |
| `LARES_TOOL_WRITES_PER_TURN` | `3` | accepted agent-tool memory writes per turn; `0` disables tool writes |
| `LARES_STREAM_REPLAY_TTL` / `LARES_STREAM_REPLAY_MAX_TURNS` / `LARES_STREAM_REPLAY_MAX_FRAMES` | `300` / `64` / `1024` | how long an SSE turn stays replayable and how much of it is kept |
| `LARES_SCOPE_WEIGHTS` / `LARES_RERANK` / `LARES_MMR_LAMBDA` | unset / `off` / unset | retrieval shaping: per-scope weights, a lexical rerank of the fused head, and a relevance/diversity trade |
| `LARES_EMBEDDING_HNSW_EF_SEARCH_MAX` | `200` | ceiling for adaptive `ef_search` escalation in `embeddings verify --adaptive` |
| `LARES_OIDC_ALGORITHMS` / `LARES_OIDC_DEFAULT_TENANT` / `LARES_OIDC_DEFAULT_ROLES` / `LARES_OIDC_TIMEOUT` | `RS256` / `default` / `member` / `5` | accepted JWT algorithms, the fallbacks when a claim is absent, and the discovery/JWKS timeout |

> **Auth is disabled** when neither `LARES_TOKEN` nor `LARES_AUTH_SECRET` is set.
> `lares serve` therefore refuses to bind a non-loopback host (including
> `0.0.0.0`, `::`, or an empty resolved host) in that mode: it would expose
> `/v1/dsar/{user_id}/export|erase` for any `user_id` with no credentials.
> Pass `--token`/`LARES_TOKEN`/`LARES_AUTH_SECRET`, or accept the exposure
> explicitly with `--allow-unauthenticated-public` (startup then prints one
> warning line naming the host and the open endpoints).

## HTTP API

`lares serve` exposes the engine as one HTTP contract. It is dependency-free,
uses SQLite by default, and binds loopback by default. Optional auth, rate
limiting, idempotency, SSE, and Prometheus metrics are built in.

The bind host is judged by its resolved addresses, not by its spelling: only
hosts whose every address is `127.0.0.0/8` count as loopback (`::ffff:127.0.0.1`
is normalised to `127.0.0.1`), so `localhost` is loopback while a name resolving
off-box is not. An empty resolved host is refused before resolution and failures
fail closed. IPv6 binds are not supported yet (`address_family` stays `AF_INET`):
an IPv6-only host is refused explicitly with rc 2 and a message naming it,
instead of a socket traceback.

```bash
curl -s http://127.0.0.1:8787/health

curl -s -X POST http://127.0.0.1:8787/v1/characters \
  -H 'Content-Type: application/json' \
  -d '{"name":"Aurelia","description":"A quiet archivist.","greeting":"You are back."}'

curl -s -X POST http://127.0.0.1:8787/v1/conversations \
  -H 'Content-Type: application/json' \
  -d '{"character_id":"lar_..."}'

curl -s -X POST http://127.0.0.1:8787/v1/conversations/conv_.../messages \
  -H 'Content-Type: application/json' \
  -d '{"text":"I prefer tea over coffee."}'
```

### System and auth

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/health` | liveness, version, counts |
| GET | `/ready` | readiness (repository check) |
| GET | `/metrics` | Prometheus text exposition |
| GET | `/openapi.json` | OpenAPI 3 document |
| POST | `/v1/auth/session` | exchange an authenticated principal for a signed token |
| GET | `/v1/auth/me` | current principal (tenant, roles) |
| GET | `/v1/admin/stats` | admin-only repository stats |

### Characters and conversations

| Method | Path | Purpose |
| --- | --- | --- |
| GET / POST | `/v1/characters` | list or create a Lar (native card or `card`) |
| GET | `/v1/characters/:id` | character summary |
| GET / POST | `/v1/conversations` | list or start a conversation |
| GET | `/v1/conversations/:id` | conversation summary |
| GET / POST | `/v1/conversations/:id/messages` | history, or a grounded reply + extraction |
| POST | `/v1/conversations/:id/regenerate` | regenerate the last assistant reply |
| POST | `/v1/conversations/:id/branch` | fork a branch (copy-on-write) |
| POST | `/v1/conversations/:id/rollback` | rollback to a turn (tombstone) |

### Memory and proactivity

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/v1/characters/:id/memories` | relics; `branch=`, `status=all` |
| PATCH | `/v1/memories/:id` | correct a relic (supersede) |
| DELETE | `/v1/memories/:id` | tombstone a relic |
| POST | `/v1/memories/:id/pin` | pin a relic; pinned relics never decay |
| POST | `/v1/memories/:id/unpin` | unpin a relic |
| POST | `/v1/memories/bulk/preview` | preview a bulk patch/delete of explicit ids, sign a token |
| PATCH / DELETE | `/v1/memories/bulk` | apply a confirmed bulk patch/delete; delete returns an undo token |
| POST | `/v1/memories/forget-topic/preview` | preview the relics a topic cluster would delete |
| POST | `/v1/memories/forget-topic` | delete only the confirmed topic cluster |
| POST | `/v1/memories/undo` | restore a soft delete inside the 24-hour window |
| GET / POST | `/v1/memories/do-not-remember` | list or add write-admission rules |
| DELETE | `/v1/memories/do-not-remember/:patternId` | remove a rule |
| GET | `/v1/relationships/:characterId` | state, decayed view, recent events (`user_id=`, `limit=`) |
| POST | `/v1/proactive/decide` | run the proactive policy |
| GET | `/v1/proactive` | proactive decision history |
| GET | `/v1/events` | life-log events (`session_id`, `limit`) |

### Billing, moderation, and compliance

| Method | Path | Purpose |
| --- | --- | --- |
| POST | `/v1/billing/subscribe` | set a subscription + ledger entry |
| POST | `/v1/billing/coins` | record a coin purchase |
| GET | `/v1/billing/subscription/:userId` | subscription + transactions |
| POST | `/v1/moderation/report` | report content |
| POST | `/v1/moderation/block` | block a user/target |
| GET | `/v1/moderation/logs` | moderation log (`limit`) |
| GET | `/v1/dsar/:userId/export` | export all stored data (owner/admin) |
| POST | `/v1/dsar/:userId/erase` | hard-delete all stored data (owner/admin) |
| POST | `/v1/maintenance/run` | one decay + consolidation pass (admin) |
| POST | `/v1/maintenance/schedule` | enqueue maintenance on the job queue (admin) |

### Agent tools, worlds, media, and admin

| Method | Path | Purpose |
| --- | --- | --- |
| POST | `/v1/retrieve` | scored relics for an agent caller (the dsh plugin's `relic_search`) |
| POST | `/v1/tools/memory/search\|write\|correct\|forget` | the memory tools an MCP or agent caller uses, each with its own span |
| POST | `/v1/tools/approvals/:id` | resolve a memory-tool approval |
| POST | `/v1/safety/screen` | screen text against the active policy |
| POST | `/v1/chat/completions` | OpenAI-compatible chat completion over the same engine |
| POST | `/v1/scenes/:sceneId/turns` | run one scene turn |
| GET | `/v1/worlds/:worldId/facts` | one world's facts for the caller's tenant (operator read) |
| POST | `/v1/characters/:id/memories` | write one relic with turn provenance (a missing `source_turn_id` is a `400`) |
| PATCH | `/v1/characters/:id` | edit a Lar |
| POST | `/v1/characters/:id/persona/upgrade` | preview or apply a bulk persona upgrade |
| GET / POST | `/v1/characters/:id/experiments` | list or define persona experiments |
| GET | `/v1/characters/:id/experiments/:name/exposures` | the exposures recorded for one experiment |
| POST | `/v1/conversations/:id/persona` | switch the conversation's pinned persona version |
| GET | `/v1/memories/:id/provenance` | resolve a relic to the turn it came from |
| GET | `/v1/turns/:turnId/trace` | one turn's local provenance trace |
| GET | `/v1/turns/:turnId/retrieval` | the retrieval snapshot behind one turn |
| POST | `/v1/media` | upload media into quarantine |
| GET | `/v1/media/reviews` | quarantined assets awaiting review |
| POST | `/v1/media/reviews/:assetId` | approve or reject one quarantined asset |
| GET | `/v1/media/:assetId` | approved media bytes; `409` until a reviewer approves |
| GET | `/v1/admin/tenants` | tenants visible to an admin (`/v1/admin/tenants/:tenantId` for one summary) |
| GET | `/v1/admin/jobs` | queued and dead jobs (`/v1/admin/jobs/:jobId` for one) |
| POST | `/v1/admin/jobs/:jobId/replay` | replay one dead job |
| GET | `/v1/admin/moderation` | the moderation log |
| POST | `/v1/admin/moderation/:contentId/resolve` | close one item with a terminal decision |
| GET | `/v1/admin/audit` | audit search |
| GET / POST | `/v1/admin/flags[/:name]` | every feature flag the service knows; turn one on or off |

List endpoints accept `limit` (1–100) and an opaque `cursor`; responses include
`next_cursor`. Add `?stream=1` to the message endpoint for Server-Sent Events
(`meta`, `chunk`, `done`). The reference reply is deterministic
(`engine: "reference"`); configuring a model changes the generator without
changing the contract.

The full request/response contract is in [`docs/API.md`](docs/API.md); all 80
operations over 71 paths, with their summaries, descriptions, and response
codes, are generated from `lares/openapi.json` into
[`docs/reference/API.md`](docs/reference/API.md).

## Memory model

The memory lifecycle is the part worth reading before changing anything:

```text
turn ──► extractor ──► plan_writes ──► relics ──► retrieval
                         │              │
                         │              ├─ decay / pin
                         │              ├─ consolidate (same branch only)
                         │              └─ embed + backfill
                         └─ dedupe + supersede contradictions
```

- **Extraction** turns a finished turn into candidate relics with a kind,
  confidence, and provenance. It is heuristic in the reference and swappable.
- **Write reconciliation** (`plan_writes`) merges duplicates and supersedes a
  flipped preference; the old relic stays for audit but is no longer active.
- **Retrieval** is branch-scoped, budgeted, and hybrid: keyword overlap and CJK
  bigrams always work; embeddings add semantic recall when a provider is
  configured. A missing vector or dimension mismatch falls back per relic.
- **Decay** lowers importance over time; pinned relics are exempt. **Consolidation**
  groups old, same-branch relics into a summary and tombstones the inputs.
- **Backfill** embeds relics written before an embedding provider existed, in
  batches. **Retention** prunes events and finished jobs, never memories and
  never the `dsar.erased` audit event.
- **Failure policy**: embedding calls are an enhancement. After three consecutive
  provider failures the service opens a 60-second circuit and keeps serving with
  keyword retrieval, so a slow provider cannot stall every turn.

See [`docs/MEMORY.md`](docs/MEMORY.md) for the ranking math, invariants, and
migration notes.

## CompanionBench

CompanionBench is the regression suite for the companion mechanics. Every run
starts with the model-free v0 checks:

| Check | What it proves |
| --- | --- |
| `memory_recall@2` | the right relic is retrieved for a query |
| `cjk_recall@2` | Chinese queries retrieve Chinese relics |
| `branch_isolation` | rollback never leaks future memories |
| `persona_critic` | OOC replies fail, in-character replies pass |
| `quiet_hours` | the character does not message at night |
| `safety_gate` | minors/NSFW are blocked; self-harm routes to support |

v1 then replays conversation-scale scenarios against the real service:

| Check | What it proves |
| --- | --- |
| `contradiction_rate` | a flipped preference is superseded, not co-retrieved |
| `future_leak` | a rolled-back branch cannot reach the abandoned future |
| `correction_acceptance` | an explicit correction supersedes and becomes retrievable |
| `proactive_quiet` / `proactive_daily_cap` | a simulated week never violates quiet hours or the cap |
| `judge_agreement` / `judge_port` | the persona judge labels replies and accepts a model-backed implementation |

```text
$ python3 -m lares bench
CompanionBench v0
============================================================
memory_recall@2          PASS  0.6666666666666666
cjk_recall@2             PASS  True
branch_isolation         PASS  True
persona_critic           PASS  True
quiet_hours              PASS  True
safety_gate              PASS  True

CompanionBench v1 (judge: heuristic)
============================================================
contradiction_rate       PASS  0.0  (<= 0.25)
future_leak              PASS  0.0  (== 0)
correction_acceptance    PASS  1.0  (>= 0.9)
proactive_quiet          PASS  0  (== 0)
proactive_daily_cap      PASS  0  (== 0)
proactive_sends          PASS  14  (> 0)
judge_agreement          PASS  1.0  (>= 0.9)
judge_port               PASS  91.0  (score >= 70)

result: PASS
```

Model-backed judging is a port, not a rewrite: pass `ModelJudge(gateway)` to
`run_companion_bench(judge=...)`. A malformed model response falls back to the
heuristic judge so CI cannot be broken by a provider. See
[`docs/COMPANIONBENCH.md`](docs/COMPANIONBENCH.md).

## Security and privacy

- **Local-first reference.** The core makes no network calls and emits no
  telemetry. There is no hidden provider.
- **User-owned memory.** Every relic has provenance and can be edited, superseded,
  or tombstoned. Branch rollback is explicit, not silent.
- **Age gate and content policy.** The default is 18+, `nsfw: false`; minors,
  explicit content, and configured topics are blocked. Self-harm routes to a
  support response rather than roleplay.
- **Tenancy and RBAC.** Characters and conversations are tenant-scoped; a
  cross-tenant read returns `404`, not `403`, so existence is not leaked.
- **Secrets stay out of the tree.** Provider keys come from the environment; the
  reference core needs none. Logs carry request metadata, not message bodies or
  bearer tokens.
- **Compliance surfaces.** DSAR export/erase, retention pruning, audit events,
  and optional OIDC/Stripe integrations are implemented; see
  [`docs/SAFETY.md`](docs/SAFETY.md).

Report a vulnerability privately — please do not open a public issue. See
[`SECURITY.md`](SECURITY.md) for scope, design rules, and disclosure timelines.

> The reference safety gate is a deterministic baseline, not a certification.
> Production launch still requires classifier-based moderation, age verification,
> encryption at rest and in transit, and a store-compliance review.

## Deployment

- **Single process, one database.** SQLite is the default; run one instance per
  database file. Move to Postgres for multiple instances.
- **Docker**: `docker compose up --build`. The service is non-root, writes to
  `/data`, and exposes `8787`.
- **Postgres**: install `.[postgres]`, run `lares db migrate`, then start the
  service. Migrations are idempotent and applied at startup.
- **Reverse proxy**: terminate TLS at the edge; the reference server has no TLS.
  Set `LARES_TOKEN` or `LARES_AUTH_SECRET` before exposing any port.
- **Workers**: run `lares worker` beside the API for durable extraction and
  maintenance, or use the compose `worker` profile.
- **Backups**: `sqlite3 lares.db ".backup 'lares-backup.db'"` for SQLite; use the
  provider's snapshot tooling for Postgres.
- **Capacity smoke**: `make load` reports rps and p50/p95/p99 with no third-party
  client. Disable the rate limit for capacity runs.

### Kubernetes (Helm)

The chart runs the API, a worker, and a migration hook against an existing
Secret; it never templates secret values.

```bash
kubectl create secret generic lares-secrets \
  --from-literal=database-url='postgresql://lares:...' \
  --from-literal=auth-secret="$(openssl rand -hex 32)"
helm upgrade --install lares deploy/helm/lares \
  --set image.tag=v0.2.0 \
  --set existingSecret=lares-secrets
```

`existingSecretKeys` maps `databaseUrl`, `authSecret`, and an optional
`modelApiKey` to key names in that Secret. The default `image.tag` is the
chart's `appVersion` (`v0.2.0` — the workflow publishes `v`-prefixed image
tags). The migration Job is a `pre-install,pre-upgrade` hook with
`backoffLimit: 0`, so a failed migration stops the rollout instead of retrying
over a half-applied schema. Probes, PDB, and upgrade/rollback are documented in
[`docs/OPERATIONS.md`](docs/OPERATIONS.md#kubernetes-helm).

Full configuration, runbook, and scaling notes:
[`docs/OPERATIONS.md`](docs/OPERATIONS.md).

## Development

```bash
make test        # unittest suite
make bench       # CompanionBench v0 + v1
make lint        # ruff, when installed
make coverage    # coverage gate (80%)
make sdk-check   # fail when the generated Python SDK is stale
make ci          # lint + SDK check + tests + bench suites + gates + coverage
make demo        # deterministic end-to-end demo
```

Install the dev extras for the full local gate:

```bash
python3 -m pip install -e ".[dev]"
```

The tests use an in-memory repository and fakes for the model and embedder; no
network is required. CI runs the suite on Python 3.11 through 3.14, lints and
enforces coverage and SDK sync on 3.12, probes a served deployment, renders and
validates the Helm chart, builds the Docker image, runs the repository contract
against `postgres:16`, and replays the whole `make ci` command in one job.

- **Test first.** Every mechanic that can regress gets a test: memory, persona,
  proactivity, safety, streaming, storage, tenancy.
- **Keep the core dependency-free.** A dependency needs an unavoidable reason and
  a note in the PR.
- **No telemetry, hidden network calls, or provider lock-in.**
- **Provenance is mandatory.** Any model-visible memory must be attributable to a
  turn.
- **Branch isolation is enforced in code**, never by prompt instruction.
- **Docs move with behavior.** A public change updates this README and the owning
  `docs/` page in the same change.

## Project layout

| Path | What it is |
| --- | --- |
| `lares/persona.py` | card → `PersonaSpec` → prompt sections + critic |
| `lares/memory.py` | relics, hybrid scoring, decay, branches, write planning |
| `lares/proactive.py` | utility, quiet hours, caps |
| `lares/runtime.py` | persistent Lar state (mood, energy, affinity) |
| `lares/safety.py`, `lares/pii.py` | age gate + content policy; PII detection and redaction |
| `lares/extract.py`, `lares/episodes.py` | heuristic memory extraction; deterministic episode boundaries |
| `lares/embeddings.py` | deterministic + OpenAI-compatible embedders |
| `lares/maintenance.py` | decay, consolidation, backfill, retention |
| `lares/companionbench.py` | CompanionBench metrics + judge port |
| `lares/relationships.py` | trust/intimacy/tension state, decay, event log |
| `lares/worldguard.py` | output-side spoiler guard for hidden world facts |
| `lares/scenes.py`, `lares/lore.py` | multi-character scene turns; lorebook activation |
| `lares/experiments.py` | deterministic persona A/B experiments |
| `lares/media.py` | media quarantine, review states, scanner port |
| `lares/crypto.py`, `lares/keyring.py`, `lares/atrest.py` | AEAD seam, per-tenant key custody, payload sealing at the storage boundary |
| `lares/audit.py` | tamper-evident audit ledger as a hash chain |
| `lares/controls.py` | do-not-remember pattern primitives |
| `lares/apikeys.py` | scoped API keys: minting, hashing, scope checks |
| `lares/mcp.py` | dependency-free MCP server over stdio |
| `lares/outbox.py`, `lares/webhooks.py` | event outbox with retry/DLQ; outbound deliveries |
| `lares/repository.py` | `Repository` port + in-memory/SQLite adapters |
| `lares/postgres.py` | optional Postgres adapter |
| `lares/llm.py` | deterministic + OpenAI-compatible gateways, retries/fallback |
| `lares/service.py` | use cases: chat, stream, regenerate, DSAR, maintenance |
| `lares/server.py` | HTTP edge: auth, CORS, limits, SSE, metrics |
| `lares/auth.py`, `lares/oidc.py` | static/HMAC sessions, OIDC |
| `lares/jobs.py`, `lares/worker.py`, `lares/scheduler.py` | durable work |
| `lares/payments.py` | billing ledger + Stripe webhook verification |
| `lares/config.py`, `lares/factory.py` | environment + composition root |
| `lares/openapi.json` | OpenAPI 3 document (80 operations, 71 paths) |
| `lares/cli.py` | the 131-command operator surface |
| `lares/web/` | the no-build bilingual web console (lararium) |
| `sdks/python/` | generated stdlib-only Python SDK |
| `tests/` | 5,001 `unittest` tests with fakes (298 skipped without Postgres or an optional extra) |
| `docs/` | design, architecture, API, memory, persona, operations, safety, releases, ADRs, generated references |
| `examples/` | SillyTavern V2 sample card |
| `plugins/dsh-plugin-lares/` | DeepSeek Harness bridge (three tools + prompt section) |
| `scripts/` | docs and SDK generators, the weekly release planner, load smoke |
| `deploy/helm/lares/` | the Helm chart (API, worker, migration hook) |
| `ops/` | Prometheus alert rules, SLO burn rules, Grafana dashboards |
| `Dockerfile`, `docker-compose.yml` | container image + local stack |
| `Makefile` | every local entry point |

## Documentation

| Document | What it covers |
| --- | --- |
| [`docs/DESIGN.md`](docs/DESIGN.md) | product thesis, users, wedge, non-goals |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | two paths, layers, storage, schema |
| [`docs/MEMORY.md`](docs/MEMORY.md) | relic model, ranking, branches, maintenance |
| [`docs/PERSONA.md`](docs/PERSONA.md) | card compilation, prompt budget, critic |
| [`docs/PROACTIVITY.md`](docs/PROACTIVITY.md) | utility, quiet hours, caps, scheduler |
| [`docs/SAFETY.md`](docs/SAFETY.md) | policy, cascade, age, DSAR, retention |
| [`docs/API.md`](docs/API.md) | HTTP contract, auth, pagination, errors |
| [`docs/MCP.md`](docs/MCP.md) | MCP stdio transport, tools, resources, audit |
| [`docs/SDK.md`](docs/SDK.md) | Python SDK: install, auth, streaming, errors, drift check |
| [`docs/OPERATIONS.md`](docs/OPERATIONS.md) | configuration, Docker, Postgres, runbook |
| [`docs/SLO.md`](docs/SLO.md) | SLIs, thirty-day budgets, burn alerts |
| [`docs/RUNBOOK-BACKUP.md`](docs/RUNBOOK-BACKUP.md) | snapshot backups, restore drills |
| [`docs/RELEASE.md`](docs/RELEASE.md) | how a version is tagged, published, and verified |
| [`docs/COMPLIANCE.md`](docs/COMPLIANCE.md) | signed safety-policy pack: artifacts, gate, verification |
| [`docs/COMPANIONBENCH.md`](docs/COMPANIONBENCH.md) | checks, thresholds, judge port |
| [`docs/ROADMAP.md`](docs/ROADMAP.md) | phases, gates, budget, risks |
| [`docs/adr/`](docs/adr/) | 18 accepted architecture decisions |
| [`docs/releases/`](docs/releases/) | the weekly cadence and the abandoned-tag ledger |
| [`docs/reference/`](docs/reference/) | generated CLI and API references |

## Roadmap

| Version | Focus |
| --- | --- |
| `v0.1` | shipped (2026-12-04): core engine, reference HTTP service, SQLite/Postgres, CompanionBench v0 + v1 |
| `v0.2` | current (2026-12-21): world knowledge with a spoiler guard, relationships, media quarantine, encryption at rest, hash-chained audit, persona experiments, voice exemplars, dsh bridge, operability |
| `v0.3` | mobile and web clients, hosted product, classifier-based safety cascade, push |
| `v0.5` | Postgres + pgvector at scale, multi-instance rate limits and idempotency |
| `v1.0` | Closed beta → soft launch: D7 > 20%, D1 > 40%, payer conversion > 3% |

Full phases, gates, team, and risks: [`docs/ROADMAP.md`](docs/ROADMAP.md).

## FAQ

**Is Lares a Talkie clone?**
No. Talkie is a UGC character marketplace with a chat surface. Lares is a
companion engine: persistent runtime, causal memory, persona consistency, and a
proactive policy. The first product is curated, not an open marketplace.

**Why Python for the core?**
The core has no dependencies, so the mechanics can be read and replayed. The
production agent layer is TypeScript on DeepSeek Harness; the contracts port
cleanly.

**Does it need an API key?**
No. `demo`, `ask`, and `bench` are deterministic and offline. Models are needed
only when you want generated prose or dsh.

**Why branches?**
Because regeneration and history edits are normal in a companion product, and
"she remembers a future you rolled back" breaks trust. Branch isolation is a
correctness requirement, not a feature.

**Is this safe to ship?**
Not yet. The reference core is a policy baseline, not a certification. Launch
requires classifier-based moderation, age verification, retention/DSAR, and a
store-compliance review. See [`docs/SAFETY.md`](docs/SAFETY.md).

**Can I self-host it?**
Yes. The reference service is dependency-free; Docker and Postgres are optional.
See [`docs/OPERATIONS.md`](docs/OPERATIONS.md).

**Why keep the core dependency-free if Postgres and OIDC exist?**
They are optional extras at the edge. The mechanics — persona, memory,
proactivity, safety — stay readable and runnable with no build toolchain.

## Contributing

Contributions are welcome when they follow [`CONTRIBUTING.md`](CONTRIBUTING.md)
and [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md).

- **One change, one invariant.** Keep PRs small and explain what must stay true.
- **Test first.** Add a regression test for the class of bug, then the fix.
- **Run the gate.** `make ci` must pass; list what you ran and did not run.
- **Keep both READMEs in step.** User-facing behavior updates `README.md`,
  `README.zh.md`, and the owning `docs/` page.
- **Never commit secrets.** No keys, tokens, private transcripts, or `.env` files.
- **Report vulnerabilities privately.** See [`SECURITY.md`](SECURITY.md).

## License

[Apache-2.0](LICENSE). By contributing you agree that your contribution is
licensed under the same terms (section 5 of the licence).

## Built with

- The Python standard library — no runtime dependencies.
- [DeepSeek Harness](https://github.com/deepseek-ai/deepseek-harness) (`dsh`) and
  [Cordis](https://github.com/cordiverse/cordis) for the production agent layer.
- The SillyTavern V2/V3 character-card format.
- Concept references: Generative Agents (memory stream, reflection) and the
  household Lares of Roman religion.

## Related projects

Lares is part of the same local-first, auditable agent family:

| Project | What it is |
| --- | --- |
| [**Fledge**](https://github.com/HugoXK/fledge) | Hosted repositories that grow themselves, powered by FlyBot. |
| [**FlyBot**](https://github.com/ThinkFlowLab/FlyBot) | A self-hosted workspace for AI agents, conversations, and teamwork. |
| [**Janus**](https://github.com/HugoXK/janus) | Memory and foresight for market beliefs: point-in-time memory, forecasts, calibration. |
| [**Daythread**](https://github.com/HugoXK/daythread) | 朝夕 — a local-first, auditable personal agent with memory, plans, and approval gates. |
| [**Latent**](https://github.com/HugoXK/latent) | 显影 — an evidence-driven idea completion and development platform. |
| [**HUGOXK LAB**](https://hugoxk.online) | The lab index for projects, services, and research. |

Lares borrows the **auditable core** discipline from Daythread, the **agent
composition** model from FlyBot, and the **memory/foresight** framing from Janus.

---

<p align="center"><sub>Lares · 家灵 · companions that remember, live, and stay themselves · <a href="https://github.com/HugoXK/lares">github.com/HugoXK/lares</a></sub></p>
