# MCP server

Lares ships a small, local MCP server in `lares/mcp.py`. It is a dependency-free
JSON-RPC 2.0 process over stdio, not a hosted service: it opens no socket, makes
no telemetry call, and reuses the same `App.dispatch` path as the HTTP API, so
authentication, roles, rate limits, tenancy, and the event journal stay in one
place.

The surface is deliberately narrow:

| Capability | Name |
| --- | --- |
| Tool | `relic_search` |
| Tool | `relic_write` |
| Tool | `memory_forget` |
| Tool | `persona_render` |
| Resource | `lares://character/{id}/card` |
| Resource | `lares://character/{id}/timeline` |

Streamable HTTP, prompts, completions, and per-tool rate-limit overrides are out
of scope for this slice.

## Run

```bash
LARES_TENANT_ID=default \
LARES_DATABASE_URL=sqlite:///lares.db \
LARES_TOKEN=dev-secret \
lares mcp serve --stdio
```

`--stdio` is the only transport. A client config is just a command:

```json
{
  "mcpServers": {
    "lares": {
      "command": "lares",
      "args": ["mcp", "serve", "--stdio"],
      "env": {
        "LARES_TENANT_ID": "default",
        "LARES_DATABASE_URL": "sqlite:///lares.db",
        "LARES_TOKEN": "dev-secret"
      }
    }
  }
}
```

### Identity binding

- `LARES_TENANT_ID` is required and non-empty. The process refuses to start
  without it, because a tenant chosen per tool call is not a boundary.
- `LARES_TOKEN` is the process bearer token. When authentication is configured
  (`LARES_TOKEN` or `LARES_AUTH_SECRET`) the process refuses to start without a
  token, and the token's tenant must equal `LARES_TENANT_ID`.
- A static token is always tenant `default`; use a signed session token for any
  other tenant.
- When authentication is disabled, the only tenant that can be bound is
  `default` (the fallback local admin).
- The principal's `sub` is the user recorded in the audit journal. It is fixed
  at startup.
- Tool arguments `tenant_id` and `user_id` are rejected with JSON-RPC `-32602`
  and `data.code = "identity_argument_forbidden"`. There is no per-call tenant
  or user override.

Startup failures raise `MCPConfigError`; the CLI prints the reason to stderr and
exits `2`.

## Transport

One JSON object per line. One response per request line. Diagnostics go to
stderr; stdout carries protocol frames only.

- HTTP-style `Content-Length:` framing is rejected with JSON-RPC `-32600` and
  `data.code = "content_length_framing_unsupported"` rather than guessed at.
- Lines over 1,000,000 bytes are rejected with `-32600` and
  `data.code = "line_too_large"`; the line is not echoed back.
- Invalid JSON is `-32700`. A non-object top level, a missing/wrong `jsonrpc`, or
  a missing method is `-32600`. Unknown methods are `-32601`. Invalid params and
  unknown tools are `-32602`.
- Notifications (no `id`) get no response, including
  `notifications/initialized`.
- The process survives a malformed frame and serves the next line.

Supported methods: `initialize`, `ping`, `tools/list`, `tools/call`,
`resources/list`, `resources/read`. `resources/write` and
`resources/subscribe` are `-32601`; the resource surface is read-only.

## Tools

### `relic_search`

Input schema:

| Field | Type | Required | Notes |
| --- | --- | --- | --- |
| `character_id` | string | yes | tenant-scoped |
| `query` | string | yes | non-empty |
| `top_k` | integer | no | 1–50, default 8 |
| `budget_tokens` | integer | no | 1–20000, default 800 |
| `branch` | string | no | default `main` |

Calls `POST /v1/retrieve` and returns the scored relics plus citations. Each
citation contains `memory_id`, `kind`, `text`, `status`, `branch_id`,
`source_turn`, `source_id`, `rank`, `score`, `components`, `matched_terms`, and
`reason`. The result is `isError: false`, with the same JSON in
`structuredContent` and in a text content block.

### `relic_write`

Input schema:

| Field | Type | Required | Notes |
| --- | --- | --- | --- |
| `character_id` | string | yes | tenant-scoped |
| `text` | string | yes | 1–8000 characters |
| `source_turn_id` | string | yes | `<conversation_id>:<turn>` or a user message id |
| `kind` | string | no | `fact`, `event`, `preference`, `promise`, `relationship`; default `fact` |
| `branch` | string | no | defaults to the turn's conversation branch |

Calls `POST /v1/characters/{id}/memories`. Provenance is not optional: without a
real user turn of the same character and tenant the service returns `400`, and
the tool returns `isError: true` with the service error. A successful write
returns `{memory, citation}`.

### `memory_forget`

Input schema: `memory_id` (string, required) and `confirm` (boolean, optional).

Without `confirm: true` the tool returns `isError: true` with
`structuredContent.error.code = "confirmation_required"` and does not delete.
That refusal also writes a `decision.recorded` event with outcome `refused`.

With `confirm: true` it calls `DELETE /v1/memories/{id}`, tombstones the relic,
and writes a `decision.recorded` event with `action = "memory_forget"`,
`outcome = "deleted"`, and `subject` equal to the memory id. The tool result
includes the `decision_id` (prefix `dec_`). An unknown or cross-tenant memory
returns `isError: true` with `not_found`; no tombstone is written.

### `persona_render`

Input schema: `character_id` (string, required). Calls
`GET /v1/characters/{id}` and returns the character summary plus
`persona.description`, `persona.personality`, `persona.system_prompt`,
`persona.greeting`, `persona.canon`, `persona.sections`, and
`persona.rendered`.

## Resources

`resources/list` returns two entries per character in the bound tenant:
`lares://character/{id}/card` and `lares://character/{id}/timeline`. Both have
`mimeType: application/json`.

- `card` returns the same character detail as `persona_render`.
- `timeline` returns `{character_id, items, next_cursor}` for up to 100 relics,
  including tombstoned rows. The read is tenant-scoped; a cross-tenant URI
  returns `-32002` and does not reveal whether the character exists.
- The server does not implement resource templates, writes, or subscriptions.

## Tracing

Each `tools/call` writes one local provenance row rooted at `mcp.request`, with
a `tool.call` child and the `memory.retrieve` or `memory.write` span the tool
performs through the service layer. The call is a provenance unit of its own;
it does not pretend to be a chat turn, so `lares audit traces` counts it under
`tool_calls` and keeps it out of chat coverage.

```bash
lares trace show mcp:6f2c...          # the turn_id from the result
lares trace show mcp:6f2c... --json
```

A caller can join its own trace by sending a W3C `traceparent` either beside
`arguments` or in `_meta`. The result carries the stable ids back:

```json
"_meta": {
  "trace_id": "0123456789abcdef0123456789abcdef",
  "span_id": "89abcdef01234567",
  "turn_id": "mcp:6f2c...",
  "traceparent": "00-0123456789abcdef0123456789abcdef-89abcdef01234567-01"
}
```

Raw tool arguments never enter a span. The `tool.call` span stores the tool
name, the argument key names, a SHA-256 argument digest, and a bounded
`key=value` preview that passes through the same redactor as prompts (emails,
bearer/API keys, AWS keys, phone-shaped numbers, and configured patterns).
`tool.argument_preview` is local-only; it is not in the default OTLP export
allowlist. The `LARES_OTLP_ENDPOINT` mirror is opt-in and best-effort: an
exporter that cannot start or a collector that rejects a payload never changes
the tool result or removes the local trace.

## Audit

Every executed tool call appends one `mcp.tool.called` event with `tool`,
`tenant_id`, `user_id`, `latency_ms`, `result_count`, `ok`, `trace_id`, and
either `decision_id` or `error_code`. Refused and failed calls are recorded too.
The event holds no query text or memory text.

```bash
lares audit mcp                 # human table
lares audit mcp --json          # one JSON document
lares audit mcp --limit 500     # newest 500 calls
```

`audit_mcp(repository)` returns `{count, calls, by_tool}`; `by_tool` has
`calls`, `results`, `latency_ms`, and `avg_latency_ms`. The CLI reads the
configured repository, so point it at the same database as the MCP process.

Decision records are the existing `decision.recorded` events; `memory_forget`
does not add a table or a migration.
