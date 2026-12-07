# dsh-plugin-lares

The DeepSeek Harness bridge for Lares.

> **Status: wired.** The plugin registers three tools, one stable system-prompt
> section, and an `agent/pre-step` guard against a running `lares serve`. The
> end-to-end contract is executable: [`test/e2e.test.mjs`](test/e2e.test.mjs)
> starts the real service, drives the tools through a fake `ctx`, and commits
> the resulting transcript as [`test/artifacts/e2e-transcript.json`](test/artifacts/e2e-transcript.json).

DeepSeek Harness owns the agent loop, model adapters, tools, sessions, and
plugin lifecycle. Lares owns the companion semantics: retrieval ranking,
persona compilation, the decision record, and the safety policy. The bridge is
deliberately thin — it adapts those contracts and never reimplements scoring.

## Wiring

| dsh extension point | Lares behaviour |
| --- | --- |
| `ctx.tools` → `relic_search` | `POST /v1/retrieve`; returns scored citations (`memory_id`, `text`, `score`) and refreshes the prompt block |
| `ctx.tools` → `relic_write` | `POST /v1/characters/{id}/memories`; requires `source_turn_id`, records the `memory_write` decision |
| `ctx.tools` → `persona_render` | `GET /v1/characters/{id}` plus `POST /v1/retrieve`; returns the exact prompt text and its SHA-256 |
| `ctx.systemPrompt` → `lares.persona` | stable persona prefix + budgeted `## Relics` block, ordered at `DEPLOYMENT_PERSONA_PREFIX` |
| `agent/pre-step` | `POST /v1/safety/screen`; `{kind: "reject"}` on a blocked turn, otherwise refreshes relics and continues |

Not wired in this slice: `canon_check`, `ctx.jobs`, `llm/stream`, session-log
replay, and registry publishing. See `docs/ARCHITECTURE.md` for why.

## Configuration

| Key | Default | Meaning |
| --- | --- | --- |
| `baseUrl` | `http://127.0.0.1:8787` | Lares service root |
| `characterId` | — | the character this bridge speaks for (required) |
| `apiKey` | — | a scoped Lares token (required; `lares token create`) |
| `topK` | `6` | default relic count (1–50) |
| `promptBudgetTokens` | `400` | prompt budget, 4 characters per token |
| `timeoutMs` | `10000` | per-request timeout; dispose aborts in-flight calls |

The scoped key is sent as `Authorization: Bearer …`. A missing key fails before
any network call with code `missing_api_key`. 401/429/5xx surface as typed
`LaresToolError`s (`auth_failed` / `rate_limited` / `upstream_error`) and only
ever echo the first eight characters of the key, never the secret.

Every request carries `X-Lares-Trace-Id`, a deterministic 32-hex value derived
from the session and turn: `sha256("lares:dsh:v1:<sessionId>:<turn>")[:32]`.
The service echoes it and binds the turn trace, so a dsh session and a Lares
trace share one id. `test/e2e.test.mjs` pins both the derivation and the
transmitted header.

## Prompt assembly

`persona_render` and the prompt section share `assemblePrompt`:

- the persona is always included, even when it alone exceeds the budget
  (`within_budget: false`);
- relics are added whole, in rank order, as `- [relic:<id>] <text>` lines;
- a relic that does not fit is skipped, never cut mid-text;
- `prompt_hash` is the SHA-256 of the exact text the model receives.

The section is synchronous, so it serves the last composed prompt; the plugin
warms it at load and refreshes it on `relic_search`, `persona_render`, and every
allowed pre-step. If the service is unreachable at load, the section says the
persona is still loading and the first tool call reports the real error.

The pre-step fails open on a prompt-refresh error (the reply path screens the
message again server-side) but closes the turn when the screen itself refuses
it. A screen request that cannot reach Lares is treated as an infrastructure
error, not a policy violation.

## Install

This slice does not publish. Link the package into a dsh profile and enable it
with the bundled patch:

```bash
dsh plugin --profile web add ./plugins/dsh-plugin-lares
```

Then set `characterId` and `apiKey` in the profile's own `cordis.patch.yml`
(the bundled patch ships them empty on purpose). Requires dsh
`>=0.2.1-0 <0.3.0` and Node.js 24+.

## Development

```bash
# Python service (repo root)
python3 -m unittest discover -s tests

# Bridge contract — starts a real `lares serve`, no mocks of the API
cd plugins/dsh-plugin-lares
npm test
```

The e2e test needs `python3` and the repository root above the plugin. It runs
on Node 22.23.5 during development (type stripping); `engines.node` declares
the supported runtime, not the one used for the recorded run.

## License

Apache-2.0.
