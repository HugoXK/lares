# dsh-plugin-lares

The DeepSeek Harness bridge for Lares.

> **Status: skeleton.** This package declares the seam and the package metadata
> only. No tools, adapters, or jobs are registered yet. The reference behaviour
> lives in [`../../lares`](../../lares) and is exercised by `python3 -m lares bench`.

## Why a thin plugin

DeepSeek Harness owns the agent loop, model adapters, tools, sessions, and
plugin lifecycle. Lares owns the companion semantics: causal memory, persona
consistency, proactive policy, and safety. Keeping the bridge thin means the
engine stays portable if the harness changes.

## Planned mapping

| Concern | dsh extension point | Lares behaviour |
| --- | --- | --- |
| Model access | `ctx.llm` | route to a model by intent and budget |
| Prompt assembly | `ctx.systemPrompt` | render `PersonaSpec` sections under a budget |
| Memory search | `ctx.tools` | `relic_search(query, branch, budget)` |
| Memory write | `ctx.tools` | `relic_write(kind, text, source_turn)` |
| Canon check | `ctx.tools` | `canon_check(reply)` |
| Proactivity | `ctx.jobs`, `ctx.webhookRuntime` | utility, quiet hours, caps |
| Safety | `agent/pre-step`, `llm/stream` | policy engine |
| Replay | session log | provenance + CompanionBench |

## Install (when wired)

```bash
# from a dsh host with the plugin published or linked:
dsh plugin --profile web add github:HugoXK/lares#main
```

## Development

The plugin is TypeScript and ESM. The reference contracts are documented in
[`docs/ARCHITECTURE.md`](../../docs/ARCHITECTURE.md) and implemented in
[`lares/`](../../lares). Do not duplicate the scoring logic here; call the
engine service or port the contracts.

## License

Apache-2.0.
