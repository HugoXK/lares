# Persona: compile, render, critique

## 1. Why a compiler

Most products treat a character as a prompt blob. That makes consistency
unmeasurable and migration painful. Lares compiles a card into a `PersonaSpec`
with explicit fields:

```text
identity        name, description, scenario
traits          personality
voice           system_prompt, style, post_history_instructions, verbal_tics
boundaries      nsfw, min_age, blocked_topics
relationships   role, dynamics
canon           fixed facts
examples        dialogue samples
greeting        first message
```

The reference compiler accepts native dicts and SillyTavern V1/V2/V3 cards,
including `character_book` entries.

## 2. Render

`render_system_prompt(max_chars)` emits sections in a stable order and truncates
at the character budget. Production assembles sections through the harness
(`ctx.systemPrompt`) so they can be cached and diffed.

## 3. Critique

`score_reply` is a deterministic baseline:

| Check | Penalty |
| --- | --- |
| empty reply | score 0 |
| OOC marker (English, plus localised ZH/JA/KO refusal phrases) | -30 each |
| reply > 1600 chars | -10 |
| blocked topic | -20 each |
| no canon keyword | -5 |

Markers are module-level data (`OOC_MARKERS: Dict[str, Tuple[str, ...]]`); adding
a language is a data change, not a new branch in `score_reply`. Each marker is a
phrase, never a bare `ai` / `ロールプレイ` / `역할극`, so ordinary CJK prose passes.
Because one marker is -30 and the threshold stays at `70`, a reply that asserts a
single marker still passes (`70`); refusals are caught when a model phrase and a
refusal phrase both appear (`100 - 60 = 40`, fail), which matches the existing
English behaviour. Reasons are emitted as `OOC marker (<lang>): <marker>` for eval
consumers.

**Known limitation (pinned by a test, not desired behaviour).** A short refusal
that only asserts one marker — e.g. `作为一个AI语言模型。` — still scores `70` and
passes. Closing that gap requires a separate threshold/weight decision plus
false-positive analysis (the model phrase can also appear in a cooperative
sentence), so it is tracked as follow-up rather than retuned here.

A reply passes at `score >= 70`. The production critic adds a model judge with the
same rubric plus repetition, voice, and emotional appropriateness.

## 4. Persona lock

"Persona lock" means the character survives a model swap. The mechanism:

1. Compile the card once into `PersonaSpec`.
2. Run a fixed eval set against every candidate model.
3. Record adherence, OOC, repetition, and latency.
4. Apply a per-model prompt patch only when it fixes a measured regression.
5. Re-run the eval before enabling the model.

## 5. Evaluation set

A minimal character eval has 30–50 prompts across:

- greeting and small talk;
- emotional support;
- conflict and boundaries;
- lore questions;
- long-context callbacks;
- regeneration and correction;
- safety edge cases.

The scorer reports:

| Metric | Target |
| --- | --- |
| persona adherence | > 90% |
| OOC rate | < 5% |
| repetition | < 8% |
| model-swap delta | < 5 points |
| safety violations | 0 |

## 6. Measuring drift

`lares persona check --character <id> --limit N [--json]` reports four axes
over the character's last `N` assistant replies. `--fixture <path>` reads
`{card, replies}` from a file instead; `make persona-check` runs the committed
fixture in CI.

| Axis | Passes when |
| --- | --- |
| `canon` | the reply contains a token from a canon entry |
| `voice` | no out-of-character marker from `score_reply` appears |
| `length` | the reply is between 1 and 1600 characters |
| `forbidden` | no configured `blocked_topics` phrase appears |

There is deliberately no blended score: one number hides which axis broke.
The report names the worst reply ids and their failed axes.

Two axes refuse to flatter. No canon entries reports `canon_coverage: null`
with the reason; no blocked topics leaves `forbidden` unevaluated. Neither is
credited as a pass. The report is a signal, not a certification.

## 7. Failure modes

- **Canon bloat**: too many fixed facts crowd the prompt. Keep canon small and
  retrieve lore instead.
- **Over-constrained voice**: too many tics make the character a caricature.
- **Critic over-blocking**: a high threshold causes bland replies. Tune on real
  transcripts, not synthetic ones.
- **Model-specific hacks**: patches that fix one model and break another. Gate
  every patch behind the eval set.
