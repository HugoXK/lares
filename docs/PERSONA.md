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

### Voice profile and exemplars

P24b exposes the P24a vector and bank to operators without a model call:
`lares voice profile --character <id> [--reply TEXT] [--tenant T] [--json]`
prints the seven features over consented exemplars (or the card's voice fields
when the bank is empty); `--reply` adds `score_style(reply, profile)`, the
`1 / (1 + distance)` similarity and three largest non-zero mismatches.
`lares voice exemplars --character <id> --scene <tag> [--k N]
[--token-budget N] [--tenant T] [--json]` lists consented picks with reason,
similarity, token cost and text. Both resolve the character in
`--tenant`/`LARES_TENANT_ID`, exit `2` `character_not_found` otherwise, escape
control characters in human output, and never write.

### Promoting an approved turn

`lares voice promote --character <id> --conversation <id> --turn <n> --scene
<tag> [--scene <tag>] --consent [--id ID] [--actor NAME] [--tenant T] [--json]`
copies one stored assistant reply into the bank as an `approved`, consented row
dated by the turn, with the style vector computed from the reply. It refuses a
turn of another character, a reply that no longer matches the record's output
hash, a reply carrying a canary marker, an empty reply, an id that already
belongs to another character, and any call without a scene tag or `--consent`.
Each promotion writes one `voice_exemplar_promoted` decision.

### Auditing the voice state

`lares voice audit --character <id> [--limit N] [--tenant T] [--json]` joins the
three things an operator needs without application logs: the bank (consented and
unconsented counts, scene tags), the style profile those rows produce, and the
`voice_exemplars` and `voice_exemplar_promoted` decisions recorded for this
character in this tenant. Decisions print as the journal's own records, so no
exemplar text is echoed.

### Scene embeddings in selection

`select_exemplars(character_id, scene, k, token_budget, embedder=...)` ranks by
exact scene tag, then by how close each tag is to the scene, then by style and
recency. `lares voice exemplars --embeddings` passes the configured provider
(`lares.embeddings.build_provider`, so the deployment's embedding model when
one is set and the deterministic hash projection otherwise);
`--no-embeddings` and the default keep the exact-tag ranking byte for byte. A
scene that no tag names is the case this changes: without an embedder such a
scene falls back to style and recency, with one the nearest scene wins. Vectors
are computed at selection time from the tags in a single batched call and are
never stored, and every pick carries `scene_similarity` (`0.0` when no embedder
was supplied). A provider that fails or answers with the wrong shape exits `2`
`embedding_failed` rather than degrading into an exact-tag answer that looks
like a ranking.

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

## 6. Executable canon

A structured `canon` object compiles into typed rules; a plain list of strings
stays prompt text and gains no gate.

```json
{"canon": {
  "must_not_contain": [{"term": "AI", "severity": "hard"}],
  "must_mention": ["Aurelia"],
  "attribute_equals": [{"entity": "Aurelia", "field": "age", "value": "30"}],
  "relationship_allowed": [{"a": "Aurelia", "b": "Marek", "type": "sister"}],
  "timeline": [{"before": "the fire", "after": "the flood"}],
  "custom": [{"pattern": "as an AI"}]
}}
```

| Type | A reply violates it when |
| --- | --- |
| `must_mention` | the term is absent |
| `must_not_contain` | the term is present |
| `attribute_equals` | `field` is mentioned without `value` |
| `relationship_allowed` | `a` and `b` are both mentioned without `type` |
| `timeline` | `before` and `after` are both mentioned, out of order |
| `custom` | the regular expression matches |

Matching is NFKC and case-insensitive; an ASCII term matches on word
boundaries and a CJK phrase matches as a substring. Each rule id is
`<type>:<term>` in declaration order, so a moderation row or trace names the
rule without a marker. `severity` is `hard` (default) or `soft`; two rules that
can never both hold (for example the same term in `must_mention` and
`must_not_contain`) fail at compile time.

**Delivery.** A non-streaming reply is validated before it is stored. A hard
violation is regenerated at most twice with a bounded directive that names the
violated rule ids and at most 120 characters of each offending span; the
rejected draft is never fed back. A clean repair is delivered. If both repairs
fail, the card greeting is delivered only when the output policy allows it and
it passes the same canon gate, with `meta.canon_fallback: true` on the message;
otherwise the turn ends `422 canon_violation` and no assistant message is
stored. Soft rules are reported in `canon_violations` and never block or repair.

A streaming reply cannot be un-sent: `must_not_contain` is checked at sentence
boundaries, whole-reply rules at `finish()`, and a violation ends the native
stream with an `error` frame (`code: "canon_violation"`) instead of storing the
message. The OpenAI-compatible stream returns `400 canon_violation` before its
first delta when the verdict is known. A canary hit or a reply the output policy
replaces is not judged against canon on either path.

Each repair attempt emits a `canon.repair` span with the rule ids, `rules_hash`,
and a reply hash; the fallback emits `canon.fallback` with the rule ids and
`rules_hash`. Neither carries reply text, and
`lares_canon_repairs_total{outcome="repaired"|"fallback"|"blocked"}` counts the
outcome.

## 7. Failure modes

- **Canon bloat**: too many fixed facts crowd the prompt. Keep canon small and
  retrieve lore instead.
- **Over-constrained voice**: too many tics make the character a caricature.
- **Critic over-blocking**: a high threshold causes bland replies. Tune on real
  transcripts, not synthetic ones.
- **Model-specific hacks**: patches that fix one model and break another. Gate
  every patch behind the eval set.

Operators can inspect the stored state, its decayed view, and the decoded recent
event log with `GET /v1/relationships/{characterId}`.
