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

### Voice exemplars in the prompt

A character opts in by id (`LARES_VOICE_EXEMPLAR_CHARACTERS`) after human review.
A chat turn may carry a `scene` tag; the service selects at most three consented
rows, re-checks character and consent, charges each rendered block against
`LARES_VOICE_EXEMPLAR_MAX_TOKENS`, and injects a kept row as an assistant message
inside `<data kind="exemplar" trust="untrusted">` under the untrusted-data rule.
An unlisted character stays prompt-only byte for byte, and a tight
`LARES_CONTEXT_BUDGET_TOKENS` drops exemplars before memory or history.

An opted-in turn writes one `voice_exemplars` decision (input hash, versions,
count, tokens, budget) for `lares audit decisions --action voice_exemplars`; the
id/text snapshot in its params lets replay skip a bank that has since changed.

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
exemplar text is echoed. The scan covers only the newest `DECISION_SCAN_LIMIT`
voice decisions of the character; when that window fills, JSON sets
`"truncated": true` and the human output prints a scan-cap note on stderr, so a
short list is never mistaken for a complete history.

### Scene embeddings in selection

`select_exemplars(character_id, scene, k, token_budget, embedder=...)` ranks by
exact scene tag, then by how close each tag is to the scene, then by style and
recency. `lares voice exemplars --embeddings` passes the configured provider
(`lares.embeddings.build_provider`, so the deployment's embedding model when
one is set and the deterministic hash projection otherwise);
`--no-embeddings` and the default keep the exact-tag ranking byte for byte. A
scene that no tag names is the case this changes: without an embedder such a
scene falls back to style and recency, with one the nearest scene wins. Vectors
are computed at selection time from the tags in one batched provider call (the
OpenAI-compatible provider chunks a batch above 64 inputs into separate HTTP
requests) and are never stored, and every pick carries `scene_similarity`
(`0.0` when no embedder was supplied). A provider that fails or answers with
the wrong shape, including an empty vector, mixed dimensions, or a non-finite
value, exits `2` `embedding_failed` rather than degrading into an exact-tag
answer that looks like a ranking.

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

### Voice A/B harness

`lares.voice_ab.run_voice_ab(...)` runs the same cases through a prompt-only arm
and an exemplar-augmented arm over one repository, then reports style similarity
to `target_style` (a `compute_style_vector` mapping), canon violations as rule
ids only, and cost: audited `voice_exemplars` tokens plus ledger tokens, or
`None` when the ledger has no rows. Every run appends one `voice_ab` decision.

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

A character can tune canon severity without rewriting every rule through its
card's `canon_policy`:

```json
{"canon_policy": {
  "mode": "shadow",
  "overrides": {
    "must_not_contain": "soft",
    "must_mention:Aurelia": "hard"
  }
}}
```

`overrides` accepts a rule type or an exact `<type>:<term>` rule id; an exact
rule id wins over its type, and an override replaces the rule's own severity.
`mode: "shadow"` forces every compiled rule to `soft`, so violations are still
reported and audited but never repaired or blocked. The policy is validated with
the canon (unknown keys, modes, or severities are a `422 canon_invalid` on the
turn), is part of the compiled `rules_hash`, and changes the persona version's
`rules_hash` while preserving its stored spec.

A streaming reply cannot be un-sent: `must_not_contain` is checked at sentence
boundaries, whole-reply rules at `finish()`, and a violation ends the native
stream with an `error` frame (`code: "canon_violation"`) instead of storing the
message. The OpenAI-compatible stream returns `400 canon_violation` before its
first delta when the verdict is known. A canary hit or a reply the output policy
replaces is not judged against canon on either path.

Each repair attempt emits a `canon.repair` span with the rule ids, `rules_hash`,
and a reply hash; the fallback emits `canon.fallback` with the rule ids and
`rules_hash`. A `canon.evaluate` span's `rules` lists only the rules actually
evaluated for its outcome: none for a screened or canary-replaced candidate,
the prefix rules for a streamed feed hit, the stream-guard rules for a finish
hit, and the full compiled set for whole-reply validation. Neither carries
reply text, and
`lares_canon_repairs_total{outcome="repaired"|"fallback"|"blocked"}` counts the
outcome.

**Style drift threshold.** Each character's persisted tracker under
`persona_drift` carries its alarm `threshold` (default `2.0`; `PATCH
/v1/characters/{id}` accepts `drift_threshold` from `0.1` to `20`). Changing
it keeps the baseline, EWMA, samples and alarm latch intact, and `GET
/v1/characters/{id}` returns the report as `drift`.

## 7. Measuring drift

`lares persona check --character <id> --limit N [--json]` reports four axes
over the character's last `N` assistant replies. `--fixture <path>` reads
`{card, replies}` from a file instead; `make persona-check` runs the committed
fixture.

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

## 8. Failure modes

- **Canon bloat**: too many fixed facts crowd the prompt. Keep canon small and
  retrieve lore instead.
- **Over-constrained voice**: too many tics make the character a caricature.
- **Critic over-blocking**: a high threshold causes bland replies. Tune on real
  transcripts, not synthetic ones.
- **Model-specific hacks**: patches that fix one model and break another. Gate
  every patch behind the eval set.

## 9. Persona A/B experiments

`lares/experiments.py` defines deterministic assignment for persona-version
experiments: a named, optionally salted set of 2-20 weighted arms, each naming
a distinct immutable version. Arms normalise by name, so order never changes
`definition_hash`. Assignment hashes the version, salt, name and conversation
id into weighted spans without clocks or process state, so a conversation
keeps its arm across restarts. `assignment_record` returns the exposure fields
(`algorithm`, `experiment`, `experiment_hash`, `arm`, `persona_version_id`);
`verify_assignment` re-checks a stored exposure. Invalid definitions raise
`ExperimentError`. Adapters persist definitions in `persona_experiments` and exposure rows in `persona_exposures` (one per experiment and conversation, erased with the conversation). `record_persona_exposure` re-checks the stored definition, confirms the conversation belongs to the character and tenant, and returns the existing row on replay; `get_persona_exposure` and `list_persona_exposures` read the ledger.

The admin API defines and lists these experiments through
`POST`/`GET /v1/characters/:id/experiments`; the first definition writes one
`persona_experiment_created` decision record (`decision_id`, input hash,
policy/model version, arm count). Creating a conversation with `experiment`
assigns its arm deterministically, pins `persona_version_id`, records one
idempotent exposure, returns the assignment, and appends one
`persona_exposure_recorded` decision record. Admins list the ledger through
`GET /v1/characters/:id/experiments/:name/exposures`.

Operators can inspect the stored state, its decayed view, and the decoded
recent event log with `GET /v1/relationships/{characterId}` or
`lares relationships show --character <id> --user <id>`.

## Relationship transitions

`App.apply_relationship_event(...)` maps events to bounded deltas via `lares/relationship_policy.py`: harm lowers trust and raises tension, repair restores trust once inside 24 hours, benefits halve per type per day and harm is never discounted; duplicate turns and rapid repeats are skipped and audited.

Explicit dialogue acts are mapped by `lares/relationship_acts.py` and
`App.apply_dialogue_act(...)` over the same transition table: conservative
English and Chinese cues cover promise kept/broken, vulnerability, conflict,
apology (repair), boundary violation, and milestone. Harm cues outrank an
apology in the same utterance, negated or ambiguous text yields no act, the
classification decision is audited, and deltas still pass through the shared
guards.

## Relationship reset

User correction requires explicit confirmation: `App.reset_relationship(...)`
demands `confirm="RESET"`, a reason, and actor, scoped to the caller's tenant.
All adapters lock the row, clear the dimensions and legacy affinity fields in
one transaction, and append a `reset` event negating the prior state so replay
returns to neutral. The reset state, reset event and `relationship_reset`
decision (visible via `lares audit decisions`) share that locked transaction:
if the audit append fails the whole reset is rolled back and the request fails
`503 audit_unavailable`.

### What a reply may not say (P27e, #30)

A prompt guard keeps unknown world facts out of the prompt; a reply can still
state one, because a model paraphrases what it read in an earlier turn, in a
shared relic, or before a retcon. `lares.worldguard` is the detector for that:
`scan_reply(reply, hidden_facts)` reports the facts a reply states, best first,
and each hit carries the fact id, the score, the reason (`verbatim` or
`paraphrase`) and two counts — never a term and never the fact text, so a hit
is safe to write into an audit record. `explain()` names the matched terms; it
is a console diagnostic, not a log line.

Two rules, both script-agnostic. A fact quoted verbatim — normalised, with
punctuation and spacing removed — is a hit at score `1.0`. Otherwise a fact is
a hit when at least two of its identity-bearing terms appear in the reply and
cover at least `0.6` of them. Terms are numbers, words of four characters or
more that are not stopwords, and CJK bigrams taken after the particles are
removed; a word matches on a four-character prefix, so `froze` still matches
`frozen`. The hidden set comes from `world_facts_hidden_for(character_id,
as_of)`, the exact complement of `world_facts_for` on the same rows, so a guard
can neither re-scan a fact the prompt already showed nor miss one it did not.

Measured on the fixture in `tests/test_worldguard.py`: 12 of 13 leaks caught —
verbatim, changed verb forms, possessive and word-order rewrites, in English and
Chinese — with no false positive on the 10 replies that merely share
vocabulary. The one miss replaces the claim word with an unrelated one ("the
duke has died" against "the duke is dead"); a lexical detector cannot reach it,
and it is pinned as unreachable so an improvement has to say what it changed.
Two limits belong to the caller: a fact with fewer than two salient terms can
only be caught verbatim, and a reply that echoes the user's own words is
indistinguishable from a leak until the wiring compares the two.

**Wiring (P27g).** Every reply on the chat, regenerate and compat paths is
scanned against the hidden set after the safety screen and before the turn is
stored. `LARES_WORLD_SPOILER_GUARD` picks the behaviour: `block` (the default)
withholds the reply and answers `422 world_spoiler` carrying the fact ids and
scores only, `audit` records the decision and delivers, `off` never reads the
hidden set at all. A tenant with no hidden facts pays nothing and records
nothing. One `world_spoiler` decision is written per scanned reply — including a
clean one — with `hidden_count`, `scanned_count`, `hit_count` and `max_score`,
so an operator can answer "did the guard run on this turn" and not only "did it
fire"; `lares audit` reads it like any other decision.

Two limits are honest. The detector is lexical, so a paraphrase that replaces
every content word with a synonym passes. And a native SSE reply is scanned
again on every delta (P27h), so a leak stops the wire before the offending
delta is written — but text already emitted cannot be un-sent, so the turn is
left unstored, the `done` frame reports the hits and its `reply` is the clean
emitted prefix (empty when the first delta was blocked), never the raw reply.
The finalisation scan stays authoritative: it re-reads the whole reply and
writes the one decision. The OpenAI-compatible stream buffers the whole reply
and refuses a blocked one (422 `world_spoiler`) before its first delta.

## 8. Pinned persona versions

New conversations pin the current `persona_versions` row; chat, streaming and
regenerate compile that spec and record `persona_version_id`, `spec_hash` and
`rules_hash` on the turn trace. `POST /v1/conversations/:id/persona` switches
the pin explicitly (optional `expected_persona_version_id` compare-and-set),
emits `decision.recorded` and `conversation.persona.upgraded`, and treats the
current version as a no-op. `POST /v1/characters/:id/persona/upgrade` previews
a bulk switch over every mismatched pin with a signed token; apply re-checks
all pins atomically (409 `preview_stale`, no partial writes) and audits
`decision.recorded` plus one `conversation.persona.upgraded` per conversation.

## 9. Relationship posture

Each chat turn reads the relationship state at the turn's clock through the
deterministic decay view, without writing a row. The state maps to a short,
non-numeric posture (`new`, `familiar`, `steady`, `close`, `guarded`, `tense`)
and a behavioural instruction rendered at the `relationship` prompt section.
Stored floats are never shown to the model. The same posture and rounded
dimension values are attached to the `chat.turn` trace
(`relationship_mode`, `relationship_trust`, `relationship_intimacy`,
`relationship_tension`), and the replay record carries the rendered
instruction so replay reproduces the prompt after live state changes.
Regeneration refreshes the posture before the model call. Refused turns write
no relationship state.

## Persona version semver

Every distinct spec is stored once by canonical hash and receives a semver from
its structural diff against the highest-semver previous version. Nested
mappings and lists (including mappings inside lists) are inspected
recursively: removing a mapping key or list entry (counting duplicates), or
changing a container type, bumps **major**; adding a key or list entry bumps
**minor**; scalar edits and list reordering bump **patch**. Mapping entries in
a list are paired only when they share the same `id`, so replacing an entry
with a different id counts as a removal plus an addition (major). The first
version is
`1.0.0`, callers may still pass an explicit `semver` to
`save_persona_version`, and rollback versions follow the same policy.

## World knowledge a character may know (P27b, #30)

World facts carry a `visibility` (`public`/`faction`/`private`/`secret`) and a
`valid_from`/`valid_to` window; `character_knowledge` holds the per-character
`knows` edge. Every generation surface compiles its spec through
`App._conversation_persona`. Only an accepted chat or regenerate turn attaches
facts (after validation, screening/admission/adult and budget checks; support
and injection-refusal turns attach none), and it attaches **only** the facts
`world_facts_for(character_id, as_of)` returns and re-checks each with
`can_know` at the injection boundary, so a wrong adapter cannot cross the
knowledge line; a fact the character may not know is never rendered. The
lookup is intentionally tenant-wide (there is no conversation-to-world link),
so all worlds in a tenant share one world namespace. The block is labelled
untrusted data (`kind="world_fact"`), capped at
`LARES_WORLD_FACT_MAX_TOKENS` (default `512`, `0` = off) counting the shared
block header once, and rides inside the system message so a provider's prompt
cache keeps the prefix. A turn with candidate facts writes one
`world_knowledge` decision — input hash binding a digest of candidate ids and
SHA-256 text hashes (never the text itself), policy/model version,
candidate/selected/dropped/rejected counts and the token budget — readable
with `lares audit decisions --action world_knowledge --json`. Replay restores
the turn's own snapshot from the record's `params.world_facts` instead of
re-reading today's world, so a retcon cannot rewrite an old prompt.

## Persona spec schema upcasters

Stored persona versions are immutable JSON; `lares.spec_upcast` migrates a deep copy on read through one registered step per schema version and never mutates the stored document. Unversioned specs are treated as current, v0 legacy flat or `spec.data`/`data` card wrappers upcast to flat v1 fields, and future versions, downgrades, missing or failing upcasters, invalid canon and non-JSON values raise typed `PersonaSpecMigrationError` instead of crashing. `upcast_stored_spec_json` returns canonical JSON for a stored text document.

## 10. Model-judge trait rubric

`lares.drift_judge` complements the deterministic style features with a
model-judge rubric over four traits (`warmth`, `formality`, `verbosity`,
`playfulness`, each 0-5). `TraitRubricJudge` samples the configured gateway
(default 3, capped at 5), averages the valid samples, reports per-trait stdev
and a confidence that combines sample agreement with the valid-sample fraction.
Malformed JSON, out-of-range scores and gateway failures are counted as invalid
samples without exposing raw output; zero valid samples raises `RubricError`
rather than recording a fake zero. The prompt contains only bounded character
identity and reply text, marked as data.

## 11. Approved-reply centroid distance

`lares.centroid_drift.ApprovedReplyCentroid` builds a unit centroid from a character's approved, consented voice exemplars (`from_repository` reads the existing exemplar bank; card and withdrawn rows are excluded, duplicates are deduped by id and order is deterministic). Embeddings are validated as finite, same-dimension, non-zero vectors; provider errors, dimension or model changes, empty replies and cancellation to a zero centroid raise `CentroidError` instead of fabricating a distance. `score` returns cosine distance and a threshold breach flag; centroids round-trip through `to_dict`/`from_dict` with schema validation so operators can store or audit the exact vector space used.

## 12. Drift-label calibration

`lares.drift_calibration.calibration_report` joins operator labels (`drift`/`stable`, bool, or 0/1) to persisted alarm flags or a score threshold and reports the confusion matrix, precision, recall, F1, specificity, false-alarm/false-negative rates, accuracy, point-biserial correlation and per-class score distributions. Undefined rates and correlations are `None`, duplicate/malformed rows raise `CalibrationError`, and `best_threshold` selects the F1-maximizing cutoff (ties prefer higher recall, then higher threshold) with an optional recall floor without inventing a default when no cutoff qualifies.

## 13. Experiment reports

`lares.experiment_report.experiment_report` joins an experiment definition to stored exposure rows and optional conversation outcomes. Each exposure is re-derived with `verify_assignment`; stale definition hashes, wrong algorithms, unknown arms, mismatched versions, duplicate ids/conversations, malformed timestamps and outcomes for unexposed conversations raise typed `ExperimentReportError`. The report returns per-arm configured weight share, observed exposure share and delta, outcome counts, and per-metric mean/n (booleans become 1/0 rates; missing metrics report n=0 with mean `None`), never conversation ids.


## Reviewed persona patches

`preview_persona_patch(character_id, base_version_id, patch)` applies a
JSON-merge-patch mapping to the current immutable version without writing,
validates canon, reports the changed top-level fields, the resulting spec and
semver, and binds the preview to a `reviewed_hash` (base version, base hash,
normalised patch and candidate hash). `apply_persona_patch` requires that hash
inside one repository transaction and refuses with `PersonaPatchConflict` when
the base is no longer current or the hash differs, so a stale or edited review
cannot be applied. Malformed patches, no-op patches and canon conflicts raise
`PersonaPatchError`; a candidate identical to an existing version returns that
row instead of creating a duplicate.
