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
every content word with a synonym passes. And a streamed reply is scanned again
on every delta (P27h), so a leak stops the wire before the rest of the reply is
written — but the text already emitted cannot be un-sent, so the turn is left
unstored and the `done` frame reports the hits. The finalisation scan stays
authoritative: it re-reads the whole reply and writes the one decision.

## 8. Pinned persona versions

New conversations pin the current `persona_versions` row; chat, streaming and
regenerate compile that spec and record `persona_version_id`, `spec_hash` and
`rules_hash` on the turn trace. `POST /v1/conversations/:id/persona` switches
the pin explicitly (optional `expected_persona_version_id` compare-and-set),
emits `decision.recorded` and `conversation.persona.upgraded`, and treats the
current version as a no-op.
