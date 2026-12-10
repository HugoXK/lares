# Lares design

> Companion engine first, consumer app second.

## 1. Problem

AI companion products are session-shaped. A user opens a chat, talks for a while,
closes it, and the relationship resets. The failure is not the model's prose. It
is the absence of **continuity**:

- the character forgets facts, preferences, and promises;
- the character has no life between sessions;
- the character drifts when the model or prompt changes;
- regeneration and history edits create contradictory memories;
- growth depends on volume and novelty, not relationship depth.

Lares treats those as systems problems, not prompt problems.

## 2. Thesis

Three promises define the product:

1. **She remembers.** Memory is causal, sourced, correctable, and branch-aware.
2. **She has a life.** A persistent runtime and a proactive policy create presence
   without spam.
3. **She stays her.** A compiled persona plus a critic keep the voice stable
   across long conversations and model swaps.

## 3. Users and wedge

- Primary: 18–34, English-speaking, anime / romance / roleplay / emotional
  companionship, mobile-first.
- Secondary: regional markets after the first wedge is proven.
- Launch content: 24 curated characters, not an open marketplace.
- Explicit non-goals at launch: NSFW, group chat, digital humans, open UGC.

## 4. Core loop

```text
proactive message or user message
  -> retrieval (branch-aware, budgeted)
  -> persona assembly
  -> streamed reply
  -> async memory extraction
  -> relationship update
  -> next proactive decision
```

The loop is designed so the **first token never waits** on memory extraction,
moderation, or proactive scheduling.

## 5. System layers

| Layer | Responsibility | Reference | Production |
| --- | --- | --- | --- |
| Client | chat, voice, Lararium, onboarding | CLI | Flutter + Next.js |
| BFF | auth, characters, conversations, billing, push | none | NestJS |
| Persona | card -> spec -> prompt -> critic | `lares/persona.py` | same contracts, model critic |
| Memory | causal relics, decay, branches | `lares/memory.py` | Postgres + pgvector |
| Runtime | mood, energy, affinity, life events | `lares/runtime.py` | scheduler + queues |
| Proactivity | utility, quiet hours, caps | `lares/proactive.py` | push + feedback |
| Safety | age, content, self-harm, audit | `lares/safety.py` | classifier cascade |
| Agent | loop, tools, model adapters | not wired | DeepSeek Harness |
| Models | generation, extraction, critique | none | model router |
| Voice | TTS, ASR, barge-in | none | cloud providers |

## 6. Data model (production)

- `users`, `characters`, `character_versions`, `conversations`, `messages`
- `memories` (kind, text, provenance, branch, status)
- `memory_embeddings` (tenant, relic id, model, vector) — separate in the
  reference (`memory_embeddings`, SQLite schema v25), a pgvector column in
  production
- `memory_edges` (temporal, causal, contradicts, belongs_to_branch, sourced_from)
- `relationships` (affinity, level, milestones)
- `proactive_events` (candidate, utility, decision, delivery)
- `subscriptions`, `transactions`
- `moderation_logs`, `events`

The reference `Store` is a deliberately small SQLite subset of this model.

## 7. Correctness invariants

1. Every model-visible memory has provenance.
2. A memory belongs to exactly one branch.
3. Rollback tombstones, never deletes, memories after the rollback turn.
4. A user correction supersedes the old relic; the old one remains auditable.
5. Proactive messages are opt-in, rate-limited, and quiet-hour aware.
6. Safety gates run before generation and after generation.
7. The chat path never blocks on the agent path.

## 8. Metrics

North star: **memory-grounded conversations per weekly active user**.

Supporting:

- D1 / D7 / D30 retention;
- proactive reply rate and mute rate;
- memory recall, contradiction rate, correction acceptance;
- persona adherence and OOC rate;
- TTFT P95 and voice end-to-end latency;
- cost per 1k messages and gross margin.

## 9. Failure modes

| Failure | Symptom | Mitigation |
| --- | --- | --- |
| Memory hoarding | context bloat, slow, expensive | importance, decay, budget, consolidation |
| Future leak | rollback remembers a discarded branch | branch ids + tombstones + tests |
| Persona drift | "you sound different" | spec + critic + model-swap eval |
| Proactive spam | mute, uninstall | utility + caps + quiet hours + opt-in |
| Safety miss | store rejection, harm | cascade + age gate + audit |
| Cost blowup | negative margin | model cascade, cache, compaction |

## 10. Roadmap

See [`ROADMAP.md`](ROADMAP.md). The 12-week plan is deliberately retention-first:
no paid acquisition until D7 and the memory gate pass.
