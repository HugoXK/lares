# Roadmap

Retention first. No paid acquisition until the memory and D7 gates pass.

## Status (v0.2.0, 2026-12-21)

- **Phase 0**: core contracts, persona/memory schemas, and the benchmark are
  done. The dsh plugin is implemented and tested against a real `lares serve`.
- **Phase 1**: auth, characters, conversations, messages, regenerate, memory
  correction, branch/rollback, and baseline moderation are done, plus persona
  versions, executable canon, experiments, world knowledge, relationships,
  and media quarantine.
- **Phase 2**: proactive policy, decision log, and quiet hours are done, with
  relationship-aware thresholds and the voice exemplar/consent system; TTS
  voice and push are not.
- **Phase 3**: billing ledger, moderation log, metrics, Docker, and the
  operator surface — hash-chained audit, SLOs, backups, chaos, keys — are
  done; real payment providers and the admin UI are not.
- **Phase 4–5**: content, mobile client, and growth are next.

The reference service is production-shaped, not production-ready: a real
identity provider, TTS voice, push, and the hosted product remain.

## Phase 0 — foundation (W1–W2)

- Monorepo and contracts.
- dsh spike: headless profile, one model, one card.
- Memory and persona schemas.
- Measure: TTFT, recall@2, cost per 1k messages.

**Gate:** TTFT P95 < 1.2s, recall > 80%, cost within budget.

## Phase 1 — core product (W3–W4)

- Auth, characters, conversations, messages.
- Card import and `PersonaSpec` compilation.
- Streaming chat.
- Long-term extraction and memory UI (view/edit/delete).
- Baseline moderation.

**Gate:** 100-turn conversation stable; memory correction works.

## Phase 2 — presence (W5–W6)

- TTS voice messages.
- Proactive scheduler with quiet hours and caps.
- Affinity and milestones.
- Push notifications.

**Gate:** proactive reply > 15%, mute < 3%.

## Phase 3 — business and safety (W7–W8)

- Subscription and coin packs.
- RevenueCat / Stripe.
- Admin console and moderation queue.
- Analytics and cost dashboards.

**Gate:** payment works; moderation SLA < 24h; store checklist green.

## Phase 4 — content and beta (W9–W10)

- 24 official characters.
- Onboarding and Aha instrumentation.
- Closed beta: 200–500 users.
- Retention experiments.

**Gate:** D7 > 20%, memory-grounded conversation rate > 30%.

## Phase 5 — soft launch (W11–W12)

- US / CA / AU / PH.
- Performance and localization.
- Fix retention leaks before scaling spend.

**Gate:** D1 > 40%, D7 > 20%, payer conversion > 3%, LTV/CAC model viable.

## Team and budget

- 4–5 people: founder/PM, 1–2 full-stack, 1 AI/ML, 1 design/growth, part-time
  moderation.
- 12-week budget: roughly $40k–120k depending on region, plus $1k–5k/month cloud
  and $0.5k–2k/month TTS at beta scale.

## Next after launch

- Real-time voice (full duplex, barge-in).
- Group chat / multi-character worlds.
- Creator tools and revenue share.
- IP partnerships and regional expansion.
- B2B white-label of the engine.

## Risks

| Risk | Mitigation |
| --- | --- |
| store rejection | no NSFW, age gate, policy docs, pre-review |
| memory cost | async extraction, cache, compaction, cascade |
| dsh alpha | pin version, adapter layer, fallback provider |
| plugin license/security | MIT/Apache only, sandbox, audit |
| churn | fix D7 before buying traffic; weekly content |
| competition | wedge on memory/persona, not character count |
