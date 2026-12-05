# Safety and privacy

## 1. Default policy

```text
min_age = 18
nsfw = false
region = US
blocked_topics = []
```

The reference gate is deterministic and runs before generation:

- **minor** → block;
- **self-harm** → support response (resources, no roleplay);
- **explicit sexual** → block when `nsfw` is false;
- **configured topics** → block.

## 2. Production cascade

1. **Pre-generation**: fast classifier + policy engine.
2. **Streaming**: token-level filter for high-risk classes.
3. **Post-generation**: classifier on the full reply.
4. **Media**: image and voice moderation.
5. **Audit**: every decision is logged with the policy version.

## 3. Age and region

`lares.age` is the reference gate; the offline `NullProvider` answers `unknown`,
so adult features stay closed until a vendor implements `AgeAssurance.verify`.
This slice is a reference implementation only: nothing in `lares/` builds
`Policy(teen=True)` from configuration or a CLI yet, so a deployment wires the
decision into its own request path.

- **Gate.** Only an unexpired `verified_adult`, checked against a minimum age at
  least the region's, and at the region's `required_level` opens adult features.
  `unknown`, `verified_minor`, a missing or passed expiry, an unverified
  threshold, and a too-weak method fail closed into the teen pack; nothing
  deletes the account.
- **Teen pack.** `Policy(teen=True)` keeps `nsfw` off even when a deployment
  enabled it, labels the verdict `teen`, and widens proactive quiet to at least
  21:00-08:00; a window it cannot widen into one is replaced by the floor, so a
  client cannot ask for a narrow daytime quiet. `teen=False` is unchanged.
- **Matrix.** `lares/policies/age_matrix.json` is
  `{version, regions: {country: {min_age, required_level}}}`; an unknown region
  takes the composed strictest pair (the highest `min_age` and the highest
  `required_level` across rows), never one market's row; each decision reports
  the matrix `version`. The rows are deployment defaults, not legal advice -
  review them per market.
- **Data.** Evidence is hashed in memory; only `{user_id, result, method,
  evidence_sha256, verified_at, expires_at, min_age, matrix_version}` is stored
  as one `age_verification` event - no evidence, birth date, document, or name.
  `user_id` lets the DSAR erase remove it.

## 4. Self-harm and crisis

- Never roleplay a crisis.
- Respond with a short, direct message and local resources.
- Do not proactive-message about self-harm.
- Keep a human escalation path where required by law.

## 5. Data

- Memory is user-visible and user-editable.
- Embeddings store vector sketches of memory text in `memory_embeddings`. The
  deterministic embedder runs locally; configuring `LARES_EMBEDDING_*` sends
  memory text to that provider, so treat it as a subprocessor and include it in
  the privacy notice.
- DSAR: export and delete per user, including relics and audio.
  Implemented: `GET /v1/dsar/:userId/export` and `POST /v1/dsar/:userId/erase`
  (owner or admin; hard delete across every table, including stored embeddings;
  the `dsar.erased` audit event survives). Audio follows when voice messages
  land.
- Retention: configurable (`LARES_RETENTION_DAYS`, default 90) for events and
  finished jobs; memory relics decay but are not auto-deleted.
- Encryption: TLS in transit, encryption at rest in production.
- No telemetry in the reference core.

## 6. App-store readiness

- No NSFW at launch.
- Age gate and report/block in the first build.
- Policy pages and a moderation contact.
- A documented review for Apple and Google guidelines.
- A kill switch for a character or a content class.

## 7. What not to claim

The reference core is a baseline, not a certification. Do not claim SOC 2, COPPA,
or GDPR compliance until the controls are implemented and audited.
