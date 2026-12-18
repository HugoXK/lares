# Security

## Reporting

Report vulnerabilities privately to the maintainer. Do not open a public issue
for a security problem. Include a reproduction, the affected file, and the
impact.

## Scope

In scope:

- memory isolation and branch rollback correctness;
- persona prompt injection through character cards or lore;
- age-gate and content-policy bypasses;
- unsafe proactive behaviour;
- secrets or credential leaks.

Out of scope:

- model output quality in general;
- provider outages;
- social engineering of the maintainer.

## Design rules

1. **No secrets in the repository.** Provider keys come from the environment.
2. **Untrusted cards are data, not code.** Do not evaluate card content.
3. **Sandbox any future card scripting.** The reference core does not execute
   card content.
4. **Memory writes are append-only.** Corrections supersede; hard delete is for
   DSAR only.
5. **Safety runs before and after generation.**
6. **Proactive messages are opt-in and rate-limited.**

## Service controls

- Authentication is disabled only for loopback development. Set `LARES_TOKEN`
  or `LARES_AUTH_SECRET` before exposing the service.
- Session tokens are HMAC-SHA256 and stateless; rotate `LARES_AUTH_SECRET` to
  invalidate all sessions.
- Rate limits and body limits are enforced at the edge. Move them to Redis when
  running more than one instance.
- Payment writes should use `Idempotency-Key`.
- Logs include request IDs and metadata, not message bodies or bearer tokens.
- The SQLite file contains private conversation data: restrict its permissions
  and encrypt the volume at rest.
- Model provider keys are read from the environment and are never written to the
  repository or logs.

## Tenancy and RBAC

- Session tokens carry `tenant_id` and `roles`.
- Session issuance is principal-bound: member sessions must match the caller's
  `tenant_id` and `user_id`; admin/static principals may cross tenants
  explicitly and every such issuance emits an `auth.session.issued` audit event.
- Characters and conversations are tenant-scoped; cross-tenant reads return
  `404`.
- `POST /v1/auth/session` requires an already authenticated principal. An
  unauthenticated caller cannot mint a token, not even for the default tenant.
- A member may only reissue a session for its own `sub` in its own tenant, and
  only with roles it already holds. A member cannot choose another `user_id`,
  switch tenants, or escalate to `admin`.
- The static `LARES_TOKEN` and an authenticated `admin` principal may issue for
  another tenant or subject. Every privileged issuance records the actor,
  target tenant, and target subject in `auth.session.issued` before the token
  is returned — including one that stays in the same tenant and subject; a
  member renewal is not audited.
- Admin routes (`/v1/admin/stats`, `/v1/moderation/logs`) require the `admin`
  role.
- A named reader is the caller's own: `POST /v1/retrieve` (and the historical
  `retrieve_as_of`) accept `conversation_id` and `user_id`, and both must be a
  subject the caller may speak for. A person naming another conversation or
  another person gets `403 subject_mismatch`; an admin or service-mode token may
  speak for another subject, and a deployment with auth disabled keeps the ids
  it was given. An unprivileged caller gets that same `403 subject_mismatch` for
  a conversation id that does not resolve, so the route cannot answer "does this
  conversation exist"; an admin or service-mode token (and a deployment with
  auth disabled) keeps the empty result.
- Tenant isolation now covers session issuance, billing, and moderation reads
  and writes. It must still be audited before a multi-tenant launch.

### Audit retention (ADR-lite 0001)

`auth.session.issued` rows retain `subject_user_id` after a DSAR erase for
accountability over privileged cross-tenant session issuance. Rows hold
identifiers only (`actor_sub`, `actor_mode`, `actor_roles`, `subject_user_id`,
`target_tenant`, `roles`) and never message text; `GET /v1/events` hides this
class from every principal except static/local operators. These rows follow the
normal event-retention cutoff (`LARES_RETENTION_DAYS`, default 90 days) and are
removed by the maintenance pass; `dsar.erased` is the only permanently retained
event type (it keeps `user_id` and counts as proof of erasure). DSAR erase
removes content and relationships, not these accountability records.


## Data subject requests (DSAR)

`GET /v1/dsar/:userId/export` and `POST /v1/dsar/:userId/erase` are
owner/admin-gated. Both sides are driven by one table-driven inventory in
`lares/dsar.py` — `ERASE_COVERED`, `ERASE_EXEMPTIONS`, `EXPORT_SECTIONS`,
`EXPORT_EXEMPTIONS` and `ERASE_WITHOUT_EXPORT` — guarded by
`tests/test_dsar_coverage.py`, which enumerates the runtime schema and fails
when a table carries no recorded judgement. This section states the scope; the
implementation detail is in `docs/OPERATIONS.md`.

### Erased

Every table named by `ERASE_COVERED` is covered by the erase in one transaction
and counted in the erase result: memories and their embeddings, conversations and
messages, scenes and their cast, relationships and relationship events, blocks,
subscriptions, transactions, moderation logs, events, outbox and its consumer
offsets, jobs, write decisions, usage records, idempotency keys, turn traces,
turn records and retrievals, proactive events, decisions, outcomes, preferences
and deliveries, inbox items, episodes, memory patterns, memory approvals, memory
shares, stream replay frames, media assets and reviews, webhook deliveries and
persona exposures. All of those rows are hard-deleted except `webhook_events`,
which is retained as a dedupe row with a stubbed payload (see "Retained, and
why"). The erase itself writes one row: the `dsar.erased` marker (subject id and
the erase counts).

### Exported

`EXPORT_SECTIONS` maps the subject's tables to the sections of the export
envelope: memories, conversations (each carrying its messages), relationships
(with their relationship events), transactions, moderation, events, outbox,
subscriptions, proactive (events, decisions, outcomes), usage, traces,
retrievals, patterns, approvals and shares. A capped section requests at most
`EXPORT_SECTION_CAP` (1000) rows and is reported in `truncated` when the cap is
reached, because more rows may exist behind the window. A table absent from the
envelope carries its reason in `EXPORT_EXEMPTIONS` (for example `messages`,
which is nested under conversations), every omission is published in the
envelope's `exemptions` list, and the counters in `ERASE_WITHOUT_EXPORT` name
each erase class with no export section and why.

### Retained, and why

- `dsar.erased` is the only permanently retained event type: its `user_id` and
  counts are proof that the erase ran and it carries no content.
- `auth.session.issued` keeps `subject_user_id` for accountability over
  privileged cross-tenant session issuance (ADR-lite 0001, the audit-retention
  note above). It holds identifiers only, follows the normal event-retention
  cutoff (`LARES_RETENTION_DAYS`, default 90 days) and is not exported today.
- `audit_ledger` is append-only security evidence keyed by tenant and event:
  ids and hashes, never subject text. Deleting a link would break every hash
  after it; the events it chains are exported under `events`/`moderation`.
- `webhook_events` keeps its `(provider, event_id)` dedupe row so a replayed
  provider delivery is still rejected; erase overwrites `payload` with
  `{"_erased": true, "reason": "dsar"}`
  ([ADR 0002](docs/adr/0002-webhook-payload-erase.md)).
- `lar_state` is per-character simulated state, out of both erase and export
  scope: the audit (#611/#705) found no user-id or email shape and no user
  linkage, the user-derived aggregates are not identifying, and the decision is
  recorded in [ADR-lite 0018](docs/adr/0018-lar-state-dsar-scope.md) (#852).
- Tenant and global configuration that belongs to no subject is untouched:
  characters, lore entries, persona versions and experiments, voice exemplars,
  worlds and their facts, character knowledge, API keys, webhook endpoints,
  feature flags, model prices, queue fairness rows, rate-limit buckets and
  leases. `ERASE_EXEMPTIONS` carries the reason for each.

### Out of scope

- Retention schedules, the legal basis per data class, and cross-border
  questions (Owner/legal).
- Media and voice storage: the `media_assets` rows are erased with the subject,
  but no object store is deployed and a binary transfer path is a follow-up.
- Tenant-wide admin export tooling (#67); this section covers one subject's
  export and erase.

## Known limitations

- The reference server has no TLS; terminate TLS at a gateway.
- Rate limiting and idempotency are in-process; not multi-instance safe.
- The safety gate is a deterministic baseline, not a classifier.
- SQLite is single-node; use Postgres for scale.
- DSAR export does not include `auth.session.issued` audit rows; complete DSAR
  access coverage for audit records is a P2 follow-up.

The reference safety gate is not sufficient for production. See
[`docs/SAFETY.md`](docs/SAFETY.md).

## Disclosure

We aim to acknowledge a report within 72 hours and to ship a fix or a mitigation
plan within 30 days, depending on severity.