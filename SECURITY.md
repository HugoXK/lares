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

- `lar_state` is retained per character: the G3a audit (#611) classifies every
  persisted key and found no user-id or email shape, but whether the table is
  in DSAR scope is still open in #120 G3.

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
