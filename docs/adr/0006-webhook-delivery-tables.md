# ADR 0006 — webhook endpoints and deliveries get their own numbered step

- Status: accepted (lares#53, interface pack; schema step v14)
- Number: first written as ADR 0005, renumbered to 0006 before merge — `#334`
  owns 0005 (`docs/adr/0005-temporal-memory-and-episodes.md`)
- Date: 2026-12-04
- Deciders: Lares Dev 3 (implementer), Lares Dev Lead (owner)
- Reviewed by: both T3 seats on lares#340 (advisory — reviewers record
  findings, they do not decide the ADR)

## Context

`#53` makes outbound webhooks durable: an endpoint carries a signing secret and
a subscription list, every emitted event fans out one delivery row per
subscribed endpoint, and failed deliveries are retried on the job queue and
dead-lettered. Nothing in the schema could hold either row before this step, so
both the in-memory and the SQLite/Postgres adapters needed a new version.

The step must not read a live row at migration time beyond the tables it
creates, and a partially migrated database must be able to replay it — the same
constraints ADR 0001 records for every numbered step.

## Decision

1. **One numbered step, additive.** `SCHEMA_VERSION` goes to the next free
   number (14 at the time of writing), `MIGRATION_V14_WEBHOOKS` creates
   `webhook_endpoints` and `webhook_deliveries`, and the step is appended to
   `MIGRATION_STEPS` in the same commit. `validate_steps()` keeps the registry
   exactly `1..SCHEMA_VERSION`.
2. **Forward-only and checksummed.** The step is immutable once released: the
   checksum test pins its text, and a correction ships as v15, never as an edit
   to v14. SQLite applies it inside the existing transactional runner; Postgres
   runs the same DDL through `POSTGRES_V14_WEBHOOKS`.
3. **Two tables, not one.** `webhook_endpoints` is operator configuration
   (url, secret, events, active); `webhook_deliveries` is an append-mostly
   ledger (event, attempt, status, response code/snippet, idempotency key,
   replay count). They have different lifetimes: deleting an endpoint must not
   erase the ledger of what was already delivered to it.
4. **The signing secret is stored in the clear, deliberately.** Outbound
   signing needs the key, not a verifier, so `secret` sits beside an unsalted
   `secret_hash`. `secret_hash` is a digest of the stored secret, kept beside
   it for display and audit only: it is written on save, it is never read on
   the send path (which signs with `secret` itself), and **no uniqueness is
   enforced** — the column declares no `UNIQUE` constraint and nothing looks an
   endpoint up by it, so two endpoints may hold the same secret. The migration comment names the deviation; `public_endpoint()` and `webhook_audit()` never project either
   column, no `/v1` route serves them, and `dsar.py` refuses to export the table
   with that reason. The consequence is recorded where it matters: a database
   or backup copy exposes the secrets it holds, so backups of a Postgres
   deployment carry the same sensitivity as the token store.
5. **Erase path.** `#38`'s payload-erase rule reaches the ledger through
   ADR 0002: a delivery's stored payload is the event id plus the redacted
   event, never a copy of conversation text, so erasing a character does not
   leave webhook copies behind.

## Consequences

- A read of `webhook_deliveries` reaches the tenant through its endpoint:
  `webhook_deliveries` carries no `tenant_id`, and the step creates
  `(status, next_attempt_at)` and `(endpoint_id, created_at)` instead. Tenant
  filtering is a JOIN on `webhook_endpoints` (`repository.list_webhook_deliveries`).
- Downgrade is a restore from backup; there is no down migration, matching
  ADR 0001.
- Postgres keeps its own object names (`webhook_endpoints`,
  `webhook_deliveries`) and its own idempotent DDL, so a database created before
  this step reaches the same shape at connect time.
