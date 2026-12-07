# ADR 0008: per-tenant deficit counters for claim fairness

Status: accepted

## Context

`#58` shipped a fairness *rotation*: `Worker.tick` remembers the tenants it
served in this rotation (`skip_tenants`) and `LARES_QUEUE_BATCH` bounds how
many distinct tenants one rotation touches. That guarantees a second tenant is
served inside a rotation, not that a tenant with 100 queued jobs and a tenant
with 1 get equal shares over an hour. The rotation restarts every tick, so its
memory is one batch deep, and a large backlog is still served roughly in
proportion to its size.

Deficit round robin fixes that by giving each tenant a credit balance that
survives the tick: a tenant gains one credit per rotation and spends one per
claim, so a tenant that has been under-served accumulates a claim on future
turns. Keeping the balance in process memory would reset on every restart and
differ between workers, which is the same bug as no memory at all.

## Decision

1. **A table, not a column on `jobs`.** `queue_tenants(tenant_id TEXT PRIMARY
   KEY, deficit REAL NOT NULL DEFAULT 0, updated_at REAL NOT NULL DEFAULT 0)`,
   migration step 17 (`SCHEMA_VERSION` 17), with the Postgres statement kept
   separately (`DOUBLE PRECISION`) because `#224` hashes each dialect's text.
   A column on `jobs` would be per job, and the balance is per tenant.
2. **Created on first claim, never on enqueue.** `enqueue` stays a single
   insert; a tenant with no row reads as deficit 0. Writing a row for every
   enqueue would add a second write to the hot path for a value only the
   claim side consumes.
3. **Advisory, not authoritative.** The balance feeds the claim ordering
   (`priority + aging + deficit`); it never decides whether a job *may* be
   claimed. Dropping the table costs fairness, not work, and
   `LARES_QUEUE_DRR=0` falls back to the shipped rotation without a schema
   change.
4. **The migration is additive and idempotent.** One
   `CREATE TABLE IF NOT EXISTS`; the post-check reads the table's shape, not
   just its name, because a pre-existing table with that name would otherwise
   look migrated while missing the columns the claim path writes.

## Consequences

- The fairness rotation remains the fallback and keeps its own tests; DRR is
  layered on top rather than replacing it, so a workspace that never claims
  twice from different tenants behaves exactly as before.
- `schema_version` moves to 17, which every test that pins the current version
  must acknowledge — that tripwire is the point of pinning it.
- The claim path gains one UPDATE per claim on the winning tenant; it buys
  fairness, not throughput, and the batch knob still buys fairness only.
