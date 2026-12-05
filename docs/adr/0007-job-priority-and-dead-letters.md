# ADR 0007: job priority, bounded aging, and dead letters

Status: accepted

## Context

`jobs` was a strict FIFO table: `claim_job` ordered by `available_at,
created_at` and nothing else, so a single slow class of work (a proactive tick
that fans out over a large tenant) could starve every other job behind it, and
a job that exhausted `max_attempts` ended in `failed` with only its last error
retained. There was no way to express "this matters more", no way to ask how
deep a tenant's backlog is, and no way to replay a job that died.

## Decision

1. **`priority` is a column, not an ordering hint.** `v16` adds
   `jobs.priority INTEGER NOT NULL DEFAULT 0`, plus
   `(status, priority DESC, available_at)` and `(status, tenant_id,
   available_at)` indexes. A row written before v16 claims at priority 0, which
   reproduces the old FIFO order exactly.
2. **Aging is bounded and coarse.** Effective priority is `priority +
   min(cap, waited / aging)` with `LARES_QUEUE_AGING_SECONDS` (default 300) and
   `LARES_QUEUE_AGING_CAP` (default 10). A job cannot be starved forever, and a
   declared high priority cannot be erased by an arbitrarily old low-priority
   job. The bonus is deliberately slower than the claim interval: at one claim
   per second every waiting job would age into the same class and the column
   would decide nothing.
3. **Both adapters implement the same arithmetic.** In-memory calls
   `effective_priority`; SQLite expresses it in the `ORDER BY` with
   `MIN`/`MAX`. The contract tests in `tests/test_jobs.py` run the same fixture
   against both and assert the same claim order.
4. **Dead letters are a state, not a table.** `v16` adds `dead_at`,
   `last_error`, and `attempt_errors` (JSON list) so a job that exhausts its
   attempts keeps its payload, its history, and its identity. A separate table
   would need a second copy of the payload and a second retention rule.
   Exhausting `max_attempts` moves the job to `dead` instead of `failed`;
   legacy `failed` rows stay readable and are still collected by
   `prune_jobs`. `lares jobs replay --dead` puts them back with `attempts = 0`
   and `attempt_errors` intact, because the point of a replay is that someone
   read the history first.

## Consequences

- A queue with no priorities behaves as it did before: same order, same
  states, and tests for both adapters pass unchanged.
- `job_stats()` can report depth by priority and by tenant from the same rows,
  without a new query path.
- The four new columns are nullable or defaulted, so `v16` runs on a live
  database without a rewrite; `_sqlite_up_v16` skips a column that a replayed
  fixture already carries.
