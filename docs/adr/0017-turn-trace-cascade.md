# ADR 0017: cascading turn traces on conversation delete

Status: accepted and implemented (option A signed on #603, 2026-12-08;
landed as schema v41 on 2026-12-18). Numbered 0017 because 0013–0016 were taken
on `main` while this card waited; the card's original 0013 path is stale.

## Context

A Postgres DSAR erase can leave one `turn_traces` row behind, still returnable
by `list_turn_traces(user_id=...)` and `dsar_export`. The row describes a turn
of a conversation the erase removed.

The erase runs every sweep inside one transaction, but it deletes traces before
conversations: `lares/postgres.py:3406` sweeps `turn_traces`, and
`lares/postgres.py:3500` deletes `conversations`. `turn_traces` carried no
foreign key (`lares/postgres.py:333`), so nothing coupled the statements. Under
`READ COMMITTED`, a second connection can commit a guarded trace insert between
the sweep and the conversation delete: its `INSERT ... SELECT ... WHERE EXISTS
(conversation)` still sees the pre-erase conversation row, and the already-run
sweep cannot see the new trace. The erase then commits and the trace survives
as an orphan.

`#598` closed the in-process window. This is the cross-connection residue. The
Lead selected option A.

## Decision

`turn_traces.conversation_id` becomes a foreign key to `conversations(id)` with
`ON DELETE CASCADE`, and the erase's conversation delete becomes the single
cascade point. The guarded insert takes a key-share lock on the conversation
row, so the erase's delete waits for that insert to commit and the cascade then
removes the trace.

Postgres adds the constraint with:

```sql
ALTER TABLE turn_traces
  ADD CONSTRAINT turn_traces_conversation_fk
  FOREIGN KEY (conversation_id) REFERENCES conversations(id)
  ON DELETE CASCADE;
```

Before the constraint is validated, the same migration removes rows whose
`conversation_id` has no parent conversation. Those rows are exactly the residue
of an earlier erase. Postgres records the deletion count in a `RAISE NOTICE`,
and the migration deletes only that set; it never touches a trace with a live
parent.

SQLite cannot add a foreign key in place. A forward-only registry step (v41)
rebuilds `turn_traces` with the constraint, copies only rows whose parent still
exists or whose `conversation_id` is NULL (so old orphan residue is dropped),
keeps the indexes, and runs with `PRAGMA foreign_keys=ON`. The step is
checksummed through the registry in `lares/migrations.py`; `SCHEMA_VERSION`
moves from 40 to 41. Like every registry
step it is recorded in `schema_migrations`, so a re-run is a no-op. On Postgres
the guarded trace insert catches a `23503` foreign-key violation (the erase's
delete won the lock race) and returns `None`, the same result as an already
missing conversation.

## Alternatives considered

- **B — re-sweep `turn_traces` after the conversation delete.** It narrows the
  `READ COMMITTED` window but does not close it: an insert can still commit
  between the second sweep and the transaction's commit. Rejected.
- **C — write a tombstone and make the guarded trace op refuse it.** It keeps
  the schema but adds a new refusal path and a tombstone table, and it still
  cannot remove rows already committed by an earlier interleave. Rejected.

## Validation without a Postgres DSN

The interleave regression is
`PostgresRepositoryTests::test_trace_committed_inside_erase_window_leaves_no_orphan`:
two connections at `READ COMMITTED`, one erasing and one committing a trace
between the trace sweep and the conversation delete. It runs only when a DSN is
set (`LARES_TEST_POSTGRES_DSN`), which CI's `postgres` job provides. Locally it
is skipped without that variable.

A skip is not evidence and cannot stand in for the CI `postgres` job. The ADR
declares that Postgres regression, run in that job, as the merge evidence for the
interleave. `PostgresEraseWindowTests::test_v41_removes_orphan_traces_and_adds_the_cascade_foreign_key`
also runs there and proves the migration deletes the old orphan residue, adds
the `ON DELETE CASCADE` constraint, and records v41.

SQLite gets the structural proof a DSN cannot add in
`TurnTraceCascadeMigrationTests`: one test reads
`PRAGMA foreign_key_list(turn_traces)` and asserts the cascade, plus a
behavioural test that deleting a conversation removes its traces; another
upgrades a legacy pre-v41 table, checks the orphan row is dropped while live and
conversation-less rows survive, the four indexes return, and a replay is safe.
The in-memory adapter keeps its existing hard-delete contract by turn id. Those
tests plus the CI `postgres` run are the declared evidence.

## Consequences and rollback

Trace inserts now take a key-share lock on their conversation, so a busy
conversation serialises against its own erase. That is the intended trade: the
erase cannot race a trace write into an orphan. Reads and unrelated
conversations are unaffected.

The migration is forward-only and deletes only orphan rows with no parent
conversation, so there is no data rollback: the removed rows were already
unreachable residue. Reverting the code without reverting the migration leaves a
harmless constraint in place; reverting the migration itself is not supported.
