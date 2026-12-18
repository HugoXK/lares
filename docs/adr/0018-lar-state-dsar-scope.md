# ADR 0018: `lar_state` stays out of DSAR subject erase/export scope

Date: 2026-12-18 · Card: #852 · Status: accepted · Decision: Lares Lead

## Context

`lar_state` stores one row of per-character simulated runtime state keyed by
`lar_id`; it has no `user_id` column. The G3a audit (#611, landed in PR #705;
merge `25e46e70`) classifies every persisted key:

| key | classification |
| --- | --- |
| `lar_id`, `mood`, `energy`, `last_tick_at` | not user-derived |
| `affinity`, `last_interaction_at` | user-derived aggregates (interaction sentiment and timing) |
| `pending` | unknown free text; today only `life-event:<epoch>` stamps |

The seeded rows carry no user-id or email shape, and the positive control in
`tests/test_dsar_lar_state_audit.py` proves the detector can fail. Before this
decision the two DSAR exemption maps still named "G3 follow-up in #120", the
inventory guard kept `lar_state` in `G_RESEARCH`, and `docs/OPERATIONS.md` said
the choice was open.

## Decision

`lar_state` is out of DSAR subject erase and export scope and is retained per
character. Both exemption maps keep the entry, `erased["lar_state"]` stays 0, and
the reasons cite this ADR. `tests/test_dsar_coverage.py` treats it as a
permanent exemption and asserts the citation; `tests/test_dsar_lar_state_audit.py`
remains the schema drift guard. No schema, erase path, export path, adapter, or
counter changes.

## Why an in-scope sweep is rejected

- There is no subject linkage to select on: the row is keyed by `lar_id`, not by
  a user.
- The two user-derived values are aggregates of interaction sentiment and
  timing within a shared character; the audited shape has no user-id or email
  value.
- Deleting the row would reset shared character state for every user of that
  character. One subject's request must not clear another user's shared state.

## Rollback and risk

If `LarState` gains a new field/key, the audit test fails and this decision must
be re-classified before a release. The audit classifies field names and its own
seeded values; it does not inspect live rows, so user content written into the
existing `pending` list would not fail it. That value risk is accepted until a
writer guard exists, and changing what the runtime stores in `pending` requires
an explicit review of this risk. Reversal is a policy and test change only.
