# ADR 0002 — do-not-remember patterns live in their own additive table

- Status: accepted (lares#20, controls slice S1) · 2026-12-02 · Dev Lead + Dev 4

## Context

A do-not-remember rule is per tenant/user configuration, not audit history and
not corpus content. It must survive restarts, list back to its owner, and make
repeated creation idempotent without a read-then-write race.

## Decision

1. **Own table, v12 registry step.** `memory_patterns` is created by a checksummed
   step in `lares/migrations.py` (SQLite script + Postgres statements) with
   `SCHEMA_VERSION` moved to 12 in the same edit.
2. **Normalised unique key.** Rows store the `normalize_pattern()` form and
   `(tenant_id, user_id, pattern)` is unique, so re-creating a rule returns the
   existing row; the same index serves the per-user list query.
3. **Warning stored, not enforced.** `pattern_warning()` is persisted for the UI,
   but a broad rule is still accepted; only empty or over-long patterns are
   rejected as `BadRequest`.

## Alternatives

- Reuse `memories` with a marker column: mixes configuration into the retrieval
  corpus, and every query would need the marker.
- Process-memory only: loses the rule on restart, cannot be shared by replicas.

## Risk and rollback

Additive `IF NOT EXISTS` step: rollback is reverting the code, leaving a table
nothing else reads and dropping no rule row.

## Addendum — which subject a rule belongs to (lares#356)

The unique key above is `(tenant_id, user_id, pattern)`, and until this slice
nothing derived `user_id` from anything authoritative: the rule routes copied
the request body's `user_id`, while the write path keyed memories by the
conversation's `user_id` (default `keeper`). A member authenticated as `alice`
who created a conversation without one therefore owned rules under `alice` while
the memories they were meant to govern carried `keeper`, so the rule matched
nothing — a policy that silently did not apply.

`lares/controls.py::pattern_owner(principal, requested_user_id=None)` is now the
single producer of that key, and both the rule routes and write admission ask it:

1. the authenticated subject wins: `user_id = principal["sub"]`, and the body's
   `user_id` is never stored verbatim;
2. `admin`, and the service modes `static` (a local operator with no auth in
   front of it) and `api_key` (whose `sub` is `apikey:<id>`, not a person), may
   name a different `requested_user_id` — those credentials legitimately act for
   another subject, and refusing them would break every key-driven write;
3. any other principal naming a different id gets `PatternOwnerError(
   code="subject_mismatch")`, surfaced as `403` before a memory row, a rule row
   or an event is written;
4. with no principal at all the requested id is kept and `keeper` is the
   default, which is the same default the conversation path uses, and `""`
   counts as absent rather than as a subject called empty-string.

Write admission resolves the same key (`Service._admission_owner`), so
`meta["user_id"]` on a memory and `user_id` on the rule that governs it cannot
disagree, and `_apply_plan` reports what a rule suppressed — rule id and text
hash, never the candidate text — as `suppressed` beside `ids` on the existing
`memory.written` event.

No migration: the v12 table and its unique index are reused verbatim. Row-level
`user_id` values written before this addendum are unchanged, and a rule created
under the old body-trusting path keeps the subject it was stored with.

## Addendum 2 — the service-credential scope (lares#356 review)

`admin` and the service modes `static` and `api_key` may name the subject they
act for, because their `sub` is `service` or `apikey:<id>` and cannot own a rule.
That makes an API key a **tenant** credential, not a per-user one: any valid key
in a tenant may write a rule for any subject in that tenant, so a key must not be
handed out as if it were a member credential, and revoking a member does not
reduce what a key can do. `session` and OIDC principals are the only ones refused
(`403 subject_mismatch`) for naming another subject.

The turn-path admission point and the upgrade note for conversations that still
carry `user_id=keeper` are documented in `docs/OPERATIONS.md`, "Do not
remember".
