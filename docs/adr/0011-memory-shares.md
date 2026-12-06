# ADR 0011: a share is a grant, not a copy

Status: accepted

## Context

`#404` gave every relic a `scope` and a `scope_id`, and `#457` closed the read
that named no reader. Both assumed the answer to "who may read this" is a
function of the relic alone: its scope, its owning id, its tenant. `#462` P19b
asks for the other case — one person deliberately letting another read a relic
that is not theirs.

The tempting shape is to copy the relic into the grantee's scope at grant time.
It is also wrong four ways: the copy goes stale when the source is superseded, a
revoke has to hunt down copies (including any the grantee exported), the source
owner's erase no longer erases what the grantee reads, and two copies of one
fact can disagree in retrieval — the exact silent merge `#464` exists to stop.

## Decision

1. **A grant is its own row, and the relic is untouched.** `memory_shares`
   stores `(tenant_id, memory_id, grantee_kind, grantee_id, granted_by,
   granted_at, revoked_at)` with a `UNIQUE` on the grantee triple. Reading a
   shared relic resolves the grant at read time, so it is always the current
   relic, with its current status, scope and trust tier.

2. **Revocation is a timestamp, never a delete.** `revoked_at` keeps the row, so
   a citation recorded while the grant was live can still say what was readable
   then. `list_shares` hides revoked rows by default and shows them on request.

3. **A re-grant revives the row.** The `UNIQUE` constraint plus an upsert that
   clears `revoked_at` keeps one row per (relic, grantee) across grant cycles,
   so "who may read this" never accumulates historical duplicates that a later
   reader has to disambiguate.

4. **Revocation narrows visibility and deletes nothing.** Dropping a grant must
   not remove the relic, its citations or its audit trail: the owner did not ask
   to forget anything, only to stop sharing it.

5. **Every field is part of the identity, so an empty one is refused.** A
   `grantee_kind` outside `("user", "character")` or an empty id would write a
   grant no reader can match — a permission that silently grants nothing — so
   `_assert_share_fields` raises instead.

## Consequences

- The grant is not a scope, so `resolve_scopes`/`visible_in_scope` are unchanged;
  `#463` reads `memory_shares` when it resolves a shared `user_profile` relic,
  rather than widening the scope vocabulary.
- The DSAR half stays in `#464`: export lists shares and per-scope counts, erase
  removes the shares of the erased subject. A share points at a relic and is not
  text, so it must not outlive the subject it names — but that rule belongs with
  the eraser, not with the grant.
- `TRUNCATE_TABLES` includes `memory_shares`; a reset that skipped it would leak
  permissions across tests, which is the one place a stale grant is invisible.

## Rollback

The migration is forward-only, like every step in the registry. A reverse path
is `DROP TABLE memory_shares` after the last reader of it is removed; since the
relic is untouched by design, dropping the table costs grants and nothing else.
