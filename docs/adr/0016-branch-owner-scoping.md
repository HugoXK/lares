# 16. A branch is per-owner; `main` stays the shared branch id

Date: 2026-12-12 · Card: #621 · Status: accepted

## The problem

Every conversation is created on branch `main` (`Service.create_conversation`),
and a relic's owner is `meta.user_id`. The two bulk writers selected rows by
`(character_id, branch_id)` only:

- `fork` copied every active row on the parent branch into the child branch, so
  one person's private text could land in another person's child branch.
- `rollback` tombstoned every active row on the branch with
  `source_turn > to_turn`, so one person's rollback deleted another person's
  memories. It also reached a second conversation of the *same* person, because
  both conversations number their turns from 1 and shared `main`.

The read path was not the problem: `_retrieve_memories` narrows by the reader
named on the request (`conversation_id` / `user_id`) through
`filter_visible`. The writers ignored the same owner the rows already carried.

## The decision

`main` stays the default `branch_id`; every branch-scoped bulk writer filters
by the owner in `meta.user_id`. Option (a) from the card — renaming every
conversation's branch to `branch_<id>` — would rewrite existing rows and make
retrieval and DSAR depend on a data migration for no additional isolation, so
it is rejected.

- `fork(memories, from, to, user_id=...)` copies only active rows whose
  `meta.user_id` is that owner. It raises `ValueError` when the owner is blank
  rather than silently copying everything.
- `rollback(memories, branch, to_turn, user_id=..., source_ids=...)` tombstones
  only active rows of that owner. When the caller passes `source_ids` (the
  messages the rollback removes), a row is also required to have been read
  from one of them. `Service.rollback_conversation` always passes the removed
  ids, so conversation A's rollback cannot reach conversation B of the same
  person. A caller that passes `None` keeps the turn-only rule; the service
  never does.
- Legacy rows without `meta.user_id` are not copied or tombstoned by these
  writers. They remain readable under the existing scope rules, and an
  explicit memory operation still works on them. No column is rewritten, so
  there is no migration and no dry run.

A branch is therefore a timeline namespace, not an ACL: two conversations of
the same owner may share `main`, and a child branch is still the owner's own
copy-on-write timeline.

## Readers and writers agree

- `retrieve` (and chat retrieval) narrows by the scopes `conversation`,
  `character`, `user_profile`, `world`; the caller may name a conversation and
  user, and `_require_named_reader` refuses an identity the principal cannot
  speak for. A conversation-scoped relic is visible only to that conversation,
  a user-profile relic only to that person (or a live ADR 0011 share), a
  character relic to that character, and a world relic to everyone.
- `GET /v1/characters/{id}/memories` (`Service.list_memories`) is the
  tenant-scoped administrative view of a character's branch. It does not claim
  to be a per-user read; a caller that needs the reader's view uses
  `retrieve`, which applies the filters above.
- The bulk writers now select the same `meta.user_id` the write path stores,
  so what a user writes is what their rollback and fork can reach.

## Consequences

- Cross-owner data loss and cross-owner copying on `main` are gone; a
  two-user regression test pins both.
- A rollback is scoped to the messages it removes, so it no longer undoes the
  same person's other conversation.
- Rows written before owner tagging are outside these bulk writers. They are
  still returned by reads that select their scope, and an operator can give
  them an owner with the normal memory update path if a rollback must reach
  them.
