# ADR 0004 — a versioned `api_keys` table every store adapter can serve

- Status: accepted (lares#7, slice P05a-2)
- Date: 2026-12-02
- Deciders: Lares Dev Lead (owner), Lares Dev 1 (implementer)
- Reviewed by: both T3 seats on lares#290 (advisory — reviewers record
  findings, they do not decide the ADR)

## Context

`#7` needs tenant-scoped API keys with rotation and last-used tracking.
`lares/apikeys.py` already mints a key (`lares_` + 12 hex prefix chars + a
43-char secret) and verifies it against a stored `scrypt$n$r$p$salt$digest`
string, and the in-memory `ApiKeyStore` keeps keys in a dict. What is missing is
durable storage: no table, no migration, no store accessor, so a restart loses
every key and Postgres cannot serve the feature at all.

This slice adds only the storage seam: the numbered step that creates the table
and the four accessors both `SqliteRepository` and `PostgresRepository` can run.
Rotation, expiry and the `401 key_revoked` response path stay with the slices
that own them (`#283`).

## Decision

1. **One numbered step, additive.** `SCHEMA_VERSION` goes to the next free
   number at PR open. `validate_steps` requires the registry to be exactly
   `1..SCHEMA_VERSION`, so a slice must never leave a gap or write a literal
   number ahead of `main`; if another slice lands first, this one renumbers and
   the pinned digests move with it.
2. **Eight columns, no secret.** `api_keys(id, tenant_id, key_prefix,
   key_hash, scopes_json, created_at, revoked_at, last_used_at)`. `id` is the
   handle the audit log and rotation address; `key_prefix` is what a presented
   key is looked up by; `key_hash` is the `scrypt$…` digest string
   `lares/apikeys.py` produced, never the secret; `scopes_json` is the
   normalised scope tuple as JSON; the three timestamps are `REAL`/`DOUBLE
   PRECISION` unix seconds, with `NULL` meaning "never".
3. **`key_prefix` is globally unique, and that is not authorisation.** The
   prefix is 12 hex chars (48 bits) chosen at mint time and returned to the
   caller. This slice's accessors are tenant-first: `tenant_id` is a required,
   non-empty keyword argument, every read filters on it, and there is **no**
   prefix-only accessor — a request must already carry a tenant context before
   it can look a key up. The global `UNIQUE` is kept for `#283`'s prefix-only
   resolver, where the tenant is taken *from the row* rather than re-checked
   after a prefix lookup; today it only guarantees that one prefix cannot
   exist under two tenants. Uniqueness is a correctness aid, not an
   authorisation mechanism, and it never substitutes for the tenant predicate.
4. **`tenant_id` gets an index.** Revocation of a whole tenant, and the future
   admin listing, scan by tenant, not by prefix. `idx_api_keys_tenant` keeps
   that from being a full-table scan once keys accumulate.
5. **scrypt parameters are inherited, not retuned.** `N=4096, r=8, p=1,
   dklen=32` with a 16-byte salt per key (`lares/apikeys.py`,
   `SCRYPT_N/R/P`). A 256-bit secret cannot be brute-forced, so the KDF only
   slows offline checking of a leaked digest; the parameters were chosen to
   stay near 17 ms per verification, under the card's 50 ms ceiling, and
   `verify_secret` re-parses `n/r/p` from the stored string and refuses
   inflated values (`_MAX_N/R/P`) so a tampered row cannot become a CPU denial
   of service. The table stores the whole digest string, which is why a later
   parameter change needs no migration: old rows keep verifying with their own
   recorded parameters.
6. **The accessors take a repository, not a connection.**
   `create_key_record`, `lookup_by_prefix`, `revoke_key` and `touch_last_used`
   accept `SqliteRepository`/`PostgresRepository` and go through `_execute` /
   `_fetchone`, so both adapters get their own commit-and-lock behaviour and
   Postgres gets its `?` → `%s` placeholder translation for free. A bare
   connection would have to reimplement both.
7. **Revocation is a timestamp, and idempotent.** `revoke_key` sets
   `revoked_at` only `WHERE … AND revoked_at IS NULL`; the first call returns
   `True`, every later call `False`, and the original timestamp is never
   overwritten. No row is deleted: the audit trail for `revoked` needs the row
   to still exist.
8. **`last_used_at` is written only after a successful verify.**
   `touch_last_used` refuses a revoked row and returns `False`; the caller
   calls it after `verify_secret` succeeds, never before, so a wrong secret
   cannot refresh the timestamp and mask a stale key.
9. **No `expires_at` and no `name` in this step.** Both are additive columns
   for `#283`; adding them here would put a column in the schema that this
   slice cannot test through its own read path. This is a deliberate cost: the
   expiry slice needs one `ALTER TABLE` under a new version number, and
   `store.py` will grow the field then.
10. **Rollback is forward-only, like every other step.** The registry has no
    down migration. Undoing locally means `DROP TABLE api_keys` plus
    `DELETE FROM schema_migrations WHERE version = <n>`; the next open sees the
    step as pending and recreates the table, which the slice's tests exercise
    on both a fresh and a re-opened database.
11. **DSAR: exempt on both sides, with the reason recorded.** `api_keys` has no
    subject column — it is keyed by `tenant_id` — and it holds credential
    material (`key_hash`), so a subject export must neither return it nor an
    erase sweep silently disable a tenant's live keys. Both exemptions live in
    `lares/dsar.py` next to the other reasoned ones, and the table-inventory
    guard keeps refusing an unclassified table.

## Consequences

- Restart-safe keys land without touching the auth request path: the following
  slices call the accessors instead of the in-memory dict.
- Every future column on `api_keys` costs a numbered step and re-pins the
  sqlite and Postgres digests in `tests/test_migration_registry.py` and
  `tests/test_migration_checksums.py`; that friction is the point of
  ADR 0001.
- `key_prefix` uniqueness is global, so two tenants cannot hold the same
  prefix. A collision surfaces as `ApiKeyPrefixConflict` (a `ValueError`,
  raised `from` the driver exception, message naming the prefix only) from
  whichever adapter executed the insert; the mint-time retry is the required
  behaviour and belongs to the slice that mints keys.
- Postgres parity is covered by the same SQL text with `DOUBLE PRECISION`
  timestamps; the `postgres integration` CI job, not local runs, is the
  evidence for that adapter.
