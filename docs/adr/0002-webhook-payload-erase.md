# ADR 0002 — erase stubs a webhook payload instead of deleting the row

- Status: accepted (lares#120 G2) · 2026-12-02
- Deciders: Lares Lead (signed option a), Lares Dev Lead, Lares Dev 4 (implementer)

## Context

`webhook_events` records one row per delivered provider event
(`provider`, `event_id`, `tenant_id`, `type`, `payload`, `status`) under
`UNIQUE(provider, event_id)`; that constraint is the duplicate-delivery guard.
The `payload` is the raw envelope and can embed user text, so DSAR erase could
not ignore it, and until this slice the table sat in `ERASE_EXEMPTIONS` as
"G2 follow-up in #120".

That exemption's wording was about the **payload**, not about the keys: the
columns that make the row a dedupe record carry no subject content.

## Decision

Option (a), signed by the Lead: erase keeps the row and overwrites `payload`
with a fixed stub.

1. Erase rewrites `payload` to `{"_erased": true, "reason": "dsar"}`. No
   original field, key name, length or hash is retained, so nothing about the
   erased content can be reconstructed from the row.
2. `provider`, `event_id`, `tenant_id`, `type`, `status` and `created_at` stay
   verbatim, so `UNIQUE(provider, event_id)` still rejects a replay both before
   and after the erase: `record_webhook_event` returns `False` in both cases.
3. The sweep attributes rows exactly like the outbox and job sweeps: structural
   `user_id` / identifier matching over parsed JSON, never substring. A row
   whose JSON cannot be parsed is left alone, because it cannot be attributed to
   any subject.
4. `webhook_events` moves from `ERASE_EXEMPTIONS` to `ERASE_COVERED` with its
   own counter, so a second erase counts `0` (already erased) over the same
   rows — idempotent by construction, not by a flag.

## Why not (b): delete the rows

Deleting the delivery rows would erase the payload too, but it also erases the
only record that the provider event was ever seen. Providers retry deliveries
for days; a re-delivered `invoice.paid` or `charge.succeeded` after an erase
would then look new to us and be processed a second time — duplicate billing for
an event the account already paid for. A stub keeps the dedupe contract intact
and is strictly safer than a delete, at the cost of one tombstone row per
erased delivery.

## Export

The envelope does not carry webhook rows (`EXPORT_EXEMPTIONS`), so a stub can
never be exported as personal information. If a later slice exports the table,
it may emit only `provider` / `event_id` / `type` / `status` — never `payload`,
stub or not.

## Risk and rollback

Attribution is structural over the identity fields the application itself
reads: `user_id`, `client_reference_id` (the fallback the Stripe handler uses at
`lares/payments.py`), and the subject's conversation/message ids. A delivery
whose only identity is a provider field outside that set — a bare
`customer_details.email`, a `customer` object id, or free text — is not
attributed and stays. Widening the set is a code change with its own regression
test, not a silent pass; the earlier wording that only "free text" escapes was
too narrow (the `client_reference_id` case was a real miss, found in the
`#285` security review). This is the standing limit of payload sweeps, recorded
here rather than silently accepted. Rollback is reverting the code: rows already
stubbed keep the stub (the original payload is gone by design and is not
recoverable), and the counts stop being reported.
