# 13. Feature flags: the registry is code, the override is a row

Date: 2026-12-08 · Card: #67 · Status: accepted

## The problem

The card's acceptance line is "change behaviour without a deploy". Every switch
this service has today lives in `Config` or an environment variable, both of
which are read once at startup: turning one of them off means a new process, and
a new process is a deploy. That is exactly the cost the operator is trying to
avoid at the moment they need the lever — a subscriber is down, a route is
misbehaving, a worker needs its fan-out paused while the queue drains.

## The decision

Two halves, deliberately in different places.

**Known flags are declared in code** (`lares/flags.py`). Each one carries a
default and a description, and each must name a branch that exists in the
service; a test asserts every registered name appears as
`self.feature_flag("<name>")` in `service.py`. This is what stops the table from
becoming a graveyard of flags nobody reads, and it is why an unknown name is a
`404` rather than an insert: a misspelling would otherwise sit in the table
looking like an authoritative decision.

**Values are override rows** (`feature_flags`, migration v24), written by
`POST /v1/admin/flags/<name>` and read through a one-second per-process cache.
The window is the design, not an accident:

- Short enough that an operator's flip is visible to the next request. The write
  path clears the cache entry immediately, so the process that was told "off"
  answers "off" on its next call.
- Long enough that the hot path stays cheap. `webhooks.delivery` is read on every
  stored event; a query per event would put a database round trip in the middle
  of the audit path.
- Per process, so a multi-worker deployment converges within a second without a
  coordination protocol. A flag flip is not a transactional operation across the
  fleet and must not pretend to be one.

## What a flag may and may not do

A flag may change *whether* a behaviour runs. It may not change the shape of
stored data, and it may not be the only thing that stands between a tenant and
another tenant's rows: a flag is an operational lever an admin can reach at any
time, so any isolation property it could switch off would become an admin-only
question instead of a structural one. `webhooks.delivery` is the model case —
turning it off stops delivery rows and never stops the audit row, so the system
cannot be made to forget what happened, and turning it back on does not replay
the gap.

## Scope

Flags are global. Per-tenant flags were considered and rejected for this slice:
they turn one row into a matrix, they make "what is the fleet doing" a
multi-dimensional question, and no card has asked for them.

## Authority: the operator token, never a tenant admin

Global *values* settle where the row lives; they do not settle who may write it.
The table has no tenant column, so a session that is bound to one tenant must not
reach it at all: a tenant-a admin flipping `webhooks.delivery` would stop
tenant-b's deliveries, and reading the listing would show tenant-b the
`updated_by` of an admin in some other tenant. Both routes therefore require the
operator's static token (`mode == "static"`, the same privileged mode
`_SESSION_PRIVILEGED_MODES` uses for cross-tenant session issuance) on top of
`role=admin`. `admin` alone is not the authority for this table; it is the role
the operator happens to hold.

The refusal is tested as the harm, not only as the status code: one test asserts a
tenant admin cannot stop another tenant's deliveries, and another asserts the same
principal cannot read which admin flipped a flag.

## Consequences

- The schema moved to v24 (`feature_flags`), so any deployment must migrate
  before the routes exist. An unmigrated process answers `500` on the flag routes
  rather than silently defaulting, which is the failure mode we want.
- `admin.flag.changed` is an audit event with no webhook delivery, matching the
  other `admin.*` events: an operator's flip is a row to read, not a message to
  send.
- The registry makes a flag cheap to add but not free: a new flag needs a reader,
  a test that fails when the flag is ignored, and a line in this ADR's spirit.
