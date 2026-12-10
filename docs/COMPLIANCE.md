# Compliance evidence pack

`lares compliance build` exports the safety policy the tree actually ships, as
one signed JSON document a reviewer can check instead of trusting a release
note. `lares compliance verify` re-reads the code and fails when the policy
moved after the pack was signed.

```sh
export LARES_EVIDENCE_KEY=<hex>            # same key as `lares evidence`
lares compliance build --out /tmp/pack     # all known artifacts must be present
lares compliance verify /tmp/pack
```

## What the pack records

| Artifact | Fields |
| --- | --- |
| `age` | age-matrix version, regions, accepted proof levels, verification event type |
| `crisis` | crisis policy version, matrix version, regions, severities |

The pack has no user id, message text, verification evidence, or birth date.
Every value is read from the module the server runs, not from a document that
could drift away from it.

## Gate semantics

- `build` collects every known artifact and fails with the artifact name when a
  required one is absent; `--require age` narrows the scope for a release that
  genuinely does not ship the rest, and the pack records that narrower list.
- `verify` checks four things in order: the fields are exactly the signed set,
  the pack's commit is the tree's commit, the HMAC matches, and every artifact
  that is still in the tree is byte-for-byte what the pack recorded. Re-running
  a build after a matrix bump therefore invalidates an old pack.
- The signature uses the same canonical JSON and key as `lares evidence`
  (`LARES_EVIDENCE_KEY` or `LARES_EVIDENCE_KEY_FILE`), so an operator already
  equipped for release bundles needs no second secret.

## What it is not

The pack proves which policy shipped; it is not legal advice, a certification,
or a statement about a deployment's runtime behaviour. Test results, red-team
reports, incident counts, and the DSAR erasure proof are not in this pack yet;
when they are added they travel through the same signed envelope rather than a
second format.
