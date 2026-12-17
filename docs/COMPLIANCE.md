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
| `age` | age-matrix version, regions, accepted proof levels, required level per region, verification event type |
| `crisis` | crisis policy version, matrix version, regions, severities |
| `tests` | deterministic controls suite result: cases, precision, recall, accuracy, pattern accuracy, undo rate |
| `red_team` | adversarial suite result: cases per category, failed count, failing case ids |
| `incidents` | tabletop escalation result: event types, severity, region, escalation and acknowledgement counts, handoff flag |
| `dsar` | tabletop erasure result: before/after row counts, incidents erased, surviving `dsar.erased` markers |

The policy artifacts are read from the modules the server runs. The four proof
artifacts are produced by running the code: the controls and adversarial suites,
and two in-memory tabletop runs that exercise escalation capture and a
whole-subject erase. Every value is deterministic, so `verify` can re-run it and
compare; a suite that stops passing or a proof that stops erasing fails the
build.

The pack has no user id, message text, verification evidence, or birth date.
The tabletop subject is synthetic, and its rows are counted, never recorded.

## Gate semantics

- `build` collects every known artifact and fails with the artifact name when a
  required one is absent **or a required proof reports `passed: false`**;
  `--require age` narrows only which artifacts must be present, not what the
  pack records: the pack still carries every collected artifact, and `verify`
  still compares all of them, so a later change to an artifact outside
  `--require` fails verification. The pack records the narrower required list.
- `verify` checks four things in order: the fields are exactly the signed set,
  the pack's commit is the tree's commit, the HMAC matches, and every artifact
  the pack recorded — policy and proof alike — is byte-for-byte what the tree
  still says. Artifacts the pack did not record are not checked, and an artifact
  is re-collected only when it is still a known artifact. Re-running a build
  after a matrix bump, a suite regression, or an erase regression therefore
  invalidates an old pack.
- The signature uses the same canonical JSON and key as `lares evidence`
  (`LARES_EVIDENCE_KEY` or `LARES_EVIDENCE_KEY_FILE`), so an operator already
  equipped for release bundles needs no second secret.

## What it is not

The pack proves which policy and proof runs shipped; it is not legal advice, a
certification, or a statement about a deployment's runtime behaviour. Incident
counts are the tabletop's counts, not production traffic; production crisis
escalations remain in the event log and are erased with the subject.
