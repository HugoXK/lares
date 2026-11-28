## What changed

<!-- Describe the behavior change, not only the files. -->

## Invariant

<!-- What must remain true? Memory provenance, branch isolation, tenancy, safety,
     streaming semantics, or storage compatibility. -->

## Verification

- [ ] `make ci` passes (lint, 289 tests, CompanionBench v0 + v1, coverage)
- [ ] A regression test covers the changed mechanic
- [ ] `README.md`, `README.zh.md`, and the owning `docs/` page are updated when behavior is public
- [ ] No secrets, tokens, or private transcripts are included

Commands run:

```text
make ci
```

Not run:

```text
```
