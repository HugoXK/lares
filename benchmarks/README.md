# Pinned CompanionBench release baseline

`pinned-baseline.json` is the regression baseline that `bench gate` compares every
later run against. It is a genuine `bench all --json` envelope, not hand-written.

- Source commit: `4b72424b6299db7c4f0a02f1e140615297840c84` (main, 2026-11-30)
- Generated with: `python3 -m lares bench all --json > benchmarks/pinned-baseline.json`
- Report `content_hash`: `sha256:b2697fb05880d2875a006b5c95fde93e6ee05f0d974e2db32d9f8093575e5114`
- Categories: `adversarial`, `companionbench`, `long-horizon`, `multilingual`

Regenerate only when the suites themselves legitimately change, with

```sh
python3 -m lares bench all --json > benchmarks/pinned-baseline.json
```

and record the new source commit and `content_hash` here. A baseline that omits a
category is rejected by `bench gate` (`baseline lacks category '<name>'; regenerate
the pinned baseline`, exit 1) instead of silently skipping that suite.

`thresholds.json` holds the per-category thresholds consumed by `make bench-gate`;
a threshold below the pinned baseline score is refused (exit `2`,
`ThresholdBelowBaseline`) instead of quietly hiding a regression — see the
release regression gate section of `docs/COMPANIONBENCH.md`. Raising a value is
a data change; it never requires touching gate code.
