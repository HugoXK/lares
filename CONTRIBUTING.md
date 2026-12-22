# Contributing to Lares

## Setup

```bash
git clone https://github.com/HugoXK/lares.git
cd lares
python3 -m unittest discover -s tests -v
python3 -m lares bench
```

No third-party packages are needed for the core. `make lint` uses `ruff` when it
is installed.

## Before a pull request

```bash
make ci
```

`make ci` runs lint (when available), all tests, CompanionBench v0 + v1, and the
coverage gate. The `make-ci (py3.12)` GitHub Actions check runs this exact command
as a single job on Python 3.12, while the per-tool jobs (`test`, `lint`,
`coverage`, …) remain the authoritative per-check gates. Before running it, that
job fails if the `lint` or `coverage` recipe contains a `||` fallback
(`scripts/check_make_swallow.py`). The guard is deliberately narrow: it does not
scan targets other than those two, and it does not catch `; true`, `cmd ; true`,
or a `-`-prefixed recipe line (make's ignore-error prefix). Docker:

```bash
make docker
make docker-run
```

## Principles

1. **The core stays dependency-free** unless a dependency is unavoidable and
   justified in the PR.
2. **Every mechanic gets a test.** Memory, persona, proactivity, and safety are
   correctness surfaces, not UI details.
3. **No telemetry, no hidden network calls, no provider lock-in.**
4. **Provenance is mandatory.** Any new model-visible memory must be attributable
   to a turn.
5. **Branch isolation is enforced in code.** Do not rely on prompt instructions.
6. **Small, reviewable changes.** One mechanic per PR.

## Commit messages

Use a short imperative subject and explain the invariant in the body when the
change touches memory, persona, or safety.

## Changelog

Record a user-visible change as one file in `changelog.d/`, named
`<issue>.<slug>.<added|changed|fixed|removed>.md` and holding a single markdown
bullet in the voice of the release record. The release folds every fragment
into the `CHANGELOG.md` section of the version that ships it and empties the
ledger, so a fragment is written once and not edited afterwards. Changes that
only touch tests, docs, or CI need no fragment.

## Definition of done

- Tests cover the new invariant and the suite stays green.
- `make ci` passes, including the coverage gate.
- Public behavior is documented in README and the relevant `docs/` page.
- No secrets, tokens, or private transcripts in code, tests, or logs.
- New storage access goes through `Repository`, not ad-hoc SQL.

## Docs

- Design: [`docs/DESIGN.md`](docs/DESIGN.md)
- Architecture: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)
- API: [`docs/API.md`](docs/API.md)
- Operations: [`docs/OPERATIONS.md`](docs/OPERATIONS.md)
- Memory: [`docs/MEMORY.md`](docs/MEMORY.md)
- Persona: [`docs/PERSONA.md`](docs/PERSONA.md)
- Proactivity: [`docs/PROACTIVITY.md`](docs/PROACTIVITY.md)
- Safety: [`docs/SAFETY.md`](docs/SAFETY.md)
- Benchmark: [`docs/COMPANIONBENCH.md`](docs/COMPANIONBENCH.md)
- Roadmap: [`docs/ROADMAP.md`](docs/ROADMAP.md)

## License

By contributing you agree that your contribution is licensed under Apache-2.0.
