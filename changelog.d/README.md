# Changelog fragments

One file per user-visible change, named
`<issue>.<slug>.<added|changed|fixed|removed>.md`, holding a single markdown
bullet written in the voice of `CHANGELOG.md`:

```markdown
- **Short headline (#123)**: what changed, and what it means for an operator.
```

The release folds every fragment into the section of the version that ships it
and deletes the files, so this directory is normally empty and a fragment is
written once, not edited afterwards. Changes that only touch tests, docs, or CI
need no fragment. See [`CONTRIBUTING.md`](../CONTRIBUTING.md#changelog).
