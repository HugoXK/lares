# Releasing Lares

A release is one semver tag. `.github/workflows/release.yml` turns it into
artifacts that can be verified without trusting the build machine, and refuses
to publish a pre-release.

## What a tag produces

| Artifact | Produced by | What it is for |
| --- | --- | --- |
| `dist/lares-<version>.tar.gz`, `dist/lares-<version>-py3-none-any.whl` | `build` | the package PyPI serves |
| `sbom/lares.cdx.json` | `build` | CycloneDX inventory of the runtime environment |
| `ghcr.io/<owner>/lares:<tag>` (`linux/amd64`, `linux/arm64`) | `image` | container, with `provenance: mode=max` and `sbom: true` |
| attestations | `attest` | SLSA provenance for wheel, sdist and the image digest |
| cosign signature | `sign` | keyless signature over the image digest |
| `openapi.json`, `bench-report.json` | `build` | API contract and the CompanionBench report attached to the release |

Both the attestation and the signature live in the registry next to the
image: `attest` and `sign` hold `packages: write`, and `sign` logs in to
`ghcr.io` with the job's `GITHUB_TOKEN` before `cosign sign`, so
`push-to-registry: true` and the keyless signature upload cannot fail on
permissions. Verifying therefore needs only the registry, never a file handed
around out of band.

The `gate` job is the reusable `ci.yml` (`workflow_call:`), so a tag runs the
same tests, lint, coverage, Postgres and container jobs as `main`. Publishing
additionally requires the `stable` job: a tag that does not match
`^v[0-9]+\.[0-9]+\.[0-9]+$` (for example `v0.1.0-rc1`) builds and images but
cannot publish. PyPI uses trusted publishing (OIDC); there is no PyPI password
or API token anywhere in the workflow.

## Dry run locally

```sh
make release-dry-run
```

This lints the workflow and builds the sdist and wheel from the working tree
with setuptools' PEP 517 hooks. It does not tag, push, or touch the network.
`python3 scripts/check_release_workflow.py` on its own is the lint: it fails
when the tag trigger, `id-token: write`, either image platform, the
`publish-pypi -> gate` dependency, the `packages: write` / ghcr login path of
`attest` and `sign`, or the absence of a PyPI secret is lost.
The lint is not a proof — it reads the YAML as text; review still matters.

## Publish

```sh
git tag v0.1.0
git push origin v0.1.0
```

Watch the run, then verify from a clean machine:

```sh
gh attestation verify dist/lares-0.1.0-py3-none-any.whl --repo <owner>/lares
cosign verify ghcr.io/<owner>/lares:v0.1.0 \
  --certificate-identity-regexp 'https://github.com/<owner>/lares/.github/workflows/release.yml@.*' \
  --certificate-oidc-issuer https://token.actions.githubusercontent.com
docker pull ghcr.io/<owner>/lares@<digest>   # pin by digest, not by tag
```

`gh attestation verify` checks the SLSA provenance against the repository and
the workflow that produced it; `cosign verify` checks the keyless signature and
the OIDC identity of the signing workflow. A digest that verifies is the only
thing safe to deploy.

## Rollback

- **Never re-tag.** A tag is immutable; delete and re-push is how releases get
  confused with each other.
- **PyPI**: yank the release (`Manage project -> Releases -> Yank`). The files
  stay downloadable for pinned installs, but new installs no longer resolve to
  it. Publish a new patch version for the fix.
- **Image**: keep the previous digest pinned in deployment; the registry keeps
  both. Do not overwrite a tag that has been verified — point deployments at
  digests.
- **A failed publish mid-run**: re-run the same tag. The `release` and
  `publish-pypi` jobs are idempotent at the version level; PyPI rejects a
  duplicate version, so the retry either finishes the missing artifacts or
  fails clearly instead of shipping a second, different `0.1.0`.
