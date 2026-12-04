"""Release blockers that fire before a tag produces any artifact.

The first `v0.1.0` run died twice: GHCR rejects an uppercase owner in the
repository name, and the SBOM step wrote into a directory that did not exist.
These are textual invariants because both failures happen before any Python
code under test can be imported.
"""
from pathlib import Path

WORKFLOW = Path(__file__).resolve().parents[1] / ".github/workflows/release.yml"


def test_ghcr_repository_name_is_lowercased() -> None:
    text = WORKFLOW.read_text(encoding="utf-8")
    # GHCR rejects an uppercase owner; the image tag, attestation subject and
    # signature must all name the same computed repository.
    assert "ghcr.io/${{ github.repository }}" not in text
    assert "ghcr.io/${GITHUB_REPOSITORY,,}" in text
    assert "tags: ${{ steps.meta.outputs.name }}:${{ env.VERSION }}" in text
    assert "subject-name: ${{ steps.meta.outputs.name }}" in text


def test_sbom_directory_exists_before_cyclonedx_writes_it() -> None:
    text = WORKFLOW.read_text(encoding="utf-8")
    index = text.index("cyclonedx-py environment")
    assert "mkdir -p sbom" in text[:index]


def test_a_dispatch_may_retry_a_tag_not_name_one() -> None:
    text = WORKFLOW.read_text(encoding="utf-8")
    # `VERSION` still names the image; it must not decide stability, and the
    # input is accepted only when it is the ref's own name.
    assert "VERSION: ${{ inputs.version || github.ref_name }}" in text
    assert 'gh release create "${GITHUB_REF_NAME}" --verify-tag' in text
    assert (
        'if [[ "${GITHUB_REF_TYPE}" == "tag" && '
        '"${GITHUB_REF}" =~ ^refs/tags/v[0-9]+\\.[0-9]+\\.[0-9]+$ ]]'
    ) in text
    assert '"${REQUESTED_VERSION}" != "${GITHUB_REF_NAME}"' in text
    assert 'if [[ "${VERSION}" =~ ^v[0-9]+\\.[0-9]+\\.[0-9]+$ ]]' not in text

def test_image_attestation_logs_in_before_pushing_to_the_registry() -> None:
    text = WORKFLOW.read_text(encoding="utf-8")
    job = text.index("  attest:")
    attest = text.index("Attest the image digest")
    login = text.index("Log in to GHCR", job)
    assert job < login < attest
    assert "docker login ghcr.io" in text[login:attest]
    assert "push-to-registry: true" in text[attest:]
