"""Signed export of the safety policy the tree actually ships (#628).

A reviewer needs the age matrix and the crisis matrix -- with the versions the
code loaded -- without application logs, user data, or a screenshot. This pack
collects those artifacts, signs the canonical JSON, and ``verify`` re-collects
them: a pack whose matrix moved after signing fails, which makes it a release
gate rather than a claim. Only policy versions and region names are recorded,
never message text, evidence, or a user id.

    LARES_EVIDENCE_KEY=<hex> lares compliance build --out /tmp/pack
    LARES_EVIDENCE_KEY=<hex> lares compliance verify /tmp/pack
"""

from __future__ import annotations

import hmac
import json
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional, Tuple

from .decision import canonical_json
from .errors import LaresError
from .evidence import git_head, load_key, now, signature_for

PACK_VERSION = 1
PACK_FILE = "compliance.json"
SIGNATURE_FILE = "compliance.sig"
#: Artifacts read out of the tree; ``verify`` re-runs these and compares.
POLICY_ARTIFACTS = ("age", "crisis")
KNOWN_ARTIFACTS = POLICY_ARTIFACTS
FIELDS = ("version", "created_at", "commit", "required", "artifacts")


class ArtifactError(LaresError):
    """A pack that cannot be built or no longer matches the tree."""

    default_status = 400
    default_code = "compliance_incomplete"

    def __init__(self, message: str, *, field: Optional[str] = None) -> None:
        super().__init__(message)
        self.field = field

    def __str__(self) -> str:
        message = super().__str__()
        return f"{self.field}: {message}" if self.field else message


def age_artifact() -> Dict[str, Any]:
    from . import age

    matrix = age.load_matrix()
    return {
        "status": "present",
        "matrix_version": matrix["version"],
        "regions": sorted(matrix["regions"]),
        "levels": list(age.LEVELS),
        "event_type": age.EVENT_TYPE,
    }


def crisis_artifact() -> Dict[str, Any]:
    from . import crisis

    matrix = crisis.load_matrix()
    return {
        "status": "present",
        "policy_version": crisis.POLICY_VERSION,
        "matrix_version": matrix["version"],
        "regions": sorted(matrix["regions"]),
        "severities": [crisis.SUPPORT, crisis.IMMINENT],
    }


COLLECTORS: Dict[str, Callable[[], Dict[str, Any]]] = {
    "age": age_artifact,
    "crisis": crisis_artifact,
}


def collect() -> Dict[str, Dict[str, Any]]:
    """Run every collector; a missing module is reported, never guessed."""

    artifacts: Dict[str, Dict[str, Any]] = {}
    for name, collect_one in COLLECTORS.items():
        try:
            artifacts[name] = collect_one()
        except (ImportError, ValueError) as error:
            artifacts[name] = {"status": "absent", "reason": str(error)}
    return artifacts


def assemble(
    artifacts: Mapping[str, Mapping[str, Any]],
    *,
    required: Tuple[str, ...],
    commit: str,
    created_at: Optional[str] = None,
) -> Dict[str, Any]:
    """Validate and order a pack; a required artifact that is absent fails."""

    commit = (commit or "").strip().lower()
    if len(commit) != 40 or any(char not in "0123456789abcdef" for char in commit):
        raise ArtifactError("the commit must be a full 40-hex sha", field="commit")
    names = tuple(dict.fromkeys(required))
    if not names:
        raise ArtifactError("no required artifacts were named", field="required")
    for name in names:
        if name not in KNOWN_ARTIFACTS:
            raise ArtifactError(f"unknown artifact: {name}", field=name)
    unexpected = sorted(set(artifacts) - set(KNOWN_ARTIFACTS))
    if unexpected:
        raise ArtifactError(f"unknown artifacts: {', '.join(unexpected)}", field=unexpected[0])
    cleaned = {name: dict(row) for name, row in artifacts.items()}
    for name, row in cleaned.items():
        if row.get("status") not in {"present", "absent"}:
            raise ArtifactError("status must be present or absent", field=name)
    missing = [name for name in names if cleaned.get(name, {}).get("status") != "present"]
    if missing:
        detail = "; ".join(
            f"{name}: {cleaned.get(name, {}).get('reason', 'not collected')}"
            for name in missing
        )
        raise ArtifactError("missing required artifacts: " + detail, field=missing[0])
    return {
        "version": PACK_VERSION,
        "created_at": created_at or now(),
        "commit": commit,
        "required": list(names),
        "artifacts": cleaned,
    }


def build_pack(
    *,
    required: Optional[Tuple[str, ...]] = None,
    commit: Optional[str] = None,
    created_at: Optional[str] = None,
) -> Dict[str, Any]:
    """Collect the policy artifacts and assemble a pack."""

    return assemble(
        collect(),
        required=required if required is not None else KNOWN_ARTIFACTS,
        # ``commit or ""`` would report a bad sha when the tree is not a
        # checkout; ``verify`` would then blame the wrong thing.
        commit=commit or git_head() or "",
        created_at=created_at,
    )


def write_pack(directory: str, pack: Mapping[str, Any], key: bytes) -> Dict[str, str]:
    target = Path(directory)
    try:
        target.mkdir(parents=True, exist_ok=True)
        (target / PACK_FILE).write_text(canonical_json(dict(pack)) + "\n", encoding="utf-8")
        (target / SIGNATURE_FILE).write_text(signature_for(pack, key) + "\n", encoding="utf-8")
    except OSError as error:
        raise ArtifactError(f"cannot write the pack: {error}", field="directory") from error
    return {"bundle": str(target / PACK_FILE), "signature": str(target / SIGNATURE_FILE)}


def _read(directory: str) -> Dict[str, Any]:
    path = Path(directory) / PACK_FILE
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except OSError as error:
        raise ArtifactError(f"cannot read {PACK_FILE}: {error}", field="directory") from error
    except ValueError as error:
        raise ArtifactError(f"{PACK_FILE} is not valid JSON: {error}", field="pack") from error
    if not isinstance(payload, Mapping):
        raise ArtifactError(f"{PACK_FILE} must hold an object", field="pack")
    missing = [name for name in FIELDS if name not in payload]
    if missing:
        raise ArtifactError("the pack is missing " + ", ".join(missing), field=missing[0])
    unknown = sorted(set(payload) - set(FIELDS))
    if unknown:
        raise ArtifactError(f"unsigned fields: {', '.join(unknown)}", field=unknown[0])
    if payload["version"] != PACK_VERSION:
        raise ArtifactError(
            f"the pack is version {payload['version']}, this build reads {PACK_VERSION}",
            field="version",
        )
    if not isinstance(payload["artifacts"], Mapping) or not isinstance(
        payload["required"], list
    ):
        raise ArtifactError("artifacts must be an object and required a list", field="artifacts")
    for name, row in payload["artifacts"].items():
        if not isinstance(row, Mapping):
            raise ArtifactError(f"{name} must be an object", field=name)
    return dict(payload)


def verify_pack(
    directory: str, *, key: Optional[bytes] = None, commit: Optional[str] = None
) -> Dict[str, Any]:
    """Check the signature, the tree binding, and every code-derived artifact."""

    payload = _read(directory)
    expected = commit or git_head()
    if expected is None:
        raise ArtifactError(
            "no commit to check against: pass --commit <sha> outside a checkout",
            field="commit",
        )
    if payload["commit"] != expected.strip().lower():
        raise ArtifactError(
            f"the pack pins {payload['commit']}, but the tree is {expected}",
            field="commit",
        )
    try:
        stored = (Path(directory) / SIGNATURE_FILE).read_text(encoding="utf-8").strip()
    except OSError as error:
        raise ArtifactError(f"cannot read {SIGNATURE_FILE}: {error}", field="signature") from error
    if not hmac.compare_digest(
        signature_for(payload, key if key is not None else load_key()), stored
    ):
        raise ArtifactError("the signature does not match the payload", field="signature")
    missing = [
        name
        for name in payload["required"]
        if payload["artifacts"].get(name, {}).get("status") != "present"
    ]
    if missing:
        raise ArtifactError("required artifacts are absent: " + ", ".join(missing), field=missing[0])
    current = collect()
    for name in POLICY_ARTIFACTS:
        if name in payload["artifacts"] and payload["artifacts"][name] != current.get(name):
            raise ArtifactError(f"the {name} artifact differs from the tree", field=name)
    return payload
