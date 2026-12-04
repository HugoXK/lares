"""Signed evidence bundles (#328).

One bundle pins a claim a reviewer can check without application logs: which
feature, which commit, which config, what the metrics were before and after,
how to replay it, and what is still known to be broken. The signature is a
detached HMAC-SHA256 over the canonical JSON of the payload, using the same
canonicalisation as ``lares/decision.py`` -- so a reader can recompute what was
signed instead of trusting the file.

Only the standard library is used: the repo does not take a dependency on a
signing stack for a 40-line document, and an operator key from the environment
is enough for release evidence (the multi-signer case is out of scope).

    LARES_EVIDENCE_KEY=<hex> lares evidence create --feature P00 \
        --commit "$(git rev-parse HEAD)" --out /tmp/ev
    LARES_EVIDENCE_KEY=<hex> lares evidence verify /tmp/ev

Nothing here touches the network, and no key material is written into the
bundle: ``bundle.sig`` holds the MAC, never the key.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

from .decision import canonical_json
from .errors import LaresError

BUNDLE_VERSION = 1
SIGNATURE_ALGORITHM = "hmac-sha256"
BUNDLE_FILE = "bundle.json"
SIGNATURE_FILE = "bundle.sig"
KEY_ENV = "LARES_EVIDENCE_KEY"
KEY_FILE_ENV = "LARES_EVIDENCE_KEY_FILE"
MIN_KEY_BYTES = 16

# The payload is every field except the signature. Kept as a tuple so a future
# field has to be added here deliberately: a field that is silently excluded
# from the signature would be editable without invalidating the bundle.
PAYLOAD_FIELDS = (
    "version",
    "feature",
    "commit",
    "config_hash",
    "metrics",
    "replay",
    "known_limitations",
    "created_at",
)


class EvidenceError(LaresError):
    """A bundle that cannot be built or does not verify."""

    default_status = 400
    default_code = "evidence_invalid"

    def __init__(self, message: str, *, field: Optional[str] = None) -> None:
        super().__init__(message)
        self.field = field

    def __str__(self) -> str:
        message = super().__str__()
        return f"{self.field}: {message}" if self.field else message


@dataclass(frozen=True)
class EvidenceBundle:
    """The payload of one evidence bundle."""

    feature: str
    commit: str
    config_hash: str
    metrics: Dict[str, Any]
    replay: str
    known_limitations: str
    created_at: str
    version: int = BUNDLE_VERSION

    def payload(self) -> Dict[str, Any]:
        return {
            "version": self.version,
            "feature": self.feature,
            "commit": self.commit,
            "config_hash": self.config_hash,
            "metrics": self.metrics,
            "replay": self.replay,
            "known_limitations": self.known_limitations,
            "created_at": self.created_at,
        }

    def canonical(self) -> str:
        return canonical_json(self.payload())


def now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def config_hash(path: Optional[str]) -> str:
    """Sha256 of the config file's bytes, or "" when no config was given."""

    if not path:
        return ""
    try:
        data = Path(path).read_bytes()
    except OSError as error:
        raise EvidenceError(f"cannot read the config file: {error}", field="config") from error
    return hashlib.sha256(data).hexdigest()


def git_head(directory: Optional[str] = None) -> Optional[str]:
    """The commit of the working tree, or None outside a git checkout."""

    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=directory,
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):  # pragma: no cover - no git
        return None
    commit = result.stdout.strip()
    return commit if result.returncode == 0 and len(commit) == 40 else None


def load_key(explicit: Optional[str] = None) -> bytes:
    """The operator key from an argument, ``LARES_EVIDENCE_KEY``, or a file."""

    material = explicit or os.environ.get(KEY_ENV, "")
    if not material:
        path = os.environ.get(KEY_FILE_ENV, "")
        if path:
            try:
                material = Path(path).read_text(encoding="utf-8").strip()
            except OSError as error:
                raise EvidenceError(
                    f"cannot read {KEY_FILE_ENV}: {error}", field="key"
                ) from error
    if not material:
        raise EvidenceError(
            f"no evidence key: set {KEY_ENV} (hex) or {KEY_FILE_ENV} to a file that holds it",
            field="key",
        )
    try:
        key = bytes.fromhex(material)
    except ValueError:
        # A plain passphrase is accepted too: HMAC takes bytes, and refusing it
        # would only push operators towards keeping the hex key in a file.
        key = material.encode("utf-8")
    # A one-byte key is a typo, not a secret: HMAC accepts any length, so the
    # floor has to live here rather than in the crypto.
    if len(key) < MIN_KEY_BYTES:
        raise EvidenceError(
            f"the evidence key is {len(key)} bytes; {MIN_KEY_BYTES} is the floor",
            field="key",
        )
    return key


def signature_for(payload: Mapping[str, Any], key: bytes) -> str:
    digest = hmac.new(key, canonical_json(payload).encode("utf-8"), hashlib.sha256).hexdigest()
    return f"{SIGNATURE_ALGORITHM}:{digest}"


def build_bundle(
    *,
    feature: str,
    commit: str,
    metrics: Optional[Mapping[str, Any]] = None,
    replay: str = "",
    known_limitations: str = "",
    config: Optional[str] = None,
    created_at: Optional[str] = None,
) -> EvidenceBundle:
    if not feature.strip():
        raise EvidenceError("the feature name is empty", field="feature")
    commit = commit.strip().lower()
    if len(commit) != 40 or any(char not in "0123456789abcdef" for char in commit):
        raise EvidenceError(
            "the commit must be a full 40-hex sha, because a short sha cannot pin a tree",
            field="commit",
        )
    return EvidenceBundle(
        feature=feature.strip(),
        commit=commit,
        config_hash=config_hash(config),
        metrics=dict(metrics or {}),
        replay=replay.strip(),
        known_limitations=known_limitations.strip(),
        created_at=created_at or now(),
    )


def write_bundle(directory: str, bundle: EvidenceBundle, key: bytes) -> Dict[str, str]:
    """Write ``bundle.json`` and ``bundle.sig``; return their paths."""

    target = Path(directory)
    try:
        target.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        raise EvidenceError(f"cannot create the bundle directory: {error}", field="directory") from error
    payload = bundle.payload()
    body = canonical_json(payload) + "\n"
    signature = signature_for(payload, key)
    bundle_path = target / BUNDLE_FILE
    signature_path = target / SIGNATURE_FILE
    try:
        bundle_path.write_text(body, encoding="utf-8")
        signature_path.write_text(signature + "\n", encoding="utf-8")
    except OSError as error:
        raise EvidenceError(f"cannot write the bundle: {error}", field="directory") from error
    return {"bundle": str(bundle_path), "signature": str(signature_path)}


def _read_bundle(directory: str) -> Dict[str, Any]:
    target = Path(directory)
    if not target.exists():
        raise EvidenceError(f"no such evidence directory: {directory}", field="directory")
    if not target.is_dir():
        raise EvidenceError(f"not a directory: {directory}", field="directory")
    path = target / BUNDLE_FILE
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError as error:
        raise EvidenceError(f"cannot read {BUNDLE_FILE}: {error}", field="bundle") from error
    try:
        payload = json.loads(raw)
    except ValueError as error:
        raise EvidenceError(f"{BUNDLE_FILE} is not valid JSON: {error}", field="bundle") from error
    if not isinstance(payload, Mapping):
        raise EvidenceError(f"{BUNDLE_FILE} must hold a JSON object", field="bundle")
    missing = [name for name in PAYLOAD_FIELDS if name not in payload]
    if missing:
        raise EvidenceError(
            "the bundle is missing " + ", ".join(missing), field=missing[0]
        )
    unknown = sorted(set(payload) - set(PAYLOAD_FIELDS))
    if unknown:
        raise EvidenceError(
            "the bundle carries fields that are not signed: " + ", ".join(unknown),
            field=unknown[0],
        )
    if payload["version"] != BUNDLE_VERSION:
        raise EvidenceError(
            f"the bundle is version {payload['version']}, this build reads {BUNDLE_VERSION}",
            field="version",
        )
    if not isinstance(payload["metrics"], Mapping):
        raise EvidenceError("metrics must be an object with before/after", field="metrics")
    return dict(payload)


def _read_signature(directory: str) -> str:
    path = Path(directory) / SIGNATURE_FILE
    try:
        return path.read_text(encoding="utf-8").strip()
    except OSError as error:
        raise EvidenceError(
            f"cannot read {SIGNATURE_FILE}: {error}", field="signature"
        ) from error


def verify_bundle(
    directory: str,
    *,
    key: Optional[bytes] = None,
    commit: Optional[str] = None,
    config: Optional[str] = None,
    signature_only: bool = False,
) -> Dict[str, Any]:
    """Recompute and check a bundle; raise ``EvidenceError`` naming the field.

    The commit binding fails closed: outside a git checkout with no ``--commit``
    there is nothing to compare against, and reporting success would be a gate
    claiming a check it never ran. ``signature_only=True`` is the explicit way
    to say the tree is out of scope.

    The checks run in a fixed order on purpose: the field that disagrees is the
    one worth telling the reader about, and a signature failure caused by an
    edited ``commit`` would otherwise be reported as "signature" when the real
    story is "this bundle was built for a different tree".
    """

    payload = _read_bundle(directory)
    signature = _read_signature(directory)
    # Only the working directory can say which tree this is: the bundle's own
    # directory is arbitrary and may sit inside a different checkout.
    expected = commit or git_head()
    if expected is None and not signature_only:
        raise EvidenceError(
            "no commit to check against: this is not a git checkout, so the "
            "bundle's tree binding cannot be verified. Pass --commit <sha>, or "
            "--signature-only when the tree is genuinely out of scope",
            field="commit",
        )
    if expected:
        expected = expected.strip().lower()
        if payload["commit"] != expected:
            raise EvidenceError(
                f"the bundle was built for {payload['commit']}, but the tree is {expected}",
                field="commit",
            )
    if config:
        actual = config_hash(config)
        if payload["config_hash"] != actual:
            raise EvidenceError(
                f"the bundle pins config {payload['config_hash'] or '(none)'}, "
                f"but {config} hashes to {actual}",
                field="config_hash",
            )
    expected_signature = signature_for(payload, key if key is not None else load_key())
    try:
        matches = hmac.compare_digest(signature, expected_signature)
    except TypeError as error:
        # compare_digest refuses non-ASCII str; a damaged signature file must
        # surface as an evidence failure, not as a traceback out of hmac.
        raise EvidenceError(
            f"the signature is not ASCII text: {error}", field="signature"
        ) from error
    if not matches:
        raise EvidenceError(
            "the signature does not match the payload: the bundle was edited after signing",
            field="signature",
        )
    return payload
