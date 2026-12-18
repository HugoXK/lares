"""Signed, redacted turn bundles (#56).

Copy a stored turn into a reviewer-checkable directory: an allowlisted payload,
a manifest with the byte hash and counts, and a detached HMAC-SHA256 over the
canonical manifest. It is built from stored (already canary-redacted) text.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple

from .decision import canonical_json

BUNDLE_VERSION = 1
TURN_FILE = "turn.json"
MANIFEST_FILE = "manifest.json"
SIGNATURE_FILE = "manifest.sig"
SIGNATURE_ALGORITHM = "hmac-sha256"
KEY_ENV = "LARES_BUNDLE_SIGNING_KEY"
MIN_KEY_BYTES = 16
MAX_MESSAGES = 64
MAX_TEXT = 4000
MAX_RETRIEVAL = 128

# A future field has to be added deliberately: an allowlist not checked on read
# is how a user id reaches a shared file.
TURN_FIELDS = (
    "version", "conversation_id", "turn", "character_id", "persona_version",
    "created_at", "redacted", "prompt", "output", "retrieval", "params", "usage",
)
MANIFEST_FIELDS = (
    "version", "created_at", "conversation_id", "turn", "turn_sha256",
    "turn_bytes", "prompt_sha256", "output_sha256", "counts", "redacted",
    "truncated",
)


class BundleError(ValueError):
    """A bundle that cannot be built or does not verify."""


def load_key(explicit: Optional[str] = None) -> bytes:
    material = explicit or os.environ.get(KEY_ENV, "")
    if not material:
        raise BundleError(f"no bundle key: set {KEY_ENV}")
    try:
        key = bytes.fromhex(material)
    except ValueError:
        text = material.strip()
        if text and all(char in "0123456789abcdefABCDEF" for char in text):
            raise BundleError(
                "the bundle key is hex but does not decode; check for a mangled "
                "or truncated hex string"
            ) from None
        key = material.encode("utf-8")
    if len(key) < MIN_KEY_BYTES:
        raise BundleError(
            f"the bundle key is {len(key)} bytes; {MIN_KEY_BYTES} is the floor"
        )
    return key


def _clip(text: str) -> Tuple[str, bool]:
    return (text, False) if len(text) <= MAX_TEXT else (text[:MAX_TEXT], True)


def _counts(payload: Mapping[str, Any]) -> Dict[str, int]:
    return {
        "messages": len(payload["prompt"]),
        "prompt_chars": sum(len(item["content"]) for item in payload["prompt"]),
        "output_chars": len(payload["output"]),
        "retrieval": len(payload["retrieval"]),
    }


def build_bundle(
    record: Mapping[str, Any]
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    try:
        raw = json.loads(record.get("prompt_text") or "[]")
    except (TypeError, ValueError):
        raw = []
    raw = [item for item in raw if isinstance(item, dict)] if isinstance(raw, list) else []
    cut = len(raw) > MAX_MESSAGES
    if cut:
        # Keep the instructions and the final turn: a support reader needs both
        # ends, and the marker says the middle is absent.
        raw = raw[: MAX_MESSAGES // 2] + raw[-(MAX_MESSAGES // 2) :]
    messages = []
    for item in raw:
        content, clipped = _clip(str(item.get("content") or ""))
        cut = cut or clipped
        messages.append({"role": str(item.get("role") or ""), "content": content})
    output, output_cut = _clip(str(record.get("output_text") or ""))
    source = record.get("retrieval") or []
    payload = {
        "version": BUNDLE_VERSION,
        "conversation_id": str(record.get("conversation_id") or ""),
        "turn": int(record.get("turn") or 0),
        "character_id": str(record.get("character_id") or ""),
        "persona_version": record.get("persona_version"),
        "created_at": record.get("created_at"),
        "redacted": bool(record.get("redacted")),
        "prompt": messages,
        "output": output,
        "retrieval": [
            str(item.get("memory_id"))
            for item in source
            if isinstance(item, dict) and item.get("memory_id")
        ][:MAX_RETRIEVAL],
        "params": dict(record.get("params") or {}),
        "usage": dict(record.get("usage") or {}),
    }
    truncated = {
        "messages": cut,
        "output": output_cut,
        "retrieval": len(source) > MAX_RETRIEVAL,
    }
    turn_bytes = (
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")
    manifest = {
        "version": BUNDLE_VERSION,
        "created_at": time.time(),
        "conversation_id": payload["conversation_id"],
        "turn": payload["turn"],
        "turn_sha256": hashlib.sha256(turn_bytes).hexdigest(),
        "turn_bytes": len(turn_bytes),
        "prompt_sha256": str(record.get("prompt_hash") or ""),
        "output_sha256": str(record.get("output_hash") or ""),
        "counts": _counts(payload),
        "redacted": payload["redacted"],
        "truncated": truncated,
    }
    return payload, manifest


def signature_for(manifest: Mapping[str, Any], key: bytes) -> str:
    data = canonical_json(dict(manifest)).encode("utf-8")
    return f"{SIGNATURE_ALGORITHM}:{hmac.new(key, data, hashlib.sha256).hexdigest()}"


def _read(directory: str, name: str) -> bytes:
    try:
        return (Path(directory) / name).read_bytes()
    except OSError as error:
        raise BundleError(f"cannot read {name}: {error}") from error


def verify_bundle(directory: str, *, key: Optional[bytes] = None) -> Dict[str, Any]:
    """Check the signature, payload hash, counts and allowlist; raise on drift."""

    key = key if key is not None else load_key()
    turn_bytes = _read(directory, TURN_FILE)
    try:
        manifest = json.loads(_read(directory, MANIFEST_FILE).decode("utf-8"))
        payload = json.loads(turn_bytes.decode("utf-8"))
        actual = _read(directory, SIGNATURE_FILE).decode("utf-8", "replace").strip()
    except (UnicodeDecodeError, ValueError) as error:
        raise BundleError(f"bundle JSON is malformed: {error}") from error
    if not isinstance(manifest, dict) or not isinstance(payload, dict):
        raise BundleError("bundle files must contain JSON objects")
    if set(manifest) != set(MANIFEST_FIELDS) or set(payload) != set(TURN_FIELDS):
        raise BundleError("bundle fields differ from the allowlist")
    if manifest["version"] != BUNDLE_VERSION or payload["version"] != BUNDLE_VERSION:
        raise BundleError(f"bundle version must be {BUNDLE_VERSION}")
    if not hmac.compare_digest(
        signature_for(manifest, key).encode("utf-8"), actual.encode("utf-8", "replace")
    ):
        raise BundleError("the manifest signature does not match this key")
    if (
        hashlib.sha256(turn_bytes).hexdigest() != manifest["turn_sha256"]
        or len(turn_bytes) != manifest["turn_bytes"]
    ):
        raise BundleError("the payload does not match the signed hash")
    for field in ("conversation_id", "turn", "redacted"):
        if manifest[field] != payload[field]:
            raise BundleError(f"manifest and payload disagree on {field}")
    if not isinstance(manifest["counts"], dict) or not isinstance(
        manifest["truncated"], dict
    ):
        raise BundleError("manifest counts and truncated must be objects")
    if not isinstance(payload["prompt"], list) or not all(
        isinstance(item, dict) and isinstance(item.get("role"), str)
        and isinstance(item.get("content"), str) for item in payload["prompt"]
    ):
        raise BundleError("prompt must be a list of typed messages")
    if not isinstance(payload["output"], str) or not isinstance(
        payload["retrieval"], list
    ) or not all(isinstance(item, str) for item in payload["retrieval"]):
        raise BundleError("output must be text and retrieval must be a list of ids")
    for name, value in _counts(payload).items():
        if manifest["counts"].get(name) != value:
            raise BundleError(f"manifest count {name} does not match the payload")
    return {"manifest": manifest, "payload": payload}


def _clear(directory: Path) -> None:
    """Empty ``--force``'s target, without following anything out of it."""

    for child in directory.iterdir():
        try:
            if child.is_symlink() or not child.is_dir():
                child.unlink()
            else:
                shutil.rmtree(child)
        except OSError as error:
            raise BundleError(f"cannot clear {child}: {error}") from error


def _write_file(path: Path, data: bytes) -> None:
    """Write a bundle file without writing through a pre-existing symlink."""

    try:
        path.unlink()
    except FileNotFoundError:
        pass
    except OSError as error:
        raise BundleError(f"cannot replace {path}: {error}") from error
    try:
        with open(path, "xb") as handle:
            handle.write(data)
    except OSError as error:
        raise BundleError(f"cannot write {path}: {error}") from error


def write_bundle(
    record: Mapping[str, Any], directory: str, *, key: bytes, force: bool = False
) -> Dict[str, Any]:
    """Write the three files, then read them back through ``verify_bundle``."""

    target = Path(directory)
    if target.exists() and not target.is_dir():
        raise BundleError(f"{target} is not a directory")
    if target.exists() and any(target.iterdir()):
        if not force:
            raise BundleError(f"{target} is not empty; pass --force to replace it")
        _clear(target)
    target.mkdir(parents=True, exist_ok=True)
    payload, manifest = build_bundle(record)
    turn_bytes = (
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")
    _write_file(target / TURN_FILE, turn_bytes)
    _write_file(target / MANIFEST_FILE, canonical_json(manifest).encode("utf-8"))
    _write_file(target / SIGNATURE_FILE, signature_for(manifest, key).encode("utf-8"))
    return verify_bundle(str(target), key=key)
