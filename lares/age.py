"""Age assurance: provider port, adult gate, and the versioned regional matrix.

Evidence is handled in memory only. One ``age_verification`` event stores
``{user_id, result, method, evidence_sha256, verified_at, expires_at}``; the
``user_id`` is the one identifier, matched by ``list_events(owner_id=...)`` and
the DSAR hard delete. No evidence, birth date, document, or name is stored.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Protocol, Tuple

from .safety import Policy

EVENT_TYPE = "age_verification"
RESULT_ADULT = "verified_adult"
RESULT_MINOR = "verified_minor"
RESULT_UNKNOWN = "unknown"
LEVELS = ("none", "self_declared", "document", "vendor")
_LEVEL_INDEX = {level: index for index, level in enumerate(LEVELS)}
MATRIX_PATH = Path(__file__).with_name("policies") / "age_matrix.json"


class AgeAssurance(Protocol):
    def verify(self, user: Mapping[str, Any], evidence: Optional[bytes] = None) -> Mapping[str, Any]:
        ...


@dataclass(frozen=True)
class AgeVerification:
    result: str = RESULT_UNKNOWN
    method: str = "none"
    expires_at: Optional[float] = None

    @classmethod
    def from_mapping(cls, raw: Optional[Mapping[str, Any]]) -> "AgeVerification":
        if isinstance(raw, cls):
            return raw
        result, expires_at = (raw or {}).get("result"), (raw or {}).get("expires_at")
        if result not in (RESULT_ADULT, RESULT_MINOR, RESULT_UNKNOWN):
            result = RESULT_UNKNOWN
        return cls(
            result=result,
            method=str((raw or {}).get("method") or "none"),
            expires_at=None if expires_at is None else float(expires_at),
        )


class NullProvider:
    """Offline default: no vendor is contracted, so nothing is verified."""

    def verify(self, user: Mapping[str, Any], evidence: Optional[bytes] = None) -> Dict[str, Any]:
        return {"result": RESULT_UNKNOWN, "method": "none", "expires_at": None}


@dataclass(frozen=True)
class AgeDecision:
    result: str
    adult: bool
    teen: bool
    reason: str
    min_age: int
    required_level: str
    method: str
    region: str
    resolved_region: str
    matrix_version: int
    expires_at: Optional[float]


def hash_evidence(evidence: Optional[bytes]) -> Optional[str]:
    if evidence is None:
        return None
    raw = evidence.encode("utf-8") if isinstance(evidence, str) else bytes(evidence)
    return hashlib.sha256(raw).hexdigest()


def _clean_matrix(raw: Any) -> Dict[str, Any]:
    if not isinstance(raw, Mapping):
        raise ValueError("age matrix must be an object")
    version = raw.get("version")
    if isinstance(version, bool) or not isinstance(version, int) or version < 1:
        raise ValueError("age matrix version must be a positive integer")
    regions = raw.get("regions")
    if not isinstance(regions, Mapping) or not regions:
        raise ValueError("age matrix needs at least one region")
    cleaned: Dict[str, Any] = {}
    for key, entry in regions.items():
        name = str(key).strip().upper()
        if not name or not isinstance(entry, Mapping):
            raise ValueError("age matrix region must be an object")
        min_age, level = entry.get("min_age"), entry.get("required_level")
        bad_age = isinstance(min_age, bool) or not isinstance(min_age, int) or min_age < 0
        if bad_age or level not in LEVELS:
            raise ValueError(f"age matrix {name} has an invalid min_age or level")
        cleaned[name] = {"min_age": min_age, "required_level": level}
    return {"version": version, "regions": cleaned}


def load_matrix(path: Optional[str] = None) -> Dict[str, Any]:
    target = Path(path) if path is not None else MATRIX_PATH
    try:
        return _clean_matrix(json.loads(target.read_text(encoding="utf-8")))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read age matrix {target}: {error}") from error


def _strictest(regions):
    best = None
    for name in sorted(regions):
        entry = dict(regions[name])
        rank = (entry["min_age"], _LEVEL_INDEX[entry["required_level"]])
        if best is None or rank > best[0]:
            best = (rank, name, entry)
    return best[1], best[2]


def resolve_region(matrix: Any, region: Optional[str]) -> Tuple[str, Dict[str, Any]]:
    regions = _clean_matrix(matrix)["regions"]
    name = str(region or "").strip().upper()
    if name in regions:
        return name, dict(regions[name])
    return _strictest(regions)


def decide(
    verification: Optional[Mapping[str, Any]],
    *,
    now: Optional[float] = None,
    region: Optional[str] = None,
    matrix: Optional[Mapping[str, Any]] = None,
) -> AgeDecision:
    """Decide whether adult features may open; anything but an unexpired adult fails closed."""

    stamp = time.time() if now is None else float(now)
    cleaned = _clean_matrix(matrix if matrix is not None else load_matrix())
    key, entry = resolve_region(cleaned, region)
    current = AgeVerification.from_mapping(verification)
    adult, reason = False, "unknown"
    if current.result == RESULT_MINOR:
        reason = "minor"
    elif current.result == RESULT_ADULT:
        if current.expires_at is None:
            reason = "missing_expiry"
        elif current.expires_at <= stamp:
            reason = "expired"
        elif _LEVEL_INDEX.get(str(current.method).strip().lower(), -1) < _LEVEL_INDEX[
            entry["required_level"]
        ]:
            reason = "level_insufficient"
        else:
            adult, reason = True, "verified"
    return AgeDecision(
        result=current.result,
        adult=adult,
        teen=not adult,
        reason=reason,
        min_age=entry["min_age"],
        required_level=entry["required_level"],
        method=current.method,
        region=str(region or "").strip().upper(),
        resolved_region=key,
        matrix_version=cleaned["version"],
        expires_at=current.expires_at,
    )


def policy_for(decision: AgeDecision) -> Policy:
    return Policy(min_age=decision.min_age, teen=decision.teen, region=decision.resolved_region)


def record_verification(
    repo: Any,
    user_id: str,
    verification: Mapping[str, Any],
    *,
    evidence: Optional[bytes] = None,
    now: Optional[float] = None,
) -> Dict[str, Any]:
    """Append the data-minimised record; the evidence never reaches storage."""

    current = AgeVerification.from_mapping(verification)
    stamp = time.time() if now is None else float(now)
    payload = {
        "user_id": str(user_id),
        "result": current.result,
        "method": current.method,
        "evidence_sha256": hash_evidence(evidence),
        "verified_at": stamp,
        "expires_at": current.expires_at,
    }
    repo.append_event(
        {"type": EVENT_TYPE, "payload": payload, "session_id": None, "created_at": stamp}
    )
    return payload


def latest_verification(repo: Any, user_id: str, *, limit: int = 100) -> Optional[AgeVerification]:
    """Read the newest event for one user; every adapter lists newest first."""
    uid = str(user_id)
    for event in repo.list_events(owner_id=uid, limit=limit):
        payload = event.get("payload") or {}
        if event.get("type") == EVENT_TYPE and str(payload.get("user_id")) == uid:
            return AgeVerification(
                result=payload.get("result", RESULT_UNKNOWN),
                method=str(payload.get("method") or "none"),
                expires_at=payload.get("expires_at"),
            )
    return None
