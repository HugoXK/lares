"""Age assurance: provider port, adult gate, and the versioned regional matrix.

Evidence is handled in memory only. One ``age_verification`` event stores
``{user_id, result, method, evidence_sha256, verified_at, expires_at, min_age,
matrix_version}``; the ``user_id`` is the one identifier, matched by
``list_events(owner_id=...)`` and the DSAR hard delete. No evidence, birth date,
document, or name is stored.
"""

from __future__ import annotations

import hashlib
import json
import math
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
    def verify(
        self,
        user: Mapping[str, Any],
        evidence: Optional[bytes] = None,
        *,
        min_age: int = 18,
    ) -> Mapping[str, Any]:
        ...


def _coerce_expiry(value: Any) -> Optional[float]:
    """A usable timestamp, else ``None``: a provider cannot crash or fake a gate."""

    if value is None or isinstance(value, bool):
        return None
    try:
        stamp = float(value)
    except (TypeError, ValueError):
        return None
    return stamp if math.isfinite(stamp) else None


def _coerce_min_age(value: Any) -> Optional[int]:
    """The age a proof was checked against, else ``None``: never guess a threshold."""

    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value >= 0 else None
    if isinstance(value, str) and value.strip().isdigit():
        return int(value.strip())
    return None


@dataclass(frozen=True)
class AgeVerification:
    result: str = RESULT_UNKNOWN
    method: str = "none"
    expires_at: Optional[float] = None
    min_age: Optional[int] = None

    def __post_init__(self) -> None:
        """Normalise at construction: an in-process instance is not a bypass.

        ``from_mapping`` returns an instance unchanged when it is given one, so
        the fail-closed coercion has to live on the type itself. Otherwise a
        caller can build ``AgeVerification(expires_at=float("nan"))`` and hand
        the gate a "verified" adult with no usable expiry (or a string like
        ``"never"`` that raises on comparison).
        """

        result = self.result if self.result in (RESULT_ADULT, RESULT_MINOR, RESULT_UNKNOWN) else RESULT_UNKNOWN
        object.__setattr__(self, "result", result)
        object.__setattr__(self, "method", str(self.method or "none"))
        object.__setattr__(self, "expires_at", _coerce_expiry(self.expires_at))
        object.__setattr__(self, "min_age", _coerce_min_age(self.min_age))

    @classmethod
    def from_mapping(cls, raw: Optional[Mapping[str, Any]]) -> "AgeVerification":
        if isinstance(raw, cls):
            return raw
        fields = raw if isinstance(raw, Mapping) else {}
        result = fields.get("result")
        if result not in (RESULT_ADULT, RESULT_MINOR, RESULT_UNKNOWN):
            result = RESULT_UNKNOWN
        return cls(
            result=result,
            method=str(fields.get("method") or "none"),
            expires_at=_coerce_expiry(fields.get("expires_at")),
            min_age=_coerce_min_age(fields.get("min_age")),
        )


class NullProvider:
    """Offline default: no vendor is contracted, so nothing is verified."""

    def verify(
        self,
        user: Mapping[str, Any],
        evidence: Optional[bytes] = None,
        *,
        min_age: int = 18,
    ) -> Dict[str, Any]:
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
    min_age_verified: Optional[int]
    region: str
    resolved_region: str
    matrix_version: int
    expires_at: Optional[float]


def hash_evidence(evidence: Optional[bytes]) -> Optional[str]:
    if evidence is None:
        return None
    if not isinstance(evidence, (bytes, bytearray, memoryview)):
        raise TypeError("evidence must be bytes, bytearray, or memoryview")
    return hashlib.sha256(bytes(evidence)).hexdigest()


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
        row = {"min_age": min_age, "required_level": level}
        if name in cleaned:
            # "us" and "US" are the same market: only an exact duplicate is fine.
            if cleaned[name] != row:
                raise ValueError(f"age matrix {name} is defined twice with different rows")
            continue
        cleaned[name] = row
    return {"version": version, "regions": cleaned}


def load_matrix(path: Optional[str] = None) -> Dict[str, Any]:
    target = Path(path) if path is not None else MATRIX_PATH
    try:
        return _clean_matrix(json.loads(target.read_text(encoding="utf-8")))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read age matrix {target}: {error}") from error


def _strictest(regions: Mapping[str, Mapping[str, Any]]) -> Dict[str, Any]:
    """Compose the strictest row: the maximum of each component, never one market.

    Taking a whole row from one market, or the lexically largest one, can drop a
    stricter level or a higher minimum age that another row carries.
    """

    level = max(regions.values(), key=lambda row: _LEVEL_INDEX[row["required_level"]])
    return {
        "min_age": max(row["min_age"] for row in regions.values()),
        "required_level": level["required_level"],
    }


def resolve_region(matrix: Any, region: Optional[str]) -> Tuple[str, Dict[str, Any]]:
    regions = _clean_matrix(matrix)["regions"]
    name = str(region or "").strip().upper()
    if name in regions:
        return name, dict(regions[name])
    return name, _strictest(regions)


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
        if current.min_age is None or current.min_age < entry["min_age"]:
            reason = "threshold_unverified"
        elif current.expires_at is None:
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
        min_age_verified=current.min_age,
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
    min_age: Optional[int] = None,
    matrix_version: Optional[int] = None,
) -> Dict[str, Any]:
    """Append the data-minimised record; the evidence never reaches storage."""

    current = AgeVerification.from_mapping(verification)
    stamp = time.time() if now is None else float(now)
    threshold = current.min_age if min_age is None else _coerce_min_age(min_age)
    version = load_matrix()["version"] if matrix_version is None else int(matrix_version)
    payload = {
        "user_id": str(user_id),
        "result": current.result,
        "method": current.method,
        "evidence_sha256": hash_evidence(evidence),
        "verified_at": stamp,
        "expires_at": current.expires_at,
        "min_age": threshold,
        "matrix_version": version,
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
            return AgeVerification.from_mapping(payload)
    return None
