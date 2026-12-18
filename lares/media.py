"""Media quarantine, review states, and the scanner port (#46, P43).

Media is unsafe until a scanner says otherwise. The port is narrow --
``scan(asset_bytes, mime) -> mapping`` -- and every failure (no scanner, an
exception, a malformed payload, an unknown decision) collapses to ``unknown``,
which quarantines; only ``approved`` serves bytes. The policy is a value object
so limits are testable and an upload is refused before any bytes are stored.
"""

from __future__ import annotations

import hashlib
import math
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Protocol, Tuple, runtime_checkable

QUARANTINED = "quarantined"
APPROVED = "approved"
REJECTED = "rejected"
UNKNOWN = "unknown"

#: Scanner decisions the pipeline accepts. Anything else is ``unknown``, which
#: quarantines; it is never silently promoted to ``approved``.
DECISIONS = (APPROVED, REJECTED, UNKNOWN)
REVIEW_DECISIONS = (APPROVED, REJECTED)
REVIEW_QUEUES = ("media",)

DEFAULT_MIMES = (
    "image/jpeg",
    "image/png",
    "image/webp",
    "image/gif",
    "audio/mpeg",
    "audio/ogg",
    "audio/wav",
    "audio/webm",
)
DEFAULT_MAX_BYTES = 25 * 1024 * 1024
DEFAULT_RETENTION_DAYS = 30


class MediaRefused(ValueError):
    """An upload or transition the media policy will not perform."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class MediaPolicy:
    """The deployment's upload and retention rules."""

    allowed_mimes: Tuple[str, ...] = DEFAULT_MIMES
    max_bytes: int = DEFAULT_MAX_BYTES
    retention_days: int = DEFAULT_RETENTION_DAYS

    def __post_init__(self) -> None:
        if not self.allowed_mimes:
            raise MediaRefused("invalid_policy", "at least one MIME type is required")
        if self.max_bytes <= 0:
            raise MediaRefused("invalid_policy", "max_bytes must be positive")
        if self.retention_days <= 0:
            raise MediaRefused("invalid_policy", "retention_days must be positive")

    @classmethod
    def from_env(cls, env: Optional[Mapping[str, str]] = None) -> "MediaPolicy":
        source = os.environ if env is None else env
        mimes = source.get("LARES_MEDIA_MIME_TYPES")
        try:
            max_bytes = int(source.get("LARES_MEDIA_MAX_BYTES") or DEFAULT_MAX_BYTES)
            days = int(
                source.get("LARES_MEDIA_RETENTION_DAYS") or DEFAULT_RETENTION_DAYS
            )
        except ValueError as error:
            raise MediaRefused("invalid_policy", f"media policy is not a number: {error}")
        return cls(
            allowed_mimes=tuple(
                item.strip().lower()
                for item in (mimes.split(",") if mimes else DEFAULT_MIMES)
                if item.strip()
            ),
            max_bytes=max_bytes,
            retention_days=days,
        )

    def check_upload(self, mime: str, size: int) -> str:
        """Return the normalized MIME, or refuse before any bytes are stored."""

        normalized = str(mime or "").strip().lower()
        if not normalized:
            raise MediaRefused("unsupported_mime", "a MIME type is required")
        if normalized not in self.allowed_mimes:
            raise MediaRefused(
                "unsupported_mime", f"media type {normalized!r} is not accepted"
            )
        if size <= 0:
            raise MediaRefused("empty_asset", "the asset has no bytes")
        if size > self.max_bytes:
            raise MediaRefused(
                "too_large", f"asset is {size} bytes; the limit is {self.max_bytes}"
            )
        return normalized


@dataclass(frozen=True)
class ScanOutcome:
    """A normalized scan decision with its evidence."""

    decision: str
    labels: Tuple[str, ...] = ()
    scores: Mapping[str, float] = field(default_factory=dict)
    reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "decision": self.decision,
            "labels": list(self.labels),
            "scores": dict(self.scores),
            "reason": self.reason,
        }


@runtime_checkable
class MediaScanner(Protocol):
    """The provider port. Implementations may raise; the pipeline quarantines."""

    def scan(self, asset_bytes: bytes, mime: str) -> Mapping[str, Any]: ...


class DenyUnknownScanner:
    """The only adapter shipped here: it never approves anything.

    Real image and audio classifiers arrive later. Until then every upload is
    quarantined for a human, which is the safe direction for an outage.
    """

    name = "deny-unknown"

    def scan(self, asset_bytes: bytes, mime: str) -> Mapping[str, Any]:
        return {
            "decision": UNKNOWN,
            "labels": [],
            "scores": {},
            "reason": "no scanner is configured; a human must review this asset",
        }


def _finite(value: Any) -> Optional[float]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def normalize_scan(raw: Any, *, reason: str = "") -> ScanOutcome:
    """Reduce a provider payload to the three decisions the pipeline trusts.

    An unreadable payload, an unknown decision string, a non-finite score, or
    an unexpected label type is not an error to raise: it is ``unknown``, and
    the asset stays quarantined.
    """

    if not isinstance(raw, Mapping):
        return ScanOutcome(UNKNOWN, reason=reason or "scanner returned no mapping")
    decision = str(raw.get("decision") or UNKNOWN).strip().lower()
    if decision not in (APPROVED, REJECTED):
        decision = UNKNOWN
    labels: List[str] = []
    raw_labels = raw.get("labels")
    if isinstance(raw_labels, (list, tuple)):
        labels = [str(item).strip()[:128] for item in raw_labels if str(item).strip()]
    scores: Dict[str, float] = {}
    raw_scores = raw.get("scores")
    if isinstance(raw_scores, Mapping):
        for key, value in raw_scores.items():
            number = _finite(value)
            if number is not None:
                scores[str(key)[:64]] = number
    detail = raw.get("reason") or raw.get("decision_reason") or reason
    return ScanOutcome(
        decision=decision,
        labels=tuple(labels[:50]),
        scores=scores,
        reason=str(detail or "")[:500],
    )


def scan_asset(
    scanner: Optional[MediaScanner], asset_bytes: bytes, mime: str
) -> ScanOutcome:
    """Run one scan, converting every failure into quarantine."""

    if not asset_bytes:
        return ScanOutcome(UNKNOWN, reason="the asset has no bytes")
    if scanner is None:
        return normalize_scan(DenyUnknownScanner().scan(asset_bytes, mime))
    try:
        raw = scanner.scan(bytes(asset_bytes), str(mime))
    except Exception as error:  # noqa: BLE001 - a provider failure must quarantine
        return ScanOutcome(
            UNKNOWN,
            reason=f"scanner failed with {type(error).__name__}",
        )
    return normalize_scan(raw)


def content_digest(asset_bytes: bytes) -> str:
    """The dedupe and integrity key; the store keeps at most one copy."""

    return hashlib.sha256(bytes(asset_bytes)).hexdigest()


def state_after_scan(outcome: ScanOutcome) -> str:
    if outcome.decision == APPROVED:
        return APPROVED
    if outcome.decision == REJECTED:
        return REJECTED
    return QUARANTINED


def can_serve(state: str) -> bool:
    """Only an explicit approval serves bytes; quarantine and rejection do not."""

    return state == APPROVED


def state_after_review(current: str, decision: str, *, queue: str = "media") -> str:
    """Apply a reviewer's approve/reject to a quarantined or rejected asset.

    A review is a **human override** of the scanner verdict, not a refinement of
    it: an asset the scanner quarantined may be approved, and a rejected asset
    may be reviewed again. The scanner's ``scan_labels`` stay on the row as the
    evidence of what was overridden; the reviewer's note becomes the asset's
    ``decision_reason`` and the append-only ``media_reviews`` row records who
    decided and with which ``decision_id``.
    """

    if queue not in REVIEW_QUEUES:
        raise MediaRefused("unknown_queue", f"review queue {queue!r} is not known")
    normalized = str(decision or "").strip().lower()
    if normalized not in REVIEW_DECISIONS:
        raise MediaRefused(
            "invalid_review", "a review decision must be approved or rejected"
        )
    if current not in (QUARANTINED, REJECTED):
        raise MediaRefused(
            "invalid_state", f"asset in state {current!r} cannot be reviewed"
        )
    return normalized


def retention_deadline(created_at: float, policy: MediaPolicy) -> float:
    return float(created_at) + float(policy.retention_days) * 86400.0
