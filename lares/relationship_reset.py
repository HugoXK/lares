"""Explicit, audited relationship resets (#29)."""

from __future__ import annotations

import math
import time
from typing import Any, Dict, Optional

from .decision import DecisionRecord, record_decision
from .observability import new_request_id
from .repository import RELATIONSHIP_DIMENSIONS, RelationshipAuditError

RELATIONSHIP_RESET_CONFIRMATION = "RESET"
MAX_RESET_REASON_CHARS = 500
MAX_RESET_ACTOR_CHARS = 120


class RelationshipResetError(ValueError):
    """A reset request is unconfirmed, malformed, missing, or unaudited."""

    def __init__(self, message: str, *, status: int = 400,
                 code: str = "bad_request") -> None:
        super().__init__(message)
        self.status = int(status)
        self.code = str(code)


def _text(value: Any, name: str, limit: int) -> str:
    if not isinstance(value, str) or not value.strip():
        raise RelationshipResetError(f"{name} must be a non-empty string")
    clean = value.strip()
    if len(clean) > limit:
        raise RelationshipResetError(f"{name} must be at most {limit} characters")
    return clean


def reset_relationship(
    repository: Any, character_id: str, user_id: str, *,
    confirm: Any, reason: Any, tenant_id: str, actor: Any = "operator",
    policy_version: str = "relationship-reset/1",
    model_version: str = "deterministic-v1",
    now: Optional[float] = None, trace_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Reset one relationship, requiring exact ``confirm == "RESET"``."""

    character = _text(character_id, "character_id", 200)
    user = _text(user_id, "user_id", 200)
    actor_name = _text(actor, "actor", MAX_RESET_ACTOR_CHARS)
    clean_reason = _text(reason, "reason", MAX_RESET_REASON_CHARS)
    if not isinstance(confirm, str) or confirm != RELATIONSHIP_RESET_CONFIRMATION:
        raise RelationshipResetError(
            "reset requires explicit confirmation with the token RESET")
    try:
        stamp = time.time() if now is None else float(now)
    except (TypeError, ValueError):
        raise RelationshipResetError("now must be a finite number")
    if isinstance(now, bool) or not math.isfinite(stamp):
        raise RelationshipResetError("now must be a finite number")
    request_trace = str(trace_id or new_request_id())

    def audit_reset(result: Dict[str, Any]) -> Optional[str]:
        """Append the decision inside the reset transaction; ``None`` rolls it back."""

        scores = {
            f"{dim}_before": float(result["previous"].get(dim) or 0.0)
            for dim in RELATIONSHIP_DIMENSIONS
        }
        scores.update({f"{dim}_after": 0.0 for dim in RELATIONSHIP_DIMENSIONS})
        decision = DecisionRecord.build(
            tenant_id=str(tenant_id or "default"), actor=actor_name,
            action="relationship_reset", subject=character,
            inputs={"character_id": character, "user_id": user,
                    "reason": clean_reason},
            policy_version=str(policy_version or "relationship-reset/1"),
            model_version=str(model_version or "deterministic-v1"),
            scores=scores, outcome="reset",
            trace_id=request_trace, created_at=stamp)
        return record_decision(repository, decision)

    try:
        result = repository.reset_relationship(
            character, user, confirmed=True, actor=actor_name,
            reason=clean_reason, now=stamp, audit=audit_reset)
    except RelationshipAuditError as error:
        raise RelationshipResetError(
            str(error), status=503, code="audit_unavailable") from error
    except ValueError as error:
        raise RelationshipResetError(str(error)) from error
    if result is None:
        raise RelationshipResetError(
            "relationship not found", status=404, code="not_found")
    return {"character_id": character, "user_id": user,
            "previous": result["previous"], "state": result["state"],
            "delta": result["delta"], "event_id": result["event_id"],
            "reason": clean_reason, "actor": actor_name,
            "reset_at": stamp, "decision_id": result["decision_id"]}
