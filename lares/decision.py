"""Auditable records for consequential decisions.

One :class:`DecisionRecord` describes a single action the engine took: what was
decided (``action``), on what (``subject``), from which inputs
(``inputs_hash``), under which policy and model versions, and what came out
(``outcome``). Records are appended to the existing event journal as
``decision.recorded`` events through ``Repository.append_event``; there is no
separate table, no migration and no ``SCHEMA_VERSION`` change.

Canonicalisation is the same one ``lares/fixtures.py::ChatRequest.canonical``
uses -- ``json.dumps(..., sort_keys=True, separators=(",", ":"))`` over the
input document, hashed with sha256 -- so two callers that hash the same input
agree.

Two identifiers with two meanings, on purpose:

* ``inputs_hash`` answers "were these the same inputs?" and is stable across
  repeated decisions. It is provenance, not a primary key.
* ``decision_id`` identifies this one decision. Two equivalent retrievals share
  an ``inputs_hash`` and get different ``decision_id`` s, because deciding twice
  is two auditable events even when the inputs match.

``decision_id`` here is **not** the value ``lares/grounding.py`` calls
``decision_id``: that one identifies a single grounding evaluation of a reply.
Same word, different scope -- a grounding decision judges text, a decision
record records an action. The read model must not conflate them.

``policy_version`` and ``model_version`` arrive from configuration
(``Config.policy_version`` and ``Config.model_name``); this module holds no
version literals so a policy bump is a one-line change outside it.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, Mapping, Optional

logger = logging.getLogger(__name__)

DECISION_EVENT_TYPE = "decision.recorded"
DECISION_RECORD_VERSION = 1

#: The document keys, in order. Assertions in tests use this tuple, so a new
#: field has to be added here as well as on the dataclass.
DECISION_RECORD_FIELDS = (
    "decision_id",
    "tenant_id",
    "actor",
    "action",
    "subject",
    "inputs_hash",
    "policy_version",
    "model_version",
    "scores",
    "outcome",
    "trace_id",
    "created_at",
    "version",
)

_TEXT_FIELDS = (
    "decision_id",
    "tenant_id",
    "actor",
    "action",
    "subject",
    "inputs_hash",
    "policy_version",
    "model_version",
    "outcome",
    "trace_id",
)

_failures = {"count": 0}


def decision_event_failures() -> int:
    """How many ``decision.recorded`` appends failed since process start.

    Audit must never block the caller, so failures are counted and logged
    instead of raised; this counter is the loud part.
    """

    return int(_failures["count"])


def reset_decision_event_failures() -> None:
    """Forget the failure counter (tests only)."""

    _failures["count"] = 0


def canonical_json(document: Mapping[str, Any]) -> str:
    """The repo-wide canonical form used for content hashes."""

    return json.dumps(document, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def hash_inputs(inputs: Mapping[str, Any]) -> str:
    """sha256 over the canonical form of one decision's inputs."""

    return hashlib.sha256(canonical_json(inputs).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class DecisionRecord:
    """One consequential action, in the shape the audit read model expects."""

    decision_id: str
    tenant_id: str
    actor: str
    action: str
    subject: str
    inputs_hash: str
    policy_version: str
    model_version: str
    scores: Mapping[str, float] = field(default_factory=dict)
    outcome: str = "recorded"
    trace_id: str = ""
    created_at: float = 0.0
    version: int = DECISION_RECORD_VERSION

    @classmethod
    def build(
        cls,
        *,
        tenant_id: str,
        actor: str,
        action: str,
        subject: str,
        inputs: Mapping[str, Any],
        policy_version: str,
        model_version: str,
        scores: Optional[Mapping[str, float]] = None,
        outcome: str = "recorded",
        trace_id: str = "",
        created_at: Optional[float] = None,
        decision_id: Optional[str] = None,
    ) -> "DecisionRecord":
        """Build a validated record, deriving ``inputs_hash`` and the id.

        ``decision_id`` defaults to a fresh identifier rather than a digest of
        the inputs, which is what keeps two identical decisions distinguishable.
        """

        return cls(
            decision_id=decision_id or ("dec_" + uuid.uuid4().hex[:16]),
            tenant_id=str(tenant_id),
            actor=str(actor),
            action=str(action),
            subject=str(subject),
            inputs_hash=hash_inputs(inputs),
            policy_version=str(policy_version),
            model_version=str(model_version),
            scores={str(key): float(value) for key, value in (scores or {}).items()},
            outcome=str(outcome),
            trace_id=str(trace_id or ""),
            created_at=float(time.time() if created_at is None else created_at),
            version=DECISION_RECORD_VERSION,
        ).validated()

    def to_document(self) -> Dict[str, Any]:
        """The 13-key payload stored on the event."""

        return {
            "decision_id": self.decision_id,
            "tenant_id": self.tenant_id,
            "actor": self.actor,
            "action": self.action,
            "subject": self.subject,
            "inputs_hash": self.inputs_hash,
            "policy_version": self.policy_version,
            "model_version": self.model_version,
            "scores": dict(self.scores),
            "outcome": self.outcome,
            "trace_id": self.trace_id,
            "created_at": float(self.created_at),
            "version": int(self.version),
        }

    @classmethod
    def from_document(cls, document: Mapping[str, Any]) -> "DecisionRecord":
        """Rebuild a record from a stored payload, upcasting older versions.

        Unknown fields are dropped and a missing field falls back to its
        dataclass default, so a reader survives a record written by a newer
        writer; the ``version`` is preserved so the caller can tell.
        """

        if not isinstance(document, Mapping):
            raise ValueError("decision document must be a mapping")
        values = {key: document[key] for key in DECISION_RECORD_FIELDS if key in document}
        version = int(values.get("version", DECISION_RECORD_VERSION))
        if version > DECISION_RECORD_VERSION:
            logger.warning(
                "decision record version %s is newer than this build (%s)",
                version,
                DECISION_RECORD_VERSION,
            )
        values["version"] = version
        if "scores" in values and values["scores"] is None:
            values["scores"] = {}
        return cls(**values)

    def validated(self) -> "DecisionRecord":
        """Raise ``ValueError`` if a required field is empty or mistyped."""

        for name in _TEXT_FIELDS:
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"decision record field {name!r} must be a non-empty string")
        if not isinstance(self.scores, Mapping):
            raise ValueError("decision record field 'scores' must be a mapping")
        for key, value in self.scores.items():
            if not isinstance(key, str):
                raise ValueError("decision record 'scores' keys must be strings")
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                raise ValueError("decision record 'scores' values must be numbers")
        if not isinstance(self.created_at, (int, float)) or isinstance(self.created_at, bool):
            raise ValueError("decision record field 'created_at' must be a number")
        if not isinstance(self.version, int) or isinstance(self.version, bool):
            raise ValueError("decision record field 'version' must be an int")
        if self.version < 1:
            raise ValueError("decision record field 'version' must be >= 1")
        return self


def record_decision(
    repository: Any,
    record: DecisionRecord,
    *,
    session_id: Optional[str] = None,
) -> Optional[str]:
    """Append one ``decision.recorded`` event; never block the caller.

    Returns the ``decision_id`` that was written, or ``None`` when the append
    failed. A failure is counted (:func:`decision_event_failures`) and logged,
    because losing an audit record is a loud problem -- but it must not turn a
    successful user-visible action into an error.
    """

    document = record.validated().to_document()
    try:
        repository.append_event(
            {
                "type": DECISION_EVENT_TYPE,
                "payload": document,
                "session_id": session_id,
                "created_at": document["created_at"],
            }
        )
    except Exception as error:  # pragma: no cover - exercised by a failing stub
        _failures["count"] += 1
        logger.warning("could not append %s event: %s", DECISION_EVENT_TYPE, error)
        return None
    return str(document["decision_id"])
