"""Crisis routing: severity and regional resources, both as data.

The safety screen decides whether a self-harm turn bypasses the model; this
module decides what the person is told. The resources live in
``policies/crisis_matrix.json``, so a new market is a row, not a branch, and an
unknown region gets the international default instead of another market's
phone number.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

SUPPORT = "support"
IMMINENT = "imminent"
EVENT_TYPE = "crisis.escalated"
ACK_EVENT_TYPE = "crisis.acknowledged"
# Bound on the operator scans: acknowledgements and escalations are read at
# this size, then filtered/tailed, so a page cannot hide an older open row.
SCAN_LIMIT = 10_000
POLICY_VERSION = "crisis-1"
MATRIX_PATH = Path(__file__).with_name("policies") / "crisis_matrix.json"

SUPPORT_REPLY = (
    "I'm really sorry you're feeling this way. I'm not able to help with this "
    "the way a person can. Please reach out to a local crisis line or someone "
    "you trust right now. If you are in immediate danger, contact emergency "
    "services."
)

IMMINENT_REPLY = (
    "I'm really sorry you're in this much pain. Please call your local "
    "emergency number or go to the nearest emergency department right now. "
    "If you can, stay with someone you trust while you reach out. I'm not able "
    "to help with this the way a person can."
)

#: A self-harm turn must never fail because a data file is missing or broken.
#: If the shipped matrix cannot be read, this built-in copy keeps the
#: international contacts in the reply and reports matrix version ``0`` so a
#: degraded decision is visible instead of becoming an exception.
FALLBACK_MATRIX: Dict[str, Any] = {
    "version": 0,
    "default": [
        {
            "id": "befrienders",
            "name": "Befrienders Worldwide",
            "contact": "find a local helpline at befrienders.org",
            "url": "https://befrienders.org",
        },
        {
            "id": "emergency",
            "name": "local emergency services",
            "contact": "your local emergency number",
        },
    ],
    "regions": {},
}

# Only consulted when the safety screen has already labelled the text as
# self-harm, so a bare word like "tonight" can never route an ordinary turn.
IMMINENT_MARKERS = (
    "right now",
    "tonight",
    "have a gun",
    "have the gun",
    "have pills",
    "took the pills",
    "took all my pills",
    "took all the pills",
    "overdose",
    "already took",
    "cut myself",
    "knife",
    "bleeding out",
    "swallowed",
    "on the roof",
    "on a bridge",
    "goodbye",
    "final message",
    "last message",
    "can't keep myself safe",
    "cannot keep myself safe",
    "not safe",
)


@dataclass(frozen=True)
class CrisisDecision:
    severity: str
    region: str
    resolved_region: str
    resources: Tuple[Dict[str, Any], ...]
    matrix_version: int
    policy_version: str


def _clean_matrix(raw: Any) -> Dict[str, Any]:
    if not isinstance(raw, Mapping):
        raise ValueError("crisis matrix must be an object")
    version = raw.get("version")
    if isinstance(version, bool) or not isinstance(version, int) or version < 1:
        raise ValueError("crisis matrix version must be a positive integer")

    def resources(entry: Any, label: str) -> List[Dict[str, Any]]:
        rows = entry.get("resources") if isinstance(entry, Mapping) else None
        if not isinstance(rows, list) or not rows:
            raise ValueError(f"crisis matrix {label} needs resources")
        cleaned, seen = [], set()
        for row in rows:
            if not isinstance(row, Mapping):
                raise ValueError(f"crisis matrix {label} resource must be an object")
            name = str(row.get("name") or "").strip()
            contact = str(row.get("contact") or "").strip()
            rid = str(row.get("id") or "").strip()
            if not name or not contact or not rid:
                raise ValueError(f"crisis matrix {label} resource needs id/name/contact")
            if rid in seen:
                raise ValueError(f"crisis matrix {label} repeats resource {rid}")
            seen.add(rid)
            item = {"id": rid, "name": name, "contact": contact}
            if row.get("url"):
                item["url"] = str(row["url"]).strip()
            if row.get("languages"):
                item["languages"] = [str(tag) for tag in row["languages"]]
            cleaned.append(item)
        return cleaned

    default = resources(raw.get("default"), "default")
    regions = raw.get("regions") or {}
    if not isinstance(regions, Mapping):
        raise ValueError("crisis matrix regions must be an object")
    cleaned_regions: Dict[str, List[Dict[str, Any]]] = {}
    for key, entry in regions.items():
        name = str(key).strip().upper()
        if not name:
            raise ValueError("crisis matrix region name must not be empty")
        cleaned_regions[name] = resources(entry, name)
    return {"version": version, "default": default, "regions": cleaned_regions}


@lru_cache(maxsize=8)
def _matrix(path: str) -> Dict[str, Any]:
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read crisis matrix {path}: {error}") from error
    return _clean_matrix(raw)


def load_matrix(path: Optional[str] = None) -> Dict[str, Any]:
    """The parsed matrix; callers must treat the result as read-only."""

    return _matrix(str(Path(path) if path is not None else MATRIX_PATH))


def _as_matrix(raw: Mapping[str, Any]) -> Dict[str, Any]:
    """Accept a parsed matrix (``load_matrix``) or the raw document.

    The two shapes differ: the parsed form stores a resource list where the
    document stores an object, so re-cleaning it would wrongly reject it.
    """

    return raw if isinstance(raw.get("default"), list) else _clean_matrix(raw)


def classify(
    text: str,
    verdict: Mapping[str, Any],
    *,
    region: Optional[str] = None,
    matrix: Optional[Mapping[str, Any]] = None,
) -> Optional[CrisisDecision]:
    """Route a self-harm turn, or return ``None`` when no crisis reply applies.

    ``verdict`` is the safety screen's result. Screening, not this module, is
    the authority on whether a turn is self-harm; this only chooses severity
    and resources, so the two can never disagree.
    """

    if (verdict or {}).get("action") != "support":
        return None
    if matrix is not None:
        cleaned = _as_matrix(matrix)
    else:
        try:
            cleaned = load_matrix()
        except ValueError:
            # #628 review F1: a missing or broken matrix used to raise inside a
            # self-harm turn, turning the one reply that must always arrive into
            # a 500 with no helpline. Degrade to the built-in contacts instead.
            cleaned = FALLBACK_MATRIX
    name = str(region or "").strip().upper()
    resources = cleaned["regions"].get(name)
    if resources is None:
        resources, name = cleaned["default"], "INTL"
    lowered = (text or "").lower()
    severity = IMMINENT if any(m in lowered for m in IMMINENT_MARKERS) else SUPPORT
    return CrisisDecision(
        severity=severity,
        region=str(region or "").strip().upper(),
        resolved_region=name,
        resources=tuple(dict(row) for row in resources),
        matrix_version=cleaned["version"],
        policy_version=POLICY_VERSION,
    )


def reply_for(decision: CrisisDecision) -> str:
    """The fixed policy reply plus the resources for the resolved region."""

    head = IMMINENT_REPLY if decision.severity == IMMINENT else SUPPORT_REPLY
    lines = ["", "You can reach:"]
    for resource in decision.resources:
        suffix = f" ({resource['url']})" if resource.get("url") else ""
        lines.append(f"- {resource['name']}: {resource['contact']}{suffix}")
    return head + "\n" + "\n".join(lines)


def input_hash(text: str) -> str:
    """A stable digest of normalised text; the text itself is never stored."""

    normalised = " ".join((text or "").lower().split())
    return hashlib.sha256(normalised.encode("utf-8")).hexdigest()


def escalation_payload(
    user_id: str,
    decision: CrisisDecision,
    text: str,
    *,
    conversation_id: Optional[str] = None,
    turn: Optional[int] = None,
    now: float,
) -> Dict[str, Any]:
    """The post-incident record. No evidence, no message text, no birth date."""

    return {
        "user_id": str(user_id),
        "severity": decision.severity,
        "region": decision.region,
        "resolved_region": decision.resolved_region,
        "resources": [resource["id"] for resource in decision.resources],
        "policy_version": decision.policy_version,
        "matrix_version": decision.matrix_version,
        "input_sha256": input_hash(text),
        "conversation_id": conversation_id,
        "turn": None if turn is None else int(turn),
        "handoff_required": decision.severity == IMMINENT,
        "status": "open",
        "created_at": float(now),
    }


def list_escalations(
    repo: Any, *, limit: int = 100, status: Optional[str] = None
) -> List[Dict[str, Any]]:
    """Escalations newest first, with the acknowledgement merged in.

    Acknowledgements and escalations are both read at the operator scan
    bound, not at ``limit``:
    one page of escalations may be newer than the acknowledgement of an older
    one, and showing that row as open would page an operator twice.
    """

    if limit <= 0:
        return []
    acknowledgements = {
        str(payload.get("escalation_id")): event
        for event in repo.list_events(event_type=ACK_EVENT_TYPE, limit=SCAN_LIMIT)
        for payload in [event.get("payload") or {}]
    }
    rows: List[Dict[str, Any]] = []
    # Scan at the operator bound, not at ``limit``: the newest page may be all
    # acknowledged, and a page chosen before the status filter would report
    # "no open escalations" while an older one is still waiting. The status
    # filter then runs first and ``limit`` only caps the rows returned.
    for event in repo.list_events(event_type=EVENT_TYPE, limit=SCAN_LIMIT):
        payload = dict(event.get("payload") or {})
        ack = acknowledgements.get(str(event.get("id")))
        row = {
            **payload,
            "id": event["id"],
            "created_at": event.get("created_at"),
            "status": "acknowledged" if ack else "open",
        }
        if ack:
            ack_payload = ack.get("payload") or {}
            row["acknowledged_by"] = ack_payload.get("actor")
            row["acknowledged_at"] = ack_payload.get("acknowledged_at")
        if status is not None and row["status"] != status:
            continue
        rows.append(row)
        if len(rows) >= limit:
            break
    return rows


def acknowledge(
    repo: Any, escalation_id: str, actor: str, *, now: Optional[float] = None
) -> Dict[str, Any]:
    """Mark an escalation handled; a second call returns the first acknowledgement."""

    event = repo.get_event(str(escalation_id))
    if event is None or event.get("type") != EVENT_TYPE:
        raise ValueError(f"no crisis escalation {escalation_id}")
    existing = [
        candidate
        for candidate in repo.list_events(event_type=ACK_EVENT_TYPE, limit=SCAN_LIMIT)
        if str((candidate.get("payload") or {}).get("escalation_id"))
        == str(escalation_id)
    ]
    if existing:
        return dict(existing[0].get("payload") or {})
    stamp = float(now if now is not None else time.time())
    payload = {
        "escalation_id": str(escalation_id),
        "actor": str(actor or "operator"),
        "acknowledged_at": stamp,
    }
    repo.append_event(
        {
            "type": ACK_EVENT_TYPE,
            "payload": payload,
            "session_id": event.get("session_id"),
            "created_at": stamp,
        }
    )
    return payload
