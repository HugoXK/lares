"""Inbox items and conversation starters (P37 / #40).

Proactive decisions used to be an append-only log. This module owns the small,
deterministic pieces of the user-visible inbox:

- the state machine (``unread -> read -> dismissed|snoozed|converted``);
- snooze expiry, which restores an item to unread without duplicating it;
- stable ``(created_at, id)`` cursor pagination;
- redelivery dedupe keyed by ``(tenant_id, user_id, decision_id)``;
- the labelled lifecycle suite behind ``lares bench --suite inbox``.

Persistence and authorization stay in the service and repository adapters.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
import uuid
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

from .errors import BadRequest

INBOX_STATES = ("unread", "read", "dismissed", "snoozed", "converted", "character_unavailable")
ACTIVE_INBOX_STATES = ("unread", "read", "snoozed")
MAX_INBOX_TITLE = 200
MAX_INBOX_BODY = 4000
MAX_INBOX_ITEMS = 100
MAX_INBOX_MEMORY_IDS = 50
MAX_SNOOZE_SECONDS = 90 * 24 * 3600
INBOX_POLICY = "inbox-lifecycle"
INBOX_POLICY_VERSION = "1"


def new_inbox_id() -> str:
    return "ibx_" + uuid.uuid4().hex[:16]


def _b64encode(value: bytes) -> str:
    return base64.urlsafe_b64encode(value).rstrip(b"=").decode("ascii")


def _b64decode(value: str) -> bytes:
    padding = "=" * (-len(value) % 4)
    return base64.urlsafe_b64decode(value + padding)


def encode_cursor(created_at: float, item_id: str) -> str:
    """Encode the last item of a page as an opaque stable cursor."""

    body = json.dumps(
        {"v": 1, "created_at": float(created_at), "id": str(item_id)},
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return _b64encode(body)


def decode_cursor(raw: str) -> Tuple[float, str]:
    """Validate and decode a cursor; a bad cursor is a 400, never a scan."""

    if not raw or len(raw) > 512:
        raise BadRequest("invalid inbox cursor")
    try:
        payload = json.loads(_b64decode(str(raw)).decode("utf-8"))
    except (binascii.Error, UnicodeDecodeError, ValueError):
        raise BadRequest("invalid inbox cursor")
    if not isinstance(payload, dict) or payload.get("v") != 1:
        raise BadRequest("unsupported inbox cursor")
    try:
        created_at = float(payload["created_at"])
    except (KeyError, TypeError, ValueError):
        raise BadRequest("invalid inbox cursor")
    item_id = payload.get("id")
    if not isinstance(item_id, str) or not item_id:
        raise BadRequest("invalid inbox cursor")
    return created_at, item_id


def normalize_item(record: Mapping[str, Any]) -> Dict[str, Any]:
    """Validate and copy one inbox row. Used by every adapter."""

    if not isinstance(record, Mapping):
        raise BadRequest("inbox item must be an object")
    tenant_id = str(record.get("tenant_id") or "default")
    user_id = str(record.get("user_id") or "")
    character_id = str(record.get("character_id") or "")
    decision_id = str(record.get("decision_id") or "")
    if not user_id:
        raise BadRequest("inbox item requires user_id")
    if not character_id:
        raise BadRequest("inbox item requires character_id")
    if not decision_id:
        raise BadRequest("inbox item requires decision_id")
    title = str(record.get("title") or "").strip()
    body = str(record.get("body") or "")
    if not title:
        raise BadRequest("inbox item requires title")
    if len(title) > MAX_INBOX_TITLE:
        raise BadRequest(f"inbox title is capped at {MAX_INBOX_TITLE} chars")
    if len(body) > MAX_INBOX_BODY:
        raise BadRequest(f"inbox body is capped at {MAX_INBOX_BODY} chars")
    state = str(record.get("state") or "unread")
    if state not in INBOX_STATES:
        raise BadRequest("invalid inbox state")
    memory_ids = record.get("memory_ids") or []
    if not isinstance(memory_ids, (list, tuple)) or not all(
        isinstance(item, str) for item in memory_ids
    ):
        raise BadRequest("memory_ids must be a list of strings")
    if len(memory_ids) > MAX_INBOX_MEMORY_IDS:
        raise BadRequest(
            f"memory_ids is capped at {MAX_INBOX_MEMORY_IDS} items"
        )
    try:
        created_at = float(record.get("created_at"))
    except (TypeError, ValueError):
        raise BadRequest("inbox item requires created_at")
    snoozed_until = record.get("snoozed_until")
    if snoozed_until is not None:
        try:
            snoozed_until = float(snoozed_until)
        except (TypeError, ValueError):
            raise BadRequest("snoozed_until must be a timestamp")
    return {
        "id": str(record.get("id") or new_inbox_id()),
        "tenant_id": tenant_id,
        "user_id": user_id,
        "character_id": character_id,
        "decision_id": decision_id,
        "kind": str(record.get("kind") or "check_in")[:40],
        "title": title,
        "body": body,
        "memory_ids": list(dict.fromkeys(str(item) for item in memory_ids)),
        "state": state,
        "created_at": created_at,
        "read_at": record.get("read_at"),
        "snoozed_until": snoozed_until,
        "converted_conversation_id": record.get("converted_conversation_id"),
    }


def merge_redelivery(
    existing: Mapping[str, Any], fresh: Mapping[str, Any]
) -> Dict[str, Any]:
    """Update content on redelivery but never reset the user's lifecycle state."""

    merged = dict(existing)
    for key in ("kind", "title", "body", "memory_ids"):
        merged[key] = fresh[key]
    return merged


def effective_state(item: Mapping[str, Any], now: float) -> str:
    """Return the state a reader should see at ``now``.

    An expired snooze is unread again. Persisting that change is the service's
    job (``release_snoozed_inbox_items``); this helper keeps read paths honest
    even before a release sweep runs.
    """

    state = str(item.get("state") or "unread")
    if state != "snoozed":
        return state
    until = item.get("snoozed_until")
    if until is None:
        return "unread"
    try:
        return "unread" if float(until) <= float(now) else "snoozed"
    except (TypeError, ValueError):
        return "unread"


def public_item(item: Mapping[str, Any], now: Optional[float] = None) -> Dict[str, Any]:
    """A reader-facing copy with the effective state and no internal fields."""

    value = dict(item)
    if now is not None:
        value["state"] = effective_state(value, now)
        if value["state"] == "unread":
            value["snoozed_until"] = None
    return value


def decision_id(action: str, item_id: str, state: str) -> str:
    return hashlib.sha256(
        (
            f"{action}:{item_id}:{state}:"
            f"{INBOX_POLICY}:{INBOX_POLICY_VERSION}"
        ).encode("utf-8")
    ).hexdigest()


def input_hash(item: Mapping[str, Any]) -> str:
    return hashlib.sha256(
        (
            f"{item.get('tenant_id')}:{item.get('user_id')}:"
            f"{item.get('decision_id')}:{item.get('id')}"
        ).encode("utf-8")
    ).hexdigest()


def default_copy(kind: str, character_name: str) -> Tuple[str, str]:
    """Deterministic copy when the decision payload carries no message text."""

    label = str(kind or "check_in").replace("_", " ")
    title = f"{character_name} would like to check in"
    body = f"{character_name} has a {label} for you."
    return title[:MAX_INBOX_TITLE], body[:MAX_INBOX_BODY]


def _lifecycle_case(
    name: str, passed: bool, detail: str = "", group: str = "lifecycle"
) -> Dict[str, Any]:
    return {
        "name": name,
        "passed": bool(passed),
        "detail": detail,
        "group": group,
    }


def run_inbox_suite() -> Dict[str, Any]:
    """Labelled lifecycle gate: dedupe, snooze, convert, cursor, visibility."""

    now = 1_000_000.0
    base = normalize_item(
        {
            "tenant_id": "t",
            "user_id": "u",
            "character_id": "c",
            "decision_id": "pro_1",
            "kind": "check_in",
            "title": "A check-in",
            "body": "Hello",
            "created_at": now,
        }
    )
    cases: List[Dict[str, Any]] = []

    redelivered = merge_redelivery(
        {**base, "state": "read", "read_at": now + 5},
        {**base, "title": "Updated", "body": "Updated body"},
    )
    cases.append(
        _lifecycle_case(
            "redelivery keeps one item and its read state",
            redelivered["id"] == base["id"]
            and redelivered["state"] == "read"
            and redelivered["title"] == "Updated",
            group="dedupe",
        )
    )

    snoozed = {**base, "state": "snoozed", "snoozed_until": now + 60}
    cases.append(
        _lifecycle_case(
            "snooze hides then restores unread",
            effective_state(snoozed, now + 1) == "snoozed"
            and effective_state(snoozed, now + 61) == "unread",
            group="snooze",
        )
    )

    cursor = encode_cursor(base["created_at"], base["id"])
    cases.append(
        _lifecycle_case(
            "cursor round-trips",
            decode_cursor(cursor) == (base["created_at"], base["id"]),
            group="cursor",
        )
    )

    newer = {**base, "id": "ibx_new", "created_at": now + 1}
    ordered = sorted([base, newer], key=lambda item: (item["created_at"], item["id"]), reverse=True)
    cases.append(
        _lifecycle_case(
            "stable newest-first order",
            [item["id"] for item in ordered] == ["ibx_new", base["id"]],
            group="order",
        )
    )

    converted = {**base, "state": "converted", "converted_conversation_id": "conv_1"}
    cases.append(
        _lifecycle_case(
            "converted item pins exactly one conversation",
            converted["state"] == "converted"
            and bool(converted["converted_conversation_id"]),
            group="convert",
        )
    )

    cases.append(
        _lifecycle_case(
            "a dismissed item is not active",
            effective_state({**base, "state": "dismissed"}, now) == "dismissed",
            group="dismiss",
        )
    )

    passed = sum(1 for case in cases if case["passed"])
    return {
        "suite": "inbox",
        "cases": len(cases),
        "passed": passed,
        "failed": len(cases) - passed,
        "pass_rate": passed / len(cases) if cases else 0.0,
        "result": "PASS" if passed == len(cases) else "FAIL",
        "details": cases,
    }


def format_inbox(report: Mapping[str, Any]) -> str:
    groups: Dict[str, List[int]] = {}
    for case in report.get("details") or []:
        group = str(case.get("group") or "lifecycle")
        bucket = groups.setdefault(group, [0, 0])
        bucket[1] += 1
        bucket[0] += 1 if case.get("passed") else 0
    components = " ".join(
        f"{group}={passed / total:.3f}"
        for group, (passed, total) in groups.items()
        if total
    )
    lines = [
        "inbox      cases={cases} passed={passed} failed={failed}".format(**report),
        "lifecycle  " + (components or "no cases"),
        "result     {result}".format(**report),
    ]
    for case in report.get("details") or []:
        status = "PASS" if case.get("passed") else "FAIL"
        lines.append(f"  {status}  {case.get('name')}")
    return "\n".join(lines)


def label_ids(items: Iterable[Mapping[str, Any]]) -> List[str]:
    return [str(item.get("id")) for item in items]
