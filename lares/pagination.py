"""Opaque cursor pagination.

The cursor is base64url(JSON) over the sort key, ``created_at``, and ``id``. It
is opaque to clients and bound to one list (``sort_key``) so a cursor cannot be
replayed against a different endpoint.
"""

from __future__ import annotations

import base64
import json
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .errors import BadRequest

DEFAULT_LIMIT = 20
MAX_LIMIT = 100


def clamp_limit(
    limit: Optional[int],
    *,
    default: int = DEFAULT_LIMIT,
    maximum: int = MAX_LIMIT,
) -> int:
    if limit is None:
        return default
    if isinstance(limit, bool) or not isinstance(limit, int):
        raise BadRequest("limit must be an integer")
    if limit < 1:
        raise BadRequest("limit must be >= 1")
    return min(limit, maximum)


def encode_cursor_values(sort_key: str, value: Any, item_id: Any) -> str:
    payload = {"s": sort_key, "v": value, "id": item_id}
    raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def encode_cursor(sort_key: str, item: Dict[str, Any]) -> str:
    return encode_cursor_values(sort_key, item.get("created_at"), item.get("id"))


def decode_cursor(cursor: Optional[str], sort_key: str) -> Optional[Dict[str, Any]]:
    if not cursor:
        return None
    try:
        raw = base64.urlsafe_b64decode(cursor + "=" * (-len(cursor) % 4))
        payload = json.loads(raw.decode("utf-8"))
    except Exception:
        raise BadRequest("invalid cursor")
    if not isinstance(payload, dict) or payload.get("s") != sort_key:
        raise BadRequest("invalid cursor")
    if "v" not in payload or "id" not in payload:
        raise BadRequest("invalid cursor")
    return payload


def _key(item: Dict[str, Any]) -> Tuple[float, str]:
    return float(item.get("created_at") or 0.0), str(item.get("id") or "")


def paginate(
    items: Sequence[Dict[str, Any]],
    *,
    limit: Optional[int] = None,
    cursor: Optional[str] = None,
    sort_key: str,
    reverse: bool = False,
    value_key: Optional[Callable[[Dict[str, Any]], Tuple[float, str]]] = None,
) -> Tuple[List[Dict[str, Any]], Optional[str]]:
    """Return ``(page_items, next_cursor)`` for a list of dicts."""

    size = clamp_limit(limit)
    key = value_key or _key
    ordered = sorted(items, key=key, reverse=reverse)
    state = decode_cursor(cursor, sort_key)

    if state is not None:
        boundary = (float(state["v"]), str(state["id"]))
        if reverse:
            ordered = [item for item in ordered if key(item) < boundary]
        else:
            ordered = [item for item in ordered if key(item) > boundary]

    window = ordered[: size + 1]
    has_more = len(window) > size
    selected = window[:size]
    if has_more and selected:
        value, item_id = key(selected[-1])
        next_cursor = encode_cursor_values(sort_key, value, item_id)
    else:
        next_cursor = None
    return selected, next_cursor
