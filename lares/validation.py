"""Request validation.

The service validates at the boundary, never trusts a JSON type, and returns a
`400 bad_request` with a stable message. Limits are deliberately generous but
finite so a single request cannot exhaust memory or the model context.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Sequence

from .errors import BadRequest

MAX_NAME = 120
MAX_DESCRIPTION = 8000
MAX_PROMPT = 8000
MAX_TEXT = 8000
MAX_REASON = 2000
MAX_USER_ID = 200
MAX_CARD_BYTES = 200_000


def _mapping(body: Any) -> Dict[str, Any]:
    if not isinstance(body, dict):
        raise BadRequest("request body must be a JSON object")
    return body


def require_str(
    body: Dict[str, Any],
    key: str,
    *,
    min_length: int = 1,
    max_length: int = MAX_TEXT,
    strip: bool = True,
) -> str:
    value = _mapping(body).get(key)
    if not isinstance(value, str):
        raise BadRequest(f"{key} must be a string")
    text = value.strip() if strip else value
    if len(text) < min_length:
        raise BadRequest(f"{key} is required")
    if max_length and len(text) > max_length:
        raise BadRequest(f"{key} must be at most {max_length} characters")
    return text


def optional_str(
    body: Dict[str, Any],
    key: str,
    *,
    max_length: int = MAX_TEXT,
    default: Optional[str] = None,
) -> Optional[str]:
    value = _mapping(body).get(key)
    if value is None:
        return default
    if not isinstance(value, str):
        raise BadRequest(f"{key} must be a string")
    text = value.strip()
    if max_length and len(text) > max_length:
        raise BadRequest(f"{key} must be at most {max_length} characters")
    return text or default


def require_int(
    body: Dict[str, Any],
    key: str,
    *,
    minimum: Optional[int] = None,
    maximum: Optional[int] = None,
    default: Optional[int] = None,
) -> int:
    value = _mapping(body).get(key, default)
    if isinstance(value, bool) or not isinstance(value, int):
        raise BadRequest(f"{key} must be an integer")
    if minimum is not None and value < minimum:
        raise BadRequest(f"{key} must be >= {minimum}")
    if maximum is not None and value > maximum:
        raise BadRequest(f"{key} must be <= {maximum}")
    return value


def require_number(
    body: Dict[str, Any],
    key: str,
    *,
    minimum: Optional[float] = None,
    maximum: Optional[float] = None,
) -> float:
    value = _mapping(body).get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise BadRequest(f"{key} must be a number")
    number = float(value)
    if minimum is not None and number < minimum:
        raise BadRequest(f"{key} must be >= {minimum}")
    if maximum is not None and number > maximum:
        raise BadRequest(f"{key} must be <= {maximum}")
    return number


def require_list(
    body: Dict[str, Any],
    key: str,
    *,
    max_items: int = 100,
) -> List[Any]:
    value = _mapping(body).get(key)
    if not isinstance(value, list):
        raise BadRequest(f"{key} must be a list")
    if len(value) > max_items:
        raise BadRequest(f"{key} must have at most {max_items} items")
    return value


def require_dict(body: Dict[str, Any], key: str) -> Dict[str, Any]:
    value = _mapping(body).get(key)
    if not isinstance(value, dict):
        raise BadRequest(f"{key} must be an object")
    return value


def require_bool(
    body: Dict[str, Any], key: str, *, default: bool = False
) -> bool:
    value = _mapping(body).get(key, default)
    if not isinstance(value, bool):
        raise BadRequest(f"{key} must be a boolean")
    return value


def ensure_allowed(value: str, allowed: Iterable[str], field: str) -> str:
    normalised = value.strip().lower()
    choices = {str(item).lower() for item in allowed}
    if normalised not in choices:
        raise BadRequest(f"{field} must be one of: {', '.join(sorted(choices))}")
    return normalised


def validate_card(card: Any) -> Dict[str, Any]:
    if not isinstance(card, dict):
        raise BadRequest("card must be an object")
    # A cheap bound before serialisation; the compiler validates structure.
    import json

    if len(json.dumps(card, ensure_ascii=False)) > MAX_CARD_BYTES:
        raise BadRequest("card is too large")
    return card


def validate_canon(value: Any, *, max_items: int = 200, max_chars: int = 500) -> List[str]:
    if value is None:
        return []
    if not isinstance(value, list):
        raise BadRequest("canon must be a list of strings")
    if len(value) > max_items:
        raise BadRequest(f"canon must have at most {max_items} items")
    result = []
    for item in value:
        if not isinstance(item, str):
            raise BadRequest("canon items must be strings")
        text = item.strip()
        if not text:
            continue
        if len(text) > max_chars:
            raise BadRequest(f"canon items must be at most {max_chars} characters")
        result.append(text)
    return result


def validate_numbers(sequence: Sequence[Any], field: str) -> List[float]:
    result = []
    for item in sequence:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise BadRequest(f"{field} must contain only numbers")
        result.append(float(item))
    return result
