"""Tavern world-info entries, mapped once (#31 slice 1).

``PersonaSpec.from_card`` flattens ``character_book.entries[]`` into ``canon``
and throws the activation fields away. This module owns the only mapping back:
the import call site (slice 3) and the activation engine (slice 2) read one
shape. Nothing here calls a model, reads a clock or opens a socket, and an
entry with empty content is skipped.
"""

from __future__ import annotations

from typing import Any, Dict, List


def _as_keys(value: Any) -> List[str]:
    """V2 spells ``keys`` (a list); V1 spells ``key``, often a string.

    The card is untrusted input, so a stray scalar or object is not a crash:
    only strings in a list or tuple survive, stripped and non-empty.
    """

    if isinstance(value, str):
        values: List[Any] = [value]
    elif isinstance(value, (list, tuple)):
        values = list(value)
    else:
        return []
    return [item.strip() for item in values if isinstance(item, str) and item.strip()]


_FALSE_FLAGS = frozenset(("false", "0", "no", "off"))
_TRUE_FLAGS = frozenset(("true", "1", "yes", "on"))


def _flag(value: Any) -> bool:
    """Read a boolean flag, lenient on shape but closed on malformed strings.

    A hand-edited or exported card can carry ``"false"`` or ``"0"`` instead of
    a JSON boolean; truthiness would read those as enabled. Known spellings
    decide explicitly, and any other string keeps its ordinary truthiness.
    """

    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in _FALSE_FLAGS:
            return False
        if lowered in _TRUE_FLAGS:
            return True
    return bool(value)


def _as_enabled(raw: Dict[str, Any]) -> int:
    """Honour ``enabled``, then ``disabled``/``disable``; default to active.

    V2 cards carry ``enabled`` while SillyTavern exports write ``disable`` and
    older books write ``disabled``. An explicit ``enabled`` wins even when the
    other spellings are absent (or present).
    """

    if "enabled" in raw:
        return 1 if _flag(raw.get("enabled")) else 0
    for field in ("disabled", "disable"):
        if field in raw:
            return 0 if _flag(raw.get(field)) else 1
    return 1


def _as_int(value: Any) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def _as_position(value: Any) -> str:
    """``0`` is before the persona, ``1`` after; a string is copied lowercased.

    Anything else falls back to ``after``: an unknown position must never move
    lore in front of the persona it belongs to.
    """

    if isinstance(value, str):
        return value.strip().lower()
    if isinstance(value, bool):
        return "after" if value else "before"
    return "before" if value == 0 else "after"


def entries_from_card(card: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Map a SillyTavern V1/V2/V3 card's ``character_book`` to storage entries.

    The card may be wrapped (``spec.data``) exactly as ``PersonaSpec`` reads it;
    a card without a book yields an empty list, so an import without lore
    behaves as it does today. ``ordinal`` is the card's own array index: the
    tie-break the activation order needs after priority.
    """

    if not isinstance(card, dict):
        raise TypeError("card must be a dict")
    spec = card.get("spec") if isinstance(card.get("spec"), dict) else card
    data = spec.get("data") if isinstance(spec.get("data"), dict) else spec
    book = data.get("character_book")
    if not isinstance(book, dict):
        return []
    raw_entries = book.get("entries")
    if not isinstance(raw_entries, (list, tuple)):
        return []

    entries: List[Dict[str, Any]] = []
    for index, raw in enumerate(raw_entries):
        if not isinstance(raw, dict):
            continue
        content = str(raw.get("content") or "").strip()
        if not content:
            continue
        embedding = raw.get("embedding")
        entries.append(
            {
                "keys": _as_keys(raw.get("keys") or raw.get("key")),
                "secondary_keys": _as_keys(raw.get("secondary_keys")),
                "content": content,
                "priority": _as_int(raw.get("insertion_order")),
                "position": _as_position(raw.get("position")),
                "recursive": 1 if raw.get("recursive") else 0,
                "enabled": _as_enabled(raw),
                "embedding": None if embedding is None else [
                    float(value) for value in embedding
                ],
                "ordinal": index,
            }
        )
    return entries
