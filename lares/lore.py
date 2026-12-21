"""Tavern world-info entries, mapped once (#31 slice 1).

``PersonaSpec.from_card`` flattens ``character_book.entries[]`` into ``canon``
and throws the activation fields away. This module owns the only mapping back:
the import call site (slice 3) and the activation engine (slice 2) read one
shape. Nothing here calls a model, reads a clock or opens a socket, and an
entry with empty content is skipped.
"""

from __future__ import annotations

import hashlib
import math
import re
import unicodedata
from collections.abc import Mapping, Sequence
from typing import Any, Dict, List, Tuple

from .multilingual import normalize

LORE_BUDGET_TOKENS = 200
#: Why an entry did or did not reach the prompt. Closed on purpose: a UI can
#: group by these strings, and a new reason must be an explicit code change.
LORE_REASONS = ("matched", "disabled", "no_match", "secondary_missing", "budget")
#: Versioned portable lorebook document (#884); ids are always minted by the
#: target repository, never carried across characters.
LOREBOOK_FORMAT = "lares.lorebook.v1"
_LOREBOOK_FIELDS = (
    "keys",
    "secondary_keys",
    "content",
    "priority",
    "position",
    "recursive",
    "enabled",
    "embedding",
    "ordinal",
    "created_at",
)
_CJK_TEXT = re.compile(
    "[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uac00-\ud7af]"
)


class LoreTrace(list):
    """The per-turn activation rows plus the turn's hash (never its text)."""

    def __init__(self, rows: List[Dict[str, Any]], text_hash: str) -> None:
        super().__init__(rows)
        self.text_hash = text_hash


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


def _as_created_at(value: Any) -> Any:
    """``float`` when finite and positive, otherwise ``None`` (#884)."""

    if value is None or isinstance(value, bool):
        return None
    try:
        stamp = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(stamp) or stamp <= 0:
        return None
    return stamp


def _tavern_book(document: Mapping[str, Any]) -> Tuple[bool, Any]:
    """Find a card's ``character_book`` exactly as ``entries_from_card`` does."""

    spec = document.get("spec") if isinstance(document.get("spec"), dict) else document
    data = spec.get("data") if isinstance(spec.get("data"), dict) else spec
    if "character_book" in data:
        return True, data.get("character_book")
    return False, None


def lorebook_document(
    character_id: str, entries: Sequence[Mapping[str, Any]]
) -> Dict[str, Any]:
    """Build a deterministic, id-free ``lares.lorebook.v1`` document (#884).

    Entries carry exactly the portable fields (never ``id`` or
    ``character_id``) and sort by ``(ordinal, -priority, content)`` so repeated
    exports of the same rows are byte-identical. The ``character_id`` at the
    top level is provenance only; an import ignores it.
    """

    rows: List[Dict[str, Any]] = []
    for raw in entries or []:
        if not isinstance(raw, Mapping):
            raise TypeError("lore entry must be a mapping")
        embedding = raw.get("embedding")
        rows.append(
            {
                "keys": _as_keys(raw.get("keys")),
                "secondary_keys": _as_keys(raw.get("secondary_keys")),
                "content": str(raw.get("content") or ""),
                "priority": _as_int(raw.get("priority")),
                "position": _as_position(raw.get("position")),
                "recursive": 1 if _flag(raw.get("recursive")) else 0,
                "enabled": _as_enabled(raw),
                "embedding": None if embedding is None else [float(v) for v in embedding],
                "ordinal": _as_int(raw.get("ordinal")),
                "created_at": _as_created_at(raw.get("created_at")) or 0.0,
            }
        )
    rows.sort(key=lambda row: (row["ordinal"], -row["priority"], row["content"]))
    return {
        "format": LOREBOOK_FORMAT,
        "character_id": character_id,
        "entries": rows,
    }


def _as_embedding(value: Any, index: int) -> Any:
    """Finite ``float`` list or ``None``; NaN/Infinity are rejected (#884)."""

    if value is None:
        return None
    if not isinstance(value, (list, tuple)):
        raise ValueError("lorebook entry {} embedding must be a list".format(index))
    try:
        vector = [float(item) for item in value]
    except (TypeError, ValueError):
        raise ValueError(
            "lorebook entry {} embedding must contain numbers".format(index)
        ) from None
    if any(not math.isfinite(item) for item in vector):
        raise ValueError(
            "lorebook entry {} embedding must contain finite numbers".format(index)
        )
    return vector


def entries_from_lorebook(document: Any) -> List[Dict[str, Any]]:
    """Map an untrusted lorebook document to repository-ready rows (#884).

    Accepts a Tavern card carrying a ``character_book`` (plain, ``spec`` or
    ``spec.data`` wrapped, delegated to ``entries_from_card``) or a native
    ``lares.lorebook.v1`` document. Anything else raises ``ValueError`` with a
    one-line reason. Returned rows never carry ``id`` or ``character_id``; the
    target repository mints them. Empty content is skipped, and an invalid
    ``created_at`` is omitted so the repository supplies the clock.
    """

    if not isinstance(document, Mapping):
        raise ValueError("lorebook document must be a JSON object")
    has_book, book = _tavern_book(document)
    if has_book:
        if not isinstance(book, dict):
            raise ValueError("character_book must be an object")
        try:
            rows = entries_from_card(dict(document))
        except (TypeError, ValueError) as error:
            raise ValueError(str(error) or "invalid character_book") from None
        for index, row in enumerate(rows):
            vector = row.get("embedding")
            if vector is not None and any(
                not math.isfinite(item) for item in vector
            ):
                raise ValueError(
                    "lorebook entry {} embedding must contain finite numbers".format(
                        index
                    )
                )
        return rows
    if document.get("format") != LOREBOOK_FORMAT:
        raise ValueError(
            "unsupported lorebook format; expected {} or a character_book".format(
                LOREBOOK_FORMAT
            )
        )
    raw_entries = document.get("entries")
    if not isinstance(raw_entries, (list, tuple)):
        raise ValueError("lorebook entries must be a list")
    entries: List[Dict[str, Any]] = []
    for index, raw in enumerate(raw_entries):
        if not isinstance(raw, Mapping):
            raise ValueError("lorebook entry {} must be an object".format(index))
        content = raw.get("content")
        if content is None:
            content = ""
        if not isinstance(content, str):
            raise ValueError(
                "lorebook entry {} content must be a string".format(index)
            )
        content = content.strip()
        if not content:
            continue
        embedding = raw.get("embedding")
        vector = _as_embedding(embedding, index)
        entry: Dict[str, Any] = {
            "keys": _as_keys(raw.get("keys")),
            "secondary_keys": _as_keys(raw.get("secondary_keys")),
            "content": content,
            "priority": _as_int(raw.get("priority")),
            "position": _as_position(raw.get("position")),
            "recursive": 1 if _flag(raw.get("recursive")) else 0,
            "enabled": _as_enabled(raw),
            "embedding": vector,
            "ordinal": _as_int(raw.get("ordinal")),
        }
        created_at = _as_created_at(raw.get("created_at"))
        if created_at is not None:
            entry["created_at"] = created_at
        entries.append(entry)
    return entries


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


def estimate_tokens(text: Any) -> int:
    """The project's conservative estimate: CJK per character, else /4."""

    value = str(text or "")
    if not value:
        return 0
    cjk = len(_CJK_TEXT.findall(value))
    return int(cjk + -(-(len(value) - cjk) // 4))


def _ascii_key(key: str) -> bool:
    return any(char.isascii() and char.isalnum() for char in key)


def _matches(key: str, text: str, text_norm: str) -> bool:
    """One key against one turn; ASCII on word boundaries, CJK on bigrams."""

    if _ascii_key(key):
        needle = unicodedata.normalize("NFKC", key).casefold().strip()
        if not needle:
            return False
        return re.search(
            r"(?<![0-9a-z])" + re.escape(needle) + r"(?![0-9a-z])",
            unicodedata.normalize("NFKC", text).casefold(),
        ) is not None
    key_norm = normalize(key)
    if not key_norm:
        return False
    if len(key_norm) == 1:
        return key_norm in text_norm
    bigrams = {key_norm[index:index + 2] for index in range(len(key_norm) - 1)}
    return all(bigram in text_norm for bigram in bigrams)


def select(
    entries: List[Dict[str, Any]],
    text: str,
    *,
    budget_tokens: int = LORE_BUDGET_TOKENS,
) -> Tuple[List[Dict[str, Any]], LoreTrace]:
    """Select lore for one turn, with a trace row for every entry.

    Deterministic and offline: no model, socket or clock. Order is priority
    descending then ordinal ascending. An entry that would overrun the budget
    is recorded as ``budget`` and the walk continues, so a cheaper later entry
    can still fit. ``enabled=0`` never activates, and every secondary key must
    match (Tavern's ``selective`` AND filter).
    """

    text_norm = normalize(str(text or ""))
    text_hash = hashlib.sha256(str(text or "").encode("utf-8")).hexdigest()[:16]
    limit = max(0, int(budget_tokens))
    order = sorted(
        enumerate(entries or []),
        key=lambda pair: (-_as_int(pair[1].get("priority")), _as_int(pair[1].get("ordinal", pair[0]))),
    )
    selected: List[Dict[str, Any]] = []
    trace = LoreTrace([], text_hash)
    used = 0
    for index, entry in order:
        entry_id = str(entry.get("id") or "lore_" + str(entry.get("ordinal", index)))
        tokens = estimate_tokens(entry.get("content"))
        row = {
            "entry_id": entry_id,
            "matched_key": None,
            "priority": _as_int(entry.get("priority")),
            "position": _as_position(entry.get("position")),
            "tokens": tokens,
            "selected": False,
            "reason": "no_match",
        }
        if not _flag(entry.get("enabled", 1)):
            row["reason"] = "disabled"
        else:
            matched = next(
                (key for key in _as_keys(entry.get("keys")) if _matches(key, text, text_norm)),
                None,
            )
            secondary = _as_keys(entry.get("secondary_keys"))
            if matched is None:
                row["reason"] = "no_match"
            elif not all(
                _matches(key, text, text_norm) for key in secondary
            ):
                row["matched_key"] = matched
                row["reason"] = "secondary_missing"
            elif used + tokens > limit:
                row["matched_key"] = matched
                row["reason"] = "budget"
            else:
                row["matched_key"] = matched
                row["selected"] = True
                row["reason"] = "matched"
                used += tokens
                selected.append(entry)
        trace.append(row)
    return selected, trace

