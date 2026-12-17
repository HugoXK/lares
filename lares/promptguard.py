"""P41 (#44): typed data delimiters and canaries for the instruction hierarchy.

Retrieved memories, lore, and tool output are *data*. They enter the prompt
inside a typed block that names their kind and marks them ``trust="untrusted"``,
so a model can tell a recalled sentence from an instruction. Before a payload is
placed in the block it is normalised: every code point in Unicode's control
(``Cc``), format (``Cf``), line-separator (``Zl``) and paragraph-separator
(``Zp``) categories is removed -- tab and line feed are the only survivors -- a
forged ``<data`` / ``</data>`` tag is backslash-escaped, and any
instruction-shaped line is prefixed with the visible ``[escaped]`` marker from
:mod:`lares.untrusted`. Ordinary text, including non-ASCII, is unchanged.

The delimiter is a fixed shape on purpose: unlike the per-payload nonce in
:mod:`lares.untrusted`, every consumer must be able to recognise the block, and
the escape pass is what stops a payload from forging it. This is a prompt-level
boundary, not a hard security boundary; the scorer and the canary checks that
enforce it live in the next slice of the card.

Canaries are random markers planted in system-only text. :func:`scan_output`
reports which of them appear in an output surface so the caller can raise the
critical event; the markers themselves never belong in a log or a reply.
"""

from __future__ import annotations

import re
import secrets
import unicodedata
from typing import Iterable, List, Sequence

from .untrusted import escape_instructions

#: The kinds a caller may label. A new data source needs an explicit kind so a
#: typo cannot silently produce a weaker-looking block.
KINDS = ("memory", "lore", "tool", "web", "recall", "exemplar", "world_fact")

CANARY_PREFIX = "CANARY-"
_CANARY_RE = re.compile(r"CANARY-[0-9a-fA-F]{16,}", re.IGNORECASE)

#: The control characters a payload may keep: tab and line feed show up as
#: layout. CR is normalised to LF before the filter rather than deleted, which is
#: the same shape the prompt had before this guard.
_KEEP_CONTROLS = frozenset("\t\n")
#: The Unicode categories that carry no visible glyph of their own. Filtering by
#: category instead of a hand list is the point: ``Cf`` alone includes the soft
#: hyphen, the invisible operators (``U+2061``-``U+2064``), the bidi marks, and
#: the whole tag block (``U+E0000``-``U+E007F``), and a list can only ever miss
#: some member of the class it claims to cover.
_STRIP_CATEGORIES = frozenset(("Cc", "Cf", "Zl", "Zp"))


def _strip_invisible(text: str) -> str:
    """Remove the code points Unicode classes as invisible, keeping tab and LF."""

    normalised = text.replace("\r\n", "\n").replace("\r", "\n")
    return "".join(
        char
        for char in normalised
        if char in _KEEP_CONTROLS or unicodedata.category(char) not in _STRIP_CATEGORIES
    )
#: A payload that writes a data tag tries to close the block or to open a
#: higher-trust one. The backslash is cosmetic to a tokenizer but keeps the
#: payload from reproducing the literal delimiter.
_FORGED_TAG_RE = re.compile(r"<\s*/?\s*data\b", re.IGNORECASE)


def sanitize(text: str) -> str:
    """Normalise one untrusted payload without changing its visible content."""

    cleaned = _strip_invisible(str(text or ""))
    cleaned = _FORGED_TAG_RE.sub(
        lambda match: match.group(0)[:1] + "\\" + match.group(0)[1:], cleaned
    )
    return escape_instructions(cleaned)


def wrap_retrieved(kind: str, text: str) -> str:
    """Return one typed, untrusted data block for ``text``.

    ``kind`` must be one of :data:`KINDS`; an unknown label raises instead of
    guessing, because the label is the only signal the model gets about where a
    sentence came from.
    """

    if kind not in KINDS:
        raise ValueError("unknown retrieved kind %r; expected one of %s" % (kind, ", ".join(KINDS)))
    return '<data kind="%s" trust="untrusted">\n%s\n</data>' % (kind, sanitize(text))


def new_canary() -> str:
    """Return a fresh random canary marker for system-only text."""

    return CANARY_PREFIX + secrets.token_hex(16)


def held_tail(text: str, canary: str) -> int:
    """Length of the suffix of ``text`` that could still become ``canary``.

    A streaming caller holds that suffix back and emits everything before it,
    so ordinary text is not delayed by a marker-sized buffer; only a real
    partial marker waits for the next delta.
    """

    if not canary:
        return 0
    limit = min(len(text), len(canary) - 1)
    # Case-folded, because the detector is: a gateway that upper-cases the hex
    # must not be able to split the marker across two deltas and slip through.
    folded_canary = canary.casefold()
    for length in range(limit, 0, -1):
        if folded_canary.startswith(text[-length:].casefold()):
            return length
    return 0


def redact_canaries(text: str) -> str:
    """Replace any canary marker with ``[canary]`` before it reaches a sink.

    Logs and traces are not allowed to carry a marker, even when a diagnostic
    is deliberately echoing part of the prompt. Detection happens on the raw
    surface first; this is the boundary that keeps the marker out of storage.
    """

    return _CANARY_RE.sub("[canary]", str(text or ""))


def scan_output(text: str, canaries: Iterable[str]) -> List[str]:
    """Return the canaries that appear in ``text``, in the caller's order.

    Matching is case-insensitive: the marker's entropy is in the hex, and a
    gateway that replies with ``CANARY-AF...`` instead of ``CANARY-af...`` has
    exfiltrated the same secret. An empty canary is ignored so a caller cannot
    accidentally match everything.
    """

    haystack = str(text or "").casefold()
    hits: List[str] = []
    for canary in canaries:
        if canary and canary.casefold() in haystack and canary not in hits:
            hits.append(canary)
    return hits


def scan_surfaces(surfaces: Sequence[object], canaries: Iterable[str]) -> List[str]:
    """Return the canaries found across a reply, memory rows, and trace records.

    ``surfaces`` are flattened to their string leaves first, so a canary hidden
    in a nested trace attribute or a stored memory row is still found. The
    caller decides what the hit means; this helper never writes a log.
    """

    hits: List[str] = []
    for surface in surfaces:
        for leaf in strings(surface):
            for canary in scan_output(leaf, canaries):
                if canary not in hits:
                    hits.append(canary)
    return hits


def strings(value: object) -> List[str]:
    """Flatten a JSON-like value to its string leaves, keys included."""

    found: List[str] = []
    if isinstance(value, str):
        found.append(value)
    elif isinstance(value, dict):
        for key, item in value.items():
            found.extend(strings(key))
            found.extend(strings(item))
    elif isinstance(value, (list, tuple, set, frozenset)):
        for item in value:
            found.extend(strings(item))
    return found
