"""Deterministic do-not-remember pattern primitives (P17 / #20).

Normalising a rule, matching it on token boundaries, and advising when it is too
broad. No model call or network round trip happens here, so a provider outage
cannot change whether a rule matches.
"""

from __future__ import annotations

from typing import Optional, Set

from .memory import tokens

# Configuration, not a document: bound it so a client cannot write an unbounded rule.
MAX_PATTERN_LENGTH = 200

# Audit policy tags, versioned so a later score change is distinguishable.
PATTERN_POLICY = "do-not-remember"
PATTERN_POLICY_VERSION = "1"

# Accepted but flagged, since it would suppress nearly all later facts.
_BROAD_WORDS = frozenset({"all", "anything", "every", "everything", "my", "the", "you"})


def normalize_pattern(text: str) -> str:
    """Case-fold and collapse whitespace so matching is deterministic."""

    return " ".join(str(text or "").casefold().split())


def pattern_tokens(pattern: str) -> Set[str]:
    """Content tokens of a pattern (shared stemmer with retrieval)."""

    return set(tokens(normalize_pattern(pattern)))


def pattern_matches(pattern: str, text: str) -> bool:
    """Every content token of ``pattern`` occurs in ``text`` (``tea`` ≠ ``teapot``)."""

    wanted = pattern_tokens(pattern)
    return bool(wanted) and wanted <= set(tokens(text))


def pattern_warning(pattern: str) -> Optional[str]:
    """Warning for a probably-too-broad pattern; never blocks the write."""

    normalized = normalize_pattern(pattern)
    if normalized in _BROAD_WORDS:
        return "pattern is a common word and may suppress unrelated memories"
    content = pattern_tokens(normalized)
    if not content:
        return "pattern has no searchable words"
    if len(content) == 1:
        word = next(iter(content))
        if len(word) <= 4 and len(normalized) <= 4:
            return "single short token is likely to match unrelated memories"
    return None
