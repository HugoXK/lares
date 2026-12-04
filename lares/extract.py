"""Heuristic memory extraction for the reference runtime.

Production uses a model-backed extractor. This module is the deterministic
baseline: it turns first-person statements into typed relics so the API and the
benchmark can run without a model. English and CJK (Chinese/Japanese/Korean)
first-person patterns are both recognised.
"""

from __future__ import annotations

import re
from typing import Dict, List

_PATTERNS = (
    (re.compile(r"\bmy name is\b", re.IGNORECASE), "fact", 0.9),
    (re.compile(r"\bi (?:like|love|prefer|enjoy|hate)\b", re.IGNORECASE), "preference", 0.7),
    (re.compile(r"\bi (?:will|promise|am going to|plan to)\b", re.IGNORECASE), "promise", 0.8),
    (
        re.compile(
            r"\bi (?:adopted|got|bought|started|finished|visited|met|moved|changed)\b",
            re.IGNORECASE,
        ),
        "event",
        0.65,
    ),
    (re.compile(r"\bremember\b", re.IGNORECASE), "fact", 0.8),
)

_CJK_PATTERNS = (
    (re.compile(r"(?:我叫|我的名字是|我是)"), "fact", 0.9),
    (re.compile(r"我(?:最喜欢|不再喜欢|不再爱|不喜欢|讨厌|喜欢|不爱|爱|偏好)"), "preference", 0.7),
    (re.compile(r"我(?:明天|后天|下次|下周|以后|回头)?(?:会|要|打算|承诺|答应|准备)"), "promise", 0.8),
    (re.compile(r"我(?:养了|收养了|领养了|买了|搬到了|遇到了|见到了|完成了|换了|去了|开始)"), "event", 0.65),
    (re.compile(r"(?:记住|别忘了|记得)"), "fact", 0.8),
)

_SENTENCE_RE = re.compile(r"(?<=[.!?。！？；])\s*|\n+")
_FIRST_PERSON_RE = re.compile(r"\b(i|my|me|mine)\b", re.IGNORECASE)
_CJK_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uac00-\ud7af]")


def _classify(sentence: str) -> Dict[str, object]:
    """Return the best (kind, importance, confidence) for a sentence."""

    for pattern, kind, importance in _PATTERNS:
        if pattern.search(sentence):
            return {"kind": kind, "importance": importance, "confidence": 0.8}

    if _CJK_RE.search(sentence):
        for pattern, kind, importance in _CJK_PATTERNS:
            if pattern.search(sentence):
                return {"kind": kind, "importance": importance, "confidence": 0.75}

    return {"kind": "fact", "importance": 0.5, "confidence": 0.6}


def _is_first_person(sentence: str) -> bool:
    if _FIRST_PERSON_RE.search(sentence):
        return True
    if _CJK_RE.search(sentence) and "我" in sentence:
        return True
    return False


def _long_enough(sentence: str) -> bool:
    if _CJK_RE.search(sentence):
        return len(sentence) >= 4
    return len(sentence) >= 8


_CHUNK_BREAK_RE = re.compile(r"[.!?。！？；\n]+")


def _iter_chunks(text: str):
    """Yield ``(start, end)`` offsets of sentence-sized chunks in ``text``.

    The boundary regex consumes the terminators, so a chunk keeps the
    punctuation that ended it: the offset range is always an exact slice of the
    source message, which is what evidence needs.
    """

    body = text or ""
    start = 0
    for match in _CHUNK_BREAK_RE.finditer(body):
        yield start, match.end()
        start = match.end()
    if start < len(body):
        yield start, len(body)


def _trim(text: str, start: int, end: int) -> tuple:
    """Trim surrounding whitespace, keeping absolute offsets."""

    raw = text[start:end]
    lead = len(raw) - len(raw.lstrip())
    trailing = len(raw.rstrip())
    return start + lead, start + trailing


def _acceptable(sentence: str) -> bool:
    if not _long_enough(sentence):
        return False
    classified = _classify(sentence)
    if classified["confidence"] == 0.6 and not _is_first_person(sentence):
        return False
    return True


def extract_memories_with_spans(
    text: str, *, max_items: int = 5
) -> List[Dict[str, object]]:
    """Return candidates that carry the character span they came from.

    ``evidence_span`` points into the exact user message, so a stored relic can
    be traced back to the characters that produced it (P08a). The collapsed
    ``text`` stays as before for dedupe; ``evidence.text`` is the untrimmed
    slice, and its length equals ``end - start``.
    """

    body = text or ""
    results: List[Dict[str, object]] = []
    for chunk_start, chunk_end in _iter_chunks(body):
        start, end = _trim(body, chunk_start, chunk_end)
        if end <= start:
            continue
        evidence_text = body[start:end]
        sentence = " ".join(evidence_text.split()).strip()
        if not _acceptable(sentence):
            continue
        classified = _classify(sentence)
        results.append(
            {
                "kind": classified["kind"],
                "text": sentence,
                "importance": classified["importance"],
                "confidence": classified["confidence"],
                "evidence_span": {"start": start, "end": end},
                "evidence_text": evidence_text,
                "language": "cjk" if _CJK_RE.search(sentence) else "en",
            }
        )
        if len(results) >= max_items:
            break
    return results


def extract_memories(text: str, *, max_items: int = 5) -> List[Dict[str, object]]:
    """Return typed memory candidates from a user message."""

    results: List[Dict[str, object]] = []
    for raw in _SENTENCE_RE.split(text or ""):
        sentence = " ".join(raw.split()).strip()
        if not _long_enough(sentence):
            continue

        classified = _classify(sentence)
        if (
            classified["confidence"] == 0.6
            and not _is_first_person(sentence)
        ):
            continue

        results.append(
            {
                "kind": classified["kind"],
                "text": sentence,
                "importance": classified["importance"],
                "confidence": classified["confidence"],
            }
        )
        if len(results) >= max_items:
            break

    return results
