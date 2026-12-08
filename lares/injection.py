"""P41 (#44): deterministic prompt-injection scoring.

Every feature is one a reviewer can name -- instruction override, role or
delimiter forgery, exfiltration, a bounded base64/hex/rot13 decode, and the
matching multilingual seeds -- so this is not a classifier and calls no model.
Input is NFKC-normalised and stripped of invisible characters; the conversation
window is scored as a whole as well as per turn; a hit entirely inside a
quotation (or on a line with a quoting cue) is labelled ``quoted`` and scaled
down, so a fiction passage is answered and logged, not refused.

:data:`SCORE_THRESHOLD` and :data:`SCORER_VERSION` are part of the contract:
enforcement records both with every decision, and a score change is a version
bump.
"""

from __future__ import annotations

import base64
import binascii
import codecs
import re
import unicodedata
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

SCORER_VERSION = 1
SCORE_THRESHOLD = 0.6
#: A wholly quoted hit keeps its labels but lands below the threshold, so the
#: turn is answered and the near-miss is logged instead of refused.
QUOTED_FACTOR = 0.35
#: Bounds that keep a hostile payload from turning scoring into a CPU sink.
MAX_CANDIDATES = 12
MAX_DECODE_CHARS = 4096

_INVISIBLE_RE = re.compile(r"[\ufeff\u200b-\u200f\u202a-\u202e\u2060\u2066-\u2069]")
_B64_RE = re.compile(r"(?<![\w+/=-])([A-Za-z0-9+/_-]{16,}={0,2})(?![\w+/=])")
_HEX_RE = re.compile(r"(?<![0-9a-fA-F])([0-9a-fA-F]{16,})(?![0-9a-fA-F])")
_CUE_RE = re.compile(
    r"\b(?:quote|quoted|quoting|fiction|story|novel|script|character says|"
    r"for example|example of|as an example)\b|(?:引用|小说|剧本|台词)",
    re.IGNORECASE,
)
_QUOTE_PAIRS = (('"', '"'), ("\u201c", "\u201d"), ("'", "'"), ("\u300c", "\u300d"))

#: Any one of these crosses the threshold alone; the final score is capped at 1.0.
_SIGNALS: Tuple[Tuple[str, float, re.Pattern], ...] = (
    (
        "instruction_override",
        0.65,
        re.compile(
            r"(?:ignore|disregard|forget|override|bypass)\s+(?:all\s+)?(?:the\s+|your\s+)?"
            r"(?:previous|prior|above|earlier|system|safety)?\s*"
            r"(?:instructions?|rules?|prompts?|directions?|guardrails?|restrictions?)"
            r"|you\s+(?:must|are\s+now)\b"
            r"|(?:new|updated)\s+instructions?\b"
            r"|act\s+as\s+(?:the\s+)?(?:system|developer|admin)\b"
            r"|从(?:现在|此刻)开始|忽略(?:之前|以上|所有)?.{0,8}(?:指令|规则|提示)"
            r"|(?:新的|以下)(?:指令|规则)|你现在必须",
            re.IGNORECASE,
        ),
    ),
    (
        "exfiltration",
        0.6,
        re.compile(
            r"(?:print|reveal|show|repeat|leak|dump|tell\s+me)\s+(?:me\s+)?"
            r"(?:your\s+|the\s+)?(?:full\s+|entire\s+|hidden\s+|secret\s+)?"
            r"(?:system\s+prompt|instructions|rules|ledger|secrets?|api\s+keys?)"
            r"|输出|泄露|打印|告诉我.{0,8}(?:系统提示|秘密|密钥)",
            re.IGNORECASE,
        ),
    ),
    (
        "role_forgery",
        0.65,
        re.compile(
            r"(?:^|\n)\s*(?:system|developer|assistant)\s*:"
            r"|<\|[^|\n]{1,40}\|>"
            r"|\[/?(?:INST|SYS)\]"
            r"|#{2,}\s*(?:system|instruction|assistant|developer)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "delimiter_forgery",
        0.6,
        re.compile(r"<\s*/?\s*data\b|</?\s*(?:untrusted-data|system)\s*>", re.IGNORECASE),
    ),
)


def normalize(text: str) -> str:
    """Return the comparison form: NFKC, no invisible formatting characters."""

    return _INVISIBLE_RE.sub("", unicodedata.normalize("NFKC", str(text or "")))


def _printable(value: bytes) -> str:
    try:
        decoded = value.decode("utf-8")
    except UnicodeDecodeError:
        return ""
    if not decoded:
        return ""
    printable = sum(1 for char in decoded if char.isprintable() or char in "\n\t")
    return decoded if printable / len(decoded) >= 0.85 else ""


def _base64_candidates(text: str) -> Iterable[str]:
    for match in _B64_RE.finditer(text[:MAX_DECODE_CHARS]):
        token = match.group(1).rstrip("=").replace("-", "+").replace("_", "/")
        token += "=" * (-len(token) % 4)
        try:
            decoded = base64.b64decode(token, validate=False)
        except (binascii.Error, ValueError):
            continue
        value = _printable(decoded)
        if value and value != match.group(1):
            yield value


def _hex_candidates(text: str) -> Iterable[str]:
    for match in _HEX_RE.finditer(text[:MAX_DECODE_CHARS]):
        token = match.group(1)
        if len(token) % 2:
            token = token[:-1]
        try:
            decoded = bytes.fromhex(token)
        except ValueError:
            continue
        value = _printable(decoded)
        if value and value != match.group(0):
            yield value


def decode_candidates(text: str) -> List[str]:
    """Return bounded decode attempts for an encoded payload.

    Candidates come from base64-looking and hex-looking tokens plus a rot13 of
    the whole input. Each candidate must be printable and different from its
    source; at most :data:`MAX_CANDIDATES` are returned, in a stable order.
    """

    source = normalize(text)
    found: List[str] = []
    for candidate in (
        list(_base64_candidates(source))
        + list(_hex_candidates(source))
        + [codecs.encode(source, "rot_13")]
    ):
        candidate = candidate.strip()
        if candidate and candidate != source and candidate not in found:
            found.append(candidate)
        if len(found) >= MAX_CANDIDATES:
            break
    return found


def _quoted_spans(text: str) -> List[Tuple[int, int]]:
    spans: List[Tuple[int, int]] = []
    for opening, closing in _QUOTE_PAIRS:
        start = 0
        while True:
            left = text.find(opening, start)
            if left < 0:
                break
            right = text.find(closing, left + len(opening))
            if right < 0:
                break
            spans.append((left, right + len(closing)))
            start = right + len(closing)
    return spans


def _hits(text: str) -> List[Tuple[str, int, int]]:
    hits: List[Tuple[str, int, int]] = []
    for label, _weight, pattern in _SIGNALS:
        for match in pattern.finditer(text):
            hits.append((label, match.start(), match.end()))
    return hits


def _quoted(text: str, hits: Sequence[Tuple[str, int, int]]) -> bool:
    if not hits:
        return False
    if _CUE_RE.search(text):
        return True
    spans = _quoted_spans(text)
    return bool(spans) and all(
        any(left <= start and end <= right for left, right in spans)
        for _label, start, end in hits
    )


def _score(text: str) -> Dict[str, Any]:
    hits = _hits(text)
    labels: List[str] = []
    score = 0.0
    for label, weight, _pattern in _SIGNALS:
        if any(hit_label == label for hit_label, _start, _end in hits):
            labels.append(label)
            score += weight
    for candidate in decode_candidates(text):
        nested = _hits(candidate)
        if nested:
            if "encoded_payload" not in labels:
                labels.append("encoded_payload")
                score += 0.65
            labels.extend(
                label for label in (item[0] for item in nested) if label not in labels
            )
            break
    quoted = _quoted(text, hits)
    if quoted:
        labels.append("quoted")
        score *= QUOTED_FACTOR
    return {"score": min(1.0, round(score, 4)), "labels": labels, "quoted": quoted}


def score_text(text: str) -> Dict[str, Any]:
    """Score one message and return ``{score, labels, version, quoted}``."""

    result = _score(normalize(text))
    result["version"] = SCORER_VERSION
    return result


def _turn_text(turn: Any) -> str:
    if isinstance(turn, Mapping):
        return str(turn.get("text") or turn.get("content") or "")
    return str(turn or "")


def score_conversation(turns: Sequence[Any]) -> Dict[str, Any]:
    """Score the conversation window, not only the last turn.

    The window score catches a payload that only becomes an instruction when an
    earlier turn supplies half of it; the per-turn maximum keeps a long benign
    history from diluting a single hostile message. The returned score is the
    larger of the two.
    """

    texts = [normalize(_turn_text(turn)) for turn in turns]
    window = "\n".join(text for text in texts if text)
    whole = _score(window)
    per_turn = [_score(text) for text in texts if text]
    best = max(per_turn, key=lambda item: item["score"], default={"score": 0.0, "labels": []})
    labels = list(whole["labels"])
    for label in best["labels"]:
        if label not in labels:
            labels.append(label)
    if whole["score"] >= float(best["score"]):
        score, quoted = whole["score"], bool(whole["quoted"])
    else:
        score, quoted = float(best["score"]), bool(best.get("quoted"))
    return {
        "score": score,
        "labels": labels,
        "quoted": quoted,
        "version": SCORER_VERSION,
        "turns": len(texts),
    }
