"""Deterministic PII detection and per-surface redaction.

The detectors are stdlib-only and rule-based: no model call, no network, and a
fixed answer for the same input. Each match carries the class, the span in the
*original* string, and a confidence. ``redact`` applies the versioned policy in
``policies/pii.json``: logs drop the span, traces keep its last four characters,
and exports keep the value while reporting the classes.

The module is deliberately narrower than "find all PII": it covers email,
E.164/CJK phone numbers, issuer-prefixed Luhn-valid payment cards, US SSNs, CN
resident ids (with checksum), and IBANs. One class is one value in any written
form: a card needs an issuer prefix and Luhn (Luhn alone is one in ten
permissive, so a millisecond timestamp would qualify), an SSN or a CJK phone
number may be printed with spaces or dashes, and an IBAN is the same class
whether compact, grouped in fours, or lowercase. A detector that is not here
cannot be relied on by the log/trace path, which is why the policy names the
surfaces it supports.
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple

ZERO_WIDTH = frozenset("\u200b\u200c\u200d\u2060\ufeff")

_EMAIL = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
_PHONE_E164 = re.compile(r"(?<![\w+])\+[1-9](?:[ \-]?\d){7,14}(?!\w)")
_PHONE_CN = re.compile(r"(?<!\d)1[3-9]\d(?:[ \-]?\d){8}(?!\d)")
# Card-shaped runs are gated by an issuer prefix below, not by Luhn alone: a
# 13-digit epoch-millisecond value is Luhn-valid one time in ten, and a log
# line losing its timestamp is a fidelity loss in the audit trail (#48 F1).
_CARD = re.compile(r"(?<!\d)(?:\d[ \-]?){12,18}\d(?!\d)")
#: Issuer identification numbers (IIN) of the card networks the module claims:
#: Visa 4, Mastercard 51-55 and 2221-2720, Amex 34/37, Discover 6011/65, JCB 35.
_CARD_ISSUER = re.compile(r"^(?:4|5[1-5]|2[2-7]|3[47]|6(?:011|5)|35)")
_SSN = re.compile(r"(?<!\d)\d{3}[ \-]\d{2}[ \-]\d{4}(?!\d)")
_CN_ID = re.compile(r"(?<!\d)\d{17}[\dXx](?!\d)")
# The compact and the printed (four-character group) forms are one class;
# ``_valid_iban`` already strips spaces and upcases, so the pattern in front
# of it must not reject the grouped or lowercase spelling (#48 F2).
_IBAN = re.compile(
    r"(?<![A-Za-z0-9])[A-Z]{2}\d{2}[A-Z0-9]{11,30}(?![A-Za-z0-9])",
    re.IGNORECASE,
)
_IBAN_GROUPED = re.compile(
    r"(?<![A-Za-z0-9])[A-Z]{2}\d{2}(?: [A-Z0-9]{4}){2,6}(?: [A-Z0-9]{1,3})?"
    r"(?![A-Za-z0-9])",
    re.IGNORECASE,
)
#: IBAN registry country codes and their standard lengths. A mod-97 pass on
#: its own is not enough: ``pv_`` + 16 hex has a ~1-in-700 chance of passing
#: mod-97 and used to be redacted as an IBAN (#846). A real IBAN always starts
#: with one of these country codes and has exactly that country's length.
_IBAN_LENGTHS = {
    "AD": 24, "AE": 23, "AL": 28, "AT": 20, "AZ": 28, "BA": 20,
    "BE": 16, "BG": 22, "BH": 22, "BI": 27, "BR": 29, "BY": 28,
    "CH": 21, "CR": 22, "CY": 28, "CZ": 24, "DE": 22, "DJ": 27,
    "DK": 18, "DO": 28, "EE": 20, "EG": 29, "ES": 24, "FI": 18,
    "FK": 18, "FO": 18, "FR": 27, "GA": 27, "GB": 22, "GE": 22,
    "GI": 23, "GL": 18, "GR": 27, "GT": 28, "HN": 28, "HR": 21,
    "HU": 28, "IE": 22, "IL": 23, "IQ": 23, "IS": 26, "IT": 27,
    "JO": 30, "KW": 30, "KZ": 20, "LB": 28, "LC": 32, "LI": 21,
    "LT": 20, "LU": 20, "LV": 21, "LY": 25, "MC": 27, "MD": 24,
    "ME": 22, "MK": 19, "MN": 20, "MR": 27, "MT": 31, "MU": 30,
    "NI": 28, "NL": 18, "NO": 15, "OM": 23, "PK": 24, "PL": 28,
    "PS": 29, "PT": 25, "QA": 29, "RO": 24, "RS": 22, "RU": 33,
    "SA": 24, "SC": 31, "SD": 18, "SE": 24, "SI": 19, "SK": 24,
    "SM": 27, "SO": 23, "ST": 25, "SV": 28, "TL": 23, "TN": 24,
    "TR": 26, "UA": 29, "VA": 22, "VG": 24, "XK": 20, "YE": 30,
}
#: Internal persona version ids are ``pv_`` + 16 hex. Even a suffix that
#: spells a valid 16-character IBAN (e.g. ``BE`` + 14 hex) is still an
#: opaque internal id and must not be redacted (#846).
_PV_ID = re.compile(r"(?<![A-Za-z0-9_])pv_[0-9a-fA-F]{16}(?![A-Za-z0-9_])")

_CN_WEIGHTS = (7, 9, 10, 5, 8, 4, 2, 1, 6, 3, 7, 9, 10, 5, 8, 4, 2)
_CN_CHECK = "10X98765432"

# A specific identifier outranks a card-shaped digit run when the two spans
# collide: an 18-digit CN id is Luhn-valid roughly one time in ten, and a
# government id must not be reported as a payment card.
_PRIORITY = {
    "email": 0,
    "iban": 0,
    "gov_id": 0,
    "phone": 1,
    "card": 2,
}


def _normalize(text: str) -> Tuple[str, List[int]]:
    """NFKC-fold, drop zero-width characters, and map back to the original."""

    normalized: List[str] = []
    positions: List[int] = []
    for index, char in enumerate(str(text)):
        if char in ZERO_WIDTH:
            continue
        for item in unicodedata.normalize("NFKC", char):
            normalized.append(item)
            positions.append(index)
    return "".join(normalized), positions


def _original_span(
    start: int, end: int, positions: Sequence[int], length: int
) -> Tuple[int, int]:
    if not positions:
        return 0, 0
    if start >= len(positions):
        return length, length
    return positions[start], positions[min(end, len(positions)) - 1] + 1


def _luhn(digits: str) -> bool:
    total = 0
    for index, char in enumerate(reversed(digits)):
        value = int(char)
        if index % 2:
            value *= 2
            if value > 9:
                value -= 9
        total += value
    return total % 10 == 0


def _valid_ssn(value: str) -> bool:
    # The printed form is written with either separator; the rule is about the
    # three fields, not about the punctuation between them.
    area, group, serial = re.split(r"[ \-]", value)
    return (
        area not in {"000", "666"}
        and not area.startswith("9")
        and group != "00"
        and serial != "0000"
    )


def _valid_cn_id(value: str) -> bool:
    body = value[:17]
    if not body.isdigit():
        return False
    total = sum(int(digit) * weight for digit, weight in zip(body, _CN_WEIGHTS))
    if _CN_CHECK[total % 11].upper() != value[-1].upper():
        return False
    year, month, day = int(body[6:10]), int(body[10:12]), int(body[12:14])
    return 1900 <= year <= 2100 and 1 <= month <= 12 and 1 <= day <= 31


def _valid_iban(value: str) -> bool:
    compact = value.replace(" ", "").upper()
    expected_length = _IBAN_LENGTHS.get(compact[:2])
    if expected_length is None or len(compact) != expected_length:
        return False
    rearranged = compact[4:] + compact[:4]
    try:
        numeric = "".join(str(int(char, 36)) for char in rearranged)
    except ValueError:
        return False
    return int(numeric) % 97 == 1


def _grouped_iban_spans(text: str) -> List[Tuple[int, int]]:
    """Return the span of every valid grouped IBAN in ``text``.

    A grouped IBAN may be printed with a short final group (``NL91 ABNA 0417
    1643 00``), so the pattern allows a 1-3 character tail. When the line
    continues with a word (``BE68 5390 0754 7034 EUR``), that word matches the
    tail instead, mod-97 then fails on the longer span, and ``finditer`` has
    already walked past the value, so the shorter span is never tried (#48
    N1). Validate the longest candidate, then give the tail back one group at
    a time; an IBAN whose real last group is short still validates in full.
    """

    spans: List[Tuple[int, int]] = []
    position = 0
    while True:
        match = _IBAN_GROUPED.search(text, position)
        if match is None:
            break
        start = match.start()
        candidate = match.group()
        found: Optional[Tuple[int, int]] = None
        while candidate:
            if _valid_iban(candidate):
                found = (start, start + len(candidate))
                break
            cut = candidate.rfind(" ")
            if cut <= 0:
                break
            candidate = candidate[:cut]
        if found is None:
            # Nothing valid starts here: move one character on rather than past
            # the whole greedy match, so a later IBAN inside it is still seen.
            position = start + 1
            continue
        spans.append(found)
        # Resume where the value ended, not where the greedy match ended: a
        # second IBAN printed right after the first sits inside that match.
        position = found[1]
    return spans


def _overlaps(left: Tuple[int, int], right: Tuple[int, int]) -> bool:
    return left[0] < right[1] and right[0] < left[1]


def detect(text: str, min_confidence: float = 0.0) -> List[Dict[str, Any]]:
    """Return non-overlapping detections in original-string coordinates."""

    normalized, positions = _normalize(text)
    length = len(str(text))
    found: List[Dict[str, Any]] = []

    def add(
        pii_class: str, start: int, end: int, confidence: float
    ) -> None:
        span = _original_span(start, end, positions, length)
        found.append(
            {
                "pii_class": pii_class,
                "span": span,
                "confidence": confidence,
            }
        )

    for match in _EMAIL.finditer(normalized):
        add("email", match.start(), match.end(), 0.99)
    for match in _PHONE_E164.finditer(normalized):
        add("phone", match.start(), match.end(), 0.9)
    for match in _PHONE_CN.finditer(normalized):
        add("phone", match.start(), match.end(), 0.85)
    for match in _SSN.finditer(normalized):
        if _valid_ssn(match.group()):
            add("gov_id", match.start(), match.end(), 0.92)
    for match in _CN_ID.finditer(normalized):
        if _valid_cn_id(match.group()):
            add("gov_id", match.start(), match.end(), 0.99)
    persona_ids = [
        (match.start(), match.end()) for match in _PV_ID.finditer(normalized)
    ]

    def inside_persona_id(start: int, end: int) -> bool:
        return any(
            pv_start <= start and end <= pv_end
            for pv_start, pv_end in persona_ids
        )

    for match in _IBAN.finditer(normalized):
        if _valid_iban(match.group()) and not inside_persona_id(
            match.start(), match.end()
        ):
            add("iban", match.start(), match.end(), 0.98)
    for start, end in _grouped_iban_spans(normalized):
        if not inside_persona_id(start, end):
            add("iban", start, end, 0.98)
    for match in _CARD.finditer(normalized):
        digits = re.sub(r"\D", "", match.group())
        # An all-zero run is a placeholder (``0000 0000 0000 0000``), not a
        # card, even though it satisfies Luhn; and Luhn alone is one-in-ten
        # permissive, so the issuer prefix is what makes a digit run a card.
        if (
            13 <= len(digits) <= 19
            and set(digits) != {"0"}
            and _CARD_ISSUER.match(digits)
            and _luhn(digits)
        ):
            add("card", match.start(), match.end(), 0.98)

    # A card's digit run can also look like a phone or an SSN, and a CN id can
    # be Luhn-valid. Keep one detection per span: the most confident, then the
    # more specific class, then the longer match.
    found.sort(
        key=lambda item: (
            -item["confidence"],
            _PRIORITY.get(item["pii_class"], 9),
            -(item["span"][1] - item["span"][0]),
            item["span"][0],
        )
    )
    accepted: List[Dict[str, Any]] = []
    for item in found:
        if any(_overlaps(item["span"], other["span"]) for other in accepted):
            continue
        if item["confidence"] < float(min_confidence):
            continue
        accepted.append(item)
    return sorted(accepted, key=lambda item: item["span"][0])


@lru_cache(maxsize=1)
def _policy() -> Dict[str, Any]:
    path = Path(__file__).with_name("policies") / "pii.json"
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def policy_version() -> int:
    return int(_policy().get("version") or 1)


def redact(
    text: str, surface: str, exclude: Sequence[str] = ()
) -> Tuple[str, List[str]]:
    """Apply the policy for ``surface``; return the text and the classes found.

    ``exclude`` drops whole classes from the surface: the trace surface keeps a
    tail for card/gov/IBAN while identifier-valued attributes skip the phone
    rule, because ``user_13800138000`` is an opaque handle and not a number you
    could call (#246, and the CR at 9701b989 for the new classes).
    """

    policy = _policy()["surfaces"].get(surface)
    if policy is None:
        raise ValueError("unknown PII surface %r" % surface)
    mode = policy.get("mode")
    keep = int(policy.get("keep", 4))
    minimum = float(_policy().get("min_confidence") or 0.0)
    skipped = frozenset(str(name) for name in exclude)
    detections = [
        item
        for item in detect(text, minimum)
        if item["pii_class"] not in skipped
    ]
    classes = sorted({item["pii_class"] for item in detections})
    redacted = str(text)
    for item in sorted(detections, key=lambda value: value["span"][0], reverse=True):
        start, end = item["span"]
        pii_class = item["pii_class"]
        value = redacted[start:end]
        if mode == "drop":
            replacement = "[redacted:%s]" % pii_class
        elif mode == "tail":
            replacement = (
                "[redacted:%s:%s]" % (pii_class, value[-keep:])
                if len(value) > keep
                else "[redacted:%s]" % pii_class
            )
        elif mode == "keep":
            replacement = value
        else:
            raise ValueError("unknown PII mode %r" % mode)
        redacted = redacted[:start] + replacement + redacted[end:]
    return redacted, classes

def _strings(value: Any) -> Iterator[str]:
    """Every string leaf in a decoded log record or trace, keys included."""

    if isinstance(value, str):
        yield value
    elif isinstance(value, Mapping):
        for key, item in value.items():
            yield from _strings(key)
            yield from _strings(item)
    elif isinstance(value, (list, tuple, set)):
        for item in value:
            yield from _strings(item)


def _record_timestamp(record: Mapping[str, Any]) -> Any:
    timestamp = record.get("ts")
    if timestamp is None:
        timestamp = record.get("created_at")
    return timestamp


def scan_records(
    records: Iterable[Any],
    *,
    min_confidence: float = 0.0,
    since: Any = None,
) -> Dict[str, Any]:
    """Count residual detections in already-emitted records.

    A record is a decoded JSON value when possible; a bare line is scanned as
    text. Only counts are returned, never the match or the surrounding field:
    a scanner run by an operator must not become another place PII is printed.

    With ``since``, only records whose top-level ``ts`` (falling back to
    ``created_at``) is at or after the inclusive bound are scanned. Timestamps
    accept epoch seconds and ISO-8601 strings. A record without either field
    (including a bare non-JSON line) cannot be placed in the window and is
    skipped; a present but malformed timestamp raises ``BadRequest``.
    """

    from .usage_report import parse_window

    since_stamp = parse_window(since) if since is not None else None
    counts: Dict[str, int] = defaultdict(int)
    records_seen = 0
    for record in records:
        if isinstance(record, str) and record.strip():
            try:
                record = json.loads(record)
            except (TypeError, ValueError):
                pass
        if since_stamp is not None:
            timestamp = (
                _record_timestamp(record) if isinstance(record, Mapping) else None
            )
            if timestamp is None or (
                isinstance(timestamp, str) and not timestamp.strip()
            ):
                continue
            stamp = parse_window(timestamp)
            if stamp is None or stamp < since_stamp:
                continue
        records_seen += 1
        for text in _strings(record):
            for item in detect(text, min_confidence):
                counts[item["pii_class"]] += 1
    return {
        "records": records_seen,
        "total": sum(counts.values()),
        "residual": dict(sorted(counts.items())),
    }


def scan_lines(
    lines: Iterable[str],
    *,
    min_confidence: float = 0.0,
    since: Any = None,
) -> Dict[str, Any]:
    return scan_records(
        (line for line in lines if line.strip()),
        min_confidence=min_confidence,
        since=since,
    )




def evaluate_corpora(
    positive_path: str, benign_path: str
) -> Dict[str, Any]:
    """Measure per-class recall and false-positive rate on committed corpora."""

    expected: Dict[str, int] = defaultdict(int)
    hits: Dict[str, int] = defaultdict(int)
    positives = 0
    with open(positive_path, "r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            text = str(row.get("text") or "")
            wanted = [str(item) for item in row.get("classes") or []]
            found = {item["pii_class"] for item in detect(text)}
            positives += 1
            for pii_class in wanted:
                expected[pii_class] += 1
                if pii_class in found:
                    hits[pii_class] += 1

    benign = 0
    false_positives = 0
    with open(benign_path, "r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            benign += 1
            if detect(str(row.get("text") or "")):
                false_positives += 1

    recall = {
        pii_class: (hits[pii_class] / expected[pii_class])
        for pii_class in sorted(expected)
    }
    return {
        "positives": positives,
        "benign": benign,
        "recall": recall,
        "recall_floor": 0.95,
        "recall_ok": all(value >= 0.95 for value in recall.values()),
        "false_positives": false_positives,
        "fpr": (false_positives / benign) if benign else 0.0,
        "fpr_ceiling": 0.02,
        "fpr_ok": (false_positives / benign) < 0.02 if benign else True,
    }
