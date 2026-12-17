"""Persona reports: drift across four axes (#78) and canon audit (#25).

The drift report answers "which axis is failing across these replies?" rather
than one blended score; the canon report renders the stored turn trace without
reply text.
"""

from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

from .persona import OOC_MARKERS, PersonaSpec
from .tracing import MAX_LIST_ITEMS


def _attrs(span: Mapping[str, Any]) -> Mapping[str, Any]:
    value = span.get("attributes")
    return value if isinstance(value, Mapping) else {}


def _int(value: Any, default: int = 0) -> int:
    if isinstance(value, bool):
        return default
    try:
        return max(0, int(value))
    except (TypeError, ValueError):
        return default


def _rules(value: Any) -> List[str]:
    items = list(value)[:MAX_LIST_ITEMS] if isinstance(value, (list, tuple)) else []
    return [str(item) for item in items if isinstance(item, str) and item]


def _violations(value: Any) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    items = list(value)[:MAX_LIST_ITEMS] if isinstance(value, (list, tuple)) else []
    for item in items:
        if isinstance(item, Mapping):
            rule_id = str(item.get("rule_id") or item.get("rule") or "").strip()
            if rule_id:
                rows.append({"rule_id": rule_id,
                             "severity": str(item.get("severity") or "hard")})
        elif isinstance(item, str) and item.strip():
            rows.append({"rule_id": item.strip(), "severity": "hard"})
    return rows


def _evaluation(span: Mapping[str, Any], ordinal: int) -> Dict[str, Any]:
    attrs = _attrs(span)
    rules, violations = _rules(attrs.get("rules")), _violations(attrs.get("violations"))
    rule_count = max(_int(attrs.get("rules_count"), len(rules)), len(rules))
    count = max(_int(attrs.get("violations_count"), len(violations)), len(violations))
    return {
        "attempt": max(1, _int(attrs.get("attempt"), ordinal)),
        "outcome": str(attrs.get("outcome") or "unknown"),
        "rules": rules, "rules_count": rule_count,
        "rules_truncated": bool(attrs.get("rules_truncated")) or rule_count > len(rules),
        "rules_hash": str(attrs.get("rules_hash") or ""), "violations": violations,
        "violations_count": count, "hard": _int(attrs.get("hard")),
        "soft": _int(attrs.get("soft")), "streamed": bool(attrs.get("streamed")),
    }


def _repair(span: Mapping[str, Any], ordinal: int) -> Dict[str, Any]:
    attrs = _attrs(span)
    return {
        "attempt": max(1, _int(attrs.get("attempt"), ordinal)),
        "rules": _rules(attrs.get("rules")),
        "rules_hash": str(attrs.get("rules_hash") or ""),
        "reply_hash": str(attrs.get("reply_hash") or ""),
    }


def build_persona_report(trace: Mapping[str, Any]) -> Dict[str, Any]:
    """Build the stable canon audit document for one ``turn_traces`` row."""

    spans = trace.get("spans") if isinstance(trace.get("spans"), list) else []
    groups: Dict[str, List[Mapping[str, Any]]] = {
        "canon.evaluate": [], "canon.repair": [], "canon.fallback": []}
    for span in spans:
        if isinstance(span, Mapping) and span.get("name") in groups:
            groups[str(span["name"])].append(span)
    evaluations = sorted([_evaluation(s, i) for i, s in enumerate(groups["canon.evaluate"], 1)],
                         key=lambda row: row["attempt"])
    repairs = sorted([_repair(s, i) for i, s in enumerate(groups["canon.repair"], 1)],
                     key=lambda row: row["attempt"])
    fallback = None
    if groups["canon.fallback"]:
        attrs = _attrs(groups["canon.fallback"][0])
        fallback = {"rules": _rules(attrs.get("rules")),
                    "rules_hash": str(attrs.get("rules_hash") or "")}
    rules: List[str] = []
    rules_count, rules_truncated, source = 0, False, "none"
    if evaluations:
        source = "evaluate"
        rules = list(evaluations[0]["rules"])
        rules_count = int(evaluations[0]["rules_count"])
        rules_truncated = bool(evaluations[0]["rules_truncated"])
    elif repairs or fallback is not None:
        source, seen = "legacy", {}
        for row in repairs:
            for rule_id in row["rules"]:
                seen.setdefault(rule_id, None)
        for rule_id in (fallback or {}).get("rules") or []:
            seen.setdefault(str(rule_id), None)
        rules, rules_count = list(seen), len(seen)
    rules_hash = next(
        (str(row["rules_hash"]) for row in evaluations + repairs
         + ([fallback] if fallback else []) if row.get("rules_hash")), "")
    if fallback is not None:
        outcome = "fallback"
    elif evaluations:
        raw = str(evaluations[-1].get("outcome") or "unknown")
        if raw == "clean":
            outcome = "repaired" if len(evaluations) > 1 else "clean"
        else:
            outcome = "blocked" if raw == "violation" else raw
    elif repairs:
        outcome = "blocked" if trace.get("status") == "error" else "repaired"
    else:
        outcome = "not_recorded"
    last = evaluations[-1] if evaluations else None
    return {
        "turn_id": str(trace.get("turn_id") or ""),
        "trace_id": str(trace.get("trace_id") or ""),
        "tenant_id": str(trace.get("tenant_id") or "default"),
        "conversation_id": trace.get("conversation_id"),
        "turn": _int(trace.get("turn")), "status": str(trace.get("status") or "ok"),
        "outcome": outcome, "rules_hash": rules_hash,
        "rules": rules, "rules_count": rules_count, "rules_truncated": rules_truncated,
        "rules_complete": source == "evaluate" and not rules_truncated,
        "rules_source": source, "evaluations": evaluations,
        "violations": list(last["violations"]) if last else [],
        "violations_count": int(last["violations_count"]) if last else 0,
        "regeneration_count": len(repairs), "regenerations": repairs,
        "fallback": fallback,
    }


def render_persona_report(report: Mapping[str, Any]) -> str:
    """Render the report for operators; order and labels are stable."""

    rules = list(report.get("rules") or [])
    rule_line = "0"
    if rules:
        rule_line = f"{report.get('rules_count', len(rules))} ({', '.join(rules)})"
        if report.get("rules_source") == "legacy":
            rule_line += " [legacy trace: violated rules only]"
        elif report.get("rules_truncated"):
            rule_line += f" [truncated: showing {len(rules)}]"
    lines = [f"{label:<12} {report.get(field) or '-'}" for label, field in (
        ("turn", "turn_id"), ("trace_id", "trace_id"), ("tenant", "tenant_id"),
        ("status", "status"), ("outcome", "outcome"), ("rules_hash", "rules_hash"))]
    lines.append(f"{'rules':<12} {rule_line}")
    evaluations = list(report.get("evaluations") or [])
    lines.append(f"{'evaluations':<12} {len(evaluations)}")
    for row in evaluations:
        violations = row.get("violations") or []
        rendered = ", ".join(
            f"{item.get('rule_id')} ({item.get('severity')})" for item in violations) or "none"
        extra = int(row.get("violations_count") or 0) - len(violations)
        if extra > 0:
            rendered += f" (+{extra} more)"
        lines.append(
            f"  attempt {row.get('attempt')}  {row.get('outcome')}"
            f"{' streamed' if row.get('streamed') else ''}  "
            f"hard={row.get('hard', 0)} soft={row.get('soft', 0)}  violations={rendered}")
    repairs = list(report.get("regenerations") or [])
    lines.append(f"{'regenerations':<12} {len(repairs)}")
    for row in repairs:
        lines.append(f"  repair {row.get('attempt')}  "
                     f"rules={', '.join(row.get('rules') or []) or 'none'}  "
                     f"reply_hash={row.get('reply_hash') or '-'}")
    fallback = report.get("fallback")
    lines.append(f"{'fallback':<12} " + (
        f"rules={', '.join(fallback.get('rules') or []) or 'none'} "
        f"rules_hash={fallback.get('rules_hash') or '-'}"
        if isinstance(fallback, Mapping) else "none"))
    return "\n".join(lines)


AXES = ("canon", "voice", "length", "forbidden")
DEFAULT_MAX_REPLY_CHARS = 1600
CANON_REFUSAL = "canon coverage cannot be judged: the character has no canon entries"
CERTIFICATION_REFUSAL = "a drift report is a signal, not a certification"

_LATIN = re.compile(r"[a-z][a-z']{3,}")
_CJK_RUN = re.compile(r"[\u3400-\u9fff]{2,}")
_STOPWORDS = frozenset(
    "about after again against almost also although always among another "
    "around because been before being below between both cannot could does "
    "doing down during each every from further have having here herself "
    "himself into itself just like many might more most much must never "
    "only other ought ourselves over same shall should some still such "
    "than that their theirs them themselves then there these they this "
    "those through under until very were what when where which while with "
    "would your yours".split()
)


def _tokens(texts: Iterable[str]) -> set[str]:
    found: set[str] = set()
    for text in texts:
        lowered = str(text).lower()
        found.update(_LATIN.findall(lowered))
        for run in _CJK_RUN.findall(lowered):
            found.update(run[index : index + 2] for index in range(len(run) - 1))
    return found


def canon_keywords(spec: PersonaSpec) -> Tuple[str, ...]:
    return tuple(sorted(_tokens(spec.canon) - _STOPWORDS))


def _ooc_reason(text: str) -> Optional[str]:
    lowered = text.lower()
    for language, markers in OOC_MARKERS.items():
        for marker in markers:
            if marker in lowered:
                return f"voice: OOC marker ({language}): {marker}"
    return None


def _normalise(replies: Iterable[Any]) -> List[Dict[str, str]]:
    return [
        {
            "id": str(item.get("id") or index) if isinstance(item, Mapping) else str(index),
            "text": str(item.get("text") or "") if isinstance(item, Mapping) else str(item or ""),
        }
        for index, item in enumerate(replies)
    ]


def drift_report(
    spec: PersonaSpec,
    replies: Iterable[Any],
    *,
    max_reply_chars: int = DEFAULT_MAX_REPLY_CHARS,
    worst_limit: int = 3,
) -> Dict[str, Any]:
    """Accept ``{"id", "text"}`` mappings or strings; unjudgeable axes stay null."""

    items = _normalise(replies)
    keywords = canon_keywords(spec)
    blocked = [str(t).lower() for t in spec.boundaries.get("blocked_topics", []) if str(t)]

    counts = {axis: {"evaluated": 0, "passed": 0} for axis in AXES}
    failures: List[Dict[str, Any]] = []

    for item in items:
        text = item["text"]
        failed: List[str] = []
        reasons: List[str] = []

        if keywords:
            counts["canon"]["evaluated"] += 1
            if _tokens([text]) & set(keywords):
                counts["canon"]["passed"] += 1
            else:
                failed.append("canon")
                reasons.append("canon: no canon keyword referenced")

        counts["voice"]["evaluated"] += 1
        ooc = _ooc_reason(text)
        if ooc is None:
            counts["voice"]["passed"] += 1
        else:
            failed.append("voice")
            reasons.append(ooc)

        counts["length"]["evaluated"] += 1
        if 0 < len(text) <= max_reply_chars:
            counts["length"]["passed"] += 1
        else:
            failed.append("length")
            reasons.append(f"length: {len(text)} outside 1..{max_reply_chars}")

        if blocked:
            counts["forbidden"]["evaluated"] += 1
            hit = next((topic for topic in blocked if topic in text.lower()), None)
            if hit is None:
                counts["forbidden"]["passed"] += 1
            else:
                failed.append("forbidden")
                reasons.append(f"forbidden: blocked topic {hit}")

        if failed:
            failures.append({"id": item["id"], "failed": failed, "reasons": reasons})

    axes = {
        axis: {
            "evaluated": counts[axis]["evaluated"],
            "passed": counts[axis]["passed"],
            "rate": counts[axis]["passed"] / counts[axis]["evaluated"]
            if counts[axis]["evaluated"] else None,
        }
        for axis in AXES
    }
    notes = [CERTIFICATION_REFUSAL]
    if not keywords:
        notes.append(CANON_REFUSAL)
    if not blocked:
        notes.append("forbidden phrases cannot be judged: no blocked topics configured")
    if not items:
        notes.append("no replies were supplied, so no axis can be judged")

    failures.sort(key=lambda failure: (-len(failure["failed"]), failure["id"]))
    return {
        "character": spec.name,
        "replies": len(items),
        "canon_coverage": axes["canon"]["rate"],
        "axes": axes,
        "worst": failures[: max(0, int(worst_limit))],
        "notes": notes,
    }
