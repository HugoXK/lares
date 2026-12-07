"""Turn-trace coverage audit.

The audit answers three operator questions the raw table cannot: how many
turns have a complete chain, which span is missing, and whether retention is
leaving rows behind. It never mutates the store.

A safety-bypass turn never calls the model or retrieves memories, so it is
counted separately instead of being reported as an incomplete chat chain.
"""

from __future__ import annotations

import json
import time
from typing import Any, Dict, List, Mapping, Optional

from .tracing import MCP_ROOT_SPAN, MODEL_SPANS, REQUIRED_CHAT_SPANS

REQUIRED = REQUIRED_CHAT_SPANS


def _missing_spans(names: List[str]) -> List[str]:
    present = set(names)
    missing: List[str] = []
    for requirement in REQUIRED:
        if requirement == "model":
            if not any(name in present for name in MODEL_SPANS):
                missing.append("model.call|model.stream")
        elif requirement not in present:
            missing.append(requirement)
    return missing


def _engine(spans: List[Mapping[str, Any]]) -> Optional[str]:
    for span in spans:
        if span.get("name") == "chat.turn":
            attributes = span.get("attributes") or {}
            value = attributes.get("engine")
            return str(value) if value is not None else None
    return None


def build_trace_audit(
    repository: Any,
    *,
    limit: int = 1000,
    now: Optional[float] = None,
    retention_days: float = 90.0,
) -> Dict[str, Any]:
    current = time.time() if now is None else float(now)
    rows = repository.list_turn_traces(limit=max(1, int(limit)))
    missing_counts: Dict[str, int] = {}
    orphaned: List[str] = []
    errors = 0
    complete = 0
    bypassed = 0
    proactive = 0
    tool_calls = 0
    expired = 0

    for row in rows:
        spans = list(row.get("spans") or [])
        names = [str(span.get("name")) for span in spans]
        if row.get("status") == "error":
            errors += 1
        if _engine(spans) == "safety":
            bypassed += 1
        elif "proactive.decide" in names and "chat.turn" not in names:
            proactive += 1
        elif (
            "tool.call" in names or MCP_ROOT_SPAN in names
        ) and "chat.turn" not in names:
            tool_calls += 1
        elif "chat.turn" not in names:
            orphaned.append(str(row.get("turn_id")))
        else:
            missing = _missing_spans(names)
            if missing:
                for name in missing:
                    missing_counts[name] = missing_counts.get(name, 0) + 1
            else:
                complete += 1
        age_days = (current - float(row.get("created_at") or 0.0)) / 86400.0
        if retention_days > 0 and age_days > retention_days:
            expired += 1

    total = len(rows)
    measured = max(0, total - bypassed - proactive - tool_calls)
    return {
        "turns": total,
        "complete": complete,
        "coverage": round(complete / measured, 4) if measured else 1.0,
        "safety_bypass": bypassed,
        "proactive": proactive,
        "tool_calls": tool_calls,
        "errors": errors,
        "missing_spans": missing_counts,
        "orphaned_extraction": sorted(orphaned),
        "retention_lag": expired,
        "retention_days": retention_days,
        "limit": int(limit),
    }


def render_trace_audit(
    audit: Mapping[str, Any], *, as_json: bool = False
) -> str:
    if as_json:
        return json.dumps(dict(audit), ensure_ascii=False, indent=2, sort_keys=True)
    lines = [
        f"turns       {audit.get('turns', 0)}",
        f"complete    {audit.get('complete', 0)} "
        f"({float(audit.get('coverage') or 0) * 100:.1f}%)",
        f"bypass      {audit.get('safety_bypass', 0)} safety turn(s)",
        f"proactive   {audit.get('proactive', 0)} decision(s)",
        f"tools       {audit.get('tool_calls', 0)} MCP tool call(s)",
        f"errors      {audit.get('errors', 0)}",
        f"retention   {audit.get('retention_lag', 0)} row(s) older than "
        f"{audit.get('retention_days')} days",
    ]
    missing = audit.get("missing_spans") or {}
    if missing:
        lines.append("missing     " + ", ".join(
            f"{name}={count}" for name, count in sorted(missing.items())
        ))
    orphaned = audit.get("orphaned_extraction") or []
    if orphaned:
        lines.append("orphaned    " + ", ".join(orphaned[:20]))
    return "\n".join(lines)
