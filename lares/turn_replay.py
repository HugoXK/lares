"""Read-only inspection of stored turn records (#56).

The producer writes one ``turn_records`` row per settled model turn. This
module verifies the stored hashes and renders a record, so a support session
can see exactly what was sent without calling a model or replaying side
effects. ``replay diff`` is the next slice.
"""

from __future__ import annotations

import hashlib
import json
import time
from typing import Any, Dict, List, Mapping

EXIT_OK = 0
EXIT_UNUSABLE = 2


def digest(text: str) -> str:
    return hashlib.sha256(str(text).encode("utf-8")).hexdigest()


def integrity(record: Mapping[str, Any]) -> Dict[str, Any]:
    """Recompute the hashes over the stored (possibly redacted) text."""

    prompt_ok = digest(record.get("prompt_text") or "") == record.get("prompt_hash")
    output_ok = digest(record.get("output_text") or "") == record.get("output_hash")
    return {"prompt": prompt_ok, "output": output_ok, "ok": prompt_ok and output_ok}


def prompt_messages(record: Mapping[str, Any]) -> List[Dict[str, str]]:
    try:
        value = json.loads(record.get("prompt_text") or "[]")
    except (TypeError, ValueError):
        return []
    if not isinstance(value, list):
        return []
    return [
        {"role": str(item.get("role") or ""), "content": str(item.get("content") or "")}
        for item in value
        if isinstance(item, dict)
    ]


def record_report(record: Mapping[str, Any]) -> Dict[str, Any]:
    return {
        "record": dict(record),
        "integrity": integrity(record),
        "messages": prompt_messages(record),
    }


def _retrieval_ids(record: Mapping[str, Any]) -> List[str]:
    return [
        str(item.get("memory_id"))
        for item in record.get("retrieval") or []
        if isinstance(item, dict) and item.get("memory_id")
    ]


def _format_time(value: Any) -> str:
    try:
        return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(float(value)))
    except (TypeError, ValueError, OverflowError):
        return "-"


def _json(value: Any) -> str:
    return json.dumps(
        value if value is not None else {}, ensure_ascii=False, sort_keys=True
    )


def render_record(report: Mapping[str, Any], *, as_json: bool = False) -> str:
    if as_json:
        return json.dumps(report, ensure_ascii=False, indent=2)
    record = report["record"]
    check = report["integrity"]
    lines = [
        "turn        {}:{}".format(record.get("conversation_id"), record.get("turn")),
        "character   {}".format(record.get("character_id") or "-"),
        "created     {}".format(_format_time(record.get("created_at"))),
        "tenant      {}".format(record.get("tenant_id") or "-"),
        "user        {}".format(record.get("user_id") or "-"),
        "redacted    {}".format("yes" if record.get("redacted") else "no"),
        "integrity   prompt {}  output {}".format(
            "ok" if check["prompt"] else "MISMATCH",
            "ok" if check["output"] else "MISMATCH",
        ),
        "params      {}".format(_json(record.get("params"))),
        "usage       {}".format(_json(record.get("usage"))),
        "retrieval   {}".format(", ".join(_retrieval_ids(record)) or "none"),
        "prompt",
    ]
    messages = report["messages"]
    if not messages:
        lines.append("  (stored prompt is not a message list)")
    for index, message in enumerate(messages):
        lines.append("  [{}] {}".format(index, message["role"] or "?"))
        for line in message["content"].splitlines() or [""]:
            lines.append("    " + line)
    lines.append("output")
    for line in str(record.get("output_text") or "").splitlines() or [""]:
        lines.append("  " + line)
    return "\n".join(lines)
