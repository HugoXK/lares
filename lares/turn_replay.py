"""Read-only inspection of stored turn records (#56).

The producer writes one row per settled turn; this module verifies its hashes,
renders it, and diffs two rows without calling a model or replaying effects.
"""

from __future__ import annotations

import hashlib
import json
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

EXIT_OK = 0
EXIT_DIFFERENT = 1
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


class TurnRefError(ValueError):
    """A malformed ``CONVERSATION_ID:TURN`` reference."""


def parse_turn_ref(value: str) -> Tuple[str, int]:
    text = str(value or "").strip()
    conversation_id, separator, turn_text = text.rpartition(":")
    if not separator or not conversation_id:
        raise TurnRefError("turn reference must be CONVERSATION_ID:TURN")
    try:
        turn = int(turn_text)
    except (TypeError, ValueError):
        raise TurnRefError("turn reference must end with an integer turn") from None
    if turn < 1:
        raise TurnRefError("turn must be a positive integer")
    return conversation_id, turn


def _first_message_difference(
    left: Sequence[Mapping[str, str]], right: Sequence[Mapping[str, str]]
) -> Optional[int]:
    for index, (before, after) in enumerate(zip(left, right)):
        if before != after:
            return index
    return min(len(left), len(right)) if len(left) != len(right) else None


def _first_text_offset(left: str, right: str) -> Optional[int]:
    limit = min(len(left), len(right))
    for index in range(limit):
        if left[index] != right[index]:
            return index
    return limit if len(left) != len(right) else None


def _short(value: Any) -> str:
    return str(value or "-")[:12]


def _persona(record: Mapping[str, Any]) -> Dict[str, Any]:
    return {
        "character_id": record.get("character_id"),
        "persona_version": record.get("persona_version"),
    }


def diff_report(left: Mapping[str, Any], right: Mapping[str, Any]) -> Dict[str, Any]:
    """Compare two records; no section is allowed to smooth another over."""

    sections: List[Dict[str, Any]] = []

    def add(
        name: str, changed: bool, summary: str, before: Any, after: Any, **extra: Any
    ) -> None:
        section = {
            "name": name,
            "changed": bool(changed),
            "summary": summary,
            "left": before,
            "right": after,
        }
        section.update(extra)
        sections.append(section)

    before_persona = _persona(left)
    after_persona = _persona(right)
    persona_changed = before_persona != after_persona
    persona_summary = "same"
    if persona_changed:
        persona_summary = "changed  persona {} -> {}".format(
            before_persona.get("persona_version") or "-",
            after_persona.get("persona_version") or "-",
        )
    add("persona", persona_changed, persona_summary, before_persona, after_persona)

    before_messages = prompt_messages(left)
    after_messages = prompt_messages(right)
    difference = _first_message_difference(before_messages, after_messages)
    prompt_changed = left.get("prompt_hash") != right.get("prompt_hash")
    prompt_summary = "same"
    if prompt_changed:
        prompt_summary = "changed  hash {} -> {}  messages {} -> {}".format(
            _short(left.get("prompt_hash")),
            _short(right.get("prompt_hash")),
            len(before_messages),
            len(after_messages),
        )
        if difference is not None:
            prompt_summary += "  first difference at #{}".format(difference)
    add(
        "prompt",
        prompt_changed,
        prompt_summary,
        left.get("prompt_hash"),
        right.get("prompt_hash"),
        left_messages=len(before_messages),
        right_messages=len(after_messages),
        first_difference=difference,
    )

    before_ids = [item["memory_id"] for item in left.get("retrieval") or [] if item.get("memory_id")]
    after_ids = [item["memory_id"] for item in right.get("retrieval") or [] if item.get("memory_id")]
    added = [item for item in after_ids if item not in before_ids]
    removed = [item for item in before_ids if item not in after_ids]
    reordered = before_ids != after_ids and sorted(before_ids) == sorted(after_ids)
    parts = []
    if added:
        parts.append("added " + ", ".join(added))
    if removed:
        parts.append("removed " + ", ".join(removed))
    if reordered:
        parts.append("reordered")
    add(
        "retrieval",
        before_ids != after_ids,
        "changed  " + "; ".join(parts) if parts else "same",
        before_ids,
        after_ids,
        added=added,
        removed=removed,
        reordered=reordered,
    )

    for name in ("params", "usage"):
        before_value = dict(left.get(name) or {})
        after_value = dict(right.get(name) or {})
        keys = [
            key
            for key in sorted(set(before_value) | set(after_value))
            if before_value.get(key) != after_value.get(key)
        ]
        add(
            name,
            bool(keys),
            "changed  keys " + ", ".join(keys) if keys else "same",
            before_value,
            after_value,
            changed_keys=keys,
        )

    before_text = str(left.get("output_text") or "")
    after_text = str(right.get("output_text") or "")
    output_changed = left.get("output_hash") != right.get("output_hash")
    offset = _first_text_offset(before_text, after_text)
    output_summary = "same"
    if output_changed:
        output_summary = "changed  hash {} -> {}  chars {} -> {}".format(
            _short(left.get("output_hash")),
            _short(right.get("output_hash")),
            len(before_text),
            len(after_text),
        )
        if offset is not None:
            output_summary += "  first difference at offset {}".format(offset)
    output_summary += "  redacted {} -> {}".format(
        "yes" if left.get("redacted") else "no",
        "yes" if right.get("redacted") else "no",
    )
    add(
        "output",
        output_changed,
        output_summary,
        left.get("output_hash"),
        right.get("output_hash"),
        first_difference=offset,
    )

    changed = [section["name"] for section in sections if section["changed"]]
    return {
        "left": _identity(left),
        "right": _identity(right),
        "sections": sections,
        "changed": changed,
        "identical": not changed,
        "integrity": {"left": integrity(left), "right": integrity(right)},
    }


def _identity(record: Mapping[str, Any]) -> Dict[str, Any]:
    return {
        "conversation_id": record.get("conversation_id"),
        "turn": record.get("turn"),
        "created_at": record.get("created_at"),
    }


def render_diff(report: Mapping[str, Any], *, as_json: bool = False) -> str:
    if as_json:
        return json.dumps(report, ensure_ascii=False, indent=2)
    left = report["left"]
    right = report["right"]
    changed = ", ".join(report["changed"])
    result = "identical" if report["identical"] else "different ({})".format(changed)
    lines = [
        "left        {}:{}".format(left.get("conversation_id"), left.get("turn")),
        "right       {}:{}".format(right.get("conversation_id"), right.get("turn")),
        "result      {}".format(result),
    ]
    lines.extend(
        "{:<11} {}".format(section["name"], section["summary"])
        for section in report["sections"]
    )
    return "\n".join(lines)
