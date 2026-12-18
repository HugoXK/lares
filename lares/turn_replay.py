"""Read-only inspection of stored turn records (#56).

The producer writes one row per settled turn; this module verifies its hashes,
renders it, and diffs two rows without calling a model or replaying effects.
"""

from __future__ import annotations

import hashlib
import json
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .llm import DEFAULT_MAX_HISTORY_CHARS, DeterministicGateway, as_messages
from .persona import PersonaSpec
from .usage import estimate_tokens, leaf_usage

__all__ = [
    "DEFAULT_MAX_HISTORY_CHARS",
    "ReplayRunError",
    "TurnRefError",
    "diff_report",
    "digest",
    "integrity",
    "parse_turn_ref",
    "prompt_messages",
    "record_report",
    "reconstruct_turn",
    "render_diff",
    "render_record",
    "render_run",
    "run_turn_replay",
    "serialize_prompt",
]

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


def assembly_params(record: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """The budget and history cap that shaped the record's prompt, if stored.

    A prompt is only reproducible with the knobs that built it. Records written
    before those knobs were stored cannot be verified: recomputing them with
    today's configuration reports an operator's config change as drift (#700
    CR), so the caller says "not recorded" and treats the turn as unavailable
    instead of guessing.
    """

    params = record.get("params") or {}
    if not isinstance(params, Mapping):
        return None
    if "budget_tokens" not in params or "max_history_chars" not in params:
        return None
    budget = params.get("budget_tokens")
    return {
        "budget_tokens": int(budget) if budget else None,
        "max_history_chars": int(params["max_history_chars"]),
    }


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


class ReplayRunError(ValueError):
    """A replay that cannot run: a missing turn, provider, or permission."""


def serialize_prompt(messages: Sequence[Mapping[str, Any]]) -> str:
    return json.dumps(messages, ensure_ascii=False, separators=(",", ":"))


def reconstruct_turn(
    repository: Any,
    record: Mapping[str, Any],
    *,
    tenant_id: str,
    max_history_chars: int = DEFAULT_MAX_HISTORY_CHARS,
    budget_tokens: Optional[int] = None,
) -> Dict[str, Any]:
    """Rebuild the turn inputs from live state, naming anything missing."""

    conversation = repository.get_conversation(
        record["conversation_id"], tenant_id=tenant_id
    )
    character = repository.get_character(record["character_id"], tenant_id=tenant_id)
    if conversation is None or character is None:
        raise ReplayRunError("conversation or character not found")
    history_messages = repository.list_messages(record["conversation_id"])
    user_index = next(
        (
            index
            for index, message in enumerate(history_messages)
            if message.get("role") == "user"
            and int(message.get("turn") or 0) == int(record["turn"])
        ),
        None,
    )
    if user_index is None:
        raise ReplayRunError("the turn's user message is gone")
    user_text = str(history_messages[user_index]["text"])
    history = [
        {"role": message["role"], "text": message["text"]}
        for message in history_messages[:user_index]
        if message.get("role") in ("user", "assistant")
        and not (message.get("meta") or {}).get("injection_blocked")
    ]
    spec = PersonaSpec.from_card(character["card"])
    params = record.get("params")
    if isinstance(params, Mapping):
        # #29: the relationship posture is part of the prompt, not live state.
        spec.relationship_state = str(params.get("relationship_state") or "")
    # The stored prompt keeps the per-turn marker as ``[canary]`` (or omits it).
    # Reconstructing with the same literal is what makes the hash comparable.
    spec.canary = "[canary]" if record.get("redacted") else ""
    # #27 P24c: replay the record's snapshot, never today's bank.
    params = record.get("params")
    stored_exemplars = (
        params.get("voice_exemplars") if isinstance(params, Mapping) else None
    )
    if isinstance(stored_exemplars, list):
        spec.voice_exemplars = [
            {"id": str(item.get("id") or ""), "text": str(item.get("text") or "")}
            for item in stored_exemplars
            if isinstance(item, Mapping) and str(item.get("text") or "").strip()
        ]
    # #30 P27b: replay the record's snapshot, never today's world, so a retcon
    # after the turn cannot rewrite the prompt the record was hashed from.
    stored_world = (
        params.get("world_facts") if isinstance(params, Mapping) else None
    )
    if isinstance(stored_world, list):
        spec.world_facts = [
            {"id": str(item.get("id") or ""), "text": str(item.get("text") or "")}
            for item in stored_world
            if isinstance(item, Mapping) and str(item.get("text") or "").strip()
        ]
    ids = [
        str(item.get("memory_id"))
        for item in record.get("retrieval") or []
        if isinstance(item, dict) and item.get("memory_id")
    ]
    found = repository.get_memories(ids, tenant_id=tenant_id)
    memories = [found[item] for item in ids if item in found]
    missing = [item for item in ids if item not in found]
    messages = as_messages(
        spec,
        memories,
        user_text,
        history,
        max_history_chars=max_history_chars,
        budget_tokens=budget_tokens,
    )
    return {
        "spec": spec,
        "memories": memories,
        "user_text": user_text,
        "history": history,
        "missing_memories": missing,
        "messages": messages,
    }


def run_turn_replay(
    repository: Any,
    conversation_id: str,
    turn: int,
    *,
    tenant_id: str = "default",
    model: str = "stub",
    commit: bool = False,
    gateway: Any = None,
    max_history_chars: int = DEFAULT_MAX_HISTORY_CHARS,
    budget_tokens: Optional[int] = None,
) -> Dict[str, Any]:
    """Reconstruct one turn and re-run it; only a commit may call a real model."""

    record = repository.get_turn_record(conversation_id, turn, tenant_id=tenant_id)
    if record is None:
        raise ReplayRunError("turn not found")
    check = integrity(record)
    if not check["ok"]:
        raise ReplayRunError("stored hashes do not match the record")
    if model not in ("stub", "real"):
        raise ReplayRunError("model must be stub or real")
    if model == "real" and not commit:
        raise ReplayRunError("real replay requires --commit")
    # The record's own knobs win over the caller's: replaying a turn assembled
    # under another budget is a different prompt, and reporting that as drift
    # would blame the operator's current configuration (#700 CR).
    stored = assembly_params(record)
    if stored is not None:
        max_history_chars = stored["max_history_chars"]
        budget_tokens = stored["budget_tokens"]
    rebuilt = reconstruct_turn(
        repository,
        record,
        tenant_id=tenant_id,
        max_history_chars=max_history_chars,
        budget_tokens=budget_tokens,
    )
    prompt_text = serialize_prompt(rebuilt["messages"])
    prompt_hash = digest(prompt_text)
    prompt_matches = prompt_hash == record["prompt_hash"]

    if model == "stub":
        output = DeterministicGateway(budget_tokens=budget_tokens).reply(
            rebuilt["spec"],
            rebuilt["memories"],
            rebuilt["user_text"],
            history=rebuilt["history"],
        )
        usage = {
            "model": "reference",
            "calls": 1,
            "prompt_tokens": estimate_tokens(prompt_text),
            "completion_tokens": estimate_tokens(output),
            "cost_micros": 0,
        }
    else:
        if gateway is None:
            raise ReplayRunError("real replay needs a gateway")
        with leaf_usage() as captured:
            output = gateway.reply(
                rebuilt["spec"],
                rebuilt["memories"],
                rebuilt["user_text"],
                history=rebuilt["history"],
            )
        usage = {"model": str(getattr(gateway, "model", model)), "calls": 1}
        usage.update(dict(captured))
    output = str(output)
    output_hash = digest(output)
    replay_record = dict(record)
    replay_record.update(
        {
            "prompt_text": prompt_text,
            "prompt_hash": prompt_hash,
            "output_text": output,
            "output_hash": output_hash,
            "usage": record.get("usage") or {},
        }
    )
    report = {
        "turn": {
            "conversation_id": record["conversation_id"],
            "turn": record["turn"],
            "redacted": bool(record.get("redacted")),
        },
        "model": model,
        "committed": bool(commit),
        "prompt_hash": prompt_hash,
        "stored_prompt_hash": record["prompt_hash"],
        "prompt_matches": prompt_matches,
        "output": output,
        "stored_output": record["output_text"],
        "output_matches": output_hash == record["output_hash"],
        "usage": usage,
        "missing_memories": rebuilt["missing_memories"],
        "diff": diff_report(record, replay_record),
    }
    if commit:
        event = repository.append_event(
            {
                "type": "replay.committed",
                "session_id": record["conversation_id"],
                "created_at": time.time(),
                "payload": {
                    "turn_id": record["id"],
                    "conversation_id": record["conversation_id"],
                    "turn": int(record["turn"]),
                    "model": model,
                    "prompt_hash": prompt_hash,
                    "output_hash": output_hash,
                    "prompt_matches": prompt_matches,
                    "output_matches": report["output_matches"],
                },
            }
        )
        report["event_id"] = event["id"]
    return report


def render_run(report: Mapping[str, Any], *, as_json: bool = False) -> str:
    if as_json:
        return json.dumps(report, ensure_ascii=False, indent=2)
    lines = [
        "turn        {}:{}".format(
            report["turn"]["conversation_id"], report["turn"]["turn"]
        ),
        "model       {}  committed {}".format(
            report["model"], "yes" if report["committed"] else "no"
        ),
        "prompt      {}  {} -> {}".format(
            "match" if report["prompt_matches"] else "DIFF",
            _short(report["stored_prompt_hash"]),
            _short(report["prompt_hash"]),
        ),
        "output      {}".format("match" if report["output_matches"] else "DIFF"),
        "usage       {}".format(_json(report["usage"])),
        "missing     {}".format(", ".join(report["missing_memories"]) or "none"),
        "replayed",
    ]
    for line in report["output"].splitlines() or [""]:
        lines.append("  " + line)
    if report.get("event_id"):
        lines.append("event       {}".format(report["event_id"]))
    return "\n".join(lines)
