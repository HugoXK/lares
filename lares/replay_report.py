"""Replay coverage and redaction summary (#56).

``lares audit replay`` answers whether the stored turn records can be trusted
and replayed: how many exist, whether their hashes still match, how many were
canary-redacted, which models produced them, and -- with ``--verify`` -- whether
today's conversation, character card and relics rebuild the same prompt.

Verification is opt-in because it reads live state and assembles a prompt per
record. A missing conversation, character or user message is reported as
unavailable, never as reproducible.

The read is one page. When the table holds more rows than ``limit`` the report
says so -- ``scope.truncated``, ``status: partial`` and exit code ``3`` -- so a
partial audit can never be mistaken for a complete one.
"""

from __future__ import annotations

import json
from collections import Counter
from typing import Any, Dict, Mapping, Optional

from .turn_replay import (
    ReplayRunError,
    digest,
    integrity,
    prompt_messages,
    reconstruct_turn,
    serialize_prompt,
)

EXIT_OK = 0
EXIT_DRIFT = 1
EXIT_UNUSABLE = 2
EXIT_PARTIAL = 3

DEFAULT_LIMIT = 1000
LIMIT_CEILING = 10_000


def _recorded_budget(record: Mapping[str, Any], *, fallback: Optional[int]) -> Optional[int]:
    """The budget that produced this turn, not the one configured today.

    A record written after the budgeted assembler landed carries the budget it
    was assembled under. Using today's ``LARES_CONTEXT_BUDGET_TOKENS`` instead
    would report a config bump as replay drift, which no data change explains.
    Only records that predate the field fall back to the caller's value.
    """
    params = record.get("params")
    if isinstance(params, Mapping):
        try:
            recorded = int(params.get("budget_tokens"))
        except (TypeError, ValueError):
            recorded = 0
        if recorded > 0:
            return recorded
    return fallback


def build_replay_audit(
    repository: Any,
    *,
    tenant_id: Optional[str] = None,
    conversation_id: Optional[str] = None,
    limit: int = DEFAULT_LIMIT,
    verify: bool = False,
    budget_tokens: Optional[int] = None,
) -> Dict[str, Any]:
    page = repository.list_turn_records(
        tenant_id=tenant_id, conversation_id=conversation_id, limit=int(limit) + 1
    )
    truncated = len(page) > limit
    records = page[:limit]
    models: Counter = Counter()
    reasons: Counter = Counter()
    totals = {
        "records": len(records),
        "messages": 0,
        "prompt_chars": 0,
        "relics": 0,
        "redacted": 0,
        "empty_prompts": 0,
        "integrity_ok": 0,
        "integrity_failed": 0,
    }
    replayed = {"checked": 0, "reproducible": 0, "drifted": 0, "unavailable": 0}
    times = [float(record["created_at"]) for record in records]
    for record in records:
        check = integrity(record)
        totals["integrity_ok" if check["ok"] else "integrity_failed"] += 1
        messages = prompt_messages(record)
        if messages:
            totals["messages"] += len(messages)
            totals["prompt_chars"] += sum(len(item["content"]) for item in messages)
        else:
            totals["empty_prompts"] += 1
        totals["redacted"] += int(bool(record.get("redacted")))
        totals["relics"] += len(record.get("retrieval") or [])
        models[str((record.get("usage") or {}).get("model") or "unknown")] += 1
        if not verify:
            continue
        replayed["checked"] += 1
        try:
            rebuilt = reconstruct_turn(
                repository,
                record,
                tenant_id=str(record.get("tenant_id") or tenant_id or "default"),
                budget_tokens=_recorded_budget(record, fallback=budget_tokens),
            )
            matches = (
                digest(serialize_prompt(rebuilt["messages"])) == record["prompt_hash"]
            )
        except ReplayRunError as error:
            replayed["unavailable"] += 1
            reasons[str(error)] += 1
            continue
        if matches:
            replayed["reproducible"] += 1
        else:
            replayed["drifted"] += 1
            reason = "missing_relics" if rebuilt["missing_memories"] else "prompt_drift"
            reasons[reason] += 1
    report = {
        "scope": {
            "tenant_id": tenant_id,
            "conversation_id": conversation_id,
            "limit": int(limit),
            "records": len(records),
            "truncated": truncated,
        },
        "span": {
            "oldest": min(times) if times else None,
            "newest": max(times) if times else None,
        },
        "totals": totals,
        "models": dict(sorted(models.items())),
        "reasons": dict(sorted(reasons.items())),
        "replay": replayed if verify else None,
    }
    if totals["integrity_failed"]:
        report["status"] = "integrity_failed"
    elif verify and (replayed["drifted"] or replayed["unavailable"]):
        report["status"] = "drift"
    elif truncated:
        report["status"] = "partial"
    else:
        report["status"] = "ok"
    return report


def render_replay_audit(report: Mapping[str, Any], *, as_json: bool = False) -> str:
    if as_json:
        return json.dumps(report, ensure_ascii=False, indent=2)
    scope = report["scope"]
    totals = report["totals"]
    lines = [
        "scope       tenant {}  conversation {}  {} records{}".format(
            scope["tenant_id"] or "all",
            scope["conversation_id"] or "all",
            scope["records"],
            "  truncated at {} (more exist)".format(scope["limit"])
            if scope.get("truncated")
            else "",
        ),
        "integrity   ok {}  failed {}".format(
            totals["integrity_ok"], totals["integrity_failed"]
        ),
        "redaction   redacted {}  unredacted {}".format(
            totals["redacted"], totals["records"] - totals["redacted"]
        ),
        "prompts     {} recorded  {} empty  {} messages  {} chars".format(
            totals["records"] - totals["empty_prompts"],
            totals["empty_prompts"],
            totals["messages"],
            totals["prompt_chars"],
        ),
        "relics      {}".format(totals["relics"]),
        "models      {}".format(
            ", ".join("{} {}".format(k, v) for k, v in report["models"].items())
            or "none"
        ),
    ]
    if report["replay"] is not None:
        replay = report["replay"]
        lines.append(
            "replay      checked {}  reproducible {}  drifted {}  unavailable {}".format(
                replay["checked"],
                replay["reproducible"],
                replay["drifted"],
                replay["unavailable"],
            )
        )
    if report["reasons"]:
        lines.append(
            "reasons     {}".format(
                ", ".join("{} {}".format(k, v) for k, v in report["reasons"].items())
            )
        )
    lines.append("status      {}".format(report["status"]))
    return "\n".join(lines)


def replay_audit_exit(report: Mapping[str, Any]) -> int:
    if report["status"] == "integrity_failed":
        return EXIT_UNUSABLE
    if report["status"] == "drift":
        return EXIT_DRIFT
    if report["status"] == "partial":
        return EXIT_PARTIAL
    return EXIT_OK
