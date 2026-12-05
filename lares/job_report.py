"""Operator view of the durable queue, for ``lares audit jobs`` (#58).

The scraped gauges answer "how much is waiting" for a dashboard. This answers
"what is waiting, for how long, and what gave up" for a person holding the
pager, and it is the only place that can show a wait in seconds: depth alone
cannot tell a queue that is deep from one that is stuck.
"""

from __future__ import annotations

import json
import time
from typing import Any, Dict, List, Optional

from .repository import Repository

#: States that are not backlog, but are worth naming so an operator does not
#: have to remember which of them the depth series omitted.
_KNOWN_STATES = ("pending", "running", "done", "dead")


def build_job_audit(
    repository: Repository,
    *,
    tenant_id: Optional[str] = None,
    now: Optional[float] = None,
) -> Dict[str, Any]:
    """Read depth and waits, with the age of the backlog measured at ``now``.

    ``job_aging`` returns timestamps, so the subtraction happens here: that
    keeps the repository testable with a controlled clock and keeps this
    function free of one (it takes ``now`` instead of calling ``time.time`` in
    two places and disagreeing with itself).
    """

    moment = time.time() if now is None else float(now)
    stats = repository.job_stats(tenant_id=tenant_id)
    aging = repository.job_aging(tenant_id=tenant_id)

    depth: Dict[str, int] = {}
    by_priority: Dict[str, int] = {}
    for key, value in stats.items():
        kind, separator, label = key.partition(":")
        if separator:
            if kind == "priority":
                by_priority[label] = int(value)
            # tenant:<id> is what --tenant filters; it is not depth to print.
            continue
        depth[key] = int(value)

    oldest = aging["oldest_pending"]
    return {
        "tenant": tenant_id,
        "now": moment,
        "depth": depth,
        "by_priority": by_priority,
        "pending_total": int(aging["pending_total"]),
        "oldest_pending": oldest,
        "oldest_wait_seconds": None if oldest is None else round(moment - oldest, 3),
        "dead_total": int(depth.get("dead", 0)),
    }


def _table(rows: List[List[str]], headers: List[str]) -> str:
    widths = [len(header) for header in headers]
    for row in rows:
        for index, cell in enumerate(row):
            widths[index] = max(widths[index], len(cell))
    lines = [
        "  ".join(header.ljust(widths[index]) for index, header in enumerate(headers)),
        "  ".join("-" * width for width in widths),
    ]
    for row in rows:
        lines.append(
            "  ".join(cell.ljust(widths[index]) for index, cell in enumerate(row))
        )
    return "\n".join(lines)


def render_job_audit(report: Dict[str, Any], *, as_json: bool = False) -> str:
    """Render the audit; ``--json`` is stable so two runs can be diffed."""

    if as_json:
        return json.dumps(report, indent=2, sort_keys=True)

    states = [
        state for state in _KNOWN_STATES if state in report["depth"]
    ] + sorted(state for state in report["depth"] if state not in _KNOWN_STATES)
    rows = [[state, str(report["depth"][state])] for state in states]
    if not rows:
        rows = [["(empty)", "0"]]
    lines = [_table(rows, ["state", "depth"]), ""]

    priorities = sorted(report["by_priority"], key=lambda key: int(key))
    priority_rows = [
        [key, str(report["by_priority"][key])] for key in priorities
    ] or [["-", "0"]]
    lines.append(_table(priority_rows, ["priority", "pending"]))
    lines.append("")

    wait = report["oldest_wait_seconds"]
    lines.append(
        "oldest pending wait: " + ("none (queue is empty)" if wait is None else f"{wait:.1f}s")
    )
    lines.append(f"dead letters: {report['dead_total']}")
    if report["tenant"] is not None:
        lines.append(f"tenant: {report['tenant']}")
    return "\n".join(lines)
