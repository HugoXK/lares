"""Operator reporting over the usage ledger.

``lares usage report`` answers "what did one tenant spend, grouped this way?"
and ``lares audit usage`` answers "what does every tenant owe, and how much of
it is still an estimate?". Both are read-only: the price is stored on each row,
so a report never re-prices history with today's book.
"""

from __future__ import annotations

import json
import math
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from .errors import BadRequest
from .repository import _USAGE_GROUP_BY, _USAGE_GROUP_BY_HELP

GROUP_BY_CHOICES = ("model", "provider", "day", "month", "status", "character")

def parse_window(value: Optional[str], *, end_of_day: bool = False) -> Optional[float]:
    """Parse ``YYYY-MM-DD``, an ISO timestamp, or epoch seconds as UTC.

    A date-only ``--to`` includes that whole UTC day; an explicit timestamp is
    used exactly as given. ``None``/empty means an open bound.
    """

    text = str(value).strip() if value is not None else ""
    if not text:
        return None
    if len(text) == 10 and text[4] == "-" and text[7] == "-":
        try:
            parsed = datetime.strptime(text, "%Y-%m-%d").replace(tzinfo=timezone.utc)
        except ValueError as error:
            raise BadRequest(f"invalid date {text!r}: expected YYYY-MM-DD") from error
        stamp = parsed.timestamp()
        if end_of_day:
            # The repository treats ``until`` as inclusive.
            stamp += 86400.0 - 1e-6
        return stamp
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        stamp = float(text)
    except ValueError:
        pass
    else:
        if not math.isfinite(stamp):
            raise BadRequest(f"invalid timestamp {text!r}")
        return stamp
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError as error:
        raise BadRequest(
            f"invalid timestamp {value!r}: expected YYYY-MM-DD or ISO-8601"
        ) from error
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.timestamp()


def format_window(stamp: Optional[float]) -> str:
    if stamp is None:
        return "-"
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(stamp))


def _empty_totals() -> Dict[str, int]:
    return {
        "records": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "cached_tokens": 0,
        "reasoning_tokens": 0,
        "cost_micros": 0,
        "estimated_records": 0,
        "estimated_cost_micros": 0,
        "error_records": 0,
        "unbilled_records": 0,
    }


def _sum_rows(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    totals: Dict[str, Any] = _empty_totals()
    for row in rows:
        for field in _empty_totals():
            totals[field] += int(row.get(field) or 0)
    currencies = {
        str(row.get("currency") or "usd")
        for row in rows
        if int(row.get("records") or 0) or int(row.get("cost_micros") or 0)
    }
    if not currencies:
        totals["currency"] = "usd"
    elif len(currencies) == 1:
        totals["currency"] = currencies.pop()
    else:
        totals["currency"] = "mixed"
    return totals


def _ratio(part: int, whole: int) -> float:
    return round(part / whole, 6) if whole else 0.0


def _units(micros: int) -> float:
    """Render integer micros as a decimal in the row's own currency."""

    return round(int(micros) / 1_000_000.0, 6)


def _decorate(totals: Dict[str, Any]) -> Dict[str, Any]:
    value: Dict[str, Any] = dict(totals)
    value["cost"] = _units(totals["cost_micros"])
    value["estimated_cost"] = _units(totals["estimated_cost_micros"])
    value["estimated_ratio"] = _ratio(
        totals["estimated_records"], totals["records"]
    )
    return value


def _combine(raw_by_currency: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """One totals object whose cost is only present when it can be added.

    Two currencies cannot be summed into one number, so a mixed window keeps
    the per-currency totals (``totals_by_currency``) and reports ``cost`` as
    ``None`` instead of inventing a figure.
    """

    sums = _sum_rows(list(raw_by_currency.values()))
    currencies = sorted(raw_by_currency)
    value = _decorate(sums)
    value["currencies"] = currencies
    value["currency"] = (
        currencies[0] if len(currencies) == 1 else ("mixed" if currencies else "usd")
    )
    if len(currencies) > 1:
        value["cost"] = None
        value["cost_micros"] = None
        value["estimated_cost"] = None
        value["estimated_cost_micros"] = None
    return value


def _by_currency(
    rows: List[Dict[str, Any]]
) -> Dict[str, List[Dict[str, Any]]]:
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(str(row.get("currency") or "usd"), []).append(row)
    return grouped


def build_usage_report(
    repository: Any,
    *,
    tenant: str,
    since: Optional[float] = None,
    until: Optional[float] = None,
    group_by: str = "model",
) -> Dict[str, Any]:
    """Aggregate one tenant's ledger for the requested window."""

    key_name = str(group_by or "model")
    if key_name not in _USAGE_GROUP_BY:
        raise BadRequest("usage group_by must be " + _USAGE_GROUP_BY_HELP)
    tenant_id = str(tenant or "default").strip() or "default"
    raw_rows = [
        dict(row)
        for row in repository.usage_totals(
            tenant_id, since=since, until=until, group_by=key_name
        )
    ]
    grouped = _by_currency(raw_rows)
    return {
        "tenant": tenant_id,
        "since": since,
        "until": until,
        "group_by": key_name,
        "rows": [_decorate(row) for row in raw_rows],
        "totals_by_currency": {
            currency: _decorate(_sum_rows(rows))
            for currency, rows in sorted(grouped.items())
        },
        "totals": _combine(
            {
                currency: _sum_rows(rows)
                for currency, rows in grouped.items()
            }
        ),
    }


def build_usage_audit(
    repository: Any,
    *,
    since: Optional[float] = None,
    until: Optional[float] = None,
) -> Dict[str, Any]:
    """Per-tenant spend, unbilled attempts, and estimate exposure."""

    tenants = repository.list_usage_tenants(since=since, until=until)
    rows: List[Dict[str, Any]] = []
    combined: Dict[str, List[Dict[str, Any]]] = {}
    for tenant in tenants:
        buckets: Dict[str, List[Dict[str, Any]]] = {}
        for row in repository.usage_totals(
            tenant, since=since, until=until, group_by="status"
        ):
            buckets.setdefault(
                str(row.get("currency") or "usd"), []
            ).append(dict(row))
        for currency, group in sorted(buckets.items()):
            totals = _sum_rows(group)
            entry = _decorate(totals)
            entry["tenant"] = str(tenant)
            entry["currency"] = currency
            # An estimate is not a reconciliation error by itself, but this is
            # the spend that can still move when a provider invoice is
            # compared later.
            entry["unreconciled_estimated_micros"] = totals[
                "estimated_cost_micros"
            ]
            combined.setdefault(currency, []).append(totals)
            rows.append(entry)
    return {
        "since": since,
        "until": until,
        "tenants": rows,
        "totals_by_currency": {
            currency: _decorate(_sum_rows(group))
            for currency, group in sorted(combined.items())
        },
        "totals": _combine(
            {
                currency: _sum_rows(group)
                for currency, group in combined.items()
            }
        ),
    }


def _safe(value: Any, width: int = 40) -> str:
    """Keep remote-controlled labels from injecting terminal control codes."""

    text = "".join(
        character if character.isprintable() else "?"
        for character in str(value)
    )
    return text[:width]


def format_usage_report(report: Dict[str, Any]) -> str:
    lines = [
        "tenant: " + _safe(report["tenant"]),
        "window: %s .. %s"
        % (format_window(report.get("since")), format_window(report.get("until"))),
        "group-by: " + str(report["group_by"]),
        "",
        "%-24s %8s %10s %10s %11s %5s %10s %9s %8s"
        % ("group", "records", "prompt", "completion", "cost",
           "curr", "estimated", "unbilled", "errors"),
    ]
    for row in report["rows"]:
        lines.append(
            "%-24s %8d %10d %10d %11.6f %5s %10d %9d %8d"
            % (
                _safe(row["group"], 24),
                row["records"],
                row["prompt_tokens"],
                row["completion_tokens"],
                row["cost"],
                _safe(row.get("currency") or "usd", 5),
                row["estimated_records"],
                row["unbilled_records"],
                row["error_records"],
            )
        )
    for currency, totals in sorted(report.get("totals_by_currency", {}).items()):
        lines.append(
            "%-24s %8d %10d %10d %11.6f %5s %10d %9d %8d"
            % (
                "TOTAL",
                totals["records"],
                totals["prompt_tokens"],
                totals["completion_tokens"],
                totals["cost"],
                _safe(currency, 5),
                totals["estimated_records"],
                totals["unbilled_records"],
                totals["error_records"],
            )
        )
        lines.append(
            "currency=%s estimated_ratio=%0.4f estimated_cost=%.6f"
            % (
                _safe(currency, 5),
                totals["estimated_ratio"],
                totals["estimated_cost"],
            )
        )
    if not report.get("totals_by_currency"):
        # An empty window still gets one zero TOTAL line, in the default
        # currency, so an operator sees "nothing" rather than a missing block.
        lines.append(
            "%-24s %8d %10d %10d %11.6f %5s %10d %9d %8d"
            % ("TOTAL", 0, 0, 0, 0.0, "usd", 0, 0, 0)
        )
        lines.append(
            "currency=usd estimated_ratio=%0.4f estimated_cost=%.6f" % (0.0, 0.0)
        )
    return "\n".join(lines)


def format_usage_audit(audit: Dict[str, Any]) -> str:
    lines = [
        "window: %s .. %s"
        % (format_window(audit.get("since")), format_window(audit.get("until"))),
        "",
        "%-24s %8s %11s %5s %9s %10s %13s"
        % ("tenant", "records", "cost", "curr", "unbilled", "estimated",
           "estimated_cost"),
    ]
    for row in audit["tenants"]:
        lines.append(
            "%-24s %8d %11.6f %5s %9d %10d %13.6f"
            % (
                _safe(row["tenant"], 24),
                row["records"],
                row["cost"],
                _safe(row.get("currency") or "usd", 5),
                row["unbilled_records"],
                row["estimated_records"],
                row["estimated_cost"],
            )
        )
    for currency, totals in sorted(audit.get("totals_by_currency", {}).items()):
        lines.append(
            "%-24s %8d %11.6f %5s %9d %10d %13.6f"
            % (
                "TOTAL",
                totals["records"],
                totals["cost"],
                _safe(currency, 5),
                totals["unbilled_records"],
                totals["estimated_records"],
                totals["estimated_cost"],
            )
        )
        lines.append(
            "unreconciled_estimated=%.6f currency=%s"
            % (
                totals["estimated_cost"],
                _safe(currency, 5),
            )
        )
    if not audit.get("totals_by_currency"):
        lines.append(
            "%-24s %8d %11.6f %5s %9d %10d %13.6f"
            % ("TOTAL", 0, 0.0, "usd", 0, 0, 0.0)
        )
        lines.append("unreconciled_estimated=%.6f currency=usd" % 0.0)
    return "\n".join(lines)


def render(report: Dict[str, Any], *, as_json: bool) -> str:
    if as_json:
        return json.dumps(report, ensure_ascii=False, sort_keys=True)
    if "tenants" in report:
        return format_usage_audit(report)
    return format_usage_report(report)


__all__ = [
    "build_usage_audit",
    "build_usage_report",
    "format_usage_audit",
    "format_usage_report",
    "format_window",
    "parse_window",
    "render",
    "GROUP_BY_CHOICES",
]
