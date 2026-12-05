"""Deterministic Stripe metered-usage export over the ledger.

The export is a file, not a network call: an operator (or a billing worker)
posts each ``events`` entry to Stripe's ``/v1/billing/meter_events`` endpoint.
One event is keyed by ``(tenant, UTC month)`` and carries the stored micro-cost,
so retries are deduplicated by ``identifier`` and a report never re-prices
history.

Costs are integer micros in the currency stamped on each ledger row by the
effective-dated price book. A Stripe meter bills a single currency, so an
export window that mixes currencies is refused rather than converted with an
invented FX rate; the operator must split or convert the ledger first.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from .errors import BadRequest

EXPORT_PROVIDER = "stripe"
EXPORT_VERSION = 1
EXPORT_CURRENCY = "usd"
DEFAULT_EVENT_NAME = "lares_usage"


def load_customer_map(path: str) -> Dict[str, str]:
    """Read ``{"tenant": "cus_..."}`` from a JSON file."""

    try:
        with open(path, "r", encoding="utf-8") as handle:
            value = json.load(handle)
    except (OSError, ValueError) as error:
        raise BadRequest(f"cannot read customer map {path!r}: {error}") from error
    if not isinstance(value, dict):
        raise BadRequest("customer map must be a JSON object of tenant -> customer id")
    mapping: Dict[str, str] = {}
    for tenant, customer in value.items():
        text = str(customer or "").strip()
        if not text:
            raise BadRequest(f"customer map entry {tenant!r} is empty")
        mapping[str(tenant)] = text
    return mapping


def meter_identifier(tenant: str, period: str, event_name: str) -> str:
    """Stable idempotency key for one (tenant, period) meter event."""

    digest = hashlib.sha256(
        ("\x1f".join((event_name, tenant, period))).encode("utf-8")
    ).hexdigest()[:40]
    return "lares-usage-" + digest


def _period_bounds(period: str) -> Tuple[int, int]:
    """First second of ``period`` and of the month after it (UTC)."""

    try:
        year_text, month_text = period.split("-", 1)
        year, month = int(year_text), int(month_text)
        if not 1 <= month <= 12:
            raise ValueError("month out of range")
        start = datetime(year, month, 1, tzinfo=timezone.utc)
        if month == 12:
            end = datetime(year + 1, 1, 1, tzinfo=timezone.utc)
        else:
            end = datetime(year, month + 1, 1, tzinfo=timezone.utc)
    except (TypeError, ValueError) as error:
        raise BadRequest(f"invalid usage period {period!r}") from error
    return int(start.timestamp()), int(end.timestamp())


def _period_end(period: str) -> int:
    return _period_bounds(period)[1]


def _month_of(moment: float) -> str:
    stamp = datetime.fromtimestamp(float(moment), tz=timezone.utc)
    return f"{stamp.year:04d}-{stamp.month:02d}"


def _describe(moment: float) -> str:
    return datetime.fromtimestamp(float(moment), tz=timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )


def _require_whole_months(
    since: Optional[float], until: Optional[float]
) -> None:
    """Refuse a window that does not cover whole UTC months.

    A meter event is keyed on ``(tenant, month)`` and its value is that month's
    stored cost, so a partial window emits the same ``identifier`` with a
    different amount: Stripe deduplicates the retry and the difference is
    silently lost. A month that has not finished yet is handled separately, in
    ``build_stripe_export``: its total is still growing, so it is reported as a
    reconciliation row with no meter event rather than billed under the
    whole-month identifier.
    """

    if since is not None:
        month = _month_of(since)
        start = _period_bounds(month)[0]
        if float(since) != float(start):
            raise BadRequest(
                "usage export window must cover whole UTC months: "
                f"--from {_describe(since)} is not the first second of "
                f"{month} ({month}-01T00:00:00Z)"
            )
    if until is not None:
        month = _month_of(until)
        end = _period_bounds(month)[1]
        if not end - 1 <= float(until) < end:
            raise BadRequest(
                "usage export window must cover whole UTC months: "
                f"--to {_describe(until)} is not the last second of {month}"
            )


def _canonical(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def _checksum(document: Dict[str, Any]) -> str:
    # Every field but the checksum itself: ``events`` is the part that is
    # actually posted to Stripe, so a manifest that skipped it would let an
    # edited amount pass this check.
    payload = {
        key: value for key, value in document.items() if key != "checksum"
    }
    return "sha256:" + hashlib.sha256(_canonical(payload)).hexdigest()


def verify_stripe_export(document: Dict[str, Any]) -> bool:
    """Recompute the manifest checksum; false means the file was edited."""

    if not isinstance(document, dict):
        return False
    try:
        expected = str(document.get("checksum") or "")
        computed = _checksum(document)
    except (KeyError, TypeError, ValueError):
        return False
    return bool(expected) and expected == computed


def _units(micros: int) -> float:
    """Render integer micros as a decimal in the document currency."""

    return round(int(micros) / 1_000_000.0, 6)


def build_stripe_export(
    repository: Any,
    *,
    since: Optional[float] = None,
    until: Optional[float] = None,
    customer_map: Optional[Dict[str, str]] = None,
    event_name: str = DEFAULT_EVENT_NAME,
    now: Optional[float] = None,
) -> Dict[str, Any]:
    """Aggregate the window into one billable event per finished tenant-month.

    A month that has not ended yet (``period`` of ``now``) has a partial total,
    so it becomes a reconciliation row with ``identifier``/``customer_id`` left
    unset, is listed in ``unfinished_periods`` and emits no meter event: the
    whole-month identifier must only ever carry the finished total.
    """

    _require_whole_months(since, until)
    name = str(event_name or DEFAULT_EVENT_NAME).strip() or DEFAULT_EVENT_NAME
    customers = dict(customer_map or {})
    current = int(now if now is not None else datetime.now(timezone.utc).timestamp())
    rows: List[Dict[str, Any]] = []
    events: List[Dict[str, Any]] = []
    missing: List[str] = []
    unfinished: List[Dict[str, str]] = []
    zero_cost = 0
    currencies: set = set()
    totals = {
        "records": 0,
        "cost_micros": 0,
        "estimated_records": 0,
        "estimated_cost_micros": 0,
        "unbilled_records": 0,
    }

    for tenant in repository.list_usage_tenants(since=since, until=until):
        tenant_id = str(tenant)
        buckets = repository.usage_totals(
            tenant_id, since=since, until=until, group_by="month"
        )
        for bucket in buckets:
            period = str(bucket.get("group") or "")
            currency = str(bucket.get("currency") or EXPORT_CURRENCY)
            cost_micros = int(bucket.get("cost_micros") or 0)
            records = int(bucket.get("records") or 0)
            # A bucket with rows belongs in the declared currency even when it
            # is worth nothing: a zero-cost gbp row still appears in `rows`, so
            # an export that declared usd would disagree with its own rows.
            # Gating on cost let exactly that document through.
            if records > 0:
                currencies.add(currency)
            row: Dict[str, Any] = {
                "tenant": tenant_id,
                "period": period,
                "currency": currency,
                "cost_micros": cost_micros,
                "cost": _units(cost_micros),
                "records": records,
                "estimated_records": int(bucket.get("estimated_records") or 0),
                "unbilled_records": int(bucket.get("unbilled_records") or 0),
                "customer_id": None,
                "identifier": None,
            }
            totals["records"] += row["records"]
            totals["cost_micros"] += cost_micros
            totals["estimated_records"] += row["estimated_records"]
            totals["estimated_cost_micros"] += int(
                bucket.get("estimated_cost_micros") or 0
            )
            totals["unbilled_records"] += row["unbilled_records"]

            if period == _month_of(current) and current < _period_end(period):
                # The month is still running: this total is partial and would
                # collide with the finished month's identifier.
                unfinished.append({"tenant": tenant_id, "period": period})
                rows.append(row)
                continue

            customer = customers.get(tenant_id)
            if cost_micros <= 0:
                # Nothing to bill; keep the reconciliation row but emit no event.
                zero_cost += 1
                rows.append(row)
                continue
            if not customer:
                if tenant_id not in missing:
                    missing.append(tenant_id)
                rows.append(row)
                continue
            identifier = meter_identifier(tenant_id, period, name)
            timestamp = min(_period_end(period), current)
            row["customer_id"] = customer
            row["identifier"] = identifier
            rows.append(row)
            events.append(
                {
                    "identifier": identifier,
                    "event_name": name,
                    "payload": {
                        "stripe_customer_id": customer,
                        "value": f"{cost_micros / 1_000_000:.6f}",
                        "timestamp": timestamp,
                    },
                }
            )

    totals["cost"] = _units(totals["cost_micros"])
    totals["estimated_cost"] = _units(totals["estimated_cost_micros"])
    if len(currencies) > 1:
        raise BadRequest(
            "the export window mixes currencies ("
            + ", ".join(sorted(currencies))
            + "); a Stripe meter bills one currency, so convert or split the "
            "ledger before exporting"
        )
    export_currency = currencies.pop() if currencies else EXPORT_CURRENCY
    document: Dict[str, Any] = {
        "provider": EXPORT_PROVIDER,
        "version": EXPORT_VERSION,
        "currency": export_currency,
        "event_name": name,
        "since": since,
        "until": until,
        "rows": rows,
        "events": events,
        "totals": totals,
        "missing_customers": missing,
        "zero_cost_periods": zero_cost,
        "unfinished_periods": unfinished,
    }
    document["checksum"] = _checksum(document)
    return document


def export_csv(document: Dict[str, Any]) -> str:
    """Finance-friendly rows; totals are the sum of ``cost``."""

    buffer = io.StringIO()
    fields = [
        "tenant",
        "period",
        "currency",
        "cost_micros",
        "cost",
        "records",
        "estimated_records",
        "unbilled_records",
        "customer_id",
        "identifier",
    ]
    writer = csv.DictWriter(buffer, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    for row in document["rows"]:
        value = dict(row)
        for field in ("tenant", "customer_id", "identifier"):
            # Spreadsheet formula injection: tenant/customer ids are external
            # input and a leading "=" must not execute when finance opens the CSV.
            text = "" if value.get(field) is None else str(value[field])
            if text[:1] in ("=", "+", "-", "@", "\t", "\r"):
                text = "'" + text
            value[field] = text
        writer.writerow(value)
    return buffer.getvalue()


def render_export(document: Dict[str, Any], *, as_csv: bool = False) -> str:
    if as_csv:
        return export_csv(document)
    return json.dumps(document, ensure_ascii=False, indent=2, sort_keys=True)


__all__ = [
    "DEFAULT_EVENT_NAME",
    "EXPORT_CURRENCY",
    "build_stripe_export",
    "export_csv",
    "load_customer_map",
    "meter_identifier",
    "render_export",
    "verify_stripe_export",
]
