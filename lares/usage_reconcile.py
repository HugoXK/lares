"""Read-only reconciliation of a provider invoice against the usage ledger.

``lares usage reconcile`` answers one question: does the money the provider
invoiced match the money this deployment recorded, triple by triple? The unit
of comparison is ``(tenant, currency, model)``, never a grand total: two
errors of opposite sign in two models must not cancel into a pass.

Nothing here writes. The ledger keeps what was actually billed at the time; a
disagreement is *reported*, not patched, because rewriting the ledger from an
invoice would destroy the audit trail this check exists to protect.
"""

from __future__ import annotations

import csv
import io
import json
from decimal import Decimal, InvalidOperation
from typing import Any, Dict, List, Optional, Tuple

from .errors import BadRequest
from .usage import CURRENCY_PATTERN, normalize_currency
from .usage_report import format_window, parse_window

MICROS = 1_000_000

#: Columns the invoice must carry, in any order, no more and no less.
REQUIRED_COLUMNS = (
    "model",
    "prompt_tokens",
    "completion_tokens",
    "cost",
    "currency",
    "period_start",
    "period_end",
)

#: Two instants closer than this are the same instant (float round-trip noise).
_WINDOW_EPSILON = 1e-6

#: Seconds in one UTC day, used to turn a date-only ``--to`` into its boundary.
_DAY_SECONDS = 86400.0


class InvoiceError(BadRequest):
    """A malformed invoice. The CLI maps it to exit code 2."""

    default_code = "invoice_invalid"


def _check_header(header: List[str], *, where: str = "header") -> None:
    if not header or all(not field for field in header):
        raise InvoiceError("invoice has an empty " + where)
    seen: Dict[str, int] = {}
    for position, name in enumerate(header, start=1):
        if not name:
            raise InvoiceError(f"invoice {where} has an empty column name at {position}")
        if name in seen:
            raise InvoiceError(f"invoice {where} repeats the column {name!r}")
        seen[name] = position
    unknown = [name for name in header if name not in REQUIRED_COLUMNS]
    if unknown:
        raise InvoiceError(
            "invoice has unknown column(s): "
            + ", ".join(sorted(unknown))
            + "; expected exactly "
            + ", ".join(REQUIRED_COLUMNS)
        )
    missing = [name for name in REQUIRED_COLUMNS if name not in seen]
    if missing:
        raise InvoiceError(
            "invoice is missing column(s): " + ", ".join(missing)
        )


def _tokens(value: str, *, column: str, number: int) -> int:
    text = str(value or "").strip()
    if not text:
        raise InvoiceError(f"invoice row {number}: {column} is empty")
    try:
        parsed = int(text, 10)
    except ValueError as error:
        raise InvoiceError(
            f"invoice row {number}: {column} must be a whole number, found {text!r}"
        ) from error
    if parsed < 0:
        raise InvoiceError(f"invoice row {number}: {column} must not be negative")
    return parsed


def _micros(value: str, *, number: int) -> int:
    text = str(value or "").strip()
    if not text:
        raise InvoiceError(f"invoice row {number}: cost is empty")
    try:
        amount = Decimal(text)
    except InvalidOperation as error:
        raise InvoiceError(
            f"invoice row {number}: cost must be a decimal amount, found {text!r}"
        ) from error
    if not amount.is_finite():
        raise InvoiceError(f"invoice row {number}: cost must be finite")
    if amount < 0:
        raise InvoiceError(f"invoice row {number}: cost must not be negative")
    scaled = amount * MICROS
    if scaled != scaled.to_integral_value():
        raise InvoiceError(
            f"invoice row {number}: cost {text} is finer than one micro "
            "(at most six decimal places)"
        )
    return int(scaled)


def _currency(value: str, *, number: int) -> str:
    code = normalize_currency(value)
    if not code or not CURRENCY_PATTERN.match(code):
        raise InvoiceError(
            f"invoice row {number}: currency {str(value or '').strip()!r} "
            "is not a three-letter code"
        )
    return code


def _period(value: str, *, end: bool, number: int) -> float:
    try:
        stamp = parse_window(value, end_of_day=end)
    except BadRequest as error:
        raise InvoiceError(
            f"invoice row {number}: {'period_end' if end else 'period_start'} "
            f"is not a timestamp: {error}"
        ) from error
    if stamp is None:
        raise InvoiceError(
            f"invoice row {number}: {'period_end' if end else 'period_start'} is empty"
        )
    return stamp


def parse_invoice(payload: bytes) -> Dict[str, Any]:
    """Parse an invoice CSV strictly, or raise :class:`InvoiceError`.

    Tolerated: a UTF-8 BOM, CRLF or LF line endings, and blank lines.
    Everything else that does not fit :data:`REQUIRED_COLUMNS` — unknown or
    missing columns, repeats, wrong field counts, negative or sub-micro costs,
    malformed currency codes, and a period that changes mid-file — is refused
    by name instead of being silently dropped or coerced.
    """

    try:
        text = payload.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise InvoiceError("invoice is not valid UTF-8") from error
    reader = csv.reader(io.StringIO(text, newline=""))
    header: Optional[List[str]] = None
    lines: List[Dict[str, Any]] = []
    period: Optional[Tuple[float, float]] = None
    for number, fields in enumerate(reader, start=1):
        if not fields or all(not str(field or "").strip() for field in fields):
            continue
        values = [str(field).strip() for field in fields]
        if header is None:
            header = values
            _check_header(header)
            continue
        if len(values) != len(header):
            raise InvoiceError(
                f"invoice row {number}: expected {len(header)} fields, "
                f"found {len(values)}"
            )
        row = dict(zip(header, values))
        model = row["model"].strip()
        if not model:
            raise InvoiceError(f"invoice row {number}: model is empty")
        start = _period(row["period_start"], end=False, number=number)
        end = _period(row["period_end"], end=True, number=number)
        if start > end:
            raise InvoiceError(
                f"invoice row {number}: period_start is after period_end"
            )
        if period is None:
            period = (start, end)
        elif abs(period[0] - start) > _WINDOW_EPSILON or abs(
            period[1] - end
        ) > _WINDOW_EPSILON:
            raise InvoiceError(
                f"invoice row {number}: period does not match row "
                f"{len(lines) + 2} of the same invoice"
            )
        lines.append(
            {
                "model": model,
                "currency": _currency(row["currency"], number=number),
                "prompt_tokens": _tokens(
                    row["prompt_tokens"], column="prompt_tokens", number=number
                ),
                "completion_tokens": _tokens(
                    row["completion_tokens"], column="completion_tokens", number=number
                ),
                "cost_micros": _micros(row["cost"], number=number),
            }
        )
    if header is None:
        raise InvoiceError("invoice is empty: no header row")
    if not lines:
        raise InvoiceError("invoice has a header but no data rows")
    assert period is not None
    return {"period": period, "lines": lines}


def _is_date_only(value: Optional[str]) -> bool:
    text = str(value).strip() if value is not None else ""
    return len(text) == 10 and text[4] == "-" and text[7] == "-"


def requested_window(
    since_value: Optional[str],
    until_value: Optional[str],
) -> Tuple[Optional[float], Optional[float], Optional[float], bool]:
    """Parse ``--from``/``--to`` for reconciliation.

    Returns ``(since, period_end, ledger_until, end_exclusive)``. A date-only
    ``--to`` names a whole UTC day, so the invoice is compared with the
    half-open range ``[since, period_end)`` where ``period_end`` is the next
    midnight. The repository treats ``until`` as inclusive, so the ledger read
    stops one epsilon before that boundary. An explicit timestamp is used as
    the exact instant it names.
    """

    since = parse_window(since_value)
    until = parse_window(until_value)
    end_exclusive = _is_date_only(until_value) and until is not None
    if until is not None and end_exclusive:
        period_end = until + _DAY_SECONDS
        ledger_until = period_end - _WINDOW_EPSILON
    else:
        period_end = until
        ledger_until = until
    return since, period_end, ledger_until, end_exclusive


def check_period(
    invoice: Dict[str, Any],
    *,
    since: Optional[float],
    until: Optional[float],
    end_exclusive: bool = False,
) -> None:
    """The invoice's stated period must be the window being reconciled.

    Both sides are UTC instants, so an invoice written with a ``+02:00``
    offset passes only when it names the same instants; a shifted period is
    refused instead of reconciling two different windows.

    With ``end_exclusive`` the request came from a date-only ``--to``: the
    invoice period is half-open ``[since, until)`` and its ``period_end`` is
    the next UTC midnight, not the last second of the named day. Explicit
    timestamp bounds keep the exact-instant rule.
    """

    if since is None or until is None:
        raise InvoiceError(
            "reconciliation needs both --from and --to: an open window cannot "
            "be checked against the invoice period"
        )
    start, end = invoice["period"]
    if abs(start - since) > _WINDOW_EPSILON or abs(end - until) > _WINDOW_EPSILON:
        if end_exclusive:
            window = f"[{format_window(since)}, {format_window(until)})"
            rule = (
                "a date-only --to names a whole UTC day and the period is "
                "half-open, so period_end must be the next midnight "
                f"({format_window(until)})"
            )
        else:
            window = f"{format_window(since)} .. {format_window(until)}"
            rule = "period_end must equal the requested --to instant"
        raise InvoiceError(
            "invoice period "
            f"{format_window(start)} .. {format_window(end)} does not match the "
            f"requested window {window}: {rule}"
        )


def build_reconciliation(
    repository: Any,
    *,
    tenant: str,
    invoice: Dict[str, Any],
    since: float,
    until: float,
    tolerance_micros: int = 0,
) -> Dict[str, Any]:
    """Compare one ``usage_totals`` read against the parsed invoice.

    Condition 1 of the scope: the ledger side is exactly one
    ``usage_totals(..., group_by="model")`` read, never a second aggregation,
    so a disagreement cannot come from the reconciler's own arithmetic.
    """

    tenant_id = str(tenant or "default").strip() or "default"
    tolerance = int(tolerance_micros)
    if tolerance < 0:
        raise BadRequest("--tolerance-micros must not be negative")
    rows = [
        dict(row)
        for row in repository.usage_totals(
            tenant_id, since=since, until=until, group_by="model"
        )
    ]
    ledger: Dict[Tuple[str, str], int] = {}
    for row in rows:
        code = normalize_currency(row.get("currency") or "usd")
        if not code:
            continue
        key = (str(code), str(row.get("group") or "unknown"))
        ledger[key] = ledger.get(key, 0) + int(row.get("cost_micros") or 0)

    invoiced: Dict[Tuple[str, str], int] = {}
    for line in invoice["lines"]:
        key = (line["currency"], line["model"])
        invoiced[key] = invoiced.get(key, 0) + int(line["cost_micros"])

    differences: List[Dict[str, Any]] = []
    ledger_only: List[Dict[str, Any]] = []
    invoice_only: List[Dict[str, Any]] = []
    matched = 0
    for key in sorted(set(ledger) | set(invoiced)):
        currency, model = key
        if key in ledger and key in invoiced:
            delta = ledger[key] - invoiced[key]
            if abs(delta) <= tolerance:
                matched += 1
                continue
            differences.append(
                {
                    "currency": currency,
                    "model": model,
                    "ledger_micros": ledger[key],
                    "invoice_micros": invoiced[key],
                    "delta_micros": delta,
                }
            )
        elif key in ledger:
            ledger_only.append(
                {
                    "currency": currency,
                    "model": model,
                    "ledger_micros": ledger[key],
                }
            )
        else:
            invoice_only.append(
                {
                    "currency": currency,
                    "model": model,
                    "invoice_micros": invoiced[key],
                }
            )

    return {
        "tenant": tenant_id,
        "since": since,
        "until": until,
        "tolerance_micros": tolerance,
        "ok": not differences and not ledger_only and not invoice_only,
        "matched": matched,
        "differences": differences,
        "ledger_only": ledger_only,
        "invoice_only": invoice_only,
    }


def render_reconciliation(result: Dict[str, Any], *, as_json: bool = False) -> str:
    if as_json:
        return json.dumps(result, indent=2, sort_keys=True)
    lines = [
        f"Reconciliation for tenant {result['tenant']!r} "
        f"{format_window(result['since'])} .. {format_window(result['until'])}",
        f"tolerance: {result['tolerance_micros']} micros per (currency, model)",
        f"matched: {result['matched']}",
    ]
    if result["ok"]:
        lines.append("OK: the invoice and the ledger agree")
        return "\n".join(lines)
    if result["differences"]:
        lines.append("")
        lines.append("Differences (ledger vs invoice):")
        for row in result["differences"]:
            lines.append(
                f"  {row['currency']}/{row['model']}  "
                f"ledger {row['ledger_micros']}  invoice {row['invoice_micros']}  "
                f"delta {row['delta_micros']:+d}"
            )
    if result["ledger_only"]:
        lines.append("")
        lines.append("Ledger only (billed here, absent from the invoice):")
        for row in result["ledger_only"]:
            lines.append(
                f"  {row['currency']}/{row['model']}  "
                f"ledger {row['ledger_micros']}"
            )
    if result["invoice_only"]:
        lines.append("")
        lines.append("Invoice only (invoiced, absent from this ledger):")
        for row in result["invoice_only"]:
            lines.append(
                f"  {row['currency']}/{row['model']}  "
                f"invoice {row['invoice_micros']}"
            )
    return "\n".join(lines)
