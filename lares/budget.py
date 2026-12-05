"""Tenant and character cost budgets.

Enforcement is a cached read of the usage ledger: before a chat turn the guard
sums ``cost_micros`` for the current period and rejects when the scope is
already exhausted. The turn's own cost is written *after* it runs, so the next
call sees it; a single in-flight turn can therefore cross the limit, which is
the documented overshoot bound. A rejection is itself a ledger row (status
``rejected``, cost zero) plus an audit event, so a 402 is explainable rather
than a bare quota error.

Rollout is explicit: ``observe`` measures and logs, ``reject`` enforces, and
``off`` is the default. Limits are per UTC day or calendar month, or all-time
when ``period=total``.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import logging
import threading
import time
import uuid
from typing import Any, Dict, List, Optional, Tuple

from .errors import BudgetCurrencyMismatch, QuotaExceeded
from .observability import log_event
from .usage import CURRENCY_PATTERN, PriceBook, normalize_currency

LOGGER = logging.getLogger("lares.budget")

BUDGET_MODES = ("off", "observe", "reject")
BUDGET_PERIODS = ("day", "month", "total")
BUDGET_POLICY_VERSION = "budget.v1"


def period_window(period: str, now: float) -> Tuple[Optional[float], Optional[float]]:
    """Return ``(start, reset_at)`` in epoch seconds for one budget period.

    ``start`` is ``None`` for the all-time period. Boundaries are UTC so a
    replica's local timezone cannot move them.
    """

    if period not in BUDGET_PERIODS:
        raise ValueError("budget period must be day, month, or total")
    if period == "total":
        return None, None
    moment = dt.datetime.fromtimestamp(float(now), tz=dt.timezone.utc)
    if period == "day":
        start = moment.replace(hour=0, minute=0, second=0, microsecond=0)
        reset = start + dt.timedelta(days=1)
    else:
        start = moment.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
        if start.month == 12:
            reset = start.replace(year=start.year + 1, month=1)
        else:
            reset = start.replace(month=start.month + 1)
    return start.timestamp(), reset.timestamp()


class BudgetGuard:
    """Check tenant/character spend and raise ``QuotaExceeded`` on exhaustion."""

    _MAX_CACHE_ENTRIES = 4096

    def __init__(
        self,
        repository: Any,
        *,
        mode: str = "off",
        period: str = "month",
        tenant_limit_micros: int = 0,
        character_limit_micros: int = 0,
        cache_seconds: float = 2.0,
        currency: str = "usd",
        clock: Any = time.time,
        price_book: Optional[PriceBook] = None,
        metrics: Optional[Any] = None,
    ) -> None:
        if mode not in BUDGET_MODES:
            raise ValueError("budget mode must be off, observe, or reject")
        if period not in BUDGET_PERIODS:
            raise ValueError("budget period must be day, month, or total")
        code = str(currency or "usd").strip().lower()
        if not CURRENCY_PATTERN.match(code):
            raise ValueError("budget currency must be a three-letter ISO code")
        self.repository = repository
        self.mode = mode
        self.period = period
        # A limit is a number in one currency. Summing the ledger across
        # currencies would compare 1 USD + 2 GBP against a USD cap, so the
        # guard only ever reads rows in its own currency.
        self.currency = code
        self.tenant_limit_micros = max(0, int(tenant_limit_micros))
        self.character_limit_micros = max(0, int(character_limit_micros))
        self.cache_seconds = max(0.0, float(cache_seconds))
        self.metrics = metrics
        self._clock = clock
        self._price_book = price_book or PriceBook()
        self._cache: Dict[
            Tuple[str, str, str, Optional[float], str], Tuple[float, int]
        ] = {}
        # The cross-currency read answers the same window question as _spent,
        # so it sits behind the same clock and the same TTL: a service that
        # bills in one currency re-reads the buckets once per turn otherwise.
        self._foreign_cache: Dict[
            Tuple[str, str, str, Optional[float], Optional[float]],
            Tuple[float, Dict[str, int]],
        ] = {}
        self._lock = threading.Lock()

    @property
    def enabled(self) -> bool:
        limits = self.tenant_limit_micros or self.character_limit_micros
        return self.mode in ("observe", "reject") and bool(limits)

    def attach_metrics(self, metrics: Any) -> None:
        self.metrics = metrics

    def check(
        self,
        *,
        tenant_id: str,
        character_id: Optional[str] = None,
        user_id: Optional[str] = None,
        conversation_id: Optional[str] = None,
        turn_id: Optional[str] = None,
        now: Optional[float] = None,
    ) -> None:
        """Reject when a configured scope is already at or above its limit."""

        if not self.enabled:
            return
        current = float(self._clock() if now is None else now)
        since, reset_at = period_window(self.period, current)
        scopes: List[Tuple[str, int, Optional[str]]] = []
        if self.tenant_limit_micros:
            scopes.append(("tenant", self.tenant_limit_micros, None))
        if self.character_limit_micros and character_id:
            scopes.append(
                ("character", self.character_limit_micros, str(character_id))
            )

        for scope, limit, scope_id in scopes:
            spent = self._spent(tenant_id, scope, scope_id, since)
            self._refuse_a_foreign_currency_zero(
                tenant_id, scope, scope_id, since, reset_at, spent
            )
            if spent < limit:
                continue
            decision_id = uuid.uuid4().hex
            input_hash = hashlib.sha256(
                json.dumps(
                    {
                        "tenant_id": tenant_id,
                        "scope": scope,
                        "limit_micros": limit,
                        "spent_micros": spent,
                        "currency": self.currency,
                        "period": self.period,
                        "since": since,
                        "character_id": scope_id,
                        "policy_version": BUDGET_POLICY_VERSION,
                    },
                    sort_keys=True,
                ).encode("utf-8")
            ).hexdigest()
            details = {
                "scope": scope,
                "limit_micros": limit,
                "spent_micros": spent,
                "currency": self.currency,
                "period": self.period,
                "reset_at": reset_at,
                "decision_id": decision_id,
                "input_hash": input_hash,
                "policy_version": BUDGET_POLICY_VERSION,
            }
            if self.mode == "observe":
                if self.metrics is not None:
                    self.metrics.inc(
                        "lares_budget_observe_exceeded_total",
                        labels={"scope": scope},
                    )
                log_event(
                    LOGGER,
                    "budget observed over limit",
                    tenant_id=tenant_id,
                    scope=scope,
                    spent_micros=spent,
                    limit_micros=limit,
                    currency=self.currency,
                    period=self.period,
                )
                continue

            if self.metrics is not None:
                self.metrics.inc(
                    "lares_budget_rejections_total", labels={"scope": scope}
                )
            self._record_rejection(
                tenant_id=tenant_id,
                user_id=user_id,
                character_id=character_id,
                conversation_id=conversation_id,
                turn_id=turn_id,
                scope=scope,
                spent=spent,
                limit=limit,
                reset_at=reset_at,
                decision_id=decision_id,
                input_hash=input_hash,
                now=current,
            )
            log_event(
                LOGGER,
                "budget rejected turn",
                tenant_id=tenant_id,
                scope=scope,
                spent_micros=spent,
                limit_micros=limit,
                currency=self.currency,
                period=self.period,
            )
            raise QuotaExceeded(
                f"{scope} budget exhausted",
                extra={**details, "mode": self.mode},
            )

    def record(self, record: Dict[str, Any]) -> None:
        """Apply one settled ledger row to the cached spend.

        Called after a successful ledger write. If the write itself failed the
        cache stays stale until its TTL expires, which is the same best-effort
        contract as the ledger.
        """

        if record.get("status") != "ok":
            return
        if not self.enabled:
            return
        cost = int(record.get("cost_micros") or 0)
        if cost <= 0:
            return
        tenant_id = str(record.get("tenant_id") or "default")
        character_id = record.get("character_id")
        # The ledger normalizes on write, but a hand-built record can arrive in
        # any case; a "USD" here must evict the "usd" entry, not miss it.
        currency = normalize_currency(record.get("currency") or "usd")
        with self._lock:
            for key, (expiry, spent) in list(self._cache.items()):
                if key[0] != tenant_id or key[4] != currency:
                    continue
                if key[1] == "tenant" or (
                    key[1] == "character" and key[2] == character_id
                ):
                    self._cache[key] = (expiry, spent + cost)

    def _spent(
        self,
        tenant_id: str,
        scope: str,
        scope_id: Optional[str],
        since: Optional[float],
    ) -> int:
        key = (tenant_id, scope, scope_id or "", since, self.currency)
        monotonic = time.monotonic()
        with self._lock:
            cached = self._cache.get(key)
            if cached is not None and cached[0] > monotonic:
                return cached[1]
        spent = int(
            self.repository.usage_spend(
                tenant_id,
                character_id=scope_id if scope == "character" else None,
                since=since,
                currency=self.currency,
            )
        )
        with self._lock:
            self._prune_locked(monotonic)
            self._cache[key] = (monotonic + self.cache_seconds, spent)
        return spent

    def _foreign_currency_spend(
        self,
        tenant_id: str,
        scope: str,
        scope_id: Optional[str],
        since: Optional[float],
        until: Optional[float],
    ) -> Dict[str, int]:
        """Money in the same window that the guard's currency cannot see.

        The read follows the scope being checked. A tenant-wide read under a
        character scope would turn "this character has spent nothing" into
        "some other character was billed in gbp", and refuse a brand new
        character with a 500 in a ledger that is allowed to mix currencies.
        """

        key = (tenant_id, scope, scope_id or "", since, until)
        monotonic = time.monotonic()
        with self._lock:
            cached = self._foreign_cache.get(key)
            if cached is not None and cached[0] > monotonic:
                return cached[1]
        totals = getattr(self.repository, "usage_totals", None)
        if totals is None:
            # A repository that cannot report buckets cannot be cross-checked;
            # every shipped adapter implements this method.
            return {}
        group_by = "character" if scope == "character" else "model"
        foreign: Dict[str, int] = {}
        for row in totals(tenant_id, since=since, until=until, group_by=group_by):
            if scope == "character" and str(row.get("group") or "") != str(scope_id):
                continue
            code = normalize_currency(row.get("currency") or "usd")
            spent = int(row.get("cost_micros") or 0)
            if code is None or code == self.currency or spent <= 0:
                continue
            foreign[code] = foreign.get(code, 0) + spent
        with self._lock:
            self._prune_locked(monotonic)
            self._foreign_cache[key] = (
                monotonic + self.cache_seconds,
                dict(foreign),
            )
        return foreign

    def _refuse_a_foreign_currency_zero(
        self,
        tenant_id: str,
        scope: str,
        scope_id: Optional[str],
        since: Optional[float],
        until: Optional[float],
        spent: int,
    ) -> None:
        """A zero in the guard's currency must not hide money in another one.

        The guard defaults to ``usd``. A deployment whose ledger is billed in
        ``gbp`` therefore reads 0 in every window, and a tenant far over its
        limit is never stopped -- silent in the dangerous direction. When the
        guard's own currency has no spend but the window holds another, the
        guard refuses to report a number it cannot stand behind instead of
        reporting zero.
        """

        if spent:
            return
        foreign = self._foreign_currency_spend(
            tenant_id, scope, scope_id, since, until
        )
        if not foreign:
            return
        codes = sorted(foreign)
        fields = {
            "tenant_id": tenant_id,
            "scope": scope,
            "currency": self.currency,
            "ledger_currencies": codes,
            "period": self.period,
        }
        if self.metrics is not None:
            self.metrics.inc(
                "lares_budget_currency_mismatch_total", labels={"scope": scope}
            )
        if self.mode != "reject":
            # observe mode promises not to block a turn; the warning is the
            # signal, and a staged rollout still gets it.
            LOGGER.warning(
                "budget currency has no spend while the ledger holds another: "
                "the limit is not being enforced",
                extra={"fields": fields},
            )
            return
        raise BudgetCurrencyMismatch(
            f"budget currency {self.currency!r} has no spend in this "
            f"{self.period} but the ledger holds {', '.join(codes)}; the limit "
            "would never be enforced. Set LARES_BUDGET_CURRENCY to the billed "
            f"currency, or stop billing in {', '.join(codes)}",
            extra=fields,
        )

    def _prune_locked(self, monotonic: float) -> None:
        """Drop expired keys and bound the cache.

        Keys include the period start, so a long-lived process would otherwise
        accumulate one entry per tenant per day. Rejections and turns are
        low-frequency relative to reads, so pruning on write is enough.
        """

        expired = [
            key for key, (expiry, _) in self._cache.items() if expiry <= monotonic
        ]
        for key in expired:
            self._cache.pop(key, None)
        expired = [
            key
            for key, (expiry, _) in self._foreign_cache.items()
            if expiry <= monotonic
        ]
        for key in expired:
            self._foreign_cache.pop(key, None)
        for cache in (self._cache, self._foreign_cache):
            if len(cache) < self._MAX_CACHE_ENTRIES:
                continue
            overflow = len(cache) - self._MAX_CACHE_ENTRIES + 1
            for key in list(cache)[:overflow]:
                cache.pop(key, None)

    def _record_rejection(
        self,
        *,
        tenant_id: str,
        user_id: Optional[str],
        character_id: Optional[str],
        conversation_id: Optional[str],
        turn_id: Optional[str],
        scope: str,
        spent: int,
        limit: int,
        reset_at: Optional[float],
        decision_id: str,
        input_hash: str,
        now: float,
    ) -> None:
        record = {
            "tenant_id": tenant_id,
            "user_id": user_id,
            "character_id": character_id,
            "conversation_id": conversation_id,
            "turn_id": turn_id,
            "attempt": 1,
            "provider": "budget",
            "model": "budget",
            "cost_micros": 0,
            "price_version": self._price_book.version,
            "currency": self.currency,
            "estimated": 0,
            "status": "rejected",
            "error_class": "quota_exceeded",
            "latency_ms": 0,
            "created_at": now,
        }
        try:
            self.repository.append_usage_record(record)
        except Exception as error:  # noqa: BLE001 - never turn a 402 into a 500
            log_event(
                LOGGER,
                "budget rejection ledger write failed",
                tenant_id=tenant_id,
                scope=scope,
                error=type(error).__name__,
            )
        try:
            self.repository.append_event(
                {
                    "type": "budget.rejected",
                    "session_id": conversation_id,
                    "payload": {
                        "user_id": user_id,
                        "character_id": character_id,
                        "scope": scope,
                        "limit_micros": limit,
                        "spent_micros": spent,
                        "currency": self.currency,
                        "period": self.period,
                        "reset_at": reset_at,
                        "decision_id": decision_id,
                        "input_hash": input_hash,
                        "policy_version": BUDGET_POLICY_VERSION,
                        "mode": self.mode,
                    },
                    "created_at": now,
                }
            )
        except Exception as error:  # noqa: BLE001 - audit best-effort
            log_event(
                LOGGER,
                "budget rejection event write failed",
                tenant_id=tenant_id,
                scope=scope,
                error=type(error).__name__,
            )
