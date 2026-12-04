"""Token-bucket rate limiting, in one process or in the shared database.

The default store is the in-process bucket table, exactly as before. A
multi-instance deployment needs one bucket per key across replicas, so the same
contract also has SQLite and Postgres adapters: the debit is a single
conditional ``UPDATE`` over rows in ``rate_limit_buckets`` (schema v9), which
makes the limit global instead of N × the configured value.

Time is always passed in by the caller. Refill is therefore a pure function of
``(tokens, updated_at, now)`` and a contract test can step the clock without
touching the wall clock inside SQL.
"""

from __future__ import annotations

import hashlib
import os
import sqlite3
import threading
import json
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Callable, Dict, Optional, Tuple


# P04b (#6): one decision's cost by route, cheapest to most expensive. The
# order is the contract: chat costs more than a stream, which costs more than a
# memory read, which costs more than health. ``default`` covers every other
# route at one token.
ROUTE_COSTS: Dict[str, float] = {
    "chat": 5.0,
    "stream": 4.0,
    "memory.read": 3.0,
    "health": 1.0,
    "default": 1.0,
}


def route_cost(method: str, path: str, *, wants_stream: bool = False) -> float:
    """The token cost of one request, derived from method and route."""

    segments = [part for part in str(path).split("/") if part]
    if segments in (["health"], ["ready"]):
        return ROUTE_COSTS["health"]
    if method == "POST" and segments[-1:] == ["messages"]:
        return ROUTE_COSTS["stream" if wants_stream else "chat"]
    if "memories" in segments and method in ("GET", "HEAD"):
        return ROUTE_COSTS["memory.read"]
    return ROUTE_COSTS["default"]


def bucket_key(key: str, key_type: Optional[str] = None) -> str:
    """Opaque bucket name for one limit key: a bearer token never reaches a
    database or a backup in plaintext (Security blocking on #234).

    The digest is unsalted on purpose: the same token must land in the same
    bucket from every replica, and the value is never used as a credential -
    it only decides which bucket to debit. A key type other than the legacy
    bearer form is prefixed, so an IP and a token that happen to share a string
    never share a bucket; the bearer digest stays byte-for-byte what it was.
    """

    material = str(key)
    if key_type and key_type != "bearer":
        material = f"{key_type}:{material}"
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


def retry_after(tokens: float, cost: float, rate_per_second: float) -> float:
    """Seconds until ``cost`` tokens are available at ``rate_per_second``."""

    if rate_per_second <= 0:
        return 0.0
    return max(0.0, (float(cost) - float(tokens)) / float(rate_per_second))


def _numbers(cost: float, rate_per_second: float, burst: float, now: float):
    return (
        max(0.0, float(cost)),
        max(0.0, float(rate_per_second)),
        max(0.0, float(burst)),
        float(now),
    )


class InMemoryRateLimitStore:
    """Per-process buckets; the historical behaviour, kept as one adapter."""

    def __init__(self, max_keys: int = 10_000) -> None:
        self.max_keys = max(1, int(max_keys))
        self._lock = threading.Lock()
        self._buckets: "OrderedDict[str, Tuple[float, float]]" = OrderedDict()

    def take(
        self,
        key: str,
        cost: float,
        rate_per_second: float,
        burst: float,
        now: float,
    ) -> Tuple[bool, float, float]:
        cost, rate, burst, now = _numbers(cost, rate_per_second, burst, now)
        with self._lock:
            tokens, last = self._buckets.pop(key, (burst, now))
            tokens = min(burst, tokens + max(0.0, now - last) * rate)
            if tokens >= cost:
                remaining = tokens - cost
                self._buckets[key] = (remaining, now)
                self._evict()
                return True, 0.0, remaining
            self._buckets[key] = (tokens, now)
            self._evict()
            return False, retry_after(tokens, cost, rate), tokens

    def _evict(self) -> None:
        while len(self._buckets) > self.max_keys:
            self._buckets.popitem(last=False)


# One conditional statement decides the debit: refill from ``updated_at`` and
# spend in the same UPDATE, so two replicas cannot both read a full bucket.
SQLITE_TAKE_SQL = """
UPDATE rate_limit_buckets
   SET tokens = MIN(:burst, tokens + MAX(0.0, :now - updated_at) * :rate) - :cost,
       updated_at = :now
 WHERE bucket_key = :key
   AND MIN(:burst, tokens + MAX(0.0, :now - updated_at) * :rate) >= :cost
 RETURNING tokens
"""

SQLITE_READ_SQL = (
    "SELECT tokens, updated_at FROM rate_limit_buckets WHERE bucket_key = ?"
)
SQLITE_SEED_SQL = (
    "INSERT OR IGNORE INTO rate_limit_buckets (bucket_key, tokens, updated_at) "
    "VALUES (?, ?, ?)"
)


class SqliteRateLimitStore:
    """Buckets in a SQLite file, shared by every process that opens it."""

    def __init__(self, path: str, *, timeout: float = 5.0) -> None:
        self.path = str(path)
        self._lock = threading.Lock()
        self._connection = sqlite3.connect(
            self.path, timeout=float(timeout), check_same_thread=False
        )

    def close(self) -> None:
        with self._lock:
            self._connection.close()

    def _seed(self, key: str, burst: float, now: float) -> None:
        self._connection.execute(SQLITE_SEED_SQL, (key, burst, now))
        self._connection.commit()

    def _current(self, key: str) -> Tuple[float, float]:
        row = self._connection.execute(SQLITE_READ_SQL, (key,)).fetchone()
        if row is None:
            return 0.0, 0.0
        return float(row[0]), float(row[1])

    def take(
        self,
        key: str,
        cost: float,
        rate_per_second: float,
        burst: float,
        now: float,
    ) -> Tuple[bool, float, float]:
        cost, rate, burst, now = _numbers(cost, rate_per_second, burst, now)
        with self._lock:
            for _ in range(2):
                self._seed(key, burst, now)
                cursor = self._connection.execute(
                    SQLITE_TAKE_SQL,
                    {
                        "key": key,
                        "cost": cost,
                        "rate": rate,
                        "burst": burst,
                        "now": now,
                    },
                )
                row = cursor.fetchone()
                self._connection.commit()
                if row is not None:
                    return True, 0.0, float(row[0])
            # Reached only when the row vanished between seed and update; this
            # read reports the bucket the UPDATE just rejected, it does not
            # decide the debit.
            tokens, last = self._current(key)
            tokens = min(burst, tokens + max(0.0, now - last) * rate)
            return False, retry_after(tokens, cost, rate), tokens


POSTGRES_TAKE_SQL = """
UPDATE rate_limit_buckets
   SET tokens = LEAST(%(burst)s, tokens + GREATEST(0.0, %(now)s - updated_at) * %(rate)s) - %(cost)s,
       updated_at = %(now)s
 WHERE bucket_key = %(key)s
   AND LEAST(%(burst)s, tokens + GREATEST(0.0, %(now)s - updated_at) * %(rate)s) >= %(cost)s
RETURNING tokens
"""

POSTGRES_SEED_SQL = (
    "INSERT INTO rate_limit_buckets (bucket_key, tokens, updated_at) "
    "VALUES (%(key)s, %(burst)s, %(now)s) ON CONFLICT (bucket_key) DO NOTHING"
)
POSTGRES_READ_SQL = (
    "SELECT tokens, updated_at FROM rate_limit_buckets WHERE bucket_key = %(key)s"
)


class PostgresRateLimitStore:
    """Buckets in Postgres, debited by one conditional ``UPDATE ... RETURNING``."""

    def __init__(self, dsn: str) -> None:
        import psycopg
        from psycopg.rows import dict_row

        self._lock = threading.Lock()
        self._connection = psycopg.connect(dsn, row_factory=dict_row, autocommit=True)

    def close(self) -> None:
        with self._lock:
            self._connection.close()

    def _seed(self, key: str, burst: float, now: float) -> None:
        with self._connection.cursor() as cursor:
            cursor.execute(POSTGRES_SEED_SQL, {"key": key, "burst": burst, "now": now})

    def _current(self, key: str) -> Tuple[float, float]:
        with self._connection.cursor() as cursor:
            cursor.execute(POSTGRES_READ_SQL, {"key": key})
            row = cursor.fetchone()
        if not row:
            return 0.0, 0.0
        return float(row["tokens"]), float(row["updated_at"])

    def take(
        self,
        key: str,
        cost: float,
        rate_per_second: float,
        burst: float,
        now: float,
    ) -> Tuple[bool, float, float]:
        cost, rate, burst, now = _numbers(cost, rate_per_second, burst, now)
        params = {"key": key, "cost": cost, "rate": rate, "burst": burst, "now": now}
        with self._lock:
            for _ in range(2):
                self._seed(key, burst, now)
                with self._connection.cursor() as cursor:
                    cursor.execute(POSTGRES_TAKE_SQL, params)
                    row = cursor.fetchone()
                if row is not None:
                    return True, 0.0, float(row["tokens"])
            tokens, last = self._current(key)
            tokens = min(burst, tokens + max(0.0, now - last) * rate)
            return False, retry_after(tokens, cost, rate), tokens


@dataclass(frozen=True)
class Decision:
    """One rate-limit decision, with the numbers a 429 body must carry."""

    allowed: bool
    bucket: str
    key_type: str
    limit: int
    remaining: int
    cost: float
    retry_after: float


class RateLimiter:
    def __init__(
        self,
        rate_per_minute: int = 120,
        burst: int = 40,
        *,
        clock: Callable[[], float] = time.monotonic,
        max_keys: int = 10_000,
        store: Optional[object] = None,
        policies: Optional[Dict[str, Dict[str, float]]] = None,
    ) -> None:
        self.rate_per_minute = max(0, int(rate_per_minute))
        self.rate_per_second = self.rate_per_minute / 60.0
        self.burst = max(1, int(burst))
        self.clock = clock
        self.max_keys = max(1, int(max_keys))
        self.store = store
        self.policies: Dict[str, Dict[str, float]] = {
            str(tenant): dict(values) for tenant, values in (policies or {}).items()
        }
        self._memory = (
            None
            if store is not None
            else InMemoryRateLimitStore(max_keys=self.max_keys)
        )

    def add_policy(
        self,
        tenant_id: str,
        *,
        cost: Optional[float] = None,
        burst: Optional[int] = None,
        rate_per_minute: Optional[int] = None,
    ) -> None:
        """Override route cost, burst and window for one tenant (#6)."""

        values: Dict[str, float] = {}
        if cost is not None:
            values["cost"] = max(0.0, float(cost))
        if burst is not None:
            values["burst"] = float(max(1, int(burst)))
        if rate_per_minute is not None:
            values["rate_per_minute"] = float(max(0, int(rate_per_minute)))
        self.policies[str(tenant_id)] = values

    def allow(self, key: str) -> Tuple[bool, float]:
        """Return ``(allowed, retry_after_seconds)``; the legacy signature."""

        decision = self.decide(key)
        return decision.allowed, decision.retry_after

    def decide(
        self,
        key: str,
        *,
        key_type: str = "bearer",
        cost: Optional[float] = None,
        tenant: Optional[str] = None,
    ) -> Decision:
        """Debit one request against its key bucket, then its tenant bucket.

        The tenant bucket is checked first so a tenant that has exhausted its
        aggregate limit denies before any one of its API keys is charged. A
        policy attached to the tenant overrides the route cost, burst and
        window only for that tenant.
        """

        policy = self.policies.get(str(tenant)) if tenant else None
        rate_per_minute = (
            int(policy["rate_per_minute"])
            if policy and "rate_per_minute" in policy
            else self.rate_per_minute
        )
        burst = (
            float(policy["burst"])
            if policy and "burst" in policy
            else float(self.burst)
        )
        # A tenant policy is the operator's override, so it wins over the
        # route cost (#6: "a tenant policy can override cost, burst, window").
        amount = float(
            policy.get("cost", cost if cost is not None else 1.0)
            if policy
            else (cost if cost is not None else 1.0)
        )
        amount = max(0.0, amount)

        if rate_per_minute <= 0:
            return Decision(
                True,
                bucket_key(key, key_type),
                key_type,
                0,
                int(burst),
                amount,
                0.0,
            )

        store = self.store if self.store is not None else self._memory
        rate = rate_per_minute / 60.0

        def take(bucket: str, amount: float, now: float):
            # A pre-#6 store (or a test double) answers two values; the third
            # is only for the 429 body, never for the decision.
            result = store.take(bucket, amount, rate, burst, now)
            if len(result) == 2:
                return bool(result[0]), float(result[1]), 0.0
            return bool(result[0]), float(result[1]), float(result[2])

        if tenant:
            tenant_bucket = bucket_key(str(tenant), "tenant")
            allowed, retry, remaining = take(
                tenant_bucket, amount, self.clock()
            )
            if not allowed:
                return Decision(
                    False,
                    tenant_bucket,
                    "tenant",
                    rate_per_minute,
                    int(remaining),
                    amount,
                    float(retry),
                )

        bucket = bucket_key(key, key_type)
        allowed, retry, remaining = take(bucket, amount, self.clock())
        return Decision(
            allowed,
            bucket,
            key_type,
            rate_per_minute,
            int(remaining),
            amount,
            float(retry),
        )


def build_rate_limit_store(config, kind: Optional[str] = None):
    """Resolve ``LARES_RATE_LIMIT_STORE`` to a store, or ``None`` for memory."""

    value = kind
    if value is None:
        value = os.getenv("LARES_RATE_LIMIT_STORE") or "memory"
    value = str(value).strip().lower()
    if value in ("", "memory", "process", "in-process"):
        return None
    if value in ("database", "db", "shared"):
        if config.is_postgres:
            return PostgresRateLimitStore(config.database_url)
        return SqliteRateLimitStore(config.sqlite_path)
    raise ValueError(
        f"LARES_RATE_LIMIT_STORE must be one of memory, database (got {value!r})"
    )


def parse_policies(raw: Optional[str]) -> Dict[str, Dict[str, float]]:
    """``LARES_RATE_LIMIT_POLICIES`` JSON: ``{"tenant": {"burst": 10, ...}}``.

    Unknown keys are rejected: a policy that silently ignored a misspelled
    field would enforce the default and look like it worked.
    """

    if not raw:
        return {}
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as error:
        raise ValueError(
            f"LARES_RATE_LIMIT_POLICIES must be JSON object ({error})"
        ) from error
    if not isinstance(data, dict):
        raise ValueError("LARES_RATE_LIMIT_POLICIES must be a JSON object")
    allowed = {"cost", "burst", "rate_per_minute"}
    policies: Dict[str, Dict[str, float]] = {}
    for tenant, values in data.items():
        if not isinstance(values, dict):
            raise ValueError(
                f"LARES_RATE_LIMIT_POLICIES[{tenant!r}] must be an object"
            )
        unknown = set(values) - allowed
        if unknown:
            raise ValueError(
                f"LARES_RATE_LIMIT_POLICIES[{tenant!r}] has unknown key(s) "
                f"{sorted(unknown)}"
            )
        policies[str(tenant)] = {
            str(name): float(value) for name, value in values.items()
        }
    return policies


def build_rate_limiter(config=None) -> RateLimiter:
    """Construct the server's limiter, honouring the store flag."""

    if config is None:
        from .config import Config

        config = Config.from_env()
    return RateLimiter(
        config.rate_limit_per_minute,
        config.rate_limit_burst,
        store=build_rate_limit_store(config),
        policies=parse_policies(os.getenv("LARES_RATE_LIMIT_POLICIES")),
    )
