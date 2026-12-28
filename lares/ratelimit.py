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
import time
from collections import OrderedDict
from typing import Callable, Optional, Tuple
from urllib.parse import parse_qs, urlparse

PROBE_PATHS = frozenset(
    {
        "/health",
        "/ready",
        "/metrics",
        "/v1/health",
        "/v1/ready",
        "/v1/metrics",
    }
)
READ_COST = 1.0
WRITE_COST = 4.0
STREAM_COST = 6.0


def route_cost(method: str, path: str) -> float:
    """Charge a route for what it costs, not one flat unit per call (#520).

    Probes are free so a liveness check can never be refused for rate. A
    streaming completion costs more than the buffered call because it holds a
    worker and a provider stream open. Unmatched paths keep the historical
    cost of one, so no route becomes accidentally free.
    """

    parsed = urlparse(path or "")
    verb = str(method or "").upper()
    segments = [part for part in parsed.path.split("/") if part]
    if verb in ("GET", "HEAD"):
        return 0.0 if parsed.path in PROBE_PATHS else READ_COST
    if verb == "POST":
        stream = parse_qs(parsed.query).get("stream", ["0"])[0].lower() in (
            "1",
            "true",
            "yes",
        )
        is_message = (
            len(segments) == 4
            and segments[0] == "v1"
            and segments[1] == "conversations"
            and segments[3] == "messages"
        )
        is_chat = segments == ["v1", "chat", "completions"]
        if is_message or is_chat:
            return STREAM_COST if stream else WRITE_COST
    return READ_COST


def bucket_key(key: str) -> str:
    """Opaque bucket name for one limit key: a bearer token never reaches a
    database or a backup in plaintext (Security blocking on #234).

    The digest is unsalted on purpose: the same token must land in the same
    bucket from every replica, and the value is never used as a credential -
    it only decides which bucket to debit.
    """

    return hashlib.sha256(str(key).encode("utf-8")).hexdigest()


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
    ) -> Tuple[bool, float]:
        cost, rate, burst, now = _numbers(cost, rate_per_second, burst, now)
        with self._lock:
            tokens, last = self._buckets.pop(key, (burst, now))
            tokens = min(burst, tokens + max(0.0, now - last) * rate)
            if tokens >= cost:
                self._buckets[key] = (tokens - cost, now)
                self._evict()
                return True, 0.0
            self._buckets[key] = (tokens, now)
            self._evict()
            return False, retry_after(tokens, cost, rate)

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
    ) -> Tuple[bool, float]:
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
                self._connection.commit()
                if cursor.rowcount == 1:
                    return True, 0.0
            # Reached only when the row vanished between seed and update; this
            # read reports the bucket the UPDATE just rejected, it does not
            # decide the debit.
            tokens, last = self._current(key)
            tokens = min(burst, tokens + max(0.0, now - last) * rate)
            return False, retry_after(tokens, cost, rate)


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
    ) -> Tuple[bool, float]:
        cost, rate, burst, now = _numbers(cost, rate_per_second, burst, now)
        params = {"key": key, "cost": cost, "rate": rate, "burst": burst, "now": now}
        with self._lock:
            for _ in range(2):
                self._seed(key, burst, now)
                with self._connection.cursor() as cursor:
                    cursor.execute(POSTGRES_TAKE_SQL, params)
                    row = cursor.fetchone()
                if row is not None:
                    return True, 0.0
            tokens, last = self._current(key)
            tokens = min(burst, tokens + max(0.0, now - last) * rate)
            return False, retry_after(tokens, cost, rate)


class RateLimiter:
    def __init__(
        self,
        rate_per_minute: int = 120,
        burst: int = 40,
        *,
        clock: Callable[[], float] = time.monotonic,
        max_keys: int = 10_000,
        store: Optional[object] = None,
    ) -> None:
        self.rate_per_minute = max(0, int(rate_per_minute))
        self.rate_per_second = self.rate_per_minute / 60.0
        self.burst = max(1, int(burst))
        self.clock = clock
        self.max_keys = max(1, int(max_keys))
        self.store = store
        self._memory = (
            None
            if store is not None
            else InMemoryRateLimitStore(max_keys=self.max_keys)
        )

    def allow(self, key: str, cost: float = 1.0) -> Tuple[bool, float]:
        """Return ``(allowed, retry_after_seconds)`` for one route's ``cost``.

        A zero-cost route bypasses the store entirely: probes must never be
        refused because a background client spent the window.
        """

        cost = max(0.0, float(cost))
        if self.rate_per_minute <= 0 or cost == 0.0:
            return True, 0.0
        store = self.store if self.store is not None else self._memory
        return store.take(
            bucket_key(key),
            cost,
            self.rate_per_second,
            float(self.burst),
            self.clock(),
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


def build_rate_limiter(config=None) -> RateLimiter:
    """Construct the server's limiter, honouring the store flag."""

    if config is None:
        from .config import Config

        config = Config.from_env()
    return RateLimiter(
        config.rate_limit_per_minute,
        config.rate_limit_burst,
        store=build_rate_limit_store(config),
    )
