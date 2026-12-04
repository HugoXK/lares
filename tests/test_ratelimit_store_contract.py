"""#234: one token-bucket contract for the memory, SQLite and Postgres stores.

The card this pins is P04a: a multi-instance deployment must not multiply its
limit by the number of replicas, and the default (in-process) path must stay
byte-identical to the limiter it replaces. The contract below is the same case
matrix for all three adapters: fresh bucket, exhaustion, refill by elapsed time,
a cost larger than the burst, and an unknown key.
"""

import os
import re
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from lares.config import Config
from lares.ratelimit import (
    InMemoryRateLimitStore,
    PostgresRateLimitStore,
    RateLimiter,
    SqliteRateLimitStore,
    build_rate_limit_store,
    build_rate_limiter,
)
from lares.repository import SCHEMA_VERSION, SqliteRepository

DSN = os.getenv("LARES_TEST_POSTGRES_DSN")
RATE = 1.0 / 60.0


class StoreContract:
    """The matrix every adapter runs; subclasses supply ``make_store``."""

    def make_store(self):  # pragma: no cover - overridden
        raise NotImplementedError

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.store = self.make_store()
        close = getattr(self.store, "close", None)
        if close is not None:
            self.addCleanup(close)

    def take(self, key, cost=1.0, burst=2.0, now=0.0):
        return self.store.take(key, cost, RATE, burst, now)

    def test_fresh_bucket_starts_full(self):
        self.assertEqual(self.take("k", burst=2.0), (True, 0.0, 1.0))

    def test_exhaustion_denies_with_a_positive_retry_after(self):
        self.assertTrue(self.take("k", burst=2.0)[0])
        self.assertTrue(self.take("k", burst=2.0)[0])
        allowed, retry_after, remaining = self.take("k", burst=2.0)
        self.assertFalse(allowed)
        self.assertGreater(retry_after, 0.0)
        self.assertGreaterEqual(remaining, 0.0)

    def test_refill_is_a_function_of_elapsed_time(self):
        self.assertTrue(self.take("k", burst=1.0)[0])
        self.assertFalse(self.take("k", burst=1.0)[0])
        # 60s at 1 token/minute returns exactly one token.
        self.assertTrue(self.take("k", burst=1.0, now=60.0)[0])
        self.assertFalse(self.take("k", burst=1.0, now=60.0)[0])

    def test_cost_larger_than_burst_is_never_allowed(self):
        allowed, retry_after, remaining = self.take("k", cost=5.0, burst=2.0)
        self.assertFalse(allowed)
        self.assertGreater(retry_after, 0.0)
        self.assertEqual(remaining, 2.0)

    def test_keys_are_independent(self):
        self.assertTrue(self.take("a", burst=1.0)[0])
        self.assertFalse(self.take("a", burst=1.0)[0])
        self.assertTrue(self.take("b", burst=1.0)[0])

    def test_unknown_key_is_created_on_first_take(self):
        self.assertTrue(self.take("never-seen", burst=1.0)[0])
        self.assertFalse(self.take("never-seen", burst=1.0)[0])


class InMemoryStoreTests(StoreContract, unittest.TestCase):
    def make_store(self):
        return InMemoryRateLimitStore(max_keys=100)


class SqliteStoreTests(StoreContract, unittest.TestCase):
    def make_store(self):
        path = os.path.join(self.tmp.name, "lares.db")
        # The app migrates the database first; the store only uses the table.
        SqliteRepository(path).close()
        return SqliteRateLimitStore(path)


@unittest.skipUnless(DSN, "LARES_TEST_POSTGRES_DSN is not set")
class PostgresStoreTests(StoreContract, unittest.TestCase):
    def make_store(self):
        store = PostgresRateLimitStore(DSN)
        with store._connection.cursor() as cursor:
            cursor.execute("TRUNCATE rate_limit_buckets")
        return store


class InMemoryParityTests(unittest.TestCase):
    """The memory adapter must equal today's limiter, call for call."""

    def test_memory_store_matches_the_limiter(self):
        class Clock:
            value = 0.0

            def __call__(self):
                return self.value

        clock = Clock()
        limiter = RateLimiter(rate_per_minute=60, burst=2, clock=clock)
        store = InMemoryRateLimitStore()
        steps = [0.0, 0.0, 0.0, 0.5, 2.0, 3.5, 61.0]
        for now in steps:
            clock.value = now
            expected = limiter.allow("k")
            actual = store.take("k", 1.0, limiter.rate_per_second, 2.0, now)
            # #6 adds ``remaining`` as the third value for the 429 body; the
            # decision itself (allowed, retry_after) must stay byte-identical.
            self.assertEqual(actual[:2], expected, f"diverged at now={now}")
            self.assertGreaterEqual(actual[2], 0.0)

    def test_default_limiter_delegates_to_the_memory_store(self):
        limiter = RateLimiter(rate_per_minute=60, burst=1, clock=lambda: 0.0)
        self.assertIsNone(limiter.store)
        self.assertIsInstance(limiter._memory, InMemoryRateLimitStore)
        self.assertTrue(limiter.allow("k")[0])
        self.assertFalse(limiter.allow("k")[0])


class GlobalLimitTests(unittest.TestCase):
    def test_two_replicas_on_one_file_share_the_bucket(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "lares.db")
            # The table comes from the ladder, not from the store: two "replicas"
            # are two connections to one migrated file.
            repo = SqliteRepository(path)
            repo.close()
            first = SqliteRateLimitStore(path)
            second = SqliteRateLimitStore(path)
            self.addCleanup(first.close)
            self.addCleanup(second.close)
            self.assertEqual(
                [first.take("k", 1, RATE, 2, 1000.0)[0] for _ in range(2)],
                [True, True],
            )
            allowed, retry_after, remaining = second.take("k", 1, RATE, 2, 1000.0)
            self.assertFalse(allowed)
            self.assertGreater(retry_after, 0.0)
            self.assertEqual(remaining, 0.0)


class OneStatementTests(unittest.TestCase):
    def test_each_sql_adapter_debits_with_exactly_one_update(self):
        source = (Path(__file__).resolve().parents[1] / "lares/ratelimit.py").read_text()
        self.assertEqual(
            len(re.findall(r"UPDATE rate_limit_buckets", source)),
            2,
            "one conditional UPDATE per SQL adapter, no second writer",
        )
        # No read-then-write pair: the row is read only after a rejected UPDATE,
        # to report the retry delay.
        for adapter in ("SQLITE_TAKE_SQL", "POSTGRES_TAKE_SQL"):
            block = source.split(adapter)[1].split('"""')[1]
            self.assertIn("UPDATE rate_limit_buckets", block)
            self.assertNotIn("SELECT", block)


class DefaultPathTests(unittest.TestCase):
    def test_flag_unset_is_the_in_process_limiter_and_issues_no_sql(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = Config(
                database_url="sqlite:///" + os.path.join(tmp, "lares.db"),
                rate_limit_per_minute=60,
                rate_limit_burst=1,
            )
            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("LARES_RATE_LIMIT_STORE", None)
                with mock.patch("lares.ratelimit.sqlite3.connect") as connect:
                    limiter = build_rate_limiter(config)
                    self.assertTrue(limiter.allow("k")[0])
                    self.assertFalse(limiter.allow("k")[0])
                connect.assert_not_called()
            self.assertIsNone(limiter.store)

    def test_flag_database_selects_the_sqlite_store(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = Config(
                database_url="sqlite:///" + os.path.join(tmp, "lares.db")
            )
            store = build_rate_limit_store(config, kind="database")
            self.assertIsInstance(store, SqliteRateLimitStore)
            self.addCleanup(store.close)
            self.assertIsNone(build_rate_limit_store(config, kind="memory"))

    def test_unknown_flag_value_is_rejected(self):
        with self.assertRaises(ValueError):
            build_rate_limit_store(Config(), kind="redis")


class SchemaVersionTests(unittest.TestCase):
    def test_fresh_database_is_v9_with_both_tables(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = SqliteRepository(os.path.join(tmp, "lares.db"))
            self.addCleanup(repo.close)
            # #235 bumped the ladder to v10, #20 to v12 and #7 P05a-2 to v13;
            # keep the pin exact so a later step must extend it deliberately,
            # and keep v9's tables checked.
            self.assertEqual(SCHEMA_VERSION, 14)
            self.assertEqual(repo.schema_version(), SCHEMA_VERSION)
            names = {
                row["name"]
                for row in repo._fetchall(
                    "SELECT name FROM sqlite_master WHERE type = 'table'"
                )
            }
            self.assertLessEqual(
                {"rate_limit_buckets", "concurrency_leases"}, names
            )

    def test_v8_database_upgrades_in_one_step_and_keeps_its_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "lares.db")
            repo = SqliteRepository(path)
            repo.add_block("u-1", "lar_keep")
            repo._connection.commit()
            # A v8 database has neither the v9 bucket tables nor the v13
            # ``api_keys`` table; dropping only the buckets would leave the
            # v14 column-add running against an already-v14 table.
            repo._connection.executescript(
                "DROP TABLE rate_limit_buckets; DROP TABLE concurrency_leases; "
                "DROP TABLE api_keys;"
            )
            repo._connection.execute(
                "DELETE FROM schema_migrations WHERE version >= 9"
            )
            repo._connection.commit()
            repo.close()

            upgraded = SqliteRepository(path)
            self.addCleanup(upgraded.close)
            self.assertEqual(upgraded.schema_version(), SCHEMA_VERSION)
            self.assertTrue(upgraded.is_blocked("u-1", "lar_keep"))
            tables = {
                row["name"]
                for row in upgraded._fetchall(
                    "SELECT name FROM sqlite_master WHERE type = 'table'"
                )
            }
            self.assertLessEqual(
                {"rate_limit_buckets", "concurrency_leases"}, tables
            )


if __name__ == "__main__":
    unittest.main()
