import os
import sqlite3
import tempfile
import unittest

from lares.ratelimit import RateLimiter, SqliteRateLimitStore, bucket_key
from lares.repository import SqliteRepository


class Clock:
    def __init__(self):
        self.value = 0.0

    def __call__(self):
        return self.value


class RateLimiterTests(unittest.TestCase):
    def test_burst_then_deny(self):
        limiter = RateLimiter(rate_per_minute=60, burst=2, clock=Clock())
        self.assertEqual(limiter.allow("k")[0], True)
        self.assertEqual(limiter.allow("k")[0], True)
        allowed, retry_after = limiter.allow("k")
        self.assertFalse(allowed)
        self.assertGreater(retry_after, 0)

    def test_refill(self):
        clock = Clock()
        limiter = RateLimiter(rate_per_minute=60, burst=1, clock=clock)
        self.assertTrue(limiter.allow("k")[0])
        self.assertFalse(limiter.allow("k")[0])
        clock.value = 1.0
        self.assertTrue(limiter.allow("k")[0])

    def test_keys_are_independent(self):
        limiter = RateLimiter(rate_per_minute=60, burst=1, clock=Clock())
        self.assertTrue(limiter.allow("a")[0])
        self.assertTrue(limiter.allow("b")[0])
        self.assertFalse(limiter.allow("a")[0])

    def test_zero_rate_disables_limit(self):
        limiter = RateLimiter(rate_per_minute=0, burst=1, clock=Clock())
        for _ in range(5):
            self.assertTrue(limiter.allow("k")[0])


if __name__ == "__main__":
    unittest.main()


class RecordingStore:
    def __init__(self):
        self.seen = []

    def take(self, key, cost, rate, burst, now):
        self.seen.append(key)
        return True, 0.0


class BucketKeyHashingTests(unittest.TestCase):
    """A bearer token must never reach a store in plaintext (#234, Security)."""

    def test_the_store_only_sees_a_hash(self):
        store = RecordingStore()
        limiter = RateLimiter(rate_per_minute=60, burst=5, store=store)
        limiter.allow("sekrit-bearer-token")
        self.assertEqual(len(store.seen), 1)
        self.assertEqual(store.seen[0], bucket_key("sekrit-bearer-token"))
        self.assertNotIn("sekrit-bearer-token", store.seen[0])
        self.assertRegex(store.seen[0], r"^[0-9a-f]{64}$")

    def test_distinct_tokens_get_distinct_buckets(self):
        store = RecordingStore()
        limiter = RateLimiter(rate_per_minute=60, burst=5, store=store)
        limiter.allow("token-a")
        limiter.allow("token-b")
        self.assertEqual(len(set(store.seen)), 2)

    def test_sqlite_rows_hold_no_token(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = os.path.join(directory.name, "limits.db")
        SqliteRepository(path).close()  # schema v9 creates rate_limit_buckets
        store = SqliteRateLimitStore(path)
        limiter = RateLimiter(rate_per_minute=60, burst=5, store=store)
        self.assertTrue(limiter.allow("Bearer admin-secret")[0])
        store.close()
        with sqlite3.connect(path) as connection:
            rows = connection.execute(
                "SELECT bucket_key FROM rate_limit_buckets"
            ).fetchall()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0][0], bucket_key("Bearer admin-secret"))
        self.assertNotIn("admin-secret", rows[0][0])
