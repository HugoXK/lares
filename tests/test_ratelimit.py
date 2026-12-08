import http.client
import json
import os
import sqlite3
import tempfile
import threading
import unittest

from lares.app import App
from lares.config import Config
from lares.ratelimit import (
    RateLimiter,
    SqliteRateLimitStore,
    bucket_key,
    route_cost,
)
from lares.repository import SqliteRepository
from lares.server import LaresServer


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


class RouteCostTests(unittest.TestCase):
    def test_route_cost_orders_a_stream_above_a_read(self):
        self.assertEqual(route_cost("GET", "/health"), 0.0)
        self.assertEqual(route_cost("GET", "/v1/health"), 0.0)
        self.assertEqual(route_cost("GET", "/v1/characters"), 1.0)
        self.assertEqual(
            route_cost("POST", "/v1/conversations/c1/messages"), 4.0
        )
        self.assertEqual(
            route_cost("POST", "/v1/conversations/c1/messages?stream=true"), 6.0
        )
        self.assertEqual(route_cost("POST", "/v1/chat/completions?stream=1"), 6.0)
        self.assertEqual(route_cost("POST", "/v1/unknown"), 1.0)


class CostStore:
    def __init__(self):
        self.costs = []

    def take(self, key, cost, rate, burst, now):
        self.costs.append(cost)
        return True, 0.0


class CostChargingTests(unittest.TestCase):
    def test_the_route_cost_reaches_the_store_and_zero_bypasses_it(self):
        store = CostStore()
        limiter = RateLimiter(rate_per_minute=60, burst=10, store=store)
        self.assertTrue(limiter.allow("k", cost=4.0)[0])
        self.assertTrue(limiter.allow("k", cost=0.0)[0])
        self.assertEqual(store.costs, [4.0])


class RateLimitBodyTests(unittest.TestCase):
    def setUp(self):
        config = Config(
            rate_limit_per_minute=1,
            rate_limit_burst=1,
            allowed_origins=("*",),
        )
        self.server = LaresServer(App(), config, port=0)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.port = self.server.server_address[1]

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)
        self.server.app.repo.close()

    def _get(self, path):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        connection.request("GET", path)
        response = connection.getresponse()
        raw = response.read()
        headers = dict(response.getheaders())
        status = response.status
        connection.close()
        return status, json.loads(raw.decode("utf-8")) if raw else None, headers

    def test_a_429_names_the_bucket_and_the_cost(self):
        first, _, _ = self._get("/openapi.json")
        status, payload, headers = self._get("/openapi.json")
        self.assertEqual(first, 200)
        self.assertEqual(status, 429)
        error = payload["error"]
        self.assertEqual(error["code"], "rate_limited")
        self.assertEqual(error["bucket"], bucket_key("127.0.0.1"))
        self.assertEqual(error["limit"], 1)
        self.assertEqual(error["cost"], 1.0)
        self.assertGreater(error["retry_after"], 0)
        self.assertTrue(headers.get("Retry-After"))

    def test_probes_are_never_refused(self):
        self.assertEqual(self._get("/openapi.json")[0], 200)
        for _ in range(3):
            self.assertEqual(self._get("/health")[0], 200)
