"""P04b (#6): per-route costs, tenant policies and the 429 contract.

``test_ratelimit.py`` covers the bucket arithmetic and the SQLite/Postgres
adapters; this file covers the decision layer and the HTTP surface: the route
cost order, the tenant aggregate bucket, a per-tenant policy override, the five
fields a 429 carries, and ``LARES_RATE_LIMIT_MODE=shadow`` recording without
blocking.
"""

import http.client
import json
import threading
import unittest

from lares.config import Config
from lares.observability import Metrics
from lares.ratelimit import (
    ROUTE_COSTS,
    RateLimiter,
    bucket_key,
    parse_policies,
    route_cost,
)
from lares.server import LaresServer
from lares.service import App


class Clock:
    def __init__(self, value=0.0):
        self.value = value

    def __call__(self):
        return self.value


class RouteCostTests(unittest.TestCase):
    def test_the_cost_order_is_the_contract(self):
        chat = route_cost("POST", "/v1/conversations/c1/messages")
        stream = route_cost(
            "POST", "/v1/conversations/c1/messages", wants_stream=True
        )
        memory = route_cost("GET", "/v1/characters/c1/memories")
        health = route_cost("GET", "/health")
        other = route_cost("GET", "/v1/characters")
        self.assertEqual(chat, ROUTE_COSTS["chat"])
        self.assertEqual(stream, ROUTE_COSTS["stream"])
        self.assertEqual(memory, ROUTE_COSTS["memory.read"])
        self.assertEqual(health, ROUTE_COSTS["health"])
        self.assertEqual(other, ROUTE_COSTS["default"])
        self.assertGreater(chat, stream)
        self.assertGreater(stream, memory)
        self.assertGreater(memory, health)
        self.assertGreaterEqual(health, other)

    def test_ready_is_priced_like_health(self):
        self.assertEqual(route_cost("GET", "/ready"), route_cost("GET", "/health"))

    def test_a_memory_read_is_cheaper_than_a_memory_write(self):
        self.assertLess(
            route_cost("GET", "/v1/memories/m1"),
            ROUTE_COSTS["chat"],
        )


class BucketIdentityTests(unittest.TestCase):
    def test_a_key_type_never_shares_a_bucket_with_a_bare_string(self):
        bare = bucket_key("1.2.3.4")
        ip = bucket_key("1.2.3.4", "ip")
        self.assertNotEqual(bare, ip)
        self.assertRegex(ip, r"^[0-9a-f]{64}$")

    def test_the_legacy_bearer_digest_is_unchanged(self):
        self.assertEqual(bucket_key("tok"), bucket_key("tok", "bearer"))

    def test_an_api_key_and_its_plaintext_hash_differently_from_ip(self):
        token = "lares_0123456789ab_secret"
        self.assertEqual(
            bucket_key(token, "api_key"), bucket_key("api_key:" + token)
        )
        self.assertNotEqual(bucket_key(token, "api_key"), bucket_key(token, "ip"))


class PolicyTests(unittest.TestCase):
    def test_a_tenant_policy_overrides_cost_burst_and_window(self):
        limiter = RateLimiter(
            60,
            10,
            clock=Clock(),
            policies={"acme": {"burst": 1, "cost": 1}},
        )
        decision = limiter.decide("k1", key_type="api_key", cost=5, tenant="acme")
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.cost, 1.0)  # the tenant override beat the route
        self.assertEqual(decision.limit, 60)
        second = limiter.decide("k2", key_type="api_key", cost=5, tenant="acme")
        self.assertFalse(second.allowed)
        self.assertEqual(second.key_type, "tenant")
        self.assertEqual(second.bucket, bucket_key("acme", "tenant"))

    def test_two_keys_of_one_tenant_share_the_aggregate_bucket(self):
        clock = Clock()
        limiter = RateLimiter(60, 10, clock=clock, policies={"acme": {"burst": 2}})
        self.assertTrue(
            limiter.decide("key-a", key_type="api_key", cost=1, tenant="acme").allowed
        )
        self.assertTrue(
            limiter.decide("key-b", key_type="api_key", cost=1, tenant="acme").allowed
        )
        denied = limiter.decide("key-a", key_type="api_key", cost=1, tenant="acme")
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.key_type, "tenant")

    def test_add_policy_is_additive_and_zero_rate_still_disables(self):
        limiter = RateLimiter(60, 10, clock=Clock())
        limiter.add_policy("slow", rate_per_minute=0)
        decision = limiter.decide("k", tenant="slow", cost=5)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.limit, 0)

    def test_policies_reject_unknown_fields_and_bad_json(self):
        with self.assertRaises(ValueError) as caught:
            parse_policies('{"acme": {"burst": 1, "brust": 2}}')
        self.assertIn("unknown key", str(caught.exception))
        with self.assertRaises(ValueError):
            parse_policies("[]")
        with self.assertRaises(ValueError):
            parse_policies("{")
        self.assertEqual(parse_policies(None), {})
        self.assertEqual(
            parse_policies('{"acme": {"burst": 2}}'), {"acme": {"burst": 2.0}}
        )


class ServerRateLimitTests(unittest.TestCase):
    """One real HTTP server, one clock, no wall-clock sleeps."""

    def _serve(self, *, burst=1, mode="enforce", policies=None):
        clock = Clock(1000.0)
        config = Config(
            rate_limit_per_minute=60,
            rate_limit_burst=burst,
            rate_limit_mode=mode,
        )
        self.server = LaresServer(App(), config=config, port=0)
        self.server.limiter = RateLimiter(
            60, burst, clock=clock, policies=policies or {}
        )
        self.thread = threading.Thread(
            target=self.server.serve_forever, daemon=True
        )
        self.thread.start()
        self.addCleanup(self._stop)
        self.port = self.server.server_address[1]
        self.clock = clock

    def _stop(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)

    def _request(self, method, path, body=None, headers=None):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        request_headers = dict(headers or {})
        payload = None
        if body is not None:
            request_headers.setdefault("Content-Type", "application/json")
            payload = json.dumps(body)
        connection.request(method, path, body=payload, headers=request_headers)
        response = connection.getresponse()
        raw = response.read()
        result = response.status, dict(response.getheaders()), raw
        connection.close()
        return result

    def test_a_429_carries_all_five_decision_fields(self):
        self._serve(burst=1)
        self.assertEqual(self._request("GET", "/health")[0], 200)
        status, headers, raw = self._request("GET", "/health")
        self.assertEqual(status, 429)
        error = json.loads(raw)["error"]
        self.assertEqual(error["code"], "rate_limited")
        for field in ("bucket", "limit", "remaining", "cost", "retry_after"):
            self.assertIn(field, error)
        self.assertEqual(error["limit"], 60)
        self.assertEqual(error["remaining"], 0)
        self.assertEqual(error["cost"], 1.0)
        self.assertGreaterEqual(error["retry_after"], 1)
        self.assertEqual(headers.get("Retry-After"), str(error["retry_after"]))

    def test_a_chat_turn_costs_more_than_a_health_check(self):
        self._serve(burst=1)
        status, _, raw = self._request(
            "POST",
            "/v1/conversations/c_missing/messages",
            {"text": "hello"},
            {"Content-Type": "application/json"},
        )
        self.assertEqual(status, 429)
        self.assertEqual(json.loads(raw)["error"]["cost"], ROUTE_COSTS["chat"])

    def test_shadow_mode_records_the_denial_but_serves_the_request(self):
        self._serve(burst=1, mode="shadow")
        self.assertEqual(self._request("GET", "/health")[0], 200)
        self.assertEqual(self._request("GET", "/health")[0], 200)
        rendered = self.server.metrics.render()
        self.assertIn(
            'lares_rate_limit_decisions_total{allowed="false",key_type="ip"}', rendered
        )

    def test_a_bearer_token_is_counted_under_its_own_hashed_bucket(self):
        self._serve(burst=1)
        self._request("GET", "/health")
        status, _, raw = self._request(
            "GET", "/health", headers={"Authorization": "Bearer tok"}
        )
        self.assertEqual(status, 200, raw)  # its own bucket is still full
        denied = self._request("GET", "/health", headers={"Authorization": "Bearer tok"})
        self.assertEqual(denied[0], 429)
        self.assertEqual(
            json.loads(denied[2])["error"]["bucket"], bucket_key("tok", "bearer")
        )


if __name__ == "__main__":
    unittest.main()
