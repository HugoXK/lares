import unittest

from lares.ratelimit import RateLimiter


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
