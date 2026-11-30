"""Token-bucket rate limiting.

The limiter is in-process and thread-safe. A multi-instance deployment should
move the buckets to Redis, but the interface stays the same.
"""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from typing import Callable, Tuple


class RateLimiter:
    def __init__(
        self,
        rate_per_minute: int = 120,
        burst: int = 40,
        *,
        clock: Callable[[], float] = time.monotonic,
        max_keys: int = 10_000,
    ) -> None:
        self.rate_per_minute = max(0, int(rate_per_minute))
        self.rate_per_second = self.rate_per_minute / 60.0
        self.burst = max(1, int(burst))
        self.clock = clock
        self.max_keys = max(1, int(max_keys))
        self._lock = threading.Lock()
        self._buckets: "OrderedDict[str, Tuple[float, float]]" = OrderedDict()

    def allow(self, key: str) -> Tuple[bool, float]:
        """Return ``(allowed, retry_after_seconds)``."""

        if self.rate_per_minute <= 0:
            return True, 0.0

        with self._lock:
            now = self.clock()
            tokens, last = self._buckets.pop(key, (float(self.burst), now))
            elapsed = max(0.0, now - last)
            tokens = min(float(self.burst), tokens + elapsed * self.rate_per_second)

            if tokens >= 1.0:
                self._buckets[key] = (tokens - 1.0, now)
                self._evict()
                return True, 0.0

            self._buckets[key] = (tokens, now)
            self._evict()
            retry_after = (1.0 - tokens) / self.rate_per_second
            return False, retry_after

    def _evict(self) -> None:
        while len(self._buckets) > self.max_keys:
            self._buckets.popitem(last=False)
