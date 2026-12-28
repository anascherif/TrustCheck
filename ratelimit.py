"""
In-memory per-client token-bucket rate limiter.

Each client key (normally the client IP) gets a bucket of ``burst`` tokens
that refills at ``rate_per_minute / 60`` tokens per second. The number of
tracked clients is bounded (least recently seen are evicted) so a flood of
spoofed or rotating addresses cannot grow memory without limit.

This is per-process: with several workers each one enforces its own budget.
"""

from __future__ import annotations

import math
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass


@dataclass
class _Bucket:
    tokens: float
    updated: float


class TokenBucketLimiter:
    def __init__(
        self,
        rate_per_minute: float,
        burst: int,
        max_clients: int = 10_000,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.rate_per_second = max(0.0, float(rate_per_minute)) / 60.0
        self.burst = max(1, int(burst))
        self.max_clients = max(1, int(max_clients))
        self._clock = clock
        self._buckets: OrderedDict[str, _Bucket] = OrderedDict()
        self._lock = threading.Lock()

    @property
    def enabled(self) -> bool:
        return self.rate_per_second > 0

    def acquire(self, key: str, cost: float = 1.0) -> tuple[bool, float]:
        """Take ``cost`` tokens. Returns (allowed, retry_after_seconds)."""
        if not self.enabled:
            return True, 0.0
        now = self._clock()
        with self._lock:
            bucket = self._buckets.get(key)
            if bucket is None:
                bucket = _Bucket(tokens=float(self.burst), updated=now)
                self._buckets[key] = bucket
                while len(self._buckets) > self.max_clients:
                    self._buckets.popitem(last=False)
            else:
                elapsed = max(0.0, now - bucket.updated)
                bucket.tokens = min(float(self.burst), bucket.tokens + elapsed * self.rate_per_second)
                bucket.updated = now
                self._buckets.move_to_end(key)

            if bucket.tokens >= cost:
                bucket.tokens -= cost
                return True, 0.0
            missing = cost - bucket.tokens
            return False, max(1.0, math.ceil(missing / self.rate_per_second))

    def reset(self) -> None:
        with self._lock:
            self._buckets.clear()
