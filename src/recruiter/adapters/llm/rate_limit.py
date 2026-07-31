"""Shared token-bucket rate limiter.

Replaces the original `time.sleep(5)` calls. The difference matters:

  - `sleep(5)` is unconditional. It pays 5s even when the last call took 8s and
    no throttling was anywhere near.
  - A bucket only blocks when the *rate* would actually be exceeded, and it is
    shared, so N concurrent workers converge on one global rate rather than
    each independently hammering the provider.

This is the in-process version. The distributed equivalent (Redis) is the same
algorithm with the state moved out; the interface does not change.
"""

import threading
import time


class TokenBucket:
    """Classic token bucket. Thread-safe, monotonic-clock based."""

    def __init__(self, rate_per_second: float, capacity: float | None = None) -> None:
        if rate_per_second <= 0:
            raise ValueError("rate_per_second must be > 0")
        self._rate = rate_per_second
        # Default burst of exactly 1 -> strictly smooth pacing. Allowing a
        # burst equal to the rate would let N workers fire N calls the instant
        # the process starts, which is the thundering herd this exists to stop.
        # Pass `capacity` explicitly if a deliberate burst allowance is wanted.
        self._capacity = capacity if capacity is not None else 1.0
        self._tokens = self._capacity
        self._last = time.monotonic()
        self._lock = threading.Lock()

    def acquire(self, tokens: float = 1.0) -> float:
        """Block until `tokens` are available. Returns seconds actually waited."""
        waited = 0.0
        while True:
            with self._lock:
                now = time.monotonic()
                self._tokens = min(
                    self._capacity, self._tokens + (now - self._last) * self._rate
                )
                self._last = now
                if self._tokens >= tokens:
                    self._tokens -= tokens
                    return waited
                deficit = tokens - self._tokens
                sleep_for = deficit / self._rate
            time.sleep(sleep_for)
            waited += sleep_for
