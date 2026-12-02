"""Rate limiting and retries for API calls."""
from __future__ import annotations

import logging
import random
import time
from collections import deque
from typing import Callable

log = logging.getLogger("tradebot.net")


class RateLimiter:
    """Sliding-window limiter: at most `per_min` calls in any 60-second window."""

    def __init__(self, per_min: int, clock: Callable[[], float] = time.monotonic, sleep: Callable[[float], None] = time.sleep):
        self.per_min, self.clock, self.sleep = per_min, clock, sleep
        self.calls: deque[float] = deque()

    def acquire(self, n: int = 1) -> None:
        for _ in range(n):
            while True:
                now = self.clock()
                while self.calls and now - self.calls[0] >= 60.0:
                    self.calls.popleft()
                if len(self.calls) < self.per_min:
                    self.calls.append(now)
                    break
                self.sleep(60.0 - (now - self.calls[0]) + 0.01)


def with_retries(fn: Callable, max_retries: int, sleep: Callable[[float], None] = time.sleep, base: float = 1.0):
    for attempt in range(max_retries + 1):
        try:
            return fn()
        except (KeyboardInterrupt, TypeError, ValueError):
            raise
        except Exception as e:  # network / 429 / 5xx
            if attempt == max_retries:
                raise
            wait = base * (2**attempt) + random.uniform(0, base)
            log.warning("retry %d/%d after %s: %s", attempt + 1, max_retries, type(e).__name__, str(e)[:200])
            sleep(wait)
