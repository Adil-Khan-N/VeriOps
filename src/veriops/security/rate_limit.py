
import threading
import time

from collections import defaultdict, deque
from collections.abc import Callable


class SlidingWindowRateLimiter:
    """In-memory, per-user sliding-window rate limiter."""

    def __init__(
        self,
        max_requests: int,
        window_s: float,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if isinstance(max_requests, bool) or not isinstance(max_requests, int):
            raise TypeError("max_requests must be an integer")

        if max_requests <= 0:
            raise ValueError("max_requests must be positive")

        if window_s <= 0:
            raise ValueError("window_s must be positive")

        self.max_requests = max_requests
        self.window_s = window_s
        self.clock = clock

        self._requests: defaultdict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, user_id: str) -> bool:
        """Return whether this user is allowed to make another request."""

        if not isinstance(user_id, str):
            raise TypeError("user_id must be a string")

        if not user_id.strip():
            raise ValueError("user_id cannot be empty")

        with self._lock:
            now = self.clock()
            cutoff = now - self.window_s

            timestamps = self._requests[user_id]

            # Remove timestamps outside the active sliding window.
            while timestamps and timestamps[0] <= cutoff:
                timestamps.popleft()

            # Enforce the per-user request limit.
            if len(timestamps) >= self.max_requests:
                return False

            timestamps.append(now)
            return True
