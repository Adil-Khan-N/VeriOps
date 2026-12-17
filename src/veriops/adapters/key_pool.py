from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import Awaitable, Callable, Sequence

from veriops.adapters.base import (
    LLMAuthError,
    LLMClient,
    LLMRateLimitError,
    LLMRequest,
    LLMResponse,
)
from veriops.adapters.gemini import GeminiAdapter


class NoActiveAPIKeysError(RuntimeError):
    """Raised when every key in the pool has been disabled."""


class APIKeyPool:
    """Thread- and async-safe round-robin API key pool with cooldowns and disabling."""

    def __init__(
        self,
        keys: Sequence[str],
        cooldown_s: float = 61.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        cleaned = [key.strip() for key in keys if key.strip()]
        if not cleaned:
            raise ValueError("At least one non-empty API key is required.")
        if cooldown_s <= 0:
            raise ValueError("cooldown_s must be positive.")

        self._keys: tuple[str, ...] = tuple(cleaned)
        self._cooldown_s = cooldown_s
        self._clock = clock
        self._cooldown_until: list[float] = [0.0] * len(cleaned)
        self._disabled: list[bool] = [False] * len(cleaned)
        self._cursor = 0
        self._lock = threading.Lock()

    @property
    def size(self) -> int:
        return len(self._keys)

    @property
    def active_count(self) -> int:
        with self._lock:
            return sum(not disabled for disabled in self._disabled)

    def acquire_now(self) -> tuple[int, str, float]:
        """Pick the next ready active key, or return wait time until earliest cools down."""
        with self._lock:
            now = self._clock()
            n = len(self._keys)
            active_indices = [i for i in range(n) if not self._disabled[i]]
            if not active_indices:
                raise NoActiveAPIKeysError("All API keys are disabled.")

            for offset in range(n):
                idx = (self._cursor + offset) % n
                if self._disabled[idx]:
                    continue
                if self._cooldown_until[idx] <= now:
                    self._cursor = (idx + 1) % n
                    return idx, self._keys[idx], 0.0

            earliest_idx = min(
                active_indices,
                key=lambda i: self._cooldown_until[i],
            )
            wait_s = max(0.0, self._cooldown_until[earliest_idx] - now)
            return earliest_idx, self._keys[earliest_idx], wait_s

    def mark_rate_limited(self, index: int, cooldown_s: float | None = None) -> None:
        """Put the given key index on cooldown after a 429 rate-limit response."""
        duration = self._cooldown_s if cooldown_s is None else cooldown_s
        with self._lock:
            until = self._clock() + duration
            self._cooldown_until[index] = max(self._cooldown_until[index], until)

    def mark_disabled(self, index: int) -> int:
        """Permanently disable a key for this pool and return remaining active count."""
        with self._lock:
            self._disabled[index] = True
            return sum(not disabled for disabled in self._disabled)

    async def acquire(
        self,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> tuple[int, str]:
        """Acquire a ready key asynchronously, sleeping only if all keys are cooling down."""
        while True:
            idx, key, wait_s = self.acquire_now()
            if wait_s <= 0.0:
                return idx, key
            await sleep(wait_s)

    def acquire_sync(
        self,
        sleep: Callable[[float], None] = time.sleep,
    ) -> tuple[int, str]:
        """Acquire a ready key synchronously, sleeping only if all keys are cooling down."""
        while True:
            idx, key, wait_s = self.acquire_now()
            if wait_s <= 0.0:
                return idx, key
            sleep(wait_s)


class RotatingGeminiClient:
    """LLMClient rotating across Gemini keys on 429 rate limits and 401/403 denials."""

    provider_name = "gemini"

    def __init__(
        self,
        api_keys: Sequence[str] | None = None,
        default_model: str = "gemini-3.5-flash",
        cooldown_s: float = 61.0,
        max_cooldown_cycles: int = 2,
        clients: Sequence[LLMClient] | None = None,
        pool: APIKeyPool | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        if max_cooldown_cycles < 0:
            raise ValueError("max_cooldown_cycles must be >= 0.")

        if clients is not None:
            if not clients:
                raise ValueError("At least one client is required.")
            self._clients: list[LLMClient] = list(clients)
            self._pool = pool or APIKeyPool(
                [f"client-{i}" for i in range(len(self._clients))],
                cooldown_s=cooldown_s,
            )
            if self._pool.size != len(self._clients):
                raise ValueError("pool size must match number of clients.")
        else:
            keys = [k.strip() for k in (api_keys or []) if k.strip()]
            if not keys:
                raise LLMAuthError(
                    message="At least one non-empty Gemini API key is required.",
                    provider=self.provider_name,
                )
            self._pool = pool or APIKeyPool(keys, cooldown_s=cooldown_s)
            self._clients = [
                GeminiAdapter(api_key=key, default_model=default_model)
                for key in keys
            ]

        self._max_cooldown_cycles = max_cooldown_cycles
        self._sleep = sleep

    async def _run_with_rotation[T](
        self,
        action: Callable[[LLMClient], Awaitable[T]],
    ) -> T:
        max_attempts = len(self._clients) * (1 + self._max_cooldown_cycles)
        last_error: LLMRateLimitError | LLMAuthError | None = None

        for _ in range(max_attempts):
            try:
                idx, _ = await self._pool.acquire(sleep=self._sleep)
            except NoActiveAPIKeysError as exc:
                if last_error is not None:
                    raise last_error from exc
                raise LLMAuthError(
                    message="All Gemini API keys are disabled.",
                    provider=self.provider_name,
                ) from exc

            try:
                return await action(self._clients[idx])
            except LLMRateLimitError as exc:
                last_error = exc
                self._pool.mark_rate_limited(idx)
            except LLMAuthError as exc:
                last_error = exc
                if self._pool.mark_disabled(idx) == 0:
                    raise

        assert last_error is not None
        raise last_error

    async def generate(self, request: LLMRequest) -> LLMResponse:
        return await self._run_with_rotation(lambda client: client.generate(request))

    async def count_tokens(self, request: LLMRequest) -> int:
        return await self._run_with_rotation(
            lambda client: client.count_tokens(request)
        )
