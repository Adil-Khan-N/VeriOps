import asyncio
import random
from collections.abc import Awaitable, Callable
from typing import Protocol

from pydantic import BaseModel, Field

from veriops.adapters.base import (
    LLMClient,
    LLMError,
    LLMRequest,
    LLMResponse,
    LLMTimeoutError,
)


class RetryPolicy(BaseModel):
    max_retries: int = Field(default = 3, ge=0)
    base_delay_s: float = Field(default = 3.0, gt = 0)
    max_delay_s: float = Field(default = 10.0, gt = 0)
    timeout_s: float = Field(default = 30.0, gt = 0)

    def compute_delay(
            self,
            attempt: int,
            rng: Callable[[float, float], float] = random.uniform
    )->float:

        if(attempt < 0):
            raise ValueError("attempt must be greater >= 0")

        exponential_delay = self.base_delay_s * (2 ** attempt)
        capped_delay = min(exponential_delay, self.max_delay_s)
        return rng(0, capped_delay)


# T = TypeVar("T")
        
async def call_with_retry[T](  
        fn: Callable[[], Awaitable[T]],
        policy: RetryPolicy,
        provider: str = "unknown",
        semaphore: asyncio.Semaphore | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        rng: Callable[[float, float], float] = random.uniform
)->T:

    async def _run_attempt(
            fn: Callable[[], Awaitable[T]],
            timeout_s: float,
            semaphore: asyncio.Semaphore | None,
            provider:str,
    ) -> T:
        try:
            if semaphore is None:
                return await asyncio.wait_for(
                    fn(),
                    timeout=timeout_s
                )
            async with semaphore:
                return await asyncio.wait_for(
                    fn(),
                    timeout=timeout_s
                )
        except TimeoutError as exc:
            raise LLMTimeoutError(
                f"Request timed out after {timeout_s}s",
                provider=provider,
            ) from exc

    
    for attempt in range(policy.max_retries + 1):
        try:
            return await _run_attempt(
                fn = fn,
                timeout_s= policy.timeout_s,
                semaphore=semaphore,
                provider=provider
            )

        except LLMError as exc:
            # Do not retry permanent errors.
            if not exc.retryable:
                raise

            # Stop after exhausting the retry allowance.
            if attempt == policy.max_retries:
                raise

            delay = policy.compute_delay(
                attempt,
                rng = rng
            )

            await sleep(delay)

    raise RuntimeError("Retry loop exited unexpectedly")


class RetryingLLMClient(Protocol):
    def __init__(
            self,
            client: LLMClient,
            policy: RetryPolicy,
            max_concurrency: int = 5
    ):
        self._client = client
        self._policy = policy
        self.sempahore = asyncio.Semaphore(max_concurrency)

    @property
    def provider_name(self) -> str:
        return self._client.provider_name

    async def generate(
            self,
            request: LLMRequest,
    )->LLMResponse:
        return await call_with_retry(
            fn=lambda: self._client.generate(request),
            policy = self._policy,
            provider = self.provider_name,
            semaphore = self.sempahore
        )

    async def count_tokens(
            self,
            request: LLMRequest,
    )->int:
        return await call_with_retry(
            fn=lambda: self._client.count_tokens(request),
            policy = self._policy,
            provider = self.provider_name,
            semaphore = self.sempahore
        )

