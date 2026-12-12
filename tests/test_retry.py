import asyncio

import pytest

from veriops.adapters.base import (
    LLMAuthError,
    LLMClient,
    LLMMessage,
    LLMRateLimitError,
    LLMRequest,
    LLMResponse,
    LLMTimeoutError,
    LLMTransientError,
)
from veriops.adapters.retry import RetryingLLMClient, RetryPolicy, call_with_retry


# --------------------------------------------------
# 1. Retries on retryable errors
# --------------------------------------------------
@pytest.mark.asyncio
async def test_retries_on_retryable_errors():
    attempts = 0
    recorded_delays = []

    async def fake_calls():
        nonlocal attempts #is defined in the outer test function
        attempts += 1

        if attempts <= 2:
            raise LLMRateLimitError(
                message = "Rate Limit Exceeded",
                provider = "gemini"
            )

        return "Success"

    async def fake_sleep(delay: float):
        recorded_delays.append(delay)

    policy = RetryPolicy(
        max_retries = 2,
        base_delay_s = 0.5,
        max_delay_s = 10.0
    )

    result = await call_with_retry(
        fn=fake_calls,
        policy = policy,
        provider="gemini",
        sleep=fake_sleep,
        rng = lambda lo, hi: hi,
    )

    assert result == "Success"
    assert attempts == 3
    assert len(recorded_delays) == 2

    assert recorded_delays == [0.5, 1.0]


# --------------------------------------------------
# 2. Fails fast on non-retryable errors
# --------------------------------------------------
@pytest.mark.asyncio
async def test_fails_on_non_recyclable_errors():
    attempts = 0
    recorded_delays = []

    async def fake_llms():
        nonlocal attempts
        attempts+=1

        raise LLMAuthError(
            message = "Invalid API key",
            provider="gemini"
        )

    async def fake_sleep(delay: float):
        recorded_delays.append(delay)

    policy = RetryPolicy(max_retries = 3)

    with pytest.raises(LLMAuthError):
        await call_with_retry(
            fn = fake_llms,
            policy = policy,
            provider="gemini",
            sleep = fake_sleep,
        )

    assert attempts == 1
    assert recorded_delays == []



# --------------------------------------------------
# 3. Exhausts all retries
# --------------------------------------------------
@pytest.mark.asyncio
async def test_exhausts_retries():
    attempts = 0
    recorded_delays = []

    async def fake_llm_call():
        nonlocal attempts
        attempts += 1

        raise LLMTransientError(
            message="Temporary provider failure",
            provider="gemini",
        )

    async def fake_sleep(delay: float):
        recorded_delays.append(delay)

    policy = RetryPolicy(
        max_retries=2,
        base_delay_s=0.5,
    )

    with pytest.raises(LLMTransientError):
        await call_with_retry(
            fn=fake_llm_call,
            policy=policy,
            provider="gemini",
            sleep=fake_sleep,
            rng=lambda lo, hi: hi,
        )

    # One initial attempt + two retries.
    assert attempts == 3
    assert len(recorded_delays) == 2

# --------------------------------------------------
# 4. Timeout converts to LLMTimeoutError and retries
# --------------------------------------------------

@pytest.mark.asyncio
async def test_timeout_converts_and_retries():
    attempts = 0
    recorded_delays = []

    async def fake_llm_call():
        nonlocal attempts
        attempts += 1

        await asyncio.sleep(0.2)
        return "This should never be returned"

    async def fake_sleep(delay: float):
        recorded_delays.append(delay)

    policy = RetryPolicy(
        max_retries=1,
        timeout_s=0.01,
    )

    with pytest.raises(LLMTimeoutError):
        await call_with_retry(
            fn=fake_llm_call,
            policy=policy,
            provider="gemini",
            sleep=fake_sleep,
            rng=lambda lo, hi: hi,
        )

    # Initial attempt + one retry.
    assert attempts == 2
    assert len(recorded_delays) == 1    



# --------------------------------------------------
# 5. Bounded concurrency
# --------------------------------------------------

@pytest.mark.asyncio
async def test_bounded_concurrency():
    in_flight = 0
    peak_in_flight = 0

    async def fake_llm_call():
        nonlocal in_flight, peak_in_flight

        in_flight += 1
        peak_in_flight = max(peak_in_flight, in_flight)

        try:
            # Keep the request active long enough for other
            # concurrent tasks to try to enter.
            await asyncio.sleep(0.05)
            return "Success"
        finally:
            in_flight -= 1

    policy = RetryPolicy(
        max_retries = 0,
        timeout_s = 2.0
    )

    semaphore = asyncio.Semaphore(2)

    # Launch six calls concurrently, sharing one semaphore.
    results = await asyncio.gather(
        *[
            call_with_retry(
                fn = fake_llm_call,
                policy=policy,
                provider="gemini",
                semaphore=semaphore
            )
            for _ in range(6)
        ]
    )

    assert results == ["Success"] * 6
    assert peak_in_flight <= 2
    assert peak_in_flight == 2
    assert in_flight == 0


class FakeClient:
    provider_name = "fake"

    async def generate(self, request: LLMRequest) ->LLMResponse:
        return LLMResponse(
            text = "Hello from client",
            model="fake-model",
            provider="fake"
        )

    async def count_tokens(self, request: LLMRequest)->int:
        return 10


# --------------------------------------------------
# 6. RetryingLLMClient implements LLMClient
# --------------------------------------------------

@pytest.mark.asyncio
async def test_retrying_client_implements_llm_client():
    client = FakeClient()

    retrying_client = RetryingLLMClient(
        client = client,
        policy = RetryPolicy()
    )

    assert isinstance(retrying_client, LLMClient)

    request = LLMRequest(
        messages = [
            LLMMessage(
                role = "user",
                content = "Hello"
            )
        ]
    )

    response = await retrying_client.generate(request)

    assert isinstance(response, LLMResponse)
    assert response.text == "Hello from client"
    assert retrying_client.provider_name == "fake"