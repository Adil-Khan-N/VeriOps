"""Offline unit tests for task-aware model routing."""

from unittest.mock import AsyncMock

import pytest

from veriops.adapters.base import (
    LLMAuthError,
    LLMMessage,
    LLMOutputValidationError,
    LLMRequest,
    LLMResponse,
    LLMTransientError,
)
from veriops.workflows.model_router import (
    ModelRouter,
    RoutingResult,
    select_tier,
)

# ------------------------------------------------------------------
# Fixtures and helpers
# ------------------------------------------------------------------

def make_request() -> LLMRequest:
    """Create a valid offline LLM request."""

    return LLMRequest(
        messages=[
            LLMMessage(
                role="user",
                content="Explain the error in this log.",
            )
        ]
    )

def make_response(
    provider: str = "test-provider",
    text: str = "Test response",
)->LLMResponse:
    return LLMResponse(
        text=text,
        model="test-model",
        provider=provider,
    )

def make_client(
    result: LLMResponse | Exception | None = None,
) -> AsyncMock:
    """Create a fake asynchronous LLM client."""

    client = AsyncMock()
    client.provider_name = "test-provider"

    if isinstance(result, Exception):
        client.generate.side_effect = result
    elif result is not None:
        client.generate.return_value = result

    return client


def make_router(
    local_result: LLMResponse | Exception | None = None,
    fast_result: LLMResponse | Exception | None = None,
    smart_result: LLMResponse | Exception | None = None,
) -> tuple[ModelRouter, AsyncMock, AsyncMock, AsyncMock]:
    """Create a router with three independent fake clients."""

    local = make_client(local_result)
    fast = make_client(fast_result)
    smart = make_client(smart_result)

    router = ModelRouter(
        clients={
            "local": local,
            "fast": fast,
            "smart": smart,
        }
    )

    return router, local, fast, smart


@pytest.mark.parametrize(
    ("task", "complexity", "has_local", "expected"),
    [
        ("classify", "simple", True, "local"),
        ("classify", "simple", False, "fast"),
        ("rewrite", "simple", True, "local"),
        ("rewrite", "simple", False, "fast"),
        ("qa", "simple", True, "local"),
        ("qa", "simple", False, "fast"),
        ("qa", "moderate", True, "fast"),
        ("qa", "moderate", False, "fast"),
        ("qa", "complex", True, "smart"),
        ("qa", "complex", False, "smart"),
        ("investigate", "simple", True, "smart"),
        ("investigate", "moderate", True, "smart"),
        ("action", "simple", True, "smart"),
        ("action", "complex", False, "smart"),
    ],
)
def test_select_tier(
    task: str,
    complexity: str,
    has_local: bool,
    expected: str,
) -> None:
    """Select the correct tier for each task and complexity."""

    assert (
        select_tier(
            task=task,
            complexity=complexity,
            has_local=has_local,
        )
        == expected
    )


# ------------------------------------------------------------------
# 2. Happy path: local succeeds without escalation
# ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_happy_path_local_success() -> None:
    """A successful local response must not call cloud models."""

    request = make_request()
    response = make_response(provider="ollama")

    router, local, fast, smart = make_router(
        local_result=response,
    )

    result = await router.generate(
        request,
        task="classify",
    )

    assert isinstance(result, RoutingResult)
    assert result.response == response
    assert result.selected_tier == "local"
    assert result.final_tier == "local"
    assert result.attempts == ["local"]
    assert result.escalated is False
    assert result.escalation_reasons == []

    local.generate.assert_awaited_once_with(request)
    fast.generate.assert_not_awaited()
    smart.generate.assert_not_awaited()


# ------------------------------------------------------------------
# 3. Fallback: local transient failure -> fast
# ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_local_transient_error_escalates_to_fast() -> None:
    """An offline local model should trigger fast-tier fallback."""

    request = make_request()
    response = make_response(provider="gemini")

    router, local, fast, smart = make_router(
        local_result=LLMTransientError(
            "Local model is offline",
            provider="ollama",
        ),
        fast_result=response,
    )

    result = await router.generate(
        request,
        task="classify",
    )

    assert result.response == response
    assert result.selected_tier == "local"
    assert result.final_tier == "fast"
    assert result.attempts == ["local", "fast"]
    assert result.escalated is True
    assert result.escalation_reasons == [
        "local:LLMTransientError"
    ]

    local.generate.assert_awaited_once_with(request)
    fast.generate.assert_awaited_once_with(request)
    smart.generate.assert_not_awaited()


# ------------------------------------------------------------------
# 4. Output validation failure -> fast
# ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_output_validation_error_escalates_to_fast() -> None:
    """Invalid structured output should trigger escalation."""

    request = make_request()
    response = make_response(provider="gemini")

    router, local, fast, smart = make_router(
        local_result=LLMOutputValidationError(
            "Invalid JSON response",
            provider="ollama",
        ),
        fast_result=response,
    )

    result = await router.generate(
        request,
        task="qa",
    )

    assert result.response == response
    assert result.selected_tier == "local"
    assert result.final_tier == "fast"
    assert result.attempts == ["local", "fast"]
    assert result.escalated is True
    assert result.escalation_reasons == [
        "local:LLMOutputValidationError"
    ]

    local.generate.assert_awaited_once_with(request)
    fast.generate.assert_awaited_once_with(request)
    smart.generate.assert_not_awaited()


# ------------------------------------------------------------------
# 5. Quality check failure -> fast -> smart
# ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_quality_check_failure_escalates_to_fast() -> None:
    """A failed local quality check should trigger fast fallback."""

    request = make_request()
    response = make_response(provider="gemini", text="Good answer")

    router, local, fast, smart = make_router(
        local_result=make_response(
            provider="ollama",
            text="Poor answer",
        ),
        fast_result=response,
    )

    def quality_check(response: LLMResponse) -> bool:
        return response.text == "Good answer"

    result = await router.generate(
        request,
        task="qa",
        quality_check=quality_check,
    )

    assert result.response == response
    assert result.selected_tier == "local"
    assert result.final_tier == "fast"
    assert result.attempts == ["local", "fast"]
    assert result.escalated is True
    assert result.escalation_reasons == [
        "local:quality_check_failed"
    ]

    local.generate.assert_awaited_once_with(request)
    fast.generate.assert_awaited_once_with(request)
    smart.generate.assert_not_awaited()


@pytest.mark.asyncio
async def test_quality_check_failure_cascades_to_smart() -> None:
    """Failed quality checks on local and fast should reach smart."""

    request = make_request()
    smart_response = make_response(
        provider="gemini-smart",
        text="Verified answer",
    )

    router, local, fast, smart = make_router(
        local_result=make_response(
            provider="ollama",
            text="Poor local answer",
        ),
        fast_result=make_response(
            provider="gemini-fast",
            text="Poor fast answer",
        ),
        smart_result=smart_response,
    )

    def quality_check(response: LLMResponse) -> bool:
        return response.text == "Verified answer"

    result = await router.generate(
        request,
        task="qa",
        quality_check=quality_check,
    )

    assert result.response == smart_response
    assert result.selected_tier == "local"
    assert result.final_tier == "smart"
    assert result.attempts == ["local", "fast", "smart"]
    assert result.escalated is True
    assert result.escalation_reasons == [
        "local:quality_check_failed",
        "fast:quality_check_failed",
    ]

    local.generate.assert_awaited_once_with(request)
    fast.generate.assert_awaited_once_with(request)
    smart.generate.assert_awaited_once_with(request)


# ------------------------------------------------------------------
# 6. Authentication failure must not escalate
# ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_auth_error_fails_fast_without_escalation() -> None:
    """Invalid cloud credentials must propagate immediately."""

    request = make_request()

    router, local, fast, smart = make_router(
        fast_result=LLMAuthError(
            "Invalid API key",
            provider="gemini",
            status_code=401,
        ),
    )

    with pytest.raises(LLMAuthError, match="Invalid API key"):
        await router.generate(
            request,
            task="qa",
            complexity="moderate",
        )

    local.generate.assert_not_awaited()
    fast.generate.assert_awaited_once_with(request)
    smart.generate.assert_not_awaited()


# ------------------------------------------------------------------
# 7. Final tier failure must propagate
# ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_final_smart_transient_error_is_reraised() -> None:
    """A transient failure on the final tier must propagate."""

    request = make_request()

    smart_error = LLMTransientError(
        "Smart model is unavailable",
        provider="gemini",
    )

    router, local, fast, smart = make_router(
        local_result=LLMTransientError(
            "Local model offline",
            provider="ollama",
        ),
        fast_result=LLMTransientError(
            "Fast model unavailable",
            provider="gemini",
        ),
        smart_result=smart_error,
    )

    with pytest.raises(
        LLMTransientError,
        match="Smart model is unavailable",
    ):
        await router.generate(
            request,
            task="classify",
        )

    local.generate.assert_awaited_once_with(request)
    fast.generate.assert_awaited_once_with(request)
    smart.generate.assert_awaited_once_with(request)


