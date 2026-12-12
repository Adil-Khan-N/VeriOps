import pytest
from pydantic import ValidationError

from veriops.adapters.base import (
    LLMAuthError,
    LLMClient,
    LLMError,
    LLMMessage,
    LLMRateLimitError,
    LLMRequest,
    LLMResponse,
    TokenUsage,
)


# --------------------------------------------------
# 1. LLMRequest validation tests
# --------------------------------------------------
def test_llm_request_rejects_empty_messages():
    with pytest.raises(ValidationError):
        LLMRequest(messages=[])

def test_llm_request_rejects_invalid_temperature():
    message = LLMMessage(role = "user", content = "hello")

    with pytest.raises(ValidationError):
        LLMRequest(
            messages = [message],
            temperature=3.0,
        )

# --------------------------------------------------
# 2. TokenUsage tests
# --------------------------------------------------
def test_total_tokens():
    usage = TokenUsage(
        input_tokens = 100,
        output_tokens = 50,
        cached_tokens= 20
    )

    assert usage.total_tokens == 150

def test_token_usage_is_negative():
    with pytest.raises(ValidationError):
        TokenUsage(input_tokens=-10)

# --------------------------------------------------
# 3. Exception hierarchy tests
# --------------------------------------------------
def test_llm_rate_limit_error():
    error = LLMRateLimitError(
        message="Rate Limit Exceeded",
        provider = "gemini",
    )

    assert error.retryable is True
    assert isinstance(error, LLMError)

def test_auth_error_is_not_retryable():
    err = LLMAuthError(
        message="Invalid API key",
        provider="gemini",
    )

    assert err.retryable is False
    assert isinstance(err, LLMError)

# --------------------------------------------------
# 4. LLMClient Protocol test
# --------------------------------------------------
class FakeClient:
    """Minimal client that satisfies the LLMClient protocol."""
    provider_name = "fake"

    async def generate(self, request: LLMRequest)->LLMResponse:
        pass
    async def count_tokens(self, request: LLMRequest)->int:
        pass

def test_fake_client():
    fake_client = FakeClient()
    assert isinstance(fake_client, LLMClient)
