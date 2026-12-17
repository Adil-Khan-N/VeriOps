from types import SimpleNamespace

import httpx
import pytest
from google.genai.errors import APIError
from pydantic import BaseModel

from veriops.adapters.base import (
    LLMAuthError,
    LLMClient,
    LLMMessage,
    LLMOutputValidationError,
    LLMRateLimitError,
    LLMRequest,
    LLMTimeoutError,
    LLMTransientError,
)
from veriops.adapters.gemini import GeminiAdapter


class AnswerSchema(BaseModel):
    answer: str
    confidence: float

class FakeModels:
    def __init__(self, response=None, error=None):
        self.generate_kwargs = None
        self.count_tokens_kwargs = None

        self.response = response
        self.error = error

    async def generate_content(self, **kwargs):
        self.generate_kwargs = kwargs

        if self.error is not None:
            raise self.error

        if self.response is not None:
            return self.response

        return SimpleNamespace(
            text = "Hello, I am Gemini",
            usage_metadata = SimpleNamespace(
                prompt_token_count=100,
                candidates_token_count=50,
                cached_content_token_count=20,
            ),
            candidates=[
                SimpleNamespace(
                    finish_reason="STOP"
                )
            ],
        )

    async def count_tokens(self, **kwargs):
        self.count_tokens_kwargs = kwargs

        return SimpleNamespace(
            total_tokens=150
        )

class FakeGenAIClient:

    def __init__(self, response=None, error = None):
        self.models = FakeModels(
            response = response,
            error = error
        )

        self.aio = SimpleNamespace(
            models=self.models
        )

@pytest.mark.asyncio
async def test_role_mapping():
    fake_client = FakeGenAIClient()
    adapter = GeminiAdapter(
        default_model="gemini-3.5-flash",
        client=fake_client
    )

    request = LLMRequest(
        messages = [
            LLMMessage(
                role = "user",
                content = "Hello"
            ),
            LLMMessage(
                role = "assistant",
                content = "Hi there!"
            )
        ]
    )

    await adapter.generate(request)

    contents = fake_client.models.generate_kwargs["contents"]

    assert contents == [
        {
            "role":"user",
            "parts": [{"text": "Hello"}],
        },
        {
            "role": "model",
            "parts": [{"text": "Hi there!"}],
        }
    ]

@pytest.mark.asyncio
async def test_system_instruction():
    fake_client = FakeGenAIClient()
    adapter = GeminiAdapter(
        default_model="gemini-3.5-model",
        client=fake_client
    )

    request = LLMRequest(
        system_instruction="You are a helpful Python Tutor",
        messages=[
            LLMMessage(
                role="user",
                content="Explain decorators.",
            )
        ],
    )

    await adapter.generate(request)

    config = fake_client.models.generate_kwargs["config"]
    assert config.system_instruction == (
        "You are a helpful Python Tutor"
    )

@pytest.mark.asyncio
async def test_token_usage():
    fake_client = FakeGenAIClient()
    adapter = GeminiAdapter(
        default_model="gemini-3.5-flash",
        client = fake_client
    )

    request = LLMRequest(
        messages=[
            LLMMessage(
                role="user",
                content="Hello Gemini",
            )
        ]
    )

    response = await adapter.generate(request)

    assert response.usage.input_tokens == 100
    assert response.usage.output_tokens == 50
    assert response.usage.cached_tokens == 20

    assert response.usage.total_tokens == 150


@pytest.mark.asyncio
async def test_structured_output_valid_json():
    fake_response = SimpleNamespace(
        text='{"answer": "Python is a language", "confidence": 0.98}',
        usage_metadata=None,
        candidates=[
            SimpleNamespace(finish_reason="STOP")
        ],
    )

    fake_client = FakeGenAIClient(response=fake_response)

    adapter = GeminiAdapter(
        default_model="gemini-3.5-flash",
        client=fake_client,
    )

    request = LLMRequest(
        messages=[
            LLMMessage(
                role="user",
                content="What is Python?",
            )
        ],
        response_schema=AnswerSchema,
    )

    response = await adapter.generate(request)

    assert isinstance(response.parsed, AnswerSchema)

    assert response.parsed.answer == "Python is a language"
    assert response.parsed.confidence == 0.98

    assert response.text == (
        '{"answer": "Python is a language", "confidence": 0.98}'
    )


@pytest.mark.asyncio
async def test_structured_output_invalid_json():

    fake_response = SimpleNamespace(
        text='{"answer": "Python is a language", "confidence": "invalid"',
        usage_metadata=None,
        candidates=[],
    )
    fake_client = FakeGenAIClient(response=fake_response)
    adapter = GeminiAdapter(
        default_model="gemini-3.5-flash",
        client=fake_client,
    )

    request = LLMRequest(
        messages=[
            LLMMessage(
                role="user",
                content="What is Python?",
            )
        ],
        response_schema=AnswerSchema,
    )

    with pytest.raises(LLMOutputValidationError):
        await adapter.generate(request)

@pytest.mark.asyncio
async def test_api_error_429_maps_to_rate_limit_error():

    api_error = APIError(
        code=429,
        response_json={
            "error": {
                "message": "Rate limit exceeded"
            }
        },
    )

    fake_client = FakeGenAIClient(error=api_error)

    adapter = GeminiAdapter(
        default_model="gemini-3.5-flash",
        client=fake_client,
    )

    request = LLMRequest(
        messages=[
            LLMMessage(
                role="user",
                content="Hello",
            )
        ]
    )

    with pytest.raises(LLMRateLimitError) as exc_info:
        await adapter.generate(request)

    assert exc_info.value.provider == "gemini"
    assert exc_info.value.status_code == 429
    assert exc_info.value.retryable is True

@pytest.mark.asyncio
async def test_api_error_401_maps_to_auth_error():

    api_error = APIError(
        code=401,
        response_json={
            "error": {
                "message": "Invalid API key"
            }
        },
    )

    fake_client = FakeGenAIClient(error=api_error)

    adapter = GeminiAdapter(
        default_model="gemini-3.5-flash",
        client=fake_client,
    )

    request = LLMRequest(
        messages=[
            LLMMessage(
                role="user",
                content="Hello",
            )
        ]
    )

    with pytest.raises(LLMAuthError) as exc_info:
        await adapter.generate(request)

    assert exc_info.value.provider == "gemini"
    assert exc_info.value.status_code == 401
    assert exc_info.value.retryable is False


@pytest.mark.asyncio
async def test_connect_error_maps_to_transient_error():
    fake_client = FakeGenAIClient(
        error=httpx.ConnectError("TLS handshake failed")
    )
    adapter = GeminiAdapter(
        default_model="gemini-3.5-flash",
        client=fake_client,
    )
    request = LLMRequest(
        messages=[LLMMessage(role="user", content="Hello")]
    )

    with pytest.raises(LLMTransientError) as exc_info:
        await adapter.generate(request)

    assert exc_info.value.provider == "gemini"
    assert exc_info.value.retryable is True


@pytest.mark.asyncio
async def test_timeout_error_maps_to_llm_timeout_error():
    fake_client = FakeGenAIClient(
        error=httpx.ReadTimeout("Timed out waiting for Gemini")
    )
    adapter = GeminiAdapter(
        default_model="gemini-3.5-flash",
        client=fake_client,
    )
    request = LLMRequest(
        messages=[LLMMessage(role="user", content="Hello")]
    )

    with pytest.raises(LLMTimeoutError) as exc_info:
        await adapter.generate(request)

    assert exc_info.value.provider == "gemini"
    assert exc_info.value.retryable is True



@pytest.mark.asyncio
async def test_count_tokens():
    fake_client = FakeGenAIClient()

    adapter = GeminiAdapter(
        default_model="gemini-3.5-flash",
        client=fake_client,
    )

    request = LLMRequest(
        messages=[
            LLMMessage(
                role="user",
                content="Explain Python decorators.",
            )
        ]
    )

    token_count = await adapter.count_tokens(request)

    assert token_count == 150

    kwargs = fake_client.models.count_tokens_kwargs

    assert kwargs["model"] == "gemini-3.5-flash"
    assert kwargs["contents"] == [
        {
            "role": "user",
            "parts": [{"text": "Explain Python decorators."}],
        }
    ]


def test_gemini_adapter_implements_llm_client():
    adapter = GeminiAdapter(
        client=FakeGenAIClient(),
    )

    assert isinstance(adapter, LLMClient)