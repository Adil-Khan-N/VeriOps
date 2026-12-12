import json

import httpx
import pytest
from pydantic import BaseModel

from veriops.adapters.base import (
    LLMMessage,
    LLMOutputValidationError,
    LLMRateLimitError,
    LLMRequest,
    LLMResponse,
    LLMTransientError,
)
from veriops.adapters.openai_compat import OpenAICompatibleAdapter


class AnswerSchema(BaseModel):
    answer: str
    confidence: float

@pytest.mark.asyncio
async def test_generate_success_url_payload_and_response():
    captured = {}

    def handler(request: httpx.Request):
        captured["url"] = str(request.url)
        captured["method"] = request.method
        captured["payload"] = json.loads(request.content)

        return httpx.Response(
            status_code = 200,
            json={
                "id": "chatcmpl-test",
                "model": "test-model",
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "Python is a programming language.",
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 20,
                    "completion_tokens": 10,
                    "total_tokens": 30,
                },
            },
        )
    
    transport = httpx.MockTransport(handler)

    async with httpx.AsyncClient(transport=transport) as client:

        adapter = OpenAICompatibleAdapter(
            base_url="http://localhost:11434/v1/",
            model="test-model",
            client=client,
        )

        request = LLMRequest(
            system_instruction="You are a helpful assistant.",
            messages=[
                LLMMessage(
                    role="user",
                    content="Explain Python.",
                )
            ],
            temperature=0.7,
            max_output_tokens=512,
        )

        response = await adapter.generate(request)

    # Verify HTTP request.
    assert captured["method"] == "POST"

    assert captured["url"] == (
        "http://localhost:11434/v1/chat/completions"
    )

    # Verify JSON payload.
    payload = captured["payload"]

    assert payload["model"] == "test-model"
    assert payload["temperature"] == 0.7
    assert payload["max_tokens"] == 512

    # System instruction should be the first message.
    assert payload["messages"] == [
        {
            "role": "system",
            "content": "You are a helpful assistant.",
        },
        {
            "role": "user",
            "content": "Explain Python.",
        },
    ]

    # Verify standardized response.
    assert isinstance(response, LLMResponse)

    assert response.text == "Python is a programming language."
    assert response.model == "test-model"
    assert response.provider == "openai_compat"
    assert response.finish_reason == "stop"

    assert response.usage.input_tokens == 20
    assert response.usage.output_tokens == 10
    assert response.usage.total_tokens == 30


@pytest.mark.asyncio
async def test_http_429_maps_to_rate_limit_error():

    def handler(request: httpx.Request):
        return httpx.Response(
            status_code=429,
            json={
                "error": {
                    "message": "Rate limit exceeded"
                }
            },
        )

    transport = httpx.MockTransport(handler)

    async with httpx.AsyncClient(transport=transport) as client:

        adapter = OpenAICompatibleAdapter(
            base_url="http://localhost:11434/v1",
            model="test-model",
            client=client,
        )

        request = LLMRequest(
            messages=[
                LLMMessage(role="user", content="Hello")
            ]
        )

        with pytest.raises(LLMRateLimitError) as exc_info:
            await adapter.generate(request)

        assert exc_info.value.status_code == 429
        assert exc_info.value.provider == "openai_compat"
        assert exc_info.value.retryable is True



@pytest.mark.asyncio
async def test_http_503_maps_to_transient_error():

    def handler(request: httpx.Request):
        return httpx.Response(
            status_code=503,
            json={
                "error": {
                    "message": "Service unavailable"
                }
            },
        )

    transport = httpx.MockTransport(handler)

    async with httpx.AsyncClient(transport=transport) as client:

        adapter = OpenAICompatibleAdapter(
            base_url="http://localhost:11434/v1",
            model="test-model",
            client=client,
        )

        request = LLMRequest(
            messages=[
                LLMMessage(role="user", content="Hello")
            ]
        )

        with pytest.raises(LLMTransientError) as exc_info:
            await adapter.generate(request)

        assert exc_info.value.status_code == 503
        assert exc_info.value.provider == "openai_compat"
        assert exc_info.value.retryable is True



@pytest.mark.asyncio
async def test_connect_error_maps_to_transient_error():

    def handler(request: httpx.Request):
        raise httpx.ConnectError(
            "Could not connect to server",
            request=request,
        )

    transport = httpx.MockTransport(handler)

    async with httpx.AsyncClient(transport=transport) as client:

        adapter = OpenAICompatibleAdapter(
            base_url="http://localhost:11434/v1",
            model="test-model",
            client=client,
        )

        request = LLMRequest(
            messages=[
                LLMMessage(role="user", content="Hello")
            ]
        )

        with pytest.raises(LLMTransientError) as exc_info:
            await adapter.generate(request)

        assert exc_info.value.provider == "openai_compat"
        assert exc_info.value.retryable is True



@pytest.mark.asyncio
async def test_structured_output_valid_json():

    captured = {}

    def handler(request: httpx.Request):

        captured["payload"] = json.loads(request.content)

        return httpx.Response(
            status_code=200,
            json={
                "model": "test-model",
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": json.dumps({
                                "answer": "Python is a programming language.",
                                "confidence": 0.98,
                            }),
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 20,
                    "completion_tokens": 15,
                },
            },
        )

    transport = httpx.MockTransport(handler)

    async with httpx.AsyncClient(transport=transport) as client:

        adapter = OpenAICompatibleAdapter(
            base_url="http://localhost:11434/v1",
            model="test-model",
            client=client,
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

    # Verify structured output.
    assert isinstance(response.parsed, AnswerSchema)

    assert response.parsed.answer == (
        "Python is a programming language."
    )

    assert response.parsed.confidence == 0.98

    # Verify that response_format was included.
    assert captured["payload"]["response_format"]["type"] == "json_schema"



@pytest.mark.asyncio
async def test_structured_output_invalid_json():

    def handler(request: httpx.Request):

        return httpx.Response(
            status_code=200,
            json={
                "model": "test-model",
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": '{"answer": "Python", "confidence": "invalid"}',
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {},
            },
        )

    transport = httpx.MockTransport(handler)

    async with httpx.AsyncClient(transport=transport) as client:

        adapter = OpenAICompatibleAdapter(
            base_url="http://localhost:11434/v1",
            model="test-model",
            client=client,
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


