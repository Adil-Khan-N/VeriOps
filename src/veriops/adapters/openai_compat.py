import time

import httpx
from pydantic import ValidationError

from veriops.adapters.base import (
    LLMBadRequestError,
    LLMOutputValidationError,
    LLMRequest,
    LLMResponse,
    LLMTimeoutError,
    LLMTransientError,
    TokenUsage,
    map_http_status_to_error,
)


class OpenAICompatibleAdapter:
    def __init__(
        self,
        base_url: str,
        api_key: str | None = None,
        model: str | None = None,
        provider_name: str = "openai_compat",
        timeout: float = 30.0,
        client: httpx.AsyncClient | None = None    #dependency injection.  
    ):

        self.base_url = base_url.rstrip("/")
        self.model = model
        self.provider_name = provider_name

        headers = {
            "Content-Type": "application/json"
        }

        if api_key:
            headers["authorization"] = f"Bearer {api_key}"

        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(
            headers=headers,
            timeout=timeout,
        )

        self.endpoint = f"{self.base_url}/chat/completions"


    def _build_messages(self, request: LLMRequest) -> list[dict]:
        """
        Convert standardized LLMMessage objects
        into OpenAI-compatible message dictionaries.
        """

        messages = []

        # Add system instruction if provided.
        if request.system_instruction:
            messages.append({
                "role": "system",
                "content": request.system_instruction,
            })

        # Convert the remaining messages.
        for message in request.messages:
            messages.append({
                "role": message.role,
                "content": message.content,
            })

        return messages

    async def generate(self, request: LLMRequest)->LLMResponse:
        start_time = time.perf_counter()

        model = request.model or self.model

        if not model:
            raise LLMBadRequestError(
                message="No model specified.",
                provider=self.provider_name,
            )

        payload = {
            "model": model,
            "messages": self._build_messages(request),
            "temperature": request.temperature,
            "max_tokens": request.max_output_tokens
        }

        if request.response_schema is not None:
            schema = request.response_schema.model_json_schema()

            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": request.response_schema.__name__,
                    "strict": True,
                    "schema": schema,
                }
            }

        try:
            response = await self._client.post(
                self.endpoint,
                json = payload  
            )

            response.raise_for_status()

        except httpx.TimeoutException as exc:
            raise LLMTimeoutError(
                message=str(exc),
                provider=self.provider_name,
            ) from exc

        except httpx.HTTPStatusError as exc:
            status_code = exc.response.status_code

            raise map_http_status_to_error(
                status_code=status_code,
                message=exc.response.text,
                provider=self.provider_name,
            ) from exc

        except httpx.RequestError as exc:
            raise LLMTransientError(
                message=str(exc),
                provider=self.provider_name,
            ) from exc

        latency_ms = (
            time.perf_counter() - start_time
        ) * 1000

        try:
            data = response.json()

            choice = data["choices"][0]
            text = choice["message"]["content"] or ""

        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise LLMTransientError(
                message=f"Invalid provider response: {exc}",
                provider=self.provider_name,
            ) from exc

        parsed = None
        if request.response_schema is not None:
            try:
                parsed = request.response_schema.model_validate_json(text)

            except ValidationError as exc:
                raise LLMOutputValidationError(
                    message=str(exc),
                    provider=self.provider_name,
                ) from exc

        # Extract token usage.
        usage_data = data.get("usage") or {}

        prompt_details = usage_data.get(
            "prompt_tokens_details"
        ) or {}

        usage = TokenUsage(
            input_tokens=usage_data.get("prompt_tokens", 0),
            output_tokens=usage_data.get("completion_tokens", 0),
            cached_tokens=prompt_details.get("cached_tokens", 0),
        )

        return LLMResponse(
            text=text,
            parsed=parsed,
            model=data.get("model", model),
            provider=self.provider_name,
            usage=usage,
            finish_reason=choice.get("finish_reason"),
            latency_ms=latency_ms,
        )


    async def count_tokens(self, request: LLMRequest) -> int:
        """
        Rough token estimate.

        Exact token counting requires the tokenizer
        associated with the selected model.
        """

        messages = self._build_messages(request)

        total_characters = sum(
            len(message["content"])
            for message in messages
        )

        return max(1, total_characters//4)

    async def close(self):
        """Close the HTTP client if this adapter owns it."""

        if self._owns_client:
            await self._client.aclose()