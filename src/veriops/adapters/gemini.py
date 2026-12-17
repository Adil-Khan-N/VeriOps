import time
from typing import Any, ClassVar

import httpx
from google import genai
from google.genai import types
from google.genai.errors import APIError
from pydantic import BaseModel, ConfigDict, PrivateAttr, ValidationError

from veriops.adapters.base import (
    LLMAuthError,
    LLMOutputValidationError,
    LLMRequest,
    LLMResponse,
    LLMTimeoutError,
    LLMTransientError,
    TokenUsage,
    map_http_status_to_error,
)

try:
    import httpx2
except ImportError:  # pragma: no cover - optional runtime transport used by google-genai
    httpx2 = None  # type: ignore[assignment]

_TIMEOUT_ERRORS: tuple[type[Exception], ...] = tuple(
    cls
    for cls in (
        TimeoutError,
        httpx.TimeoutException,
        getattr(httpx2, "TimeoutException", None),
    )
    if cls is not None
)

_TRANSIENT_ERRORS: tuple[type[Exception], ...] = tuple(
    cls
    for cls in (
        OSError,
        httpx.RequestError,
        getattr(httpx2, "RequestError", None),
    )
    if cls is not None
)


class GeminiAdapter(BaseModel):
    provider_name: ClassVar[str] = "gemini"

    api_key: str | None = None
    default_model: str
    _client: Any = PrivateAttr()
    
    model_config = ConfigDict(arbitrary_types_allowed=True)

    def __init__(
            self,
            api_key: str | None = None,
            default_model: str = "gemini-3.5-flash",
            client: Any | None = None
    ):
        # Only require an API key if no client was injected.
        if client is None:
            if not api_key or not api_key.strip():
                raise LLMAuthError(
                    message="A non-empty API key is required.",
                    provider=self.provider_name,
                )

            client = genai.Client(api_key=api_key)

        super().__init__(
            default_model=default_model
        )

        self._client = client

    def _build_contents(self, request: LLMRequest):
        contents = []
        system_messages = []

        if request.system_instruction:
            system_messages.append(request.system_instruction)

        for message in request.messages:
            role = message.role
            content = message.content

            if role == "system":
                system_messages.append(content)

            elif role == "assistant":
                contents.append({
                    "role": "model",
                    "parts": [{"text": content}],
                })

            elif role == "user":
                contents.append({
                    "role": "user",
                    "parts": [{"text": content}],
                })

            else:
                raise ValueError(f"Unsupported message role: {role}")

        system_instruction = (
            "\n\n".join(system_messages)
            if system_messages
            else None
        )

        return contents, system_instruction


    async def generate(self, request: LLMRequest)->LLMResponse:
        model = request.model or self.default_model
        contents, system_instruction = self._build_contents(request)
        config_kwargs = {
            "temperature": request.temperature,
            "max_output_tokens": request.max_output_tokens,
            "system_instruction": system_instruction,
        }

        if request.response_schema is not None:
            config_kwargs["response_mime_type"] = "application/json"
            config_kwargs["response_schema"] = request.response_schema

        config = types.GenerateContentConfig(**config_kwargs)
        start_time= time.perf_counter()

        try:
            response = await self._client.aio.models.generate_content(
                model = model,
                contents = contents,
                config = config
            )

        except APIError as exc:
            raise map_http_status_to_error(
                exc.code,
                str(exc),
                self.provider_name
            ) from exc

        except _TIMEOUT_ERRORS as exc:
            raise LLMTimeoutError(
                message=str(exc) or "Gemini request timed out.",
                provider=self.provider_name,
            ) from exc

        except _TRANSIENT_ERRORS as exc:
            raise LLMTransientError(
                message=str(exc) or "Transient Gemini network error.",
                provider=self.provider_name,
            ) from exc

        latency_ms = (time.perf_counter() - start_time) * 1000

        text = response.text or ""
        usage_metadata = response.usage_metadata

        usage = TokenUsage(
            input_tokens=(
                usage_metadata.prompt_token_count or 0
                if usage_metadata else 0
            ),
            output_tokens=(
                usage_metadata.candidates_token_count or 0
                if usage_metadata else 0
            ),
            cached_tokens=(
                usage_metadata.cached_content_token_count or 0
                if usage_metadata else 0
            ),
        )

        finish_reason = None

        if response.candidates:
            candidate = response.candidates[0]

            if candidate.finish_reason is not None:
                finish_reason = str(candidate.finish_reason)

        parsed = None

        if request.response_schema is not None:
            try:
                parsed = request.response_schema.model_validate_json(text)
            except ValidationError as exc:
                raise LLMOutputValidationError(
                    message=(
                        f"Gemini returned invalid structured output "
                        f"(finish_reason={finish_reason}): {exc}"
                    ),
                    provider=self.provider_name,
                ) from exc

        return LLMResponse(
            text = text,
            parsed = parsed,
            model = model,
            provider = self.provider_name,
            usage = usage,
            finish_reason=finish_reason,
            latency_ms=latency_ms
        )


    async def count_tokens(self, request: LLMRequest)->int:
        model = request.model or self.default_model
        contents, _ = self._build_contents(request)

        try:
            response = await self._client.aio.models.count_tokens(
                model = model,
                contents = contents,
            )

            return response.total_tokens or 0

        except APIError as exc:
            raise map_http_status_to_error(
                exc.code,
                str(exc),
                self.provider_name
            )from exc

        except _TIMEOUT_ERRORS as exc:
            raise LLMTimeoutError(
                message=str(exc) or "Gemini count_tokens timed out.",
                provider=self.provider_name,
            ) from exc

        except _TRANSIENT_ERRORS as exc:
            raise LLMTransientError(
                message=str(exc) or "Transient Gemini network error.",
                provider=self.provider_name,
            ) from exc

