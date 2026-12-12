from typing import Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field, computed_field


class LLMError(Exception):
    """
    Base exception for all LLM adapter errors.
    """
    retryable = False
    def __init__(
            self,
            message: str,
            provider: str,
            status_code:int | None = None
    ):
        super().__init__(message) 

        self.message = message
        self.provider = provider
        self.status_code = status_code

        #type(self) - It returns the actual class of the current object.
        self.retryable = type(self).retryable 


class LLMRateLimitError(LLMError):
    """Raised when the provider throttles requests."""
    retryable = True

class LLMTimeoutError(LLMError):
    """Raised when an LLM request exceeds its timeout."""
    retryable = True

class LLMTransientError(LLMError):
    """Raised for temporary server or network failures."""
    retryable = True

class LLMAuthError(LLMError):
    """Raised for authentication or authorization failures."""
    retryable = False


class LLMBadRequestError(LLMError):
    """Raised when the request is invalid or exceeds context limits."""
    retryable = False

class LLMOutputValidationError(LLMError):
    """Raised when model output fails schema validation."""
    retryable = False

###
Role = Literal["system", "user", "assistant"]

class LLMMessage(BaseModel):
    model_config = ConfigDict(frozen = True) #It makes the model immutable (prevents normal attribute reassignment).
    role: Role
    content: str = Field(min_length = 1)

class TokenUsage(BaseModel):
    model_config = ConfigDict(frozen=True)
    input_tokens: int = Field(default=0, ge = 0)
    output_tokens:int = Field(default = 0, ge = 0)
    cached_tokens: int = Field(default=0, ge = 0)

    @computed_field
    @property
    def total_tokens(self)->int:
        return self.input_tokens + self.output_tokens

class LLMRequest(BaseModel):
    messages: list[LLMMessage] = Field(min_length=1)
    system_instruction: str | None = None
    model: str | None = None
    temperature: float = Field(default = 0.0, ge = 0.0, le = 2.0)
    max_output_tokens: int = Field(default = 1024, gt = 0)
    response_schema: type[BaseModel] | None = None

class LLMResponse(BaseModel):
    text: str
    parsed: BaseModel | None = None
    model: str
    provider: str
    usage: TokenUsage = Field(default_factory=TokenUsage)
    finish_reason: str | None = None
    latency_ms: float = Field(default = 0.0, ge = 0.0)
    cached:bool = False

@runtime_checkable
class LLMClient(Protocol): #structural Sub-Typing - Duck Typing
    provider_name: str

    async def generate(self, request: LLMRequest) -> LLMResponse:
        ...

    async def count_tokens(self, request: LLMRequest) -> int:
        ...

def map_http_status_to_error(
    status_code: int,
    message: str,
    provider: str,
) -> LLMError:
    """Map HTTP status codes to standardized LLM errors."""

    if status_code in (401, 403):
        return LLMAuthError(
            message=message,
            provider=provider,
            status_code=status_code,
        )

    if status_code == 429:
        return LLMRateLimitError(
            message=message,
            provider=provider,
            status_code=status_code,
        )

    if status_code >= 500:
        return LLMTransientError(
            message=message,
            provider=provider,
            status_code=status_code,
        )

    if status_code in (400, 404, 413, 422):
        return LLMBadRequestError(
            message=message,
            provider=provider,
            status_code=status_code,
        )

    return LLMError(
        message=message,
        provider=provider,
        status_code=status_code,
    )