# 0.2 
 
 Notice two deliberate design choices in our normalized request:

  1. system_instruction: str | None = None is kept separate from messages:
      - Security: Keeps trusted developer/system rules structurally separated from untrusted user/document input.
      - Cost: Matches Gemini's & OpenAI's prefix caching behavior (static system prompt first, dynamic conversation history
      second).
  2. temperature: float = 0.0 by default:
      - For an evidence-first engineering copilot and reproducible evals, deterministic output (0.0) should be the default, not
      creative randomness (0.7–1.0).


      - LLMError(Exception) — base class for all adapter errors (stores provider: str, retryable: bool, optional status_code: int |
  None).
      - Retryable:
          - LLMRateLimitError (429 / quota throttling)
          - LLMTimeoutError (request exceeded request_timeout_s)
          - LLMTransientError (500, 502, 503, 504, network drop)
      - Non-retryable (fail fast!):
          - LLMAuthError (401 / 403 / missing API key)
          - LLMBadRequestError (400 / context length exceeded / invalid request)
          - LLMOutputValidationError (model output failed Pydantic schema parsing)

          