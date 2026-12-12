# Architecture Decision Records (ADRs) — VeriOps

This log records *why* key engineering and AI/ML design choices were made so future changes don't accidentally undo critical invariants.

---

## ADR-001: Centralized Typed Configuration (`pydantic-settings`)
- **Context:** Scattering `os.getenv(...)` calls across modules causes silent typos, unvalidated types, and accidental secret leakage in logs.
- **Decision:** Centralize all runtime settings in `Settings(BaseSettings)` (`src/veriops/config.py`) with `env_prefix="VERIOPS_"`, `SecretStr` for `gemini_api_key`, and numeric validation bounds (`gt=0`, `ge=0`, `ge=1`).
- **Trade-off:** Requires explicit `validation_alias="GEMINI_API_KEY"` for unprefixed provider keys, in exchange for fail-fast startup validation and safe secret masking.

---

## ADR-002: `LLMClient` Structural Protocol & Normalized Request/Response Models
- **Context:** Calling `google-genai` or `httpx` directly inside RAG, workflows, or evals locks the codebase to one vendor and makes unit testing expensive.
- **Decision:** Define a `@runtime_checkable` `LLMClient(Protocol)` (`src/veriops/adapters/base.py`) with normalized `LLMRequest`, `LLMResponse`, `LLMMessage`, and `TokenUsage` models, plus a shared `LLMError` hierarchy (`retryable=True/False`).
- **Key Sub-Decisions:**
  1. **`system_instruction` kept separate from `messages`:** Enforces a security instruction hierarchy (untrusted user/doc content cannot masquerade as system rules) and improves provider-side prefix caching (static system prompt stays first).
  2. **`temperature=0.0` default:** An evidence-first engineering copilot and reproducible eval suite require deterministic outputs by default rather than creative sampling.
  3. **Structural `Protocol` over `abc.ABC`:** Any test double implementing `provider_name`, `generate`, and `count_tokens` satisfies `LLMClient` without inheritance boilerplate.
  4. **Separated `LLMOutputValidationError` vs. `LLMTransientError`:** Transient server/network failures benefit from blind exponential backoff, whereas schema validation failures need error-feedback repair rather than blind retries.

---

## ADR-003: Decorator Pattern for Retries, Full Jitter & Bounded Concurrency
- **Context:** Putting retry loops, timeouts, and semaphores inside each provider adapter duplicates complex concurrency code across `GeminiAdapter` and `OpenAICompatibleAdapter`.
- **Decision:** Isolate resilience in `call_with_retry` and `RetryingLLMClient` (`src/veriops/adapters/retry.py`) wrapping any `LLMClient`.
- **Key Concurrency Invariants:**
  1. **Never hold `asyncio.Semaphore` across `await sleep(...)`:** Releasing the concurrency slot before backing off prevents head-of-line slot starvation when multiple tasks hit `429`.
  2. **Full Jitter (`uniform(0, min(max_delay, base_delay * 2**attempt))`):** Prevents synchronized thundering-herd retry spikes.
  3. **Dependency-injected `sleep` and `rng`:** Keeps unit tests deterministic and millisecond-fast.

---

## ADR-004: Anti-Corruption Adapters & `$0` Offline Testability
- **Context:** Gemini (`google-genai`) and OpenAI-compatible endpoints (Ollama, OpenAI, vLLM) differ in role names (`"model"` vs. `"assistant"`), system prompt placement, usage metadata fields, and exception types. Also, we have a live Gemini API key only (no paid OpenAI/Anthropic keys).
- **Decision:** Build thin anti-corruption adapters (`GeminiAdapter`, `OpenAICompatibleAdapter`) sharing `map_http_status_to_error(...)`, validating `response_schema` locally with `model_validate_json()`, and accepting injected `client` / `httpx.AsyncClient` instances in `__init__`.
- **Consequence:** Both adapters are 100% unit-tested in `pytest` (`FakeGenAIClient` and `httpx.MockTransport`) with zero network calls and `$0` API spend, while `OpenAICompatibleAdapter` supports local CPU inference via Ollama (`/v1/chat/completions`).

---

## ADR-005: Exact SQLite Cache Outside Retry (`CachedLLMClient -> RetryingLLMClient -> Adapter`)
- **Context:** Repeated eval and RAG debugging runs waste API quota, latency, and money if identical deterministic requests hit the network every time.
- **Decision:** Implement `SQLiteResponseCache` + `CachedLLMClient` (`src/veriops/observability/cache.py`), composed *outside* `RetryingLLMClient`.
- **Key Sub-Decisions:**
  1. **Schema-aware SHA-256 key:** Hash `provider`, `model`, `system_instruction`, `messages`, `temperature`, `max_output_tokens`, and `response_schema.model_json_schema()` so editing a Pydantic field automatically invalidates stale cached JSON.
  2. **Bypass when `temperature > 0.0`:** Preserves sampling diversity when non-deterministic generation is explicitly requested.
  3. **Re-hydrate `parsed` on cache hit:** Store serialized response JSON (`parsed=None`) in SQLite and re-validate `request.response_schema.model_validate_json(text)` upon cache hit so callers receive a real typed `BaseModel` instance.
  4. **Decorator order (`Cached -> Retrying -> Adapter`):** Cache hits return in ~0 ms without acquiring semaphores, timers, or retry wrappers; cache misses still get full retry/timeout protection.
