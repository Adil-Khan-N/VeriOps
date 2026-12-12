# VeriOps

**Evidence-First Engineering & Operations Copilot**

VeriOps is a production-minded AI engineering system designed to answer technical questions over codebases, runbooks, and incident logs with verifiable `[1]` citations, safe tool execution, rigorous offline evaluations, and smart local/cloud model routing.

> **Current Status:** **Milestone 0 Complete** (Provider-agnostic async LLM backbone, resilience, adapters, and SQLite response caching). See [`../README.md`](../README.md) for the full roadmap through Milestones 1–5.

---

## Implemented Architecture (Milestone 0)

```text
Application / Evals
  └─▶ CachedLLMClient (SQLiteResponseCache, schema-aware SHA-256 keys)
        └─▶ RetryingLLMClient (asyncio.Semaphore + timeout + full-jitter backoff)
              ├─▶ GeminiAdapter (google-genai async SDK + Pydantic structured outputs)
              └─▶ OpenAICompatibleAdapter (httpx.AsyncClient for Ollama / OpenAI / vLLM)
```

### Key Features Implemented
- **Typed Fail-Fast Configuration** ([`src/veriops/config.py`](src/veriops/config.py)): `pydantic-settings` with `VERIOPS_` env prefix, numeric bounds, and `SecretStr` masking for API keys.
- **Vendor-Independent Contract** ([`src/veriops/adapters/base.py`](src/veriops/adapters/base.py)): `@runtime_checkable` `LLMClient` Protocol, normalized `LLMRequest` / `LLMResponse` / `TokenUsage`, separated `system_instruction`, and retryable vs. fatal `LLMError` hierarchy.
- **Async Resilience** ([`src/veriops/adapters/retry.py`](src/veriops/adapters/retry.py)): `RetryPolicy`, `call_with_retry`, and `RetryingLLMClient` decorator with per-attempt `asyncio.wait_for` timeouts, `asyncio.Semaphore` concurrency bounds (released before sleeping), and full-jitter exponential backoff.
- **Concrete Adapters:**
  - [`src/veriops/adapters/gemini.py`](src/veriops/adapters/gemini.py) — Google Gemini API (`generate` + `count_tokens`, role normalization, structured output validation).
  - [`src/veriops/adapters/openai_compat.py`](src/veriops/adapters/openai_compat.py) — Any `/v1/chat/completions` endpoint (local CPU Ollama, OpenAI, vLLM) via `httpx.AsyncClient`.
- **Deterministic SQLite Response Cache** ([`src/veriops/observability/cache.py`](src/veriops/observability/cache.py)): SHA-256 cache keys hashing provider, model, prompts, sampling params, and `response_schema.model_json_schema()`, with automatic Pydantic re-hydration on cache hits.

---

## Project Structure

```text
veriops/
├── src/veriops/
│   ├── config.py                  # Typed Settings (pydantic-settings)
│   ├── adapters/
│   │   ├── base.py                # LLMClient Protocol, schemas, error taxonomy
│   │   ├── retry.py               # RetryPolicy, call_with_retry, RetryingLLMClient
│   │   ├── gemini.py              # Google Gemini adapter
│   │   └── openai_compat.py       # OpenAI-compatible / Ollama adapter
│   └── observability/
│       └── cache.py               # SQLiteResponseCache + CachedLLMClient
├── scripts/
│   └── smoke_gemini.py            # Live Gemini API + retry + SQLite cache smoke test
├── tests/                         # Deterministic unit & mock-transport tests
├── docs/
│   ├── DECISIONS.md               # Architecture Decision Records (ADRs)
│   ├── Learn.md                   # Study & concept notes
│   ├── RESULTS.md                 # Eval scoreboard (starts in Milestone 1)
│   ├── ERROR_ANALYSIS.md          # Trace error coding log (Milestone 3)
│   └── THREAT_MODEL.md            # OWASP LLM Top 10 threat model (Milestone 4)
├── evals/                         # Golden dataset & eval runner (Milestone 1)
└── pyproject.toml
```

---

## Setup & Usage

### 1. Install Dependencies (`uv`)
```powershell
cd veriops
uv sync
```

### 2. Configure Environment
Copy `.env.example` to `.env` and add your Gemini API key (`.env` is gitignored):
```powershell
Copy-Item .env.example .env
```

### 3. Run Tests & Linter (No API Key Required)
All unit tests run offline using `FakeGenAIClient`, `httpx.MockTransport`, and temporary SQLite databases (`tmp_path`):
```powershell
uv run pytest
uv run ruff check .
```

### 4. Run Live Gemini Smoke Test (Optional, Uses `.env` Key)
Tests `GeminiAdapter` $\to$ `RetryingLLMClient` $\to$ `CachedLLMClient` end-to-end against the real Gemini API (structured JSON output + cache miss followed by a `0 ms` SQLite cache hit):
```powershell
uv run python scripts/smoke_gemini.py
```
