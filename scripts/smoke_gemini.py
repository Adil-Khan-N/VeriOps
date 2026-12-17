"""Live smoke test for the Milestone 0 Gemini stack.

Composes:
    CachedLLMClient(SQLiteResponseCache)
      -> RetryingLLMClient(RetryPolicy)
        -> GeminiAdapter

Run from inside `veriops/`:
    uv run python scripts/smoke_gemini.py
"""

import asyncio
import sys

from pydantic import BaseModel, Field

from veriops.adapters.base import LLMError, LLMMessage, LLMRequest
from veriops.adapters.key_pool import RotatingGeminiClient
from veriops.adapters.retry import RetryingLLMClient, RetryPolicy
from veriops.config import get_settings
from veriops.observability.cache import CachedLLMClient, SQLiteResponseCache


class SmokeCheckResponse(BaseModel):
    summary: str = Field(description="One-sentence explanation.")
    key_concepts: list[str] = Field(description="Up to 3 short concepts.")


async def run_smoke_test() -> int:
    settings = get_settings()
    api_keys = settings.get_gemini_api_keys()

    if not api_keys:
        print(
            "Error: GEMINI_API_KEY is not set. Add it to veriops/.env first.",
            file=sys.stderr,
        )
        return 1

    cache = SQLiteResponseCache(settings.cache_db_path)

    try:
        gemini = RotatingGeminiClient(
            api_keys=api_keys,
            default_model=settings.fast_model,
        )
        retrying = RetryingLLMClient(
            client=gemini,
            policy=RetryPolicy(
                max_retries=settings.max_retries,
                base_delay_s=0.5,
                timeout_s=settings.request_timeout_s,
            ),
            max_concurrency=settings.max_concurrency,
        )
        client = CachedLLMClient(
            client=retrying,
            cache=cache,
            default_model=settings.fast_model,
        )

        request = LLMRequest(
            system_instruction=(
                "You are VeriOps, a concise, evidence-first engineering assistant."
            ),
            messages=[
                LLMMessage(
                    role="user",
                    content=(
                        "In one sentence, explain why Hybrid Search (BM25 + Dense) "
                        "helps when debugging error codes."
                    ),
                )
            ],
            temperature=0.0,
            max_output_tokens=256,
            response_schema=SmokeCheckResponse,
        )

        token_count = await client.count_tokens(request)
        print(f"Model: {settings.fast_model}")
        print(f"Estimated input tokens: {token_count}\n")

        print("--- Call 1 (expects live Gemini API call on first run) ---")
        resp1 = await client.generate(request)
        print(
            f"cached={resp1.cached} | latency={resp1.latency_ms:.1f}ms | "
            f"tokens={resp1.usage.total_tokens} "
            f"(in={resp1.usage.input_tokens}, out={resp1.usage.output_tokens})"
        )
        print(f"parsed={resp1.parsed}\n")

        print("--- Call 2 (identical request -> expects SQLite cache hit) ---")
        resp2 = await client.generate(request)
        print(
            f"cached={resp2.cached} | latency={resp2.latency_ms:.1f}ms | "
            f"parsed_type={type(resp2.parsed).__name__}"
        )
        print(f"parsed={resp2.parsed}")
        return 0

    except LLMError as exc:
        print(
            f"LLMError ({exc.provider}, status={exc.status_code}, "
            f"retryable={exc.retryable}): {exc.message}",
            file=sys.stderr,
        )
        return 1
    finally:
        cache.close()


def main() -> None:
    raise SystemExit(asyncio.run(run_smoke_test()))


if __name__ == "__main__":
    main()
