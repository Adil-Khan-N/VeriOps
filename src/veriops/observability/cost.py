from pydantic import BaseModel, ConfigDict, Field

from veriops.adapters.base import TokenUsage


class ModelPricing(BaseModel):
    model_config = ConfigDict(frozen = True)

    input_per_1m_usd: float = Field(ge=0.0)
    output_per_1m_usd: float = Field(ge=0.0)
    cached_input_per_1m_usd: float = Field(default=0.0, ge=0.0)


DEFAULT_PRICING: dict[str, ModelPricing] = {
    "gemini-3.5-flash-lite": ModelPricing(
        input_per_1m_usd=0.0,  # Fill with verified provider pricing
        output_per_1m_usd=0.0,
        cached_input_per_1m_usd=0.0,
    ),
    "gemini-3.5-flash": ModelPricing(
        input_per_1m_usd=0.0,  # Fill with verified provider pricing
        output_per_1m_usd=0.0,
        cached_input_per_1m_usd=0.0,
    ),
    "gemini-embedding-001": ModelPricing(
        input_per_1m_usd=0.0,  # Embedding pricing can be configured separately
        output_per_1m_usd=0.0,
    ),
    "qwen2.5:1.5b": ModelPricing(
        input_per_1m_usd=0.0,
        output_per_1m_usd=0.0,
        cached_input_per_1m_usd=0.0,
    ),
}


def estimate_cost_usd(
        model: str,
        usage: TokenUsage,
        pricing_table: dict[str, ModelPricing] | None = None
):
    """Estimate model inference cost in USD."""
    table = pricing_table if pricing_table is not None else DEFAULT_PRICING
    pricing = table.get(model)

    # Local and unknown models have no configured cost.
    if pricing is None:
        return 0.0

    # Prevent cached tokens from exceeding total input tokens.
    cached_tokens = max(0, min(usage.cached_tokens, usage.input_tokens))
    uncached_tokens = max(0, usage.input_tokens - cached_tokens)

    input_cost = (
        uncached_tokens * pricing.input_per_1m_usd
        + cached_tokens * pricing.cached_input_per_1m_usd
    ) / 1_000_000

    output_cost = (
        usage.output_tokens * pricing.output_per_1m_usd
    ) / 1_000_000

    return input_cost + output_cost

def cost_per_1k_queries(
    total_cost_usd: float,
    num_queries: int,
) -> float:
    """Calculate estimated cost per 1,000 queries."""

    if num_queries <= 0:
        return 0.0

    return (total_cost_usd / num_queries) * 1_000

