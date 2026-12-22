from collections.abc import Callable, Mapping
from typing import Literal

from pydantic import BaseModel, Field

from veriops.adapters.base import (
    LLMAuthError,
    LLMClient,
    LLMOutputValidationError,
    LLMRateLimitError,
    LLMRequest,
    LLMResponse,
    LLMTimeoutError,
    LLMTransientError,
)
from veriops.workflows.router import Complexity

Tier = Literal["local", "fast", "smart"]
TIER_ORDER: tuple[Tier, ...] = ("local", "fast", "smart")
TaskType = Literal["classify", "rewrite", "qa", "investigate", "action"]

class RoutingResult(BaseModel):
    response: LLMResponse
    selected_tier: Tier
    final_tier: Tier
    attempts: list[Tier]
    escalated: bool
    escalation_reasons: list[str] = Field(default_factory=list)

def select_tier(
        task: TaskType, 
        complexity: Complexity = "simple", 
        has_local: bool = True
)->Tier:
    if task in ("classify", "rewrite"):
        return "local" if has_local else "fast"

    if task in ("investigate", "action") or complexity == "complex":
        return "smart"

    if complexity == "moderate":
        return "fast"

    return "local" if has_local else "fast"

class ModelRouter:
    """Route requests across local, fast, and smart LLM clients."""

    def __init__(
        self,
        clients: Mapping[Tier, LLMClient],
        tier_order: tuple[Tier, ...] = TIER_ORDER,
    ) -> None:
        """Initialize the router with configured model clients."""

        if not clients:
            raise ValueError("At least one LLM client must be configured.")

        invalid_tiers = set(clients) - set(tier_order)
        if invalid_tiers:
            raise ValueError(
                f"Configured clients contain unknown tiers: {invalid_tiers}"
            )

        self._clients = dict(clients)
        self._tier_order = tier_order

    def _escalation_chain(self, start_tier: Tier) -> list[Tier]:
        """Return configured tiers from the starting tier upward."""

        start_index = self._tier_order.index(start_tier)

        return [
            tier
            for tier in self._tier_order[start_index:]
            if tier in self._clients
        ]

    async def generate(
        self,
        request: LLMRequest,
        task: TaskType = "qa",
        complexity: Complexity = "simple",
        quality_check: Callable[[LLMResponse], bool] | None = None,
    ) -> RoutingResult:
        """Generate a response, escalating when necessary."""

        selected = select_tier(
            task=task,
            complexity=complexity,
            has_local="local" in self._clients,
        )

        chain = self._escalation_chain(selected)

        if not chain:
            raise RuntimeError(
                f"No configured model tier available at or above {selected!r}."
            )

        attempts: list[Tier] = []
        escalation_reasons: list[str] = []

        for index, tier in enumerate(chain):
            attempts.append(tier)
            is_last = index == len(chain) - 1

            try:
                response = await self._clients[tier].generate(request)

            except LLMAuthError:
                raise

            except (
                LLMTransientError,
                LLMTimeoutError,
                LLMRateLimitError,
                LLMOutputValidationError,
            ) as exc:
                if is_last: 
                    raise

                escalation_reasons.append(
                    f"{tier}:{type(exc).__name__}"
                )

                continue

            if(
                quality_check is not None
                and not quality_check(response)
                and not is_last
            ):
                escalation_reasons.append(
                    f"{tier}:quality_check_failed"
                )
                continue

            return RoutingResult(
                response=response,
                selected_tier=selected,
                final_tier=tier,
                attempts=attempts,
                escalated=len(attempts) > 1,
                escalation_reasons=escalation_reasons,
            )

        # Defensive fallback: normally the final tier either returns
        # successfully or raises its original exception.
        raise RuntimeError("Model routing completed without a response.")
