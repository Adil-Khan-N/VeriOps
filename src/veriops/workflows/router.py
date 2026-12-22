from typing import Literal

from pydantic import BaseModel, ConfigDict

from veriops.adapters.base import LLMClient, LLMMessage, LLMRequest

Intent = Literal["qa", "investigate", "action"]
Complexity = Literal["simple", "moderate", "complex"]

class RouteDecision(BaseModel):
    model_config = ConfigDict(frozen=True)

    intent: Intent
    complexity: Complexity
    reason: str

class IntentRouter:
    def __init__(
            self, 
            llm_client: LLMClient,
            max_output_tokens: int = 512
    )->None:
        self.llm_client = llm_client
        self.max_output_tokens = max_output_tokens


    async def route(
            self,
            query: str
    )->RouteDecision:
        if not query.strip():
            raise ValueError("Query Cannot be Empty")

        system_instruction = """
        You are an intent classification router for VeriOps.

        Classify the user's query into exactly one intent:

        - qa: Simple knowledge lookup answerable through RAG.
        - investigate: Multi-step debugging, code inspection,
          or investigation requiring multiple pieces of evidence.
        - action: Requests involving proposed or actual
          state-changing operations.

        Also classify complexity:

        - simple: Straightforward, narrow task.
        - moderate: Requires some reasoning or multiple evidence sources.
        - complex: Requires substantial investigation or coordination.

        Return a concise reason for both classifications.
        """

        request = LLMRequest(
            messages=[
                LLMMessage(role="user", content=query)
            ],
            system_instruction=system_instruction,
            temperature=0.0,
            max_output_tokens=self.max_output_tokens,
            response_schema=RouteDecision,
        )

        response = await self.llm_client.generate(request)

        if not isinstance(response.parsed, RouteDecision):
            raise TypeError("LLM returned an invalid routing decision.")

        return response.parsed

