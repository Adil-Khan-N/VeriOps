import time
from collections.abc import Awaitable, Callable
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from veriops.workflows.router import RouteDecision

NodeName = Literal["route", "retrieve", "verify", "propose_action", "hitl_gate", "finalize"]
Intent = Literal["qa", "investigate", "action"]

class ProposedAction(BaseModel):
    model_config = ConfigDict(frozen=True)

    tool_name: str
    args: dict[str, Any] = Field(default_factory=dict)
    reason: str
    idempotency_key: str

class AgentState(BaseModel):
    query: str
    intent: Intent | None = None
    current_node: NodeName = "route"
    step_count: int = 0
    tokens_used: int = 0
    evidence: list[str] = Field(default_factory=list)
    draft_answer: str = ""
    verified: bool = False
    proposed_action: ProposedAction | None = None
    hitl_approved: bool | None = None
    final_answer: str = ""
    stopped_reason: str | None = None
    history: list[NodeName] = Field(default_factory=list)

class BudgetLimits(BaseModel):
    model_config = ConfigDict(frozen=True)

    max_steps: int = Field(default=6, ge = 1)
    max_tokens: int = Field(default=12_000, ge = 1)
    timeout_s: float = Field(default=60.0, gt = 0)

class VeriOpsStateMachine:
    """Explicit, bounded state machine for VeriOps workflows."""
    def __init__(
            self,
            route_fn: Callable[
                [AgentState], Awaitable[RouteDecision]
            ],
            retrieve_fn: Callable[
                [AgentState], Awaitable[AgentState]
            ],
            verify_fn: Callable[
                [AgentState], Awaitable[AgentState]
            ],
            propose_action_fn: Callable[
                [AgentState], Awaitable[AgentState]
            ] | None = None,
            limits: BudgetLimits | None = None,
            clock: Callable[[], float] = time.monotonic,
    )->None:
        self.route_fn = route_fn
        self.retrieve_fn = retrieve_fn
        self.verify_fn = verify_fn
        self.propose_action_fn = propose_action_fn
        self.limits = limits if limits is not None else BudgetLimits()
        self.clock = clock

    async def run(self, query: str) -> AgentState:
        """Execute the workflow until completion or a stopping condition."""

        state = AgentState(query=query)
        start = self.clock()

        while True:
            # 1. Check budgets before executing the next node.
            if state.step_count >= self.limits.max_steps:
                state.stopped_reason = "max_steps_exceeded"
                return state

            if state.tokens_used > self.limits.max_tokens:
                state.stopped_reason = "max_tokens_exceeded"
                return state

            if self.clock() - start >= self.limits.timeout_s:
                state.stopped_reason = "timeout_exceeded"
                return state

            # 2. Record the node being visited.
            node = state.current_node
            state.history.append(node)
            state.step_count+=1

            # 3. Execute the appropriate node.
            if node == "route":
                decision = await self.route_fn(state)
                state.intent = decision.intent
                state.current_node = "retrieve"

            elif node == "retrieve":
                state = await self.retrieve_fn(state)
                state.current_node = "verify"

            elif node == "verify":
                state = await self.verify_fn(state)

                if state.intent == "qa":
                    state.current_node = "finalize"

                elif state.intent == "investigate":
                    state.current_node = (
                        "finalize" if state.verified else "retrieve"
                    )

                elif state.intent == "action":
                    state.current_node = "propose_action"

            elif node == "propose_action":
                if self.propose_action_fn is None:
                    state.stopped_reason = "action_handler_unavailable"
                    return state

                state = await self.propose_action_fn(state)
                state.current_node = "hitl_gate"

            elif node == "hitl_gate":
                # Never automatically approve an action.
                if state.hitl_approved is None:
                    state.stopped_reason = "awaiting_hitl"
                    return state

                if state.hitl_approved is False:
                    state.stopped_reason = "hitl_rejected"
                    state.current_node = "finalize"

                else:
                    state.stopped_reason = "completed"
                    state.current_node = "finalize"

            elif node == "finalize":
                if state.stopped_reason is None:
                    state.stopped_reason = "completed"

                if not state.final_answer:
                    state.final_answer = state.draft_answer

                return state



