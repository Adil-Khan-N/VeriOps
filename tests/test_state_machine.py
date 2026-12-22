
import asyncio
from typing import Any

import pytest

from veriops.adapters.base import LLMRequest, LLMResponse
from veriops.workflows.router import IntentRouter, RouteDecision
from veriops.workflows.state_machine import (
    AgentState,
    ProposedAction,
    VeriOpsStateMachine,
)

# ============================================================
# Fake LLM client
# ============================================================

class FakeLLMClient:
    """Offline fake implementing the LLMClient protocol."""

    provider_name = "fake"

    def __init__(self, parsed: Any = None) -> None:
        self.parsed = parsed
        self.calls: list[LLMRequest] = []

    async def generate(self, request: LLMRequest) -> LLMResponse:
        self.calls.append(request)

        return LLMResponse(
            text="Fake response",
            parsed=self.parsed,
            model="fake-model",
            provider="fake",
        )

    async def count_tokens(self, request: LLMRequest) -> int:
        return 10


# ============================================================
# IntentRouter tests
# ============================================================

class TestIntentRouter:

    def test_uses_system_instruction_and_structured_output(self):
        """Router must use system_instruction, not a system message."""

        expected = RouteDecision(
            intent="investigate",
            complexity="moderate",
            reason="Requires examining multiple pieces of evidence.",
        )

        client = FakeLLMClient(parsed=expected)
        router = IntentRouter(llm_client=client)

        result = asyncio.run(
            router.route("Why is retry_worker.py returning 502 errors?")
        )

        assert result == expected
        assert len(client.calls) == 1

        request = client.calls[0]

        # Instructions must use the dedicated system_instruction field.
        assert request.system_instruction is not None
        assert request.system_instruction.strip() != ""

        # No system role should appear inside messages.
        assert all(
            message.role != "system"
            for message in request.messages
        )

        # User query must be passed as a user message.
        assert len(request.messages) == 1
        assert request.messages[0].role == "user"
        assert "502 errors" in request.messages[0].content

        # Structured output must request RouteDecision.
        assert request.response_schema is RouteDecision

        # Classification should be deterministic.
        assert request.temperature == 0.0

    @pytest.mark.parametrize(
        "query",
        [
            "",
            " ",
            "\t",
            "\n",
            "   \t\n   ",
        ],
    )
    def test_rejects_empty_queries(self, query: str):
        client = FakeLLMClient()
        router = IntentRouter(llm_client=client)

        with pytest.raises(ValueError):
            asyncio.run(router.route(query))

        # Invalid queries must never reach the LLM.
        assert client.calls == []


# ============================================================
# State machine helper functions
# ============================================================

def make_route_fn(intent: str):
    """Return a fake router handler."""

    async def route(state: AgentState) -> RouteDecision:
        return RouteDecision(
            intent=intent,
            complexity="simple",
            reason="Offline test routing.",
        )

    return route


async def fake_retrieve(state: AgentState) -> AgentState:
    """Return some fake evidence."""

    state.evidence.append("Redis retry configuration found.")
    return state


async def fake_verify(state: AgentState) -> AgentState:
    """Mark evidence as verified."""

    state.verified = True
    state.draft_answer = "The Redis retry configuration is valid."
    return state


# ============================================================
# QA workflow tests
# ============================================================

class TestQAWorkflow:

    def test_qa_path(self):
        """QA should follow route -> retrieve -> verify -> finalize."""

        machine = VeriOpsStateMachine(
            route_fn=make_route_fn("qa"),
            retrieve_fn=fake_retrieve,
            verify_fn=fake_verify,
        )

        state = asyncio.run(
            machine.run("What is the default Redis timeout?")
        )

        assert state.intent == "qa"

        assert state.history == [
            "route",
            "retrieve",
            "verify",
            "finalize",
        ]

        assert state.stopped_reason == "completed"
        assert state.final_answer == state.draft_answer
        assert state.verified is True


# ============================================================
# Investigation workflow tests
# ============================================================

class TestInvestigationWorkflow:

    def test_retrieve_verify_loop_succeeds_on_second_attempt(self):
        """
        First verification fails.
        Second verification succeeds.
        """

        attempts = {"retrieve": 0, "verify": 0}

        async def retrieve(state: AgentState) -> AgentState:
            attempts["retrieve"] += 1

            state.evidence.append(
                f"Evidence from attempt {attempts['retrieve']}"
            )

            return state

        async def verify(state: AgentState) -> AgentState:
            attempts["verify"] += 1

            # First attempt fails; second attempt succeeds.
            state.verified = attempts["verify"] == 2

            if state.verified:
                state.draft_answer = (
                    "The 502 error is caused by retry handling."
                )

            return state

        machine = VeriOpsStateMachine(
            route_fn=make_route_fn("investigate"),
            retrieve_fn=retrieve,
            verify_fn=verify,
        )

        state = asyncio.run(
            machine.run("Investigate the 502 retry bug.")
        )

        assert attempts["retrieve"] == 2
        assert attempts["verify"] == 2

        assert state.history == [
            "route",
            "retrieve",
            "verify",
            "retrieve",
            "verify",
            "finalize",
        ]

        assert state.verified is True
        assert state.stopped_reason == "completed"
        assert state.final_answer == state.draft_answer


# ============================================================
# Action / Human-in-the-Loop tests
# ============================================================

class TestHITLGate:

    @staticmethod
    async def fake_propose_action(
        state: AgentState,
    ) -> AgentState:
        state.proposed_action = ProposedAction(
            tool_name="create_github_issue",
            args={"title": "Redis pool exhaustion"},
            reason="Track the Redis connection bug.",
            idempotency_key="redis-pool-001",
        )
        return state

    def test_action_pauses_while_awaiting_approval(self):
        """An unapproved action must never execute automatically."""

        machine = VeriOpsStateMachine(
            route_fn=make_route_fn("action"),
            retrieve_fn=fake_retrieve,
            verify_fn=fake_verify,
            propose_action_fn=self.fake_propose_action,
        )

        state = asyncio.run(
            machine.run("Create a GitHub issue for the Redis bug.")
        )

        assert state.proposed_action is not None
        assert state.proposed_action.tool_name == "create_github_issue"

        assert state.history == [
            "route",
            "retrieve",
            "verify",
            "propose_action",
            "hitl_gate",
        ]

        assert state.hitl_approved is None
        assert state.stopped_reason == "awaiting_hitl"

    def test_rejected_action_stops_at_hitl_gate(self):
        """An explicitly rejected action must not execute."""

        async def propose_rejected_action(
            state: AgentState,
        ) -> AgentState:
            state.proposed_action = ProposedAction(
                tool_name="create_github_issue",
                args={"title": "Redis bug"},
                reason="Track the issue.",
                idempotency_key="redis-pool-002",
            )

            # Simulate an explicit human rejection.
            state.hitl_approved = False
            return state

        machine = VeriOpsStateMachine(
            route_fn=make_route_fn("action"),
            retrieve_fn=fake_retrieve,
            verify_fn=fake_verify,
            propose_action_fn=propose_rejected_action,
        )

        state = asyncio.run(
            machine.run("Create a GitHub issue for the Redis bug.")
        )

        assert state.hitl_approved is False
        assert state.stopped_reason == "hitl_rejected"
        assert state.current_node == "finalize"

        assert state.history[-2:] == [
            "hitl_gate",
            "finalize",
        ]
