
import pytest

from evals.judge import (
    JudgeVerdict,
    LLMJudge,
    compute_cohens_kappa,
    compute_judge_agreement,
)
from veriops.adapters.base import LLMRequest


class FakeLLMResponse:
    def __init__(self, parsed):
        self.parsed = parsed


class FakeLLMClient:
    provider_name = "fake"

    def __init__(self, verdict: JudgeVerdict):
        self.verdict = verdict
        self.last_request: LLMRequest | None = None

    async def generate(self, request: LLMRequest):
        self.last_request = request
        return FakeLLMResponse(parsed=self.verdict)

    async def count_tokens(self, request: LLMRequest) -> int:
        return 0


@pytest.mark.asyncio
async def test_llm_judge_returns_structured_verdict_and_formats_prompt():
    expected = JudgeVerdict(
        faithful=True,
        answers_query=True,
        reason="The answer is supported by the evidence and addresses the question.",
    )
    client = FakeLLMClient(verdict=expected)
    judge = LLMJudge(client)

    result = await judge.evaluate(
        query="What causes Redis connection pool exhaustion?",
        evidence_texts=[
            "The application opens more Redis connections than the configured pool allows.",
            "Connections are not returned to the pool after requests finish.",
        ],
        answer="The pool can be exhausted when too many connections are opened "
        "or connections are not returned.",
    )

    assert result == expected
    assert isinstance(result, JudgeVerdict)

    request = client.last_request
    assert request is not None
    assert request.response_schema is JudgeVerdict
    assert request.temperature == 0.0
    assert request.max_output_tokens == 1024

    prompt = "\n".join(
        message.content for message in request.messages
    )

    assert "What causes Redis connection pool exhaustion?" in prompt
    assert "The application opens more Redis connections" in prompt
    assert "Connections are not returned to the pool" in prompt
    assert "The pool can be exhausted when too many connections are opened" in prompt


@pytest.mark.asyncio
async def test_llm_judge_handles_empty_evidence():
    expected = JudgeVerdict(
        faithful=False,
        answers_query=False,
        reason="No evidence was provided.",
    )
    client = FakeLLMClient(verdict=expected)
    judge = LLMJudge(client)

    result = await judge.evaluate(
        query="What is BM25?",
        evidence_texts=[],
        answer="BM25 is a keyword retrieval algorithm.",
    )

    assert result == expected

    prompt = "\n".join(
        message.content for message in client.last_request.messages
    )
    assert "(No evidence provided.)" in prompt


def test_compute_judge_agreement_100_percent():
    predictions = [True, False, True, False]
    labels = [True, False, True, False]

    assert compute_judge_agreement(predictions, labels) == 1.0


def test_compute_judge_agreement_50_percent():
    predictions = [True, True, False, False]
    labels = [True, False, True, False]

    assert compute_judge_agreement(predictions, labels) == 0.5


def test_compute_judge_agreement_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        compute_judge_agreement(
            predictions=[True, False],
            labels=[True],
        )


def test_compute_judge_agreement_rejects_empty_inputs():
    with pytest.raises(ValueError):
        compute_judge_agreement(predictions=[], labels=[])


def test_compute_cohens_kappa_perfect_agreement():
    predictions = [True, False, True, False]
    labels = [True, False, True, False]

    assert compute_cohens_kappa(predictions, labels) == 1.0


def test_compute_cohens_kappa_chance_agreement():
    # Observed agreement = 0.5.
    # Expected agreement by chance = 0.5.
    predictions = [True, True, False, False]
    labels = [True, False, True, False]

    assert compute_cohens_kappa(predictions, labels) == 0.0
