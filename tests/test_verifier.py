
from types import SimpleNamespace

import pytest

from veriops.security.verifier import (
    ChainOfVerification,
    ClaimListSchema,
    ClaimVerdict,
    ClaimVerificationSchema,
    VerificationResult,
)
from veriops.security.verifier import calibrate_abstention_threshold


class FakeLLMClient:
    """Fake LLM client returning predefined structured responses."""

    def __init__(self, responses: list):
        self.responses = list(responses)
        self.call_count = 0

    async def generate(self, request):
        self.call_count += 1

        if not self.responses:
            raise AssertionError("Unexpected LLM call!")

        parsed = self.responses.pop(0)
        return SimpleNamespace(parsed=parsed)


@pytest.mark.asyncio
async def test_all_claims_supported():
    claims = [
        "The model has 128 parameters.",
        "The model uses attention.",
    ]

    fake_llm = FakeLLMClient([
        ClaimListSchema(claims=claims),
        ClaimVerificationSchema(
            verdicts=[
                ClaimVerdict(
                    claim=claims[0],
                    supported=True,
                    reason="Confirmed by evidence.",
                ),
                ClaimVerdict(
                    claim=claims[1],
                    supported=True,
                    reason="Confirmed by evidence.",
                ),
            ]
        ),
    ])

    verifier = ChainOfVerification(fake_llm)

    result = await verifier.verify(
        query="Describe the model.",
        draft_answer="The model has 128 parameters and uses attention.",
        evidence_texts=[
            "The model has 128 parameters and uses attention."
        ],
    )

    assert isinstance(result, VerificationResult)
    assert result.passed is True
    assert result.supported_ratio == 1.0
    assert result.unsupported_claims == []
    assert fake_llm.call_count == 2


@pytest.mark.asyncio
async def test_one_unsupported_claim():
    claims = [
        "The model has 128 parameters.",
        "The model has 64 layers.",
    ]

    fake_llm = FakeLLMClient([
        ClaimListSchema(claims=claims),
        ClaimVerificationSchema(
            verdicts=[
                ClaimVerdict(
                    claim=claims[0],
                    supported=True,
                    reason="Evidence confirms 128 parameters.",
                ),
                ClaimVerdict(
                    claim=claims[1],
                    supported=False,
                    reason="Evidence does not support 64 layers.",
                ),
            ]
        ),
    ])

    verifier = ChainOfVerification(fake_llm)

    result = await verifier.verify(
        query="Describe the model.",
        draft_answer="The model has 128 parameters and 64 layers.",
        evidence_texts=[
            "The model has 128 parameters and 128 layers."
        ],
    )

    assert result.passed is False
    assert result.supported_ratio == 0.5
    assert result.unsupported_claims == [claims[1]]
    assert fake_llm.call_count == 2


@pytest.mark.asyncio
async def test_empty_evidence_short_circuits():
    claims = [
        "The model has 128 parameters.",
        "The model uses attention.",
    ]

    fake_llm = FakeLLMClient([
        ClaimListSchema(claims=claims),
    ])

    verifier = ChainOfVerification(fake_llm)

    result = await verifier.verify(
        query="Describe the model.",
        draft_answer="The model has 128 parameters and uses attention.",
        evidence_texts=[],
    )

    assert result.passed is False
    assert result.supported_ratio == 0.0
    assert result.unsupported_claims == claims

    # Only the extraction call should happen.
    assert fake_llm.call_count == 1


@pytest.mark.asyncio
async def test_empty_draft_answer():
    fake_llm = FakeLLMClient([])

    verifier = ChainOfVerification(fake_llm)

    result = await verifier.verify(
        query="What is BM25?",
        draft_answer="   ",
        evidence_texts=[],
    )

    assert result.passed is True
    assert result.supported_ratio == 1.0
    assert result.unsupported_claims == []
    assert fake_llm.call_count == 0


@pytest.mark.asyncio
async def test_empty_extracted_claims():
    fake_llm = FakeLLMClient([
        ClaimListSchema(claims=[]),
    ])

    verifier = ChainOfVerification(fake_llm)

    result = await verifier.verify(
        query="What is BM25?",
        draft_answer="BM25 is a ranking algorithm.",
        evidence_texts=["BM25 is a ranking function."],
    )

    assert result.passed is True
    assert result.supported_ratio == 1.0
    assert result.unsupported_claims == []
    assert fake_llm.call_count == 1


def test_calibrate_threshold_clean_separation():
    threshold, balanced_accuracy = calibrate_abstention_threshold(
        answerable_scores=[0.7, 0.8, 0.9],
        unanswerable_scores=[0.1, 0.2, 0.3],
    )

    assert balanced_accuracy == 1.0
    assert 0.3 < threshold < 0.7


def test_calibrate_threshold_empty_answerable():
    with pytest.raises(ValueError):
        calibrate_abstention_threshold(
            answerable_scores=[],
            unanswerable_scores=[0.1, 0.2, 0.3],
        )


def test_calibrate_threshold_empty_unanswerable():
    with pytest.raises(ValueError):
        calibrate_abstention_threshold(
            answerable_scores=[0.7, 0.8, 0.9],
            unanswerable_scores=[],
        )
