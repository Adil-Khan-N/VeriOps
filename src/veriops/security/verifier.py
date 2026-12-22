import itertools

from pydantic import BaseModel, ConfigDict, Field

from veriops.adapters.base import LLMClient, LLMMessage, LLMRequest


class ClaimListSchema(BaseModel):
    """Structured output containing claims extracted from an answer."""

    model_config = ConfigDict(frozen=True)
    claims: list[str] = Field(default_factory=list)

class ClaimVerdict(BaseModel):
    """Verification verdict for an individual claim."""

    model_config = ConfigDict(frozen=True)

    claim: str
    supported: bool
    reason: str

class ClaimVerificationSchema(BaseModel):
    """Structured output containing verification verdicts for claims."""

    model_config = ConfigDict(frozen=True)

    verdicts: list[ClaimVerdict] = Field(default_factory=list)

class VerificationResult(BaseModel):
    """Aggregated result of claim verification."""

    model_config = ConfigDict(frozen=True)

    passed: bool
    supported_ratio: float = Field(ge=0.0, le=1.0)
    verdicts: list[ClaimVerdict] = Field(default_factory=list)
    unsupported_claims: list[str] = Field(default_factory=list)

class ChainOfVerification:
    """Extract and verify answer claims against supplied evidence."""

    def __init__(
        self,
        llm_client: LLMClient,
        max_output_tokens: int = 1024,
    ) -> None:
        self.llm_client = llm_client
        self.max_output_tokens = max_output_tokens

    async def verify(
        self,
        query: str,
        draft_answer: str,
        evidence_texts: list[str],
    ) -> VerificationResult:
        # Handle empty draft answers.
        if not draft_answer.strip():
            return VerificationResult(
                passed=True,
                supported_ratio=1.0,
            )

        # --------------------------------------------------
        # PASS 1: Extract atomic factual claims.
        # --------------------------------------------------

        extraction_request = LLMRequest(
            messages=[
                LLMMessage(
                    role="system",
                    content=(
                        "Extract all distinct, independently verifiable "
                        "factual claims from the draft answer. "
                        "Do not include opinions, questions, or instructions. "
                        "Preserve the meaning of each claim."
                    ),
                ),
                LLMMessage(
                    role="user",
                    content=(
                        f"Original question:\n{query}\n\n"
                        f"Draft answer:\n{draft_answer}"
                    ),
                ),
            ],
            temperature=0.0,
            max_output_tokens=self.max_output_tokens,
            response_schema=ClaimListSchema,
        )

        extraction_response = await self.llm_client.generate(
            extraction_request
        )

        claims_result = extraction_response.parsed

        if not isinstance(claims_result, ClaimListSchema):
            raise TypeError(
                "Claim extraction did not return a valid ClaimListSchema."
            )

        claims = claims_result.claims

        # No claims to verify.
        if not claims:
            return VerificationResult(
                passed=True,
                supported_ratio=1.0,
            )

        # --------------------------------------------------
        # SHORT-CIRCUIT: No evidence available.
        # --------------------------------------------------

        if not evidence_texts:
            return VerificationResult(
                passed=False,
                supported_ratio=0.0,
                unsupported_claims=claims,
            )

        # --------------------------------------------------
        # PASS 2: Verify every claim against the evidence.
        # --------------------------------------------------

        evidence = "\n\n".join(
            f"Evidence {i + 1}:\n{text}"
            for i, text in enumerate(evidence_texts)
        )

        claims_text = "\n".join(
            f"{i + 1}. {claim}"
            for i, claim in enumerate(claims)
        )

        verification_request = LLMRequest(
            messages=[
                LLMMessage(
                    role="system",
                    content=(
                        "You are a strict evidence-based claim verifier. "
                        "Verify every provided claim independently using "
                        "ONLY the supplied evidence.\n\n"
                        "Rules:\n"
                        "1. Mark supported=True only when the evidence "
                        "directly supports the claim.\n"
                        "2. Do not use prior knowledge or assumptions.\n"
                        "3. If evidence is insufficient, ambiguous, or "
                        "contradictory, mark supported=False.\n"
                        "4. Return exactly one verdict for every claim.\n"
                        "5. Preserve each claim exactly as provided.\n"
                        "6. Explain the decision briefly in reason."
                    ),
                ),
                LLMMessage(
                    role="user",
                    content=(
                        f"Original question:\n{query}\n\n"
                        f"Claims to verify:\n{claims_text}\n\n"
                        f"Available evidence:\n{evidence}"
                    ),
                ),
            ],
            temperature=0.0,
            max_output_tokens=self.max_output_tokens,
            response_schema=ClaimVerificationSchema,
        )

        verification_response = await self.llm_client.generate(
            verification_request
        )

        verification = verification_response.parsed

        if not isinstance(verification, ClaimVerificationSchema):
            raise TypeError(
                "Claim verification did not return a valid "
                "ClaimVerificationSchema."
            )

        verdicts = verification.verdicts

        # Empty verdicts for non-empty claims must fail closed.
        if not verdicts:
            return VerificationResult(
                passed=False,
                supported_ratio=0.0,
                unsupported_claims=claims,
            )

        # --------------------------------------------------
        # AGGREGATION: Calculate final verification result.
        # --------------------------------------------------

        unsupported = [
            verdict.claim
            for verdict in verdicts
            if not verdict.supported
        ]

        supported_ratio = (
            sum(verdict.supported for verdict in verdicts)
            / len(verdicts)
        )

        passed = len(unsupported) == 0

        return VerificationResult(
            passed=passed,
            supported_ratio=supported_ratio,
            verdicts=verdicts,
            unsupported_claims=unsupported,
        )


def calibrate_abstention_threshold(
    answerable_scores: list[float],
    unanswerable_scores: list[float],
) -> tuple[float, float]:
    """Find the threshold that maximizes balanced accuracy.

    Assumption:
        score >= threshold -> answerable
        score < threshold  -> unanswerable
    """

    if not answerable_scores or not unanswerable_scores:
        raise ValueError(
            "answerable_scores and unanswerable_scores must be non-empty."
        )

    # Generate candidate thresholds.
    unique_scores = sorted(
        set(answerable_scores + unanswerable_scores)
    )

    midpoints = [
        (left + right) / 2.0
        for left, right in itertools.pairwise(unique_scores)
    ]

    candidates = sorted(set(unique_scores + midpoints))

    best_threshold = candidates[0]
    best_balanced_accuracy = -1.0

    for threshold in candidates:
        # True positive rate: answerable samples correctly classified.
        true_positive_rate = sum(
            score >= threshold
            for score in answerable_scores
        ) / len(answerable_scores)

        # True negative rate: unanswerable samples correctly classified.
        true_negative_rate = sum(
            score < threshold
            for score in unanswerable_scores
        ) / len(unanswerable_scores)

        balanced_accuracy = (
            true_positive_rate + true_negative_rate
        ) / 2.0

        if balanced_accuracy > best_balanced_accuracy:
            best_balanced_accuracy = balanced_accuracy
            best_threshold = threshold

    return best_threshold, best_balanced_accuracy


