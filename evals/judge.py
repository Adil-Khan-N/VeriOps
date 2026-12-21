from pydantic import BaseModel, ConfigDict

from veriops.adapters.base import LLMClient, LLMMessage, LLMRequest


class JudgeVerdict(BaseModel):
    model_config = ConfigDict(frozen=True)

    faithful: bool
    answers_query: bool
    reason: str

class LLMJudge:
    def __init__(self, client: LLMClient):
        self.client = client

    async def evaluate(
            self,
            query: str,
            evidence_texts: list[str],
            answer: str
    )->JudgeVerdict:
        """Evaluate an answer against the query and retrieved evidence."""
        evidence = "\n\n".join(
            f"[Evidence {i + 1}]\n{text}"
            for i, text in enumerate(evidence_texts)
        )

        if not evidence:
            evidence = "(No evidence provided.)"

        prompt = f"""You are an impartial evaluator of RAG-generated answers.

Evaluate the answer using the user's query and the provided evidence.

QUERY:
{query}

EVIDENCE:
{evidence}

ANSWER:
{answer}

Evaluate two independent criteria:

1. faithful:
   Is every factual claim in the answer supported by the provided evidence?
   Mark false if the answer contains unsupported or contradictory claims.

2. answers_query:
   Does the answer actually address the user's question?
   Mark false if it is irrelevant, incomplete, or does not answer the question.

Provide a concise explanation in reason.

Be strict and evidence-based. Do not assume facts that are not present in the evidence.
"""

        request = LLMRequest(
            messages=[
                LLMMessage(role = "user", content = prompt),
            ],
            temperature=0.0,
            response_schema=JudgeVerdict,
            max_output_tokens=1024,
        )

        response = await self.client.generate(request)

        if response.parsed is not None:
            return JudgeVerdict.model_validate(response.parsed)

        # Fallback if the adapter returns structured JSON as text.
        return JudgeVerdict.model_validate_json(response.text)

def compute_judge_agreement(
    predictions: list[bool],
    labels: list[bool],
) -> float:
    """Calculate the fraction of judge predictions matching human labels."""

    if not predictions or len(predictions) != len(labels):
        raise ValueError(
            "predictions and labels must have equal, non-empty lengths"
        )

    matches = sum(
        prediction == label
        for prediction, label in zip(predictions, labels, strict=True)
    )

    return matches / len(labels)


def compute_cohens_kappa(
    predictions: list[bool],
    labels: list[bool],
) -> float:
    """Calculate Cohen's kappa for two binary classification lists."""

    if not predictions or len(predictions) != len(labels):
        raise ValueError(
            "predictions and labels must have equal, non-empty lengths"
        )

    n = len(labels)

    observed_agreement = sum(
        prediction == label
        for prediction, label in zip(predictions, labels, strict=True)
    ) / n

    predicted_true = sum(predictions) / n
    predicted_false = 1.0 - predicted_true

    actual_true = sum(labels) / n
    actual_false = 1.0 - actual_true

    expected_agreement = (
        predicted_true * actual_true
        + predicted_false * actual_false
    )

    if expected_agreement == 1.0:
        return 1.0 if observed_agreement == 1.0 else 0.0

    return (
        observed_agreement - expected_agreement
    ) / (1.0 - expected_agreement)
