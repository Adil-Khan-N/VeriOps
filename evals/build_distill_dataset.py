
"""Build deterministic SFT and DPO datasets from RAG evaluations."""

import random
import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

from veriops.workflows.rag_qa import (
    RAGAnswerSchema,
    SearchResult,
    verify_and_map_citations,
)

# ------------------------------------------------------------------
# Types
# ------------------------------------------------------------------

RejectionReason = Literal[
    "fabricated_citation",
    "uncited_answer",
    "false_abstention",
    "model_failure",
]

NegativeReason = Literal[
    "fabricated_citation",
    "uncited_answer",
    "false_abstention",
]


# ------------------------------------------------------------------
# 1. Dataset models
# ------------------------------------------------------------------


class SFTExample(BaseModel):
    """Supervised fine-tuning example."""

    model_config = ConfigDict(frozen=True)

    case_id: str
    messages: list[dict[str, str]]
    source_model: str


class DPOExample(BaseModel):
    """Direct preference optimization example."""

    model_config = ConfigDict(frozen=True)

    case_id: str
    prompt: str
    chosen: str
    rejected: str
    rejection_reason: RejectionReason



# ------------------------------------------------------------------
# 2. SFT example generation
# ------------------------------------------------------------------


def build_sft_example(
    case_id: str,
    system_prompt: str,
    user_prompt: str,
    answer: RAGAnswerSchema,
    expected_abstain: bool,
    retrieved_chunks: list[SearchResult],
    source_model: str,
) -> SFTExample | None:
    """Build an SFT example only from correctly grounded answers."""

    # The model's abstention behavior must match the expected behavior.
    if answer.abstained != expected_abstain:
        return None

    # Answerable responses must pass citation verification.
    if not expected_abstain:
        forced_abstain, _citations = verify_and_map_citations(
            answer,
            retrieved_chunks,
        )

        if forced_abstain:
            return None

    return SFTExample(
        case_id=case_id,
        messages=[
            {
                "role": "system",
                "content": system_prompt,
            },
            {
                "role": "user",
                "content": user_prompt,
            },
            {
                "role": "assistant",
                "content": answer.model_dump_json(),
            },
        ],
        source_model=source_model,
    )


# ------------------------------------------------------------------
# 3. DPO negative generation
# ------------------------------------------------------------------

def build_dpo_negative(
    chosen: RAGAnswerSchema,
    reason: NegativeReason,
) -> str:
    """Deterministically corrupt a valid RAG answer."""
    corrupted = chosen.model_dump()

    if reason == "fabricated_citation":
        # Citation indices are 1-based, so zero is always invalid.
        corrupted["abstained"] = False
        corrupted["cited_indices"] = [
            *corrupted["cited_indices"],
            0,
        ]

    elif reason == "uncited_answer":
        # Remove both structured and inline citation references.
        corrupted["abstained"] = False
        corrupted["cited_indices"] = []
        corrupted["answer"] = re.sub(
            r"\[\d+\]",
            "",
            corrupted["answer"],
        ).strip()

    elif reason == "false_abstention":
        # Mark an otherwise substantive answer as an abstention.
        corrupted["abstained"] = True

    else:
        raise ValueError(f"Unsupported negative reason: {reason}")

    rejected = RAGAnswerSchema.model_validate(corrupted)

    return rejected.model_dump_json()


# ------------------------------------------------------------------
# 4. DPO example generation
# ------------------------------------------------------------------


def build_dpo_example(
    case_id: str,
    prompt: str,
    chosen: RAGAnswerSchema,
    rejected_json: str,
    rejection_reason: RejectionReason,
) -> DPOExample:
    """Build a chosen/rejected preference pair."""

    chosen_json = chosen.model_dump_json()

    if chosen_json == rejected_json:
        raise ValueError(
            "Chosen and rejected answers must be different."
        )

    return DPOExample(
        case_id=case_id,
        prompt=prompt,
        chosen=chosen_json,
        rejected=rejected_json,
        rejection_reason=rejection_reason,
    )


# ------------------------------------------------------------------
# 5. Deterministic train/eval splitting
# ------------------------------------------------------------------


def split_train_eval[T](
    items: list[T],
    eval_ratio: float = 0.2,
    seed: int = 42,
) -> tuple[list[T], list[T]]:
    """Split items into deterministic training and evaluation sets."""

    if not 0 < eval_ratio < 1:
        raise ValueError("eval_ratio must be between 0 and 1.")

    shuffled = list(items)
    random.Random(seed).shuffle(shuffled)

    eval_size = int(len(shuffled) * eval_ratio)

    if eval_ratio > 0 and items and eval_size == 0:
        eval_size = 1

    eval_items = shuffled[:eval_size]
    train_items = shuffled[eval_size:]

    return train_items, eval_items


# ------------------------------------------------------------------
# 6. JSONL serialization
# ------------------------------------------------------------------


def write_jsonl(
    path: Path,
    models: list[BaseModel],
) -> int:
    """Write Pydantic models as newline-delimited JSON."""

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with path.open("w", encoding="utf-8") as file:
        for model in models:
            file.write(model.model_dump_json())
            file.write("\n")

    return len(models)
