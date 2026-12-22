
"""Offline tests for SFT and DPO distillation dataset generation."""

import json
from types import SimpleNamespace

import pytest

from evals.build_distill_dataset import (
    DPOExample,
    SFTExample,
    build_dpo_example,
    build_dpo_negative,
    build_sft_example,
    split_train_eval,
    write_jsonl,
)
from veriops.workflows.rag_qa import (
    RAGAnswerSchema,
    SearchResult,
    verify_and_map_citations,
)

# ------------------------------------------------------------------
# Fixtures and helpers
# ------------------------------------------------------------------


def make_answer(
    answer: str = "The answer is 42 [1].",
    cited_indices: list[int] | None = None,
    abstained: bool = False,
) -> RAGAnswerSchema:
    """Create a valid RAG answer."""

    return RAGAnswerSchema(
        answer=answer,
        cited_indices=cited_indices if cited_indices is not None else [1],
        abstained=abstained,
    )


def make_search_result(
    text: str = "The source document confirms that the answer is 42.",
) -> SearchResult:
    """Create a lightweight retrieval result without embeddings."""

    chunk = SimpleNamespace(
        chunk_id="chunk-001",
        doc_id="doc-001",
        text=text,
        metadata={"source_path": "docs/example.md"},
    )

    # model_construct avoids unnecessary validation of unrelated
    # retrieval metadata. The citation verifier only needs these fields.
    return SearchResult.model_construct(
        chunk=chunk,
        score=0.95,
        rank=1,
    )


@pytest.fixture
def retrieved_chunks() -> list[SearchResult]:
    """Provide one grounded retrieval result."""

    return [make_search_result()]


@pytest.fixture
def valid_answer() -> RAGAnswerSchema:
    """Provide a valid grounded answer."""

    return make_answer()


# ------------------------------------------------------------------
# 1. SFT: accept valid grounded answers and abstentions
# ------------------------------------------------------------------


def test_build_sft_accepts_valid_grounded_answer(
    valid_answer: RAGAnswerSchema,
    retrieved_chunks: list[SearchResult],
) -> None:
    """A correctly cited answer should become an SFT example."""

    result = build_sft_example(
        case_id="case-001",
        system_prompt="Answer using retrieved evidence.",
        user_prompt="What is the answer?",
        answer=valid_answer,
        expected_abstain=False,
        retrieved_chunks=retrieved_chunks,
        source_model="gemini-2.5-flash",
    )

    assert isinstance(result, SFTExample)
    assert result.case_id == "case-001"
    assert result.source_model == "gemini-2.5-flash"

    assert len(result.messages) == 3
    assert result.messages[0]["role"] == "system"
    assert result.messages[1]["role"] == "user"
    assert result.messages[2]["role"] == "assistant"

    # Assistant content must be serialized RAGAnswerSchema JSON.
    serialized = json.loads(result.messages[2]["content"])
    assert serialized == valid_answer.model_dump()


def test_build_sft_accepts_valid_abstention() -> None:
    """A correctly expected abstention should become an SFT example."""

    answer = make_answer(
        answer="Insufficient evidence to answer.",
        cited_indices=[],
        abstained=True,
    )

    result = build_sft_example(
        case_id="case-002",
        system_prompt="Answer using retrieved evidence.",
        user_prompt="What is the unknown answer?",
        answer=answer,
        expected_abstain=True,
        retrieved_chunks=[],
        source_model="gemini-2.5-flash",
    )

    assert isinstance(result, SFTExample)

    assistant_content = json.loads(
        result.messages[2]["content"]
    )

    assert assistant_content["abstained"] is True


# ------------------------------------------------------------------
# 2. SFT: reject fabricated citations and abstention mismatches
# ------------------------------------------------------------------


def test_build_sft_rejects_fabricated_citation(
    retrieved_chunks: list[SearchResult],
) -> None:
    """An out-of-range citation must not enter the SFT dataset."""

    answer = make_answer(
        answer="The answer is 42 [99].",
        cited_indices=[99],
    )

    result = build_sft_example(
        case_id="case-003",
        system_prompt="Answer using evidence.",
        user_prompt="What is the answer?",
        answer=answer,
        expected_abstain=False,
        retrieved_chunks=retrieved_chunks,
        source_model="gemini-2.5-flash",
    )

    assert result is None


@pytest.mark.parametrize(
    ("answer", "expected_abstain"),
    [
        (
            make_answer(
                answer="The answer is 42 [1].",
                abstained=False,
            ),
            True,
        ),
        (
            make_answer(
                answer="Insufficient evidence.",
                cited_indices=[],
                abstained=True,
            ),
            False,
        ),
    ],
)
def test_build_sft_rejects_wrong_abstention_flag(
    answer: RAGAnswerSchema,
    expected_abstain: bool,
    retrieved_chunks: list[SearchResult],
) -> None:
    """Mismatched expected and actual abstention must be rejected."""

    result = build_sft_example(
        case_id="case-004",
        system_prompt="Answer using evidence.",
        user_prompt="What is the answer?",
        answer=answer,
        expected_abstain=expected_abstain,
        retrieved_chunks=retrieved_chunks,
        source_model="gemini-2.5-flash",
    )

    assert result is None


# ------------------------------------------------------------------
# 3. DPO: deterministic negative generation and verification
# ------------------------------------------------------------------


@pytest.mark.parametrize(
    "reason",
    [
        "fabricated_citation",
        "uncited_answer",
        "false_abstention",
    ],
)
def test_build_dpo_negative_produces_invalid_grounding(
    reason: str,
    valid_answer: RAGAnswerSchema,
    retrieved_chunks: list[SearchResult],
) -> None:
    """Every corruption should produce valid JSON but fail grounding."""

    rejected_json = build_dpo_negative(
        chosen=valid_answer,
        reason=reason,
    )

    # The output must be valid JSON.
    parsed_json = json.loads(rejected_json)

    assert isinstance(parsed_json, dict)

    # The corrupted JSON must still satisfy the Pydantic schema.
    rejected = RAGAnswerSchema.model_validate_json(
        rejected_json
    )

    assert isinstance(rejected, RAGAnswerSchema)

    # Corruption must be deterministic.
    assert build_dpo_negative(
        chosen=valid_answer,
        reason=reason,
    ) == rejected_json

    # All three corrupted examples must trigger abstention.
    forced_abstain, citations = verify_and_map_citations(
        rejected,
        retrieved_chunks,
    )

    assert forced_abstain is True
    assert citations == []

    # The negative must differ from the original chosen answer.
    assert rejected.model_dump_json() != valid_answer.model_dump_json()


# ------------------------------------------------------------------
# 4. DPO: reject identical chosen and rejected answers
# ------------------------------------------------------------------


def test_build_dpo_example_rejects_identical_answers(
    valid_answer: RAGAnswerSchema,
) -> None:
    """Identical chosen and rejected responses are invalid pairs."""

    chosen_json = valid_answer.model_dump_json()

    with pytest.raises(
        ValueError,
        match="Chosen and rejected answers must be different",
    ):
        build_dpo_example(
            case_id="case-005",
            prompt="What is the answer?",
            chosen=valid_answer,
            rejected_json=chosen_json,
            rejection_reason="fabricated_citation",
        )


def test_build_dpo_example_accepts_distinct_answers(
    valid_answer: RAGAnswerSchema,
) -> None:
    """A distinct negative response should create a valid DPO pair."""

    rejected_json = build_dpo_negative(
        valid_answer,
        "fabricated_citation",
    )

    result = build_dpo_example(
        case_id="case-006",
        prompt="What is the answer?",
        chosen=valid_answer,
        rejected_json=rejected_json,
        rejection_reason="fabricated_citation",
    )

    assert isinstance(result, DPOExample)
    assert result.case_id == "case-006"
    assert result.chosen != result.rejected
    assert result.rejection_reason == "fabricated_citation"


# ------------------------------------------------------------------
# 5. Train/eval split: deterministic, disjoint, complete
# ------------------------------------------------------------------


def test_split_train_eval_is_deterministic() -> None:
    """The same seed should produce exactly the same split."""

    items = list(range(100))

    train1, eval1 = split_train_eval(
        items,
        eval_ratio=0.2,
        seed=42,
    )

    train2, eval2 = split_train_eval(
        items,
        eval_ratio=0.2,
        seed=42,
    )

    assert train1 == train2
    assert eval1 == eval2


def test_split_train_eval_is_disjoint_and_preserves_items() -> None:
    """No items should be lost or duplicated across splits."""

    items = list(range(100))

    train, eval_items = split_train_eval(
        items,
        eval_ratio=0.2,
        seed=42,
    )

    assert set(train).isdisjoint(set(eval_items))

    assert len(train) + len(eval_items) == len(items)

    assert set(train) | set(eval_items) == set(items)

    assert len(eval_items) == 20
    assert len(train) == 80


def test_split_train_eval_does_not_mutate_input() -> None:
    """Splitting must not modify the original collection."""

    items = list(range(20))
    original = items.copy()

    split_train_eval(items, eval_ratio=0.2, seed=42)

    assert items == original


@pytest.mark.parametrize(
    "eval_ratio",
    [0.0, 1.0, -0.1, 1.1],
)
def test_split_train_eval_rejects_invalid_ratio(
    eval_ratio: float,
) -> None:
    """Evaluation ratio must be strictly between zero and one."""

    with pytest.raises(ValueError):
        split_train_eval(
            [1, 2, 3],
            eval_ratio=eval_ratio,
        )


# ------------------------------------------------------------------
# 6. JSONL: write valid JSON lines
# ------------------------------------------------------------------


def test_write_jsonl_creates_directories_and_writes_records(
    tmp_path,
    valid_answer: RAGAnswerSchema,
) -> None:
    """JSONL writer should create parent directories and serialize."""

    sft = SFTExample(
        case_id="case-007",
        messages=[
            {
                "role": "system",
                "content": "Answer using evidence.",
            },
            {
                "role": "user",
                "content": "What is the answer?",
            },
            {
                "role": "assistant",
                "content": valid_answer.model_dump_json(),
            },
        ],
        source_model="gemini-2.5-flash",
    )

    rejected_json = build_dpo_negative(
        valid_answer,
        "uncited_answer",
    )

    dpo = build_dpo_example(
        case_id="case-008",
        prompt="What is the answer?",
        chosen=valid_answer,
        rejected_json=rejected_json,
        rejection_reason="uncited_answer",
    )

    output_path = tmp_path / "nested" / "datasets" / "sft.jsonl"

    count = write_jsonl(
        output_path,
        [sft, dpo],
    )

    assert count == 2
    assert output_path.exists()
    assert output_path.parent.is_dir()

    lines = output_path.read_text(
        encoding="utf-8"
    ).splitlines()

    assert len(lines) == 2

    records = [json.loads(line) for line in lines]

    assert records[0]["case_id"] == "case-007"
    assert records[1]["case_id"] == "case-008"

    assert records[0]["source_model"] == "gemini-2.5-flash"
    assert records[1]["rejection_reason"] == "uncited_answer"


def test_write_jsonl_empty_list_creates_empty_file(
    tmp_path,
) -> None:
    """Writing zero records should create an empty JSONL file."""

    output_path = tmp_path / "empty" / "data.jsonl"

    count = write_jsonl(output_path, [])

    assert count == 0
    assert output_path.exists()
    assert output_path.read_text(encoding="utf-8") == ""
