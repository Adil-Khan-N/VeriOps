
import json

import pytest
from pydantic import ValidationError

from evals.run_evals import (
    CaseEvalResult,
    EvalSummary,
    GoldenCase,
    compute_keyword_hit_rate,
    compute_recall_at_k,
    compute_reciprocal_rank,
    load_golden_dataset,
    summarize_eval_results,
)

# ============================================================
# 1. load_golden_dataset
# ============================================================

def test_load_golden_dataset_from_jsonl(tmp_path):
    """
    Each line in a JSONL file should represent one GoldenCase.
    """

    cases = [
        {
            "case_id": "case_001",
            "query": "What is the pressure limit?",
            "expected_doc_ids": ["doc_1"],
            "expected_keywords": ["pressure", "limit"],
            "should_abstain": False,
            "category": "factual",
        },
        {
            "case_id": "case_002",
            "query": "Explain error E-101",
            "expected_doc_ids": ["doc_2"],
            "expected_keywords": ["E-101"],
            "should_abstain": False,
            "category": "error_code",
        },
    ]

    dataset_path = tmp_path / "golden.jsonl"

    dataset_path.write_text(
        "\n".join(json.dumps(case) for case in cases),
        encoding="utf-8",
    )

    loaded = load_golden_dataset(dataset_path)

    assert len(loaded) == 2
    assert all(isinstance(case, GoldenCase) for case in loaded)

    assert loaded[0].case_id == "case_001"
    assert loaded[0].category == "factual"
    assert loaded[1].case_id == "case_002"
    assert loaded[1].should_abstain is False


def test_load_golden_dataset_empty_file(tmp_path):
    dataset_path = tmp_path / "empty.jsonl"
    dataset_path.write_text("", encoding="utf-8")

    assert load_golden_dataset(dataset_path) == []


def test_load_golden_dataset_missing_file(tmp_path):
    dataset_path = tmp_path / "missing.jsonl"

    with pytest.raises(FileNotFoundError):
        load_golden_dataset(dataset_path)


def test_load_golden_dataset_invalid_case(tmp_path):
    """
    Pydantic should reject invalid categories or missing fields.
    """

    invalid_case = {
        "case_id": "case_001",
        "query": "Some query",
        "expected_doc_ids": [],
        "expected_keywords": [],
        "should_abstain": False,
        "category": "invalid_category",
    }

    dataset_path = tmp_path / "invalid.jsonl"

    dataset_path.write_text(
        json.dumps(invalid_case),
        encoding="utf-8",
    )

    with pytest.raises(ValidationError):
        load_golden_dataset(dataset_path)


def test_real_golden_dataset_has_25_cases():
    """
    Optional integration-style test.

    Validates the actual project dataset when it exists.
    """

    from pathlib import Path

    dataset_path = (
        Path(__file__).resolve().parents[1] / "evals" / "golden_v1.jsonl"
    )

    if not dataset_path.exists():
        pytest.skip("Real golden_v1.jsonl not found.")

    cases = load_golden_dataset(dataset_path)

    assert len(cases) == 25

    # Case IDs should be unique.
    case_ids = [case.case_id for case in cases]
    assert len(case_ids) == len(set(case_ids))

    # All cases should have valid categories.
    allowed_categories = {
        "factual",
        "error_code",
        "code_lookup",
        "unanswerable",
    }

    assert all(
        case.category in allowed_categories
        for case in cases
    )


# ============================================================
# 2. compute_recall_at_k
# ============================================================

def test_recall_at_k_basic():
    retrieved = ["doc_1", "doc_2", "doc_3"]
    expected = ["doc_1", "doc_3"]

    result = compute_recall_at_k(
        retrieved_doc_ids=retrieved,
        expected_doc_ids=expected,
        k=3,
    )

    assert result == 1.0


def test_recall_at_k_with_missing_relevant_document():
    retrieved = ["doc_1", "doc_2"]
    expected = ["doc_1", "doc_3"]

    result = compute_recall_at_k(
        retrieved_doc_ids=retrieved,
        expected_doc_ids=expected,
        k=2,
    )

    assert result == 0.5


def test_recall_at_k_with_duplicate_chunks_from_same_doc():
    """
    Multiple retrieved chunks from one document must count
    as only one retrieved document.

    Top 3 chunks:
      doc_1, doc_1, doc_2

    Expected:
      doc_1, doc_2

    Recall = 2 / 2 = 1.0
    """

    retrieved = [
        "doc_1",
        "doc_1",
        "doc_2",
        "doc_3",
    ]

    expected = ["doc_1", "doc_2"]

    result = compute_recall_at_k(
        retrieved_doc_ids=retrieved,
        expected_doc_ids=expected,
        k=3,
    )

    assert result == 1.0


def test_recall_at_k_respects_chunk_limit():
    retrieved = [
        "doc_1",
        "doc_1",
        "doc_2",
    ]

    expected = ["doc_1", "doc_2"]

    result = compute_recall_at_k(
        retrieved_doc_ids=retrieved,
        expected_doc_ids=expected,
        k=2,
    )

    # Only the first two chunks are considered.
    # They belong to doc_1 only.
    assert result == 0.5


def test_recall_at_k_zero_k():
    result = compute_recall_at_k(
        retrieved_doc_ids=["doc_1"],
        expected_doc_ids=["doc_1"],
        k=0,
    )

    assert result == 0.0


def test_recall_at_k_empty_expected_documents():
    result = compute_recall_at_k(
        retrieved_doc_ids=["doc_1"],
        expected_doc_ids=[],
        k=5,
    )

    assert result == 0.0


# ============================================================
# 3. compute_reciprocal_rank
# ============================================================

def test_reciprocal_rank_first_relevant_document():
    retrieved = ["doc_1", "doc_2", "doc_3"]
    expected = ["doc_1"]

    result = compute_reciprocal_rank(
        retrieved_doc_ids=retrieved,
        expected_doc_ids=expected,
        k=3,
    )

    assert result == 1.0


def test_reciprocal_rank_second_relevant_document():
    retrieved = ["doc_1", "doc_2", "doc_3"]
    expected = ["doc_2"]

    result = compute_reciprocal_rank(
        retrieved_doc_ids=retrieved,
        expected_doc_ids=expected,
        k=3,
    )

    assert result == 0.5


def test_reciprocal_rank_with_duplicate_chunks():
    """
    Duplicate chunks from doc_1 must not push doc_2
    to rank 3.

    Retrieved chunks:
      doc_1, doc_1, doc_2

    Unique document ranking:
      1. doc_1
      2. doc_2

    Reciprocal rank for doc_2 = 1/2.
    """

    retrieved = [
        "doc_1",
        "doc_1",
        "doc_2",
    ]

    expected = ["doc_2"]

    result = compute_reciprocal_rank(
        retrieved_doc_ids=retrieved,
        expected_doc_ids=expected,
        k=3,
    )

    assert result == 0.5


def test_reciprocal_rank_no_relevant_document():
    result = compute_reciprocal_rank(
        retrieved_doc_ids=["doc_1", "doc_2"],
        expected_doc_ids=["doc_3"],
        k=2,
    )

    assert result == 0.0


def test_reciprocal_rank_zero_k():
    result = compute_reciprocal_rank(
        retrieved_doc_ids=["doc_1"],
        expected_doc_ids=["doc_1"],
        k=0,
    )

    assert result == 0.0


# ============================================================
# 4. compute_keyword_hit_rate
# ============================================================

def test_keyword_hit_rate_all_keywords_found():
    answer = "The maximum pressure is 100 bar."
    keywords = ["maximum pressure", "100 bar"]

    result = compute_keyword_hit_rate(
        answer=answer,
        expected_keywords=keywords,
    )

    assert result == 1.0


def test_keyword_hit_rate_partial_match():
    answer = "The maximum pressure is 100 bar."
    keywords = [
        "maximum pressure",
        "100 bar",
        "temperature",
    ]

    result = compute_keyword_hit_rate(
        answer=answer,
        expected_keywords=keywords,
    )

    assert result == pytest.approx(2 / 3)


def test_keyword_hit_rate_case_insensitive():
    answer = "Error E-101 indicates HIGH PRESSURE."
    keywords = ["e-101", "high pressure"]

    result = compute_keyword_hit_rate(
        answer=answer,
        expected_keywords=keywords,
    )

    assert result == 1.0


def test_keyword_hit_rate_no_matches():
    result = compute_keyword_hit_rate(
        answer="No relevant information found.",
        expected_keywords=["pressure", "temperature"],
    )

    assert result == 0.0


def test_keyword_hit_rate_empty_keywords():
    result = compute_keyword_hit_rate(
        answer="Some answer",
        expected_keywords=[],
    )

    assert result == 0.0


# ============================================================
# 5. summarize_eval_results
# ============================================================

def make_result(
    case_id: str,
    category: str,
    should_abstain: bool,
    abstained: bool,
    recall: float | None,
    reciprocal_rank: float | None,
    keyword_hit_rate: float | None,
    citation_valid: bool,
    latency_ms: float,
    total_tokens: int,
) -> CaseEvalResult:

    return CaseEvalResult(
        case_id=case_id,
        category=category,
        should_abstain=should_abstain,
        abstained=abstained,
        recall_at_k=recall,
        reciprocal_rank=reciprocal_rank,
        keyword_hit_rate=keyword_hit_rate,
        citation_valid=citation_valid,
        latency_ms=latency_ms,
        total_tokens=total_tokens,
    )


def test_summarize_eval_results_basic():
    results = [
        make_result(
            case_id="case_1",
            category="factual",
            should_abstain=False,
            abstained=False,
            recall=1.0,
            reciprocal_rank=1.0,
            keyword_hit_rate=1.0,
            citation_valid=True,
            latency_ms=100.0,
            total_tokens=100,
        ),
        make_result(
            case_id="case_2",
            category="factual",
            should_abstain=False,
            abstained=False,
            recall=0.5,
            reciprocal_rank=0.5,
            keyword_hit_rate=0.5,
            citation_valid=True,
            latency_ms=200.0,
            total_tokens=200,
        ),
        make_result(
            case_id="case_3",
            category="unanswerable",
            should_abstain=True,
            abstained=True,
            recall=None,
            reciprocal_rank=None,
            keyword_hit_rate=None,
            citation_valid=True,
            latency_ms=50.0,
            total_tokens=0,
        ),
    ]

    summary = summarize_eval_results(results)

    assert isinstance(summary, EvalSummary)

    assert summary.total_cases == 3
    assert summary.answerable_cases == 2
    assert summary.unanswerable_cases == 1

    assert summary.recall_at_k == 0.75
    assert summary.mrr == 0.75
    assert summary.avg_keyword_hit_rate == 0.75

    assert summary.abstention_accuracy == 1.0
    assert summary.false_abstention_rate == 0.0
    assert summary.citation_validity_rate == 1.0

    assert summary.avg_latency_ms == pytest.approx(
        350.0 / 3
    )

    assert summary.total_tokens == 300


def test_summarize_eval_results_false_abstention():
    """
    An answerable case that abstains is a false abstention.
    """

    results = [
        make_result(
            case_id="case_1",
            category="factual",
            should_abstain=False,
            abstained=True,
            recall=0.5,
            reciprocal_rank=0.5,
            keyword_hit_rate=0.0,
            citation_valid=True,
            latency_ms=100.0,
            total_tokens=50,
        ),
        make_result(
            case_id="case_2",
            category="unanswerable",
            should_abstain=True,
            abstained=True,
            recall=None,
            reciprocal_rank=None,
            keyword_hit_rate=None,
            citation_valid=True,
            latency_ms=100.0,
            total_tokens=0,
        ),
    ]

    summary = summarize_eval_results(results)

    assert summary.abstention_accuracy == 0.5
    assert summary.false_abstention_rate == 1.0


def test_summarize_eval_results_invalid_citations():
    results = [
        make_result(
            case_id="case_1",
            category="factual",
            should_abstain=False,
            abstained=False,
            recall=1.0,
            reciprocal_rank=1.0,
            keyword_hit_rate=1.0,
            citation_valid=False,
            latency_ms=100.0,
            total_tokens=50,
        ),
        make_result(
            case_id="case_2",
            category="factual",
            should_abstain=False,
            abstained=False,
            recall=1.0,
            reciprocal_rank=1.0,
            keyword_hit_rate=1.0,
            citation_valid=True,
            latency_ms=100.0,
            total_tokens=50,
        ),
    ]

    summary = summarize_eval_results(results)

    assert summary.citation_validity_rate == 0.5


def test_summarize_eval_results_empty():
    summary = summarize_eval_results([])

    assert summary.total_cases == 0
    assert summary.answerable_cases == 0
    assert summary.unanswerable_cases == 0

    assert summary.recall_at_k == 0.0
    assert summary.mrr == 0.0
    assert summary.avg_keyword_hit_rate == 0.0

    assert summary.abstention_accuracy == 0.0
    assert summary.false_abstention_rate == 0.0
    assert summary.citation_validity_rate == 0.0

    assert summary.avg_latency_ms == 0.0
    assert summary.total_tokens == 0
