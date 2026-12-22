
"""Tests for the VeriOps CI regression gate."""

import json

import pytest

from evals.ci_gate import (
    check_thresholds,
    compute_metrics,
    load_results,
)


def make_case(
    case_id: str,
    *,
    should_abstain: bool = False,
    abstained: bool = False,
    recall_at_k: float | None = 0.90,
    reciprocal_rank: float | None = 0.90,
    keyword_hit_rate: float | None = 0.875,
    citation_valid: bool = True,
) -> dict:
    """Build a synthetic evaluation case."""

    return {
        "case_id": case_id,
        "category": "factual",
        "should_abstain": should_abstain,
        "abstained": abstained,
        "recall_at_k": recall_at_k,
        "reciprocal_rank": reciprocal_rank,
        "keyword_hit_rate": keyword_hit_rate,
        "citation_valid": citation_valid,
        "latency_ms": 450,
        "total_tokens": 1200,
    }


def write_results(tmp_path, results):
    """Write synthetic results to a temporary JSON file."""

    path = tmp_path / "results.json"
    path.write_text(
        json.dumps(results),
        encoding="utf-8",
    )
    return path


def test_ci_gate_passes_all_metrics(tmp_path):
    """All metrics above their thresholds should pass."""

    results = [
        make_case("case_001"),
        make_case("case_002"),
        make_case(
            "case_003",
            should_abstain=True,
            abstained=True,
            recall_at_k=None,
            reciprocal_rank=None,
            keyword_hit_rate=None,
        ),
        make_case(
            "case_004",
            should_abstain=True,
            abstained=True,
            recall_at_k=None,
            reciprocal_rank=None,
            keyword_hit_rate=None,
        ),
    ]

    path = write_results(tmp_path, results)

    loaded = load_results(path)
    metrics = compute_metrics(loaded)
    status = check_thresholds(metrics)

    assert metrics["recall_at_5"] == pytest.approx(0.90)
    assert metrics["mrr"] == pytest.approx(0.90)
    assert metrics["keyword_hit_rate"] == pytest.approx(0.875)
    assert metrics["abstention_accuracy"] == pytest.approx(1.0)
    assert metrics["citation_validity"] == pytest.approx(1.0)
    assert metrics["false_abstention_rate"] == pytest.approx(0.0)

    assert all(status.values())


def test_ci_gate_fails_single_regressed_metric(tmp_path):
    """A single metric below its threshold must fail the gate."""

    results = [
        make_case(
            "case_001",
            recall_at_k=0.90,
        ),
        make_case(
            "case_002",
            recall_at_k=0.90,
        ),
        make_case(
            "case_003",
            recall_at_k=0.70,
        ),
    ]

    path = write_results(tmp_path, results)

    loaded = load_results(path)
    metrics = compute_metrics(loaded)
    status = check_thresholds(metrics)

    assert metrics["recall_at_5"] == pytest.approx(
        (0.90 + 0.90 + 0.70) / 3
    )

    assert status["recall_at_5"] is False

    # All other metrics should remain above their thresholds.
    assert all(
        passed
        for name, passed in status.items()
        if name != "recall_at_5"
    )


def test_ci_gate_handles_empty_answerable_split(tmp_path):
    """Undefined answerable metrics must fail safely."""

    results = [
        make_case(
            "case_001",
            should_abstain=True,
            abstained=True,
        ),
        make_case(
            "case_002",
            should_abstain=True,
            abstained=True,
        ),
    ]

    path = write_results(tmp_path, results)

    metrics = compute_metrics(load_results(path))
    status = check_thresholds(metrics)

    assert metrics["recall_at_5"] is None
    assert metrics["mrr"] is None
    assert metrics["keyword_hit_rate"] is None
    assert metrics["false_abstention_rate"] is None

    assert status["recall_at_5"] is False
    assert status["mrr"] is False
    assert status["keyword_hit_rate"] is False
    assert status["false_abstention_rate"] is False


def test_ci_gate_rejects_empty_results(tmp_path):
    """An empty JSON list must be rejected."""

    path = write_results(tmp_path, [])

    with pytest.raises(ValueError, match="non-empty"):
        load_results(path)


def test_ci_gate_rejects_malformed_json(tmp_path):
    """Invalid JSON must be rejected."""

    path = tmp_path / "results.json"
    path.write_text("{invalid json", encoding="utf-8")

    with pytest.raises(ValueError, match="Could not load"):
        load_results(path)


@pytest.mark.parametrize(
    "invalid_data",
    [
        {},
        ["not a case"],
        [{"case_id": "case_001"}],
        [
            {
                **make_case("case_001"),
                "should_abstain": "false",
            }
        ],
        [
            {
                **make_case("case_001"),
                "recall_at_k": 1.5,
            }
        ],
        [
            {
                **make_case("case_001", should_abstain=False),
                "recall_at_k": None,
            }
        ],
    ],
)
def test_ci_gate_rejects_invalid_inputs(tmp_path, invalid_data):
    """Invalid structures and field values must be rejected."""

    path = write_results(tmp_path, invalid_data)

    with pytest.raises((ValueError, TypeError)):
        load_results(path)
