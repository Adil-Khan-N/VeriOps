import json

import pytest

from evals.analyze_results import (
    analyze_results,
    classify_case,
    format_analysis_report,
    load_case_results,
)
from evals.run_evals import CaseEvalResult
from veriops.observability.tracing import SpanEvent


def make_case(**overrides) -> CaseEvalResult:
    defaults = {
        "case_id": "g01",
        "category": "factual",
        "should_abstain": False,
        "abstained": False,
        "recall_at_k": 1.0,
        "reciprocal_rank": 1.0,
        "keyword_hit_rate": 1.0,
        "citation_valid": True,
        "latency_ms": 500.0,
        "total_tokens": 1000,
    }
    defaults.update(overrides)
    return CaseEvalResult(**defaults)


def test_classify_ok_case():
    assert classify_case(make_case()) == ["ok"]


def test_classify_provider_or_generation_error():
    case = make_case(
        case_id="g07",
        abstained=True,
        recall_at_k=0.0,
        reciprocal_rank=0.0,
        keyword_hit_rate=0.0,
        citation_valid=False,
        latency_ms=0.0,
        total_tokens=0,
    )
    assert classify_case(case) == ["provider_or_generation_error"]


def test_classify_unanswerable_false_pass_and_slow_latency():
    case = make_case(
        case_id="g21",
        category="unanswerable",
        should_abstain=True,
        abstained=True,
        recall_at_k=None,
        reciprocal_rank=None,
        keyword_hit_rate=None,
        citation_valid=True,
        latency_ms=15_000.0,
        total_tokens=1200,
    )
    assert classify_case(case) == ["retrieval_false_pass", "rate_limit_latency"]


def test_classify_multi_label_metric_brittleness_and_rate_limit():
    case = make_case(
        case_id="g14",
        category="error_code",
        recall_at_k=1.0,
        keyword_hit_rate=0.5,
        latency_ms=50_000.0,
    )
    assert classify_case(case) == ["metric_brittleness", "rate_limit_latency"]


def test_classify_retrieval_miss_and_citation_error():
    case = make_case(
        case_id="g02",
        recall_at_k=0.0,
        citation_valid=False,
    )
    assert classify_case(case) == ["retrieval_miss", "citation_error"]


def test_analyze_results_aggregates_waste_latency_and_trace_errors():
    cases = [
        make_case(case_id="g01", latency_ms=500.0, total_tokens=1000),
        make_case(
            case_id="g21",
            category="unanswerable",
            should_abstain=True,
            abstained=True,
            recall_at_k=None,
            reciprocal_rank=None,
            keyword_hit_rate=None,
            latency_ms=12_000.0,
            total_tokens=1200,
        ),
        make_case(
            case_id="g22",
            category="unanswerable",
            should_abstain=True,
            abstained=True,
            recall_at_k=None,
            reciprocal_rank=None,
            keyword_hit_rate=None,
            latency_ms=18_000.0,
            total_tokens=800,
        ),
    ]
    spans = [
        SpanEvent(trace_id="t1", span_id="s1", name="llm", duration_ms=10.0, status="ok"),
        SpanEvent(trace_id="t2", span_id="s2", name="llm", duration_ms=5.0, status="error"),
    ]

    report = analyze_results(cases, spans=spans)

    assert report.total_cases == 3
    assert report.flagged_cases == ["g21", "g22"]
    assert report.failure_counts == {
        "rate_limit_latency": 2,
        "retrieval_false_pass": 2,
    }
    assert report.unanswerable_wasted_tokens == 2000
    assert report.unanswerable_wasted_latency_ms == pytest.approx(30_000.0)
    assert report.fast_cases == 1
    assert report.slow_cases == 2
    assert report.trace_error_spans == 1

    rendered = format_analysis_report(report, cases)
    assert "retrieval_false_pass" in rendered
    assert "g21" in rendered


def test_load_case_results_round_trip_and_missing(tmp_path):
    missing = tmp_path / "missing.json"
    with pytest.raises(FileNotFoundError):
        load_case_results(missing)

    valid_path = tmp_path / "results.json"
    valid_path.write_text(
        json.dumps([make_case().model_dump()]),
        encoding="utf-8",
    )
    loaded = load_case_results(valid_path)
    assert len(loaded) == 1
    assert loaded[0].case_id == "g01"
