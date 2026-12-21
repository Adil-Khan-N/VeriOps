import json

import pytest

from veriops.adapters.base import TokenUsage
from veriops.observability.cost import (
    ModelPricing,
    cost_per_1k_queries,
    estimate_cost_usd,
)
from veriops.observability.tracing import JSONLTraceRecorder, SpanEvent, load_spans

# ==================================================
# Cost estimation
# ==================================================


def test_estimate_cost_applies_cached_token_discount():
    pricing = {
        "test-model": ModelPricing(
            input_per_1m_usd=10.0,
            output_per_1m_usd=20.0,
            cached_input_per_1m_usd=2.0,
        )
    }

    usage = TokenUsage(
        input_tokens=1000,
        output_tokens=500,
        cached_tokens=400,
    )

    cost = estimate_cost_usd(
        model="test-model",
        usage=usage,
        pricing_table=pricing,
    )

    # 600 uncached * $10 / 1M = $0.006
    # 400 cached * $2 / 1M = $0.0008
    # 500 output * $20 / 1M = $0.010
    assert cost == pytest.approx(0.0168)


def test_estimate_cost_clamps_cached_tokens():
    pricing = {
        "test-model": ModelPricing(
            input_per_1m_usd=10.0,
            output_per_1m_usd=20.0,
            cached_input_per_1m_usd=2.0,
        )
    }

    usage = TokenUsage(
        input_tokens=100,
        output_tokens=0,
        cached_tokens=200,
    )

    cost = estimate_cost_usd(
        model="test-model",
        usage=usage,
        pricing_table=pricing,
    )

    # All 100 input tokens are treated as cached.
    assert cost == pytest.approx(0.0002)


@pytest.mark.parametrize(
    "model",
    [
        "qwen2.5:1.5b",
        "ollama/llama3",
        "unknown-model",
    ],
)
def test_estimate_cost_returns_zero_for_local_or_unknown_models(model):
    usage = TokenUsage(
        input_tokens=1000,
        output_tokens=500,
        cached_tokens=0,
    )

    assert estimate_cost_usd(model, usage) == 0.0


def test_cost_per_1k_queries():
    assert cost_per_1k_queries(5.0, 500) == pytest.approx(10.0)


def test_cost_per_1k_queries_zero():
    assert cost_per_1k_queries(5.0, 0) == 0.0


# ==================================================
# JSONL tracing
# ==================================================


def test_span_persists_valid_jsonl_and_attributes(tmp_path):
    path = tmp_path / "traces" / "trace.jsonl"
    recorder = JSONLTraceRecorder(path)

    with recorder.span(
        name="llm_call",
        trace_id="trace-001",
        attributes={"model": "gemini-3.5-flash"},
    ) as attrs:
        attrs["cost_usd"] = 0.001
        attrs["cached"] = True

    assert path.exists()

    lines = path.read_text(encoding="utf-8").splitlines()

    assert len(lines) == 1

    data = json.loads(lines[0])

    assert data["trace_id"] == "trace-001"
    assert data["name"] == "llm_call"
    assert data["status"] == "ok"
    assert data["duration_ms"] >= 0.0
    assert data["attributes"]["model"] == "gemini-3.5-flash"
    assert data["attributes"]["cost_usd"] == 0.001
    assert data["attributes"]["cached"] is True

    # Verify Pydantic validation.
    span = SpanEvent.model_validate_json(lines[0])

    assert span.trace_id == "trace-001"
    assert span.status == "ok"


def test_span_preserves_parent_child_hierarchy(tmp_path):
    path = tmp_path / "trace.jsonl"
    recorder = JSONLTraceRecorder(path)

    # Record parent span first.
    with recorder.span(
        name="rag_query",
        trace_id="trace-001",
    ) as attrs:
        attrs["operation"] = "rag"

    # Parent is now persisted, so retrieve its generated ID.
    parent = load_spans(path)[0]

    # Record child span using the parent's span_id.
    with recorder.span(
        name="llm_call",
        trace_id="trace-001",
        parent_span_id=parent.span_id,
    ):
        pass

    spans = load_spans(path)

    assert len(spans) == 2

    parent, child = spans

    assert parent.name == "rag_query"
    assert child.name == "llm_call"

    assert parent.trace_id == child.trace_id
    assert child.parent_span_id == parent.span_id


def test_span_records_error_and_reraises_exception(tmp_path):
    path = tmp_path / "trace.jsonl"
    recorder = JSONLTraceRecorder(path)

    with pytest.raises(ValueError, match="Gemini request failed"), recorder.span(
        name="llm_call",
        trace_id="trace-002",
    ) as attrs:
        attrs["model"] = "gemini-3.5-flash"

        raise ValueError("Gemini request failed")

    # Exception was re-raised, but the span was persisted.
    spans = load_spans(path)

    assert len(spans) == 1

    span = spans[0]

    assert span.status == "error"
    assert span.attributes["model"] == "gemini-3.5-flash"
    assert span.attributes["error_type"] == "ValueError"
    assert span.duration_ms >= 0.0


# ==================================================
# Loading and round-trip
# ==================================================


def test_load_spans_missing_file(tmp_path):
    path = tmp_path / "missing.jsonl"

    assert load_spans(path) == []


def test_load_spans_round_trip(tmp_path):
    path = tmp_path / "trace.jsonl"
    recorder = JSONLTraceRecorder(path)

    with recorder.span(
        name="retrieval",
        trace_id="trace-003",
        attributes={"chunks_found": 5},
    ) as attrs:
        attrs["duration_type"] = "measured"

    with recorder.span(
        name="llm_call",
        trace_id="trace-003",
        attributes={"model": "gemini-3.5-flash"},
    ) as attrs:
        attrs["cost_usd"] = 0.002

    loaded_spans = load_spans(path)

    assert len(loaded_spans) == 2

    assert loaded_spans[0].name == "retrieval"
    assert loaded_spans[0].attributes["chunks_found"] == 5

    assert loaded_spans[1].name == "llm_call"
    assert loaded_spans[1].attributes["cost_usd"] == 0.002

    assert all(
        isinstance(span, SpanEvent)
        for span in loaded_spans
    )