"""Error-analysis script for Milestone 3 (Open -> Axial Coding).

Reads per-case evaluation output (default: docs/v1_results.json) and, if
present, span-level JSONL traces (default: .veriops_traces.jsonl), classifies
every failing or slow case into axial failure categories, and prints a summary.

Run from inside `veriops/`:
    uv run python evals/analyze_results.py
    uv run python evals/analyze_results.py docs/v1_results.json .veriops_traces.jsonl
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from evals.run_evals import CaseEvalResult
from veriops.observability.tracing import SpanEvent, load_spans

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS_PATH = REPO_ROOT / "docs" / "v1_results.json"
DEFAULT_TRACES_PATH = REPO_ROOT / ".veriops_traces.jsonl"


class AnalysisReport(BaseModel):
    """Aggregated axial-coding report over evaluation results and optional traces."""

    model_config = ConfigDict(frozen=True)

    total_cases: int = Field(ge=0)
    flagged_cases: list[str] = Field(default_factory=list)
    failure_counts: dict[str, int] = Field(default_factory=dict)
    unanswerable_wasted_tokens: int = Field(ge=0)
    unanswerable_wasted_latency_ms: float = Field(ge=0.0)
    fast_cases: int = Field(ge=0)
    slow_cases: int = Field(ge=0)
    trace_error_spans: int = Field(ge=0)


def load_case_results(path: Path) -> list[CaseEvalResult]:
    """Load per-case evaluation results from a JSON file."""
    if not path.exists():
        raise FileNotFoundError(f"Results file not found: {path}")

    raw_items = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw_items, list):
        raise TypeError("Results JSON must contain a list of CaseEvalResult objects.")

    return [CaseEvalResult.model_validate(item) for item in raw_items]


def classify_case(
    result: CaseEvalResult,
    slow_threshold_ms: float = 10_000.0,
) -> list[str]:
    """Assign one or more axial failure labels to a single eval case.

    Multi-label output preserves co-occurring issues (for example, a case can
    have both `metric_brittleness` and `rate_limit_latency`).
    """
    labels: list[str] = []

    is_llm_fallback_error = (
        result.latency_ms == 0.0
        and result.total_tokens == 0
        and result.abstained
        and not result.citation_valid
    )

    if is_llm_fallback_error:
        labels.append("provider_or_generation_error")
    elif result.should_abstain and result.total_tokens > 0:
        labels.append("retrieval_false_pass")
    elif (
        not result.should_abstain
        and result.recall_at_k is not None
        and result.recall_at_k < 1.0
    ):
        labels.append("retrieval_miss")

    if (
        not result.should_abstain
        and result.abstained
        and result.citation_valid
    ):
        labels.append("false_abstention")

    if not result.citation_valid and not is_llm_fallback_error:
        labels.append("citation_error")

    if (
        not result.should_abstain
        and not result.abstained
        and result.recall_at_k == 1.0
        and result.keyword_hit_rate is not None
        and result.keyword_hit_rate < 1.0
    ):
        labels.append("metric_brittleness")

    if result.latency_ms >= slow_threshold_ms:
        labels.append("rate_limit_latency")

    return labels or ["ok"]


def analyze_results(
    results: list[CaseEvalResult],
    spans: list[SpanEvent] | None = None,
    fast_threshold_ms: float = 2_000.0,
    slow_threshold_ms: float = 10_000.0,
) -> AnalysisReport:
    """Compute axial failure counts, wasted unanswerable spend, and latency split."""
    counts: Counter[str] = Counter()
    flagged: list[str] = []
    wasted_tokens = 0
    wasted_latency_ms = 0.0
    fast_cases = 0
    slow_cases = 0

    for result in results:
        labels = classify_case(result, slow_threshold_ms=slow_threshold_ms)
        if labels != ["ok"]:
            flagged.append(result.case_id)
            for label in labels:
                counts[label] += 1

        if result.should_abstain and result.total_tokens > 0:
            wasted_tokens += result.total_tokens
            wasted_latency_ms += result.latency_ms

        if 0.0 < result.latency_ms < fast_threshold_ms:
            fast_cases += 1
        elif result.latency_ms >= slow_threshold_ms:
            slow_cases += 1

    trace_error_spans = sum(
        1 for span in (spans or []) if span.status == "error"
    )

    return AnalysisReport(
        total_cases=len(results),
        flagged_cases=flagged,
        failure_counts=dict(sorted(counts.items())),
        unanswerable_wasted_tokens=wasted_tokens,
        unanswerable_wasted_latency_ms=wasted_latency_ms,
        fast_cases=fast_cases,
        slow_cases=slow_cases,
        trace_error_spans=trace_error_spans,
    )


def format_analysis_report(
    report: AnalysisReport,
    results: list[CaseEvalResult],
    slow_threshold_ms: float = 10_000.0,
) -> str:
    """Render a readable Markdown summary of the error analysis."""
    lines = [
        "# VeriOps Error Analysis Summary",
        "",
        f"- Total cases: {report.total_cases}",
        f"- Flagged cases (any issue or slow): {len(report.flagged_cases)}",
        f"- Fast cases (0 < latency < 2s): {report.fast_cases}",
        f"- Slow / rate-limited cases (latency >= 10s): {report.slow_cases}",
        (
            f"- Unanswerable wasted tokens: {report.unanswerable_wasted_tokens} "
            f"({report.unanswerable_wasted_latency_ms / 1000:.1f}s)"
        ),
        f"- Trace error spans: {report.trace_error_spans}",
        "",
        "## Axial Failure Counts",
        "",
        "| Failure Category | Count |",
        "|---|---:|",
    ]

    if report.failure_counts:
        for category, count in report.failure_counts.items():
            lines.append(f"| {category} | {count} |")
    else:
        lines.append("| (none) | 0 |")

    lines.extend([
        "",
        "## Open-Coded Case Details (Non-OK Cases)",
        "",
        "| Case ID | Category | Labels | Recall@K | Keyword Hit | Tokens | Latency (ms) |",
        "|---|---|---|---:|---:|---:|---:|",
    ])

    for result in results:
        labels = classify_case(result, slow_threshold_ms=slow_threshold_ms)
        if labels == ["ok"]:
            continue

        recall_str = (
            f"{result.recall_at_k:.2f}"
            if result.recall_at_k is not None
            else "N/A"
        )
        kw_str = (
            f"{result.keyword_hit_rate:.2f}"
            if result.keyword_hit_rate is not None
            else "N/A"
        )
        lines.append(
            f"| {result.case_id} | {result.category} | {', '.join(labels)} "
            f"| {recall_str} | {kw_str} | {result.total_tokens} | {result.latency_ms:.1f} |"
        )

    return "\n".join(lines)


def main() -> None:
    results_path = (
        Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_RESULTS_PATH
    )
    traces_path = (
        Path(sys.argv[2]) if len(sys.argv) > 2 else DEFAULT_TRACES_PATH
    )

    results = load_case_results(results_path)
    spans = load_spans(traces_path)
    report = analyze_results(results, spans=spans)

    print(format_analysis_report(report, results))
    if not traces_path.exists():
        print(
            f"\n[Note] No trace file found at {traces_path} "
            "(trace_error_spans=0)."
        )


if __name__ == "__main__":
    main()
