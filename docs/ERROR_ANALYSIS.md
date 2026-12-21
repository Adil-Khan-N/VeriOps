# Error Analysis Log — VeriOps

> **Methodology:** Open Coding (inspect every failing/suspicious case) $\to$ Axial Coding (group root causes into failure categories) $\to$ Fix the highest-impact category first $\to$ Re-run evals.

---

## Source Data (Beginning of Milestone 3)
- **Available now:** Per-case `v1` evaluation output in [`docs/v1_results.json`](v1_results.json) and summary table in [`docs/RESULTS.md`](RESULTS.md) (`25` cases, generated `2026-12-16T20:30:26`).
- **Automated script:** Run `uv run python evals/analyze_results.py` inside `veriops/` (source: [`evals/analyze_results.py`](../evals/analyze_results.py)) to reproduce the open/axial coding report below.
- **Span-level traces (`traces.jsonl`):** `JSONLTraceRecorder` is implemented in [`src/veriops/observability/tracing.py`](../src/veriops/observability/tracing.py), **not yet wired into `RAGPipeline` / `evals/run_evals.py`**. Once wired, pass `.veriops_traces.jsonl` to `evals/analyze_results.py`.

---

## Open Coding — `v1` Baseline Notable Cases (`v1_results.json`)

| Case ID | Category | Observed Behavior | Raw Numbers (`v1_results.json`) | Preliminary Axial Category |
| :--- | :--- | :--- | :--- | :--- |
| `g07` | `factual` | Hit `except LLMError` fallback in `evaluate_case` (no retrieval metrics preserved because `pipeline.ask()` exited via exception). | `abstained=true`, `recall=0.0`, `citation_valid=false`, `latency=0.0ms`, `tokens=0` | `provider_or_generation_error` |
| `g11` | `error_code` | Same `except LLMError` fallback pattern (earlier live run showed `MAX_TOKENS` mid-JSON truncation at col 86 before `max_output_tokens` was raised to `4096`). | `abstained=true`, `recall=0.0`, `citation_valid=false`, `latency=0.0ms`, `tokens=0` | `provider_or_generation_error` |
| `g14` | `error_code` | Retrieved right doc at rank #1 with valid citation, but missed 1 of 2 substring keywords. | `recall=1.0`, `mrr=1.0`, `keyword_hit=0.5`, `citation_valid=true`, `latency=50260ms`, `tokens=1373` | `metric_brittleness` + `rate_limit_latency` |
| `g21`–`g25` | `unanswerable` | All 5 safely abstained (`100%`), **but** none were caught by the pre-LLM `min_score=0.20` gate—each called the LLM unnecessarily. | `abstained=true`, `citation_valid=true`, `tokens=1147..1329` (`6,010` total wasted tokens), `latency=12.4s..69.3s` | `retrieval_false_pass` + `rate_limit_latency` |
| `g08`–`g25` | mixed | Sharp latency jump vs. `g01`–`g06` (`425–863ms`) due to free-tier RPM `429` cooldown waits inside `APIKeyPool`. | `11.3s–69.3s` per case vs. `<0.9s` on `g01`–`g06` | `rate_limit_latency` |

---

## Axial Coding Summary (`v1`, 25 Cases)

| Failure Category | Count | Impact | Planned Fix |
| :--- | :---: | :--- | :--- |
| `retrieval_false_pass` (unanswerable queries bypassing `min_score=0.20`) | `5` (`g21–g25`) | `6,010` wasted tokens + `170.3s` total latency | **Step 3.3:** Calibrate dense / `LLMReranker` `[0, 1]` abstention threshold empirically |
| `provider_or_generation_error` (`LLMError` fallback) | `2` (`g07`, `g11`) | Pulled `Recall@5` from `100%` (18/18 completed) to `90%` and `citation_valid` to `92%` | **Step 3.1:** Log exact `error` string & preserve retrieval metrics even if LLM fails |
| `metric_brittleness` (substring keyword check) | `1` (`g14`) | Undercounts paraphrased correct answers | **Step 3.2:** Replace keyword heuristic with calibrated binary **LLM-as-a-Judge** |
| `rate_limit_latency` (429 cooldown waits) | `17` (`g08–g25`, excl. `g11`) | Raised avg latency to `21,127ms` | **Step 3.3 / Milestone 5:** Short-circuit unanswerable queries + local model routing |
