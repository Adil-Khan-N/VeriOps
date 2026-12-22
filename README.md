# VeriOps

**Evidence-First Engineering & Operations Copilot**

VeriOps is an end-to-end, production-minded AI engineering system built across **6 milestones (0–5)**: resilient multi-provider LLM backbone, incremental contextual Hybrid RAG + Reranking, error analysis + LLM-as-a-Judge + Chain-of-Verification, plain-Python bounded state machine + `FastMCP` repo tools + hardened Docker sandbox + OWASP guardrails, and a **distilled `Q4_K_M` local CPU Student model** (`Qwen2.5-1.5B` QLoRA SFT + DPO).

> **Current Status:** **Milestones 0–5 Complete + CI Eval Gate (`v1.0.0`-ready).** Optional future expansions: **Phase 4 extras (Docker Compose, drift alerts)** and **Phase 5 (ML Systems: vLLM/SGLang serving & quantization benchmarks)**.

---

## End-to-End Architecture (`v4`)

```text
[User Query]
  └─▶ validate_user_input -> SlidingWindowRateLimiter -> redact_pii
        └─▶ IntentRouter (qa | investigate | action)
              └─▶ TwoStageRetriever
                    ├─▶ IncrementalSyncer (SHA-256 purge-first) + contextual_chunk_document
                    ├─▶ Stage 1: HybridRetriever (Dense + code-aware BM25 -> RRF + doc_type filter)
                    └─▶ Stage 2: Reranker (LLMReranker [0, 1] / lazy CrossEncoderReranker)
              └─▶ wrap_untrusted_document (prompt-injection boundary)
              └─▶ ModelRouter (local Ollama veriops-student -> fast Gemini -> smart Gemini)
                    └─▶ CachedLLMClient -> RetryingLLMClient -> RotatingGeminiClient / OpenAICompatibleAdapter
              └─▶ verify_and_map_citations + optional ChainOfVerification (--use-cove)
              └─▶ scan_output_for_leaks_and_xss -> JSONLTraceRecorder + cost.py

Safe Code Investigation & Actions (Milestone 4)
  ├─▶ VeriOpsStateMachine (max_steps, max_tokens, timeout_s, fail-closed hitl_gate)
  ├─▶ FastMCP repo tools (resolve_safe_path, read_file_lines, search_repo_text, git_recent_commits)
  ├─▶ DockerSandbox (--rm, --network=none, --read-only, --cap-drop=ALL, --pids-limit=64)
  └─▶ HITLActionExecutor (approval check, allow-list, idempotency_key, audit.jsonl)
```

## Benchmark Scoreboard (`golden_v1.jsonl`, 25 cases)

| Version | Pipeline | Recall@5 | MRR | Keyword Hit | Abstention Acc | False Abstain | Citation Valid | Avg Latency | Total Tokens* |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v1`** | Fixed chunks + Dense (`smart_model`, `min_score=0.20`) | 90.00% | 0.9000 | 87.50% | 92.00% | 10.00% | 92.00% | 21,127 ms | 28,426 |
| **`v2`** | Contextual chunks + Hybrid BM25/Dense RRF (`fast_model`) | 97.50% | **1.0000** | 87.50% | **100.00%** | **0.00%** | **100.00%** | **3,047 ms** | 25,887 |
| **`v3`** | v2 + `LLMReranker` (`min_score=0.35` pre-LLM gate) | **100.00%** | **1.0000** | **90.00%** | **100.00%** | **0.00%** | **100.00%** | 17,027 ms | **20,584** |
| **`v4`** | v3 + `<untrusted_document>` + quality-gated `ModelRouter` | **100.00%** | **1.0000** | 60.00% | **100.00%** | **0.00%** | **100.00%** | 8,826 ms | 22,214 |

*\*Answer-generation tokens only (`LLMReranker` tokens are separate). In `v3`/`v4`, all `5/5` unanswerable cases were blocked pre-LLM (`score < 0.35`). In `v4`, `12/20` answerable cases stayed on local CPU (`veriops-student`, `$0`) and `8/20` escalated to `fast` Gemini. Structural citation gating caught invalid citations (`100%` citation validity), while `evals/ci_gate.py` correctly catches the `v4` keyword-hit regression (`0.6000 < 0.80`) caused by distillation domain skew — proving why CI eval gates are essential before promoting a local Student model to default.*

## Distillation Results (Milestone 5)
- **Verified dataset (`scripts/expand_distill_data.py`):** `203` SFT train / `51` SFT eval + `555` DPO train / `147` DPO eval (filtered by `verify_and_map_citations`).
- **Training (`notebooks/train_qlora_dpo.ipynb`, Kaggle T4 GPU):** 4-bit NF4 QLoRA SFT $\to$ DPO alignment on `Qwen/Qwen2.5-1.5B-Instruct` $\to$ FP16 merge.
- **Quantization (`llama.cpp`):** `2,944.68 MiB` (`16.00 BPW`) $\to$ **`934.69 MiB` `Q4_K_M` GGUF (`5.08 BPW`)**, served locally on CPU via Ollama (`models/Modelfile`).
- **Live Quality-Gated Cascade Finding:** `veriops-student` ran on CPU in `1.58s` warm (`$0.00`) with valid JSON, but overfit to `--kb-dir .` source paths and emitted uncited output on `sample_kb/` runbooks. `verify_and_map_citations` failed closed and `ModelRouter`'s `quality_check` escalated `local -> fast` (`gemini-3.5-flash-lite`), returning a grounded answer with citation `[1]` (`score=1.000`). Unanswerable queries were blocked pre-LLM at `score=0.000` (`0` wasted tokens). See `ADR-022`.

## CI / Eval Regression Gate
- [`.github/workflows/ci.yml`](.github/workflows/ci.yml) runs `uv sync --frozen`, `ruff check .`, `pytest`, and [`evals/ci_gate.py`](evals/ci_gate.py) (`--results docs/v1_results.json`) at `$0` with no API keys on every push/PR to `main`.

---

## Setup & Common Commands

```powershell
cd veriops
uv sync                                  # Install dependencies
Copy-Item .env.example .env              # Add Gemini API key(s) (comma-separated supported)

# Offline verification (zero API cost)
uv run pytest                            # Full unit + security red-team suite
uv run ruff check .                      # Lint & import checks

# Local distilled Student model (Ollama)
cd models
ollama create veriops-student -f Modelfile
cd ..
# Set VERIOPS_LOCAL_MODEL=veriops-student in .env

# Run VeriOps
uv run python scripts/veriops_cli.py "How do we recover from ERR_REDIS_POOL_EXHAUSTED?"
uv run python scripts/veriops_cli.py --use-cove
uv run python evals/run_evals.py         # 25-case benchmark -> docs/RESULTS.md
uv run python evals/analyze_results.py   # Multi-label axial error analysis report
```

## Documentation
- [`docs/DECISIONS.md`](docs/DECISIONS.md) — Architecture Decision Records (`ADR-001` to `ADR-022`)
- [`docs/RESULTS.md`](docs/RESULTS.md) & `docs/v1_results.json`–`v4_results.json` — Evaluation scoreboard (`evals/run_evals.py`, `evals/run_benchmark.py`)
- [`docs/ERROR_ANALYSIS.md`](docs/ERROR_ANALYSIS.md) — Open/axial trace error coding log
- [`docs/THREAT_MODEL.md`](docs/THREAT_MODEL.md) — OWASP Top 10 for LLM Applications mapping
- [`docs/Learn.md`](docs/Learn.md) — Concept & Q&A learning log
