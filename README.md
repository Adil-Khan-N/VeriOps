# VeriOps

**Evidence-First Engineering & Operations Copilot**

VeriOps is an end-to-end, production-minded AI engineering system built across **6 milestones (0–5)**: resilient multi-provider LLM backbone, incremental contextual Hybrid RAG + Reranking, error analysis + LLM-as-a-Judge + Chain-of-Verification, plain-Python bounded state machine + `FastMCP` repo tools + hardened Docker sandbox + OWASP guardrails, and a **distilled `Q4_K_M` local CPU Student model** (`Qwen2.5-1.5B` QLoRA SFT + DPO).

> **Current Status:** **VeriOps `v1.1.0` Complete!** Milestones 0–5, **VeriOps Studio** web UI, CI Eval Gate, and **`v4.1` Local Student Recovery (`100%` local offload, `PASS` on all CI thresholds)** are done and verified.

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
| **`v4` (old)** | v3 + `<untrusted_document>` + `veriops-student` v1 (skewed DPO/data) | **100.00%** | **1.0000** | 60.00% | **100.00%** | **0.00%** | **100.00%** | 8,826 ms | 22,214 |
| **`v4.1` (new)** | v3 + `<untrusted_document>` + `veriops-student-v2` (fixed ChatML DPO) | **100.00%** | **1.0000** | **82.50%** | **100.00%** | **0.00%** | **100.00%** | 7,828 ms | 20,897 |

*\*Answer-generation tokens only (`LLMReranker` tokens are separate). In `v3`/`v4`/`v4.1`, all `5/5` unanswerable cases were blocked pre-LLM (`score < 0.35`). After fixing DPO ChatML parity, `<untrusted_document>` train/serve parity, uniform chunk sampling (`368` SFT / `1,044` DPO train pairs), and `eval_loss` checkpointing, `veriops-student-v2` jumped from **`60.0% → 82.5%` keyword hit** (`PASS` on all 6 `ci_gate.py` checks), **`100%` factual (`90%` hit) & `code_lookup` (`100%` hit)**, and **`20/20` (`100%`) local CPU offload with `0` cloud escalations** (`2.2×` faster than `v3`). See `ADR-023`.*

## Distillation Results (Milestone 5)
- **Updated `v4.1` distillation dataset (`data/distill_v2/`):** `368` SFT train / `94` eval + `1,044` DPO train / `282` eval (`sample_kb/` held out, uniform seeded sampling, `<untrusted_document>` train/serve match).
- **Training (`notebooks/train_qlora_dpo.ipynb`, Kaggle T4 GPU):** 4-bit NF4 QLoRA SFT (`2` epochs, `lr=1e-4`) $\to$ ChatML-matched DPO (`1` epoch, `lr=5e-6`, `eval_loss` best-checkpointing) on `Qwen/Qwen2.5-1.5B-Instruct` $\to$ FP16 merge.
- **Quantization (`llama.cpp`):** `2,944.68 MiB` (`16.00 BPW`) $\to$ **`934.69 MiB` `Q4_K_M` GGUF (`5.08 BPW`)**, served locally on CPU via Ollama (`models/Modelfile`).
- **Live Result:** `veriops-student-v2` handled **`20/20` (`100%`)** of answerable queries locally with **`0` escalations**, **`100%` citation validity & abstention accuracy**, and **`82.5%` keyword hit** (`PASS` on `evals/ci_gate.py`). See `ADR-022` & `ADR-023`.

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
- [`docs/DECISIONS.md`](docs/DECISIONS.md) — Architecture Decision Records (`ADR-001` to `ADR-023`)
- [`docs/RESULTS.md`](docs/RESULTS.md) & `docs/v1_results.json`–`v4_results.json` — Evaluation scoreboard (`evals/run_evals.py`, `evals/run_benchmark.py`)
- [`docs/ERROR_ANALYSIS.md`](docs/ERROR_ANALYSIS.md) — Open/axial trace error coding log
- [`docs/THREAT_MODEL.md`](docs/THREAT_MODEL.md) — OWASP Top 10 for LLM Applications mapping
- [`docs/Learn.md`](docs/Learn.md) — Concept & Q&A learning log
