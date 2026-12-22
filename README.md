# VeriOps

**Evidence-First Engineering & Operations Copilot**

VeriOps is a production-minded AI engineering system designed to answer technical questions over codebases, runbooks, and incident logs with verifiable `[1]` citations, claim-level verification, safe `FastMCP` code-investigation tools, an isolated Docker sandbox, OWASP-aligned guardrails, and smart local/cloud model routing.

> **Current Status:** **Milestones 0, 1, 2, 3 & 4 Complete — Ready for Milestone 5 (Model Routing & QLoRA/DPO Distillation).** See [`../README.md`](../README.md) for the full roadmap.

---

## Implemented Architecture (Milestones 0–4)

```text
[User Request] -> validate_user_input -> SlidingWindowRateLimiter -> redact_pii
  └─▶ VeriOpsStateMachine (max_steps, max_tokens, timeout_s)
        ├─▶ route          (IntentRouter -> qa | investigate | action)
        ├─▶ retrieve       (TwoStageRetriever: Dense + BM25 -> RRF -> Reranker)
        │                   + FastMCP read-only repo tools (resolve_safe_path, shell=False)
        │                   + DockerSandbox (--network=none, --read-only, --cap-drop=ALL)
        ├─▶ verify         (verify_and_map_citations + ChainOfVerification)
        ├─▶ propose_action (ProposedAction + idempotency_key)
        ├─▶ hitl_gate      (fail-closed -> HITLActionExecutor + JSONLAuditLogger)
        └─▶ finalize       (scan_output_for_leaks_and_xss + JSONLTraceRecorder + cost.py)
```

### Key Modules Implemented
- **Milestone 0 — Config & LLM Backbone:** [`config.py`](src/veriops/config.py), [`adapters/base.py`](src/veriops/adapters/base.py), [`adapters/retry.py`](src/veriops/adapters/retry.py), [`adapters/key_pool.py`](src/veriops/adapters/key_pool.py), [`adapters/gemini.py`](src/veriops/adapters/gemini.py), [`adapters/openai_compat.py`](src/veriops/adapters/openai_compat.py), [`observability/cache.py`](src/veriops/observability/cache.py)
- **Milestone 1 — Vertical Slice RAG & Baseline Eval:** [`ingestion/`](src/veriops/ingestion), [`retrieval/embeddings.py`](src/veriops/retrieval/embeddings.py), [`retrieval/vector_store.py`](src/veriops/retrieval/vector_store.py), [`workflows/rag_qa.py`](src/veriops/workflows/rag_qa.py), [`sample_kb/`](sample_kb), [`evals/golden_v1.jsonl`](evals/golden_v1.jsonl), [`evals/run_evals.py`](evals/run_evals.py)
- **Milestone 2 — Hybrid RAG, Reranking & Tracing:** [`ingestion/sync.py`](src/veriops/ingestion/sync.py), contextual chunker in [`ingestion/chunker.py`](src/veriops/ingestion/chunker.py), [`retrieval/bm25.py`](src/veriops/retrieval/bm25.py), [`retrieval/hybrid.py`](src/veriops/retrieval/hybrid.py), [`retrieval/reranker.py`](src/veriops/retrieval/reranker.py), [`observability/tracing.py`](src/veriops/observability/tracing.py), [`observability/cost.py`](src/veriops/observability/cost.py)
- **Milestone 3 — Error Analysis, Judge & Verification:** [`evals/analyze_results.py`](evals/analyze_results.py), [`evals/judge.py`](evals/judge.py), [`security/verifier.py`](src/veriops/security/verifier.py)
- **Milestone 4 — Workflows, MCP Tools, Sandbox & Security:** [`workflows/router.py`](src/veriops/workflows/router.py), [`workflows/state_machine.py`](src/veriops/workflows/state_machine.py), [`workflows/hitl.py`](src/veriops/workflows/hitl.py), [`tools/repo_tools.py`](src/veriops/tools/repo_tools.py), [`tools/mcp_server.py`](src/veriops/tools/mcp_server.py), [`tools/sandbox.py`](src/veriops/tools/sandbox.py), [`security/pii.py`](src/veriops/security/pii.py), [`security/guardrails.py`](src/veriops/security/guardrails.py), [`security/rate_limit.py`](src/veriops/security/rate_limit.py), [`docs/THREAT_MODEL.md`](docs/THREAT_MODEL.md), [`tests/test_security_redteam.py`](tests/test_security_redteam.py)

---

## Setup & Common Commands

```powershell
cd veriops
uv sync                                  # Install dependencies
Copy-Item .env.example .env              # Add Gemini API key(s) (comma-separated supported)

uv run pytest                            # Run full offline unit + red-team test suite
uv run ruff check .                      # Lint & import checks

uv run python scripts/smoke_gemini.py    # Live Gemini + retry + cache smoke check
uv run python scripts/ask_rag.py         # Interactive RAG Q&A against sample_kb/
uv run python evals/run_evals.py         # 25-case baseline eval -> docs/RESULTS.md
uv run python evals/analyze_results.py   # Multi-label axial error analysis report
```
