# VeriOps

**Evidence-First Engineering & Operations Copilot**

VeriOps is a production-minded AI engineering system designed to answer technical questions over codebases, runbooks, and incident logs with verifiable `[1]` citations, claim-level verification, safe tool execution, rigorous offline evaluations, and smart local/cloud model routing.

> **Current Status:** **Milestones 0, 1, 2 & 3 Complete — Entering Milestone 4 (Workflows, `FastMCP` Code Tools, Docker Sandbox & OWASP Security).** See [`../README.md`](../README.md) for the full roadmap.

---

## Implemented Architecture (Milestones 0–3)

```text
Knowledge Base (sample_kb/ or any repo)
  └─▶ load_directory() -> IncrementalSyncer (SQLiteDocumentRegistry, SHA-256 purge-first)
        └─▶ contextual_chunk_document() -> Embedder (Gemini / SentenceTransformer)
              ├─▶ VectorStore (NumpyVectorStore / FAISSVectorStore)
              └─▶ BM25Index (code-aware tokenizer)

User Query
  └─▶ TwoStageRetriever
        ├─▶ Stage 1: HybridRetriever (Dense + BM25 -> Reciprocal Rank Fusion + doc_type filter)
        └─▶ Stage 2: Reranker (LLMReranker [0, 1] / lazy CrossEncoderReranker)
  └─▶ RAGPipeline.ask()
        ├─▶ Pre-LLM Score Gate (threshold calibrated via calibrate_abstention_threshold)
        ├─▶ CachedLLMClient -> RetryingLLMClient -> RotatingGeminiClient / OpenAICompatibleAdapter
        ├─▶ verify_and_map_citations() -> RAGResponse (grounded [1] citations or safe abstention)
        └─▶ Optional Post-Check: ChainOfVerification (atomic claim extraction -> evidence check)

Evaluation & Observability
  ├─▶ JSONLTraceRecorder (SpanEvent JSONL spans) + estimate_cost_usd() (cached-token aware)
  ├─▶ evals/run_evals.py + evals/golden_v1.jsonl (25-case benchmark -> docs/RESULTS.md)
  ├─▶ evals/analyze_results.py (multi-label open/axial coding -> docs/ERROR_ANALYSIS.md)
  └─▶ evals/judge.py (calibrated binary LLM-as-a-Judge + Cohen's kappa)
```

### Key Modules Implemented
- **Config & LLM Backbone (Milestone 0):** [`config.py`](src/veriops/config.py), [`adapters/base.py`](src/veriops/adapters/base.py), [`adapters/retry.py`](src/veriops/adapters/retry.py), [`adapters/key_pool.py`](src/veriops/adapters/key_pool.py), [`adapters/gemini.py`](src/veriops/adapters/gemini.py), [`adapters/openai_compat.py`](src/veriops/adapters/openai_compat.py), [`observability/cache.py`](src/veriops/observability/cache.py)
- **Vertical Slice RAG & Baseline Eval (Milestone 1):** [`ingestion/`](src/veriops/ingestion), [`retrieval/embeddings.py`](src/veriops/retrieval/embeddings.py), [`retrieval/vector_store.py`](src/veriops/retrieval/vector_store.py), [`workflows/rag_qa.py`](src/veriops/workflows/rag_qa.py), [`sample_kb/`](sample_kb), [`evals/golden_v1.jsonl`](evals/golden_v1.jsonl), [`evals/run_evals.py`](evals/run_evals.py)
- **Hybrid RAG, Reranking & Tracing (Milestone 2):** [`ingestion/sync.py`](src/veriops/ingestion/sync.py), contextual chunker in [`ingestion/chunker.py`](src/veriops/ingestion/chunker.py), [`retrieval/bm25.py`](src/veriops/retrieval/bm25.py), [`retrieval/hybrid.py`](src/veriops/retrieval/hybrid.py), [`retrieval/reranker.py`](src/veriops/retrieval/reranker.py), [`observability/tracing.py`](src/veriops/observability/tracing.py), [`observability/cost.py`](src/veriops/observability/cost.py)
- **Error Analysis, Judge & Verification (Milestone 3):** [`evals/analyze_results.py`](evals/analyze_results.py), [`evals/judge.py`](evals/judge.py), [`security/verifier.py`](src/veriops/security/verifier.py)

---

## Setup & Common Commands

```powershell
cd veriops
uv sync                                  # Install dependencies
Copy-Item .env.example .env              # Add Gemini API key(s) (comma-separated supported)

uv run pytest                            # Run full offline unit test suite
uv run ruff check .                      # Lint & import checks

uv run python scripts/smoke_gemini.py    # Live Gemini + retry + cache smoke check
uv run python scripts/ask_rag.py         # Interactive RAG Q&A against sample_kb/
uv run python evals/run_evals.py         # 25-case baseline eval -> docs/RESULTS.md
uv run python evals/analyze_results.py   # Multi-label axial error analysis report
```
