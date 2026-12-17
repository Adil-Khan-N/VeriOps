# VeriOps

**Evidence-First Engineering & Operations Copilot**

VeriOps is a production-minded AI engineering system designed to answer technical questions over codebases, runbooks, and incident logs with verifiable `[1]` citations, strict `"I don't know"` abstention, safe tool execution, rigorous offline evaluations, and smart local/cloud model routing.

> **Current Status:** **Milestone 1 Vertical Slice Built** (Ingestion, Vector Search, Grounded RAG Q&A, 25-case Golden Dataset & Eval Harness). See [`../README.md`](../README.md) for the full roadmap through Milestones 2–5.

---

## Implemented Architecture (Milestones 0 & 1)

```text
Knowledge Base (sample_kb/ or any repo)
  └─▶ load_directory() -> chunk_documents() -> Embedder (Gemini / SentenceTransformer)
        └─▶ VectorStore (NumpyVectorStore / FAISSVectorStore)

User Query
  └─▶ RAGPipeline.ask()
        ├─▶ Embed query -> VectorStore.search(top_k)
        ├─▶ Pre-LLM Score Gate (score < min_score => abstain at $0)
        ├─▶ CachedLLMClient -> RetryingLLMClient -> GeminiAdapter / OpenAICompatibleAdapter
        └─▶ verify_and_map_citations() -> RAGResponse (grounded [1] citations or safe abstention)
```

### Key Features Implemented
- **Typed Fail-Fast Configuration** ([`src/veriops/config.py`](src/veriops/config.py)): `pydantic-settings` with `VERIOPS_` env prefix, numeric bounds, and `SecretStr` masking.
- **Vendor-Independent LLM Layer** ([`src/veriops/adapters/`](src/veriops/adapters)): `LLMClient` Protocol, `GeminiAdapter`, `OpenAICompatibleAdapter` (Ollama/OpenAI/vLLM), `RetryingLLMClient` (timeouts + `asyncio.Semaphore` + full-jitter backoff), and `CachedLLMClient` (schema-aware SHA-256 SQLite cache).
- **Document Ingestion & Chunking** ([`src/veriops/ingestion/`](src/veriops/ingestion)): Deterministic POSIX `doc_id`s, SHA-256 `content_hash`, line-ending normalization, and overlapping fixed-size chunker (`chunk_id = doc_id::chunk_idx`).
- **Retrieval Layer** ([`src/veriops/retrieval/`](src/veriops/retrieval)): `Embedder` Protocol (`GeminiEmbedder`, lazy `SentenceTransformerEmbedder`) and `VectorStore` Protocol (`NumpyVectorStore` + lazy `FAISSVectorStore`) with `.npy`/`chunks.jsonl` disk persistence.
- **Evidence-First RAG Workflow** ([`src/veriops/workflows/rag_qa.py`](src/veriops/workflows/rag_qa.py)): Pre-LLM score threshold abstention, structured JSON citations (`RAGAnswerSchema`), and programmatic verification of both `cited_indices` and inline `[k]` tags.
- **Evaluation Harness** ([`evals/run_evals.py`](evals/run_evals.py), [`evals/golden_v1.jsonl`](evals/golden_v1.jsonl)): 25 curated cases (`factual`, `error_code`, `code_lookup`, `unanswerable`), fingerprinted eval index reuse, `Recall@K`, `MRR`, keyword hit rate, abstention metrics, and citation validity.

---

## Project Structure

```text
veriops/
├── src/veriops/
│   ├── config.py                  # Typed Settings (pydantic-settings)
│   ├── adapters/                  # LLMClient Protocol, Retry, Gemini, OpenAI-compat
│   ├── ingestion/                 # Document/Chunk models, directory loader, chunker
│   ├── retrieval/                 # Embedder & VectorStore Protocols (NumPy / FAISS)
│   ├── workflows/                 # Grounded RAGPipeline + citation verifier
│   └── observability/             # SQLiteResponseCache + CachedLLMClient
├── sample_kb/                     # Realistic engineering KB (runbooks, auth, incident, code)
├── evals/
│   ├── golden_v1.jsonl            # 25-case ground-truth evaluation dataset
│   └── run_evals.py               # Offline/live evaluation runner & Markdown reporter
├── scripts/
│   ├── smoke_gemini.py            # Milestone 0 live Gemini + retry + cache smoke check
│   └── ask_rag.py                 # Interactive Milestone 1 RAG CLI against sample_kb/
├── tests/                         # Deterministic unit & mock tests
├── docs/
│   ├── DECISIONS.md               # Architecture Decision Records (ADRs)
│   ├── Learn.md                   # Study & concept notes
│   ├── RESULTS.md                 # Experiment scoreboard (v1+)
│   ├── ERROR_ANALYSIS.md          # Trace error coding log (Milestone 3)
│   └── THREAT_MODEL.md            # OWASP LLM Top 10 threat model (Milestone 4)
└── pyproject.toml
```

---

## Setup & Usage

### 1. Install Dependencies (`uv`)
```powershell
cd veriops
uv sync
```

### 2. Configure Environment
Copy `.env.example` to `.env` and add your Gemini API key (`.env` is gitignored):
```powershell
Copy-Item .env.example .env
```

### 3. Run Tests & Linter (No API Key Required)
```powershell
uv run pytest
uv run ruff check .
```

### 4. Test Live With Gemini API
Run the interactive RAG Q&A CLI against `sample_kb/`:
```powershell
uv run python scripts/ask_rag.py
```
Or run the full 25-case `v1` baseline evaluation (writes `docs/RESULTS.md`):
```powershell
uv run python evals/run_evals.py
```
