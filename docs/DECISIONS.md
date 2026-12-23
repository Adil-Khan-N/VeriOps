# Architecture Decision Records (ADRs) — VeriOps

This log records *why* key engineering and AI/ML design choices were made so future changes don't accidentally undo critical invariants.

---

## ADR-001: Centralized Typed Configuration (`pydantic-settings`)
- **Context:** Scattering `os.getenv(...)` calls across modules causes silent typos, unvalidated types, and accidental secret leakage in logs.
- **Decision:** Centralize all runtime settings in `Settings(BaseSettings)` (`src/veriops/config.py`) with `env_prefix="VERIOPS_"`, `SecretStr` for `gemini_api_key`, and numeric validation bounds (`gt=0`, `ge=0`, `ge=1`).
- **Trade-off:** Requires explicit `validation_alias="GEMINI_API_KEY"` for unprefixed provider keys, in exchange for fail-fast startup validation and safe secret masking.

---

## ADR-002: `LLMClient` Structural Protocol & Normalized Request/Response Models
- **Context:** Calling `google-genai` or `httpx` directly inside RAG, workflows, or evals locks the codebase to one vendor and makes unit testing expensive.
- **Decision:** Define a `@runtime_checkable` `LLMClient(Protocol)` (`src/veriops/adapters/base.py`) with normalized `LLMRequest`, `LLMResponse`, `LLMMessage`, and `TokenUsage` models, plus a shared `LLMError` hierarchy (`retryable=True/False`).
- **Key Sub-Decisions:**
  1. **`system_instruction` kept separate from `messages`:** Enforces a security instruction hierarchy (untrusted user/doc content cannot masquerade as system rules) and improves provider-side prefix caching (static system prompt stays first).
  2. **`temperature=0.0` default:** An evidence-first engineering copilot and reproducible eval suite require deterministic outputs by default rather than creative sampling.
  3. **Structural `Protocol` over `abc.ABC`:** Any test double implementing `provider_name`, `generate`, and `count_tokens` satisfies `LLMClient` without inheritance boilerplate.
  4. **Separated `LLMOutputValidationError` vs. `LLMTransientError`:** Transient server/network failures benefit from blind exponential backoff, whereas schema validation failures need error-feedback repair rather than blind retries.

---

## ADR-003: Decorator Pattern for Retries, Full Jitter & Bounded Concurrency
- **Context:** Putting retry loops, timeouts, and semaphores inside each provider adapter duplicates complex concurrency code across `GeminiAdapter` and `OpenAICompatibleAdapter`.
- **Decision:** Isolate resilience in `call_with_retry` and `RetryingLLMClient` (`src/veriops/adapters/retry.py`) wrapping any `LLMClient`.
- **Key Concurrency Invariants:**
  1. **Never hold `asyncio.Semaphore` across `await sleep(...)`:** Releasing the concurrency slot before backing off prevents head-of-line slot starvation when multiple tasks hit `429`.
  2. **Full Jitter (`uniform(0, min(max_delay, base_delay * 2**attempt))`):** Prevents synchronized thundering-herd retry spikes.
  3. **Dependency-injected `sleep` and `rng`:** Keeps unit tests deterministic and millisecond-fast.

---

## ADR-004: Anti-Corruption Adapters & `$0` Offline Testability
- **Context:** Gemini (`google-genai`) and OpenAI-compatible endpoints (Ollama, OpenAI, vLLM) differ in role names (`"model"` vs. `"assistant"`), system prompt placement, usage metadata fields, and exception types. Also, we have a live Gemini API key only (no paid OpenAI/Anthropic keys).
- **Decision:** Build thin anti-corruption adapters (`GeminiAdapter`, `OpenAICompatibleAdapter`) sharing `map_http_status_to_error(...)`, validating `response_schema` locally with `model_validate_json()`, and accepting injected `client` / `httpx.AsyncClient` instances in `__init__`.
- **Consequence:** Both adapters are 100% unit-tested in `pytest` (`FakeGenAIClient` and `httpx.MockTransport`) with zero network calls and `$0` API spend, while `OpenAICompatibleAdapter` supports local CPU inference via Ollama (`/v1/chat/completions`).

---

## ADR-005: Exact SQLite Cache Outside Retry (`CachedLLMClient -> RetryingLLMClient -> Adapter`)
- **Context:** Repeated eval and RAG debugging runs waste API quota, latency, and money if identical deterministic requests hit the network every time.
- **Decision:** Implement `SQLiteResponseCache` + `CachedLLMClient` (`src/veriops/observability/cache.py`), composed *outside* `RetryingLLMClient`.
- **Key Sub-Decisions:**
  1. **Schema-aware SHA-256 key:** Hash `provider`, `model`, `system_instruction`, `messages`, `temperature`, `max_output_tokens`, and `response_schema.model_json_schema()` so editing a Pydantic field automatically invalidates stale cached JSON.
  2. **Bypass when `temperature > 0.0`:** Preserves sampling diversity when non-deterministic generation is explicitly requested.
  3. **Re-hydrate `parsed` on cache hit:** Store serialized response JSON (`parsed=None`) in SQLite and re-validate `request.response_schema.model_validate_json(text)` upon cache hit so callers receive a real typed `BaseModel` instance.
  4. **Decorator order (`Cached -> Retrying -> Adapter`):** Cache hits return in ~0 ms without acquiring semaphores, timers, or retry wrappers; cache misses still get full retry/timeout protection.






## 1.2
1. src/veriops/retrieval/vector_store.pyLazy-imported faiss: Removed import faiss from the top of the file and moved it inside FAISSVectorStore.__init__ and FAISSVectorStore.load. Now importing vector_store.py on Windows will not fail if faiss-cpu fails to load native .pyd/DLL binaries.Added the VectorStore Protocol: Defined a @runtime_checkable VectorStore protocol (dimension, size, add, search, save, load) so NumpyVectorStore and FAISSVectorStore can be swapped interchangeably via type annotations and isinstance() checks.Implemented NumpyVectorStore:Search math: Computes scores = self._vectors @ query_vec.reshape(-1) (exact inner product, matching faiss.IndexFlatIP for L2-normalized vectors) and ranks the top $k$ matches using np.argsort(scores)[::-1][:k].Persistence: Saves vectors to vectors.npy via np.save, chunks to chunks.jsonl, and store configuration (dimension, "backend": "numpy") to meta.json, with dimension and row-count validation on load().Extracted shared input validation: Consolidated chunk/embedding shape checks (_validate_add_inputs) and query reshaping/dimension checks (_validate_query_vector) into helper functions so both NumpyVectorStore and FAISSVectorStore enforce identical validation rules without duplicating code.2. src/veriops/retrieval/embeddings.pyAdded GeminiEmbedder:Uses the google-genai SDK (from google import genai lazy-loaded inside __init__) and reads GEMINI_API_KEY from the environment (or accepts an explicit api_key or pre-built client for dependency injection/testing).Calls client.models.embed_content with task_type="RETRIEVAL_DOCUMENT" in embed_texts() and task_type="RETRIEVAL_QUERY" in embed_query(), passing output_dimensionality=self.dimension.Passes the raw embedding vectors through l2_normalize() before returning so inner-product scores equal cosine similarity.Kept SentenceTransformerEmbedder and l2_normalize intact: Left SentenceTransformerEmbedder untouched (since it already lazy-imports sentence_transformers inside __init__) and verified l2_normalize uses lowercase naming and returns contiguous float32 unit vectors.3. tests/test_retrieval_v1.pySwitched store tests to NumpyVectorStore: Replaced FAISSVectorStore across all 7 existing test cases with NumpyVectorStore so the entire test suite runs cleanly on Windows without requiring faiss.Added ClassVar typing on FakeEmbedder.VECTORS: Typed VECTORS: ClassVar[dict[str, list[float]]] to satisfy static type checkers (mypy/pyright) for mutable class attributes.Added tests for new interfaces & GeminiEmbedder:test_numpy_vector_store_satisfies_protocol verifies isinstance(store, VectorStore).test_l2_normalize verifies unit normalization and safe handling of zero vectors.test_gemini_embedder_with_fake_client uses a mock FakeGenAIClient to verify GeminiEmbedder satisfies the Embedder protocol, passes the right task_type (RETRIEVAL_DOCUMENT vs. RETRIEVAL_QUERY) and output_dimensionality, and L2-normalizes the returned vectors.


---

## ADR-006: `VectorStore` & `Embedder` Protocols + Windows-Portable `NumpyVectorStore` / `GeminiEmbedder`
- **Context:** Windows Smart App Control blocked unsigned native `.pyd` extensions inside `faiss-cpu` (`_swigfaiss.pyd`) and `scikit-learn` (`murmurhash` inside `sentence-transformers`), preventing `pytest` collection on Windows, while `numpy`, `google-genai`, and `httpx` load cleanly.
- **Decision:** Introduce `@runtime_checkable` `VectorStore` (`src/veriops/retrieval/vector_store.py`) and `Embedder` (`src/veriops/retrieval/embeddings.py`) Protocols. Add **`NumpyVectorStore`** (exact normalized inner-product `vectors @ query_vec` + `.npy` / `chunks.jsonl` persistence) and **`GeminiEmbedder`** (`gemini-embedding-001` with `RETRIEVAL_DOCUMENT` / `RETRIEVAL_QUERY` task types), while moving `import faiss` inside `FAISSVectorStore.__init__` / `load` (lazy import).
- **Trade-off:** Pure-NumPy search is linear ($O(N \cdot D)$), which runs in ~1 ms on CPU for tens of thousands of chunks; once deployed in Linux/Docker/Colab, `FAISSVectorStore` and `SentenceTransformerEmbedder` plug into `RAGPipeline` with zero downstream code changes.

---

## ADR-007: Deterministic `doc_id` / `chunk_id` & Fixed-Size `v1` Baseline Before Hybrid RAG
- **Context:** Jumping straight to contextual chunking, BM25, and Cross-Encoder reranking makes it impossible to measure which optimization actually helped. Random UUIDs also break repeatable evaluation across runs and platforms.
- **Decision:** Derive `doc_id` from normalized POSIX relative paths (`path.relative_to(root).as_posix()`) and `chunk_id = f"{doc_id}::chunk_{idx}"`, compute SHA-256 `content_hash` on ingestion, and start `v1` with fixed-size sliding-window chunks (`chunk_size=800`, `overlap=150`) with metadata copied onto every `Chunk`.
- **Consequence:** Ground-truth `evals/golden_v1.jsonl` maps deterministically across Windows/Linux, and `v1` establishes an honest baseline before Milestone 2 upgrades.

---

## ADR-008: Two-Layer Grounding & Abstention Gate (`min_score` + Citation Verifier)
- **Context:** Prompt instructions alone do not stop LLMs from fabricating out-of-range `[9]` citations or guessing answers when retrieved context is irrelevant.
- **Decision:** Enforce two programmatic gates in `RAGPipeline` (`src/veriops/workflows/rag_qa.py`):
  1. **Pre-LLM score gate (`min_score=0.20`):** Empty stores or low-similarity top hits short-circuit to `"I don't know based on the available evidence."` at `$0` LLM cost.
  2. **Post-LLM citation verifier (`verify_and_map_citations`):** Inspects both `parsed.cited_indices` and regex-extracted `[k]` inline tags in `parsed.answer`; any out-of-range index or non-abstained answer with zero valid citations is overridden to safe abstention.

---

## ADR-009: Fingerprinted Eval Index & Separate Retrieval/Generation Metrics
- **Context:** Re-embedding `sample_kb/` on every eval tweak wastes quota/time, and a single "accuracy" score hides whether failures are retrieval misses or generation/abstention bugs.
- **Decision:** Persist the `v1` eval index keyed by a SHA-256 fingerprint of `(doc_ids, content_hashes, chunk_size, overlap, embedding_model, dimension)` (`evals/run_evals.py`), and track `Recall@K`, `MRR`, `Keyword Hit Rate`, `Abstention Accuracy`, `False Abstention Rate`, and `Citation Validity` separately against `evals/golden_v1.jsonl`.


---

## ADR-010: Multi-Key Gemini Rotation Pool & Transport Error Normalization
- **Context:** Free-tier Gemini API keys hit per-minute RPM limits (`429`), one project key returned `403 PERMISSION_DENIED` (free tier unavailable), and `google-genai` surfaces transient network drops as raw `httpx2.ConnectError` rather than `APIError`.
- **Decision:** Introduce `APIKeyPool` + `RotatingGeminiClient` (`src/veriops/adapters/key_pool.py`) fed by comma-separated `GEMINI_API_KEY` parsing in `Settings.get_gemini_api_keys()`, share the pool with `GeminiEmbedder`, and map `httpx`/`httpx2` `TimeoutException` and `RequestError`/`OSError` inside `GeminiAdapter`.
- **Consequence:** Requests spread round-robin across healthy keys (`0 ms` failover on `429`), denied `401`/`403` keys are permanently skipped for the run, cooldown sleep triggers only when all active keys are throttled, and transient TLS/socket drops are retried cleanly by `RetryingLLMClient`.

---

## ADR-011: Incremental SHA-256 Sync with Purge-First & Crash-Safe Registry Ordering
- **Context:** Rebuilding and re-embedding the entire vector store when one file changes does not scale and wastes API quota. Updating only modified chunks without deleting first also leaves stale "ghost chunks" when a file shrinks.
- **Decision:** Track `(doc_id, content_hash, chunk_count, updated_at)` in `SQLiteDocumentRegistry` (`src/veriops/ingestion/sync.py`), add `delete_by_doc_ids(...)` to the `VectorStore` Protocol (`NumpyVectorStore` & `FAISSVectorStore`), and inject `chunker` as a callable into `IncrementalSyncer`.
- **Key Ordering Invariant:** Purge deleted/modified chunks from `VectorStore` **and** delete their old registry rows *before* embedding, then upsert new registry rows **only after** `vector_store.add(...)` succeeds. If embedding crashes mid-run, the next sync retries the document instead of falsely treating it as unchanged.


---

## ADR-012: Contextual Chunking, Code-Aware BM25 & Reciprocal Rank Fusion (`v2`)
- **Context:** Fixed-size slicing creates "orphan chunks" that lose their file/section heading, and pure dense embeddings can blur exact identifiers (`ERR_REDIS_POOL_EXHAUSTED`, `SQLSTATE_40P01`). Adding raw cosine scores (`[-1, 1]`) directly to unbounded BM25 scores (`0..25+`) lets BM25 dominate retrieval.
- **Decision:** Keep `v1` fixed chunking intact for reproducibility and add `contextual_chunk_document` (splitting Markdown by heading hierarchy + prepending `[File: ... | Section: ...]`), `BM25Index` with code-aware regex tokenization (`[a-z0-9_]+`), and `HybridRetriever` fusing ranks via Reciprocal Rank Fusion (`weight / (k_rrf + rank)`, `k_rrf=60`) with optional `doc_type` metadata filtering (`src/veriops/retrieval/bm25.py`, `src/veriops/retrieval/hybrid.py`).
- **Critical Invariant:** Do **not** feed RRF scores (`~0.016–0.033`) into `RAGPipeline`'s cosine `min_score=0.20` gate—decouple ranking (RRF) from abstention gating (raw dense cosine score or reranker `[0, 1]` score).

---

## ADR-013: Async `Reranker` Protocol with Windows-Native `LLMReranker` (`v3`)
- **Context:** Stage-1 Bi-Encoder + BM25 retrieval optimizes recall, not fine-grained pair relevance. `sentence-transformers` `CrossEncoder` is blocked on Windows by Smart App Control (`sklearn.utils.murmurhash`), while `LLMClient` works natively with zero extra DLLs.
- **Decision:** Define an async `Reranker` Protocol (`src/veriops/retrieval/reranker.py`) with two implementations: lazy-imported `CrossEncoderReranker` (offloading CPU `predict` via `asyncio.to_thread`) for Linux/Docker/Colab, and `LLMReranker` (structured `RerankScoresSchema` scoring candidates in `[0.0, 1.0]`, falling back to Stage-1 ordering on `LLMError`), orchestrated by `TwoStageRetriever`.
- **Consequence:** `LLMReranker` scores only Stage-1's top 15–20 candidates, preserves Stage-1 rank on ties, drops invalid indices safely, and outputs calibrated `[0, 1]` relevance scores suitable for abstention gating.

---

## ADR-014: Local JSONL Span Tracing & Cached-Token Cost Telemetry
- **Context:** Debugging RAG/agent failures (Milestone 3) requires per-query span timings, retrieved chunk IDs, token counts, and error types without forcing an external server onto a CPU-only laptop.
- **Decision:** Implement `JSONLTraceRecorder` (`src/veriops/observability/tracing.py`) writing OpenTelemetry-style `SpanEvent` JSONL lines via a `@contextmanager` that records in `finally:` and re-raises exceptions, paired with `estimate_cost_usd` (`src/veriops/observability/cost.py`) handling cached-token discounts (with `0.0` defaults for local/unconfigured models).
- **Consequence:** Zero-infrastructure local tracing ready for Milestone 3 open/axial coding (`docs/ERROR_ANALYSIS.md`) and future export to Langfuse/Arize Phoenix/OpenTelemetry.


---

## ADR-015: Automated Multi-Label Error Analysis (`evals/analyze_results.py`)
- **Context:** Single aggregate metrics hide *why* queries failed or why latency spiked, and real failures often co-occur on the same case (e.g., `g14` had both `metric_brittleness` and `rate_limit_latency`).
- **Decision:** Build `classify_case` + `analyze_results` (`evals/analyze_results.py`) assigning multiple axial failure labels per case (`provider_or_generation_error`, `retrieval_false_pass`, `retrieval_miss`, `false_abstention`, `citation_error`, `metric_brittleness`, `rate_limit_latency`), tracking wasted tokens/latency on unanswerable queries, and reading optional JSONL spans (`load_spans`).
- **Consequence:** Directly exposed that `v1`'s `g21–g25` wasted `6,010` tokens (`170.3s`) due to an uncalibrated `min_score=0.20` gate and that `g07`/`g11` were LLM-call fallback errors rather than retrieval misses.

---

## ADR-016: Binary LLM-as-a-Judge & Chance-Corrected Calibration (`evals/judge.py`)
- **Context:** Substring keyword matching penalizes correct paraphrased answers (e.g., `g14`), while 1–5 Likert LLM scales drift inconsistently across runs.
- **Decision:** Use structured binary verdicts (`faithful: bool`, `answers_query: bool`, `reason: str`) at `temperature=0.0`, paired with `compute_judge_agreement` and `compute_cohens_kappa` to calibrate the judge against human-labeled examples.
- **Consequence:** Separates faithfulness (grounding) from answer relevance and prevents trusting an uncalibrated judge blindly.

---

## ADR-017: Two-Pass Chain-of-Verification & Balanced-Accuracy Abstention Tuning
- **Context:** Even answers with valid `[1]` citations can sneak unsupported numeric/factual claims into prose, and optimizing abstention threshold with plain accuracy fails on imbalanced datasets (20 answerable vs. 5 unanswerable).
- **Decision:** Implement `ChainOfVerification` (`src/veriops/security/verifier.py`) with two structured passes (extract atomic claims $\to$ verify each claim independently against evidence, short-circuiting to `passed=False` if `evidence_texts` is empty and failing closed on empty verdicts), plus `calibrate_abstention_threshold` maximizing `(TPR + TNR) / 2`.
- **Consequence:** Catches claim-level hallucinations inside cited answers and replaces hand-guessed `min_score` values with a data-driven threshold.


---

## ADR-018: Explicit Plain-Python State Machine & `IntentRouter`
- **Context:** Unbounded agent loops (`while True`) risk infinite retries and runaway token spend, and heavy agent frameworks obscure control flow during learning and debugging.
- **Decision:** Implement `IntentRouter` (`src/veriops/workflows/router.py`, structured `RouteDecision` using `system_instruction`) and `VeriOpsStateMachine` (`src/veriops/workflows/state_machine.py`) with typed `AgentState`, audit `history`, injectable node handlers, hard `BudgetLimits` (`max_steps=6`, `max_tokens=12_000`, `timeout_s=60.0`), and a fail-closed `hitl_gate` (`hitl_approved is None` $\to$ `"awaiting_hitl"`).
- **Consequence:** Every transition is explicit, bounded, deterministic to test offline, and ready to route simple classification tasks to a local `$0` CPU model in Milestone 5.

---

## ADR-019: Separated Read-Only `FastMCP` Tools, Hardened Docker Sandbox & Idempotent HITL Executor
- **Context:** Giving an LLM direct filesystem, shell, or external write access introduces path traversal, command injection, secret exfiltration, and duplicate side effects on retries.
- **Decision:** Keep pure path-hardened tools in `src/veriops/tools/repo_tools.py` (`resolve_safe_path` using `.resolve()` + `.is_relative_to()`, `.env*` blocklist, `shell=False`) wrapped by a thin `FastMCP` server (`mcp_server.py`) with backend-bound `repo_root`. Run reproduction code via `DockerSandbox` (`--rm`, `--network=none`, `--read-only`, `--cap-drop=ALL`, `--security-opt=no-new-privileges`, `--pids-limit=64`, `python -I -` over stdin, output truncation). Execute write actions only through `HITLActionExecutor` (`src/veriops/workflows/hitl.py`) enforcing explicit approval, tool allow-list, `asyncio.Lock()`, `idempotency_key` deduplication (recorded only after success), and JSONL `audit.jsonl` logging.
- **Consequence:** Code-investigation and action execution stay strictly least-privilege and 100% testable offline without Docker or MCP subprocesses.

---

## ADR-020: Defense-in-Depth Guardrails & Automated OWASP Red-Team Suite
- **Context:** Prompt instructions alone cannot stop delimiter breakout, secret leakage, XSS, or DoS/length-bomb abuse.
- **Decision:** Layer `validate_user_input`, `wrap_untrusted_document` (escaping `<untrusted_document` / `</untrusted_document>` tags and `html.escape`-ing `doc_id`), `redact_pii` (`bearer_token` redacted before `secret`), `scan_output_for_leaks_and_xss`, and thread-safe `SlidingWindowRateLimiter`, mapped in `docs/THREAT_MODEL.md` and verified by `tests/test_security_redteam.py`.


---

## ADR-021: Task-Aware Model Routing, Escalation Cascade & Local Student Distillation (`v4`)
- **Context:** Routing every request (classification, simple Q&A, complex debugging) to a frontier cloud model wastes latency and quota.
- **Decision:** Implement `ModelRouter` (`src/veriops/workflows/model_router.py`) routing `classify`/`rewrite`/simple `qa` to local CPU Ollama (`qwen2.5:1.5b` / distilled `veriops-student` via `OpenAICompatibleAdapter`), `moderate` to `fast_model`, and `complex`/`investigate`/`action` to `smart_model`—escalating upward on transient/timeout/validation/quality failures while failing fast on `LLMAuthError`.
- **Distillation Pipeline:** Synthesize verified `SFTExample` (`203` train / `51` eval) and deterministic hard-negative `DPOExample` (`555` train / `147` eval) JSONL datasets from real repo docs/code (`scripts/expand_distill_data.py` + `evals/build_distill_dataset.py`), fine-tune `Qwen/Qwen2.5-1.5B-Instruct` via 4-bit QLoRA SFT $\to$ DPO on a free Kaggle T4 GPU (`notebooks/train_qlora_dpo.ipynb`), and quantize to **`Q4_K_M` GGUF (`934.69 MiB`, `5.08 BPW`)** for local CPU Ollama deployment (`models/Modelfile`).
- **End-to-End Integration:** Wire all guardrails, incremental sync, hybrid retrieval + reranking, model routing, citation verification, optional CoVe, output scanning, and JSONL tracing into `scripts/veriops_cli.py`.

---

## ADR-022: Quality-Gated Model Cascade & CI Eval Regression Gate
- **Live Finding:** During end-to-end testing on `sample_kb/`, the distilled `veriops-student` model (`Q4_K_M`, Ollama ChatML template confirmed) ran on local CPU in `1.58s` warm (`4.80s` cold) at `$0.00` and returned valid `RAGAnswerSchema` JSON—but hallucinated a VeriOps repository path (`./src/veriops/adapters/sqla/test_sqla_deterministic.py`, `cited_indices=[]`) on `ERR_REDIS_POOL_EXHAUSTED` due to distillation domain skew (`scripts/expand_distill_data.py --kb-dir .` over-represented VeriOps source files vs. ops runbooks).
- **Mitigation:** `verify_and_map_citations` failed closed (preventing hallucination leak), and `scripts/veriops_cli.py` now passes `_local_quality_check` into `ModelRouter.generate(..., quality_check=...)` so any uncited, invalid-citation, or abstained local output automatically escalates to `fast` (`gemini-3.5-flash-lite`) with `escalation_reasons` logged to `.veriops_traces.jsonl`. Pre-LLM reranker gating blocked unanswerable queries (`H100 GPU node taint policy`) at `score=0.000` with zero wasted tokens.
- **CI Regression Gate:** Added zero-API-key `evals/ci_gate.py` (enforcing minimum floors over `docs/v1_results.json`) and `.github/workflows/ci.yml` (`ruff check .`, `pytest`, and `ci_gate.py` on every push/PR to `main`).
- **Follow-up (Retraining):** Improving local Student answer quality directly requires regenerating `data/distill_scaled/` across mixed domains (ops runbooks, incidents, and docs—not just repo code) and repeating the QLoRA/DPO notebook run.

---

## ADR-023: `v4.1` Student Recovery (ChatML DPO Parity, Leak-Free Data & Full Local Offload)
- **Context:** `evals/ci_gate.py` blocked `v4` (`keyword_hit_rate 0.6000 < 0.80`). Root-cause inspection of `train_qlora_dpo.ipynb` and `expand_distill_data.py` identified four issues: (1) DPO fed raw string prompts with no `system_instruction` or ChatML tags at aggressive `lr=5e-5`, (2) training lacked `<untrusted_document>` tags used at serving time, (3) `chunks[:80]` over-sampled early alphabetical code files with no `sample_kb/` holdout, and (4) SFT ran 3 epochs on `203` rows with no `eval_loss` checkpointing.
- **Decision:** Regenerate leak-free `data/distill_v2/` (`368` SFT train / `94` eval, `1,044` DPO train / `282` eval; uniform seeded sampling, `sample_kb/` excluded, `<untrusted_document>` parity, batched `embed_texts(batch_size=64)`), fix DPO ChatML formatting + `lr=5e-6` + `max_length=2048` + `eval_loss` best-checkpoint saving, and deploy `veriops-student-v2-Q4_K_M.gguf` (`934.69 MiB`, `5.08 BPW`) via Ollama.
- **Measured Recovery (`golden_v1.jsonl`):** `Keyword Hit` **`60.00% → 82.50%` (+22.5 pts, `PASS` on all 6 `ci_gate.py` checks)**, `factual` `60% → 90%`, `code_lookup` `75% → 100%`, `Recall@5 100%`, `MRR 1.0000`, `Abstention Acc 100%`, `Citation Valid 100%`, **`local_final 12/20 → 20/20` (`100%` local CPU offload, `0` escalations)**, and avg latency **`8,826 ms → 7,828 ms`** (`2.2×` faster than `v3`).
