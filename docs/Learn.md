## Step 0.1 — Setup, Typed Configuration & Your First pytest

-  Concept 1: Why src/ layout + dev dependencies?
-  Concept 2: Fail-Fast Typed Config (config.py) + Secret Hygiene
    -  Rule #1 of AI/SDE security: Set up .gitignore before you ever create a .env file with an API key.
- Concept 3: pytest Crash Course (How It Works)
    -  Fixtures (like monkeypatch): If you put monkeypatch as a parameter in your test function (def test_something(monkeypatch):), pytest injects a helper that lets you safely set/delete environment variables (monkeypatch.setenv(...), monkeypatch.delenv(...)) only for that test, automatically restoring everything afterward!

## Step 0.2 — The LLMClient Interface, Normalized Schemas & Error Taxonomy
- Concept 1: Dependency Inversion with typing.Protocol
    - Your core app (retrieval, workflows, evals) depends only on an abstract contract (LLMClient).
    - Concrete adapters (GeminiAdapter, OpenAICompatibleAdapter) implement that contract.
-  Concept 2: Normalized Request/Response Models (No Vendor Leakage)
    - You should never let vendor-specific objects leak into the rest of VeriOps.
- Concept 3: Exception Hierarchy (Separating Retryable vs. Fatal Errors)

## Step 0.3 — async/await Revision & Resilience (src/veriops/adapters/retry.py)
-  async/await for AI/LLM Systems

Mini-Lesson: async/await for AI/LLM Systems 

  1. Why async? (I/O-Bound vs. CPU-Bound)
      - Calling Gemini or Ollama is I/O-bound: ~99% of the time your CPU is idle waiting for network bytes.
      - Synchronous code runs 20 requests sequentially (20 × 2s = 40s).
      - asyncio uses a single-threaded event loop: whenever a coroutine hits await (waiting on network or asyncio.sleep), Python
      pauses it and runs another ready task. Those same 20 requests finish in ~2–3 seconds.
  2. The 4 Rules of async/await:
      - Calling an async def function only returns a coroutine object; it does not run until you await it (or schedule it with
      asyncio.gather(...)).
      - Never block the event loop: never call time.sleep(...) or synchronous requests.get(...) inside an async def. That
      freezes all concurrent tasks. Always use await asyncio.sleep(...) and async clients like httpx.AsyncClient.
      - Bound concurrency with asyncio.Semaphore(N): Firing 500 asyncio.gather calls at once guarantees 429 Rate Limit errors.
      async with semaphore: ensures at most N requests are in-flight simultaneously.
      - Enforce hard timeouts: Wrap each attempt with await asyncio.wait_for(fn(), timeout=...) (or async with asyncio.timeout(.
      ..):) so a hung TCP socket never stalls your pipeline forever.


  Concept: Exponential Backoff with Full Jitter + Decorator Pattern

  - Why Full Jitter? If 10 concurrent tasks hit a 429 together and all wait 1s, 2s, 4s, they all wake up at the exact same
  millisecond and crash the server again (thundering herd). With Full Jitter:

                   ⎛       ⎛                            attempt⎞⎞
    delay = uniform⎝0,  min⎝max\_delay,  base\_delay × 2       ⎠⎠

  - Critical Concurrency Rule — Never Hold a Semaphore While Sleeping!
  Think about why: if Task A fails with 429 and sleeps for 4 seconds inside async with semaphore:, it wastes a concurrency slot
  doing nothing while blocking healthy tasks! Always acquire the semaphore only around the actual network attempt, release it on
  failure, and await sleep(delay) outside.
  - Decorator Pattern (RetryingLLMClient):
  Instead of copy-pasting retry + timeout + semaphore logic inside both GeminiAdapter and OpenAICompatibleAdapter, we write one
  RetryingLLMClient that wraps any LLMClient!


  //using Lamda Functions


   1. Why pass sleep and rng as optional parameters (Dependency Injection)?
      • Speed & Determinism in Tests: Real asyncio.sleep(3.0) makes unit tests slow, and random.uniform makes assertions flaky.
      Injecting fake_sleep and rng=lambda lo, hi: hi lets your retry tests run in milliseconds and assert exact backoff values
      ([0.5, 1.0]).
      • Clean Production Defaults: Callers in production don't pass them at all—they automatically get asyncio.sleep and random.
      uniform.
  2. What breaks if async with semaphore: wraps the entire retry loop instead of each individual attempt?
      • Slot Starvation (Head-of-Line Blocking): If 5 requests hit 429 and each sleeps for 4–8 seconds while holding the
      semaphore, all 5 concurrency slots sit completely idle while sleeping. Healthy requests get queued behind sleeping
      failures instead of using those slots!


# 0.4 Step 0.4 — Concrete Adapters (GeminiAdapter & OpenAICompatibleAdapter)
-  Concept 1: Anti-Corruption Layer (Isolate Vendor Quirks at the Edge)

  Every provider has annoying API differences. Your adapters absorb them so the rest of VeriOps never sees them:    

   Concern        │ Our Normalized LLMClient    │ Gemini (google-genai)             │ OpenAI-Compatible (Ollama / OpenAI)
  ────────────────┼─────────────────────────────┼───────────────────────────────────┼───────────────────────────────────────────
   Assistant role │ "assistant"                 │ "model" (must map "assistant" →   │ "assistant"
                  │                             │ "model")                          │
   System prompt  │ request.system_instruction  │ GenerateContentConfig(system_inst │ First message {"role": "system",
                  │                             │ ruction=...)                      │ "content": ...}
   Usage fields   │ input_tokens,               │ prompt_token_count,               │ usage.prompt_tokens,
                  │ output_tokens,              │ candidates_token_count,           │ usage.completion_tokens,
                  │ cached_tokens               │ cached_content_token_count        │ prompt_tokens_details.cached_tokens
   Errors         │ LLMRateLimitError,          │ google.genai.errors.APIError      │ httpx.HTTPStatusError (inspect
                  │ LLMAuthError, etc.          │ (inspect .code)                   │ response.status_code) +
                  │                             │                                   │ httpx.TimeoutException /
                  │                             │                                   │ httpx.RequestError

-  Concept 2: Status-Code Mapping & Strict Structured Output
 Both adapters should share the same HTTP status-code rules (hint: put a shared helper like raise_for_status_code(status_code:
  int, message: str, provider: str) or map_status_to_error(...) in base.py or a small helper so you don't duplicate the 429 /
  401 / 403 / 400 / 5xx if/elif table twice!):

  • 429 → LLMRateLimitError
  • 401, 403 → LLMAuthError
  • 400, 404, 422 → LLMBadRequestError
  • >= 500 → LLMTransientError

  And when request.response_schema is not None:

  • Tell the provider to output JSON matching the schema (response_mime_type="application/json" + response_schema=... for Gemini;
  response_format={"type": "json_object"} or json_schema for OpenAI-compatible).
  • Always validate the returned text locally with request.response_schema.model_validate_json(text)! If it raises
  ValidationError, raise LLMOutputValidationError—never silently return parsed=None when a schema was requested.


- Concept 3: Testing Both Adapters With $0 and Zero Network Calls
• Constructor Dependency Injection:
      • GeminiAdapter.__init__(self, api_key: str | None, default_model: str, client: genai.Client | None = None) — in
      production it creates genai.Client(api_key=api_key), in pytest you pass a tiny FakeGenAIClient!
      • OpenAICompatibleAdapter.__init__(self, base_url: str, default_model: str, api_key: str | None = None, http_client:
      httpx.AsyncClient | None = None) — in pytest, pass httpx.AsyncClient(transport=httpx.MockTransport(handler))!
      MockTransport lets you test real HTTP status codes (429, 401, 500), headers, JSON payloads, and timeouts in-memory.



## Step 0.5 — Exact SQLite Response Cache & Milestone 0 Wrap-Up
- Concept 1: Why Cache LLM Responses Locally?
- Concept 2: Designing a Safe Cache Key (The Subtle Traps!)
    -   1. provider_name and effective model
    -   2. system_instruction and messages ([(m.role, m.content), ...])
    -    3. temperature and max_output_tokens
    -    4. response_schema JSON schema (schema.model_json_schema()) + class name:
        Why? If you add or rename a field on a Pydantic response_schema tomorrow, the old cached JSON in SQLite would crash
        model_validate_json(). Including model_json_schema() in the hash automatically invalidates stale cache entries whenever you
        edit your schema!
    -    5. Determinism rule: If temperature > 0.0, skip the cache (or make cache_only_deterministic: bool = True the default), because
        when a caller asks for sampling (temperature=0.7), returning a frozen cached answer breaks randomness.

-  Concept 3: Composing Decorators (CachedLLMClient → RetryingLLMClient → GeminiAdapter)

  • CachedLLMClient wraps any LLMClient (typically RetryingLLMClient):
      • Cache Hit: Returns the stored LLMResponse immediately with cached=True and latency_ms=0.0 (never touches retry or
      network!).agy --conversation=006690fe-309c-494c-89a2-7b8e78ed1c08
      • Cache Miss: Calls await self._client.generate(request), saves it to SQLite, and returns it (cached=False).
  • One serialization gotcha: When you dump LLMResponse to JSON for SQLite and read it back via LLMResponse.
  model_validate_json(...), parsed comes back as a dict (or fails validation if parsed is typed BaseModel | None!).
      • Clean fix: Store response.model_copy(update={"parsed": None}).model_dump_json() in SQLite, and on cache hit, if request.
      response_schema is not None, re-hydrate parsed = request.response_schema.model_validate_json(resp.text)!


---

### Step 0.5 Answers & Key Takeaways

1. **Why include `response_schema.model_json_schema()` in the SHA-256 cache key instead of just the schema class name?**
   - If you keep the same class name (e.g., `AnswerSchema`) and later add, rename, or change the type of a field, hashing only `__name__` would produce a **false cache hit** and return old JSON from SQLite that fails `model_validate_json()`. Including `model_json_schema()` automatically invalidates stale entries whenever the schema definition changes.

2. **Why does `CachedLLMClient(RetryingLLMClient(GeminiAdapter(...)))` work better than `RetryingLLMClient(CachedLLMClient(GeminiAdapter(...)))`?**
   - Putting `CachedLLMClient` on the **outside** means cache hits return immediately in ~0 ms without touching `asyncio.Semaphore`, `asyncio.wait_for`, or retry loops.
   - Cache misses still pass through `RetryingLLMClient` for full timeout, backoff, and concurrency protection, and only *successful* responses are written to SQLite.
   - *(Bonus: if `CachedLLMClient` were inside `RetryingLLMClient` and a cached entry ever threw `LLMOutputValidationError`, the retry loop handles `retryable=False` either way, but checking the cache first avoids unnecessary semaphore contention on every hit.)*

### New `pytest` Patterns Learned in Steps 0.4–0.5
- **`httpx.MockTransport`:** Intercepts `httpx.AsyncClient` requests in memory so you can assert exact HTTP methods, URLs, headers, JSON payloads, status codes (`429`, `503`), and network errors (`httpx.ConnectError`) without a live server.
- **`tmp_path` fixture:** Built-in `pytest` fixture that creates an isolated temporary `Path` directory per test (used to test SQLite disk persistence cleanly without polluting the repo).
- **`@pytest.mark.parametrize`:** Runs one test function across multiple input variants (e.g., verifying that changing `system_instruction`, `messages`, or `response_schema` each trigger a cache miss).

### Milestone 0 Complete Stack (How Everything Connects)
```text
Caller / Workflow
   └─▶ CachedLLMClient(SQLiteResponseCache)       # 0ms / $0 on deterministic hits
          └─▶ RetryingLLMClient(RetryPolicy)      # Semaphore + Timeout + Full-Jitter Backoff
                 ├─▶ GeminiAdapter                # Cloud Gemini API (google-genai)
                 └─▶ OpenAICompatibleAdapter      # Local CPU Ollama / OpenAI / vLLM (httpx)
```




##  Step 1.3 — Grounded RAG Generator (src/veriops/workflows/rag_qa.py)
- Concept 1: Prompting With Numbered Evidence ([1], [2], ...)
    -  Instruct the LLM in system_instruction:
        - Answer strictly from the numbered evidence blocks—never use outside guesses.
        - Reference supporting blocks inline with [1], [2] and list those numbers in cited_indices.
        - If the evidence does not answer the question, set abstained = True.

- Concept 2: Code-Enforced Grounding & Two-Layer Abstention
    - 1. Pre-LLM Score Gate (min_score): If results is empty OR results[0].score < min_score (e.g., 0.20), abstain immediately in Python without calling the LLM ($0 cost, zero hallucination chance!).

    - 2. Post-LLM Citation Verifier:
        - Parse structured output with response_schema=RAGAnswerSchema (answer: str, cited_indices: list[int], abstained: bool).
        - Check that every index in cited_indices (and any [k] found by regex in answer) falls within 1 <= k <= len(results).
        - If the model claims abstained=False but returns no valid citations (or invents out-of-range citations), override to safe
        abstention (abstained=True, citations=[], "I don't know based on the available evidence.").


---

### Milestone 1 Concept Recap & Q&A Notes (`1.1`–`1.4`)

- **Step 1.1 (`ingestion/`):** Deterministic `doc_id` (`relative_to(root).as_posix()`) and `chunk_id` (`doc_id::chunk_idx`) ensure cross-platform eval reproducibility and prepare SHA-256 `content_hash` for Milestone 2 incremental sync. Copying `source_path` and `doc_type` onto every `Chunk.metadata` avoids extra document lookups during filtering and citation formatting.
- **Step 1.2 (`retrieval/`):**
  1. **Why guard against zero-norm vectors (`np.maximum(norms, 1e-12)`) in `l2_normalize`?** Dividing by zero creates `NaN` values, which silently corrupt similarity scores and FAISS/NumPy rankings.
  2. **Why `IndexFlatIP` / dot product on unit vectors = Cosine Similarity:** Since $\|\mathbf{a}\|_2 = \|\mathbf{b}\|_2 = 1$, $\mathbf{a} \cdot \mathbf{b} = \cos(\theta) \in [-1, 1]$ (higher = better), which is far cleaner for `min_score` abstention thresholds than L2 distance.
  3. **Portability lesson:** `VectorStore` and `Embedder` Protocols let us swap `NumpyVectorStore` + `GeminiEmbedder` in cleanly when Windows Smart App Control blocked native `.pyd` extensions in `faiss-cpu` and `scikit-learn`.
- **Step 1.3 (`workflows/rag_qa.py`):**
  1. **Why check `results[0].score < min_score` before calling the LLM?** Saves tokens/latency and prevents the model from hallucinating on irrelevant context.
  2. **Why verify both `parsed.cited_indices` and regex `[k]` tags in `parsed.answer`?** An LLM can put `[1]` in `cited_indices` while sneaking an unverified `[99]` into its prose—checking both closes that loophole.
- **Step 1.4 (`evals/run_evals.py` & `golden_v1.jsonl`):**
  1. **Why deduplicate `retrieved_doc_ids` in `Recall@K` and `MRR`?** If top-3 chunks are `[doc_A, doc_A, doc_B]`, `doc_A` should only count once for recall and shouldn't push `doc_B` from rank 2 to rank 3 in MRR.
  2. **Why track Abstention Accuracy vs. False Abstention Rate separately?** A broken bot that always says `"I don't know"` gets 100% on unanswerable queries while failing 100% of real user questions—splitting them catches both over-confidence and over-refusal.


---

### Step 2.1 — Incremental SHA-256 Sync (`ingestion/sync.py`)
- **Purge-First Ghost-Chunk Prevention:** Always call `vector_store.delete_by_doc_ids(deleted_ids | modified_ids)` *before* inserting new chunks so shrinking files never leave stale trailing chunks (`chunk_2`, `chunk_3`) behind.
- **Q&A Recap:**
  1. **Why inject `chunker` as an optional callable into `IncrementalSyncer.__init__`?** So Step 2.2's heading-aware contextual chunker plugs into the exact same syncer with zero changes to `sync.py` (and unit tests can inject deterministic splitters like `"|"` to control exact chunk counts).
  2. **Why delete old registry rows before embedding and upsert only *after* `vector_store.add(...)` succeeds?** Crash safety / idempotency: if embedding fails mid-run, keeping the new hash (or old hash of a now-purged doc) would trick the next sync into skipping the un-indexed file forever. Deleting the old row before embedding ensures the next sync treats it as new and retries cleanly.
- **Python Gotcha Caught in PR:** Always write `if not target_ids:` (truthiness) to check an empty `set`, never `target_ids is []` (identity check against a `list` literal—always `False`!).


## Step 2.2 — Contextual Chunking, BM25 & Reciprocal Rank Fusion (v2)

- Concept 1: Fixing "Orphan Chunks" With Contextual Headers