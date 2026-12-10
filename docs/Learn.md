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