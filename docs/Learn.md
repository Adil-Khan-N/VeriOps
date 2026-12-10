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

