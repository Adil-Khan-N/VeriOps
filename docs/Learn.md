## Step 0.1 — Setup, Typed Configuration & Your First pytest

-  Concept 1: Why src/ layout + dev dependencies?
-  Concept 2: Fail-Fast Typed Config (config.py) + Secret Hygiene
    -  Rule #1 of AI/SDE security: Set up .gitignore before you ever create a .env file with an API key.
- Concept 3: pytest Crash Course (How It Works)
    -  Fixtures (like monkeypatch): If you put monkeypatch as a parameter in your test function (def test_something(monkeypatch):), pytest injects a helper that lets you safely set/delete environment variables (monkeypatch.setenv(...), monkeypatch.delenv(...)) only for that test, automatically restoring everything afterward!

