# 0.2 
 
 Notice two deliberate design choices in our normalized request:

  1. system_instruction: str | None = None is kept separate from messages:
      - Security: Keeps trusted developer/system rules structurally separated from untrusted user/document input.
      - Cost: Matches Gemini's & OpenAI's prefix caching behavior (static system prompt first, dynamic conversation history
      second).
  2. temperature: float = 0.0 by default:
      - For an evidence-first engineering copilot and reproducible evals, deterministic output (0.0) should be the default, not
      creative randomness (0.7–1.0).

          
# 0.3
- Critical concurrency rule: Never hold a semaphore while sleeping
- If you want to change your retry algorithm, you must update both adapters.
    - Instead, we can use the Decorator Design Pattern.
- We will write RetryingLLMClient that wraps any LLMClient