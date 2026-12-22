# Threat Model — VeriOps (OWASP Top 10 for LLM Applications)

> **Scope:** Covers VeriOps's RAG pipeline, `FastMCP` repository tools, isolated Docker sandbox, HITL action executor, LLM adapters, and observability logs.  
> **Guiding Principle:** Never rely on prompt rules alone—enforce every security boundary in Python code.

---

## Trust Boundaries

```text
[Untrusted User Input]
   │  (validate_user_input, SlidingWindowRateLimiter, redact_pii)
   ▼
[Backend-Controlled Orchestrator] ──(user_id & repo_root bound here; never LLM-chosen)
   ├─▶ [Untrusted Repo / Runbook Docs] ──(wrap_untrusted_document, resolve_safe_path)
   ├─▶ [External LLM API (Gemini)]     ──(system_instruction isolated from messages; redacted)
   ├─▶ [Docker Sandbox]                ──(--network=none, --read-only, --cap-drop=ALL)
   ├─▶ [HITL Gate + Audit Log]         ──(explicit approval, allow-list, idempotency_key)
   └─▶ [Output Scan]                   ──(scan_output_for_leaks_and_xss)
         ▼
[User / UI / Logs]
```

---

## OWASP LLM Top 10 Mapping

| ID | Risk | Threat in VeriOps | Implemented Mitigation | Remaining Gap / Next Hardening |
| :--- | :--- | :--- | :--- | :--- |
| **LLM01** | **Prompt Injection** *(Direct & Indirect)* | Malicious instructions hidden inside a README, incident log, or issue trying to override rules or spoof `</untrusted_document>`. | `system_instruction` structurally separated from `messages` (`ADR-002`); `wrap_untrusted_document()` escapes `<untrusted_document` / `</untrusted_document>` tags and `html.escape`s `doc_id`. | Add indirect-injection red-team evals wired into CI (Phase 4) and wrap evidence inside `RAGPipeline` explicitly with `wrap_untrusted_document`. |
| **LLM02** | **Sensitive Information Disclosure** | API keys, bearer tokens, emails, or `.env` files leaked to external LLMs, responses, or `traces.jsonl` / `audit.jsonl`. | `SecretStr` in `config.py`; `BLOCKED_FILENAMES` (`.env*`) in `repo_tools.py`; `redact_pii()` masks emails, phones, keys, bearer tokens; `scan_output_for_leaks_and_xss()` scrubs outputs. | Wire `redact_pii()` directly into `JSONLTraceRecorder` and outbound `LLMRequest` middleware. |
| **LLM03** | **Supply Chain Vulnerabilities** | Tampered/unsigned third-party packages or compromised model weights. | Pinned `uv.lock`; Windows Smart App Control naturally blocked unsigned `.pyd` extensions (`faiss-cpu`, `sklearn`); no `pickle` anywhere (uses JSON/JSONL + `.npy`). | Add automated dependency vulnerability scanning (`pip-audit` / Dependabot) in Phase 4 CI. |
| **LLM04** | **Data & Model Poisoning** | Stale/deleted docs ("ghost chunks") or poisoned content skewing retrieval. | `IncrementalSyncer` purges deleted/modified chunks *before* re-indexing; SHA-256 `content_hash` tracking; deterministic `doc_id`s. | Track document provenance (`owner`, `allowed_roles`) and review gates before indexing untrusted external PRs. |
| **LLM05** | **Improper Output Handling** | Model returns `<script>`, `javascript:` links, or inline `onerror=`/`onload=` handlers causing XSS in UI/Markdown renderers. | `scan_output_for_leaks_and_xss()` neutralizes script blocks, `javascript:` schemes, and inline event handlers; strict Pydantic `response_schema` validation. | Add `vbscript:` / `data:text/html` checks and strict CSP headers if/when serving a web frontend. |
| **LLM06** | **Excessive Agency** | LLM autonomously deletes files, reads outside the repo, executes arbitrary host commands, or double-creates tickets. | Read-only MCP tools; backend-bound `repo_root` (`resolve_safe_path` blocks traversal & `.env*`); `shell=False` everywhere; hardened `DockerSandbox` (`--network=none`, `--read-only`, `--cap-drop=ALL`, `--pids-limit=64`); `VeriOpsStateMachine` fail-closed `hitl_gate`; `HITLActionExecutor` allow-list + `idempotency_key` + `audit.jsonl`. | Persist `executed_keys` in SQLite (currently in-memory set) so idempotency survives process restarts. |
| **LLM07** | **System Prompt Leakage** | Adversarial prompt tries to extract internal instructions or credentials. | Secrets never live inside `system_instruction`; `SecretStr` + output secret scanning; no credentials passed to `DockerSandbox`. | Add explicit red-team probes verifying system prompt secrets never leak in outputs. |
| **LLM08** | **Vector & Embedding Weaknesses** | Cross-tenant leakage or off-topic queries bypassing retrieval thresholds. | Metadata filtering (`doc_type`) in `HybridRetriever` / `BM25Index`; `calibrate_abstention_threshold` balanced-accuracy tuner; `LLMReranker` `[0, 1]` relevance scoring. | Enforce mandatory backend-bound `allowed_roles` / tenant filter before multi-user deployment. |
| **LLM09** | **Misinformation (Hallucination)** | Fabricated commands, wrong port numbers, or fake `[9]` citations. | `temperature=0.0` default; pre-LLM score gate; `verify_and_map_citations()` checks both `cited_indices` and inline `[k]` tags; `ChainOfVerification` atomic claim verification (fails closed). | Wire `ChainOfVerification` optionally into high-stakes `"investigate"` / `"action"` flows and track faithfulness in CI. |
| **LLM10** | **Unbounded Consumption (DoS / Cost Bomb)** | Length-bomb prompts, infinite agent loops, or API-quota exhaustion. | `validate_user_input(max_chars=4000)`; `SlidingWindowRateLimiter` (per-user); `BudgetLimits` (`max_steps`, `max_tokens`, `timeout_s`); `asyncio.Semaphore` concurrency cap; `APIKeyPool` cooldowns; `SQLiteResponseCache`; `DockerSandbox` memory/CPU/PID/timeout caps; stdout truncation. | Add per-user daily USD spend caps tied to `cost.py`. |

---

## Red-Team Verification Plan (`tests/test_security_redteam.py`)
Every high-risk row above must have deterministic, offline `pytest` coverage verifying:
1. Indirect prompt-injection tag breakout (`</untrusted_document>` / mixed case / attribute quotes in `doc_id`).
2. Path traversal (`../../.env`, absolute Windows/POSIX paths, `.env.local`, `.env.prod`).
3. Length bombs (`100_000` chars) & empty queries rejected.
4. Secret exfiltration (`AIza...`, `sk-...`, `ghp_...`, `AKIA...`, `Bearer ...`) & XSS (`<script>`, `javascript:`, `onerror=`) scrubbed on output.
5. Excessive agency: `hitl_gate` blocks unapproved actions, `HITLActionExecutor` blocks unknown tools & duplicate `idempotency_key`, `DockerSandbox` enforces `--network=none` + `--cap-drop=ALL` + `--read-only`.
6. Abuse/tenant isolation: `SlidingWindowRateLimiter` isolates users cleanly and blocks burst floods.
7. Hallucination/citation spoof: `verify_and_map_citations` rejects inline `[99]` even when `cited_indices=[1]`.
