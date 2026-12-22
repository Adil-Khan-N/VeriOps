"""End-to-end VeriOps CLI connecting Milestones 0–5.

Pipeline per query:
  validate_user_input -> SlidingWindowRateLimiter -> redact_pii
    -> IntentRouter (via ModelRouter: local Ollama -> fast -> smart)
    -> TwoStageRetriever (Hybrid Dense+BM25 RRF -> LLMReranker [0, 1])
    -> wrap_untrusted_document (prompt-injection boundary)
    -> ModelRouter (local -> fast -> smart cascade) + verify_and_map_citations
    -> optional ChainOfVerification (--use-cove)
    -> scan_output_for_leaks_and_xss
    -> JSONLTraceRecorder (.veriops_traces.jsonl) + cost estimate

Run from inside `veriops/`:
    uv run python scripts/veriops_cli.py "How do we recover from ERR_REDIS_POOL_EXHAUSTED?"
    uv run python scripts/veriops_cli.py --use-cove --kb-dir sample_kb
"""

from __future__ import annotations

import argparse
import asyncio
import re
import sys
import uuid
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from veriops.adapters.base import LLMError, LLMMessage, LLMRequest, LLMResponse
from veriops.adapters.key_pool import RotatingGeminiClient
from veriops.adapters.openai_compat import OpenAICompatibleAdapter
from veriops.adapters.retry import RetryingLLMClient, RetryPolicy
from veriops.config import get_settings
from veriops.ingestion.chunker import contextual_chunk_documents
from veriops.ingestion.loaders import load_directory
from veriops.ingestion.sync import IncrementalSyncer, SQLiteDocumentRegistry
from veriops.observability.cache import CachedLLMClient, SQLiteResponseCache
from veriops.observability.cost import estimate_cost_usd
from veriops.observability.tracing import JSONLTraceRecorder
from veriops.retrieval.bm25 import BM25Index
from veriops.retrieval.embeddings import GeminiEmbedder
from veriops.retrieval.hybrid import HybridRetriever
from veriops.retrieval.reranker import LLMReranker, TwoStageRetriever
from veriops.retrieval.vector_store import NumpyVectorStore
from veriops.security.guardrails import (
    scan_output_for_leaks_and_xss,
    validate_user_input,
    wrap_untrusted_document,
)
from veriops.security.pii import redact_pii
from veriops.security.rate_limit import SlidingWindowRateLimiter
from veriops.security.verifier import ChainOfVerification
from veriops.workflows.model_router import ModelRouter
from veriops.workflows.rag_qa import (
    RAGAnswerSchema,
    RAGPipeline,
    verify_and_map_citations,
)
from veriops.workflows.router import IntentRouter

EMBEDDING_MODEL = "gemini-embedding-001"
EMBEDDING_DIMENSION = 768
INDEX_DIR = REPO_ROOT / ".veriops_cli_index"
REGISTRY_DB = REPO_ROOT / ".veriops_cli_registry.db"
TRACES_PATH = REPO_ROOT / ".veriops_traces.jsonl"


def build_or_sync_retriever(
    kb_dir: Path,
    embedder: GeminiEmbedder,
    reranker: LLMReranker,
) -> TwoStageRetriever:
    documents = load_directory(kb_dir)
    if not documents:
        raise ValueError(f"No supported documents found in {kb_dir}")

    if (INDEX_DIR / "meta.json").exists():
        vector_store = NumpyVectorStore.load(INDEX_DIR)
    else:
        vector_store = NumpyVectorStore(dimension=EMBEDDING_DIMENSION)

    registry = SQLiteDocumentRegistry(REGISTRY_DB)
    try:
        syncer = IncrementalSyncer(
            registry=registry,
            vector_store=vector_store,
            embedder=embedder,
            chunker=contextual_chunk_documents,
        )
        stats = syncer.sync(documents)
        if stats.added_docs or stats.modified_docs or stats.deleted_docs:
            vector_store.save(INDEX_DIR)
        print(
            f"KB sync: added={stats.added_docs}, modified={stats.modified_docs}, "
            f"deleted={stats.deleted_docs}, unchanged={stats.unchanged_docs} "
            f"(chunks={vector_store.size})"
        )
    finally:
        registry.close()

    bm25_index = BM25Index()
    bm25_index.build(vector_store._chunks)
    hybrid = HybridRetriever(
        embedder=embedder,
        vector_store=vector_store,
        bm25_index=bm25_index,
        candidate_k=20,
    )
    return TwoStageRetriever(
        hybrid_retriever=hybrid,
        reranker=reranker,
        candidate_k=20,
    )


def _explain_abstention(parsed: RAGAnswerSchema, num_results: int) -> str:
    """Summarize why verify_and_map_citations forced abstention."""
    inline_indices = [int(i) for i in re.findall(r"\[(\d+)\]", parsed.answer)]
    all_indices = list(parsed.cited_indices) + inline_indices
    invalid = sorted({i for i in all_indices if i < 1 or i > num_results})
    reasons: list[str] = []
    if parsed.abstained:
        reasons.append("model_set_abstained=True")
    if invalid:
        reasons.append(f"invalid_indices={invalid}")
    if not all_indices:
        reasons.append("no_citations_returned")
    return ", ".join(reasons) or "unknown"


async def handle_query(
    raw_query: str,
    user_id: str,
    limiter: SlidingWindowRateLimiter,
    intent_router: IntentRouter,
    retriever: TwoStageRetriever,
    model_router: ModelRouter,
    cove: ChainOfVerification | None,
    tracer: JSONLTraceRecorder,
    min_rerank_score: float,
    top_k: int,
    debug: bool = False,
) -> None:
    trace_id = str(uuid.uuid4())
    with tracer.span(
        name="veriops_request",
        trace_id=trace_id,
        prompt_version="v4",
        attributes={"user_id": user_id},
    ) as root_attrs:
        validated_query = validate_user_input(raw_query)
        if not limiter.allow(user_id):
            root_attrs["rate_limited"] = True
            print("\n[BLOCKED] Rate limit exceeded. Please wait before retrying.\n")
            return

        redacted_query, redactions = redact_pii(validated_query)
        root_attrs["redactions"] = redactions

        with tracer.span("route_intent", trace_id=trace_id) as attrs:
            try:
                decision = await intent_router.route(redacted_query)
                attrs["intent"] = decision.intent
                attrs["complexity"] = decision.complexity
            except LLMError as exc:
                attrs["fallback"] = type(exc).__name__
                decision = None

        intent = decision.intent if decision else "qa"
        complexity = decision.complexity if decision else "moderate"

        with tracer.span("retrieve_and_rerank", trace_id=trace_id) as attrs:
            results = await retriever.search(redacted_query, top_k=top_k)
            top_score = results[0].score if results else 0.0
            attrs["top_score"] = top_score
            attrs["chunk_ids"] = [r.chunk.chunk_id for r in results]

        if not results or top_score < min_rerank_score:
            root_attrs["abstained"] = True
            print("\n=== VeriOps Answer ===")
            print(RAGPipeline.ABSTENTION_MESSAGE)
            print(f"[abstained=True | reason=low_rerank_score ({top_score:.3f})]\n")
            return

        wrapped_evidence = "\n\n".join(
            f"[{i}] {wrap_untrusted_document(r.chunk.text, r.chunk.doc_id)}"
            for i, r in enumerate(results, start=1)
        )
        user_prompt = (
            "Answer the following question strictly using the untrusted evidence blocks.\n\n"
            f"QUESTION:\n{redacted_query}\n\n"
            f"EVIDENCE:\n{wrapped_evidence}\n"
        )
        request = LLMRequest(
            messages=[LLMMessage(role="user", content=user_prompt)],
            system_instruction=RAGPipeline.SYSTEM_INSTRUCTION,
            temperature=0.0,
            max_output_tokens=2048,
            response_schema=RAGAnswerSchema,
        )

        def _local_quality_check(response: LLMResponse) -> bool:
            """Escalate if the model returns invalid schema, misses citations, or abstains."""
            parsed_resp = response.parsed
            if not isinstance(parsed_resp, RAGAnswerSchema):
                return False
            forced_abstain, _ = verify_and_map_citations(parsed_resp, results)
            return not forced_abstain

        with tracer.span("generate_routed", trace_id=trace_id) as attrs:
            routing_result = await model_router.generate(
                request,
                task=intent,
                complexity=complexity,
                quality_check=_local_quality_check,
            )
            resp = routing_result.response
            cost_usd = estimate_cost_usd(resp.model, resp.usage)
            attrs.update(
                {
                    "selected_tier": routing_result.selected_tier,
                    "final_tier": routing_result.final_tier,
                    "escalated": routing_result.escalated,
                    "escalation_reasons": routing_result.escalation_reasons,
                    "model": resp.model,
                    "cached": resp.cached,
                    "tokens": resp.usage.total_tokens,
                    "cost_usd": cost_usd,
                }
            )

        parsed = resp.parsed
        if not isinstance(parsed, RAGAnswerSchema):
            print("\n=== VeriOps Answer ===")
            print(RAGPipeline.ABSTENTION_MESSAGE)
            print("[abstained=True | reason=invalid_schema]\n")
            return

        abstained, citations = verify_and_map_citations(parsed, results)
        if debug:
            print("\n[DEBUG] Raw model output:")
            print(parsed.model_dump_json(indent=2))
        if abstained:
            reason = _explain_abstention(parsed, len(results))
            root_attrs["abstained"] = True
            root_attrs["abstain_reason"] = reason
            root_attrs["model_abstained"] = parsed.abstained
            root_attrs["cited_indices"] = parsed.cited_indices
            root_attrs["answer_preview"] = parsed.answer[:240]
            print("\n=== VeriOps Answer ===")
            print(RAGPipeline.ABSTENTION_MESSAGE)
            print(
                f"[abstained=True | reason={reason} | tier={routing_result.final_tier} | "
                f"cached={resp.cached}]\n"
            )
            return

        answer_text = parsed.answer
        if cove is not None:
            with tracer.span("cove_verify", trace_id=trace_id) as attrs:
                verdict = await cove.verify(
                    query=redacted_query,
                    draft_answer=answer_text,
                    evidence_texts=[r.chunk.text for r in results],
                )
                attrs["passed"] = verdict.passed
                attrs["supported_ratio"] = verdict.supported_ratio
                if not verdict.passed:
                    print("\n=== VeriOps Answer ===")
                    print(RAGPipeline.ABSTENTION_MESSAGE)
                    print(
                        f"[abstained=True | reason=cove_failed | "
                        f"unsupported={len(verdict.unsupported_claims)}]\n"
                    )
                    return

        safe_answer, warnings = scan_output_for_leaks_and_xss(answer_text)
        root_attrs["abstained"] = False
        root_attrs["security_warnings"] = warnings

        print("\n=== VeriOps Answer ===")
        print(safe_answer)
        print(
            f"\n[intent={intent} | tier={routing_result.final_tier} "
            f"(escalated={routing_result.escalated}"
            + (
                f", reasons={routing_result.escalation_reasons}"
                if routing_result.escalation_reasons
                else ""
            )
            + f") | model={resp.model} | "
            f"cached={resp.cached} | tokens={resp.usage.total_tokens} | "
            f"cost=${cost_usd:.6f}]"
        )
        print("Citations:")
        for c in citations:
            print(f"  [{c.index}] {c.doc_id} ({c.chunk_id}) score={c.score:.3f}")
        if warnings:
            print(f"Security warnings: {warnings}")
        print(f"Trace logged: trace_id={trace_id} -> {TRACES_PATH.name}\n")


async def run(args: argparse.Namespace) -> int:
    settings = get_settings()
    api_keys = settings.get_gemini_api_keys()
    if not api_keys:
        print("Error: GEMINI_API_KEY is not set in veriops/.env.", file=sys.stderr)
        return 1

    cache = SQLiteResponseCache(settings.cache_db_path)
    local_adapter = OpenAICompatibleAdapter(
        base_url=settings.local_base_url,
        model=settings.local_model,
        provider_name="ollama",
        timeout=settings.request_timeout_s,
    )
    try:
        policy = RetryPolicy(
            max_retries=settings.max_retries,
            base_delay_s=0.5,
            timeout_s=settings.request_timeout_s,
        )
        local_client = RetryingLLMClient(
            client=local_adapter,
            policy=RetryPolicy(max_retries=0, timeout_s=min(settings.request_timeout_s, 15.0)),
            max_concurrency=1,
        )
        fast_client = CachedLLMClient(
            client=RetryingLLMClient(
                client=RotatingGeminiClient(
                    api_keys=api_keys, default_model=settings.fast_model
                ),
                policy=policy,
                max_concurrency=settings.max_concurrency,
            ),
            cache=cache,
            default_model=settings.fast_model,
        )
        smart_client = CachedLLMClient(
            client=RetryingLLMClient(
                client=RotatingGeminiClient(
                    api_keys=api_keys, default_model=settings.smart_model
                ),
                policy=policy,
                max_concurrency=settings.max_concurrency,
            ),
            cache=cache,
            default_model=settings.smart_model,
        )

        model_router = ModelRouter(
            clients={
                "local": local_client,
                "fast": fast_client,
                "smart": smart_client,
            }
        )
        embedder = GeminiEmbedder(
            model_name=EMBEDDING_MODEL,
            dimension=EMBEDDING_DIMENSION,
            api_keys=api_keys,
        )
        reranker = LLMReranker(llm_client=fast_client, max_output_tokens=2048)
        retriever = build_or_sync_retriever(
            kb_dir=Path(args.kb_dir),
            embedder=embedder,
            reranker=reranker,
        )
        intent_router = IntentRouter(llm_client=fast_client)
        cove = ChainOfVerification(llm_client=fast_client) if args.use_cove else None
        limiter = SlidingWindowRateLimiter(max_requests=20, window_s=60.0)
        tracer = JSONLTraceRecorder(TRACES_PATH)

        if args.query:
            await handle_query(
                " ".join(args.query),
                args.user_id,
                limiter,
                intent_router,
                retriever,
                model_router,
                cove,
                tracer,
                args.min_score,
                args.top_k,
                debug=args.debug,
            )
            return 0

        print("VeriOps v4 End-to-End CLI (type 'exit' or 'quit' to stop)")
        print(f"Local model: {settings.local_model} | Fast: {settings.fast_model} | Smart: {settings.smart_model}\n")
        while True:
            query = input("VeriOps> ").strip()
            if query.lower() in {"exit", "quit", "q"}:
                break
            if not query:
                continue
            await handle_query(
                query,
                args.user_id,
                limiter,
                intent_router,
                retriever,
                model_router,
                cove,
                tracer,
                args.min_score,
                args.top_k,
                debug=args.debug,
            )
        return 0
    finally:
        await local_adapter.close()
        cache.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="VeriOps v4 End-to-End Copilot CLI.")
    parser.add_argument("query", nargs="*", help="Optional single query to execute.")
    parser.add_argument("--kb-dir", default=str(REPO_ROOT / "sample_kb"))
    parser.add_argument("--user-id", default="local-user")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--min-score", type=float, default=0.35)
    parser.add_argument("--use-cove", action="store_true", help="Enable Chain-of-Verification.")
    parser.add_argument("--debug", action="store_true", help="Print raw structured model output.")
    return parser.parse_args()


def main() -> None:
    raise SystemExit(asyncio.run(run(parse_args())))


if __name__ == "__main__":
    main()
