"""Benchmark VeriOps v2, v3, and v4 against the saved v1 baseline.

Reuses golden_v1.jsonl and CaseEvalResult scoring from evals/run_evals.py so every
generated JSON file is compatible with evals/ci_gate.py.

Versions:
    v2: Contextual chunks + Hybrid (Dense + BM25 via RRF) + fast Gemini model
    v3: v2 + Two-Stage LLMReranker (calibrated [0, 1] pre-LLM abstention gate)
    v4: v3 + untrusted-doc wrapping + quality-gated ModelRouter (local Ollama -> fast -> smart)

Run from inside `veriops/`:
    uv run python evals/run_benchmark.py
    uv run python evals/run_benchmark.py --versions v2 v3
    uv run python evals/run_benchmark.py --versions v4
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Literal

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evals.run_evals import (
    CACHE_DB,
    EMBEDDING_DIMENSION,
    EMBEDDING_MODEL,
    GOLDEN_DATASET,
    KB_DIR,
    RESULTS_DIR,
    RESULTS_MD,
    TOP_K,
    CaseEvalResult,
    GoldenCase,
    compute_keyword_hit_rate,
    compute_recall_at_k,
    compute_reciprocal_rank,
    format_eval_report,
    format_percentage,
    load_golden_dataset,
    summarize_eval_results,
)
from veriops.adapters.base import (
    LLMClient,
    LLMError,
    LLMMessage,
    LLMRequest,
    LLMResponse,
)
from veriops.adapters.key_pool import RotatingGeminiClient
from veriops.adapters.openai_compat import OpenAICompatibleAdapter
from veriops.adapters.retry import RetryingLLMClient, RetryPolicy
from veriops.config import get_settings
from veriops.ingestion.chunker import contextual_chunk_documents
from veriops.ingestion.loaders import load_directory
from veriops.observability.cache import CachedLLMClient, SQLiteResponseCache
from veriops.retrieval.bm25 import BM25Index
from veriops.retrieval.embeddings import GeminiEmbedder
from veriops.retrieval.hybrid import HybridRetriever
from veriops.retrieval.reranker import LLMReranker, TwoStageRetriever
from veriops.retrieval.vector_store import NumpyVectorStore
from veriops.security.guardrails import wrap_untrusted_document
from veriops.workflows.model_router import ModelRouter
from veriops.workflows.rag_qa import (
    RAGAnswerSchema,
    RAGPipeline,
    format_evidence_context,
    verify_and_map_citations,
)

VersionName = Literal["v2", "v3", "v4"]
BENCH_INDEX_DIR = REPO_ROOT / ".veriops_bench_index"
BENCH_CACHE_DB = CACHE_DB

VERSION_DESCRIPTIONS: dict[str, str] = {
    "v1": "Fixed chunks + Dense (`smart_model`, `min_score=0.20`)",
    "v2": "Contextual chunks + Hybrid BM25/Dense RRF (`fast_model`)",
    "v3": "v2 + `LLMReranker` (`min_score=0.35` pre-LLM gate)",
    "v4": "v3 + `<untrusted_document>` + quality-gated `ModelRouter` (local → fast → smart)",
}


def load_or_build_contextual_index(
    kb_dir: Path,
    embedder: GeminiEmbedder,
) -> tuple[NumpyVectorStore, BM25Index]:
    """Load or build contextual-chunk dense + BM25 indexes for v2–v4."""
    documents = load_directory(kb_dir)
    if not documents:
        raise ValueError(f"No supported documents found in {kb_dir}")

    meta_path = BENCH_INDEX_DIR / "meta.json"
    if meta_path.exists():
        vector_store = NumpyVectorStore.load(BENCH_INDEX_DIR)
        print(f"Loaded contextual index from {BENCH_INDEX_DIR.name} (chunks={vector_store.size})")
    else:
        chunks = contextual_chunk_documents(documents)
        print(f"Embedding {len(chunks)} contextual chunks for v2–v4 benchmark...")
        vectors = embedder.embed_texts([chunk.text for chunk in chunks])
        vector_store = NumpyVectorStore(dimension=EMBEDDING_DIMENSION)
        vector_store.add(chunks, vectors)
        BENCH_INDEX_DIR.mkdir(parents=True, exist_ok=True)
        vector_store.save(BENCH_INDEX_DIR)
        bench_meta_path = BENCH_INDEX_DIR / "bench_meta.json"
        bench_meta_path.write_text(
            json.dumps(
                {
                    "dimension": EMBEDDING_DIMENSION,
                    "num_documents": len(documents),
                    "num_chunks": len(chunks),
                    "chunking": "contextual",
                    "embedding_model": EMBEDDING_MODEL,
                    "created_at": datetime.now().isoformat(),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"Saved contextual index to {BENCH_INDEX_DIR.name}")

    bm25_index = BM25Index()
    bm25_index.build(vector_store._chunks)
    return vector_store, bm25_index


def _score_case(
    case: GoldenCase,
    answer: str,
    abstained: bool,
    citations: list,
    results: list,
    latency_ms: float,
    total_tokens: int,
) -> CaseEvalResult:
    """Compute CaseEvalResult identically to evals/run_evals.py."""
    retrieved_doc_ids = [item.chunk.doc_id for item in results]
    chunk_doc_map = {item.chunk.chunk_id: item.chunk.doc_id for item in results}

    if case.should_abstain:
        recall = None
        reciprocal_rank = None
    else:
        recall = compute_recall_at_k(retrieved_doc_ids, case.expected_doc_ids, k=TOP_K)
        reciprocal_rank = compute_reciprocal_rank(
            retrieved_doc_ids, case.expected_doc_ids, k=TOP_K
        )

    keyword_hit_rate = (
        compute_keyword_hit_rate(answer, case.expected_keywords)
        if case.expected_keywords
        else None
    )

    if abstained:
        citation_valid = not citations
    else:
        citation_valid = bool(citations) and all(
            c.chunk_id in chunk_doc_map and chunk_doc_map[c.chunk_id] == c.doc_id
            for c in citations
        )

    return CaseEvalResult(
        case_id=case.case_id,
        category=case.category,
        should_abstain=case.should_abstain,
        abstained=abstained,
        recall_at_k=recall,
        reciprocal_rank=reciprocal_rank,
        keyword_hit_rate=keyword_hit_rate,
        citation_valid=citation_valid,
        latency_ms=latency_ms,
        total_tokens=total_tokens,
    )


async def evaluate_version_case(
    version: VersionName,
    case: GoldenCase,
    hybrid: HybridRetriever,
    two_stage: TwoStageRetriever,
    fast_client: LLMClient,
    model_router: ModelRouter,
    min_rerank_score: float,
    top_k: int,
    stats: dict[str, int],
) -> CaseEvalResult:
    """Evaluate one golden case on the selected pipeline version."""
    start = time.perf_counter()

    if version == "v2":
        results = await asyncio.to_thread(hybrid.search, case.query, top_k=top_k)
        # RRF scores sit around [0.016, 0.033], so do not apply a cosine threshold.
        apply_score_gate = False
    else:
        results = await two_stage.search(case.query, top_k=top_k)
        apply_score_gate = True

    if not results or (apply_score_gate and results[0].score < min_rerank_score):
        stats["pre_llm_abstentions"] += 1
        return _score_case(
            case=case,
            answer=RAGPipeline.ABSTENTION_MESSAGE,
            abstained=True,
            citations=[],
            results=results,
            latency_ms=(time.perf_counter() - start) * 1000.0,
            total_tokens=0,
        )

    if version == "v4":
        evidence = "\n\n".join(
            f"[{i}] {wrap_untrusted_document(r.chunk.text, r.chunk.doc_id)}"
            for i, r in enumerate(results, start=1)
        )
        user_prompt = (
            "Answer the following question strictly using the untrusted evidence blocks.\n\n"
            f"QUESTION:\n{case.query}\n\n"
            f"EVIDENCE:\n{evidence}\n"
        )
    else:
        evidence = format_evidence_context(results)
        user_prompt = (
            "Answer the following question using the evidence below.\n\n"
            f"QUESTION:\n{case.query}\n\n"
            f"EVIDENCE:\n{evidence}\n"
        )

    request = LLMRequest(
        messages=[LLMMessage(role="user", content=user_prompt)],
        system_instruction=RAGPipeline.SYSTEM_INSTRUCTION,
        temperature=0.0,
        max_output_tokens=2048,
        response_schema=RAGAnswerSchema,
    )

    try:
        if version == "v4":

            def _quality_check(resp: LLMResponse) -> bool:
                parsed_resp = resp.parsed
                if not isinstance(parsed_resp, RAGAnswerSchema):
                    return False
                forced_abstain, _ = verify_and_map_citations(parsed_resp, results)
                return not forced_abstain

            routing_result = await model_router.generate(
                request,
                task="qa",
                complexity="simple",
                quality_check=_quality_check,
            )
            response = routing_result.response
            if routing_result.final_tier == "local":
                stats["local_final"] += 1
            if routing_result.escalated:
                stats["escalated"] += 1
        else:
            response = await fast_client.generate(request)
    except LLMError as exc:
        print(f"[WARN] [{version}] {case.case_id} LLM failed: {exc}")
        return CaseEvalResult(
            case_id=case.case_id,
            category=case.category,
            should_abstain=case.should_abstain,
            abstained=True,
            recall_at_k=0.0 if not case.should_abstain else None,
            reciprocal_rank=0.0 if not case.should_abstain else None,
            keyword_hit_rate=0.0 if case.expected_keywords else None,
            citation_valid=False,
            latency_ms=(time.perf_counter() - start) * 1000.0,
            total_tokens=0,
        )

    parsed = response.parsed
    if not isinstance(parsed, RAGAnswerSchema):
        abstained, citations, answer = True, [], RAGPipeline.ABSTENTION_MESSAGE
    else:
        abstained, citations = verify_and_map_citations(parsed, results)
        answer = RAGPipeline.ABSTENTION_MESSAGE if abstained else parsed.answer

    return _score_case(
        case=case,
        answer=answer,
        abstained=abstained,
        citations=citations,
        results=results,
        latency_ms=(time.perf_counter() - start) * 1000.0,
        total_tokens=response.usage.total_tokens if response.usage else 0,
    )


def format_comparison_table(version_results: dict[str, list[CaseEvalResult]]) -> str:
    """Build a side-by-side Markdown comparison table across versions."""
    lines = [
        "## Version Comparison Scoreboard (`golden_v1.jsonl`)",
        "",
        "| Version | Pipeline | Recall@5 | MRR | Keyword Hit | Abstention Acc | False Abstain | Citation Valid | Avg Latency | Total Tokens |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for version in ("v1", "v2", "v3", "v4"):
        if version not in version_results:
            continue
        summary = summarize_eval_results(version_results[version])
        desc = VERSION_DESCRIPTIONS[version]
        lines.append(
            f"| **`{version}`** | {desc} "
            f"| {format_percentage(summary.recall_at_k)} "
            f"| {summary.mrr:.4f} "
            f"| {format_percentage(summary.avg_keyword_hit_rate)} "
            f"| {format_percentage(summary.abstention_accuracy)} "
            f"| {format_percentage(summary.false_abstention_rate)} "
            f"| {format_percentage(summary.citation_validity_rate)} "
            f"| {summary.avg_latency_ms:.0f} ms "
            f"| {summary.total_tokens} |"
        )
    return "\n".join(lines)


def _load_existing_results(path: Path) -> list[CaseEvalResult] | None:
    if not path.exists():
        return None
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [CaseEvalResult.model_validate(item) for item in raw]


async def run(args: argparse.Namespace) -> int:
    settings = get_settings()
    api_keys = settings.get_gemini_api_keys()
    if not api_keys:
        print("Error: GEMINI_API_KEY is not set in veriops/.env.", file=sys.stderr)
        return 1

    cases = load_golden_dataset(GOLDEN_DATASET)
    embedder = GeminiEmbedder(
        model_name=EMBEDDING_MODEL,
        dimension=EMBEDDING_DIMENSION,
        api_keys=api_keys,
    )
    vector_store, bm25_index = load_or_build_contextual_index(KB_DIR, embedder)

    cache = SQLiteResponseCache(BENCH_CACHE_DB)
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
            max_delay_s=10.0,
            timeout_s=settings.request_timeout_s,
        )
        local_client = RetryingLLMClient(
            client=local_adapter,
            policy=RetryPolicy(
                max_retries=0,
                timeout_s=min(settings.request_timeout_s, 15.0),
            ),
            max_concurrency=1,
        )
        fast_client = CachedLLMClient(
            client=RetryingLLMClient(
                client=RotatingGeminiClient(
                    api_keys=api_keys,
                    default_model=settings.fast_model,
                ),
                policy=policy,
                max_concurrency=settings.max_concurrency,
            ),
            cache=cache,
            default_model=settings.fast_model,
            cache_only_deterministic=True,
        )
        smart_client = CachedLLMClient(
            client=RetryingLLMClient(
                client=RotatingGeminiClient(
                    api_keys=api_keys,
                    default_model=settings.smart_model,
                ),
                policy=policy,
                max_concurrency=settings.max_concurrency,
            ),
            cache=cache,
            default_model=settings.smart_model,
            cache_only_deterministic=True,
        )
        model_router = ModelRouter(
            clients={
                "local": local_client,
                "fast": fast_client,
                "smart": smart_client,
            }
        )
        hybrid = HybridRetriever(
            embedder=embedder,
            vector_store=vector_store,
            bm25_index=bm25_index,
            candidate_k=args.candidate_k,
        )
        reranker = LLMReranker(llm_client=fast_client, max_output_tokens=2048)
        two_stage = TwoStageRetriever(
            hybrid_retriever=hybrid,
            reranker=reranker,
            candidate_k=args.candidate_k,
        )

        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        reports: list[str] = []

        for version in args.versions:
            stats = {"pre_llm_abstentions": 0, "local_final": 0, "escalated": 0}
            print(f"\n=== Benchmarking {version}: {VERSION_DESCRIPTIONS[version]} ===")
            sem = asyncio.Semaphore(1 if version == "v4" else settings.max_concurrency)

            async def _eval_one(
                case: GoldenCase,
                _ver: VersionName = version,
                _sem: asyncio.Semaphore = sem,
                _stats: dict[str, int] = stats,
            ) -> CaseEvalResult:
                async with _sem:
                    print(f"  [{_ver}] {case.case_id}...")
                    return await evaluate_version_case(
                        version=_ver,
                        case=case,
                        hybrid=hybrid,
                        two_stage=two_stage,
                        fast_client=fast_client,
                        model_router=model_router,
                        min_rerank_score=args.min_rerank_score,
                        top_k=args.top_k,
                        stats=_stats,
                    )

            results = await asyncio.gather(*(_eval_one(case) for case in cases))
            out_path = RESULTS_DIR / f"{version}_results.json"
            out_path.write_text(
                json.dumps([r.model_dump() for r in results], indent=2),
                encoding="utf-8",
            )
            report = format_eval_report(results).replace(
                "# VeriOps Evaluation Results",
                f"# VeriOps Evaluation Results (`{version}`)",
            )
            if version in ("v3", "v4"):
                report += (
                    f"\n\n*Routing/Gating stats:* pre_llm_abstentions={stats['pre_llm_abstentions']}"
                    + (
                        f", local_final={stats['local_final']}, escalated={stats['escalated']}"
                        if version == "v4"
                        else ""
                    )
                )
            print("\n" + report)
            print(f"Saved -> {out_path}")
            reports.append(report)

        all_versions: dict[str, list[CaseEvalResult]] = {}
        for ver in ("v1", "v2", "v3", "v4"):
            loaded = _load_existing_results(RESULTS_DIR / f"{ver}_results.json")
            if loaded is not None:
                all_versions[ver] = loaded

        scoreboard = format_comparison_table(all_versions)
        print("\n" + scoreboard + "\n")

        with RESULTS_MD.open("a", encoding="utf-8") as file:
            for report in reports:
                file.write("\n\n---\n\n" + report + "\n")
            file.write("\n\n---\n\n" + scoreboard + "\n")
        return 0
    finally:
        await local_adapter.close()
        cache.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark VeriOps v2, v3, and v4 against v1 baseline."
    )
    parser.add_argument(
        "--versions",
        nargs="+",
        choices=["v2", "v3", "v4"],
        default=["v2", "v3", "v4"],
    )
    parser.add_argument("--top-k", type=int, default=TOP_K)
    parser.add_argument("--candidate-k", type=int, default=20)
    parser.add_argument("--min-rerank-score", type=float, default=0.35)
    return parser.parse_args()


def main() -> None:
    raise SystemExit(asyncio.run(run(parse_args())))


if __name__ == "__main__":
    main()
