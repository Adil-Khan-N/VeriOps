"""Interactive live RAG Q&A CLI against sample_kb/ using the Gemini API.

Run from inside `veriops/`:
    uv run python scripts/ask_rag.py
    uv run python scripts/ask_rag.py "How do we recover from ERR_REDIS_POOL_EXHAUSTED?"
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

from veriops.adapters.key_pool import RotatingGeminiClient
from veriops.adapters.retry import RetryingLLMClient, RetryPolicy
from veriops.config import get_settings
from veriops.ingestion.chunker import chunk_documents
from veriops.ingestion.loaders import load_directory
from veriops.observability.cache import CachedLLMClient, SQLiteResponseCache
from veriops.retrieval.embeddings import GeminiEmbedder
from veriops.retrieval.vector_store import NumpyVectorStore
from veriops.workflows.rag_qa import RAGPipeline

REPO_ROOT = Path(__file__).resolve().parents[1]
KB_DIR = REPO_ROOT / "sample_kb"


def build_vector_store(
    embedder: GeminiEmbedder,
    chunk_size: int = 800,
    overlap: int = 150,
) -> NumpyVectorStore:
    documents = load_directory(KB_DIR)
    chunks = chunk_documents(documents, chunk_size=chunk_size, overlap=overlap)
    embeddings = embedder.embed_texts([chunk.text for chunk in chunks])

    store = NumpyVectorStore(dimension=embedder.dimension)
    store.add(chunks, embeddings)
    return store


def print_response(response) -> None:
    print("\n=== VeriOps Answer ===")
    print(response.answer)
    print(
        f"\n[abstained={response.abstained} | cached={response.cached} | "
        f"latency={response.latency_ms:.1f}ms | tokens={response.usage.total_tokens}]"
    )
    if response.citations:
        print("\nCitations:")
        for c in response.citations:
            print(
                f"  [{c.index}] {c.doc_id} ({c.chunk_id}) "
                f"score={c.score:.3f}"
            )
    if response.retrieved_chunks:
        top = response.retrieved_chunks[0]
        print(f"Top retrieved chunk: {top.chunk.chunk_id} (score={top.score:.3f})")
    print()


async def run_cli(initial_query: str | None = None) -> int:
    settings = get_settings()
    api_keys = settings.get_gemini_api_keys()
    if not api_keys:
        print(
            "Error: GEMINI_API_KEY is not set in veriops/.env.",
            file=sys.stderr,
        )
        return 1

    embedder = GeminiEmbedder(api_keys=api_keys)

    print(f"Indexing {KB_DIR} with {embedder.model_name} ({len(api_keys)} key(s))...")
    vector_store = build_vector_store(embedder)
    print(f"Indexed {vector_store.size} chunks.\n")

    cache = SQLiteResponseCache(settings.cache_db_path)
    try:
        gemini = RotatingGeminiClient(api_keys=api_keys, default_model=settings.fast_model)
        retrying = RetryingLLMClient(
            client=gemini,
            policy=RetryPolicy(
                max_retries=settings.max_retries,
                base_delay_s=0.5,
                timeout_s=settings.request_timeout_s,
            ),
            max_concurrency=settings.max_concurrency,
        )
        cached_llm = CachedLLMClient(
            client=retrying,
            cache=cache,
            default_model=settings.fast_model,
        )
        pipeline = RAGPipeline(
            embedder=embedder,
            vector_store=vector_store,
            llm_client=cached_llm,
            top_k=5,
            min_score=0.20,
        )

        if initial_query:
            response = await pipeline.ask(initial_query)
            print_response(response)
            return 0

        print("Interactive VeriOps RAG CLI (type 'exit' or 'quit' to stop)")
        while True:
            query = input("Ask VeriOps> ").strip()
            if query.lower() in {"exit", "quit", "q"}:
                break
            if not query:
                continue
            response = await pipeline.ask(query)
            print_response(response)
        return 0
    finally:
        cache.close()


def main() -> None:
    initial_query = " ".join(sys.argv[1:]).strip() or None
    raise SystemExit(asyncio.run(run_cli(initial_query)))


if __name__ == "__main__":
    main()
