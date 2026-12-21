
import numpy as np
import pytest

from veriops.ingestion.chunker import contextual_chunk_document
from veriops.ingestion.models import Chunk, Document
from veriops.retrieval.bm25 import BM25Index, tokenize_code_aware
from veriops.retrieval.hybrid import (
    HybridRetriever,
    reciprocal_rank_fusion,
)
from veriops.retrieval.vector_store import NumpyVectorStore, SearchResult

# ---------------------------------------------------------
# Fixtures
# ---------------------------------------------------------

class FakeEmbedder:
    """Deterministic embedder for retrieval tests."""

    @property
    def dimension(self) -> int:
        return 3

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        vectors = []

        for text in texts:
            text = text.lower()

            if "err_redis_pool_exhausted" in text:
                vectors.append([1.0, 0.0, 0.0])
            elif "redis" in text:
                vectors.append([0.8, 0.6, 0.0])
            elif "postgres" in text:
                vectors.append([0.0, 1.0, 0.0])
            else:
                vectors.append([0.0, 0.0, 1.0])

        return np.array(vectors, dtype=np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        return self.embed_texts([query])[0]


def make_chunk(
    chunk_id: str,
    text: str,
    doc_type: str = "markdown",
) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        doc_id=f"doc-{chunk_id}",
        chunk_index=0,
        text=text,
        start_char=0,
        end_char=len(text),
        metadata={"doc_type": doc_type},
    )


# ---------------------------------------------------------
# 1. Contextual Markdown chunking
# ---------------------------------------------------------

def test_contextual_chunk_document_markdown_sections():
    document = Document(
        doc_id="redis-guide",
        source_path="docs/redis.md",
        title="Redis Guide",
        content=(
            "# Redis Pool\n"
            "Redis connection pool manages database connections.\n\n"
            "# Error Handling\n"
            "ERR_REDIS_POOL_EXHAUSTED occurs when connections are "
            "unavailable.\n\n"
            "# Recovery\n"
            "Retry connections using exponential backoff."
        ),
        doc_type="markdown",
        content_hash="redis-hash",
        metadata={},
    )

    chunks = contextual_chunk_document(
        document,
        chunk_size=1000,
        overlap=0,
    )

    assert len(chunks) == 3

    expected_sections = [
        "Redis Pool",
        "Error Handling",
        "Recovery",
    ]

    for chunk, section in zip(chunks, expected_sections):
        assert chunk.metadata["section"] == section

        assert chunk.text.startswith(
            f"[File: {document.doc_id} | Section: {section}]"
        )

    # Each heading's content should stay in its own section.
    assert "Redis connection pool" in chunks[0].text
    assert "ERR_REDIS_POOL_EXHAUSTED" in chunks[1].text
    assert "exponential backoff" in chunks[2].text

    # Chunk IDs must be deterministic and contiguous.
    expected_ids = [
        f"{document.doc_id}::chunk_{i}"
        for i in range(len(chunks))
    ]

    assert [chunk.chunk_id for chunk in chunks] == expected_ids

    assert [chunk.chunk_index for chunk in chunks] == [
        0, 1, 2
    ]

    # Repeated chunking must produce the same IDs.
    repeated_chunks = contextual_chunk_document(
        document,
        chunk_size=1000,
        overlap=0,
    )

    assert [chunk.chunk_id for chunk in repeated_chunks] == expected_ids


# ---------------------------------------------------------
# 2. Code-aware tokenization
# ---------------------------------------------------------

def test_tokenize_code_aware_preserves_error_code():
    tokens = tokenize_code_aware(
        "Logs emit ERR_REDIS_POOL_EXHAUSTED: timeout"
    )

    assert "err_redis_pool_exhausted" in tokens

    assert tokens == [
        "logs",
        "emit",
        "err_redis_pool_exhausted",
        "timeout",
    ]


# ---------------------------------------------------------
# 3. BM25 retrieval
# ---------------------------------------------------------

def test_bm25_ranks_exact_error_code_first():
    chunks = [
        make_chunk(
            "c1",
            "Redis connection pool encountered ERR_REDIS_POOL_EXHAUSTED",
        ),
        make_chunk(
            "c2",
            "Redis connection pool configuration and timeout settings",
        ),
        make_chunk(
            "c3",
            "Postgres database connection management",
        ),
    ]

    index = BM25Index()
    index.build(chunks)

    results = index.search(
        "ERR_REDIS_POOL_EXHAUSTED",
        top_k=3,
    )

    assert results
    assert results[0].chunk.chunk_id == "c1"
    assert results[0].score > 0


def test_bm25_returns_empty_on_zero_overlap():
    chunks = [
        make_chunk("c1", "Redis connection pool management"),
        make_chunk("c2", "Postgres database configuration"),
    ]

    index = BM25Index()
    index.build(chunks)

    results = index.search(
        "quantum spaceship galaxies",
        top_k=5,
    )

    assert results == []


def test_bm25_respects_doc_type_filter():
    chunks = [
        make_chunk(
            "c1",
            "ERR_REDIS_POOL_EXHAUSTED Redis connection error",
            doc_type="markdown",
        ),
        make_chunk(
            "c2",
            "ERR_REDIS_POOL_EXHAUSTED Redis connection error",
            doc_type="pdf",
        ),
    ]

    index = BM25Index()
    index.build(chunks)

    results = index.search(
        "ERR_REDIS_POOL_EXHAUSTED",
        top_k=5,
        doc_type="pdf",
    )

    assert len(results) == 1
    assert results[0].chunk.chunk_id == "c2"
    assert results[0].chunk.metadata["doc_type"] == "pdf"


# ---------------------------------------------------------
# 4. Reciprocal Rank Fusion
# ---------------------------------------------------------

def test_rrf_combines_rankings_correctly():
    chunk_a = make_chunk("a", "Redis pool exhausted")
    chunk_b = make_chunk("b", "Redis connection timeout")

    # Dense: B is ranked first, A second.
    dense_results = [
        SearchResult(chunk=chunk_b, score=0.95, rank=1),
        SearchResult(chunk=chunk_a, score=0.90, rank=2),
    ]

    # BM25: A is ranked first.
    bm25_results = [
        SearchResult(chunk=chunk_a, score=8.5, rank=1),
    ]

    results = reciprocal_rank_fusion(
        ranked_lists=[dense_results, bm25_results],
        k_rrf=60,
        weights=[1.0, 1.0],
        top_k=2,
    )

    assert len(results) == 2

    # A appears in both lists, so it should rank above B.
    assert results[0].chunk.chunk_id == "a"
    assert results[1].chunk.chunk_id == "b"

    expected_a_score = (1 / 62) + (1 / 61)
    expected_b_score = 1 / 61

    assert results[0].score == pytest.approx(expected_a_score)
    assert results[1].score == pytest.approx(expected_b_score)

    assert results[0].rank == 1
    assert results[1].rank == 2


# ---------------------------------------------------------
# 5. HybridRetriever end-to-end
# ---------------------------------------------------------

def test_hybrid_retriever_end_to_end():
    embedder = FakeEmbedder()

    chunks = [
        make_chunk(
            "redis-1",
            "Redis connection pool ERR_REDIS_POOL_EXHAUSTED",
            "markdown",
        ),
        make_chunk(
            "redis-2",
            "Redis connection timeout and retry handling",
            "pdf",
        ),
        make_chunk(
            "postgres-1",
            "Postgres connection pool configuration",
            "markdown",
        ),
    ]

    # Build dense index.
    vector_store = NumpyVectorStore(dimension=3)

    embeddings = embedder.embed_texts(
        [chunk.text for chunk in chunks]
    )

    vector_store.add(chunks, embeddings)

    # Build sparse index.
    bm25_index = BM25Index()
    bm25_index.build(chunks)

    retriever = HybridRetriever(
        embedder=embedder,
        vector_store=vector_store,
        bm25_index=bm25_index,
        candidate_k=10,
        k_rrf=60,
        dense_weight=1.0,
        bm25_weight=1.0,
    )

    results = retriever.search(
        query="Redis ERR_REDIS_POOL_EXHAUSTED",
        top_k=3,
    )

    assert results
    assert results[0].chunk.chunk_id == "redis-1"

    # Results must have unique chunk IDs.
    result_ids = [result.chunk.chunk_id for result in results]

    assert len(result_ids) == len(set(result_ids))

    # Final ranks must be contiguous.
    assert [result.rank for result in results] == list(
        range(1, len(results) + 1)
    )


def test_hybrid_retriever_respects_doc_type_filter():
    embedder = FakeEmbedder()

    chunks = [
        make_chunk(
            "c1",
            "ERR_REDIS_POOL_EXHAUSTED Redis connection error",
            doc_type="pdf",
        ),
        make_chunk(
            "c2",
            "Redis connection configuration and timeout",
            doc_type="markdown",
        ),
        make_chunk(
            "c3",
            "Postgres database connection management",
            doc_type="markdown",
        ),
    ]

    vector_store = NumpyVectorStore(dimension=3)

    vector_store.add(
        chunks,
        embedder.embed_texts([chunk.text for chunk in chunks]),
    )

    bm25_index = BM25Index()
    bm25_index.build(chunks)

    retriever = HybridRetriever(
        embedder=embedder,
        vector_store=vector_store,
        bm25_index=bm25_index,
        candidate_k=10,
    )

    results = retriever.search(
        query="Redis ERR_REDIS_POOL_EXHAUSTED",
        top_k=5,
        doc_type="pdf",
    )

    assert results
    assert all(
        result.chunk.metadata["doc_type"] == "pdf"
        for result in results
    )

    assert results[0].chunk.chunk_id == "c1"


def test_hybrid_retriever_empty_stores():
    embedder = FakeEmbedder()

    vector_store = NumpyVectorStore(dimension=3)

    bm25_index = BM25Index()
    bm25_index.build([])

    retriever = HybridRetriever(
        embedder=embedder,
        vector_store=vector_store,
        bm25_index=bm25_index,
    )

    results = retriever.search(
        query="Redis connection pool",
        top_k=5,
    )

    assert results == []
