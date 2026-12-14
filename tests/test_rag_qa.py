from types import SimpleNamespace

import numpy as np
import sys
import pytest

from veriops.ingestion.chunker import Chunk
from veriops.adapters.base import TokenUsage, LLMClient
from veriops.retrieval.embeddings import Embedder
from veriops.retrieval.vector_store import FAISSVectorStore
from veriops.workflows.rag_qa import (
    Citation,
    RAGAnswerSchema,
    RAGPipeline,
    verify_and_map_citations,
)

class FakeFAISSIndex:
    """
    NumPy implementation of the FAISS IndexFlatIP interface.

    Uses inner product for similarity search.
    """

    def __init__(self, dimension: int):

        self.d = dimension
        self.vectors = np.empty(
            (0, dimension),
            dtype=np.float32,
        )

    @property
    def ntotal(self) -> int:
        return len(self.vectors)

    def add(self, embeddings: np.ndarray) -> None:

        embeddings = np.asarray(
            embeddings,
            dtype=np.float32,
        )

        self.vectors = np.vstack(
            [self.vectors, embeddings]
        )

    def search(
        self,
        query: np.ndarray,
        k: int,
    ):

        query = np.asarray(
            query,
            dtype=np.float32,
        )

        scores = query @ self.vectors.T

        indices = np.argsort(
            -scores[0]
        )[:k]

        top_scores = scores[0][indices]

        return (
            top_scores.reshape(1, -1).astype(np.float32),
            indices.reshape(1, -1).astype(np.int64),
        )


class FakeFAISS:

    IndexFlatIP = FakeFAISSIndex
# ============================================================
# 1. FAKE EMBEDDER
# ============================================================

class FakeEmbedder:
    """Deterministic embedder for unit testing."""

    @property
    def dimension(self) -> int:
        return 3

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        mapping = {
            "faiss": [1.0, 0.0, 0.0],
            "python": [0.0, 1.0, 0.0],
        }

        return np.asarray(
            [mapping[text] for text in texts],
            dtype=np.float32,
        )

    def embed_query(self, query: str) -> np.ndarray:
        mapping = {
            "query": [1.0, 0.0, 0.0],
            "low": [0.0, 0.0, 1.0],
        }

        return np.asarray(
            mapping.get(query, [1.0, 0.0, 0.0]),
            dtype=np.float32,
        )

class FakeLLMClient:

    provider_name = "fake"

    def __init__(self, parsed):
        self.parsed = parsed
        self.calls = 0

    async def generate(self, request):
        self.calls += 1

        return SimpleNamespace(
            parsed=self.parsed,
            usage=TokenUsage(),
            cached=False,
        )

    async def count_tokens(self, request) -> int:
        return 0


# ============================================================
# 3. CHUNK FACTORY
# ============================================================


def make_chunk(
    chunk_id: str,
    doc_id: str,
    text: str,
    source_path: str,
) -> Chunk:

    return Chunk(
        chunk_id=chunk_id,
        doc_id=doc_id,
        chunk_index=0,
        text=text,
        start_char=0,
        end_char=len(text),
        metadata={
            "source_path": source_path,
        },
    )


# ============================================================
# 4. FAISS VECTOR STORE FACTORY
# ============================================================



def make_vector_store(
    monkeypatch,
    empty: bool = False,
) -> FAISSVectorStore:

    # Replace the actual faiss module before constructing
    # FAISSVectorStore.
    monkeypatch.setitem(
        sys.modules,
        "faiss",
        FakeFAISS,
    )

    store = FAISSVectorStore(dimension=3)

    if empty:
        return store

    chunks = [
        make_chunk(
            chunk_id="chunk-001",
            doc_id="doc-001",
            text="FAISS performs efficient similarity search.",
            source_path="documents/faiss.md",
        ),
        make_chunk(
            chunk_id="chunk-002",
            doc_id="doc-002",
            text="Python supports object-oriented programming.",
            source_path="documents/python.md",
        ),
    ]

    embeddings = np.asarray(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ],
        dtype=np.float32,
    )

    store.add(chunks, embeddings)

    return store


# ============================================================
# 5. FIXTURES
# ============================================================


@pytest.fixture
def embedder():
    return FakeEmbedder()

@pytest.fixture
def vector_store(monkeypatch):
    return make_vector_store(monkeypatch)

@pytest.fixture
def valid_llm():

    return FakeLLMClient(
        RAGAnswerSchema(
            answer=(
                "FAISS performs efficient similarity search [1]."
            ),
            cited_indices=[1],
            abstained=False,
        )
    )


@pytest.fixture
def pipeline(
    embedder,
    vector_store,
    valid_llm,
):

    return RAGPipeline(
        embedder=embedder,
        vector_store=vector_store,
        llm_client=valid_llm,
        top_k=5,
        min_score=0.20,
    )

# ============================================================
# 6. PROTOCOL COMPATIBILITY
# ============================================================

def test_fake_implementations_follow_protocol(
    embedder,
    valid_llm,
):

    assert isinstance(embedder, Embedder)
    assert isinstance(valid_llm, LLMClient)

    assert embedder.dimension == 3

# ============================================================
# 7. GROUNDED ANSWER WITH VALID CITATION
# ============================================================
@pytest.mark.asyncio
async def test_grounded_answer_with_valid_citation(
    pipeline,
    valid_llm
):
    response = await pipeline.ask("query")

    assert response.abstained is False

    assert response.answer == (
        "FAISS performs efficient similarity search [1]."
    )

    assert len(response.citations) == 1

    citation = response.citations[0]

    # Citation numbering starts from 1.
    assert citation.index == 1

    # Citation must reference the top retrieved chunk.
    top_chunk = response.retrieved_chunks[0].chunk

    assert citation.chunk_id == top_chunk.chunk_id

    assert citation.doc_id == top_chunk.doc_id

    assert citation.source_path == (
        top_chunk.metadata["source_path"]
    )

    assert citation.snippet == top_chunk.text[:200]

    # LLM should have been called exactly once.
    assert valid_llm.calls == 1

# ============================================================
# 8. PRE-LLM SCORE GATE: LOW SIMILARITY
# ============================================================

@pytest.mark.asyncio
async def test_low_similarity_abstains_without_llm(
    embedder,
    monkeypatch
):
    vector_store = make_vector_store(monkeypatch)

    fake_llm = FakeLLMClient(
        RAGAnswerSchema(
            answer="Some answer [1].",
            cited_indices=[1],
            abstained=False,
        )
    )

    pipeline = RAGPipeline(
        embedder=embedder,
        vector_store=vector_store,
        llm_client=fake_llm,
        top_k=5,
        min_score=0.20,
    )
    # Query embedding [0, 0, 1] has zero
    # inner product with both stored vectors.
    response = await pipeline.ask("low")

    assert response.abstained is True

    assert response.answer == pipeline.ABSTENTION_MESSAGE

    assert response.citations == []
    assert len(response.retrieved_chunks) == 2
    assert response.retrieved_chunks[0].score < 0.20
    # LLM must never be called.
    assert fake_llm.calls == 0

# ============================================================
# 9. PRE-LLM SCORE GATE: EMPTY VECTOR STORE
# ============================================================

@pytest.mark.asyncio
async def test_empty_store_abstains_without_llm(
    embedder,
    monkeypatch
):

    empty_store = make_vector_store(monkeypatch, empty=True)

    fake_llm = FakeLLMClient(
        RAGAnswerSchema(
            answer="Some answer [1].",
            cited_indices=[1],
            abstained=False,
        )
    )

    pipeline = RAGPipeline(
        embedder=embedder,
        vector_store=empty_store,
        llm_client=fake_llm,
    )

    response = await pipeline.ask("query")

    assert response.abstained is True

    assert response.answer == pipeline.ABSTENTION_MESSAGE

    assert response.citations == []

    assert response.retrieved_chunks == []

    # LLM must never be called.
    assert fake_llm.calls == 0


# ============================================================
# 10. MODEL EXPLICIT ABSTENTION
# ============================================================


@pytest.mark.asyncio
async def test_model_explicit_abstention(
    embedder,
    monkeypatch
):

    vector_store = make_vector_store(monkeypatch)

    fake_llm = FakeLLMClient(
        RAGAnswerSchema(
            answer=(
                "The available evidence is insufficient."
            ),
            cited_indices=[],
            abstained=True,
        )
    )

    pipeline = RAGPipeline(
        embedder=embedder,
        vector_store=vector_store,
        llm_client=fake_llm,
    )

    response = await pipeline.ask("query")

    assert response.abstained is True

    assert response.answer == pipeline.ABSTENTION_MESSAGE

    assert response.citations == []

    # LLM was called, but explicitly abstained.
    assert fake_llm.calls == 1


# ============================================================
# 11. HALLUCINATED CITATION REJECTION
# ============================================================


@pytest.mark.parametrize(
    "parsed",
    [
        # Case 1: Citation index 99 does not exist.
        RAGAnswerSchema(
            answer="The answer is 42 [99].",
            cited_indices=[99],
            abstained=False,
        ),

        # Case 2: Answer contains no citation.
        RAGAnswerSchema(
            answer="The answer is 42.",
            cited_indices=[],
            abstained=False,
        ),
    ],
    ids=[
        "out-of-range-citation",
        "missing-citation",
    ],
)
def test_invalid_citations_force_abstention(parsed):

    results = [
        SimpleNamespace(
            chunk=make_chunk(
                chunk_id="chunk-001",
                doc_id="doc-001",
                text="Some evidence.",
                source_path="documents/evidence.md",
            ),
            score=0.95,
            rank=1,
        )
    ]

    abstained, citations = verify_and_map_citations(
        parsed,
        results,
    )

    assert abstained is True

    assert citations == []


# ============================================================
# 12. INVALID INLINE CITATION REJECTION
# ============================================================


def test_invalid_inline_citation_forces_abstention():

    parsed = RAGAnswerSchema(
        answer=(
            "The answer is 42 [99]."
        ),
        cited_indices=[1],
        abstained=False,
    )

    results = [
        SimpleNamespace(
            chunk=make_chunk(
                chunk_id="chunk-001",
                doc_id="doc-001",
                text="Some evidence.",
                source_path="documents/evidence.md",
            ),
            score=0.95,
            rank=1,
        )
    ]

    abstained, citations = verify_and_map_citations(
        parsed,
        results,
    )

    assert abstained is True

    assert citations == []


# ============================================================
# 13. EMPTY QUERY VALIDATION
# ============================================================
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "query",
    [
        "",
        " ",
        "    ",
        "\n",
    ],
)
async def test_empty_query_raises_value_error(
    pipeline,
    valid_llm,
    query,
):

    with pytest.raises(ValueError):
        await pipeline.ask(query)

    # Validation should happen before LLM generation.
    assert valid_llm.calls == 0





