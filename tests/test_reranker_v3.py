
import asyncio
from typing import Any

import pytest

from veriops.adapters.base import (
    LLMRequest,
    LLMResponse,
)
from veriops.ingestion.chunker import Chunk
from veriops.retrieval.reranker import (
    CandidateScore,
    LLMReranker,
    Reranker,
    RerankScoresSchema,
    TwoStageRetriever,
)
from veriops.workflows.rag_qa import SearchResult

# --------------------------------------------------
# Helpers
# --------------------------------------------------


def make_result(
    chunk_id: str,
    text: str,
    score: float = 0.5,
    rank: int = 1,
) -> SearchResult:
    """Create a SearchResult without embeddings or external dependencies."""

    chunk = Chunk(
        chunk_id=chunk_id,
        doc_id=f"doc_{chunk_id}",
        chunk_index=0,
        text=text,
        start_char=0,
        end_char=len(text),
    )

    return SearchResult(
        chunk=chunk,
        score=score,
        rank=rank,
    )


class FakeLLMClient:
    """Fake LLM client returning predefined structured output."""

    provider_name = "fake"

    def __init__(self, parsed: Any = None):
        self.parsed = parsed
        self.calls = 0
        self.last_request: LLMRequest | None = None

    async def generate(self, request: LLMRequest) -> LLMResponse:
        self.calls += 1
        self.last_request = request

        return LLMResponse(
            text="Fake reranking response",
            parsed=self.parsed,
            model="fake-model",
            provider="fake",
        )

    async def count_tokens(self, request: LLMRequest) -> int:
        return 0


class FakeReranker:
    """Fake reranker for testing TwoStageRetriever."""

    def __init__(self):
        self.calls = 0
        self.received_query = None
        self.received_candidates = None
        self.received_top_k = None

    async def rerank(
        self,
        query: str,
        candidates: list[SearchResult],
        top_k: int = 5,
    ) -> list[SearchResult]:

        self.calls += 1
        self.received_query = query
        self.received_candidates = candidates
        self.received_top_k = top_k

        return [
            candidate.model_copy(update={"rank": rank})
            for rank, candidate in enumerate(
                candidates[:top_k],
                start=1,
            )
        ]


class FakeHybridRetriever:
    """Fake Stage 1 hybrid retriever."""

    def __init__(self, results: list[SearchResult]):
        self.results = results
        self.calls = 0
        self.received_query = None
        self.received_top_k = None
        self.received_doc_type = None

    def search(
        self,
        query: str,
        top_k: int = 5,
        doc_type: str | None = None,
    ) -> list[SearchResult]:

        self.calls += 1
        self.received_query = query
        self.received_top_k = top_k
        self.received_doc_type = doc_type

        return self.results[:top_k]


# --------------------------------------------------
# 1. Protocol compatibility
# --------------------------------------------------


def test_llm_reranker_satisfies_protocol():
    fake_llm = FakeLLMClient(
        parsed=RerankScoresSchema()
    )

    reranker = LLMReranker(fake_llm)

    assert isinstance(reranker, Reranker)


# --------------------------------------------------
# 2. LLM reranker reordering
# --------------------------------------------------


def test_llm_reranker_reorders_candidates():
    candidates = [
        make_result("c1", "Redis connection timeout", rank=1),
        make_result("c2", "PostgreSQL indexing", rank=2),
        make_result("c3", "Redis pool exhaustion fix", rank=3),
    ]

    fake_llm = FakeLLMClient(
        parsed=RerankScoresSchema(
            scores=[
                CandidateScore(index=1, relevance_score=0.20),
                CandidateScore(index=2, relevance_score=0.50),
                CandidateScore(index=3, relevance_score=0.95),
            ]
        )
    )

    reranker = LLMReranker(fake_llm)

    results = asyncio.run(
        reranker.rerank(
            "How to fix Redis pool exhaustion?",
            candidates,
            top_k=3,
        )
    )

    assert len(results) == 3

    # Candidate 3 should be promoted to first position.
    assert results[0].chunk.chunk_id == "c3"
    assert results[1].chunk.chunk_id == "c2"
    assert results[2].chunk.chunk_id == "c1"

    # Verify updated ranks.
    assert [r.rank for r in results] == [1, 2, 3]

    # Verify exact relevance scores.
    assert [r.score for r in results] == [0.95, 0.50, 0.20]

    # Verify LLM was called exactly once.
    assert fake_llm.calls == 1

    # Verify structured output was requested.
    assert (
        fake_llm.last_request.response_schema
        is RerankScoresSchema
    )


# --------------------------------------------------
# 3. Defensive score parsing
# --------------------------------------------------


def test_llm_reranker_handles_invalid_and_missing_indices():
    candidates = [
        make_result("c1", "Candidate one", rank=1),
        make_result("c2", "Candidate two", rank=2),
        make_result("c3", "Candidate three", rank=3),
    ]

    fake_llm = FakeLLMClient(
        parsed=RerankScoresSchema(
            scores=[
                CandidateScore(index=99, relevance_score=1.0),
                CandidateScore(index=2, relevance_score=0.70),
                CandidateScore(index=1, relevance_score=0.70),
            ]
        )
    )

    reranker = LLMReranker(fake_llm)

    results = asyncio.run(
        reranker.rerank(
            "test query",
            candidates,
            top_k=3,
        )
    )

    # Index 99 must be ignored.
    # Candidates 1 and 2 tie, so original Stage 1 order is preserved.
    # Candidate 3 has no score, so it receives 0.0.
    assert [r.chunk.chunk_id for r in results] == [
        "c1",
        "c2",
        "c3",
    ]

    assert [r.rank for r in results] == [1, 2, 3]

    assert [r.score for r in results] == [
        0.70,
        0.70,
        0.0,
    ]


def test_llm_reranker_keeps_maximum_duplicate_score():
    candidates = [
        make_result("c1", "Candidate one"),
        make_result("c2", "Candidate two"),
    ]

    fake_llm = FakeLLMClient(
        parsed=RerankScoresSchema(
            scores=[
                CandidateScore(index=1, relevance_score=0.40),
                CandidateScore(index=1, relevance_score=0.90),
                CandidateScore(index=2, relevance_score=0.60),
            ]
        )
    )

    reranker = LLMReranker(fake_llm)

    results = asyncio.run(
        reranker.rerank("query", candidates, top_k=2)
    )

    assert results[0].chunk.chunk_id == "c1"
    assert results[0].score == 0.90

    assert results[1].chunk.chunk_id == "c2"
    assert results[1].score == 0.60


# --------------------------------------------------
# 4. Empty candidates short-circuit
# --------------------------------------------------


def test_llm_reranker_empty_candidates_skip_llm():
    fake_llm = FakeLLMClient()
    reranker = LLMReranker(fake_llm)

    results = asyncio.run(
        reranker.rerank("query", [])
    )

    assert results == []
    assert fake_llm.calls == 0


# --------------------------------------------------
# 5. TwoStageRetriever end-to-end
# --------------------------------------------------


def test_two_stage_retriever_passes_candidates_to_reranker():
    candidates = [
        make_result("c1", "Candidate one"),
        make_result("c2", "Candidate two"),
        make_result("c3", "Candidate three"),
        make_result("c4", "Candidate four"),
    ]

    hybrid = FakeHybridRetriever(candidates)
    reranker = FakeReranker()

    retriever = TwoStageRetriever(
        hybrid_retriever=hybrid,
        reranker=reranker,
        candidate_k=3,
    )

    results = asyncio.run(
        retriever.search(
            query="test query",
            top_k=2,
            doc_type="markdown",
        )
    )

    # Stage 1 receives candidate_k=3.
    assert hybrid.calls == 1
    assert hybrid.received_top_k == 3
    assert hybrid.received_query == "test query"
    assert hybrid.received_doc_type == "markdown"

    # Stage 2 receives all three Stage 1 candidates.
    assert reranker.calls == 1
    assert len(reranker.received_candidates) == 3
    assert reranker.received_top_k == 2

    # Final output contains only top_k=2.
    assert len(results) == 2
    assert [r.chunk.chunk_id for r in results] == ["c1", "c2"]
    assert [r.rank for r in results] == [1, 2]


def test_two_stage_retriever_skips_reranker_when_empty():
    hybrid = FakeHybridRetriever([])
    reranker = FakeReranker()

    retriever = TwoStageRetriever(
        hybrid_retriever=hybrid,
        reranker=reranker,
        candidate_k=20,
    )

    results = asyncio.run(
        retriever.search("query", top_k=5)
    )

    assert results == []

    assert hybrid.calls == 1
    assert reranker.calls == 0


# --------------------------------------------------
# 6. Validation
# --------------------------------------------------


@pytest.mark.parametrize("top_k", [0, -1, -5])
def test_llm_reranker_rejects_invalid_top_k(top_k):
    reranker = LLMReranker(FakeLLMClient())

    with pytest.raises(ValueError, match="top_k"):
        asyncio.run(
            reranker.rerank(
                "query",
                [make_result("c1", "Candidate one")],
                top_k=top_k,
            )
        )


@pytest.mark.parametrize("top_k", [0, -1, -5])
def test_two_stage_retriever_rejects_invalid_top_k(top_k):
    hybrid = FakeHybridRetriever([])
    reranker = FakeReranker()

    retriever = TwoStageRetriever(hybrid, reranker)

    with pytest.raises(ValueError, match="top_k"):
        asyncio.run(
            retriever.search("query", top_k=top_k)
        )

    # Validation happens before Stage 1.
    assert hybrid.calls == 0
    assert reranker.calls == 0
