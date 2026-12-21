import asyncio
from typing import Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field

from veriops.adapters.base import LLMClient, LLMError, LLMMessage, LLMRequest
from veriops.retrieval.hybrid import HybridRetriever
from veriops.retrieval.vector_store import SearchResult


class CandidateScore(BaseModel):
    """Relevance score assigned to a candidate document."""

    model_config = ConfigDict(frozen=True)

    index: int = Field(ge=1)
    relevance_score: float = Field(ge=0.0, le=1.0)

class RerankScoresSchema(BaseModel):
    """Structured output containing relevance scores for candidates."""

    model_config = ConfigDict(frozen=True)

    scores: list[CandidateScore] = Field(default_factory=list)

@runtime_checkable
class Reranker(Protocol):
    """Interface for reranking retrieved search results."""

    async def rerank(
        self,
        query: str,
        candidates: list[SearchResult],
        top_k: int = 5,
    ) -> list[SearchResult]:
        ...


class CrossEncoderReranker:
    """Rerank retrieved candidates using a Cross-Encoder model."""

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        device: str = "cpu",
    ) -> None:
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(
            model_name,
            device=device,
        )

    async def rerank(
       self,
        query: str,
        candidates: list[SearchResult],
        top_k: int = 5,
    ) -> list[SearchResult]:

        if top_k < 1:
            raise ValueError("top_k must be >= 1")

        if not candidates:
            return []

        pairs = [
            (query, candidate.chunk.text)
            for candidate in candidates
        ]

        scores = await asyncio.to_thread(
            self.model.predict,
            pairs
        )

        ranked = sorted(
            zip(candidates, scores, strict=True),
            key=lambda item: float(item[1]),
            reverse=True,
        )

        return [
            candidate.model_copy(update={"rank": rank, "score":float(raw_score)})
            for rank, (candidate, raw_score) in enumerate(
                ranked[:top_k],
                start=1,
            )
        ]


class LLMReranker:
    """Rerank retrieved candidates using an LLM."""

    def __init__(
        self,
        llm_client: LLMClient,
        max_snippet_chars: int = 600,
        max_output_tokens: int = 1024,
    ) -> None:
        if max_snippet_chars < 1:
            raise ValueError("max_snippet_chars must be >= 1")

        if max_output_tokens < 1:
            raise ValueError("max_output_tokens must be >= 1")

        self._llm_client = llm_client
        self._max_snippet_chars = max_snippet_chars
        self._max_output_tokens = max_output_tokens

    async def rerank(
        self,
        query: str,
        candidates: list[SearchResult],
        top_k: int = 5,
    ) -> list[SearchResult]:

        if top_k < 1:
            raise ValueError("top_k must be >= 1")

        if not candidates:
            return []

        # 1. Format numbered candidates.
        candidate_text = "\n\n".join(
            f"[{i}] {candidate.chunk.text[:self._max_snippet_chars]}"
            for i, candidate in enumerate(candidates, start=1)
        )

        prompt = f"""
You are a relevance-ranking system.

Given a query and numbered document candidates, assign each candidate
a relevance score between 0.0 and 1.0.

Consider semantic relevance and usefulness for answering the query.

Return scores using the requested structured schema.
Include every candidate exactly once.

Query:
{query}

Candidates:
{candidate_text}
"""

        # 2. Construct LLM request.
        request = LLMRequest(
            messages=[
                LLMMessage(
                    role="user",
                    content=prompt,
                )
            ],
            temperature=0.0,
            max_output_tokens=self._max_output_tokens,
            response_schema=RerankScoresSchema,
        )

        # 3. Generate structured response.
        try:
            response = await self._llm_client.generate(request)
        except LLMError:
            # Preserve Stage 1 ordering if the LLM fails.
            return [
                candidate.model_copy(update={"rank": rank})
                for rank, candidate in enumerate(
                    candidates[:top_k],
                    start=1,
                )
            ]

        parsed = response.parsed

        # 4. Validate structured output.
        if not isinstance(parsed, RerankScoresSchema):
            return [
                candidate.model_copy(update={"rank": rank})
                for rank, candidate in enumerate(
                    candidates[:top_k],
                    start=1,
                )
            ]

        # 5. Initialize scores for every candidate.
        scores = {
            i: 0.0
            for i in range(1, len(candidates) + 1)
        }

        # 6. Map LLM scores to candidate indices.
        for item in parsed.scores:
            if 1 <= item.index <= len(candidates):
                scores[item.index] = max(
                    scores[item.index],
                    item.relevance_score,
                )

        # 7. Sort by score, preserving Stage 1 order on ties.
        ranked = sorted(
            enumerate(candidates, start=1),
            key=lambda item: (
                scores[item[0]],
                -item[0],
            ),
            reverse=True,
        )

        # 8. Return top-k with updated rank and score.
        return [
            candidate.model_copy(
                update={
                    "rank": rank,
                    "score": scores[index],
                }
            )
            for rank, (index, candidate) in enumerate(
                ranked[:top_k],
                start=1,
            )
        ]

class TwoStageRetriever:
    """Combine hybrid retrieval with a second-stage reranker."""
    def __init__(
        self,
        hybrid_retriever: HybridRetriever,
        reranker: Reranker,
        candidate_k: int = 20,
    ) -> None:
        if candidate_k < 1:
            raise ValueError("candidate_k must be >= 1")

        self._hybrid = hybrid_retriever
        self._reranker = reranker
        self._candidate_k = candidate_k

    async def search(
        self,
        query: str,
        top_k: int = 5,
        doc_type: str | None = None,
    ) -> list[SearchResult]:

        if top_k < 1:
            raise ValueError("top_k must be >= 1")

        # Stage 1: Hybrid retrieval (Dense + BM25 + RRF).
        candidates = self._hybrid.search(
            query,
            top_k=self._candidate_k,
            doc_type=doc_type,
        )

        # No candidates means no need to invoke the reranker.
        if not candidates:
            return []

        # Stage 2: Rerank retrieved candidates.
        return await self._reranker.rerank(
            query,
            candidates,
            top_k=top_k,
        )
