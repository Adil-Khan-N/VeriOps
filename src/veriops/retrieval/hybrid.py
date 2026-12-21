from veriops.ingestion.models import Chunk
from veriops.retrieval.bm25 import BM25Index
from veriops.retrieval.embeddings import Embedder
from veriops.retrieval.vector_store import SearchResult, VectorStore


def reciprocal_rank_fusion(
        ranked_lists: list[list[SearchResult]],
        k_rrf: int = 60,
        weights: list[float] | None = None,
        top_k: int = 10,
)->list[SearchResult]:

    if top_k < 1: 
        raise ValueError("top_k must be >= 1")

    if k_rrf < 1:
        raise ValueError("k_rrf must be >= 1")

    if weights is None:
        weights = [1.0] * len(ranked_lists)

    if len(weights) != len(ranked_lists):
        raise ValueError("weights must match the number of ranked lists")

    fused_scores: dict[str, float] = {}
    chunks: dict[str, Chunk] = {}

    for ranked_list, weight in zip(ranked_lists, weights, strict=True):
        seen_in_list: set[str] = set()

        for result in ranked_list:
            chunk_id = result.chunk.chunk_id

            if chunk_id in seen_in_list:
                continue

            seen_in_list.add(chunk_id)

            contribution = weight/(k_rrf + result.rank)

            fused_scores[chunk_id] = (
                fused_scores.get(chunk_id, 0.0) + contribution
            )

            chunks[chunk_id] = result.chunk

    sorted_ids = sorted(
        fused_scores,
        key = lambda chunk_id: fused_scores[chunk_id],
        reverse=True
    )

    results = []
    for rank, chunk_id in enumerate(sorted_ids[:top_k], start=1):
        results.append(
            SearchResult(
                chunk=chunks[chunk_id],
                score=fused_scores[chunk_id],
                rank=rank,
            )
        )

    return results


class HybridRetriever:
    def __init__(
            self,
            embedder: Embedder,
            vector_store: VectorStore, 
            bm25_index: BM25Index, 
            candidate_k: int = 20, 
            k_rrf: int = 60, 
            dense_weight: float = 1.0, 
            bm25_weight: float = 1.0
    ):
        if candidate_k < 1:
            raise ValueError("candidate_k must be >= 1")

        self.embedder = embedder
        self.vector_store = vector_store
        self.bm25_index = bm25_index

        self.candidate_k = candidate_k
        self.k_rrf = k_rrf

        self.dense_weight = dense_weight
        self.bm25_weight = bm25_weight

    def search(
            self, 
            query: str,
            top_k: int = 5,
            doc_type: str | None = None
    )->list[SearchResult]:
        if top_k < 1:
            raise ValueError("top_k must be >= 1")

        # 1. Dense retrieval
        query_embedding = self.embedder.embed_query(query)

        dense_results = self.vector_store.search(
            query_embedding,
            top_k=self.candidate_k,
        )

        if doc_type is not None:
            dense_results = [
                result
                for result in dense_results
                if result.chunk.metadata.get("doc_type") == doc_type
            ]

            # Reassign ranks after filtering.
            dense_results = [
                SearchResult(
                    chunk=result.chunk,
                    score=result.score,
                    rank=rank,
                )
                for rank, result in enumerate(dense_results, start=1)
            ]

        # 3. Sparse retrieval using BM25
        bm25_results = self.bm25_index.search(
            query,
            top_k=self.candidate_k,
            doc_type=doc_type,
        )

        # 4. Fuse both ranked lists using RRF.
        return reciprocal_rank_fusion(
            ranked_lists=[dense_results, bm25_results],
            k_rrf=self.k_rrf,
            weights=[self.dense_weight, self.bm25_weight],
            top_k=top_k,
        )