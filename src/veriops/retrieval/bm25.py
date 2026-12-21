import re

from rank_bm25 import BM25Okapi

from veriops.ingestion.models import Chunk
from veriops.retrieval.vector_store import SearchResult


def tokenize_code_aware(text: str)->list[str]:
    return re.findall(r"[a-z0-9_]+", text.lower())

class BM25Index:
    def __init__(self):
        self._chunks: list[Chunk] = []
        self._bm25: BM25Okapi | None = None

    def build(self, chunks: list[Chunk])->None:
        self._chunks = list(chunks)
        self._bm25 = None

        if not self._chunks:
            return

        tokenized_corpus = [
            tokenize_code_aware(chunk.text)
            for chunk in self._chunks
        ]

        # BM25 cannot calculate meaningful scores for an entirely
        # empty-token corpus.
        if not any(tokenized_corpus):
            return

        self._bm25 = BM25Okapi(tokenized_corpus)

    def search(
            self, 
            query: str, 
            top_k: int = 20, 
            doc_type: str | None = None
    )->list[SearchResult]:
        if top_k < 1:
            raise ValueError("top_k must be >= 1")

        if not self._chunks or self._bm25 is None:
            return []

        query_tokens = tokenize_code_aware(query)

        if not query_tokens:
            return []

        scores = self._bm25.get_scores(query_tokens)

        scored_chunks: list[tuple[Chunk, float]] = []

        for chunk, score in zip(self._chunks, scores, strict=True):
            score = float(score)

            # Apply optional document-type filtering.
            if (
                doc_type is not None
                and chunk.metadata.get("doc_type") != doc_type
            ):
                continue

            # Ignore irrelevant matches.
            if not any(token in tokenize_code_aware(chunk.text) for token in query_tokens):
                continue

            scored_chunks.append((chunk, score))

         # Highest BM25 score first. Python's sort is stable,
        # preserving original chunk order for tied scores.
        scored_chunks.sort(key=lambda item: item[1], reverse=True)

        return [
            SearchResult(
                chunk=chunk,
                score=score,
                rank=rank,
            )
            for rank, (chunk, score) in enumerate(
                scored_chunks[:top_k],
                start=1,
            )
        ]

