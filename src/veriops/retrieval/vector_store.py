from __future__ import annotations

import json
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from veriops.ingestion.models import Chunk


class SearchResult(BaseModel):
    model_config = ConfigDict(frozen=True)
    chunk: Chunk
    score: float
    rank: int = Field(ge=1)


@runtime_checkable
class VectorStore(Protocol):
    dimension: int

    @property
    def size(self) -> int:
        ...

    def add(self, chunks: list[Chunk], embeddings: np.ndarray) -> None:
        ...

    def search(self, query_embedding: np.ndarray, top_k: int = 5) -> list[SearchResult]:
        ...

    def save(self, directory: Path) -> None:
        ...

    def delete_by_doc_ids(self, doc_ids:set[str] | list[str])->int:
        ...

    @classmethod
    def load(cls, directory: Path) -> VectorStore:
        ...


def _validate_add_inputs(
    chunks: list[Chunk],
    embeddings: np.ndarray,
    dimension: int,
) -> np.ndarray | None:
    arr = np.asarray(embeddings, dtype=np.float32)

    if not chunks:
        if arr.size != 0:
            raise ValueError("embeddings must be empty when chunks are empty")
        return None

    if arr.ndim != 2:
        raise ValueError("embeddings must be 2D")

    if arr.shape[0] != len(chunks):
        raise ValueError("number of embeddings must match number of chunks")

    if arr.shape[1] != dimension:
        raise ValueError("embedding dimension mismatch")

    return np.ascontiguousarray(arr, dtype=np.float32)


def _validate_query_vector(query_embedding: np.ndarray, dimension: int) -> np.ndarray:
    query_vec = np.asarray(query_embedding, dtype=np.float32)

    if query_vec.ndim == 1:
        query_vec = query_vec.reshape(1, -1)
    elif query_vec.ndim != 2 or query_vec.shape[0] != 1:
        raise ValueError("query_embedding must have shape (D,) or (1, D)")

    if query_vec.shape[1] != dimension:
        raise ValueError("query embedding dimension mismatch")

    return np.ascontiguousarray(query_vec, dtype=np.float32)


class NumpyVectorStore:
    def __init__(self, dimension: int):
        if dimension <= 0:
            raise ValueError("Dimension should be greater than 0")

        self.dimension = dimension
        self._vectors: np.ndarray = np.empty((0, dimension), dtype=np.float32)
        self._chunks: list[Chunk] = []

    @property
    def size(self) -> int:
        return len(self._chunks)

    def add(self, chunks: list[Chunk], embeddings: np.ndarray) -> None:
        validated = _validate_add_inputs(chunks, embeddings, self.dimension)
        if validated is None:
            return

        if self._vectors.size == 0:
            self._vectors = validated
        else:
            self._vectors = np.vstack([self._vectors, validated])

        self._chunks.extend(chunks)

    def search(self, query_embedding: np.ndarray, top_k: int = 5) -> list[SearchResult]:
        if top_k < 1:
            raise ValueError("Top_k should be greater than or equal to 1")

        if self.size == 0:
            return []

        query_vec = _validate_query_vector(query_embedding, self.dimension)
        scores = self._vectors @ query_vec.reshape(-1)

        k = min(top_k, self.size)
        top_indices = np.argsort(scores)[::-1][:k]

        return [
            SearchResult(
                chunk=self._chunks[int(idx)],
                score=float(scores[int(idx)]),
                rank=rank,
            )
            for rank, idx in enumerate(top_indices, start=1)
        ]

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)

        np.save(directory / "vectors.npy", self._vectors)

        chunks_path = directory / "chunks.jsonl"
        with chunks_path.open("w", encoding="utf-8") as f:
            for chunk in self._chunks:
                f.write(chunk.model_dump_json() + "\n")

        meta = {
            "dimension": self.dimension,
            "backend": "numpy",
        }
        with (directory / "meta.json").open("w", encoding="utf-8") as f:
            json.dump(meta, f)

    def delete_by_doc_ids(self, doc_ids: set[str] | list[str]) -> int:
        target_ids = set(doc_ids)

        if not target_ids or self.size == 0:
            return 0

        keep_mask = np.array([c.doc_id not in target_ids for c in self._chunks], dtype = bool)

        if keep_mask.all():
            return 0

        removed = int((~keep_mask).sum())
        self._vectors = np.ascontiguousarray(
            self._vectors[keep_mask], dtype = np.float32
        ) if keep_mask.any() else np.empty(
            (0, self.dimension), dtype=np.float32
        )

        self._chunks = [
            c for c, keep in zip(self._chunks, keep_mask) if keep
        ]
        return removed

    @classmethod
    def load(cls, directory: Path) -> NumpyVectorStore:
        with (directory / "meta.json").open("r", encoding="utf-8") as f:
            meta = json.load(f)

        dimension = meta["dimension"]
        store = cls(dimension)
        store._vectors = np.asarray(
            np.load(directory / "vectors.npy"),
            dtype=np.float32,
        )

        if store._vectors.ndim != 2 or store._vectors.shape[1] != dimension:
            raise ValueError("NumPy vectors dimension mismatch")

        chunks_path = directory / "chunks.jsonl"
        with chunks_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    store._chunks.append(Chunk.model_validate_json(line))

        if store._vectors.shape[0] != len(store._chunks):
            raise ValueError("NumPy vectors and chunks count mismatch")

        return store


class FAISSVectorStore:
    def __init__(self, dimension: int):
        if dimension <= 0:
            raise ValueError("Dimension should be greater than 0")

        import faiss

        self.dimension = dimension
        self._faiss = faiss
        self._index = faiss.IndexFlatIP(dimension)
        self._chunks: list[Chunk] = []

    @property
    def size(self) -> int:
        return len(self._chunks)

    def add(self, chunks: list[Chunk], embeddings: np.ndarray) -> None:
        validated = _validate_add_inputs(chunks, embeddings, self.dimension)
        if validated is None:
            return

        self._index.add(validated)
        self._chunks.extend(chunks)

    def search(self, query_embedding: np.ndarray, top_k: int = 5) -> list[SearchResult]:
        if top_k < 1:
            raise ValueError("Top_k should be greater than or equal to 1")

        if self.size == 0:
            return []

        query_vec = _validate_query_vector(query_embedding, self.dimension)

        k = min(top_k, self.size)
        scores, indices = self._index.search(query_vec, k)

        results: list[SearchResult] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue

            results.append(
                SearchResult(
                    chunk=self._chunks[int(idx)],
                    score=float(score),
                    rank=len(results) + 1,
                )
            )

        return results

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)

        self._faiss.write_index(
            self._index,
            str(directory / "index.faiss"),
        )

        chunks_path = directory / "chunks.jsonl"
        with chunks_path.open("w", encoding="utf-8") as f:
            for chunk in self._chunks:
                f.write(chunk.model_dump_json() + "\n")

        meta = {
            "dimension": self.dimension,
            "backend": "faiss",
        }
        with (directory / "meta.json").open("w", encoding="utf-8") as f:
            json.dump(meta, f)

    def delete_by_doc_ids(self, doc_ids: set[str] | list[str]) -> int:
        target_ids = set(doc_ids)

        if not target_ids or self.size == 0:
            return 0

        keep_mask = np.array(
            [c.doc_id not in target_ids for c in self._chunks],
            dtype=bool
        )

        if keep_mask.all():
            return 0

        # Count chunks to be removed.
        removed = int((~keep_mask).sum())

        # Create a fresh empty FAISS index.
        new_index = self._faiss.IndexFlatIP(self.dimension)

        if keep_mask.any():
            kept_vectors = [
                self._index.reconstruct(i)
                for i, keep in enumerate(keep_mask)
                if keep
            ]

            kept_vectors = np.ascontiguousarray(
                np.vstack(kept_vectors),
                dtype=np.float32
            )

            new_index.add(kept_vectors)

            # Filter corresponding chunks.
        new_chunks = [
            c for c, keep in zip(self._chunks, keep_mask) if keep
        ]

        self._index = new_index
        self._chunks = new_chunks

        return removed

    @classmethod
    def load(cls, directory: Path) -> FAISSVectorStore:
        import faiss

        with (directory / "meta.json").open("r", encoding="utf-8") as f:
            meta = json.load(f)

        dimension = meta["dimension"]
        store = cls(dimension)
        store._index = faiss.read_index(str(directory / "index.faiss"))

        if store._index.d != dimension:
            raise ValueError("FAISS index dimension mismatch")

        chunks_path = directory / "chunks.jsonl"
        with chunks_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    store._chunks.append(Chunk.model_validate_json(line))

        if store._index.ntotal != len(store._chunks):
            raise ValueError("FAISS index and chunks count mismatch")

        return store