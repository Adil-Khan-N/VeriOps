from __future__ import annotations

import os
from typing import Any, Protocol, runtime_checkable

import numpy as np


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """
    Normalize 1D or 2D vectors along the last axis.

    Returns float32 vectors with unit L2 norm.
    Zero vectors remain zero.
    """
    vectors = np.asarray(vectors, dtype=np.float32)
    if vectors.ndim not in (1, 2):
        raise ValueError("vectors must be 1D or 2D")

    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    normalized = vectors / np.maximum(norms, 1e-12)
    return np.ascontiguousarray(normalized, dtype=np.float32)


@runtime_checkable
class Embedder(Protocol):
    @property
    def dimension(self) -> int:
        ...

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        ...

    def embed_query(self, query: str) -> np.ndarray:
        ...


class SentenceTransformerEmbedder:
    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    ):
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(
            model_name,
            device="cpu",
        )

        dim = self._model.get_embedding_dimension()
        if dim is None:
            raise ValueError(
                f"Model '{model_name}' does not define a fixed embedding dimension"
            )
        self._dimension: int = dim

    @property
    def dimension(self) -> int:
        return self._dimension

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, self.dimension), dtype=np.float32)

        vectors = self._model.encode(
            texts,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )

        return np.ascontiguousarray(vectors, dtype=np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        return self.embed_texts([query])[0]


class GeminiEmbedder:
    def __init__(
        self,
        model_name: str = "gemini-embedding-001",
        dimension: int = 768,
        api_key: str | None = None,
        client: Any | None = None,
    ):
        if dimension <= 0:
            raise ValueError("Dimension should be greater than 0")

        self.model_name = model_name
        self._dimension = dimension

        if client is not None:
            self._client = client
        else:
            from google import genai

            resolved_key = api_key or os.environ.get("GEMINI_API_KEY")
            if not resolved_key:
                raise ValueError("GEMINI_API_KEY must be set or passed via api_key")
            self._client = genai.Client(api_key=resolved_key)

    @property
    def dimension(self) -> int:
        return self._dimension

    def _embed(self, contents: list[str], task_type: str) -> np.ndarray:
        if not contents:
            return np.empty((0, self.dimension), dtype=np.float32)

        response = self._client.models.embed_content(
            model=self.model_name,
            contents=contents,
            config={
                "task_type": task_type,
                "output_dimensionality": self.dimension,
            },
        )

        raw = np.array(
            [item.values for item in response.embeddings],
            dtype=np.float32,
        )
        return l2_normalize(raw)

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        return self._embed(texts, task_type="RETRIEVAL_DOCUMENT")

    def embed_query(self, query: str) -> np.ndarray:
        return self._embed([query], task_type="RETRIEVAL_QUERY")[0]