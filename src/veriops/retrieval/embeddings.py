from __future__ import annotations

import os
import time
from collections.abc import Callable, Sequence
from typing import Any, Protocol, runtime_checkable

import httpx
import numpy as np

from veriops.adapters.key_pool import APIKeyPool, NoActiveAPIKeysError

try:
    import httpx2
except ImportError:  # pragma: no cover - optional runtime transport used by google-genai
    httpx2 = None  # type: ignore[assignment]

_EMBED_TRANSIENT_ERRORS: tuple[type[Exception], ...] = tuple(
    cls
    for cls in (
        TimeoutError,
        OSError,
        httpx.TimeoutException,
        httpx.RequestError,
        getattr(httpx2, "TimeoutException", None),
        getattr(httpx2, "RequestError", None),
    )
    if cls is not None
)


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
        api_keys: Sequence[str] | None = None,
        client: Any | None = None,
        cooldown_s: float = 61.0,
        max_cooldown_cycles: int = 2,
        sleep: Callable[[float], None] = time.sleep,
    ):
        if dimension <= 0:
            raise ValueError("Dimension should be greater than 0")

        self.model_name = model_name
        self._dimension = dimension
        self._max_cooldown_cycles = max_cooldown_cycles
        self._sleep = sleep

        if client is not None:
            self._clients = [client]
            self._pool = APIKeyPool(["injected"], cooldown_s=cooldown_s)
        else:
            from google import genai

            raw_keys = list(api_keys or [])
            if not raw_keys:
                raw_env = api_key or os.environ.get("GEMINI_API_KEY", "")
                raw_keys = [k.strip() for k in raw_env.split(",") if k.strip()]

            if not raw_keys:
                raise ValueError(
                    "GEMINI_API_KEY must be set or passed via api_key/api_keys"
                )
            self._pool = APIKeyPool(raw_keys, cooldown_s=cooldown_s)
            self._clients = [genai.Client(api_key=key) for key in raw_keys]

    @property
    def dimension(self) -> int:
        return self._dimension

    def _embed(self, contents: list[str], task_type: str) -> np.ndarray:
        if not contents:
            return np.empty((0, self.dimension), dtype=np.float32)

        from google.genai.errors import APIError

        max_attempts = len(self._clients) * (1 + self._max_cooldown_cycles) + 4
        last_error: Exception | None = None
        response = None
        transient_failures = 0

        for _ in range(max_attempts):
            try:
                idx, _ = self._pool.acquire_sync(sleep=self._sleep)
            except NoActiveAPIKeysError as exc:
                if last_error is not None:
                    raise last_error from exc
                raise

            try:
                response = self._clients[idx].models.embed_content(
                    model=self.model_name,
                    contents=contents,
                    config={
                        "task_type": task_type,
                        "output_dimensionality": self.dimension,
                    },
                )
                break
            except APIError as exc:
                if exc.code == 429:
                    last_error = exc
                    self._pool.mark_rate_limited(idx)
                    continue
                if exc.code in (401, 403):
                    last_error = exc
                    if self._pool.mark_disabled(idx) == 0:
                        raise
                    continue
                raise
            except _EMBED_TRANSIENT_ERRORS as exc:
                last_error = exc
                transient_failures += 1
                if transient_failures > 4:
                    raise
                self._sleep(min(8.0, 0.5 * (2 ** (transient_failures - 1))))
                continue

        if response is None:
            assert last_error is not None
            raise last_error

        raw = np.array(
            [item.values for item in response.embeddings],
            dtype=np.float32,
        )
        return l2_normalize(raw)

    def embed_texts(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        """Batch-embed documents safely under Gemini's 100-item batch limit."""
        if not texts:
            return np.empty((0, self.dimension), dtype=np.float32)

        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")

        batches = [
            self._embed(
                texts[i : i + batch_size],
                task_type="RETRIEVAL_DOCUMENT",
            )
            for i in range(0, len(texts), batch_size)
        ]
        return np.ascontiguousarray(np.vstack(batches), dtype=np.float32)

    def embed_queries(self, queries: list[str], batch_size: int = 32) -> np.ndarray:
        """Batch-embed retrieval queries with task_type=RETRIEVAL_QUERY."""
        if not queries:
            return np.empty((0, self.dimension), dtype=np.float32)

        batches = [
            self._embed(
                queries[i : i + batch_size],
                task_type="RETRIEVAL_QUERY",
            )
            for i in range(0, len(queries), batch_size)
        ]
        return np.ascontiguousarray(np.vstack(batches), dtype=np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        return self._embed([query], task_type="RETRIEVAL_QUERY")[0]