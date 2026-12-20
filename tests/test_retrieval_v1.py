from types import SimpleNamespace
from typing import ClassVar

import numpy as np
import pytest

from veriops.ingestion.models import Chunk
from veriops.retrieval.embeddings import Embedder, GeminiEmbedder, l2_normalize
from veriops.retrieval.vector_store import NumpyVectorStore, VectorStore


# --------------------------------------------------
# 1. Fake Embedder & Fake GenAI Client
# --------------------------------------------------
class FakeEmbedder:
    VECTORS: ClassVar[dict[str, list[float]]] = {
        "query": [1.0, 0.0, 0.0],
        "best": [1.0, 0.0, 0.0],
        "middle": [0.8, 0.6, 0.0],
        "lowest": [0.0, 1.0, 0.0],
    }

    @property
    def dimension(self) -> int:
        return 3

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, self.dimension), dtype=np.float32)

        vectors = [self.VECTORS[text] for text in texts]
        return np.ascontiguousarray(vectors, dtype=np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        return self.embed_texts([query])[0]


class FakeGenAIModels:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def embed_content(self, model: str, contents: list[str], config: dict[str, object]):
        self.calls.append({"model": model, "contents": contents, "config": config})
        # Deliberately unnormalized vectors to verify l2_normalize runs.
        raw_vectors = [[3.0, 4.0, 0.0] for _ in contents]
        return SimpleNamespace(
            embeddings=[SimpleNamespace(values=vec) for vec in raw_vectors]
        )


class FakeGenAIClient:
    def __init__(self) -> None:
        self.models = FakeGenAIModels()


# --------------------------------------------------
# 2. Helper: Create test chunks
# --------------------------------------------------
def make_chunks() -> list[Chunk]:
    texts = ["best", "middle", "lowest"]

    return [
        Chunk(
            chunk_id=f"c{i + 1}",
            doc_id="d1",
            chunk_index=i,
            text=text,
            start_char=0,
            end_char=len(text),
        )
        for i, text in enumerate(texts)
    ]


# --------------------------------------------------
# 3. Test Protocols & Normalization
# --------------------------------------------------
def test_fake_embedder_satisfies_protocol():
    embedder = FakeEmbedder()
    assert isinstance(embedder, Embedder)


def test_numpy_vector_store_satisfies_protocol():
    store = NumpyVectorStore(dimension=3)
    assert isinstance(store, VectorStore)


def test_l2_normalize():
    vecs = np.array([[3.0, 4.0], [0.0, 0.0]], dtype=np.float32)
    normed = l2_normalize(vecs)
    assert normed[0] == pytest.approx([0.6, 0.8])
    assert normed[1] == pytest.approx([0.0, 0.0])


def test_gemini_embedder_with_fake_client():
    fake_client = FakeGenAIClient()
    embedder = GeminiEmbedder(dimension=3, client=fake_client)

    assert isinstance(embedder, Embedder)
    assert embedder.dimension == 3

    doc_vecs = embedder.embed_texts(["doc one", "doc two"])
    assert doc_vecs.shape == (2, 3)
    assert doc_vecs[0] == pytest.approx([0.6, 0.8, 0.0])
    assert fake_client.models.calls[0]["config"] == {
        "task_type": "RETRIEVAL_DOCUMENT",
        "output_dimensionality": 3,
    }

    query_vec = embedder.embed_query("search query")
    assert query_vec.shape == (3,)
    assert query_vec == pytest.approx([0.6, 0.8, 0.0])
    assert fake_client.models.calls[1]["config"] == {
        "task_type": "RETRIEVAL_QUERY",
        "output_dimensionality": 3,
    }


# --------------------------------------------------
# 4. Test add() and search()
# --------------------------------------------------
def test_add_and_search_top_k_descending_scores():
    embedder = FakeEmbedder()
    chunks = make_chunks()

    embeddings = embedder.embed_texts([chunk.text for chunk in chunks])

    store = NumpyVectorStore(dimension=embedder.dimension)
    store.add(chunks, embeddings)
    assert store.size == 3

    query_vector = embedder.embed_query("query")
    results = store.search(query_vector, top_k=3)

    assert len(results) == 3
    assert [r.chunk.chunk_id for r in results] == ["c1", "c2", "c3"]

    scores = [r.score for r in results]
    assert scores == pytest.approx([1.0, 0.8, 0.0])
    assert scores == sorted(scores, reverse=True)
    assert [r.rank for r in results] == [1, 2, 3]


# --------------------------------------------------
# 5. Test empty index and top_k > size
# --------------------------------------------------
def test_empty_index_returns_empty_list():
    store = NumpyVectorStore(dimension=3)
    query = np.array([1.0, 0.0, 0.0], dtype=np.float32)

    results = store.search(query)
    assert results == []


def test_top_k_greater_than_size():
    embedder = FakeEmbedder()
    chunks = make_chunks()

    embeddings = embedder.embed_texts([chunk.text for chunk in chunks])

    store = NumpyVectorStore(dimension=3)
    store.add(chunks, embeddings)

    results = store.search(embedder.embed_query("query"), top_k=10)

    assert len(results) == 3
    assert all(r.chunk is not None for r in results)
    assert [r.rank for r in results] == [1, 2, 3]


# --------------------------------------------------
# 6. Test invalid inputs
# --------------------------------------------------
def test_mismatched_chunk_and_embedding_count():
    store = NumpyVectorStore(dimension=3)
    chunks = make_chunks()
    embeddings = np.array([[1.0, 0.0, 0.0]], dtype=np.float32)

    with pytest.raises(ValueError):
        store.add(chunks, embeddings)


def test_wrong_embedding_dimension():
    store = NumpyVectorStore(dimension=3)
    chunks = make_chunks()
    embeddings = np.array(
        [
            [1.0, 0.0],
            [0.0, 1.0],
            [0.5, 0.5],
        ],
        dtype=np.float32,
    )

    with pytest.raises(ValueError):
        store.add(chunks, embeddings)


@pytest.mark.parametrize("top_k", [0, -1, -5])
def test_invalid_top_k(top_k):
    store = NumpyVectorStore(dimension=3)
    query = np.array([1.0, 0.0, 0.0], dtype=np.float32)

    with pytest.raises(ValueError):
        store.search(query, top_k=top_k)


# --------------------------------------------------
# 7. Test save() and load()
# --------------------------------------------------
def test_save_load_preserves_chunks_and_scores(tmp_path):
    embedder = FakeEmbedder()
    chunks = make_chunks()

    embeddings = embedder.embed_texts([chunk.text for chunk in chunks])

    store = NumpyVectorStore(dimension=3)
    store.add(chunks, embeddings)

    query = embedder.embed_query("query")
    original_results = store.search(query, top_k=3)

    store.save(tmp_path)
    loaded_store = NumpyVectorStore.load(tmp_path)

    assert loaded_store.size == store.size
    assert loaded_store.dimension == store.dimension
    assert loaded_store._chunks == store._chunks

    loaded_results = loaded_store.search(query, top_k=3)
    assert len(loaded_results) == len(original_results)

    original_scores = [r.score for r in original_results]
    loaded_scores = [r.score for r in loaded_results]

    assert loaded_scores == pytest.approx(original_scores)
    assert [r.chunk.chunk_id for r in loaded_results] == [
        r.chunk.chunk_id for r in original_results
    ]
    assert [r.rank for r in loaded_results] == [1, 2, 3]

# --------------------------------------------------
# 8. Test delete_by_doc_ids()
# --------------------------------------------------

def make_two_doc_store() -> NumpyVectorStore:
    """Create a store with 2 documents, each containing 2 chunks."""
    embedder = FakeEmbedder()

    chunks = [
        Chunk(
            chunk_id="c1",
            doc_id="d1",
            chunk_index=0,
            text="best",
            start_char=0,
            end_char=4,
        ),
        Chunk(
            chunk_id="c2",
            doc_id="d1",
            chunk_index=1,
            text="middle",
            start_char=0,
            end_char=6,
        ),
        Chunk(
            chunk_id="c3",
            doc_id="d2",
            chunk_index=0,
            text="lowest",
            start_char=0,
            end_char=6,
        ),
        Chunk(
            chunk_id="c4",
            doc_id="d2",
            chunk_index=1,
            text="best",
            start_char=0,
            end_char=4,
        ),
    ]

    embeddings = embedder.embed_texts([c.text for c in chunks])

    store = NumpyVectorStore(dimension=3)
    store.add(chunks, embeddings)

    return store


def test_delete_one_doc_out_of_two():
    store = make_two_doc_store()

    assert store.size == 4

    removed = store.delete_by_doc_ids({"d1"})

    # Two chunks belonging to d1 should be deleted.
    assert removed == 2

    # Only d2 chunks should remain.
    assert store.size == 2
    assert [c.doc_id for c in store._chunks] == ["d2", "d2"]
    assert [c.chunk_id for c in store._chunks] == ["c3", "c4"]

    # Embeddings must remain aligned with the retained chunks.
    expected_embeddings = np.array(
        [
            [0.0, 1.0, 0.0],  # lowest
            [1.0, 0.0, 0.0],  # best
        ],
        dtype=np.float32,
    )

    assert store._vectors == pytest.approx(expected_embeddings)


def test_delete_nonexistent_doc():
    store = make_two_doc_store()

    original_chunks = list(store._chunks)
    original_vectors = store._vectors.copy()

    removed = store.delete_by_doc_ids({"d999"})

    # Nothing should be deleted.
    assert removed == 0

    # Store should remain unchanged.
    assert store.size == 4
    assert store._chunks == original_chunks
    assert store._vectors == pytest.approx(original_vectors)


def test_delete_all_docs():
    store = make_two_doc_store()

    assert store.size == 4

    removed = store.delete_by_doc_ids({"d1", "d2"})

    # All four chunks should be deleted.
    assert removed == 4

    # Store should now be completely empty.
    assert store.size == 0
    assert store._chunks == []

    # Empty vector matrix should retain its 2D shape.
    assert store._vectors.shape == (0, store.dimension)
    assert store._vectors.dtype == np.float32