from collections.abc import Callable

import numpy as np
import pytest

from veriops.ingestion.models import Chunk, Document
from veriops.ingestion.sync import IncrementalSyncer, SQLiteDocumentRegistry
from veriops.retrieval.vector_store import NumpyVectorStore

# --------------------------------------------------
# 1. Fake Embedder
# --------------------------------------------------

class FakeEmbedder:
    def __init__(self) -> None:
        self.dimension = 3
        self.embed_calls: list[list[str]] = []
        self.fail_next = False

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        self.embed_calls.append(list(texts))

        if self.fail_next:
            self.fail_next = False
            raise RuntimeError("Simulated embedding failure")

        # Deterministic embeddings: one 3D vector per text.
        return np.array(
            [
                [float(i + 1), 1.0, 0.5]
                for i in range(len(texts))
            ],
            dtype=np.float32,
        )

    def embed_query(self, query: str) -> np.ndarray:
        return self.embed_texts([query])[0]


# --------------------------------------------------
# 2. Helpers
# --------------------------------------------------

def make_document(
    doc_id: str,
    content: str,
    content_hash: str | None = None,
) -> Document:
    return Document(
        doc_id=doc_id,
        source_path=f"{doc_id}.txt",
        title=doc_id,
        content=content,
        doc_type="text",
        content_hash=content_hash or content,
        metadata={},
    )


def make_chunker() -> Callable[[list[Document]], list[Chunk]]:
    """
    Split document content using '|'.

    Example:
        'chunk_a|chunk_b|chunk_c'
        -> 3 chunks

    This gives us deterministic control over chunk counts.
    """

    def chunker(documents: list[Document]) -> list[Chunk]:
        chunks = []

        for doc in documents:
            parts = doc.content.split("|")

            for index, part in enumerate(parts):
                chunks.append(
                    Chunk(
                        chunk_id=f"{doc.doc_id}::chunk_{index}",
                        doc_id=doc.doc_id,
                        chunk_index=index,
                        text=part,
                        start_char=0,
                        end_char=len(part),
                        metadata={
                            "source_path": doc.source_path,
                        },
                    )
                )

        return chunks

    return chunker


@pytest.fixture
def sync_env(tmp_path):
    registry = SQLiteDocumentRegistry(
        tmp_path / "documents.db"
    )
    vector_store = NumpyVectorStore(dimension=3)
    embedder = FakeEmbedder()

    syncer = IncrementalSyncer(
        registry=registry,
        vector_store=vector_store,
        embedder=embedder,
        chunker=make_chunker(),
    )

    yield syncer, registry, vector_store, embedder

    registry.close()


def make_initial_documents() -> list[Document]:
    return [
        make_document("doc_1", "a|b|c"),
        make_document("doc_2", "d|e|f"),
        make_document("doc_3", "g|h|i"),
    ]


def get_chunk_ids(vector_store: NumpyVectorStore) -> set[str]:
    return {
        chunk.chunk_id
        for chunk in vector_store._chunks
    }


# --------------------------------------------------
# 3. Initial sync + idempotent no-op sync
# --------------------------------------------------

def test_initial_sync_and_idempotent_noop(sync_env):
    syncer, registry, vector_store, embedder = sync_env

    documents = make_initial_documents()

    # First synchronization.
    stats = syncer.sync(documents)

    assert stats.added_docs == 3
    assert stats.modified_docs == 0
    assert stats.deleted_docs == 0
    assert stats.unchanged_docs == 0

    assert stats.chunks_added == 9
    assert stats.chunks_removed == 0

    assert vector_store.size == 9
    assert len(embedder.embed_calls) == 1

    assert registry.get_all() == {
        "doc_1": "a|b|c",
        "doc_2": "d|e|f",
        "doc_3": "g|h|i",
    }

    # Second synchronization with exactly the same documents.
    stats = syncer.sync(documents)

    assert stats.added_docs == 0
    assert stats.modified_docs == 0
    assert stats.deleted_docs == 0
    assert stats.unchanged_docs == 3

    assert stats.chunks_added == 0
    assert stats.chunks_removed == 0

    # Critical: no unnecessary embedding call.
    assert len(embedder.embed_calls) == 1

    # Vector store must remain unchanged.
    assert vector_store.size == 9


# --------------------------------------------------
# 4. Modified shrinking document (ghost-chunk prevention)
# --------------------------------------------------

def test_modified_shrinking_document_removes_old_chunks(sync_env):
    syncer, registry, vector_store, embedder = sync_env

    documents = make_initial_documents()

    # Initial indexing: 3 documents, 3 chunks each.
    syncer.sync(documents)

    assert vector_store.size == 9
    assert len(embedder.embed_calls) == 1

    # Modify doc_1 from 3 chunks to 1 chunk.
    modified_documents = [
        make_document(
            "doc_1",
            "replacement",
            content_hash="new_hash",
        ),
        documents[1],
        documents[2],
    ]

    stats = syncer.sync(modified_documents)

    assert stats.added_docs == 0
    assert stats.modified_docs == 1
    assert stats.deleted_docs == 0
    assert stats.unchanged_docs == 2

    # Three old chunks removed, one new chunk added.
    assert stats.chunks_removed == 3
    assert stats.chunks_added == 1

    # Other two documents were not re-embedded.
    assert len(embedder.embed_calls) == 2
    assert embedder.embed_calls[1] == ["replacement"]

    # 6 remaining chunks from doc_2/doc_3 + 1 new chunk.
    assert vector_store.size == 7

    chunk_ids = get_chunk_ids(vector_store)

    assert "doc_1::chunk_0" in chunk_ids

    # Ghost-chunk prevention:
    # Old chunk_1 and chunk_2 must not survive.
    assert "doc_1::chunk_1" not in chunk_ids
    assert "doc_1::chunk_2" not in chunk_ids

    # Other documents remain untouched.
    assert "doc_2::chunk_0" in chunk_ids
    assert "doc_2::chunk_1" in chunk_ids
    assert "doc_2::chunk_2" in chunk_ids

    assert "doc_3::chunk_0" in chunk_ids
    assert "doc_3::chunk_1" in chunk_ids
    assert "doc_3::chunk_2" in chunk_ids

    assert registry.get_all()["doc_1"] == "new_hash"


# --------------------------------------------------
# 5. Deleted document
# --------------------------------------------------

def test_deleted_document_removes_vectors_and_registry(sync_env):
    syncer, registry, vector_store, embedder = sync_env

    documents = make_initial_documents()

    syncer.sync(documents)

    assert vector_store.size == 9
    assert "doc_3" in registry.get_all()

    # doc_3 is no longer present in the incoming documents.
    remaining_documents = documents[:2]

    stats = syncer.sync(remaining_documents)

    assert stats.deleted_docs == 1
    assert stats.added_docs == 0
    assert stats.modified_docs == 0
    assert stats.unchanged_docs == 2

    # No new embedding should be necessary.
    assert len(embedder.embed_calls) == 1

    # doc_3 vectors must be removed.
    chunk_ids = get_chunk_ids(vector_store)

    assert not any(
        chunk_id.startswith("doc_3::")
        for chunk_id in chunk_ids
    )

    assert vector_store.size == 6

    # Registry must no longer contain doc_3.
    assert "doc_3" not in registry.get_all()

    assert set(registry.get_all()) == {
        "doc_1",
        "doc_2",
    }


# --------------------------------------------------
# 6. Crash safety and retry
# --------------------------------------------------

def test_modified_document_retried_after_embedding_failure(sync_env):
    syncer, registry, vector_store, embedder = sync_env

    documents = make_initial_documents()

    # First, index everything successfully.
    syncer.sync(documents)

    assert vector_store.size == 9

    # Modify doc_1.
    modified_documents = [
        make_document(
            "doc_1",
            "new_content",
            content_hash="new_hash",
        ),
        documents[1],
        documents[2],
    ]

    # Simulate embedding failure during modified-document indexing.
    embedder.fail_next = True

    with pytest.raises(
        RuntimeError,
        match="Simulated embedding failure",
    ):
        syncer.sync(modified_documents)

    # The old registry entry must have been deleted BEFORE embedding.
    assert "doc_1" not in registry.get_all()

    # Other documents should remain registered.
    assert "doc_2" in registry.get_all()
    assert "doc_3" in registry.get_all()

    # Old vectors for doc_1 should also have been purged.
    chunk_ids = get_chunk_ids(vector_store)

    assert not any(
        chunk_id.startswith("doc_1::")
        for chunk_id in chunk_ids
    )

    # Retry the exact same input.
    retry_stats = syncer.sync(modified_documents)

    # Since doc_1 was removed from the registry,
    # it must now be treated as a new document.
    assert retry_stats.added_docs == 1
    assert retry_stats.modified_docs == 0
    assert retry_stats.unchanged_docs == 2

    # Initial embedding + failed embedding + successful retry.
    assert len(embedder.embed_calls) == 3

    # Verify the failed document was actually re-embedded.
    assert embedder.embed_calls[-1] == ["new_content"]

    # New vectors should now exist.
    chunk_ids = get_chunk_ids(vector_store)

    assert "doc_1::chunk_0" in chunk_ids
    assert registry.get_all()["doc_1"] == "new_hash"

    # Final vector count: 1 + 3 + 3.
    assert vector_store.size == 7
