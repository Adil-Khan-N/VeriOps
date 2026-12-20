import sqlite3
from collections import Counter
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from veriops.ingestion.chunker import Chunk, chunk_documents
from veriops.ingestion.models import Document
from veriops.retrieval.embeddings import Embedder
from veriops.retrieval.vector_store import VectorStore


class SyncStats(BaseModel):
    model_config = ConfigDict(frozen = True)

    added_docs: int = 0
    modified_docs: int = 0
    deleted_docs: int = 0
    unchanged_docs: int = 0
    chunks_added: int = 0
    chunks_removed: int = 0

class SQLiteDocumentRegistry:
    def __init__(
            self,
            db_path: str | Path
    )->None:
        self._conn = sqlite3.connect(str(db_path))

        self._conn.execute("""
                CREATE TABLE IF NOT EXISTS doc_registry (
                    doc_id TEXT PRIMARY KEY,
                    content_hash TEXT NOT NULL,
                    chunk_count INTEGER NOT NULL,
                    updated_at TEXT NOT NULL
                )
            """)

        self._conn.commit()

    def get_all(self)->dict[str, str]:
        cursor = self._conn.execute("""
            SELECT doc_id, content_hash
            FROM doc_registry
        """)

        return dict(cursor.fetchall())

    def upsert_many(
            self,
            records: list[tuple[str, str, int]]
    )->None:
        now = datetime.now(UTC).isoformat()

        with self._conn:
            self._conn.executemany(
                """
                INSERT INTO doc_registry (
                    doc_id,
                    content_hash,
                    chunk_count,
                    updated_at
                )
                VALUES (?, ?, ?, ?)
                ON CONFLICT(doc_id) DO UPDATE SET
                    content_hash = excluded.content_hash,
                    chunk_count = excluded.chunk_count,
                    updated_at = excluded.updated_at
                """,
                [
                    (doc_id, content_hash, chunk_count, now)
                    for doc_id, content_hash, chunk_count in records
                ],
            )

    def get_chunk_counts(
            self,
            doc_ids: set[str],
        ) -> dict[str, int]:
            if not doc_ids:
                return {}
    
            placeholders = ",".join("?" for _ in doc_ids)
    
            cursor = self._conn.execute(
                f"""
                SELECT doc_id, chunk_count
                FROM doc_registry
                WHERE doc_id IN ({placeholders})
                """,
                tuple(doc_ids),
            )
    
            return dict(cursor.fetchall())

    def delete(
            self,
            doc_ids: set[str] | list[str]
    )->None:
        if not doc_ids:
            return 

        with self._conn:
            self._conn.executemany(
                "DELETE FROM doc_registry WHERE doc_id = ?",
                [(doc_id,) for doc_id in doc_ids],
            )

    def close(self)->None:
        self._conn.close()


class IncrementalSyncer:
    def __init__(
            self,
            registry: SQLiteDocumentRegistry,
            vector_store: VectorStore,
            embedder: Embedder,
            chunker: Callable[[list[Document]], list[Chunk]] | None = None
    ):
        self.registry = registry
        self.vector_store = vector_store
        self.embedder = embedder
        self.chunker = chunker or (
            lambda docs: chunk_documents(docs)
        )

    def sync(
            self,
            documents: list[Document]
    )->SyncStats:
        doc_ids = [doc.doc_id for doc in documents]

        if(len(doc_ids) != len(set(doc_ids))):
            raise ValueError(
                "Duplicate doc_ids found in input documents."
            )

        existing = self.registry.get_all()

        incoming = {
            doc.doc_id : doc
            for doc in documents
        }

        existing_ids = set(existing)
        incoming_ids = set(incoming)

        added_ids = incoming_ids - existing_ids
        deleted_ids = existing_ids - incoming_ids

        modified_ids = {
            doc_id
            for doc_id in incoming_ids & existing_ids
            if incoming[doc_id].content_hash != existing[doc_id]
        }

        unchanged_ids = (
            incoming_ids & existing_ids
        ) - modified_ids

        docs_to_index = [
            doc
            for doc in documents
            if doc.doc_id in added_ids | modified_ids
        ]

        ids_to_purge = deleted_ids | modified_ids

        chunks_removed = 0

        if ids_to_purge:
            chunks_removed = self.vector_store.delete_by_doc_ids(ids_to_purge)

        # 6. Remove old registry entries BEFORE re-indexing.
        # If indexing fails, the next sync will treat modified
        # documents as new and retry indexing them.
        ids_to_remove = deleted_ids | modified_ids

        old_chunk_counts = self.registry.get_chunk_counts(ids_to_remove)

        if ids_to_remove:
            self.registry.delete(ids_to_remove)

        new_chunks = self.chunker(docs_to_index)

        if new_chunks:
            embeddings = self.embedder.embed_texts(
                [chunk.text for chunk in new_chunks]
            )

            self.vector_store.add(
                new_chunks,
                embeddings,
            )

        # 9. Count chunks belonging to each document.
        chunk_counts = Counter(
            chunk.doc_id for chunk in new_chunks
        )

        # 10. Update registry ONLY after vector insertion succeeds.
        records = [
            (
                doc.doc_id,
                doc.content_hash,
                chunk_counts[doc.doc_id],
            )
            for doc in docs_to_index
        ]

        if records:
            self.registry.upsert_many(records)

        # 11. Return synchronization statistics.
        return SyncStats(
            added_docs=len(added_ids),
            modified_docs=len(modified_ids),
            deleted_docs=len(deleted_ids),
            unchanged_docs=len(unchanged_ids),
            chunks_added=len(new_chunks),
            chunks_removed = chunks_removed # Updated below if old counts are tracked.
        )

    