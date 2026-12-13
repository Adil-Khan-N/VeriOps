from veriops.ingestion.models import Chunk, Document


def chunk_text(
        text: str,
        chunk_size: int = 800,
        overlap: int = 150
)->list[tuple[int, int, str]]:

    # 1. Validate chunk_size and overlap.
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    if overlap < 0:
        raise ValueError("overlap cannot be negative")

    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    if not text.strip():
        return []

    step = chunk_size - overlap

    chunks = []
    start = 0

    while start < len(text):
        end = min(start + chunk_size, len(text))

        raw_chunk = text[start:end]
        cleaned_chunk = raw_chunk.strip()

        if cleaned_chunk:
            actual_start = start + len(raw_chunk) - len(raw_chunk.lstrip())
            actual_end = actual_start + len(cleaned_chunk)
            chunks.append(
                (actual_start, actual_end, cleaned_chunk)
            )

        if end >= len(text):
            break

        start += step

    return chunks

def chunk_document(
        document: Document,
        chunk_size: int = 800,
        overlap: int = 150
)->list[Chunk]:
    text_chunks = chunk_text(
        document.content,
        chunk_size=chunk_size,
        overlap=overlap
    )

    chunks = []

    for idx, (start_char, end_char, chunk_content) in enumerate(text_chunks):
        chunk = Chunk(
            chunk_id = f"{document.doc_id}::chunk_{idx}",
            doc_id = document.doc_id,
            chunk_index = idx,
            text=chunk_content,
            start_char=start_char,
            end_char=end_char,
            metadata={
                "source_path": document.source_path,
                "title": document.title,
                "doc_type": document.doc_type,
                **document.metadata
            }
        )

        chunks.append(chunk)

    return chunks

def chunk_documents(
    documents: list[Document],
    chunk_size: int = 800,
    overlap: int = 150
) -> list[Chunk]:
    """
    Convert multiple Documents into a flat list of Chunks.
    """

    all_chunks = []

    for document in documents:

        document_chunks = chunk_document(
            document,
            chunk_size=chunk_size,
            overlap=overlap
        )

        all_chunks.extend(document_chunks)

    return all_chunks