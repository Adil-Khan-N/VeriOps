import re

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


def split_markdown_sections(text: str)->list[tuple[str, str]]:
    heading_pattern = re.compile(r"^#{1,6}\s+(.+)$")

    sections: list[tuple[str, str]] = []
    heading_stack: list[tuple[int, str]] = []
    current_body: list[str] = []

    def flush_section()->None:
        if not current_body:
            return

        title = " > ".join(title for _, title in heading_stack)
        section_title = title or "Introduction"

        sections.append((section_title, "\n".join(current_body).strip()))
        current_body.clear()

    for line in text.splitlines():
        match = heading_pattern.match(line)

        if match:
            flush_section()

            heading_level = len(line) - len(line.lstrip("#"))
            heading_title = match.group(1).strip()

            # Remove headings at the same or deeper level.
            while heading_stack and heading_stack[-1][0] >= heading_level:
                heading_stack.pop()

            heading_stack.append((heading_level, heading_title))

        else:
            current_body.append(line)


    flush_section()
    return sections

def contextual_chunk_document(
    document: Document,
    chunk_size: int = 800,
    overlap: int = 150,
) -> list[Chunk]:
    """Create context-enriched chunks from a document.

    Markdown documents are split by section before chunking.
    Code and text documents are chunked as a single body.

    Each chunk receives a deterministic, contiguous ID.
    """
    chunks: list[Chunk] = []

    base_metadata = {
        "source_path": document.source_path,
        "title": document.title,
        "doc_type": document.doc_type,
        **document.metadata,
    }

    if document.doc_type == "markdown":
        sections = split_markdown_sections(document.content)

        for section, body in sections:
            section_chunks = chunk_text(
                body,
                chunk_size=chunk_size,
                overlap=overlap,
            )

            for start, end, chunk_content in section_chunks:
                idx = len(chunks)

                context = (
                    f"[File: {document.doc_id} | Section: {section}]\n"
                )

                chunks.append(
                    Chunk(
                        chunk_id=f"{document.doc_id}::chunk_{idx}",
                        doc_id=document.doc_id,
                        chunk_index=idx,
                        text=context + chunk_content,
                        start_char=start,
                        end_char=end,
                        metadata={
                            **base_metadata,
                            "section": section,
                        },
                    )
                )

    else:
        text_chunks = chunk_text(
            document.content,
            chunk_size=chunk_size,
            overlap=overlap,
        )

        for start, end, chunk_content in text_chunks:
            idx = len(chunks)

            context = (
                f"[File: {document.doc_id} | Title: {document.title}]\n"
            )

            chunks.append(
                Chunk(
                    chunk_id=f"{document.doc_id}::chunk_{idx}",
                    doc_id=document.doc_id,
                    chunk_index=idx,
                    text=context + chunk_content,
                    start_char=start,
                    end_char=end,
                    metadata=base_metadata,
                )
            )

    return chunks

def contextual_chunk_documents(
    documents: list[Document],
    chunk_size: int = 800,
    overlap: int = 150,
) -> list[Chunk]:
    """Create contextual chunks from multiple documents.

    Preserves document order and chunk order within each document.
    """
    chunks: list[Chunk] = []

    for document in documents:
        chunks.extend(
            contextual_chunk_document(
                document,
                chunk_size=chunk_size,
                overlap=overlap,
            )
        )

    return chunks
