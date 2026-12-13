from pathlib import Path

import pytest
from pydantic import ValidationError

from veriops.ingestion.chunker import (
    chunk_document,
    chunk_text,
)
from veriops.ingestion.loaders import load_directory
from veriops.ingestion.models import Chunk, Document


def test_load_directory(tmp_path):
    # Create directory structure.
    (tmp_path / "docs").mkdir()
    (tmp_path / "scripts").mkdir()
    (tmp_path / ".git").mkdir()
    (tmp_path / ".venv").mkdir()

    # Create supported files.
    (tmp_path / "docs" / "redis.md").write_text(
        "Redis documentation",
        encoding="utf-8"
    )

    (tmp_path / "docs" / "notes.txt").write_text(
        "Some notes",
        encoding="utf-8"
    )

    (tmp_path / "scripts" / "main.py").write_text(
        "print('Hello')",
        encoding="utf-8"
    )

    # Create files that should be ignored.
    (tmp_path / ".git" / "secret.md").write_text(
        "Git secret",
        encoding="utf-8"
    )

    (tmp_path / ".venv" / "package.md").write_text(
        "Virtual environment file",
        encoding="utf-8"
    )

    (tmp_path / "image.png").write_bytes(b"fake image")

    # Create an empty file.
    (tmp_path / "empty.txt").write_text(
        "",
        encoding="utf-8"
    )

    # Create a file with Windows line endings.
    (tmp_path / "docs" / "windows.md").write_bytes(
        b"Line 1\r\nLine 2\r\nLine 3"
    )

    documents = load_directory(tmp_path)
    doc_ids = [doc.doc_id for doc in documents]

    assert len(documents) == 4
    assert doc_ids == [
        "docs/notes.txt",
        "docs/redis.md",
        "docs/windows.md",
        "scripts/main.py",
    ]

    # Check POSIX-style paths.
    for doc_id in doc_ids:
        assert "\\" not in doc_id

    # Check ignored files were not loaded.
    assert ".git" not in str(doc_ids)
    assert ".venv" not in str(doc_ids)
    assert "image.png" not in doc_ids
    assert "empty.txt" not in doc_ids

    windows_doc = next(
        doc for doc in documents
        if doc.doc_id == "docs/windows.md"
    )

    assert windows_doc.content == "Line 1\nLine 2\nLine 3"
    assert "\r\n" not in windows_doc.content

def test_directory_missing_path(tmp_path: Path):
    missing_path = tmp_path / "does_not_exist"

    with pytest.raises(FileNotFoundError):
        load_directory(missing_path)

def test_load_directory_path_is_file(tmp_path: Path):
    file_path = tmp_path / "file.txt"
    file_path.write_text("Hello", encoding="utf-8")

    with pytest.raises(NotADirectoryError):
        load_directory(file_path)


# ============================================================
# 3. Test chunk_text parameter validation
# ============================================================

@pytest.mark.parametrize(
    "chunk_size, overlap",
    [
        (100, 100),   # overlap == chunk_size
        (100, 101),   # overlap > chunk_size
        (0, 0),       # zero chunk_size
        (-1, 0),      # negative chunk_size
        (100, -1),    # negative overlap
    ]
)
def test_chunk_text_invalid_parameters(
    chunk_size: int,
    overlap: int
):
    with pytest.raises(ValueError):
        chunk_text(
            "Hello World",
            chunk_size=chunk_size,
            overlap=overlap
        )

# ============================================================
# 4. Test chunking behavior and deterministic IDs
# ============================================================

def test_chunk_text_deterministic_overlap():
    text = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

    chunks = chunk_text(
        text,
        chunk_size=10,
        overlap=3
    )

    # Expected windows:
    # [0:10]  ABCDEFGHIJ
    # [7:17]  HIJKLMNOPQ
    # [14:24] OPQRSTUVWX
    # [21:26] VWXYZ

    assert len(chunks) == 4

    # Verify exact overlap.
    for i in range(len(chunks) - 1):
        current_chunk = chunks[i][2]
        next_chunk = chunks[i + 1][2]

        assert current_chunk[-3:] == next_chunk[:3]

    # Verify positions refer to original text.
    for start, end, content in chunks:
        assert text[start:end] == content

def test_chunk_document_deterministic_ids():
    document = Document(
        doc_id="docs/redis.md",
        source_path="docs/redis.md",
        title="redis",
        content="ABCDEFGHIJKLMNOPQRSTUVWXYZ",
        content_hash="abc123",
        doc_type="markdown",
        metadata={}
    )

    chunks = chunk_document(
        document,
        chunk_size=10,
        overlap=3
    )

    expected_ids = [
        "docs/redis.md::chunk_0",
        "docs/redis.md::chunk_1",
        "docs/redis.md::chunk_2",
        "docs/redis.md::chunk_3",
    ]

    actual_ids = [
        chunk.chunk_id for chunk in chunks
    ]

    assert actual_ids == expected_ids

    # Run again to verify reproducibility.
    chunks_again = chunk_document(
        document,
        chunk_size=10,
        overlap=3
    )

    assert [
        chunk.chunk_id for chunk in chunks_again
    ] == expected_ids


def test_no_duplicate_tail_chunks():
    text = "A" * 100

    chunks = chunk_text(
        text,
        chunk_size=80,
        overlap=20
    )

    # Expected:
    # Chunk 0: [0:80]
    # Chunk 1: [60:100]

    assert len(chunks) == 2

    assert chunks[0][0] == 0
    assert chunks[0][1] == 80

    assert chunks[1][0] == 60
    assert chunks[1][1] == 100

    # Last chunk must end exactly at document length.
    assert chunks[-1][1] == len(text)


# ============================================================
# 5. Test Chunk schema validation
# ============================================================

@pytest.mark.parametrize(
    "start_char, end_char",
    [
        (10, 10),  # Equal positions
        (10, 5),   # End before start
    ]
)
def test_chunk_rejects_invalid_character_positions(
    start_char: int,
    end_char: int
):
    with pytest.raises(ValidationError):
        Chunk(
            chunk_id="docs/redis.md::chunk_0",
            doc_id="docs/redis.md",
            chunk_index=0,
            text="Redis documentation",
            start_char=start_char,
            end_char=end_char,
            metadata={}
        )
