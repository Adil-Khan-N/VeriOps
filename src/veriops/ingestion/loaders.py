import hashlib
from pathlib import Path

from veriops.ingestion.models import Document

# File extensions supported by the ingestion pipeline.
SUPPORTED_EXTENSIONS = {
    ".md",
    ".markdown",
    ".txt",
    ".py",
    ".js",
    ".ts",
    ".jsx",
    ".tsx",
    ".java",
    ".c",
    ".cpp",
    ".h",
    ".hpp",
    ".go",
    ".rs",
    ".sh",
    ".yaml",
    ".yml",
    ".json",
    ".toml",
    ".sql",
}

# Directories that should not be ingested.
IGNORED_DIRS = {
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "node_modules",
    "dist",
    "build",
}

def get_doc_type(suffix: str)->str:
    if suffix in {".md", ".markdown"}:
        return "markdown"

    if suffix in {
        ".py", ".js", ".ts", ".jsx", ".tsx",
        ".java", ".c", ".cpp", ".h", ".hpp",
        ".go", ".rs", ".sh",
    }:
        return "code"

    return "text"

def load_file(path: Path, root: Path | None = None)->Document | None:
    """
    Load a single supported file into a Document.

    Returns None for unsupported extensions or empty files.
    """
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        return None

    raw_text = path.read_text(
        encoding="utf-8",
        errors="replace"
    )

    content = raw_text.replace("\r\n", "\n")
    if not content.strip():
        return None

    if root is not None:
        doc_id = path.relative_to(root).as_posix()
    else:
        doc_id = path.name

    title = path.stem # 6. Extract the filename without its extension.

    content_hash = hashlib.sha256(
        content.encode("utf-8")
    ).hexdigest()

    doc_type = get_doc_type(suffix)
    return Document(
        doc_id=doc_id,
        source_path=path.as_posix(),
        title=title,
        content=content,
        doc_type=doc_type,
        content_hash=content_hash,
        metadata={}
    )

def load_directory(root: Path)->list[Document]:
    """
    Load all supported files from a directory.

    Skips ignored directories and returns Documents
    sorted by doc_id for deterministic ordering.
    """

    # 1. Validate the root directory.
    if not root.exists():
        raise FileNotFoundError(
            f"Directory does not exist: {root}"
        )

    if not root.is_dir():
        raise NotADirectoryError(
            f"Path is not a directory: {root}"
        )

    documents = []

    for path in root.rglob("*"):
        # Skip directories and files inside ignored directories.
        if IGNORED_DIRS.intersection(path.parts):
            continue

        if not path.is_file():
            continue

        document = load_file(path, root=root)
        if document is None:
            continue

        documents.append(document)

    documents.sort(key=lambda doc: doc.doc_id)
    return documents