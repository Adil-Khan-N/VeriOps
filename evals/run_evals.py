
from __future__ import annotations

import asyncio
import hashlib
import json
from datetime import datetime
from pathlib import Path
from statistics import mean
from typing import Literal

import numpy as np
from pydantic import BaseModel

from veriops.adapters.base import LLMError
from veriops.adapters.key_pool import RotatingGeminiClient
from veriops.adapters.retry import RetryingLLMClient, RetryPolicy
from veriops.config import get_settings
from veriops.ingestion.chunker import chunk_documents
from veriops.ingestion.loaders import load_directory
from veriops.observability.cache import (
    CachedLLMClient,
    SQLiteResponseCache,
)
from veriops.retrieval.embeddings import GeminiEmbedder
from veriops.retrieval.vector_store import NumpyVectorStore
from veriops.workflows.rag_qa import RAGPipeline

# ============================================================
# 1. Configuration
# ============================================================

REPO_ROOT = Path(__file__).resolve().parents[1]
KB_DIR = REPO_ROOT / "sample_kb"
GOLDEN_DATASET = REPO_ROOT / "evals" / "golden_v1.jsonl"
INDEX_DIR = REPO_ROOT / ".veriops_eval_index"
CACHE_DB = REPO_ROOT / ".veriops_eval_cache.sqlite"
RESULTS_DIR = REPO_ROOT / "docs"
RESULTS_MD = RESULTS_DIR / "RESULTS.md"
RESULTS_JSON = RESULTS_DIR / "v1_results.json"

CHUNK_SIZE = 800
CHUNK_OVERLAP = 150

EMBEDDING_MODEL = "gemini-embedding-001"
EMBEDDING_DIMENSION = 768

LLM_MODEL = "gemini-3.5-flash"

TOP_K = 5
MIN_SCORE = 0.20

MAX_CONCURRENCY = 2


# ============================================================
# 2. Evaluation models
# ============================================================

class GoldenCase(BaseModel):
    case_id: str
    query: str
    expected_doc_ids: list[str]
    expected_keywords: list[str]

    should_abstain: bool = False

    category: Literal[
        "factual",
        "error_code",
        "code_lookup",
        "unanswerable",
    ]


class CaseEvalResult(BaseModel):
    case_id: str
    category: str

    should_abstain: bool
    abstained: bool

    recall_at_k: float | None = None
    reciprocal_rank: float | None = None
    keyword_hit_rate: float | None = None

    citation_valid: bool

    latency_ms: float
    total_tokens: int


class EvalSummary(BaseModel):
    total_cases: int
    answerable_cases: int
    unanswerable_cases: int

    recall_at_k: float
    mrr: float
    avg_keyword_hit_rate: float

    abstention_accuracy: float
    false_abstention_rate: float
    citation_validity_rate: float

    avg_latency_ms: float
    total_tokens: int


# ============================================================
# 3. Load golden dataset
# ============================================================

def load_golden_dataset(path: Path) -> list[GoldenCase]:
    """
    Supports either:
      1. A JSON array of cases.
      2. A JSON object containing a "cases" array.
      3. JSONL, with one case per line.
    """

    if not path.exists():
        raise FileNotFoundError(
            f"Golden dataset not found: {path}"
        )

    content = path.read_text(encoding="utf-8").strip()

    if not content:
        return []

    try:
        data = json.loads(content)

        if isinstance(data, dict):
            if "cases" in data:
                data = data["cases"]
            elif "case" in data:
                data = data["case"]
            else:
                data = [data]

        if not isinstance(data, list):
            raise TypeError(
                "Golden dataset must contain a list of cases."
            )

    except json.JSONDecodeError:
        # Try JSONL format.
        data = [
            json.loads(line)
            for line in content.splitlines()
            if line.strip()
        ]

    return [GoldenCase.model_validate(item) for item in data]


# ============================================================
# 4. Evaluation metrics
# ============================================================

def compute_recall_at_k(
    retrieved_doc_ids: list[str],
    expected_doc_ids: list[str],
    k: int,
) -> float:
    """
    Takes the first k retrieved chunks, then deduplicates
    their document IDs.

    Recall = relevant retrieved documents / expected documents.
    """

    expected = set(expected_doc_ids)

    if not expected or k <= 0:
        return 0.0

    retrieved_unique = set(retrieved_doc_ids[:k])

    relevant = retrieved_unique.intersection(expected)

    return len(relevant) / len(expected)


def compute_reciprocal_rank(
    retrieved_doc_ids: list[str],
    expected_doc_ids: list[str],
    k: int,
) -> float:
    """
    Deduplicates document IDs while preserving their first
    occurrence, then finds the rank of the first relevant doc.
    """

    expected = set(expected_doc_ids)

    if not expected or k <= 0:
        return 0.0

    unique_retrieved = list(
        dict.fromkeys(retrieved_doc_ids[:k])
    )

    for rank, doc_id in enumerate(unique_retrieved, start=1):
        if doc_id in expected:
            return 1.0 / rank

    return 0.0


def compute_keyword_hit_rate(
    answer: str,
    expected_keywords: list[str],
) -> float:
    """
    Case-insensitive substring matching.

    Hit rate = matched keywords / expected keywords.
    """

    if not expected_keywords:
        return 0.0

    answer_lower = answer.lower()

    hits = sum(
        keyword.lower() in answer_lower
        for keyword in expected_keywords
    )

    return hits / len(expected_keywords)


# ============================================================
# 5. Aggregate metrics
# ============================================================

def _average(values: list[float]) -> float:
    return mean(values) if values else 0.0


def summarize_eval_results(
    results: list[CaseEvalResult],
) -> EvalSummary:

    if not results:
        return EvalSummary(
            total_cases=0,
            answerable_cases=0,
            unanswerable_cases=0,
            recall_at_k=0.0,
            mrr=0.0,
            avg_keyword_hit_rate=0.0,
            abstention_accuracy=0.0,
            false_abstention_rate=0.0,
            citation_validity_rate=0.0,
            avg_latency_ms=0.0,
            total_tokens=0,
        )

    answerable = [
        result for result in results
        if not result.should_abstain
    ]

    unanswerable = [
        result for result in results
        if result.should_abstain
    ]

    recall_values = [
        result.recall_at_k
        for result in answerable
        if result.recall_at_k is not None
    ]

    mrr_values = [
        result.reciprocal_rank
        for result in answerable
        if result.reciprocal_rank is not None
    ]

    keyword_values = [
        result.keyword_hit_rate
        for result in results
        if result.keyword_hit_rate is not None
    ]

    correct_abstentions = sum(
        result.abstained == result.should_abstain
        for result in results
    )

    false_abstentions = sum(
        result.abstained
        for result in answerable
    )

    valid_citations = sum(
        result.citation_valid
        for result in results
    )

    return EvalSummary(
        total_cases=len(results),
        answerable_cases=len(answerable),
        unanswerable_cases=len(unanswerable),

        recall_at_k=_average(recall_values),
        mrr=_average(mrr_values),
        avg_keyword_hit_rate=_average(keyword_values),

        abstention_accuracy=(
            correct_abstentions / len(results)
        ),

        false_abstention_rate=(
            false_abstentions / len(answerable)
            if answerable else 0.0
        ),

        citation_validity_rate=(
            valid_citations / len(results)
        ),

        avg_latency_ms=_average([
            result.latency_ms for result in results
        ]),

        total_tokens=sum(
            result.total_tokens for result in results
        ),
    )


# ============================================================
# 6. Persistent embedding index
# ============================================================

def compute_kb_fingerprint(
    documents,
    chunk_size: int,
    overlap: int,
    model_name: str,
    dimension: int,
) -> str:
    """
    Generates a deterministic fingerprint from:
      - Document IDs
      - Document content hashes
      - Chunking configuration
      - Embedding model and dimension

    If any of these change, the saved index becomes stale.
    """

    payload = {
        "documents": [
            {
                "doc_id": doc.doc_id,
                "content_hash": doc.content_hash,
            }
            for doc in sorted(
                documents,
                key=lambda doc: doc.doc_id,
            )
        ],
        "chunk_size": chunk_size,
        "overlap": overlap,
        "model_name": model_name,
        "dimension": dimension,
    }

    serialized = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
    )

    return hashlib.sha256(
        serialized.encode("utf-8")
    ).hexdigest()


def load_or_build_index(
    documents,
    embedder: GeminiEmbedder,
) -> NumpyVectorStore:
    """
    Reuses the saved vector index if its fingerprint matches.

    Otherwise:
      1. Chunks documents.
      2. Embeds all chunks.
      3. Builds the vector store.
      4. Saves the vector store and metadata.
    """

    fingerprint = compute_kb_fingerprint(
        documents=documents,
        chunk_size=CHUNK_SIZE,
        overlap=CHUNK_OVERLAP,
        model_name=EMBEDDING_MODEL,
        dimension=EMBEDDING_DIMENSION,
    )

    metadata_path = INDEX_DIR / "eval_metadata.json"

    # --------------------------------------------------------
    # Try loading an existing index
    # --------------------------------------------------------

    if metadata_path.exists():
        try:
            metadata = json.loads(
                metadata_path.read_text(encoding="utf-8")
            )

            if (
                metadata.get("fingerprint") == fingerprint
                and metadata.get("dimension") == EMBEDDING_DIMENSION
            ):
                print("Loading existing embedding index...")

                vector_store = NumpyVectorStore.load(INDEX_DIR)

                print(
                    f"Loaded index with {vector_store.size} vectors."
                )

                return vector_store

        except (OSError,
        UnicodeDecodeError,
        json.JSONDecodeError,
        ValueError) as exc:
            print(
                f"Could not reuse existing index: {exc}"
            )

    # --------------------------------------------------------
    # Build a new index
    # --------------------------------------------------------

    print("Building a new embedding index...")

    chunks = chunk_documents(
        documents,
        chunk_size=CHUNK_SIZE,
        overlap=CHUNK_OVERLAP,
    )

    if not chunks:
        raise ValueError(
            "No chunks were generated from the knowledge base."
        )

    print(f"Generated {len(chunks)} chunks.")

    print("Embedding document chunks...")

    embeddings = embedder.embed_texts(
        [chunk.text for chunk in chunks]
    )

    embeddings = np.asarray(embeddings, dtype=np.float32)

    if embeddings.shape != (
        len(chunks),
        EMBEDDING_DIMENSION,
    ):
        raise ValueError(
            "Unexpected embedding shape: "
            f"{embeddings.shape}"
        )

    vector_store = NumpyVectorStore(
        dimension=EMBEDDING_DIMENSION
    )

    vector_store.add(chunks, embeddings)

    # Save vector store first.
    INDEX_DIR.mkdir(parents=True, exist_ok=True)

    vector_store.save(INDEX_DIR)

    # Save metadata only after the vector store has been saved.
    metadata = {
        "fingerprint": fingerprint,
        "dimension": EMBEDDING_DIMENSION,
        "model_name": EMBEDDING_MODEL,
        "chunk_size": CHUNK_SIZE,
        "overlap": CHUNK_OVERLAP,
        "num_documents": len(documents),
        "num_chunks": len(chunks),
        "created_at": datetime.now().isoformat(),
    }

    metadata_path.write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    print("Embedding index saved.")

    return vector_store


# ============================================================
# 7. Evaluate one case
# ============================================================

async def evaluate_case(
    case: GoldenCase,
    pipeline: RAGPipeline,
) -> CaseEvalResult:
    """
    Runs one query through the RAG pipeline and evaluates
    its retrieval, answer, abstention, and citation behavior.
    """

    try:
        response = await pipeline.ask(case.query)
    except LLMError as exc:
        print(f"[WARN] {case.case_id} LLM call failed: {exc}")
        return CaseEvalResult(
            case_id=case.case_id,
            category=case.category,
            should_abstain=case.should_abstain,
            abstained=True,
            recall_at_k=0.0 if not case.should_abstain else None,
            reciprocal_rank=0.0 if not case.should_abstain else None,
            keyword_hit_rate=0.0 if case.expected_keywords else None,
            citation_valid=False,
            latency_ms=0.0,
            total_tokens=0,
        )

    retrieved_doc_ids = [
        result.chunk.doc_id
        for result in response.retrieved_chunks
    ]

    retrieved_chunk_doc_map = {
        result.chunk.chunk_id: result.chunk.doc_id
        for result in response.retrieved_chunks
    }

    # --------------------------------------------------------
    # Retrieval metrics
    # --------------------------------------------------------

    if case.should_abstain:
        recall = None
        reciprocal_rank = None

    else:
        recall = compute_recall_at_k(
            retrieved_doc_ids=retrieved_doc_ids,
            expected_doc_ids=case.expected_doc_ids,
            k=TOP_K,
        )

        reciprocal_rank = compute_reciprocal_rank(
            retrieved_doc_ids=retrieved_doc_ids,
            expected_doc_ids=case.expected_doc_ids,
            k=TOP_K,
        )

    # --------------------------------------------------------
    # Keyword metric
    # --------------------------------------------------------

    keyword_hit_rate = (
        compute_keyword_hit_rate(
            response.answer,
            case.expected_keywords,
        )
        if case.expected_keywords
        else None
    )

    # --------------------------------------------------------
    # Citation validation
    # --------------------------------------------------------

    if response.abstained:
        # An abstention should not emit citations.
        citation_valid = not response.citations

    else:
        # A non-abstaining answer must have at least one citation.
        citation_valid = (
            bool(response.citations)
            and all(
                citation.chunk_id in retrieved_chunk_doc_map
                and retrieved_chunk_doc_map[citation.chunk_id]
                    == citation.doc_id
                for citation in response.citations
            )
        )

    # --------------------------------------------------------
    # Token usage
    # --------------------------------------------------------

    total_tokens = (
        response.usage.total_tokens
        if response.usage is not None
        else 0
    )

    return CaseEvalResult(
        case_id=case.case_id,
        category=case.category,

        should_abstain=case.should_abstain,
        abstained=response.abstained,

        recall_at_k=recall,
        reciprocal_rank=reciprocal_rank,
        keyword_hit_rate=keyword_hit_rate,

        citation_valid=citation_valid,

        latency_ms=response.latency_ms,
        total_tokens=total_tokens,
    )


# ============================================================
# 8. Run all cases asynchronously
# ============================================================

async def run_all_cases(
    cases: list[GoldenCase],
    pipeline: RAGPipeline,
) -> list[CaseEvalResult]:
    """
    Evaluates multiple cases concurrently.

    MAX_CONCURRENCY limits how many cases are in progress
    at the same time.
    """

    semaphore = asyncio.Semaphore(MAX_CONCURRENCY)

    async def run_one(case: GoldenCase):
        async with semaphore:
            print(f"Evaluating {case.case_id}...")

            result = await evaluate_case(
                case=case,
                pipeline=pipeline,
            )

            print(f"Finished {case.case_id}")

            return result

    # gather preserves the original case order.
    results = await asyncio.gather(
        *(run_one(case) for case in cases)
    )

    return results


# ============================================================
# 9. Report generation
# ============================================================

def format_percentage(value: float) -> str:
    return f"{value * 100:.2f}%"


def format_eval_report(
    results: list[CaseEvalResult],
) -> str:
    """
    Produces a Markdown report with overall metrics and
    category-wise metrics.
    """

    overall = summarize_eval_results(results)

    lines = [
        "# VeriOps Evaluation Results",
        "",
        f"Generated: {datetime.now().isoformat(timespec='seconds')}",
        "",
        "## Overall Results",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Total cases | {overall.total_cases} |",
        f"| Answerable cases | {overall.answerable_cases} |",
        f"| Unanswerable cases | {overall.unanswerable_cases} |",
        f"| Recall@{TOP_K} | {format_percentage(overall.recall_at_k)} |",
        f"| MRR | {overall.mrr:.4f} |",
        f"| Keyword hit rate | {format_percentage(overall.avg_keyword_hit_rate)} |",
        f"| Abstention accuracy | {format_percentage(overall.abstention_accuracy)} |",
        f"| False abstention rate | {format_percentage(overall.false_abstention_rate)} |",
        f"| Citation validity | {format_percentage(overall.citation_validity_rate)} |",
        f"| Average latency | {overall.avg_latency_ms:.2f} ms |",
        f"| Total tokens | {overall.total_tokens} |",
        "",
        "## Category Breakdown",
        "",
        "| Category | Cases | Recall@K | MRR | Keyword Hit Rate | Abstention Accuracy | Avg Latency |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]

    categories = sorted({
        result.category for result in results
    })

    for category in categories:
        category_results = [
            result
            for result in results
            if result.category == category
        ]

        summary = summarize_eval_results(category_results)

        # Show N/A when a category has no applicable retrieval
        # or keyword measurements.
        category_recall = (
            format_percentage(summary.recall_at_k)
            if any(
                r.recall_at_k is not None
                for r in category_results
            )
            else "N/A"
        )

        category_mrr = (
            f"{summary.mrr:.4f}"
            if any(
                r.reciprocal_rank is not None
                for r in category_results
            )
            else "N/A"
        )

        category_keywords = (
            format_percentage(summary.avg_keyword_hit_rate)
            if any(
                r.keyword_hit_rate is not None
                for r in category_results
            )
            else "N/A"
        )

        lines.append(
            f"| {category} "
            f"| {summary.total_cases} "
            f"| {category_recall} "
            f"| {category_mrr} "
            f"| {category_keywords} "
            f"| {format_percentage(summary.abstention_accuracy)} "
            f"| {summary.avg_latency_ms:.2f} ms |"
        )

    return "\n".join(lines)


def save_results(
    results: list[CaseEvalResult],
    report: str,
) -> None:
    """
    Saves machine-readable results and appends the report
    to RESULTS.md without overwriting existing content.
    """

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Save JSON results.
    RESULTS_JSON.write_text(
        json.dumps(
            [result.model_dump() for result in results],
            indent=2,
        ),
        encoding="utf-8",
    )

    # Append Markdown report.
    with RESULTS_MD.open("a", encoding="utf-8") as file:
        file.write("\n\n---\n\n")
        file.write(report)
        file.write("\n")


# ============================================================
# 10. Main async entry point
# ============================================================

async def main() -> None:
    settings = get_settings()
    api_keys = settings.get_gemini_api_keys()

    if not api_keys:
        raise RuntimeError(
            "GEMINI_API_KEY is not set. Add one or comma-separated keys to veriops/.env."
        )

    model_name = settings.smart_model or LLM_MODEL

    # --------------------------------------------------------
    # Load evaluation cases
    # --------------------------------------------------------

    print("\nLoading golden evaluation dataset...")

    cases = load_golden_dataset(GOLDEN_DATASET)

    if not cases:
        raise ValueError("Golden dataset contains no cases.")

    print(f"Loaded {len(cases)} evaluation cases.")

    # --------------------------------------------------------
    # Load knowledge base
    # --------------------------------------------------------

    print("\nLoading knowledge base...")

    documents = load_directory(KB_DIR)

    if not documents:
        raise ValueError(
            f"No documents found in {KB_DIR}"
        )

    print(f"Loaded {len(documents)} documents.")

    # --------------------------------------------------------
    # Initialize embedder and vector store
    # --------------------------------------------------------

    embedder = GeminiEmbedder(
        model_name=EMBEDDING_MODEL,
        dimension=EMBEDDING_DIMENSION,
        api_keys=api_keys,
    )

    vector_store = load_or_build_index(
        documents=documents,
        embedder=embedder,
    )

    # --------------------------------------------------------
    # Initialize LLM client
    # --------------------------------------------------------

    base_client = RotatingGeminiClient(
        api_keys=api_keys,
        default_model=model_name,
    )

    retrying_client = RetryingLLMClient(
        client=base_client,
        policy=RetryPolicy(
            max_retries=settings.max_retries,
            base_delay_s=0.5,
            max_delay_s=10.0,
            timeout_s=settings.request_timeout_s,
        ),
        max_concurrency=settings.max_concurrency,
    )

    # --------------------------------------------------------
    # Initialize persistent LLM response cache
    # --------------------------------------------------------

    cache = SQLiteResponseCache(CACHE_DB)

    cached_client = CachedLLMClient(
        client=retrying_client,
        cache=cache,
        default_model=model_name,
        cache_only_deterministic=True,
    )

    # --------------------------------------------------------
    # Initialize RAG pipeline
    # --------------------------------------------------------

    pipeline = RAGPipeline(
        embedder=embedder,
        vector_store=vector_store,
        llm_client=cached_client,
        top_k=TOP_K,
        min_score=MIN_SCORE,
    )

    # --------------------------------------------------------
    # Evaluate
    # --------------------------------------------------------

    try:
        print("\nStarting evaluation...\n")

        results = await run_all_cases(
            cases=cases,
            pipeline=pipeline,
        )

        # ----------------------------------------------------
        # Generate report
        # ----------------------------------------------------

        report = format_eval_report(results)

        print("\n\n")
        print(report)

        # ----------------------------------------------------
        # Save results
        # ----------------------------------------------------

        save_results(
            results=results,
            report=report,
        )

        print("\nEvaluation completed.")
        print(f"JSON results: {RESULTS_JSON}")
        print(f"Markdown report: {RESULTS_MD}")

    finally:
        cache.close()


if __name__ == "__main__":
    asyncio.run(main())
