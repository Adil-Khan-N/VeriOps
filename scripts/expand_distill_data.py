"""Scale up SFT & DPO distillation datasets from any technical codebase or docs folder.

Two-stage Teacher pipeline (cached in SQLite + rotated across Gemini API keys):
  1. Synthesize diverse engineering questions per contextual chunk
     (factual, error_code/config, code_lookup, troubleshooting) + unanswerable probes.
  2. Retrieve top-K chunks, generate structured RAGAnswerSchema Teacher responses,
     filter strictly with verify_and_map_citations() via build_sft_example(),
     and emit deterministic DPO hard negatives via build_dpo_negative().

Examples (run inside `veriops/`):
    # Quick ~250-400+ row dataset from VeriOps itself + sample_kb:
    uv run python scripts/expand_distill_data.py --kb-dir . --questions-per-chunk 3 --max-chunks 80

    # Larger dataset from any cloned open-source repo / docs folder:
    uv run python scripts/expand_distill_data.py --kb-dir C:/path/to/repo --questions-per-chunk 4 --max-chunks 150
"""

from __future__ import annotations

import argparse
import asyncio
import random
import sys
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evals.build_distill_dataset import (
    DPOExample,
    SFTExample,
    build_dpo_example,
    build_dpo_negative,
    build_sft_example,
    split_train_eval,
    write_jsonl,
)
from evals.run_evals import EMBEDDING_DIMENSION, EMBEDDING_MODEL, TOP_K
from veriops.adapters.base import LLMError, LLMMessage, LLMRequest
from veriops.adapters.key_pool import RotatingGeminiClient
from veriops.adapters.retry import RetryingLLMClient, RetryPolicy
from veriops.config import get_settings
from veriops.ingestion.chunker import contextual_chunk_documents
from veriops.ingestion.loaders import load_directory
from veriops.observability.cache import CachedLLMClient, SQLiteResponseCache
from veriops.retrieval.embeddings import GeminiEmbedder
from veriops.retrieval.vector_store import NumpyVectorStore
from veriops.security.guardrails import wrap_untrusted_document
from veriops.workflows.rag_qa import (
    RAGAnswerSchema,
    RAGPipeline,
)

DEFAULT_OUT_DIR = REPO_ROOT / "data" / "distill_v2"
DISTILL_CACHE_DB = REPO_ROOT / ".veriops_distill_cache.sqlite"
DEFAULT_EXCLUDED_PREFIXES = (
    "tests/",
    "data/",
    "notebooks/",
    "models/",
    "sample_kb/",  # Hold out sample_kb so golden_v1.jsonl stays leak-free.
    ".veriops_",
)

SYNTHETIC_UNANSWERABLE_QUERIES: tuple[str, ...] = (
    "What is our Kubernetes GPU node taint policy for H100 inference pods?",
    "Which AWS S3 bucket stores Terraform remote state backups for prod?",
    "What Kafka consumer group lag threshold triggers a SEV-1 PagerDuty page?",
    "What is the Stripe webhook signing secret rotation schedule?",
    "What is the corporate VPN split-tunnel DNS server IP address?",
    "Which Snowflake warehouse size runs nightly billing ETL jobs?",
    "What is the GraphQL persisted-query cache TTL on the edge CDN?",
    "Who is the primary on-call engineer for the payments service this week?",
    "What is the Datadog synthetic test interval for the mobile checkout API?",
    "Which TLS certificate authority issues internal mTLS client certs?",
    "What is the retention policy in days for archived CloudTrail logs?",
    "What Elasticsearch shard count is configured for the audit-logs index?",
    "What is the gRPC keepalive ping timeout for the recommendation service?",
    "Which IAM role ARN does the CI deployment runner assume in staging?",
    "What is the Redis Sentinel quorum value in the eu-west-1 region?",
    "Who won the 2022 FIFA World Cup final?",
    "What is the boiling point of liquid nitrogen at sea level?",
    "How do you configure OAuth scopes for the Salesforce Bulk API v2?",
    "What is the ClickHouse merge tree TTL configured for raw telemetry events?",
    "What is the RabbitMQ prefetch count used by the email-digest worker?",
)


class SynthesizedQuestion(BaseModel):
    query: str = Field(min_length=8)
    category: Literal["factual", "error_code", "code_lookup", "troubleshooting"]


class QuestionBatchSchema(BaseModel):
    questions: list[SynthesizedQuestion] = Field(default_factory=list)


QUESTION_GEN_SYSTEM = (
    "You are generating realistic engineering Q&A evaluation questions from a single "
    "documentation or source-code chunk. Write concise, specific questions that can "
    "be answered strictly from the chunk provided. Avoid yes/no questions and avoid "
    "mentioning 'this chunk' or 'the provided text'."
)


async def generate_questions_for_chunk(
    chunk_text: str,
    chunk_id: str,
    n_questions: int,
    llm_client: CachedLLMClient,
) -> list[tuple[str, SynthesizedQuestion]]:
    prompt = (
        f"Generate exactly {n_questions} distinct engineering questions "
        f"strictly answerable from this excerpt:\n\n{chunk_text[:1800]}"
    )
    request = LLMRequest(
        messages=[LLMMessage(role="user", content=prompt)],
        system_instruction=QUESTION_GEN_SYSTEM,
        temperature=0.0,
        max_output_tokens=1024,
        response_schema=QuestionBatchSchema,
    )
    try:
        response = await llm_client.generate(request)
    except LLMError as exc:
        print(f"[SKIP-QGEN] {chunk_id}: {exc}")
        return []

    parsed = response.parsed
    if not isinstance(parsed, QuestionBatchSchema):
        return []
    return [(chunk_id, q) for q in parsed.questions[:n_questions]]


async def build_verified_examples(
    items: list[tuple[str, str, bool]],
    embedder: GeminiEmbedder,
    vector_store: NumpyVectorStore,
    llm_client: CachedLLMClient,
    model_name: str,
    semaphore: asyncio.Semaphore,
) -> tuple[list[SFTExample], list[DPOExample], int]:
    """Run Teacher RAG answers with strict citation/abstention filtering."""
    sft_rows: list[SFTExample] = []
    dpo_rows: list[DPOExample] = []
    skipped = 0

    if not items:
        return sft_rows, dpo_rows, skipped

    # Batch-embed all queries in calm batches instead of hammering sockets per query.
    query_vectors = embedder.embed_queries([q for _, q, _ in items], batch_size=32)

    async def process_one(
        case_id: str,
        query: str,
        expected_abstain: bool,
        query_vec,
    ) -> tuple[SFTExample | None, list[DPOExample]]:
        async with semaphore:
            retrieved = vector_store.search(query_vec, top_k=TOP_K)
            # Match serving format (veriops_cli.py / run_benchmark.py v4) exactly.
            wrapped_evidence = "\n\n".join(
                f"[{i}] {wrap_untrusted_document(r.chunk.text, r.chunk.doc_id)}"
                for i, r in enumerate(retrieved, start=1)
            )
            user_prompt = (
                "Answer the following question strictly using the untrusted evidence blocks.\n\n"
                f"QUESTION:\n{query}\n\n"
                f"EVIDENCE:\n{wrapped_evidence}\n"
            )
            request = LLMRequest(
                messages=[LLMMessage(role="user", content=user_prompt)],
                system_instruction=RAGPipeline.SYSTEM_INSTRUCTION,
                temperature=0.0,
                max_output_tokens=4096,
                response_schema=RAGAnswerSchema,
            )
            try:
                response = await llm_client.generate(request)
            except LLMError as exc:
                print(f"[SKIP-ANS] {case_id}: {exc}")
                return None, []

            parsed = response.parsed
            if not isinstance(parsed, RAGAnswerSchema):
                return None, []

            sft = build_sft_example(
                case_id=case_id,
                system_prompt=RAGPipeline.SYSTEM_INSTRUCTION,
                user_prompt=user_prompt,
                answer=parsed,
                expected_abstain=expected_abstain,
                retrieved_chunks=retrieved,
                source_model=model_name,
            )
            if sft is None:
                return None, []

            dpos: list[DPOExample] = []
            if not expected_abstain:
                for reason in (
                    "fabricated_citation",
                    "uncited_answer",
                    "false_abstention",
                ):
                    neg_json = build_dpo_negative(parsed, reason)
                    dpos.append(
                        build_dpo_example(
                            case_id=f"{case_id}:{reason}",
                            prompt=user_prompt,
                            chosen=parsed,
                            rejected_json=neg_json,
                            rejection_reason=reason,
                        )
                    )
            return sft, dpos

    results = await asyncio.gather(
        *(
            process_one(cid, q, abst, qvec)
            for (cid, q, abst), qvec in zip(items, query_vectors, strict=True)
        )
    )
    for sft, dpos in results:
        if sft is None:
            skipped += 1
        else:
            sft_rows.append(sft)
            dpo_rows.extend(dpos)
    return sft_rows, dpo_rows, skipped


async def run(args: argparse.Namespace) -> int:
    settings = get_settings()
    api_keys = settings.get_gemini_api_keys()
    if not api_keys:
        print("Error: GEMINI_API_KEY is not set in veriops/.env.", file=sys.stderr)
        return 1

    kb_dirs = [Path(p).resolve() for p in args.kb_dir]
    documents = []
    for kb_dir in kb_dirs:
        loaded = load_directory(kb_dir)
        print(f"Scanned {kb_dir}: {len(loaded)} files")
        documents.extend(loaded)

    if not documents:
        print(f"Error: no supported documents found in {kb_dirs}", file=sys.stderr)
        return 1

    excluded = tuple(args.exclude_prefix)
    # Skip test files, eval holdouts, caches, and data dumps so training stays diverse and leak-free.
    filtered_docs = [
        doc
        for doc in documents
        if not any(part.startswith(excluded) for part in (doc.doc_id,))
        and len(doc.content.strip()) >= 200
    ]
    chunks = contextual_chunk_documents(
        filtered_docs,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
    )
    if len(chunks) > args.max_chunks:
        # Uniform seeded sampling avoids over-representing the first alphabetical directory.
        selected_chunks = random.Random(args.seed).sample(chunks, args.max_chunks)
    else:
        selected_chunks = chunks
    print(
        f"Loaded {len(filtered_docs)} docs -> {len(chunks)} contextual chunks "
        f"(sampled {len(selected_chunks)} chunks uniformly, seed={args.seed})"
    )

    embedder = GeminiEmbedder(
        model_name=EMBEDDING_MODEL,
        dimension=EMBEDDING_DIMENSION,
        api_keys=api_keys,
    )
    print("Embedding chunks into in-memory NumpyVectorStore...")
    embeddings = embedder.embed_texts([chunk.text for chunk in selected_chunks])
    vector_store = NumpyVectorStore(dimension=EMBEDDING_DIMENSION)
    vector_store.add(selected_chunks, embeddings)

    cache = SQLiteResponseCache(DISTILL_CACHE_DB)
    semaphore = asyncio.Semaphore(settings.max_concurrency)
    model_name = args.model or settings.smart_model

    try:
        teacher = RotatingGeminiClient(api_keys=api_keys, default_model=model_name)
        retrying = RetryingLLMClient(
            client=teacher,
            policy=RetryPolicy(
                max_retries=settings.max_retries,
                base_delay_s=0.5,
                timeout_s=settings.request_timeout_s,
            ),
            max_concurrency=settings.max_concurrency,
        )
        cached_teacher = CachedLLMClient(
            client=retrying,
            cache=cache,
            default_model=model_name,
            cache_only_deterministic=True,
        )

        print(
            f"Synthesizing up to {args.questions_per_chunk} questions per chunk "
            f"using {model_name}..."
        )

        async def qgen_one(chunk) -> list[tuple[str, SynthesizedQuestion]]:
            async with semaphore:
                return await generate_questions_for_chunk(
                    chunk.text,
                    chunk.chunk_id,
                    args.questions_per_chunk,
                    cached_teacher,
                )

        qgen_batches = await asyncio.gather(*(qgen_one(c) for c in selected_chunks))

        # Deduplicate questions case-insensitively.
        seen_queries: set[str] = set()
        all_items: list[tuple[str, str, bool]] = []
        idx = 0
        for batch in qgen_batches:
            for chunk_id, q in batch:
                key = q.query.strip().lower()
                if key in seen_queries:
                    continue
                seen_queries.add(key)
                idx += 1
                all_items.append((f"syn_{idx:04d}:{chunk_id}", q.query.strip(), False))

        for u_idx, u_query in enumerate(SYNTHETIC_UNANSWERABLE_QUERIES, start=1):
            all_items.append((f"unans_{u_idx:03d}", u_query, True))

        train_items, eval_items = split_train_eval(
            all_items, eval_ratio=args.eval_ratio, seed=args.seed
        )
        print(
            f"Generated {len(all_items)} unique queries "
            f"({len(train_items)} train / {len(eval_items)} held-out eval)"
        )

        sft_train, dpo_train, train_skipped = await build_verified_examples(
            train_items, embedder, vector_store, cached_teacher, model_name, semaphore
        )
        sft_eval, dpo_eval, eval_skipped = await build_verified_examples(
            eval_items, embedder, vector_store, cached_teacher, model_name, semaphore
        )

        out_dir = Path(args.out_dir)
        write_jsonl(out_dir / "sft_train.jsonl", sft_train)
        write_jsonl(out_dir / "sft_eval.jsonl", sft_eval)
        write_jsonl(out_dir / "dpo_train.jsonl", dpo_train)
        write_jsonl(out_dir / "dpo_eval.jsonl", dpo_eval)

        print(f"\nSaved scaled distillation datasets to {out_dir}:")
        print(f"  sft_train.jsonl: {len(sft_train)} rows (skipped={train_skipped})")
        print(f"  sft_eval.jsonl : {len(sft_eval)} rows (skipped={eval_skipped})")
        print(f"  dpo_train.jsonl: {len(dpo_train)} rows")
        print(f"  dpo_eval.jsonl : {len(dpo_eval)} rows")
        return 0
    finally:
        cache.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate scaled, verified SFT & DPO datasets from any repo/docs."
    )
    parser.add_argument(
        "--kb-dir",
        nargs="+",
        default=["."],
        help="One or more directories of docs/code to distill from (mix docs + code for best results).",
    )
    parser.add_argument(
        "--exclude-prefix",
        nargs="*",
        default=list(DEFAULT_EXCLUDED_PREFIXES),
        help="Doc ID prefixes to exclude (defaults exclude sample_kb/ to prevent eval leakage).",
    )
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--questions-per-chunk", type=int, default=3)
    parser.add_argument("--max-chunks", type=int, default=160)
    parser.add_argument("--chunk-size", type=int, default=800)
    parser.add_argument("--overlap", type=int, default=150)
    parser.add_argument("--eval-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model", default=None, help="Override Teacher model.")
    return parser.parse_args()


def main() -> None:
    raise SystemExit(asyncio.run(run(parse_args())))


if __name__ == "__main__":
    main()
