"""Generate verified SFT and DPO distillation JSONL datasets from sample_kb/.

Reuses your existing:
  - evals/golden_v1.jsonl
  - .veriops_eval_index/ (cached embeddings, built if missing)
  - .veriops_eval_cache.sqlite (cached Teacher responses -> $0 on repeat hits!)
  - evals/build_distill_dataset.py (strict citation & abstention filters)

Outputs (ready to upload to Colab / Kaggle for notebooks/train_qlora_dpo.ipynb):
  - data/distill/sft_train.jsonl
  - data/distill/sft_eval.jsonl
  - data/distill/dpo_train.jsonl
  - data/distill/dpo_eval.jsonl

Run from inside `veriops/`:
    uv run python scripts/generate_distill_data.py
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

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
from evals.run_evals import (
    CACHE_DB,
    EMBEDDING_DIMENSION,
    EMBEDDING_MODEL,
    GOLDEN_DATASET,
    KB_DIR,
    TOP_K,
    GoldenCase,
    load_golden_dataset,
    load_or_build_index,
)
from veriops.adapters.base import LLMError, LLMMessage, LLMRequest
from veriops.adapters.key_pool import RotatingGeminiClient
from veriops.adapters.retry import RetryingLLMClient, RetryPolicy
from veriops.config import get_settings
from veriops.ingestion.loaders import load_directory
from veriops.observability.cache import CachedLLMClient, SQLiteResponseCache
from veriops.retrieval.embeddings import GeminiEmbedder
from veriops.workflows.rag_qa import (
    RAGAnswerSchema,
    RAGPipeline,
    format_evidence_context,
)

OUT_DIR = REPO_ROOT / "data" / "distill"


async def collect_split_examples(
    cases: list[GoldenCase],
    embedder: GeminiEmbedder,
    vector_store,
    llm_client: CachedLLMClient,
    model_name: str,
) -> tuple[list[SFTExample], list[DPOExample], int]:
    """Run Teacher over cases and keep only strictly verified SFT/DPO rows."""
    sft_rows: list[SFTExample] = []
    dpo_rows: list[DPOExample] = []
    rejected_count = 0

    for case in cases:
        query_vec = embedder.embed_query(case.query)
        retrieved = vector_store.search(query_vec, top_k=TOP_K)
        evidence_context = format_evidence_context(retrieved)

        user_prompt = f"""
Answer the following question using the evidence below.

QUESTION:
{case.query}

EVIDENCE:
{evidence_context}
"""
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
            print(f"[SKIP] {case.case_id}: LLMError: {exc}")
            rejected_count += 1
            continue

        parsed = response.parsed
        if not isinstance(parsed, RAGAnswerSchema):
            print(f"[SKIP] {case.case_id}: invalid parsed schema")
            rejected_count += 1
            continue

        sft_example = build_sft_example(
            case_id=case.case_id,
            system_prompt=RAGPipeline.SYSTEM_INSTRUCTION,
            user_prompt=user_prompt,
            answer=parsed,
            expected_abstain=case.should_abstain,
            retrieved_chunks=retrieved,
            source_model=model_name,
        )

        if sft_example is None:
            print(f"[SKIP] {case.case_id}: failed citation/abstention filter")
            rejected_count += 1
            continue

        sft_rows.append(sft_example)

        if not case.should_abstain:
            for reason in (
                "fabricated_citation",
                "uncited_answer",
                "false_abstention",
            ):
                neg_json = build_dpo_negative(parsed, reason)
                dpo_rows.append(
                    build_dpo_example(
                        case_id=f"{case.case_id}:{reason}",
                        prompt=user_prompt,
                        chosen=parsed,
                        rejected_json=neg_json,
                        rejection_reason=reason,
                    )
                )

    return sft_rows, dpo_rows, rejected_count


async def run() -> int:
    settings = get_settings()
    api_keys = settings.get_gemini_api_keys()
    if not api_keys:
        print(
            "Error: GEMINI_API_KEY is not set in veriops/.env.",
            file=sys.stderr,
        )
        return 1

    model_name = settings.smart_model
    cases = load_golden_dataset(GOLDEN_DATASET)
    train_cases, eval_cases = split_train_eval(cases, eval_ratio=0.2, seed=42)
    print(
        f"Split {len(cases)} golden cases -> "
        f"{len(train_cases)} train / {len(eval_cases)} held-out eval"
    )

    documents = load_directory(KB_DIR)
    embedder = GeminiEmbedder(
        model_name=EMBEDDING_MODEL,
        dimension=EMBEDDING_DIMENSION,
        api_keys=api_keys,
    )
    vector_store = load_or_build_index(documents=documents, embedder=embedder)

    cache = SQLiteResponseCache(CACHE_DB)
    try:
        teacher = RotatingGeminiClient(
            api_keys=api_keys,
            default_model=model_name,
        )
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

        sft_train, dpo_train, train_skipped = await collect_split_examples(
            train_cases, embedder, vector_store, cached_teacher, model_name
        )
        sft_eval, dpo_eval, eval_skipped = await collect_split_examples(
            eval_cases, embedder, vector_store, cached_teacher, model_name
        )

        write_jsonl(OUT_DIR / "sft_train.jsonl", sft_train)
        write_jsonl(OUT_DIR / "sft_eval.jsonl", sft_eval)
        write_jsonl(OUT_DIR / "dpo_train.jsonl", dpo_train)
        write_jsonl(OUT_DIR / "dpo_eval.jsonl", dpo_eval)

        print(f"\nSaved distillation datasets to {OUT_DIR}:")
        print(f"  sft_train.jsonl: {len(sft_train)} rows (skipped={train_skipped})")
        print(f"  sft_eval.jsonl : {len(sft_eval)} rows (skipped={eval_skipped})")
        print(f"  dpo_train.jsonl: {len(dpo_train)} rows")
        print(f"  dpo_eval.jsonl : {len(dpo_eval)} rows")
        print(
            "\nNote: ~20-50 rows is great for smoke-testing the Colab/Kaggle T4 "
            "notebook end-to-end. For production accuracy, scale up to 200-500+ "
            "diverse verified queries before final QLoRA/DPO training."
        )
        return 0
    finally:
        cache.close()


def main() -> None:
    raise SystemExit(asyncio.run(run()))


if __name__ == "__main__":
    main()
