"""Backend service layer backing the VeriOps Studio web UI."""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import httpx
from pydantic import BaseModel, Field

from evals.ci_gate import THRESHOLDS, check_thresholds, compute_metrics, load_results
from veriops.adapters.base import LLMError, LLMMessage, LLMRequest, LLMResponse
from veriops.adapters.key_pool import RotatingGeminiClient
from veriops.adapters.openai_compat import OpenAICompatibleAdapter
from veriops.adapters.retry import RetryingLLMClient, RetryPolicy
from veriops.config import Settings, get_settings
from veriops.ingestion.chunker import contextual_chunk_documents
from veriops.ingestion.loaders import load_directory
from veriops.ingestion.sync import IncrementalSyncer, SQLiteDocumentRegistry, SyncStats
from veriops.observability.cache import CachedLLMClient, SQLiteResponseCache
from veriops.observability.cost import estimate_cost_usd
from veriops.observability.tracing import JSONLTraceRecorder, load_spans
from veriops.retrieval.bm25 import BM25Index
from veriops.retrieval.embeddings import GeminiEmbedder
from veriops.retrieval.hybrid import HybridRetriever
from veriops.retrieval.reranker import LLMReranker, TwoStageRetriever
from veriops.retrieval.vector_store import NumpyVectorStore, SearchResult
from veriops.security.guardrails import (
    scan_output_for_leaks_and_xss,
    validate_user_input,
    wrap_untrusted_document,
)
from veriops.security.pii import redact_pii
from veriops.security.rate_limit import SlidingWindowRateLimiter
from veriops.security.verifier import ChainOfVerification
from veriops.tools import repo_tools
from veriops.tools.sandbox import DockerSandbox
from veriops.workflows.model_router import ModelRouter
from veriops.workflows.rag_qa import (
    RAGAnswerSchema,
    RAGPipeline,
    format_evidence_context,
    verify_and_map_citations,
)
from veriops.workflows.router import IntentRouter

PipelineMode = Literal["v2", "v3", "v4"]

EMBEDDING_MODEL = "gemini-embedding-001"
EMBEDDING_DIMENSION = 768
DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[3]


class AskRequest(BaseModel):
    query: str = Field(min_length=1, max_length=4000)
    mode: PipelineMode = "v3"
    use_cove: bool = False
    top_k: int = Field(default=5, ge=1, le=12)
    min_score: float = Field(default=0.35, ge=0.0, le=1.0)
    user_id: str = Field(default="studio-user", min_length=1, max_length=64)


class WorkspaceSyncRequest(BaseModel):
    path: str = Field(min_length=1, max_length=500)


class SandboxRunRequest(BaseModel):
    code: str = Field(min_length=1, max_length=8000)
    approved: bool = False
    timeout_s: float = Field(default=10.0, gt=0.0, le=30.0)


@dataclass
class _WorkspaceState:
    path: Path
    vector_store: NumpyVectorStore
    bm25_index: BM25Index
    hybrid: HybridRetriever
    two_stage: TwoStageRetriever
    last_stats: SyncStats | None = None


def _explain_abstention(parsed: RAGAnswerSchema, num_results: int) -> str:
    inline_indices = [int(i) for i in re.findall(r"\[(\d+)\]", parsed.answer)]
    all_indices = list(parsed.cited_indices) + inline_indices
    invalid = sorted({i for i in all_indices if i < 1 or i > num_results})
    reasons: list[str] = []
    if parsed.abstained:
        reasons.append("model_set_abstained=True")
    if invalid:
        reasons.append(f"invalid_indices={invalid}")
    if not all_indices:
        reasons.append("no_citations_returned")
    return ", ".join(reasons) or "unknown"


class VeriOpsStudioService:
    """Orchestrates existing VeriOps subsystems for the local web UI."""

    def __init__(
        self,
        repo_root: Path | None = None,
        settings: Settings | None = None,
        traces_path: Path | None = None,
        index_root: Path | None = None,
    ) -> None:
        self.repo_root = (repo_root or DEFAULT_REPO_ROOT).resolve()
        self.settings = settings or get_settings()
        self.traces_path = traces_path or (self.repo_root / ".veriops_traces.jsonl")
        self.index_root = index_root or (self.repo_root / ".veriops_studio_indexes")
        self.cache_db_path = self.settings.cache_db_path
        if not self.cache_db_path.is_absolute():
            self.cache_db_path = self.repo_root / self.cache_db_path

        self.tracer = JSONLTraceRecorder(self.traces_path)
        self.limiter = SlidingWindowRateLimiter(max_requests=40, window_s=60.0)
        self.sandbox = DockerSandbox()
        self._active_workspace_path = (self.repo_root / "sample_kb").resolve()
        if not self._active_workspace_path.is_dir():
            self._active_workspace_path = self.repo_root

        self._workspaces: dict[str, _WorkspaceState] = {}
        self._sync_lock = asyncio.Lock()

        self._cache: SQLiteResponseCache | None = None
        self._local_adapter: OpenAICompatibleAdapter | None = None
        self._fast_client: CachedLLMClient | None = None
        self._smart_client: CachedLLMClient | None = None
        self._model_router: ModelRouter | None = None
        self._embedder: GeminiEmbedder | None = None
        self._reranker: LLMReranker | None = None
        self._intent_router: IntentRouter | None = None
        self._cove: ChainOfVerification | None = None

    def _ensure_clients(self) -> None:
        if self._fast_client is not None:
            return

        api_keys = self.settings.get_gemini_api_keys()
        if not api_keys:
            raise RuntimeError(
                "GEMINI_API_KEY is not set in veriops/.env. Configure at least one key."
            )

        self._cache = SQLiteResponseCache(self.cache_db_path)
        policy = RetryPolicy(
            max_retries=self.settings.max_retries,
            base_delay_s=0.5,
            max_delay_s=10.0,
            timeout_s=self.settings.request_timeout_s,
        )
        self._local_adapter = OpenAICompatibleAdapter(
            base_url=self.settings.local_base_url,
            model=self.settings.local_model,
            provider_name="ollama",
            timeout=self.settings.request_timeout_s,
        )
        local_client = RetryingLLMClient(
            client=self._local_adapter,
            policy=RetryPolicy(
                max_retries=0,
                timeout_s=min(self.settings.request_timeout_s, 15.0),
            ),
            max_concurrency=1,
        )
        self._fast_client = CachedLLMClient(
            client=RetryingLLMClient(
                client=RotatingGeminiClient(
                    api_keys=api_keys,
                    default_model=self.settings.fast_model,
                ),
                policy=policy,
                max_concurrency=self.settings.max_concurrency,
            ),
            cache=self._cache,
            default_model=self.settings.fast_model,
            cache_only_deterministic=True,
        )
        self._smart_client = CachedLLMClient(
            client=RetryingLLMClient(
                client=RotatingGeminiClient(
                    api_keys=api_keys,
                    default_model=self.settings.smart_model,
                ),
                policy=policy,
                max_concurrency=self.settings.max_concurrency,
            ),
            cache=self._cache,
            default_model=self.settings.smart_model,
            cache_only_deterministic=True,
        )
        self._model_router = ModelRouter(
            clients={
                "local": local_client,
                "fast": self._fast_client,
                "smart": self._smart_client,
            }
        )
        self._embedder = GeminiEmbedder(
            model_name=EMBEDDING_MODEL,
            dimension=EMBEDDING_DIMENSION,
            api_keys=api_keys,
        )
        self._reranker = LLMReranker(
            llm_client=self._fast_client,
            max_output_tokens=2048,
        )
        self._intent_router = IntentRouter(llm_client=self._fast_client)
        self._cove = ChainOfVerification(llm_client=self._fast_client)

    async def close(self) -> None:
        if self._local_adapter is not None:
            await self._local_adapter.close()
        if self._cache is not None:
            self._cache.close()

    def _workspace_key(self, path: Path) -> str:
        return hashlib.sha256(str(path.resolve()).lower().encode("utf-8")).hexdigest()[:12]

    def _resolve_workspace_path(self, raw_path: str) -> Path:
        candidate = Path(raw_path).expanduser()
        if not candidate.is_absolute():
            candidate = self.repo_root / candidate
        resolved = candidate.resolve()
        if not resolved.is_dir():
            raise ValueError(f"Workspace directory not found: {resolved}")
        return resolved

    async def _probe_ollama(self) -> dict[str, Any]:
        base = self.settings.local_base_url.rstrip("/").removesuffix("/v1")
        try:
            async with httpx.AsyncClient(timeout=1.5) as client:
                resp = await client.get(f"{base}/api/tags")
                resp.raise_for_status()
                models = [m.get("name", "") for m in resp.json().get("models", [])]
                return {"reachable": True, "models": models}
        except (httpx.HTTPError, ValueError):
            return {"reachable": False, "models": []}

    async def get_health(self) -> dict[str, Any]:
        ollama = await self._probe_ollama()
        return {
            "status": "ok",
            "api_keys_configured": len(self.settings.get_gemini_api_keys()),
            "fast_model": self.settings.fast_model,
            "smart_model": self.settings.smart_model,
            "local_model": self.settings.local_model,
            "local_base_url": self.settings.local_base_url,
            "ollama": ollama,
            "active_workspace": str(self._active_workspace_path),
            "repo_root": str(self.repo_root),
        }

    def list_workspaces(self) -> dict[str, Any]:
        presets = []
        sample_kb = (self.repo_root / "sample_kb").resolve()
        if sample_kb.is_dir():
            presets.append({"label": "Sample KB (Runbooks & Incidents)", "path": str(sample_kb)})
        presets.append({"label": "VeriOps Repository", "path": str(self.repo_root)})

        synced = []
        for ws in self._workspaces.values():
            synced.append(
                {
                    "path": str(ws.path),
                    "chunks": ws.vector_store.size,
                    "last_stats": ws.last_stats.__dict__ if ws.last_stats else None,
                }
            )
        return {
            "active": str(self._active_workspace_path),
            "presets": presets,
            "synced": synced,
        }

    async def sync_workspace(self, raw_path: str) -> dict[str, Any]:
        workspace_path = self._resolve_workspace_path(raw_path)
        self._ensure_clients()
        assert self._embedder is not None and self._reranker is not None

        def _do_sync() -> tuple[_WorkspaceState, dict[str, Any]]:
            key = self._workspace_key(workspace_path)
            ws_dir = self.index_root / key
            index_dir = ws_dir / "index"
            registry_db = ws_dir / "registry.db"
            ws_dir.mkdir(parents=True, exist_ok=True)

            documents = load_directory(workspace_path)
            if not documents:
                raise ValueError(f"No supported documents found in {workspace_path}")

            if (index_dir / "meta.json").exists():
                vector_store = NumpyVectorStore.load(index_dir)
            else:
                vector_store = NumpyVectorStore(dimension=EMBEDDING_DIMENSION)

            registry = SQLiteDocumentRegistry(registry_db)
            try:
                syncer = IncrementalSyncer(
                    registry=registry,
                    vector_store=vector_store,
                    embedder=self._embedder,
                    chunker=contextual_chunk_documents,
                )
                stats = syncer.sync(documents)
                if (
                    stats.added_docs
                    or stats.modified_docs
                    or stats.deleted_docs
                    or not (index_dir / "meta.json").exists()
                ):
                    vector_store.save(index_dir)
            finally:
                registry.close()

            bm25_index = BM25Index()
            bm25_index.build(vector_store._chunks)
            hybrid = HybridRetriever(
                embedder=self._embedder,
                vector_store=vector_store,
                bm25_index=bm25_index,
                candidate_k=20,
            )
            two_stage = TwoStageRetriever(
                hybrid_retriever=hybrid,
                reranker=self._reranker,
                candidate_k=20,
            )
            state = _WorkspaceState(
                path=workspace_path,
                vector_store=vector_store,
                bm25_index=bm25_index,
                hybrid=hybrid,
                two_stage=two_stage,
                last_stats=stats,
            )
            payload = {
                "path": str(workspace_path),
                "documents": len(documents),
                "chunks": vector_store.size,
                "stats": {
                    "added_docs": stats.added_docs,
                    "modified_docs": stats.modified_docs,
                    "deleted_docs": stats.deleted_docs,
                    "unchanged_docs": stats.unchanged_docs,
                },
            }
            return state, payload

        async with self._sync_lock:
            state, payload = await asyncio.to_thread(_do_sync)
            self._workspaces[str(workspace_path)] = state
            self._active_workspace_path = workspace_path
            return payload

    async def _get_active_workspace(self) -> _WorkspaceState:
        active_key = str(self._active_workspace_path)
        if active_key not in self._workspaces:
            await self.sync_workspace(active_key)
        return self._workspaces[active_key]

    def _serialize_results(self, results: list[SearchResult]) -> list[dict[str, Any]]:
        return [
            {
                "index": idx,
                "doc_id": r.chunk.doc_id,
                "chunk_id": r.chunk.chunk_id,
                "source_path": r.chunk.metadata.get("source_path", r.chunk.doc_id),
                "score": round(float(r.score), 4),
                "text": r.chunk.text,
            }
            for idx, r in enumerate(results, start=1)
        ]

    async def ask(self, req: AskRequest) -> dict[str, Any]:
        self._ensure_clients()
        assert (
            self._intent_router is not None
            and self._fast_client is not None
            and self._model_router is not None
            and self._cove is not None
        )

        validated_query = validate_user_input(req.query)
        if not self.limiter.allow(req.user_id):
            raise PermissionError("Rate limit exceeded. Please wait before retrying.")

        workspace = await self._get_active_workspace()
        trace_id = str(uuid.uuid4())
        req_start = time.perf_counter()
        spans_summary: list[dict[str, Any]] = []

        with self.tracer.span(
            name="studio_request",
            trace_id=trace_id,
            prompt_version=req.mode,
            attributes={"user_id": req.user_id, "workspace": str(workspace.path)},
        ) as root_attrs:
            redacted_query, redactions = redact_pii(validated_query)
            root_attrs["redactions"] = redactions

            t0 = time.perf_counter()
            with self.tracer.span("route_intent", trace_id=trace_id) as attrs:
                try:
                    decision = await self._intent_router.route(redacted_query)
                    intent = decision.intent
                    complexity = decision.complexity
                    attrs["intent"] = intent
                    attrs["complexity"] = complexity
                except LLMError as exc:
                    intent = "qa"
                    complexity = "moderate"
                    attrs["fallback"] = type(exc).__name__
            spans_summary.append(
                {
                    "name": "route_intent",
                    "duration_ms": round((time.perf_counter() - t0) * 1000, 1),
                    "intent": intent,
                    "complexity": complexity,
                }
            )

            t0 = time.perf_counter()
            with self.tracer.span("retrieve", trace_id=trace_id, prompt_version=req.mode) as attrs:
                if req.mode == "v2":
                    results = await asyncio.to_thread(
                        workspace.hybrid.search,
                        redacted_query,
                        top_k=req.top_k,
                    )
                    apply_score_gate = False
                else:
                    results = await workspace.two_stage.search(
                        redacted_query,
                        top_k=req.top_k,
                    )
                    apply_score_gate = True
                top_score = float(results[0].score) if results else 0.0
                attrs["top_score"] = top_score
                attrs["chunk_ids"] = [r.chunk.chunk_id for r in results]
            spans_summary.append(
                {
                    "name": "retrieve" if req.mode == "v2" else "retrieve_and_rerank",
                    "duration_ms": round((time.perf_counter() - t0) * 1000, 1),
                    "top_score": round(top_score, 4),
                    "chunks": len(results),
                }
            )

            serialized_chunks = self._serialize_results(results)

            if not results or (apply_score_gate and top_score < req.min_score):
                root_attrs["abstained"] = True
                root_attrs["abstain_reason"] = f"low_rerank_score ({top_score:.3f})"
                return {
                    "trace_id": trace_id,
                    "mode": req.mode,
                    "answer": RAGPipeline.ABSTENTION_MESSAGE,
                    "abstained": True,
                    "abstain_reason": f"low_rerank_score ({top_score:.3f})",
                    "citations": [],
                    "retrieved_chunks": serialized_chunks,
                    "cove": None,
                    "redactions": redactions,
                    "security_warnings": [],
                    "routing": {
                        "intent": intent,
                        "complexity": complexity,
                        "selected_tier": None,
                        "final_tier": "pre_llm_gate",
                        "escalated": False,
                        "escalation_reasons": [],
                        "model": None,
                        "cached": False,
                        "tokens": 0,
                        "cost_usd": 0.0,
                        "latency_ms": round((time.perf_counter() - req_start) * 1000, 1),
                    },
                    "spans": spans_summary,
                }

            if req.mode == "v4":
                evidence = "\n\n".join(
                    f"[{i}] {wrap_untrusted_document(r.chunk.text, r.chunk.doc_id)}"
                    for i, r in enumerate(results, start=1)
                )
                user_prompt = (
                    "Answer the following question strictly using the untrusted evidence blocks.\n\n"
                    f"QUESTION:\n{redacted_query}\n\n"
                    f"EVIDENCE:\n{evidence}\n"
                )
            else:
                evidence = format_evidence_context(results)
                user_prompt = (
                    "Answer the following question using the evidence below.\n\n"
                    f"QUESTION:\n{redacted_query}\n\n"
                    f"EVIDENCE:\n{evidence}\n"
                )

            request = LLMRequest(
                messages=[LLMMessage(role="user", content=user_prompt)],
                system_instruction=RAGPipeline.SYSTEM_INSTRUCTION,
                temperature=0.0,
                max_output_tokens=2048,
                response_schema=RAGAnswerSchema,
            )

            t0 = time.perf_counter()
            escalation_reasons: list[str] = []
            selected_tier = "fast"
            final_tier = "fast"
            escalated = False

            with self.tracer.span("generate", trace_id=trace_id, prompt_version=req.mode) as attrs:
                if req.mode == "v4":

                    def _quality_check(resp: LLMResponse) -> bool:
                        parsed_resp = resp.parsed
                        if not isinstance(parsed_resp, RAGAnswerSchema):
                            return False
                        forced_abstain, _ = verify_and_map_citations(parsed_resp, results)
                        return not forced_abstain

                    routing_result = await self._model_router.generate(
                        request,
                        task=intent,
                        complexity=complexity,
                        quality_check=_quality_check,
                    )
                    llm_resp = routing_result.response
                    selected_tier = routing_result.selected_tier
                    final_tier = routing_result.final_tier
                    escalated = routing_result.escalated
                    escalation_reasons = routing_result.escalation_reasons
                else:
                    llm_resp = await self._fast_client.generate(request)

                cost_usd = estimate_cost_usd(llm_resp.model, llm_resp.usage)
                attrs.update(
                    {
                        "selected_tier": selected_tier,
                        "final_tier": final_tier,
                        "escalated": escalated,
                        "escalation_reasons": escalation_reasons,
                        "model": llm_resp.model,
                        "cached": llm_resp.cached,
                        "tokens": llm_resp.usage.total_tokens,
                        "cost_usd": cost_usd,
                    }
                )
            spans_summary.append(
                {
                    "name": "generate_routed" if req.mode == "v4" else "generate",
                    "duration_ms": round((time.perf_counter() - t0) * 1000, 1),
                    "model": llm_resp.model,
                    "tier": final_tier,
                    "cached": llm_resp.cached,
                }
            )

            parsed = llm_resp.parsed
            cove_payload: dict[str, Any] | None = None
            abstain_reason: str | None = None
            warnings: list[str] = []

            if not isinstance(parsed, RAGAnswerSchema):
                abstained = True
                citations: list[dict[str, Any]] = []
                answer_text = RAGPipeline.ABSTENTION_MESSAGE
                abstain_reason = "invalid_schema"
            else:
                abstained, mapped = verify_and_map_citations(parsed, results)
                citations = [
                    {
                        "index": c.index,
                        "chunk_id": c.chunk_id,
                        "doc_id": c.doc_id,
                        "source_path": c.source_path,
                        "score": round(float(c.score), 4),
                        "snippet": c.snippet,
                    }
                    for c in mapped
                ]
                if abstained:
                    answer_text = RAGPipeline.ABSTENTION_MESSAGE
                    abstain_reason = _explain_abstention(parsed, len(results))
                else:
                    answer_text = parsed.answer
                    if req.use_cove:
                        t0 = time.perf_counter()
                        with self.tracer.span("cove_verify", trace_id=trace_id) as attrs:
                            verdict = await self._cove.verify(
                                query=redacted_query,
                                draft_answer=answer_text,
                                evidence_texts=[r.chunk.text for r in results],
                            )
                            attrs["passed"] = verdict.passed
                            attrs["supported_ratio"] = verdict.supported_ratio
                            cove_payload = {
                                "passed": verdict.passed,
                                "supported_ratio": round(float(verdict.supported_ratio), 3),
                                "verdicts": [v.model_dump() for v in verdict.verdicts],
                                "unsupported_claims": verdict.unsupported_claims,
                            }
                            if not verdict.passed:
                                abstained = True
                                abstain_reason = (
                                    f"cove_failed ({len(verdict.unsupported_claims)} unsupported)"
                                )
                                answer_text = RAGPipeline.ABSTENTION_MESSAGE
                                citations = []
                        spans_summary.append(
                            {
                                "name": "cove_verify",
                                "duration_ms": round((time.perf_counter() - t0) * 1000, 1),
                                "passed": cove_payload["passed"],
                            }
                        )

                    if not abstained:
                        answer_text, warnings = scan_output_for_leaks_and_xss(answer_text)

            root_attrs["abstained"] = abstained
            if abstain_reason:
                root_attrs["abstain_reason"] = abstain_reason
            root_attrs["security_warnings"] = warnings

            return {
                "trace_id": trace_id,
                "mode": req.mode,
                "answer": answer_text,
                "abstained": abstained,
                "abstain_reason": abstain_reason,
                "citations": citations,
                "retrieved_chunks": serialized_chunks,
                "cove": cove_payload,
                "redactions": redactions,
                "security_warnings": warnings,
                "routing": {
                    "intent": intent,
                    "complexity": complexity,
                    "selected_tier": selected_tier,
                    "final_tier": final_tier,
                    "escalated": escalated,
                    "escalation_reasons": escalation_reasons,
                    "model": llm_resp.model,
                    "cached": llm_resp.cached,
                    "tokens": llm_resp.usage.total_tokens,
                    "cost_usd": cost_usd,
                    "latency_ms": round((time.perf_counter() - req_start) * 1000, 1),
                },
                "spans": spans_summary,
            }

    def search_repo(self, query: str, max_hits: int = 20) -> list[dict[str, Any]]:
        return repo_tools.search_repo_text(
            repo_root=self._active_workspace_path,
            query=query,
            max_hits=max_hits,
        )

    def read_repo_file(
        self, rel_path: str, start_line: int = 1, end_line: int = 80
    ) -> str:
        return repo_tools.read_file_lines(
            repo_root=self._active_workspace_path,
            rel_path=rel_path,
            start_line=start_line,
            end_line=end_line,
        )

    def get_repo_commits(self, limit: int = 10) -> list[str]:
        return repo_tools.get_recent_commits(
            repo_root=self._active_workspace_path,
            limit=limit,
        )

    async def run_sandbox(self, req: SandboxRunRequest) -> dict[str, Any]:
        if not req.approved:
            raise PermissionError(
                "HITL approval required: check the approval box before running sandbox code."
            )
        result = await asyncio.to_thread(
            self.sandbox.run_python,
            req.code,
            timeout_s=req.timeout_s,
        )
        return {
            "exit_code": result.exit_code,
            "stdout": result.stdout,
            "stderr": result.stderr,
            "timed_out": result.timed_out,
        }

    def get_traces(self, limit: int = 30) -> dict[str, Any]:
        spans = load_spans(self.traces_path)
        grouped: dict[str, list[dict[str, Any]]] = {}
        for span in spans:
            grouped.setdefault(span.trace_id, []).append(span.model_dump())

        trace_list = []
        abstained_count = 0
        cached_count = 0
        local_count = 0
        cloud_count = 0
        total_durations: list[float] = []

        for trace_id, items in grouped.items():
            items.sort(key=lambda s: s["started_at"])
            root = next(
                (s for s in items if s["name"] in ("veriops_request", "studio_request")),
                items[-1],
            )
            gen = next(
                (s for s in items if s["name"] in ("generate_routed", "generate")),
                None,
            )
            if root["attributes"].get("abstained"):
                abstained_count += 1
            if gen:
                if gen["attributes"].get("cached"):
                    cached_count += 1
                if gen["attributes"].get("final_tier") == "local":
                    local_count += 1
                else:
                    cloud_count += 1
            total_durations.append(float(root["duration_ms"]))
            trace_list.append(
                {
                    "trace_id": trace_id,
                    "started_at": root["started_at"],
                    "duration_ms": round(float(root["duration_ms"]), 1),
                    "prompt_version": root["prompt_version"],
                    "abstained": bool(root["attributes"].get("abstained", False)),
                    "abstain_reason": root["attributes"].get("abstain_reason"),
                    "model": gen["attributes"].get("model") if gen else None,
                    "tier": gen["attributes"].get("final_tier") if gen else "pre_llm_gate",
                    "escalated": bool(gen["attributes"].get("escalated")) if gen else False,
                    "cached": bool(gen["attributes"].get("cached")) if gen else False,
                    "tokens": int(gen["attributes"].get("tokens", 0)) if gen else 0,
                    "spans": items,
                }
            )

        trace_list.sort(key=lambda t: t["started_at"], reverse=True)
        total = len(trace_list)
        return {
            "summary": {
                "total_traces": total,
                "avg_latency_ms": round(sum(total_durations) / total, 1) if total else 0.0,
                "abstention_rate": round(abstained_count / total, 3) if total else 0.0,
                "cache_hits": cached_count,
                "local_routed": local_count,
                "cloud_routed": cloud_count,
            },
            "traces": trace_list[:limit],
        }

    def get_evals(self) -> dict[str, Any]:
        docs_dir = self.repo_root / "docs"
        versions = []
        descriptions = {
            "v1": "Fixed chunks + Dense (smart_model, min_score=0.20)",
            "v2": "Contextual chunks + Hybrid BM25/Dense RRF (fast_model)",
            "v3": "v2 + LLMReranker (min_score=0.35 pre-LLM gate)",
            "v4": "v3 + <untrusted_document> + quality-gated ModelRouter",
        }
        for ver in ("v1", "v2", "v3", "v4"):
            path = docs_dir / f"{ver}_results.json"
            if not path.exists():
                continue
            rows = load_results(path)
            metrics = compute_metrics(rows)
            gate_status = check_thresholds(metrics)
            latencies = [float(r["latency_ms"]) for r in rows]
            tokens = sum(int(r["total_tokens"]) for r in rows)
            versions.append(
                {
                    "version": ver,
                    "description": descriptions.get(ver, ver),
                    "total_cases": len(rows),
                    "metrics": {k: (round(v, 4) if v is not None else None) for k, v in metrics.items()},
                    "gate_status": gate_status,
                    "gate_passed": all(gate_status.values()),
                    "avg_latency_ms": round(sum(latencies) / len(latencies), 1) if latencies else 0.0,
                    "total_tokens": tokens,
                }
            )
        return {
            "thresholds": {
                k: {"value": v, "direction": d} for k, (v, d) in THRESHOLDS.items()
            },
            "versions": versions,
        }

    def get_audit_log(self, limit: int = 50) -> list[dict[str, Any]]:
        path = self.repo_root / "audit.jsonl"
        if not path.exists():
            return []
        entries = []
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                entries.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return entries[-limit:][::-1]
