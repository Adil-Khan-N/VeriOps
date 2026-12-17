import re
import time

from pydantic import BaseModel, ConfigDict, Field

from veriops.adapters.base import LLMClient, LLMMessage, LLMRequest, TokenUsage
from veriops.retrieval.embeddings import Embedder
from veriops.retrieval.vector_store import SearchResult, VectorStore


class RAGAnswerSchema(BaseModel):
    answer: str
    cited_indices: list[int] = Field(default_factory = list)
    abstained: bool = False

class Citation(BaseModel):
    model_config = ConfigDict(frozen=True)
    index: int = Field(ge = 1)
    chunk_id: str
    doc_id: str
    source_path: str
    score: float
    snippet: str

class RAGResponse(BaseModel):
     query: str
     answer: str
     abstained: bool
     citations: list[Citation] = Field(default_factory=list)
     retrieved_chunks: list[SearchResult] = Field(default_factory=list)
     usage: TokenUsage = Field(default_factory=TokenUsage)
     latency_ms: float = 0.0
     cached: bool = False

def format_evidence_context(
        results: list[SearchResult]
)->str:
    """
    Format retrieved chunks into numbered evidence.

    Example:

    [1] First retrieved chunk...
    [2] Second retrieved chunk...
    """

    if not results:
        return ""

    evidence = []
    for index, result in enumerate(results, start = 1):
        chunk_text = result.chunk.text
        evidence.append(
            f"[{index}] {chunk_text}"
        )

    return "\n\n".join(evidence)


def verify_and_map_citations(
        parsed: RAGAnswerSchema,
        results: list[SearchResult]
)->tuple[bool, list[Citation]]:
    """
    Verify citation indices returned by the LLM.

    Returns:
        tuple[bool, list[Citation]]:

        - First value: Whether the pipeline must abstain.
        - Second value: Verified citations.

    Invalid citations cause safe abstention.
    """

    indices = list(parsed.cited_indices)
    answer_indices = re.findall(
        r"\[(\d+)\]",
        parsed.answer
    )

    indices.extend(
        int(index) for index in answer_indices
    )

    invalid_indices = any(
        index < 1 or index > len(results)
        for index in indices
    )

    if invalid_indices:
        return True, []

    # Step 3: Remove duplicate indices while preserving order.
    unique_indices = list(dict.fromkeys(indices))

    valid_citations = []
    for index in unique_indices:
        result = results[index-1]

        citation = Citation(
            index = index,
            chunk_id = result.chunk.chunk_id,
            doc_id = result.chunk.doc_id,
            source_path=result.chunk.metadata.get("source_path", ""),
            score = result.score,
            snippet = result.chunk.text[:200]
        )

        valid_citations.append(citation)

    if parsed.abstained or not valid_citations:
        return True, []

    return False, valid_citations

class RAGPipeline:
    """
    End-to-end Retrieval-Augmented Generation pipeline.

    Architecture:

        Query
          |
          v
        Embedder
          |
          v
        FAISS Vector Store
          |
          v
        Retrieved Chunks
          |
          v
        Pre-LLM Score Gate
          |
          v
        LLM with Structured Output
          |
          v
        Citation Verification
          |
          v
        RAGResponse
    """

    ABSTENTION_MESSAGE = (
        "I don't know based on the available evidence."
    )

    SYSTEM_INSTRUCTION = """
    You are a document question-answering assistant.

    Answer the user's question using ONLY the provided evidence.

    Rules:

    1. Do not use external knowledge.
    2. Do not invent facts.
    3. Every factual claim must be supported by evidence.
    4. Cite evidence using its assigned index, for example [1] or [2].
    5. The cited_indices field must contain all evidence indices
    used to construct your answer.
    6. If the evidence does not sufficiently answer the question,
    set abstained=true.
    7. If you cannot answer, explain that the available evidence
    is insufficient and return an empty cited_indices list.
    8. Do not fabricate citation indices.

    Return the response using the provided response schema.
    """
    
    def __init__(
            self,
            embedder: Embedder,
            vector_store: VectorStore,
            llm_client: LLMClient,
            top_k: int = 5,
            min_score: float = 0.20,
            max_output_tokens: int = 4096,
    ):
        self._embedder = embedder
        self._vector_store = vector_store
        self._llm_client = llm_client
        self._top_k = top_k
        self._min_score = min_score
        self._max_output_tokens = max_output_tokens


    async def ask(
            self,
            query: str
    )->RAGResponse:
        start_time = time.perf_counter()

        if not query.strip():
            raise ValueError(
                "Query cannot be empty."
            )
        
        query_vec = self._embedder.embed_query(query)
        results = self._vector_store.search(query_vec, top_k=self._top_k)

        if not results or results[0].score < self._min_score:
            return RAGResponse(
                query=query,
                answer=self.ABSTENTION_MESSAGE,
                abstained=True,
                citations=[],
                retrieved_chunks=results,
                latency_ms=(
                    time.perf_counter() - start_time
                ) * 1000,
            )

        evidence_context = format_evidence_context(results)

        user_prompt = f"""
Answer the following question using the evidence below.

QUESTION:
{query}

EVIDENCE:
{evidence_context}
"""

        request = LLMRequest(
        messages=[
            LLMMessage(
                role="user",
                content=user_prompt,
            )
        ],
        system_instruction=self.SYSTEM_INSTRUCTION,
        temperature=0.0,
        max_output_tokens=self._max_output_tokens,
        response_schema=RAGAnswerSchema,
    )


        llm_response = await self._llm_client.generate(request)
        parsed = llm_response.parsed

        if not isinstance(parsed, RAGAnswerSchema):
            return RAGResponse(
                query=query,
                answer=self.ABSTENTION_MESSAGE,
                abstained=True,
                citations=[],
                retrieved_chunks=results,
                usage=llm_response.usage,
                latency_ms=(
                    time.perf_counter() - start_time
                ) * 1000,
                cached=llm_response.cached,
            )

        abstained, citations = verify_and_map_citations(
            parsed,
            results,
        )

        # ----------------------------------------------------
        # Step 9: Handle forced abstention.
        # ----------------------------------------------------

        if abstained:

            return RAGResponse(
                query=query,
                answer=self.ABSTENTION_MESSAGE,
                abstained=True,
                citations=[],
                retrieved_chunks=results,
                usage=llm_response.usage,
                latency_ms=(
                    time.perf_counter() - start_time
                ) * 1000,
                cached=llm_response.cached,
            )

        # ----------------------------------------------------
        # Step 10: Return successful response.
        # ----------------------------------------------------

        return RAGResponse(
            query=query,
            answer=parsed.answer,
            abstained=False,
            citations=citations,
            retrieved_chunks=results,
            usage=llm_response.usage,
            latency_ms=(
                time.perf_counter() - start_time
            ) * 1000,
            cached=llm_response.cached,
        )
        


       