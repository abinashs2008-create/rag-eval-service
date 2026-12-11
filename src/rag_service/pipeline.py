from collections.abc import Sequence
from pathlib import Path
import time

from rag_service.config import Settings
from rag_service.guardrails import (
    BLOCKED_INJECTION_MESSAGE,
    InputGuardrail,
    OutputGuardrail,
)
from rag_service.llm import LLMProvider, create_llm_provider
from rag_service.retriever import HybridRetriever, load_documents_from_json
from rag_service.schemas import DocumentInput, IngestResponse, QueryResponse, RetrievedChunk


class RAGPipeline:
    """End-to-end Hybrid RAG pipeline orchestrating guardrails, retrieval, and generation."""

    def __init__(
        self,
        retriever: HybridRetriever | None = None,
        input_guardrail: InputGuardrail | None = None,
        output_guardrail: OutputGuardrail | None = None,
        llm_provider: LLMProvider | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.settings = settings or Settings.from_env()
        self.retriever = retriever or HybridRetriever(
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
            rrf_k=self.settings.rrf_k,
        )
        self.input_guardrail = input_guardrail or InputGuardrail()
        self.output_guardrail = output_guardrail or OutputGuardrail(
            min_retrieval_score=self.settings.abstention_threshold
        )
        self.llm_provider = llm_provider or create_llm_provider(
            api_key=self.settings.gemini_api_key,
            model=self.settings.gemini_model,
        )

    def seed_from_file(self, docs_path: Path | None = None) -> IngestResponse:
        path = docs_path or self.settings.docs_path
        docs = load_documents_from_json(path)
        return self.ingest(docs, replace_existing=True)

    def ingest(
        self,
        documents: Sequence[DocumentInput],
        replace_existing: bool = True,
    ) -> IngestResponse:
        chunks_added, doc_ids = self.retriever.ingest(
            documents, replace_existing=replace_existing
        )
        return IngestResponse(
            ingested_docs=len(doc_ids),
            total_chunks_added=chunks_added,
            total_corpus_docs=self.retriever.doc_count,
            total_corpus_chunks=self.retriever.chunk_count,
            doc_ids=doc_ids,
        )

    def retrieve_only(self, query: str, top_k: int = 3) -> list[RetrievedChunk]:
        return self.retriever.retrieve(query, top_k=top_k)

    def query(self, query: str, top_k: int = 3) -> QueryResponse:
        start = time.perf_counter()

        input_check = self.input_guardrail.check(query)
        if not input_check.allowed:
            latency_ms = round((time.perf_counter() - start) * 1000.0, 3)
            return QueryResponse(
                query=query,
                answer=BLOCKED_INJECTION_MESSAGE,
                citations=[],
                abstained=True,
                blocked=True,
                guardrail_flags=input_check.flags,
                provider=self.llm_provider.provider_name,
                model=self.llm_provider.model_name,
                top_retrieval_score=0.0,
                latency_ms=latency_ms,
            )

        retrieved = self.retriever.retrieve(input_check.sanitized_query, top_k=top_k)
        top_score = max((item.score for item in retrieved), default=0.0)

        # Skip LLM generation when retrieval score is already below threshold.
        if not retrieved or top_score < self.output_guardrail.min_retrieval_score:
            output_check = self.output_guardrail.validate(
                answer="",
                cited_chunk_ids=[],
                model_abstained=True,
                retrieved_chunks=retrieved,
            )
        else:
            llm_result = self.llm_provider.generate(input_check.sanitized_query, retrieved)
            output_check = self.output_guardrail.validate(
                answer=llm_result.answer,
                cited_chunk_ids=llm_result.citations,
                model_abstained=llm_result.abstained,
                retrieved_chunks=retrieved,
            )

        latency_ms = round((time.perf_counter() - start) * 1000.0, 3)
        return QueryResponse(
            query=query,
            answer=output_check.answer,
            citations=output_check.citations,
            abstained=output_check.abstained,
            blocked=False,
            guardrail_flags=output_check.flags,
            provider=self.llm_provider.provider_name,
            model=self.llm_provider.model_name,
            top_retrieval_score=round(top_score, 4),
            latency_ms=latency_ms,
        )
