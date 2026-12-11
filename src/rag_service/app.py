from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request

from rag_service import __version__
from rag_service.llm import LLMProviderError
from rag_service.pipeline import RAGPipeline
from rag_service.schemas import (
    HealthResponse,
    IngestRequest,
    IngestResponse,
    QueryRequest,
    QueryResponse,
)


def _build_default_pipeline() -> RAGPipeline:
    pipeline = RAGPipeline()
    if pipeline.settings.docs_path.is_file():
        pipeline.seed_from_file(pipeline.settings.docs_path)
    return pipeline


def _get_pipeline(request: Request) -> RAGPipeline:
    pipeline: RAGPipeline | None = getattr(request.app.state, "pipeline", None)
    if pipeline is None:
        pipeline = _build_default_pipeline()
        request.app.state.pipeline = pipeline
    return pipeline


def create_app(pipeline: RAGPipeline | None = None) -> FastAPI:
    """Build and configure the FastAPI Hybrid RAG microservice."""

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI) -> AsyncIterator[None]:
        if getattr(app_instance.state, "pipeline", None) is None:
            app_instance.state.pipeline = pipeline or _build_default_pipeline()
        yield

    application = FastAPI(
        title="Hybrid RAG & Guardrails Service",
        version=__version__,
        description=(
            "Lightweight Hybrid BM25 + TF-IDF RRF microservice with prompt-injection "
            "and citation guardrails plus automated offline evaluation."
        ),
        lifespan=lifespan,
    )
    if pipeline is not None:
        application.state.pipeline = pipeline

    @application.get("/health", response_model=HealthResponse)
    def health(request: Request) -> HealthResponse:
        rag = _get_pipeline(request)
        return HealthResponse(
            status="ok",
            docs_indexed=rag.retriever.doc_count,
            chunks_indexed=rag.retriever.chunk_count,
            llm_provider=rag.llm_provider.provider_name,
            llm_model=rag.llm_provider.model_name,
            abstention_threshold=rag.output_guardrail.min_retrieval_score,
        )

    @application.post("/ingest", response_model=IngestResponse)
    def ingest(payload: IngestRequest, request: Request) -> IngestResponse:
        rag = _get_pipeline(request)
        return rag.ingest(payload.documents, replace_existing=payload.replace_existing)

    @application.post("/query", response_model=QueryResponse)
    def query(payload: QueryRequest, request: Request) -> QueryResponse:
        rag = _get_pipeline(request)
        try:
            return rag.query(payload.query, top_k=payload.top_k)
        except LLMProviderError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    return application


app = create_app()
