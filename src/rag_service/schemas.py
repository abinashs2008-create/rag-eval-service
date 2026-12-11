from typing import Any, Literal
from pydantic import BaseModel, Field, field_validator


class DocumentInput(BaseModel):
    """Input document payload accepted for chunking and indexing."""

    doc_id: str = Field(..., min_length=1, max_length=128)
    title: str = Field(..., min_length=1, max_length=256)
    content: str = Field(..., min_length=1)
    source: str | None = Field(default=None, max_length=512)
    tags: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("doc_id", "title", "content")
    @classmethod
    def _strip_non_empty(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Field must not be blank or whitespace-only.")
        return stripped


class IngestRequest(BaseModel):
    """Batch document ingestion request."""

    documents: list[DocumentInput] = Field(..., min_length=1)
    replace_existing: bool = Field(
        default=True,
        description="When true, re-ingesting an existing doc_id replaces its prior chunks.",
    )


class IngestResponse(BaseModel):
    """Summary returned after document ingestion and re-indexing."""

    ingested_docs: int
    total_chunks_added: int
    total_corpus_docs: int
    total_corpus_chunks: int
    doc_ids: list[str]


class QueryRequest(BaseModel):
    """RAG query payload."""

    query: str = Field(..., min_length=1, max_length=4000)
    top_k: int = Field(default=3, ge=1, le=20)

    @field_validator("query")
    @classmethod
    def _strip_query(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Query must not be blank.")
        return stripped


class Citation(BaseModel):
    """Verified citation referencing a retrieved knowledge-base chunk."""

    chunk_id: str
    doc_id: str
    title: str
    score: float
    rrf_score: float
    bm25_score: float
    tfidf_score: float
    snippet: str


class QueryResponse(BaseModel):
    """Structured RAG response including verified citations and guardrail telemetry."""

    query: str
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    abstained: bool
    blocked: bool
    guardrail_flags: list[str] = Field(default_factory=list)
    provider: str
    model: str
    top_retrieval_score: float
    latency_ms: float


class HealthResponse(BaseModel):
    """Service liveness and index status payload."""

    status: Literal["ok"]
    docs_indexed: int
    chunks_indexed: int
    llm_provider: str
    llm_model: str
    abstention_threshold: float


class ChunkRecord(BaseModel):
    """Internal representation of an indexed text chunk with provenance metadata."""

    doc_id: str
    chunk_id: str
    chunk_index: int
    title: str
    text: str
    source: str | None = None
    tags: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class RetrievedChunk(BaseModel):
    """Ranked retrieval result carrying individual and fused hybrid scores."""

    chunk: ChunkRecord
    score: float
    rrf_score: float
    bm25_score: float
    tfidf_score: float

    @property
    def chunk_id(self) -> str:
        return self.chunk.chunk_id

    @property
    def doc_id(self) -> str:
        return self.chunk.doc_id

    @property
    def title(self) -> str:
        return self.chunk.title

    @property
    def text(self) -> str:
        return self.chunk.text
