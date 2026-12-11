import pytest

from rag_service.retriever import HybridRetriever, chunk_document
from rag_service.schemas import DocumentInput


def test_chunk_document_creates_overlapping_chunks_with_metadata() -> None:
    words = [f"token{i}" for i in range(130)]
    doc = DocumentInput(
        doc_id="doc-overlap",
        title="Overlap Test",
        content=" ".join(words),
        source="specs/overlap.md",
        tags=["chunking"],
        metadata={"team": "platform"},
    )

    chunks = chunk_document(doc, chunk_size=60, chunk_overlap=15)

    assert len(chunks) == 3
    assert chunks[0].chunk_id == "doc-overlap#chunk-00"
    assert chunks[1].chunk_id == "doc-overlap#chunk-01"
    assert chunks[2].chunk_id == "doc-overlap#chunk-02"
    assert chunks[0].doc_id == "doc-overlap"
    assert chunks[1].source == "specs/overlap.md"
    assert chunks[1].tags == ["chunking"]
    assert chunks[1].metadata == {"team": "platform"}

    first_words = chunks[0].text.split()
    second_words = chunks[1].text.split()
    assert first_words[-15:] == second_words[:15]


@pytest.mark.parametrize(
    ("chunk_size", "chunk_overlap"),
    [(0, 0), (-5, 0), (10, -1), (10, 10), (10, 15)],
)
def test_chunk_document_validates_window_parameters(
    chunk_size: int, chunk_overlap: int
) -> None:
    doc = DocumentInput(doc_id="bad", title="Bad", content="hello world")
    with pytest.raises(ValueError):
        chunk_document(doc, chunk_size=chunk_size, chunk_overlap=chunk_overlap)


def test_hybrid_retriever_ranks_relevant_doc_and_exposes_fusion_scores() -> None:
    retriever = HybridRetriever(chunk_size=50, chunk_overlap=10, rrf_k=60)
    retriever.ingest(
        [
            DocumentInput(
                doc_id="redis-doc",
                title="Redis Singleflight",
                content=(
                    "Redis cache-aside prevents stampedes using singleflight request "
                    "coalescing and jittered TTL values."
                ),
            ),
            DocumentInput(
                doc_id="pg-doc",
                title="PostgreSQL Indexing",
                content=(
                    "PostgreSQL B-Tree indexes speed up range scans while GIN indexes "
                    "accelerate JSONB containment queries."
                ),
            ),
            DocumentInput(
                doc_id="jwt-doc",
                title="JWT Rotation",
                content=(
                    "OAuth2 RS256 access tokens expire after 15 minutes and refresh "
                    "tokens rotate on every use."
                ),
            ),
        ]
    )

    results = retriever.retrieve("How does singleflight prevent Redis cache stampedes?", top_k=3)

    assert len(results) >= 1
    assert results[0].doc_id == "redis-doc"
    assert results[0].score > 0.22
    assert results[0].rrf_score > 0.0
    assert results[0].bm25_score > 0.0
    assert results[0].tfidf_score > 0.0


def test_hybrid_retriever_handles_small_corpus_and_unmatched_queries() -> None:
    retriever = HybridRetriever(chunk_size=50, chunk_overlap=10)
    retriever.ingest(
        [
            DocumentInput(
                doc_id="single-doc",
                title="Canary Rollouts",
                content="Canary rollouts shift 10 percent traffic before full promotion.",
            )
        ]
    )

    hit = retriever.retrieve("canary rollouts traffic", top_k=2)
    assert len(hit) == 1
    assert hit[0].doc_id == "single-doc"
    assert hit[0].score > 0.22

    miss = retriever.retrieve("sourdough fermentation altitude", top_k=3)
    assert miss == []


def test_hybrid_retriever_upsert_replaces_existing_doc_chunks() -> None:
    retriever = HybridRetriever(chunk_size=50, chunk_overlap=10)
    retriever.ingest(
        [
            DocumentInput(
                doc_id="service-config",
                title="Service Config",
                content="Legacy timeout budget is 900 milliseconds.",
            )
        ]
    )
    assert retriever.doc_count == 1

    retriever.ingest(
        [
            DocumentInput(
                doc_id="service-config",
                title="Service Config",
                content="Updated timeout budget is 250 milliseconds with circuit breaker.",
            )
        ],
        replace_existing=True,
    )

    assert retriever.doc_count == 1
    results = retriever.retrieve("timeout budget milliseconds", top_k=3)
    assert len(results) == 1
    assert "250 milliseconds" in results[0].text
    assert "900 milliseconds" not in results[0].text
