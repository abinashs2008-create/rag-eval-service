from collections.abc import Sequence
import json
from pathlib import Path
import re
from typing import Any

import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

from rag_service.schemas import ChunkRecord, DocumentInput, RetrievedChunk

_TOKEN_RE = re.compile(r"[a-z0-9]+")

_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "been",
        "being",
        "but",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "for",
        "from",
        "had",
        "has",
        "have",
        "how",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "may",
        "might",
        "must",
        "of",
        "on",
        "or",
        "our",
        "shall",
        "should",
        "so",
        "such",
        "than",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "to",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "while",
        "who",
        "whom",
        "why",
        "will",
        "with",
        "would",
    }
)


def tokenize(text: str) -> list[str]:
    """Extract lowercase alphanumeric tokens while stripping common English stopwords."""
    tokens = _TOKEN_RE.findall(text.lower())
    return [tok for tok in tokens if tok not in _STOPWORDS]


def chunk_document(
    document: DocumentInput,
    chunk_size: int = 80,
    chunk_overlap: int = 20,
) -> list[ChunkRecord]:
    """Split a document into overlapping word windows carrying doc_id and chunk_id metadata."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must satisfy 0 <= chunk_overlap < chunk_size.")

    words = document.content.split()
    if not words:
        return []

    step = chunk_size - chunk_overlap
    chunks: list[ChunkRecord] = []
    chunk_index = 0
    for start in range(0, len(words), step):
        window = words[start : start + chunk_size]
        chunk_text = " ".join(window)
        chunks.append(
            ChunkRecord(
                doc_id=document.doc_id,
                chunk_id=f"{document.doc_id}#chunk-{chunk_index:02d}",
                chunk_index=chunk_index,
                title=document.title,
                text=chunk_text,
                source=document.source,
                tags=list(document.tags),
                metadata=dict(document.metadata),
            )
        )
        chunk_index += 1
        if start + chunk_size >= len(words):
            break
    return chunks


def load_documents_from_json(path: Path) -> list[DocumentInput]:
    """Load and validate seed documents from a JSON array file."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError(f"Expected JSON list of documents in {path}")
    return [DocumentInput.model_validate(item) for item in raw]


class HybridRetriever:
    """Hybrid BM25 + TF-IDF cosine retriever fused via Reciprocal Rank Fusion (RRF)."""

    def __init__(
        self,
        chunk_size: int = 80,
        chunk_overlap: int = 20,
        rrf_k: int = 60,
        bm25_weight: float = 1.0,
        tfidf_weight: float = 1.0,
    ) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be a positive integer.")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must satisfy 0 <= chunk_overlap < chunk_size.")
        if rrf_k <= 0:
            raise ValueError("rrf_k must be a positive integer.")
        if bm25_weight < 0 or tfidf_weight < 0 or (bm25_weight + tfidf_weight) <= 0:
            raise ValueError(
                "bm25_weight and tfidf_weight must be non-negative with a positive sum."
            )

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.rrf_k = rrf_k
        self.bm25_weight = bm25_weight
        self.tfidf_weight = tfidf_weight

        self._documents: dict[str, DocumentInput] = {}
        self._chunks: list[ChunkRecord] = []
        self._chunk_tokens: list[list[str]] = []
        self._chunk_token_sets: list[frozenset[str]] = []
        self._bm25: BM25Okapi | None = None
        self._vectorizer: TfidfVectorizer | None = None
        self._tfidf_matrix: Any = None

    @property
    def doc_count(self) -> int:
        return len(self._documents)

    @property
    def chunk_count(self) -> int:
        return len(self._chunks)

    def ingest(
        self,
        documents: Sequence[DocumentInput],
        replace_existing: bool = True,
    ) -> tuple[int, list[str]]:
        """Chunk and index one or more documents, rebuilding sparse retrieval indices."""
        added_chunks = 0
        ingested_ids: list[str] = []

        for doc in documents:
            if replace_existing or doc.doc_id not in self._documents:
                self._documents[doc.doc_id] = doc
                ingested_ids.append(doc.doc_id)
            else:
                existing = self._documents[doc.doc_id]
                merged_content = f"{existing.content}\n\n{doc.content}"
                self._documents[doc.doc_id] = doc.model_copy(update={"content": merged_content})
                ingested_ids.append(doc.doc_id)

        unique_ingested_ids = list(dict.fromkeys(ingested_ids))
        ingested_set = set(unique_ingested_ids)
        rebuilt_chunks: list[ChunkRecord] = []
        for doc_id, doc in self._documents.items():
            doc_chunks = chunk_document(
                doc,
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap,
            )
            if doc_id in ingested_set:
                added_chunks += len(doc_chunks)
            rebuilt_chunks.extend(doc_chunks)

        self._rebuild_indices(rebuilt_chunks)
        return added_chunks, unique_ingested_ids

    def _rebuild_indices(self, chunks: list[ChunkRecord]) -> None:
        self._chunks = chunks
        if not chunks:
            self._chunk_tokens = []
            self._chunk_token_sets = []
            self._bm25 = None
            self._vectorizer = None
            self._tfidf_matrix = None
            return

        # Index title + chunk body together so section headers strengthen topical recall
        # while keeping chunk.text clean for snippet citations.
        indexed_texts = [f"{chunk.title} {chunk.text}" for chunk in chunks]
        tokenized = [tokenize(text) or _TOKEN_RE.findall(text.lower()) for text in indexed_texts]
        self._chunk_tokens = tokenized
        self._chunk_token_sets = [frozenset(tokens) for tokens in tokenized]
        self._bm25 = BM25Okapi(tokenized)

        vectorizer = TfidfVectorizer(
            tokenizer=tokenize,
            token_pattern=None,
            lowercase=False,
            ngram_range=(1, 2),
            sublinear_tf=True,
        )
        try:
            self._tfidf_matrix = vectorizer.fit_transform(indexed_texts)
            self._vectorizer = vectorizer
        except ValueError:
            self._tfidf_matrix = None
            self._vectorizer = None

    def retrieve(self, query: str, top_k: int = 3) -> list[RetrievedChunk]:
        """Return top-k chunks ranked by calibrated RRF over BM25 and TF-IDF cosine."""
        if top_k <= 0 or not self._chunks:
            return []

        q_tokens = tokenize(query)
        if not q_tokens:
            return []
        q_set = frozenset(q_tokens)

        bm25_scores = self._score_bm25(q_tokens, q_set)
        tfidf_scores = self._score_tfidf(query)

        # Only chunks with positive signal enter each retriever's ranked list so
        # non-matching chunks never earn unearned RRF rank scores.
        bm25_order = [
            idx
            for idx in np.argsort(-bm25_scores, kind="stable")
            if bm25_scores[idx] > 0.0
        ]
        tfidf_order = [
            idx
            for idx in np.argsort(-tfidf_scores, kind="stable")
            if tfidf_scores[idx] > 0.0
        ]

        rrf_scores: dict[int, float] = {}
        for rank, idx in enumerate(bm25_order, start=1):
            rrf_scores[int(idx)] = rrf_scores.get(int(idx), 0.0) + (
                self.bm25_weight / (self.rrf_k + rank)
            )
        for rank, idx in enumerate(tfidf_order, start=1):
            rrf_scores[int(idx)] = rrf_scores.get(int(idx), 0.0) + (
                self.tfidf_weight / (self.rrf_k + rank)
            )

        if not rrf_scores:
            return []

        max_possible_rrf = (self.bm25_weight + self.tfidf_weight) / (self.rrf_k + 1)
        results: list[RetrievedChunk] = []
        for idx, raw_rrf in rrf_scores.items():
            rrf_norm = raw_rrf / max_possible_rrf
            term_coverage = len(q_set & self._chunk_token_sets[idx]) / len(q_set)
            tfidf_val = float(tfidf_scores[idx])
            # Scale by term_coverage so OOV-heavy unanswerable queries sharing one
            # rare word cannot pass the abstention threshold via L2-normalized TF-IDF.
            lexical_fit = min(
                1.0,
                term_coverage * (0.5 + 0.8 * min(1.0, tfidf_val / 0.30)),
            )
            calibrated_score = round(min(1.0, rrf_norm * lexical_fit), 4)

            results.append(
                RetrievedChunk(
                    chunk=self._chunks[idx],
                    score=calibrated_score,
                    rrf_score=round(raw_rrf, 6),
                    bm25_score=round(float(bm25_scores[idx]), 4),
                    tfidf_score=round(tfidf_val, 4),
                )
            )

        results.sort(
            key=lambda item: (
                -item.score,
                -item.rrf_score,
                item.chunk.chunk_index,
                item.chunk.chunk_id,
            )
        )
        return results[:top_k]

    def _score_bm25(self, q_tokens: list[str], q_set: frozenset[str]) -> np.ndarray:
        if self._bm25 is None:
            return np.zeros(len(self._chunks), dtype=float)
        raw = np.asarray(self._bm25.get_scores(q_tokens), dtype=float)
        clamped = np.maximum(raw, 0.0)
        # On very small corpora (1-2 docs), Robertson-Sparck Jones IDF can become <= 0
        # when query terms appear in all chunks; fall back to overlap ratio in that case.
        if float(np.max(clamped)) == 0.0:
            fallback = np.array(
                [len(q_set & token_set) / len(q_set) for token_set in self._chunk_token_sets],
                dtype=float,
            )
            return fallback
        return clamped

    def _score_tfidf(self, query: str) -> np.ndarray:
        if self._vectorizer is None or self._tfidf_matrix is None:
            return np.zeros(len(self._chunks), dtype=float)
        query_vec = self._vectorizer.transform([query])
        scores = linear_kernel(query_vec, self._tfidf_matrix).ravel()
        return np.maximum(np.asarray(scores, dtype=float), 0.0)
