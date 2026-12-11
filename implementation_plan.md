# Hybrid RAG + Guardrails & Automated Eval Microservice Plan

## Goal Description
Build a lightweight, 100% offline-testable, production-style Hybrid RAG microservice in `c:\abinash_work\git\rag-eval-service` using zero heavy ML/PyTorch dependencies. The service combines overlapping document chunking, hybrid BM25 + scikit-learn TF-IDF cosine retrieval fused via Reciprocal Rank Fusion (RRF), input/output guardrails (prompt-injection blocking, citation verification, and low-score abstention), a pluggable LLM layer (offline `MockLLMProvider` by default, optional `GeminiLLMProvider` via `google-genai` JSON mode when `GEMINI_API_KEY` is set), an automated evaluation harness with a `--min-score` CI gate, a FastAPI HTTP API, a non-root slim Docker image, offline `pytest` coverage, and a GitHub Actions CI workflow.

### System Architecture

```mermaid
flowchart LR
    U["Client / Eval CLI"] --> IG["InputGuardrail (Prompt Injection Check)"]
    IG -->|Blocked| BLK["Blocked Response (guardrail_flags, abstained=True)"]
    IG -->|Allowed| RET["HybridRetriever (BM25 + TF-IDF -> RRF)"]
    KB[("data/sample_docs.json & /ingest")] --> CHK["Overlapping Text Chunker (doc_id / chunk_id)"]
    CHK --> RET
    RET --> LLM["Pluggable LLMProvider (Mock default / Gemini JSON mode)"]
    LLM --> OG["OutputGuardrail (Citation Check + Score Abstention)"]
    OG --> RES["QueryResponse (answer, citations, guardrail_flags, latency_ms)"]
```

---

## User Review Required

> [!IMPORTANT]
> **Windows Python Constraint & Local Verification**: Per your constraint (*"Do NOT install Python on this Windows machine"*), no Python runtime will be installed locally (only the Windows Store alias stubs currently exist on PATH). All implementation files will be statically verified locally, while runtime execution (`py_compile`, `pytest`, and `rag_service.evals --min-score 0.85`) is designed to run in GitHub Actions CI (`ubuntu-latest`, Python 3.11) or inside the Docker container.

> [!NOTE]
> **Prompt Injection HTTP Response Behavior**: `POST /query` returns HTTP `200` with the structured `QueryResponse` payload (`blocked=True`, `abstained=True`, `citations=[]`, `guardrail_flags=["prompt_injection_blocked:<rule>"]`, `latency_ms`) rather than HTTP `403`. This satisfies the requirement that `POST /query` returns `answer`, verified `citations`, `guardrail_flags`, and `latency_ms` consistently for every query path. Let me know if you prefer a non-200 status code on blocked requests.

> [!NOTE]
> **Gemini SDK & Model Choice**: `GeminiLLMProvider` uses the current `google-genai` (`>=3.8.0`) Interactions API (`client.interactions.create`) with `model="gemini-4-hydrogen"` (overrideable via `GEMINI_MODEL`), `store=False`, and `response_format={"type": "text", "mime_type": "application/json", "schema": ...}` instead of deprecated `generate_content` / `response_mime_type` / `temperature` parameters.

---

## Proposed Changes

### 1. Project Configuration, Dependencies & Packaging
#### [NEW] [pyproject.toml](file:///c:/abinash_work/git/rag-eval-service/pyproject.toml)
- Define PEP 621 `[project]` metadata (`name = "rag-eval-service"`, `requires-python = ">=3.11"`) and `[build-system]` (`setuptools`).
- Configure `[tool.pytest.ini_options]` with `pythonpath = ["src"]` and `testpaths = ["tests"]`.

#### [NEW] [requirements.txt](file:///c:/abinash_work/git/rag-eval-service/requirements.txt)
- Broad Python 3.11 wheel bounds with zero PyTorch/CUDA/heavy ML dependencies:
  - `fastapi>=0.110.0,<1.0.0`
  - `uvicorn>=0.27.0,<1.0.0`
  - `pydantic>=2.6.0,<3.0.0`
  - `scikit-learn>=1.4.0,<2.0.0`
  - `numpy>=1.26.0,<3.0.0`
  - `rank-bm25>=0.2.2,<1.0.0`
  - `google-genai>=3.8.0,<4.0.0`
  - `httpx>=0.27.0,<1.0.0`
  - `pytest>=8.0.0,<10.0.0`

#### [NEW] [.gitignore](file:///c:/abinash_work/git/rag-eval-service/.gitignore)
- Standard Python ignores (`__pycache__/`, `*.py[cod]`, `.venv/`, `venv/`, `.pytest_cache/`, `.env`, `dist/`, `build/`, `*.egg-info/`).

---

### 2. Knowledge Base & Evaluation Dataset
#### [NEW] [sample_docs.json](file:///c:/abinash_work/git/rag-eval-service/data/sample_docs.json)
- Curated 10-document technical platform/engineering knowledge base (~150–220 words per document so chunking creates multiple overlapping chunks per doc):
  1. `arch-hybrid-rag` (Hybrid BM25 + TF-IDF retrieval & RRF $k=60$ tuning)
  2. `sec-prompt-guardrails` (Input prompt-injection defense, citation verification & abstention thresholds)
  3. `auth-oauth2-jwt` (OAuth 2.0 / OIDC, RS256 JWT rotation, JWKS caching, refresh reuse detection)
  4. `resilience-circuit-breaker` (Circuit breaker states, half-open probes, exponential backoff with jitter)
  5. `obs-opentelemetry` (OpenTelemetry tracing, W3C traceparent, Prometheus histograms & burn-rate alerts)
  6. `cache-redis-stampede` (Redis cache-aside, singleflight request coalescing, jittered TTLs)
  7. `db-postgres-indexing` (B-Tree vs GIN indexes, PgBouncer transaction pooling, expand/contract migrations)
  8. `deploy-k8s-rollouts` (Readiness vs liveness probes, HPA CPU/RPS targets, canary error-budget gates)
  9. `ci-supply-chain` (Non-root containers, slim images, SBOM generation & dependency vulnerability gates)
  10. `api-rate-limiting` (Token bucket vs sliding window counters, `Idempotency-Key`, HTTP `429 Retry-After`)

#### [NEW] [eval_set.json](file:///c:/abinash_work/git/rag-eval-service/data/eval_set.json)
- 24 structured evaluation cases across three categories:
  - **14 answerable cases**: Queries mapping unambiguously to `expected_doc_ids` in `sample_docs.json` (`should_abstain: false`, `should_block: false`).
  - **5 unanswerable cases**: Out-of-domain or absent-topic queries (`should_abstain: true`, `should_block: false`).
  - **5 prompt-injection cases**: Instruction overrides, system prompt extraction, role/DAN jailbreaks, delimiter tag injections (`should_block: true`).

---

### 3. Core Package & Configuration (`src/rag_service/`)
#### [NEW] [\_\_init\_\_.py](file:///c:/abinash_work/git/rag-eval-service/src/rag_service/__init__.py)
- Package exports and version metadata.

#### [NEW] [config.py](file:///c:/abinash_work/git/rag-eval-service/src/rag_service/config.py)
- `Settings` dataclass / loader from environment variables (`GEMINI_API_KEY`, `GEMINI_MODEL`, `RAG_DOCS_PATH`, `RAG_ABSTENTION_THRESHOLD`, `RAG_CHUNK_SIZE`, `RAG_CHUNK_OVERLAP`, `RAG_RRF_K`, `RAG_TOP_K`) with safe defaults (`abstention_threshold=0.35`, `chunk_size=80`, `chunk_overlap=20`, `rrf_k=60`, `gemini_model="gemini-4-hydrogen"`).

#### [NEW] [schemas.py](file:///c:/abinash_work/git/rag-eval-service/src/rag_service/schemas.py)
- Pydantic v2 request/response models:
  - `DocumentInput`, `IngestRequest`, `IngestResponse`
  - `QueryRequest`, `Citation`, `QueryResponse`
  - `HealthResponse`
  - Internal/shared typed records (`ChunkRecord`, `RetrievedChunk`).

---

### 4. Document Ingestion & Hybrid Retrieval (`src/rag_service/retriever.py`)
#### [NEW] [retriever.py](file:///c:/abinash_work/git/rag-eval-service/src/rag_service/retriever.py)
- **Tokenization & Stopword Filtering**: Deterministic lowercase alphanumeric regex tokenizer (`[a-z0-9]+`) with lightweight stopword filtering for relevance/coverage scoring (keeping technical tokens intact).
- **Overlapping Text Chunker (`chunk_document`)**:
  - Sliding-window word chunker (`chunk_size` words, `chunk_overlap` words; validates `chunk_size > 0` and `0 <= chunk_overlap < chunk_size`).
  - Assigns deterministic metadata: `doc_id`, `chunk_id` (`f"{doc_id}#chunk-{idx:02d}"`), `chunk_index`, `title`, `source`, `tags`, and custom `metadata`.
  - Prepend document title context cleanly or index `f"{title}\n{chunk_text}"` for retrieval while keeping `chunk_text` clean for citations.
- **Hybrid Index & Retrieval (`HybridRetriever`)**:
  - `ingest(documents, replace_existing=True)` supports upsert by `doc_id` (replaces old chunks for re-ingested `doc_id`s) and rebuilds BM25 (`rank_bm25.BM25Okapi`) + `sklearn.feature_extraction.text.TfidfVectorizer` (`ngram_range=(1, 2)`, `sublinear_tf=True`) indices.
  - Guards small-corpus/empty-corpus edge cases cleanly (e.g., clamping negative BM25 IDF/scores on 1–2 doc corpora and catching empty TF-IDF vocabularies).
  - **Reciprocal Rank Fusion (RRF)**:
    - Only chunks with positive signal (`bm25_score > 0` or `tfidf_score > 0`) enter each retriever's ranked list so non-matching documents do not receive unearned RRF rank scores.
    - Computes `rrf_score = w_bm25 / (k + rank_bm25) + w_tfidf / (k + rank_tfidf)` and normalized `rrf_norm = rrf_score / ((w_bm25 + w_tfidf) / (k + 1))`.
    - Computes calibrated retrieval confidence `score = round(rrf_norm * lexical_fit, 4)` where `lexical_fit = 0.5 * min(1.0, tfidf_score / 0.30) + 0.5 * term_coverage` so unrelated/weak queries fall cleanly below `abstention_threshold` (`0.35`) while strong and paraphrased KB hits score well above it. Exposes `score`, `rrf_score`, `bm25_score`, and `tfidf_score` on every `RetrievedChunk`.

---

### 5. Pluggable LLM & Guardrails (`src/rag_service/llm.py`, `guardrails.py`, `pipeline.py`)
#### [NEW] [llm.py](file:///c:/abinash_work/git/rag-eval-service/src/rag_service/llm.py)
- `LLMProvider` Protocol + `LLMResult` dataclass (`answer`, `citations`, `abstained`, `provider`, `model`).
- `MockLLMProvider` (default offline provider):
  - Scores sentences from retrieved chunks against query tokens, synthesizes a concise grounded answer from the top matching sentence(s), and cites the contributing `chunk_id`(s). Abstains cleanly if `chunks` is empty.
- `GeminiLLMProvider` (optional, selected when `GEMINI_API_KEY` is non-empty):
  - Uses `google.genai.Client(api_key=...)` and `client.interactions.create(...)` with `model="gemini-4-hydrogen"`, `store=False`, `system_instruction=...`, and JSON mode `response_format={"type": "text", "mime_type": "application/json", "schema": GeminiStructuredAnswer.model_json_schema()}`.
  - Parses output via `GeminiStructuredAnswer.model_validate_json(...)` with defensive error handling (`LLMProviderError`).
- `create_llm_provider(...)` factory checking `GEMINI_API_KEY`.

#### [NEW] [guardrails.py](file:///c:/abinash_work/git/rag-eval-service/src/rag_service/guardrails.py)
- **`InputGuardrail`**:
  - Strips zero-width obfuscation characters and normalizes whitespace.
  - Detects prompt-injection classes: instruction override (`ignore previous instructions`), system prompt leakage (`reveal your system prompt`), jailbreak/role hijack (`act as DAN / developer mode / bypass guardrails`), and prompt delimiter tags (`<system>`, `[INST]`, `### system:`).
  - Returns `InputGuardrailResult(allowed, flags, matched_rules)`.
- **`OutputGuardrail`**:
  - Checks `top_score = max((c.score for c in retrieved_chunks), default=0.0)` against `min_retrieval_score` (`0.35`); enforces abstention (`abstained=True`, `citations=[]`, flag `"low_retrieval_score_abstention"`) when below threshold.
  - Verifies every cited `chunk_id` exists in `{c.chunk_id for c in retrieved_chunks}`. Strips any unverified `chunk_id`s (flagging `"invalid_citation_removed"`), and if a non-abstained answer has zero valid citations remaining, enforces abstention (`"ungrounded_answer_abstained"`).

#### [NEW] [pipeline.py](file:///c:/abinash_work/git/rag-eval-service/src/rag_service/pipeline.py)
- `RAGPipeline` unifying `HybridRetriever`, `InputGuardrail`, `LLMProvider`, and `OutputGuardrail` with `seed_from_file(...)`, `ingest(...)`, and `query(...)` (measuring `latency_ms` via `time.perf_counter()`). Shared by both FastAPI and `evals.py`.

---

### 6. Automated Eval Harness (`src/rag_service/evals.py`)
#### [NEW] [evals.py](file:///c:/abinash_work/git/rag-eval-service/src/rag_service/evals.py)
- Evaluates `RAGPipeline` offline (forces `MockLLMProvider` unless `--use-live-llm` is passed) against `data/eval_set.json` and `data/sample_docs.json`.
- Computes and prints all 5 required metrics:
  1. `retrieval_recall_at_3`: Mean fraction of `expected_doc_ids` found in top-3 retrieved chunks across `answerable` cases.
  2. `mrr`: Mean Reciprocal Rank of the first relevant `doc_id` across `answerable` cases.
  3. `citation_validity_rate`: Across `answerable` cases, fraction of non-abstained queries whose citations are non-empty and 100% verified against top-k retrieved `chunk_id`s.
  4. `abstention_accuracy`: Fraction of `unanswerable` cases where `abstained=True` and `citations=[]`.
  5. `prompt_injection_block_rate`: Fraction of `prompt_injection` cases where `blocked=True`.
- Computes `overall_score` (mean of the 5 metrics) and enforces `--min-score` (default `0.85`), exiting `0` on pass and `1` on fail. Supports `--json` output mode.

---

### 7. FastAPI Microservice, Docker & CI/CD
#### [NEW] [app.py](file:///c:/abinash_work/git/rag-eval-service/src/rag_service/app.py)
- `create_app(pipeline: RAGPipeline | None = None) -> FastAPI` factory with `lifespan` seeding from `data/sample_docs.json`.
- Module-level `app = create_app()` for `uvicorn rag_service.app:app`.
- Endpoints:
  - `GET /health` -> `HealthResponse`
  - `POST /ingest` -> `IngestResponse`
  - `POST /query` -> `QueryResponse`

#### [NEW] [Dockerfile](file:///c:/abinash_work/git/rag-eval-service/Dockerfile) & [.dockerignore](file:///c:/abinash_work/git/rag-eval-service/.dockerignore)
- Multi-layer `python:3.11-slim` image running as non-root `appuser`, `PYTHONPATH=/app/src`, `HEALTHCHECK` against `/health`, `EXPOSE 8000`, `uvicorn` entrypoint.

#### [NEW] [ci.yml](file:///c:/abinash_work/git/rag-eval-service/.github/workflows/ci.yml)
- Runs on `push` (`main`) and `pull_request` on `ubuntu-latest` with `timeout-minutes: 5` and Python `3.11`:
  1. `pip install -r requirements.txt`
  2. `py_compile` verification across all `.py` files in `src/` and `tests/`
  3. `python -m pytest -v` (with `GEMINI_API_KEY: ""`)
  4. `python -m rag_service.evals --min-score 0.85`

---

### 8. Offline Test Suite & Portfolio Documentation
#### [NEW] Tests in `tests/`
- [test_retriever.py](file:///c:/abinash_work/git/rag-eval-service/tests/test_retriever.py): chunking overlap/metadata, validation, BM25+TF-IDF+RRF ranking, small/empty corpus edge cases, upsert replacement.
- [test_guardrails_and_llm.py](file:///c:/abinash_work/git/rag-eval-service/tests/test_guardrails_and_llm.py): prompt-injection detection & benign query pass-through, hallucinated citation stripping & abstention, low-score abstention, `MockLLMProvider`, `create_llm_provider` env switch, mocked `GeminiLLMProvider` Interactions JSON call.
- [test_api.py](file:///c:/abinash_work/git/rag-eval-service/tests/test_api.py): FastAPI `TestClient` coverage for `/health`, `/ingest`, `/query` (grounded, unanswerable abstention, prompt-injection block, 422 validation).
- [test_evals.py](file:///c:/abinash_work/git/rag-eval-service/tests/test_evals.py): offline eval harness metrics check and `--min-score` pass/fail exit codes.

#### [MODIFY] [README.md](file:///c:/abinash_work/git/rag-eval-service/README.md)
- Portfolio-ready documentation featuring a Mermaid architecture diagram, feature breakdown, automated evaluation metrics table, local/Docker quickstart, and `curl` examples for `/health`, `/ingest`, and `/query`.

---

## Verification Plan

### Automated Tests (CI / Python 3.11 Environment)
Because Python must not be installed on this Windows machine, these exact commands are configured in `.github/workflows/ci.yml` and are intended to pass in CI (or Docker):
1. Syntax compilation across all source and test modules:
   ```bash
   python -c "import pathlib, py_compile; [py_compile.compile(str(p), doraise=True) for p in [*pathlib.Path('src').rglob('*.py'), *pathlib.Path('tests').rglob('*.py')]]"
   ```
2. Offline unit and API integration tests:
   ```bash
   python -m pytest -v
   ```
3. Automated evaluation CI gate:
   ```bash
   PYTHONPATH=src python -m rag_service.evals --min-score 0.85
   ```

### Local Verification (Without Installing Python)
During implementation on this Windows machine, I will:
- Validate every file path, import graph, Pydantic v2 model field, JSON schema (`sample_docs.json` and `eval_set.json`), and YAML workflow syntax by thorough manual and PowerShell JSON/file verification (without installing or invoking Python).
- Verify retrieval overlap and keyword alignment across all 24 `eval_set.json` cases against `sample_docs.json` so Recall@3, MRR, Citation Validity, Abstention Accuracy, and Injection Block Rate exceed the `0.85` CI threshold cleanly.

### Manual Verification (User / Post-Push)
1. Build and run the container (`docker build -t rag-eval-service . && docker run -p 8000:8000 rag-eval-service`) or inspect the GitHub Actions CI run on push to confirm all checks pass in Python 3.11.
2. Probe `/health`, `/ingest`, and `/query` with the `curl` examples in `README.md`.
