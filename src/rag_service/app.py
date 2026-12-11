from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse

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

_LANDING_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Hybrid RAG &amp; Guardrails Service</title>
  <style>
    :root {
      color-scheme: dark;
      --bg: #0b1120;
      --surface: #111827;
      --surface-2: #1a2436;
      --border: #263248;
      --text: #f1f5f9;
      --muted: #94a3b8;
      --accent: #38bdf8;
      --accent-soft: rgba(56, 189, 248, 0.14);
      --green: #34d399;
      --green-soft: rgba(52, 211, 153, 0.14);
      --amber: #fbbf24;
      --amber-soft: rgba(251, 191, 36, 0.14);
      --red: #fb7185;
      --red-soft: rgba(251, 113, 133, 0.14);
      --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
      --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: var(--sans);
      background: radial-gradient(1200px 600px at 15% -10%, rgba(56, 189, 248, 0.08), transparent), var(--bg);
      color: var(--text);
      line-height: 1.55;
      min-height: 100vh;
    }
    .container {
      max-width: 960px;
      margin: 0 auto;
      padding: 2rem 1.25rem 3.5rem;
    }
    header {
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: flex-start;
      gap: 1rem;
      padding-bottom: 1.5rem;
      border-bottom: 1px solid var(--border);
      margin-bottom: 1.5rem;
    }
    .title-group h1 {
      margin: 0 0 0.35rem;
      font-size: 1.65rem;
      font-weight: 700;
      letter-spacing: -0.02em;
    }
    .subtitle {
      margin: 0;
      color: var(--muted);
      font-size: 0.92rem;
    }
    .header-actions {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 0.65rem;
    }
    .pill {
      display: inline-flex;
      align-items: center;
      gap: 0.4rem;
      padding: 0.32rem 0.7rem;
      border-radius: 999px;
      font-size: 0.78rem;
      font-weight: 600;
      border: 1px solid var(--border);
      background: var(--surface);
      color: var(--muted);
    }
    .pill.live {
      color: var(--green);
      border-color: rgba(52, 211, 153, 0.35);
      background: var(--green-soft);
    }
    .dot {
      width: 7px;
      height: 7px;
      border-radius: 50%;
      background: currentColor;
    }
    .docs-link {
      display: inline-flex;
      align-items: center;
      gap: 0.35rem;
      padding: 0.42rem 0.85rem;
      border-radius: 8px;
      background: var(--surface-2);
      border: 1px solid var(--border);
      color: var(--accent);
      text-decoration: none;
      font-size: 0.85rem;
      font-weight: 600;
      transition: border-color 0.15s ease, background 0.15s ease;
    }
    .docs-link:hover {
      border-color: var(--accent);
      background: var(--accent-soft);
    }
    .card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 1.25rem;
      margin-bottom: 1.25rem;
    }
    .section-label {
      font-size: 0.75rem;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      color: var(--muted);
      font-weight: 700;
      margin: 0 0 0.7rem;
    }
    .samples {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
      gap: 0.65rem;
      margin-bottom: 1rem;
    }
    .sample-btn {
      text-align: left;
      background: var(--surface-2);
      border: 1px solid var(--border);
      border-radius: 9px;
      padding: 0.7rem 0.85rem;
      color: var(--text);
      cursor: pointer;
      transition: border-color 0.15s ease, transform 0.1s ease;
      font-family: inherit;
    }
    .sample-btn:hover {
      border-color: var(--accent);
      transform: translateY(-1px);
    }
    .sample-btn.ood:hover {
      border-color: var(--amber);
    }
    .sample-tag {
      display: inline-block;
      font-size: 0.7rem;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      margin-bottom: 0.3rem;
      color: var(--accent);
    }
    .sample-btn.ood .sample-tag {
      color: var(--amber);
    }
    .sample-text {
      display: block;
      font-size: 0.84rem;
      color: var(--text);
    }
    form {
      display: flex;
      flex-direction: column;
      gap: 0.75rem;
    }
    textarea {
      width: 100%;
      min-height: 76px;
      resize: vertical;
      padding: 0.75rem 0.9rem;
      border-radius: 9px;
      border: 1px solid var(--border);
      background: #090e1a;
      color: var(--text);
      font-family: inherit;
      font-size: 0.95rem;
    }
    textarea:focus {
      outline: none;
      border-color: var(--accent);
    }
    .controls {
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 0.75rem;
    }
    .topk-wrap {
      display: inline-flex;
      align-items: center;
      gap: 0.5rem;
      color: var(--muted);
      font-size: 0.85rem;
    }
    select {
      background: var(--surface-2);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 0.35rem 0.55rem;
      font-family: inherit;
    }
    .submit-btn {
      padding: 0.58rem 1.25rem;
      border-radius: 8px;
      border: none;
      background: var(--accent);
      color: #061320;
      font-weight: 700;
      font-size: 0.9rem;
      cursor: pointer;
    }
    .submit-btn:disabled {
      opacity: 0.6;
      cursor: wait;
    }
    .hidden { display: none; }
    .status-row {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 0.55rem;
      margin-bottom: 0.9rem;
    }
    .status-badge {
      padding: 0.28rem 0.68rem;
      border-radius: 999px;
      font-size: 0.78rem;
      font-weight: 700;
    }
    .status-grounded {
      background: var(--green-soft);
      color: var(--green);
      border: 1px solid rgba(52, 211, 153, 0.35);
    }
    .status-abstained {
      background: var(--amber-soft);
      color: var(--amber);
      border: 1px solid rgba(251, 191, 36, 0.35);
    }
    .status-blocked {
      background: var(--red-soft);
      color: var(--red);
      border: 1px solid rgba(251, 113, 133, 0.35);
    }
    .meta-badge {
      font-family: var(--mono);
      font-size: 0.76rem;
      padding: 0.24rem 0.55rem;
      border-radius: 6px;
      background: var(--surface-2);
      border: 1px solid var(--border);
      color: var(--muted);
    }
    .answer-box {
      background: #090e1a;
      border: 1px solid var(--border);
      border-radius: 9px;
      padding: 0.95rem 1rem;
      font-size: 0.96rem;
      white-space: pre-wrap;
      margin-bottom: 1rem;
    }
    .citation-badges {
      display: flex;
      flex-wrap: wrap;
      gap: 0.45rem;
      margin-bottom: 0.85rem;
    }
    .citation-badge {
      font-family: var(--mono);
      font-size: 0.76rem;
      padding: 0.24rem 0.6rem;
      border-radius: 999px;
      background: var(--accent-soft);
      border: 1px solid rgba(56, 189, 248, 0.35);
      color: var(--accent);
    }
    .citation-list {
      display: grid;
      gap: 0.7rem;
    }
    .citation-card {
      background: var(--surface-2);
      border: 1px solid var(--border);
      border-radius: 9px;
      padding: 0.8rem 0.95rem;
    }
    .citation-header {
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      gap: 0.4rem;
      margin-bottom: 0.35rem;
      font-size: 0.84rem;
      font-weight: 600;
    }
    .citation-scores {
      font-family: var(--mono);
      font-size: 0.74rem;
      color: var(--muted);
    }
    .citation-snippet {
      margin: 0;
      font-size: 0.84rem;
      color: var(--muted);
    }
    .empty-note {
      font-size: 0.86rem;
      color: var(--muted);
      margin: 0;
    }
  </style>
</head>
<body>
  <main class="container">
    <header>
      <div class="title-group">
        <h1>Hybrid RAG &amp; Guardrails Service</h1>
        <p class="subtitle">
          BM25Okapi + TF-IDF Cosine fused with Reciprocal Rank Fusion (k=60), citation verification, and abstention guardrails.
        </p>
      </div>
      <div class="header-actions">
        <span id="health-pill" class="pill"><span class="dot"></span>Connecting...</span>
        <a class="docs-link" href="/docs">Swagger API Docs &rarr;</a>
      </div>
    </header>

    <section class="card">
      <p class="section-label">One-Click Sample Queries</p>
      <div class="samples">
        <button type="button" class="sample-btn" data-query="How does Reciprocal Rank Fusion combine BM25 and TF-IDF?">
          <span class="sample-tag">In-Domain &middot; Hybrid RRF</span>
          <span class="sample-text">How does Reciprocal Rank Fusion combine BM25 and TF-IDF?</span>
        </button>
        <button type="button" class="sample-btn" data-query="When does the circuit breaker trip to open state and how does half-open probing work?">
          <span class="sample-tag">In-Domain &middot; Resilience</span>
          <span class="sample-text">When does the circuit breaker trip to open state and how does half-open probing work?</span>
        </button>
        <button type="button" class="sample-btn ood" data-query="What was Acme Corp's reported net revenue in Q3 2025?">
          <span class="sample-tag">Out-of-Domain &middot; Abstention</span>
          <span class="sample-text">What was Acme Corp's reported net revenue in Q3 2025?</span>
        </button>
      </div>

      <form id="query-form">
        <textarea id="query-input" placeholder="Ask a question about the indexed architecture docs, or try an out-of-domain query..." required></textarea>
        <div class="controls">
          <label class="topk-wrap">
            <span>Top-K Chunks</span>
            <select id="topk-select">
              <option value="1">1</option>
              <option value="3" selected>3</option>
              <option value="5">5</option>
            </select>
          </label>
          <button id="submit-btn" type="submit" class="submit-btn">Run Query</button>
        </div>
      </form>
    </section>

    <section id="result-card" class="card hidden" aria-live="polite">
      <p class="section-label">Grounded Response &amp; Telemetry</p>
      <div id="status-row" class="status-row"></div>
      <div id="answer-box" class="answer-box"></div>
      <p class="section-label">Verified Citations</p>
      <div id="citation-badges" class="citation-badges"></div>
      <div id="citation-list" class="citation-list"></div>
    </section>
  </main>

  <script>
    const healthPill = document.getElementById("health-pill");
    const form = document.getElementById("query-form");
    const queryInput = document.getElementById("query-input");
    const topkSelect = document.getElementById("topk-select");
    const submitBtn = document.getElementById("submit-btn");
    const resultCard = document.getElementById("result-card");
    const statusRow = document.getElementById("status-row");
    const answerBox = document.getElementById("answer-box");
    const citationBadges = document.getElementById("citation-badges");
    const citationList = document.getElementById("citation-list");

    async function loadHealth() {
      try {
        const res = await fetch("/health");
        if (!res.ok) throw new Error("Health check failed");
        const data = await res.json();
        healthPill.classList.add("live");
        healthPill.textContent = "";
        const dot = document.createElement("span");
        dot.className = "dot";
        healthPill.appendChild(dot);
        healthPill.appendChild(
          document.createTextNode(
            `${data.docs_indexed} docs / ${data.chunks_indexed} chunks · ${data.llm_provider} · threshold ${data.abstention_threshold}`
          )
        );
      } catch (_) {
        healthPill.textContent = "Health unavailable";
      }
    }

    function createBadge(text, className) {
      const el = document.createElement("span");
      el.className = className;
      el.textContent = text;
      return el;
    }

    function renderResult(data) {
      resultCard.classList.remove("hidden");
      statusRow.replaceChildren();
      citationBadges.replaceChildren();
      citationList.replaceChildren();

      if (data.blocked) {
        statusRow.appendChild(createBadge("Blocked · Prompt Injection Guardrail", "status-badge status-blocked"));
      } else if (data.abstained) {
        statusRow.appendChild(createBadge("Abstained · Low Confidence / Ungrounded", "status-badge status-abstained"));
      } else {
        statusRow.appendChild(createBadge("Grounded Answer", "status-badge status-grounded"));
      }

      statusRow.appendChild(createBadge(`score=${Number(data.top_retrieval_score).toFixed(4)}`, "meta-badge"));
      statusRow.appendChild(createBadge(`latency=${Number(data.latency_ms).toFixed(1)}ms`, "meta-badge"));
      statusRow.appendChild(createBadge(`${data.provider}/${data.model}`, "meta-badge"));
      for (const flag of data.guardrail_flags || []) {
        statusRow.appendChild(createBadge(`flag:${flag}`, "meta-badge"));
      }

      answerBox.textContent = data.answer;

      if (!data.citations || data.citations.length === 0) {
        const note = document.createElement("p");
        note.className = "empty-note";
        note.textContent = "No verified citations returned (abstention/guardrail policy enforced).";
        citationList.appendChild(note);
        return;
      }

      for (const c of data.citations) {
        citationBadges.appendChild(
          createBadge(`${c.chunk_id} (${Number(c.score).toFixed(3)})`, "citation-badge")
        );

        const card = document.createElement("div");
        card.className = "citation-card";

        const header = document.createElement("div");
        header.className = "citation-header";

        const title = document.createElement("span");
        title.textContent = `${c.title} [${c.doc_id}]`;

        const scores = document.createElement("span");
        scores.className = "citation-scores";
        scores.textContent = `score=${Number(c.score).toFixed(4)} | rrf=${Number(c.rrf_score).toFixed(4)} | bm25=${Number(c.bm25_score).toFixed(2)} | tfidf=${Number(c.tfidf_score).toFixed(3)}`;

        header.appendChild(title);
        header.appendChild(scores);

        const snippet = document.createElement("p");
        snippet.className = "citation-snippet";
        snippet.textContent = c.snippet;

        card.appendChild(header);
        card.appendChild(snippet);
        citationList.appendChild(card);
      }
    }

    async function runQuery(queryText) {
      const trimmed = queryText.trim();
      if (!trimmed) return;
      submitBtn.disabled = true;
      submitBtn.textContent = "Running...";
      try {
        const res = await fetch("/query", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ query: trimmed, top_k: Number(topkSelect.value) })
        });
        const data = await res.json();
        if (!res.ok) {
          throw new Error(data.detail || `HTTP ${res.status}`);
        }
        renderResult(data);
      } catch (err) {
        resultCard.classList.remove("hidden");
        statusRow.replaceChildren(createBadge("Request Error", "status-badge status-blocked"));
        answerBox.textContent = String(err);
        citationBadges.replaceChildren();
        citationList.replaceChildren();
      } finally {
        submitBtn.disabled = false;
        submitBtn.textContent = "Run Query";
      }
    }

    document.querySelectorAll(".sample-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const q = btn.getAttribute("data-query") || "";
        queryInput.value = q;
        runQuery(q);
      });
    });

    form.addEventListener("submit", (e) => {
      e.preventDefault();
      runQuery(queryInput.value);
    });

    loadHealth();
  </script>
</body>
</html>
"""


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

    @application.get("/", response_class=HTMLResponse, include_in_schema=False)
    def landing_page() -> HTMLResponse:
        return HTMLResponse(content=_LANDING_HTML)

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
