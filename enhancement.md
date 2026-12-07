# Enhancement Implementation Plan

This document outlines a detailed, phased implementation plan to upgrade the RAG system across engineering quality, retrieval accuracy, user experience, local privacy, and production packaging.

---

## Phase 1 — Automated Tests & RAG Evaluation Suite

**Goal:** Prove reliability and retrieval/generation accuracy quantitatively.

### 1.1 Unit & Integration Tests (`tests/`)
- **Dependencies:** Add `pytest>=8.0.0` and `httpx>=0.27.0` to `requirements.txt`.
- **Files to create:**
  - `tests/conftest.py` — Fixtures for a mock `Embedder`, mock `VectorStore`, and FastAPI `TestClient` overriding `app.state.rag_service`.
  - `tests/test_ingestion.py` — Verify `get_pdf_hash` determinism, `chunker.py` chunk size/overlap boundaries, and `ensure_indexed` cache hit vs. miss behavior.
  - `tests/test_exceptions.py` — Verify `classify_error` maps `402`/`429` → `BillingOrQuotaError`, `401`/`403` → `AuthFailedError`, and `ConnectionError` → `EngineOfflineError`.
  - `tests/test_api.py` — Test `/api/health`, `/api/upload` (invalid file extension → `400`, valid PDF → `UploadResponse`), `/api/chat` (empty question → `400`, fatal error → `402`/`403`/`503` with `fatal_session_end=True`), and `/api/reset`.

### 1.2 RAG Evaluation Harness (`eval/`)
- **Files to create:**
  - `eval/dataset.json` — 20–30 curated `(question, expected_pages, reference_answer)` pairs for `data/sample/os.pdf`.
  - `eval/run_eval.py` — Runs the retrieval and generation pipeline against `eval/dataset.json` and outputs a JSON/Markdown report:
    - **Retrieval metrics:** `Hit@K` (whether `expected_pages` appear in top-k) and `MRR` (Mean Reciprocal Rank).
    - **Generation metrics:** Faithfulness / groundedness and answer relevance (using local Ollama as an LLM-as-a-judge or `ragas`).
- **Verification:** `pytest` passes offline with mocks; `python -m eval.run_eval` produces reproducible baseline scores before and after retrieval upgrades.

---

## Phase 2 — Local / Self-Hosted Vector Store Abstraction

**Goal:** Enable 100% air-gapped local privacy (no chunk text or embeddings sent to Pinecone cloud) while keeping Pinecone optional.

### 2.1 Abstract Vector Store Interface
- **Modify `backend/retrieval/vector_store.py`:**
  - Define a `BaseVectorStore` (`Protocol` or `ABC`) with normalized return types (e.g., `SearchMatch(id, score, text, page, pdf_hash)`) instead of leaking raw Pinecone `ScoredVector` objects into `RAGService`:
    - `check_embeddings_exist(pdf_hash: str) -> bool`
    - `upsert_vectors(vectors: list[dict], *, batch_size: int) -> None`
    - `query(vector: list[float], *, pdf_hash: str, top_k: int) -> list[SearchMatch]`
    - `delete_document(pdf_hash: str) -> None`
  - Move Pinecone-specific logic into `PineconeVectorStore(BaseVectorStore)`.

### 2.2 Local Vector Store Backend (`Qdrant`)
- **Dependencies:** Add `qdrant-client>=1.12.0` to `requirements.txt` (supports embedded local disk persistence with zero external server via `QdrantClient(path=...)` or Dockerized Qdrant).
- **Create `backend/retrieval/qdrant_store.py`:**
  - Implement `QdrantVectorStore(BaseVectorStore)` with cosine distance, `EMBED_DIM` (`1024`), and payload filtering on `pdf_hash`.
- **Modify `backend/config.py`:**
  - Add `VECTOR_BACKEND = os.getenv("VECTOR_BACKEND", "qdrant")` (`"qdrant"` | `"pinecone"`).
  - Only require `PINECONE_API_KEY` when `VECTOR_BACKEND == "pinecone"`.
  - Add `QDRANT_PATH = os.getenv("QDRANT_PATH", str(BASE_DIR / "data" / "qdrant"))`.
- **Modify `backend/services/rag_service.py`:**
  - Update `RAGService.from_config()` to instantiate `QdrantVectorStore` or `PineconeVectorStore` based on `VECTOR_BACKEND`.

---

## Phase 3 — Retrieval Quality Upgrade (Hybrid Search + Reranking + Rich Citations)

**Goal:** Fix semantic-only retrieval blind spots (exact acronyms, error codes, identifiers) and expose verifiable chunk excerpts and scores to the UI.

### 3.1 Richer Source Citations in API & UI
- **Modify `backend/schemas.py`:**
  - Add `SourceItem(BaseModel)` with `page: int`, `score: float`, `text: str`, and `chunk_id: int | None = None`.
  - Update `ChatResponse.sources` from `list[int]` to `list[SourceItem]`.
- **Modify `backend/services/rag_service.py` & `backend/api/routes/chat.py`:**
  - Populate `SourceItem` from each retrieved `SearchMatch`.

### 3.2 Hybrid Search (Dense + BM25) & Reciprocal Rank Fusion (RRF)
- **Dependencies:** Add `rank-bm25>=0.2.2` to `requirements.txt`.
- **Create `backend/retrieval/hybrid.py`:**
  - Build/load a lightweight per-`pdf_hash` BM25 index (stored in `data/bm25/{pdf_hash}.pkl` during `ingest_pdf`).
  - Fetch `top_k * 3` candidates from dense vector search and `top_k * 3` from BM25, then merge via **Reciprocal Rank Fusion (RRF)**.

### 3.3 Cross-Encoder Reranking
- **Create `backend/retrieval/reranker.py`:**
  - Load a fast local cross-encoder via `sentence_transformers.CrossEncoder` (e.g., `BAAI/bge-reranker-base` or `cross-encoder/ms-marco-MiniLM-L-6-v2`) in `RAGService.from_config()`.
  - Rerank the fused top-`N` candidates (e.g., `N=15`) down to `top_k` (`5`) before building the prompt in `build_rag_prompt`.
- **Verification:** Re-run `eval/run_eval.py` and confirm `Hit@K` and `MRR` improve over the Phase 1 baseline.

---

## Phase 4 — Streaming Responses (SSE)

**Goal:** Eliminate perceived latency by streaming Ollama tokens to the browser in real time.

### 4.1 Streaming LLM Wrapper
- **Modify `backend/generation/llm.py`:**
  - Add `stream_answer(prompt: str, *, model: str | None = None) -> Iterator[str]` calling `ollama.generate(model=active_model, prompt=prompt, stream=True)` and yielding `chunk["response"]`, wrapped with `classify_error(exc)`.

### 4.2 Streaming Service & FastAPI Endpoint
- **Modify `backend/services/rag_service.py`:**
  - Add `query_stream()` that performs retrieval/reranking first, yields a `sources` event, then streams `token` events, and finally yields a `done` event.
- **Modify `backend/api/routes/chat.py`:**
  - Add `POST /api/chat/stream` returning `fastapi.responses.StreamingResponse(..., media_type="text/event-stream")` emitting JSON lines (`event: sources`, `event: token`, `event: error`, `event: done`).
  - Keep `POST /api/chat` intact for backward compatibility and CLI/tests.

### 4.3 Frontend SSE Consumer
- **Modify `frontend/js/api.js`:**
  - Add `streamChatQuery(pdfHash, question, topK, { onSources, onToken, onError, onDone })` using `fetch` + `res.body.getReader()` + `TextDecoder`.
- **Modify `frontend/js/ui.js` & `frontend/js/main.js`:**
  - Create an empty AI message bubble immediately, append tokens progressively with `fmt()`, and attach the `Sources` accordion once received.

---

## Phase 5 — Multi-Document Workspaces & Vertical Workflow Features

**Goal:** Move from a single-PDF session to a usable domain tool with persistent history and multi-document querying.

### 5.1 Multi-Document & Persistent Sessions (SQLite)
- **Create `backend/storage/db.py`:**
  - Lightweight SQLite database (`data/app.db`) tracking:
    - `documents(pdf_hash, filename, page_count, chunk_count, created_at)`
    - `sessions(session_id, title, created_at)`
    - `session_documents(session_id, pdf_hash)`
    - `messages(id, session_id, role, content, sources_json, created_at)`
- **Modify `backend/api/routes/documents.py`:**
  - Add `GET /api/documents` (list indexed PDFs) and `DELETE /api/documents/{pdf_hash}` (remove from SQLite, vector store, and BM25 cache).
- **Modify `backend/schemas.py` & `backend/api/routes/chat.py`:**
  - Allow `pdf_hashes: list[str]` in `ChatRequest` so users can query across multiple selected documents (filtering vector queries with `{"pdf_hash": {"$in": pdf_hashes}}` or Qdrant `MatchAny`).

### 5.2 Vertical Workflow Polish (Frontend & Prompts)
- **Modify `backend/generation/prompts.py`:**
  - Include `[Doc: {filename}, Page: {page}]` labels in the prompt context and instruct the LLM to cite inline as `[Page X]` and explicitly state `"Not found in the provided documents"` when unsupported.
- **Modify `frontend/index.html` & `frontend/js/ui.js`:**
  - Add a collapsible document sidebar to toggle active PDFs, view past chat sessions, and click a citation badge to expand/highlight the exact source chunk excerpt.

---

## Phase 6 — Containerization & Production Packaging

**Goal:** One-command reproducible startup for any reviewer, user, or cloud VM.

- **Create `Dockerfile`:**
  - Python `3.11-slim` base, install `requirements.txt`, copy `backend/`, `frontend/`, `run.py`, expose `8000`, and run `uvicorn backend.api.server:app --host 0.0.0.0 --port 8000`.
- **Create `docker-compose.yml`:**
  - `app` service (FastAPI + volume mount `./data:/app/data` for Qdrant/SQLite persistence).
  - `ollama` service (`ollama/ollama:latest` with GPU/CPU config and persistent model volume) + `OLLAMA_HOST=http://ollama:11434` in `backend/config.py`.
- **Create `.github/workflows/ci.yml`:**
  - Run `ruff` (linting) and `pytest` on every push/PR.

---

## Recommended Execution Order

1. **Phase 1.1 (Unit/API Tests)** — locks in existing behavior before refactoring.
2. **Phase 2 (VectorStore abstraction + Qdrant)** — removes the hard Pinecone dependency.
3. **Phase 3 (Hybrid + Reranker + Rich Sources)** + **Phase 1.2 (Eval)** — measurably improves answer quality.
4. **Phase 4 (SSE Streaming)** — major UX upgrade.
5. **Phase 6 (Docker + CI)** — makes the repo immediately runnable and reviewable.
6. **Phase 5 (Multi-doc SQLite + Vertical UI)** — expands into a full product workflow.
