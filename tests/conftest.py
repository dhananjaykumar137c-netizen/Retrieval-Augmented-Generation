"""Offline test fixtures and zero-API mocks for the RAG evaluation suite."""

from __future__ import annotations

from dataclasses import replace
import hashlib
import os
from typing import Any

import fitz
import numpy as np
import pytest
from fastapi.testclient import TestClient

# Ensure backend.config can be imported in clean environments without a .env file.
os.environ.setdefault("PINECONE_API_KEY", "test-pinecone-key")

from backend.api.server import app  # noqa: E402
from backend.config import EMBED_DIM, ENCODE_BATCH_SIZE, UPSERT_BATCH_SIZE  # noqa: E402
from backend.exceptions import classify_error  # noqa: E402
from backend.retrieval.hybrid import BM25Store  # noqa: E402
from backend.retrieval.reranker import BaseReranker  # noqa: E402
from backend.retrieval.vector_store import BaseVectorStore, SearchMatch  # noqa: E402
from backend.services.rag_service import RAGService  # noqa: E402


def _deterministic_vector(text: str, dim: int) -> np.ndarray:
    """Build a deterministic unit-ish float vector from *text* using SHA-256."""
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    seed = int.from_bytes(digest[:8], "big")
    rng = np.random.default_rng(seed)
    vec = rng.standard_normal(dim).astype(np.float32)
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 0 else vec


class MockEmbedder:
    """In-memory deterministic replacement for :class:`backend.retrieval.embeddings.Embedder`."""

    def __init__(self, model_name: str = "mock-embedder", dim: int = EMBED_DIM):
        self.model_name = model_name
        self.dim = dim
        self.call_count = 0

    def encode_query(self, text: str) -> np.ndarray:
        """Encode a single query string into a deterministic vector."""
        self.call_count += 1
        return _deterministic_vector(text, self.dim)

    def encode_batch(
        self,
        texts: list[str],
        *,
        batch_size: int = ENCODE_BATCH_SIZE,
        show_progress_bar: bool = True,
    ) -> np.ndarray:
        """Encode a list of texts into deterministic vectors."""
        self.call_count += 1
        if not texts:
            return np.empty((0, self.dim), dtype=np.float32)
        return np.stack([_deterministic_vector(t, self.dim) for t in texts])


class MockVectorStore(BaseVectorStore):
    """In-memory replacement for :class:`backend.retrieval.vector_store.BaseVectorStore`."""

    def __init__(
        self,
        api_key: str | None = None,
        index_name: str = "mock-index",
    ):
        self.api_key = api_key
        self.index_name = index_name
        self._store: dict[str, list[dict[str, Any]]] = {}

    def check_embeddings_exist(self, pdf_hash: str) -> bool:
        """Return ``True`` if vectors exist for *pdf_hash*."""
        return len(self._store.get(pdf_hash, [])) > 0

    def upsert_vectors(
        self,
        vectors: list[dict],
        *,
        batch_size: int = UPSERT_BATCH_SIZE,
    ) -> None:
        """Store vectors in memory keyed by ``metadata['pdf_hash']``."""
        if not vectors:
            return
        for vec in vectors:
            metadata = vec.get("metadata", {})
            pdf_hash = metadata.get("pdf_hash", "default")
            bucket = self._store.setdefault(pdf_hash, [])
            # Replace existing vector with same id if present, otherwise append.
            existing_idx = next(
                (i for i, item in enumerate(bucket) if item["id"] == vec["id"]),
                None,
            )
            if existing_idx is not None:
                bucket[existing_idx] = vec
            else:
                bucket.append(vec)

    def query(
        self,
        vector: list[float],
        *,
        pdf_hash: str,
        top_k: int = 5,
    ) -> list[SearchMatch]:
        """Return top-k stored chunks for *pdf_hash* ranked by cosine similarity."""
        records = self._store.get(pdf_hash, [])
        if not records:
            return []

        q = np.asarray(vector, dtype=np.float32)
        q_norm = float(np.linalg.norm(q))

        scored: list[tuple[float, dict[str, Any]]] = []
        for rec in records:
            v = np.asarray(rec.get("values", []), dtype=np.float32)
            v_norm = float(np.linalg.norm(v))
            if q_norm > 0 and v_norm > 0 and q.shape == v.shape:
                score = float(np.dot(q, v) / (q_norm * v_norm))
            else:
                score = 0.0
            scored.append((score, rec))

        scored.sort(key=lambda item: item[0], reverse=True)
        matches: list[SearchMatch] = []
        for score, rec in scored[:top_k]:
            meta = rec.get("metadata", {})
            raw_chunk_id = meta.get("chunk_id")
            matches.append(
                SearchMatch(
                    id=str(rec["id"]),
                    score=score,
                    text=str(meta.get("text", "")),
                    page=int(meta.get("page", 0)),
                    pdf_hash=str(meta.get("pdf_hash", pdf_hash)),
                    chunk_id=int(raw_chunk_id) if raw_chunk_id is not None else None,
                )
            )
        return matches

    def delete_document(self, pdf_hash: str) -> None:
        """Delete all stored vectors for *pdf_hash*."""
        self._store.pop(pdf_hash, None)

    def delete(self, pdf_hash: str) -> None:
        """Delete all stored vectors for *pdf_hash*."""
        self.delete_document(pdf_hash)

    def reset(self) -> None:
        """Clear all stored vectors across all document hashes."""
        self._store.clear()


class MockLLM:
    """Offline callable mock for :func:`backend.generation.llm.generate_answer`."""

    def __init__(
        self,
        response_text: str = "Mock grounded answer based on the provided context.",
        error_to_raise: Exception | None = None,
    ):
        self.response_text = response_text
        self.error_to_raise = error_to_raise
        self.call_count = 0
        self.last_prompt: str | None = None
        self.last_model: str | None = None

    def generate_answer(self, prompt: str, *, model: str | None = None) -> str:
        """Return a deterministic grounded response or raise *error_to_raise*."""
        self.call_count += 1
        self.last_prompt = prompt
        self.last_model = model

        if self.error_to_raise is not None:
            classify_error(self.error_to_raise)
            raise self.error_to_raise

        return self.response_text

    def __call__(self, prompt: str, *, model: str | None = None) -> str:
        return self.generate_answer(prompt, model=model)


class MockReranker(BaseReranker):
    """Offline deterministic replacement for :class:`CrossEncoderReranker`."""

    def __init__(self) -> None:
        self.call_count = 0
        self.last_query: str | None = None
        self.last_input_count: int = 0

    def rerank(
        self,
        query: str,
        matches: list[SearchMatch],
        top_k: int,
    ) -> list[SearchMatch]:
        """Deterministically re-score and reverse *matches* without loading a model."""
        self.call_count += 1
        self.last_query = query
        self.last_input_count = len(matches)
        if not matches or top_k <= 0:
            return []

        reversed_matches = list(reversed(matches))
        reranked = [
            replace(match, score=round(0.95 - idx * 0.05, 4))
            for idx, match in enumerate(reversed_matches)
        ]
        return reranked[:top_k]


@pytest.fixture(autouse=True)
def _isolate_api_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    """Override real API key env vars so tests never hit external APIs."""
    for env_var in (
        "PINECONE_API_KEY",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "HF_TOKEN",
        "HUGGINGFACE_HUB_TOKEN",
    ):
        monkeypatch.setenv(env_var, "test-dummy-key")
    monkeypatch.setattr("backend.config.PINECONE_API_KEY", "test-dummy-key")


@pytest.fixture(scope="function")
def mock_embedder() -> MockEmbedder:
    """Provide a fresh :class:`MockEmbedder` per test."""
    return MockEmbedder()


@pytest.fixture(scope="function")
def mock_vector_store() -> MockVectorStore:
    """Provide a fresh in-memory :class:`MockVectorStore` per test."""
    return MockVectorStore()


@pytest.fixture(scope="function")
def mock_llm(monkeypatch: pytest.MonkeyPatch) -> MockLLM:
    """Provide a :class:`MockLLM` and patch ``generate_answer`` offline."""
    llm = MockLLM()
    monkeypatch.setattr("backend.generation.llm.generate_answer", llm)
    monkeypatch.setattr("backend.services.rag_service.generate_answer", llm)
    return llm


@pytest.fixture(scope="function")
def mock_reranker() -> MockReranker:
    """Provide a fresh :class:`MockReranker` per test."""
    return MockReranker()


@pytest.fixture(scope="function")
def mock_rag_service(
    mock_embedder: MockEmbedder,
    mock_vector_store: MockVectorStore,
    mock_llm: MockLLM,
    mock_reranker: MockReranker,
    tmp_path,
) -> RAGService:
    """Provide a :class:`RAGService` wired exclusively to offline mocks."""
    return RAGService(
        embedder=mock_embedder,
        vector_store=mock_vector_store,
        bm25_store=BM25Store(bm25_dir=tmp_path / "bm25"),
        reranker=mock_reranker,
    )


@pytest.fixture(scope="function")
def client(
    mock_rag_service: RAGService,
    mock_vector_store: MockVectorStore,
    monkeypatch: pytest.MonkeyPatch,
):
    """Provide a FastAPI ``TestClient`` wired to ``mock_rag_service`` offline."""
    monkeypatch.setattr(
        RAGService,
        "from_config",
        classmethod(lambda cls: mock_rag_service),
    )
    try:
        with TestClient(app) as test_client:
            app.state.rag_service = mock_rag_service
            yield test_client
    finally:
        mock_vector_store.reset()
        if hasattr(app.state, "rag_service"):
            delattr(app.state, "rag_service")


@pytest.fixture(scope="function")
def sample_pdf_bytes() -> bytes:
    """Generate minimal valid in-memory PDF bytes for upload/ingestion tests."""
    doc = fitz.open()
    page1 = doc.new_page()
    page1.insert_text(
        (72, 72),
        "Operating systems manage CPU scheduling, memory allocation, and I/O devices.",
    )
    page2 = doc.new_page()
    page2.insert_text(
        (72, 72),
        "Virtual memory maps virtual addresses to physical frames using page tables.",
    )
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes
