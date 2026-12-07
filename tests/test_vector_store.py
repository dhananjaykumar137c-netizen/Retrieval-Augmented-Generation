"""Offline unit tests for the vector store abstraction and Qdrant backend."""

import importlib

import pytest

import backend.config as config
from backend.retrieval.qdrant_store import QdrantVectorStore
from backend.retrieval.vector_store import BaseVectorStore, SearchMatch
from backend.services.rag_service import RAGService
from tests.conftest import MockEmbedder


def test_qdrant_vector_store_lifecycle(tmp_path):
    """QdrantVectorStore supports upsert, existence check, filtered query, and delete."""
    store = QdrantVectorStore(
        path=str(tmp_path / "qdrant"),
        collection_name="test_chunks",
        embed_dim=4,
    )
    try:
        assert isinstance(store, BaseVectorStore)
        assert store.check_embeddings_exist("hash_a") is False
        assert store.check_embeddings_exist("hash_b") is False

        vectors = [
            {
                "id": "hash_a_0",
                "values": [1.0, 0.0, 0.0, 0.0],
                "metadata": {
                    "text": "Exact match for hash_a",
                    "pdf_hash": "hash_a",
                    "chunk_id": 0,
                    "page": 1,
                },
            },
            {
                "id": "hash_a_1",
                "values": [0.7, 0.7, 0.0, 0.0],
                "metadata": {
                    "text": "Partial match for hash_a",
                    "pdf_hash": "hash_a",
                    "chunk_id": 1,
                    "page": 2,
                },
            },
            {
                "id": "hash_b_0",
                "values": [1.0, 0.0, 0.0, 0.0],
                "metadata": {
                    "text": "Chunk belonging to hash_b",
                    "pdf_hash": "hash_b",
                    "chunk_id": 0,
                    "page": 1,
                },
            },
        ]
        store.upsert_vectors(vectors, batch_size=2)

        assert store.check_embeddings_exist("hash_a") is True
        assert store.check_embeddings_exist("hash_b") is True

        matches = store.query([1.0, 0.0, 0.0, 0.0], pdf_hash="hash_a", top_k=5)
        assert len(matches) == 2
        assert all(isinstance(m, SearchMatch) for m in matches)
        assert all(m.pdf_hash == "hash_a" for m in matches)
        assert matches[0].id == "hash_a_0"
        assert matches[0].text == "Exact match for hash_a"
        assert matches[0].page == 1
        assert matches[1].id == "hash_a_1"
        assert matches[0].score >= matches[1].score

        # Deleting hash_a must not affect hash_b
        store.delete_document("hash_a")
        assert store.check_embeddings_exist("hash_a") is False
        assert store.query([1.0, 0.0, 0.0, 0.0], pdf_hash="hash_a", top_k=5) == []
        assert store.check_embeddings_exist("hash_b") is True
    finally:
        store.close()


def test_rag_service_from_config_defaults_to_qdrant(tmp_path, monkeypatch):
    """RAGService.from_config() selects QdrantVectorStore without PINECONE_API_KEY."""
    monkeypatch.delenv("PINECONE_API_KEY", raising=False)
    monkeypatch.setattr(config, "PINECONE_API_KEY", None)
    monkeypatch.setattr(config, "VECTOR_BACKEND", "qdrant")
    monkeypatch.setattr(config, "QDRANT_PATH", str(tmp_path / "qdrant"))
    monkeypatch.setattr(config, "QDRANT_COLLECTION", "test_default")
    monkeypatch.setattr(config, "EMBED_DIM", 4)
    monkeypatch.setattr(config, "ENABLE_RERANKER", False)
    monkeypatch.setattr("backend.services.rag_service.Embedder", MockEmbedder)

    service = RAGService.from_config()
    try:
        assert isinstance(service.vector_store, QdrantVectorStore)
    finally:
        service.vector_store.close()


def test_config_pinecone_without_api_key_raises(monkeypatch):
    """Setting VECTOR_BACKEND='pinecone' without PINECONE_API_KEY raises ValueError."""
    monkeypatch.setattr("dotenv.load_dotenv", lambda *args, **kwargs: False)
    monkeypatch.setenv("VECTOR_BACKEND", "pinecone")
    monkeypatch.delenv("PINECONE_API_KEY", raising=False)

    try:
        with pytest.raises(ValueError, match="PINECONE_API_KEY"):
            importlib.reload(config)
    finally:
        # Restore valid config state for subsequent tests
        monkeypatch.setenv("VECTOR_BACKEND", "qdrant")
        monkeypatch.setenv("PINECONE_API_KEY", "test-dummy-key")
        importlib.reload(config)


def test_rag_service_from_config_pinecone_without_api_key_raises(monkeypatch):
    """RAGService.from_config() raises ValueError when pinecone has no API key."""
    monkeypatch.setattr(config, "VECTOR_BACKEND", "pinecone")
    monkeypatch.setattr(config, "PINECONE_API_KEY", None)
    monkeypatch.setattr("backend.services.rag_service.Embedder", MockEmbedder)

    with pytest.raises(ValueError, match="PINECONE_API_KEY"):
        RAGService.from_config()
