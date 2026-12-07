"""Embedding model and vector store abstractions."""

from backend.retrieval.embeddings import Embedder
from backend.retrieval.vector_store import VectorStore

__all__ = ["Embedder", "VectorStore"]
