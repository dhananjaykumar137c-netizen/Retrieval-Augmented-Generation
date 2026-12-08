"""Centralized configuration for the RAG application."""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# Project root directory
BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = BASE_DIR / "frontend"
DEFAULT_PDF_PATH = os.getenv("PDF_FILE", str(BASE_DIR / "data" / "sample" / "os.pdf"))

# Vector store backend ("qdrant" or "pinecone")
VECTOR_BACKEND = os.getenv("VECTOR_BACKEND", "qdrant").lower()
if VECTOR_BACKEND not in ("qdrant", "pinecone"):
    raise ValueError(
        f"Unsupported VECTOR_BACKEND: {VECTOR_BACKEND!r}. "
        "Supported values are 'qdrant' and 'pinecone'."
    )

# Pinecone settings
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "chatdatabase")

if VECTOR_BACKEND == "pinecone" and not PINECONE_API_KEY:
    raise ValueError("PINECONE_API_KEY is not set. Please check your .env file.")

# Qdrant settings
QDRANT_PATH = os.getenv("QDRANT_PATH", str(BASE_DIR / "data" / "qdrant"))
QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", "rag_chunks")

# BM25 hybrid index storage
BM25_DIR = os.getenv("BM25_DIR", str(BASE_DIR / "data" / "bm25"))

# Cross-encoder reranker settings
RERANKER_MODEL = os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
ENABLE_RERANKER = os.getenv("ENABLE_RERANKER", "true").lower() in (
    "1",
    "true",
    "yes",
    "on",
)

# Embedding settings
EMBED_MODEL = os.getenv("EMBED_MODEL", "thenlper/gte-large")
EMBED_DIM = 1024  # gte-large output dimension
ENCODE_BATCH_SIZE = int(os.getenv("ENCODE_BATCH_SIZE", "32"))
UPSERT_BATCH_SIZE = int(os.getenv("UPSERT_BATCH_SIZE", "100"))

# Chunking settings
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "500"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "100"))

# LLM settings
LLM_MODEL = os.getenv("LLM_MODEL", "llama3.2")

# Server settings
HOST = os.getenv("HOST", "127.0.0.1")
PORT = int(os.getenv("PORT", "8000"))
