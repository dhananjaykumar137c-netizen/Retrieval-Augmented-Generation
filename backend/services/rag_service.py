"""Thin orchestrator combining ingestion, retrieval, and generation."""

import logging

from backend import config
from backend.generation.llm import generate_answer
from backend.generation.prompts import build_rag_prompt
from backend.ingestion.loader import get_pdf_hash
from backend.ingestion.pipeline import ingest_pdf
from backend.retrieval.embeddings import Embedder
from backend.retrieval.hybrid import BM25Store, reciprocal_rank_fusion
from backend.retrieval.reranker import BaseReranker, CrossEncoderReranker
from backend.retrieval.vector_store import BaseVectorStore, SearchMatch
from backend.schemas import SourceItem

logger = logging.getLogger(__name__)


class RAGService:
    """Coordinates PDF ingestion and RAG question answering."""

    def __init__(
        self,
        embedder: Embedder,
        vector_store: BaseVectorStore,
        bm25_store: BM25Store | None = None,
        reranker: BaseReranker | None = None,
    ):
        self.embedder = embedder
        self.vector_store = vector_store
        self.bm25_store = (
            bm25_store if bm25_store is not None else BM25Store(bm25_dir=config.BM25_DIR)
        )
        self.reranker = reranker

    @classmethod
    def from_config(cls) -> "RAGService":
        """Initialize shared Embedder and VectorStore from configuration."""
        backend_name = config.VECTOR_BACKEND
        logger.info("Initialising RAG resources (vector_backend=%s) …", backend_name)
        embedder = Embedder()
        if backend_name == "qdrant":
            from backend.retrieval.qdrant_store import QdrantVectorStore

            vector_store: BaseVectorStore = QdrantVectorStore(
                path=config.QDRANT_PATH,
                collection_name=config.QDRANT_COLLECTION,
                embed_dim=config.EMBED_DIM,
            )
        elif backend_name == "pinecone":
            if not config.PINECONE_API_KEY:
                raise ValueError(
                    "PINECONE_API_KEY is not set. Please check your .env file."
                )
            from backend.retrieval.vector_store import PineconeVectorStore

            vector_store = PineconeVectorStore(
                api_key=config.PINECONE_API_KEY,
                index_name=config.PINECONE_INDEX_NAME,
            )
        else:
            raise ValueError(
                f"Unsupported VECTOR_BACKEND: {backend_name!r}. "
                "Supported values are 'qdrant' and 'pinecone'."
            )
        bm25_store = BM25Store(bm25_dir=config.BM25_DIR)
        reranker: BaseReranker | None = (
            CrossEncoderReranker(model_name=config.RERANKER_MODEL)
            if config.ENABLE_RERANKER
            else None
        )
        logger.info("RAG resources ready.")
        return cls(
            embedder=embedder,
            vector_store=vector_store,
            bm25_store=bm25_store,
            reranker=reranker,
        )

    def ensure_indexed(self, file_path: str) -> tuple[str, bool]:
        """Compute hash for *file_path* and ingest if not already cached.

        Returns ``(pdf_hash, cached)``.
        """
        pdf_hash = get_pdf_hash(file_path)
        if self.vector_store.check_embeddings_exist(pdf_hash):
            logger.info("PDF %s already embedded – returning cached.", pdf_hash)
            return pdf_hash, True

        logger.info("Ingesting new PDF (%s) …", pdf_hash)
        ingest_pdf(
            file_path,
            pdf_hash,
            embedder=self.embedder,
            vector_store=self.vector_store,
            bm25_store=self.bm25_store,
        )
        return pdf_hash, False

    def delete_document(self, pdf_hash: str) -> None:
        """Delete vector and BM25 indices for *pdf_hash*."""
        self.vector_store.delete_document(pdf_hash)
        if self.bm25_store is not None:
            self.bm25_store.delete_document(pdf_hash)

    def query(
        self,
        question: str,
        pdf_hash: str,
        *,
        top_k: int = 5,
        model: str | None = None,
    ) -> dict:
        """Retrieve relevant chunks for *question* and generate an answer."""
        logger.info("Question: %s", question)

        candidate_k = top_k * 3
        question_embedding = self.embedder.encode_query(question)
        dense_matches = self.vector_store.query(
            question_embedding.tolist(),
            pdf_hash=pdf_hash,
            top_k=candidate_k,
        )
        bm25_matches = (
            self.bm25_store.query(question, pdf_hash=pdf_hash, top_k=candidate_k)
            if self.bm25_store is not None
            else []
        )
        fused_matches = reciprocal_rank_fusion(
            dense_matches,
            bm25_matches,
            top_n=max(15, top_k),
        )
        if self.reranker is not None:
            matches = self.reranker.rerank(question, fused_matches, top_k=top_k)
        else:
            matches = fused_matches[:top_k]

        if not matches:
            return {
                "answer": "No relevant information found.",
                "sources": [],
                "pages": [],
            }

        context_parts: list[str] = []
        pages_seen: set[int] = set()
        sources: list[SourceItem] = []

        for match in matches:
            context_parts.append(match.text)
            pages_seen.add(match.page)
            sources.append(self._match_to_source(match))

        context = "\n\n".join(context_parts)
        source_pages = sorted(pages_seen)

        prompt = build_rag_prompt(context, question)
        answer = generate_answer(prompt, model=model)
        logger.info("Answer: %s", answer)

        return {"answer": answer, "sources": sources, "pages": source_pages}

    @staticmethod
    def _match_to_source(match: SearchMatch) -> SourceItem:
        """Convert a :class:`SearchMatch` into a :class:`SourceItem`."""
        chunk_id = match.chunk_id
        if chunk_id is None and "_" in match.id:
            suffix = match.id.rsplit("_", 1)[-1]
            if suffix.isdigit():
                chunk_id = int(suffix)
        return SourceItem(
            page=match.page,
            score=round(float(match.score), 4),
            text=match.text,
            chunk_id=chunk_id,
        )
