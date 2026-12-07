"""PDF parsing and content hashing utilities."""

import hashlib
import logging

from langchain_community.document_loaders import PyMuPDFLoader
from langchain_core.documents import Document

logger = logging.getLogger(__name__)


def get_pdf_hash(file_path: str) -> str:
    """Return a short MD5 hex digest (12 chars) identifying a PDF file."""
    with open(file_path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()[:12]


def load_pdf(file_path: str) -> list[Document]:
    """Load a PDF file into LangChain Document pages using PyMuPDF."""
    logger.info("Loading PDF: %s", file_path)
    loader = PyMuPDFLoader(file_path)
    docs = loader.load()
    logger.info("Loaded %d pages from %s", len(docs), file_path)
    return docs
