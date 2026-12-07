"""Interactive terminal CLI entrypoint for the RAG system."""

import logging
import sys
from pathlib import Path

# Allow running directly as `python cli/run_cli.py` from repo root
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from backend.config import DEFAULT_PDF_PATH
from backend.services.rag_service import RAGService

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    """Ingest a PDF (if needed) and start an interactive Q&A loop."""
    rag_service = RAGService.from_config()

    pdf_file = DEFAULT_PDF_PATH
    pdf_hash, cached = rag_service.ensure_indexed(pdf_file)
    logger.info("PDF Hash: %s (cached=%s)", pdf_hash, cached)

    print("\nSystem ready! Ask your questions (type 'quit' to exit)")
    while True:
        question = input("\nYour question: ").strip()
        if question.lower() in ("quit", "exit", "q"):
            break
        if question:
            result = rag_service.query(question, pdf_hash)
            print(f"\nAnswer: {result['answer']}")
            print(f"Source pages: {result['pages']}")


if __name__ == "__main__":
    main()
