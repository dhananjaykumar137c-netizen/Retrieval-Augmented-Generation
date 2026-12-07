"""Prompt templates for RAG question answering."""


def build_rag_prompt(context: str, question: str) -> str:
    """Format retrieved *context* and user *question* into the RAG prompt."""
    return (
        "Based on the following context, answer the question. "
        "If the answer is not in the context, say so.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {question}\n\n"
        "Answer:"
    )
