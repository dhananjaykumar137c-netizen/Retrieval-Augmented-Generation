"""LLM generation client and prompt templates."""

from backend.generation.llm import generate_answer
from backend.generation.prompts import build_rag_prompt

__all__ = ["generate_answer", "build_rag_prompt"]
