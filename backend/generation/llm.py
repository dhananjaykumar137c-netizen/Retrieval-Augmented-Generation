"""Ollama LLM client wrapper."""

import logging

import ollama

from backend.config import LLM_MODEL
from backend.exceptions import classify_error

logger = logging.getLogger(__name__)


def generate_answer(prompt: str, *, model: str | None = None) -> str:
    """Generate an answer using Ollama for the given *prompt*."""
    active_model = model or LLM_MODEL
    logger.info("Generating answer with model=%s …", active_model)
    try:
        response = ollama.generate(model=active_model, prompt=prompt)
        return response["response"]
    except Exception as exc:
        classify_error(exc)
        raise
