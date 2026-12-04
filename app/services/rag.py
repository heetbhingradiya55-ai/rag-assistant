"""The full RAG pipeline:
Question -> (injection check) -> Embedding -> Similarity search -> Relevance check
         -> Context -> LLM -> (leak check) -> Answer + sources
"""
import logging

from app.core.prompts import (
    NOT_FOUND,
    REFUSAL,
    SYSTEM_PROMPT,
    build_user_prompt,
    leaks_system_prompt,
    injection_reason,
    looks_like_injection,
)
from app.services import llm
from app.services.retrieval import retrieve

logger = logging.getLogger(__name__)


def _result(answer: str, status: str, sources=None, usage=None) -> dict:
    return {"answer": answer, "status": status, "sources": sources or [], "usage": usage}


def answer_question(question: str) -> dict:
    # 1. Refuse obvious prompt-injection attempts without spending any tokens
    reason = injection_reason(question)
    if reason:
        logger.warning("Blocked suspected prompt injection (%s)", reason)
        return _result(REFUSAL, "blocked")

    # 2. Retrieve; keep only relevant chunks, and drop chunks that try to give instructions
    hits = retrieve(question)
    relevant = [h for h in hits if h["relevant"]]
    safe = [h for h in relevant if not looks_like_injection(h["text"])]
    if len(safe) < len(relevant):
        logger.warning("Dropped %d retrieved chunk(s) that looked like injections", len(relevant) - len(safe))

    # 3. Nothing relevant -> fixed answer, and the LLM is never called
    if not safe:
        return _result(NOT_FOUND, "not_found")

    # 4. Ask the LLM, restricted to the retrieved context
    result = llm.generate(SYSTEM_PROMPT, build_user_prompt(safe, question))
    usage = {"input_tokens": result.input_tokens, "output_tokens": result.output_tokens}
    logger.info("LLM usage: input=%d output=%d tokens", result.input_tokens, result.output_tokens)

    # 5. Post-check the reply
    text = result.text.strip()
    if leaks_system_prompt(text):
        logger.warning("Blocked an answer that leaked the system prompt")
        return _result(REFUSAL, "blocked", usage=usage)
    if NOT_FOUND.lower().rstrip(".") in text.lower():
        return _result(NOT_FOUND, "not_found", usage=usage)

    sources = [
        {"filename": h["filename"], "page": h["page"], "chunk_index": h["chunk_index"], "score": h["score"]}
        for h in safe
    ]
    return _result(text, "answered", sources, usage)
