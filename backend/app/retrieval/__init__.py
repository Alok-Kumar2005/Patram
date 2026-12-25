"""Async hybrid retrieval, reranking, grounded answering, and citation validation."""

from backend.app.retrieval.citations import parse_llm_answer_json, validate_citations
from backend.app.retrieval.fusion import (
    build_metadata_filter,
    group_chunks_by_page,
    reciprocal_rank_fusion,
)
from backend.app.retrieval.language import detect_language, translate_query_to_english
from backend.app.retrieval.llm import LiteLLMClient, LLMClient, get_llm_client
from backend.app.retrieval.pipeline import (
    RetrievalDependencies,
    answer,
    build_default_dependencies,
    retrieve,
)
from backend.app.retrieval.prompts import (
    build_answer_system_prompt,
    build_answer_user_prompt,
    sanitize_untrusted_text,
)
from backend.app.retrieval.schemas import (
    NOT_FOUND_TEXT,
    AnswerResult,
    Citation,
    PageGroup,
    RetrievalConfig,
    RetrievalMode,
    RetrievalResult,
    RetrievedChunk,
)

__all__ = [
    "NOT_FOUND_TEXT",
    "AnswerResult",
    "Citation",
    "LLMClient",
    "LiteLLMClient",
    "PageGroup",
    "RetrievalConfig",
    "RetrievalDependencies",
    "RetrievalMode",
    "RetrievalResult",
    "RetrievedChunk",
    "answer",
    "build_answer_system_prompt",
    "build_answer_user_prompt",
    "build_default_dependencies",
    "build_metadata_filter",
    "detect_language",
    "get_llm_client",
    "group_chunks_by_page",
    "parse_llm_answer_json",
    "reciprocal_rank_fusion",
    "retrieve",
    "sanitize_untrusted_text",
    "translate_query_to_english",
    "validate_citations",
]
