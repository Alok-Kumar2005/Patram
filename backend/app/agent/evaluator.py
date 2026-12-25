"""Answer quality evaluator for corrective RAG."""

from __future__ import annotations

import os
from typing import Any, Literal

from pydantic import BaseModel, Field
from langchain_core.messages import AIMessage, HumanMessage

from backend.app.agent.models import create_judge_model
from backend.app.retrieval.citations import validate_citations
from backend.app.retrieval.schemas import RetrievedChunk
from backend.app.core.settings import Settings, get_settings
from backend.app.core.logging import get_logger

logger = get_logger(__name__)


class AnswerEvaluation(BaseModel):
    """Structured evaluation result from judge LLM."""
    
    score: int = Field(..., ge=1, le=10, description="Quality score from 1-10")
    grounded: bool = Field(..., description="Whether all claims are supported by passages")
    reason: str = Field(..., description="Explanation of score and grounding assessment")


EVAL_SYSTEM_PROMPT = """You are an expert evaluator assessing answer quality for a document Q&A system.

Evaluate the answer based on this rubric:
1. Does it answer the question?
2. Is every claim supported by the retrieved passages?
3. Are citations correct and present?
4. Is it in the right language for the question?

A justified "not found" answer scores high (9-10).
An unsupported claim or missing citation scores 6 or less.
An answer with hallucinations or extrapolations scores 3 or less.

Return your evaluation as JSON with:
- score: integer 1-10
- grounded: boolean (true if all claims supported by passages)
- reason: string explaining your assessment"""


EVAL_USER_TEMPLATE = """Question: {question}

Retrieved Passages:
{passages}

Draft Answer:
{answer}

Evaluate this answer according to the rubric."""


async def evaluate_answer(
    question: str,
    draft_answer: str,
    retrieved_chunks: list[RetrievedChunk],
    settings: Settings | None = None,
) -> AnswerEvaluation:
    """Evaluate an answer draft using the judge LLM.
    
    Args:
        question: Original user question.
        draft_answer: Agent's draft answer to evaluate.
        retrieved_chunks: Retrieved document chunks that were available.
        settings: Optional settings override.
        
    Returns:
        AnswerEvaluation: Structured evaluation result.
        
    Raises:
        ValueError: If evaluation fails or returns invalid output.
    """
    cfg = settings or get_settings()
    
    # Format passages
    passage_texts = []
    for idx, chunk in enumerate(retrieved_chunks, 1):
        citation = f"[{chunk.filename}, p. {chunk.page_number}]"
        passage_texts.append(f"Passage {idx}: {chunk.text}\n{citation}")
    
    passages_str = "\n\n".join(passage_texts)
    
    # Build prompt
    user_prompt = EVAL_USER_TEMPLATE.format(
        question=question,
        passages=passages_str,
        answer=draft_answer,
    )
    
    # Create judge model
    judge = create_judge_model(cfg)
    
    # Get structured output
    try:
        structured_judge = judge.with_structured_output(AnswerEvaluation)
        result = await structured_judge.ainvoke([
            {"role": "system", "content": EVAL_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ])
        
        logger.info(
            "answer_evaluated",
            score=result.score,
            grounded=result.grounded,
            reason=result.reason[:100],
        )
        
        return result
        
    except Exception as e:
        logger.error(
            "evaluation_failed",
            error=str(e),
            exc_info=True,
        )
        raise ValueError(f"Answer evaluation failed: {str(e)}")


def extract_last_ai_message(messages: list[Any]) -> str | None:
    """Extract content from the last AI message in a list.
    
    Args:
        messages: List of LangChain messages.
        
    Returns:
        str | None: Content of last AI message, or None if not found.
    """
    for msg in reversed(messages):
        if isinstance(msg, AIMessage):
            return str(msg.content)
    return None


def passes_citation_validation(draft: str, chunks: list[RetrievedChunk]) -> bool:
    """Check if draft has valid citations pointing to retrieved chunks.
    
    Args:
        draft: Answer draft text.
        chunks: Retrieved chunks available for citation.
        
    Returns:
        bool: True if draft has at least one valid citation.
    """
    # Simple citation extraction (matches [filename, p. N])
    import re
    citation_pattern = r'\[([^,\]]+),\s*p\.\s*(\d+)\]'
    matches = re.findall(citation_pattern, draft)
    
    if not matches:
        return False
    
    # Check if any citation points to a retrieved chunk
    chunk_refs = {(chunk.filename, chunk.page_number) for chunk in chunks}
    
    for filename, page_str in matches:
        try:
            page_num = int(page_str)
            if (filename.strip(), page_num) in chunk_refs:
                return True
        except ValueError:
            continue
    
    return False


def should_skip_evaluation(messages: list[Any]) -> bool:
    """Determine if we should skip evaluation (e.g., for small talk).
    
    Args:
        messages: Conversation messages.
        
    Returns:
        bool: True if evaluation should be skipped.
    """
    # Check if search_documents tool was called
    for msg in messages:
        if hasattr(msg, "tool_calls") and msg.tool_calls:
            for tool_call in msg.tool_calls:
                if tool_call.get("name") == "search_documents":
                    return False  # Document search was used, evaluate
    
    # No document search - skip evaluation
    return True
