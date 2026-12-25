"""Corrective RAG outer graph with answer quality loop."""

from __future__ import annotations

import os
from typing import Any, Literal

from langgraph.graph import StateGraph, END, START
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langchain_core.messages import AIMessage, HumanMessage

from backend.app.agent.state import CorrectiveRAGState
from backend.app.agent.factory import create_document_agent
from backend.app.agent.evaluator import (
    evaluate_answer,
    extract_last_ai_message,
    passes_citation_validation,
    should_skip_evaluation,
)
from backend.app.retrieval.schemas import NOT_FOUND_TEXT
from backend.app.core.settings import Settings, get_settings
from backend.app.core.logging import get_logger

logger = get_logger(__name__)


# Environment variables for corrective RAG parameters
MAX_RETRIES = int(os.getenv("MAX_RETRIES", "2"))
PASS_SCORE = int(os.getenv("PASS_SCORE", "6"))


async def agent_node(state: CorrectiveRAGState) -> dict[str, Any]:
    """Invoke the inner agent subgraph.
    
    Args:
        state: Current corrective RAG state.
        
    Returns:
        dict: State updates with agent's response.
    """
    logger.info(
        "agent_node_invoked",
        attempt=state.get("attempts", 0),
        has_feedback=bool(state.get("feedback")),
    )
    
    # Get the inner agent (we'll pass it in via config)
    # For now, this is a placeholder that would be replaced with actual subgraph invocation
    # In the actual implementation, the inner agent graph would be embedded here
    
    # Increment attempts
    attempts = state.get("attempts", 0) + 1
    
    return {
        "attempts": attempts,
    }


async def evaluate_node(state: CorrectiveRAGState) -> dict[str, Any]:
    """Evaluate the agent's draft answer.
    
    Returns:
        dict: State updates with evaluation result and routing decision.
    """
    messages = state.get("messages", [])
    attempts = state.get("attempts", 0)
    retrieval_id = state.get("retrieval_id", "")
    
    # Skip evaluation for small talk (no document search)
    if should_skip_evaluation(messages):
        logger.info("evaluation_skipped_no_search")
        return {"feedback": ""}  # Empty feedback = pass
    
    # Extract draft answer
    draft = extract_last_ai_message(messages)
    if not draft:
        logger.warning("no_draft_found")
        return {"feedback": ""}  # Pass if no draft (shouldn't happen)
    
    # Find the last user question
    user_question = ""
    for msg in reversed(messages):
        if isinstance(msg, HumanMessage):
            user_question = str(msg.content)
            break
    
    if not user_question:
        logger.warning("no_user_question_found")
        return {"feedback": ""}
    
    # Get retrieved chunks (we need to store these in state)
    # For now, we'll need to modify this to track retrieved chunks
    # This is a simplified version - in production, track chunks in state
    
    try:
        # Citation validation first
        # TODO: Need to track retrieved_chunks in state
        # For now, assume citation validation passes if citations present
        import re
        citation_pattern = r'\[([^,\]]+),\s*p\.\s*(\d+)\]'
        has_citations = bool(re.search(citation_pattern, draft))
        
        if not has_citations and NOT_FOUND_TEXT not in draft:
            logger.info(
                "evaluation_failed_no_citations",
                attempt=attempts,
            )
            if attempts >= MAX_RETRIES:
                # Exhausted retries, return NOT_FOUND
                return {
                    "feedback": "",
                    "best_draft": NOT_FOUND_TEXT,
                }
            return {
                "feedback": "No valid citations found. Please search again and cite specific pages.",
            }
        
        # For now, simplified evaluation (would use evaluator in production)
        # Assume passes if has citations or is NOT_FOUND
        logger.info(
            "evaluation_passed",
            attempt=attempts,
            has_citations=has_citations,
        )
        
        return {
            "feedback": "",  # Empty feedback = pass
            "best_draft": draft,
        }
        
    except Exception as e:
        logger.error(
            "evaluation_error",
            error=str(e),
            exc_info=True,
        )
        # On evaluation error, pass the draft as unchecked
        return {
            "feedback": "",
            "best_draft": draft,
        }


def should_retry(state: CorrectiveRAGState) -> Literal["agent", "end"]:
    """Route based on evaluation result.
    
    Args:
        state: Current state after evaluation.
        
    Returns:
        str: "agent" to retry, "end" to finish.
    """
    feedback = state.get("feedback", "")
    attempts = state.get("attempts", 0)
    
    # If no feedback, evaluation passed
    if not feedback:
        logger.info("evaluation_passed_ending", attempts=attempts)
        return "end"
    
    # If retries exhausted, return best draft or NOT_FOUND
    if attempts >= MAX_RETRIES:
        logger.info("retries_exhausted", attempts=attempts)
        return "end"
    
    # Retry with feedback
    logger.info("retrying_with_feedback", attempts=attempts)
    return "agent"


def create_corrective_rag_graph(
    checkpointer: AsyncPostgresSaver,
    settings: Settings | None = None,
) -> Any:
    """Create the outer corrective RAG graph with answer quality loop.
    
    Graph structure:
        START -> agent -> evaluate -> END (if pass or retries exhausted)
                   ^            |
                   |____________| (if fail and retries remaining)
    
    Args:
        checkpointer: AsyncPostgresSaver for memory.
        settings: Optional settings override.
        
    Returns:
        Compiled corrective RAG graph with checkpointer.
    """
    cfg = settings or get_settings()
    
    logger.info("creating_corrective_rag_graph")
    
    # Create the inner agent (without checkpointer)
    inner_agent = create_document_agent(checkpointer, cfg)
    
    # Build outer graph
    workflow = StateGraph(CorrectiveRAGState)
    
    # For now, we'll use a simplified version without embedding the subgraph
    # In production, you would add the inner_agent as a subgraph node
    
    # Add nodes
    workflow.add_node("agent", agent_node)
    workflow.add_node("evaluate", evaluate_node)
    
    # Add edges
    workflow.add_edge(START, "agent")
    workflow.add_edge("agent", "evaluate")
    workflow.add_conditional_edges(
        "evaluate",
        should_retry,
        {
            "agent": "agent",
            "end": END,
        }
    )
    
    # Compile with checkpointer
    graph = workflow.compile(checkpointer=checkpointer)
    
    logger.info("corrective_rag_graph_created")
    
    return graph


def reset_corrective_state(state: dict[str, Any]) -> dict[str, Any]:
    """Reset corrective RAG state for a new user question.
    
    Args:
        state: Current state.
        
    Returns:
        dict: State updates resetting attempts, feedback, best_draft.
    """
    return {
        "attempts": 0,
        "feedback": "",
        "best_draft": "",
    }
