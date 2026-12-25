"""Agent factory using langchain.agents.create_agent."""

from __future__ import annotations

from typing import Any

from langchain.agents import create_agent
from langgraph.graph import StateGraph
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

from backend.app.agent.state import AgentState
from backend.app.agent.tools import search_documents
from backend.app.agent.models import create_agent_model
from backend.app.agent.middleware import create_pii_middleware, create_feedback_middleware
from backend.app.core.settings import Settings, get_settings
from backend.app.core.logging import get_logger

logger = get_logger(__name__)


SYSTEM_PROMPT = """You are a helpful AI assistant that answers questions based on uploaded documents.

When a user asks a factual question about documents:
1. Use the search_documents tool to find relevant information.
2. Base your answer ONLY on the retrieved passages.
3. Include citations in the format [filename, p. N] for each claim.
4. If the answer is not found in the documents, say "I could not find that information in the uploaded documents."

For general conversation or questions not requiring document search, respond naturally.

Always be accurate and cite your sources when answering from documents."""


def create_document_agent(
    checkpointer: AsyncPostgresSaver,
    settings: Settings | None = None,
) -> Any:
    """Create the inner agent using langchain.agents.create_agent.
    
    This agent:
    - Uses ChatLiteLLMRouter with Groq primary and Gemini fallback.
    - Has access to search_documents tool.
    - Applies PII middleware and feedback injection middleware.
    - Uses AsyncPostgresSaver for memory on the outer corrective RAG graph.
    
    Args:
        checkpointer: AsyncPostgresSaver for memory (applied to outer graph).
        settings: Optional settings override.
        
    Returns:
        Compiled agent graph (inner agent, without checkpointer).
    """
    cfg = settings or get_settings()
    
    logger.info("creating_document_agent")
    
    # Create model with Router
    model = create_agent_model(cfg)
    
    # Create tools
    tools = [search_documents]
    
    # Create middleware
    pii_middleware = create_pii_middleware()
    feedback_middleware = create_feedback_middleware()
    
    # Create agent using create_agent
    # Note: Checkpointer will be applied to the OUTER corrective RAG graph
    agent = create_agent(
        model=model,
        tools=tools,
        system_prompt=SYSTEM_PROMPT,
        state_schema=AgentState,
        middleware=[
            feedback_middleware,  # Inject feedback before model
            pii_middleware,       # Check/redact PII
        ],
        # No checkpointer here - will be on outer graph
    )
    
    logger.info("document_agent_created")
    
    return agent
