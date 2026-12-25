"""Agent state schema with retrieval context."""

from __future__ import annotations

from typing import Annotated, NotRequired, TypedDict

from langchain.agents import AgentState as BaseAgentState
from langgraph.graph.message import add_messages
from langchain_core.messages import BaseMessage


class AgentState(TypedDict):
    """Extended agent state with retrieval_id for document search context.
    
    Fields:
        messages: Full conversation history (append-only).
        retrieval_id: Collection name/namespace for document search.
                     Empty at first; set after first successful PDF upload.
                     Loaded from chats table on each request.
    """
    
    messages: Annotated[list[BaseMessage], add_messages]
    retrieval_id: NotRequired[str]


class CorrectiveRAGState(TypedDict):
    """Outer corrective RAG state for answer quality loop.
    
    Fields:
        messages: Full conversation history passed to inner agent.
        retrieval_id: Collection name for document search.
        attempts: Number of times we've invoked the agent for current question.
        feedback: Evaluator's reason for rejecting the last draft (injected via middleware).
        best_draft: Best grounded draft so far (kept if retries exhausted).
    """
    
    messages: Annotated[list[BaseMessage], add_messages]
    retrieval_id: NotRequired[str]
    attempts: int
    feedback: NotRequired[str]
    best_draft: NotRequired[str]
