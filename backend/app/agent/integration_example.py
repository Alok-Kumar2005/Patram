"""Example integration of agent system with FastAPI.

This file shows how to integrate the agent into the FastAPI backend.
It is NOT meant to be imported directly - copy the patterns into your API routes.
"""

from __future__ import annotations

from typing import AsyncIterator
from uuid import UUID

from fastapi import FastAPI, HTTPException, Depends
from pydantic import BaseModel
from langchain_core.messages import HumanMessage
from psycopg_pool import AsyncConnectionPool

from backend.app.agent import (
    create_corrective_rag_graph,
    create_checkpointer,
    create_checkpoint_pool,
    close_checkpoint_pool,
)
from backend.app.db.repository import DatabaseRepository
from backend.app.core.settings import get_settings
from backend.app.core.logging import get_logger

logger = get_logger(__name__)


# Request/Response Models
class ChatRequest(BaseModel):
    """Request to send a message in a chat."""
    chat_id: UUID
    message: str


class ChatResponse(BaseModel):
    """Response with agent's answer."""
    answer: str
    low_confidence: bool = False
    unchecked: bool = False


# Global state (in production, use proper lifecycle management)
_checkpoint_pool: AsyncConnectionPool | None = None
_agent_graph = None


async def get_agent_graph():
    """Get or create the agent graph (singleton pattern)."""
    global _agent_graph, _checkpoint_pool
    
    if _agent_graph is None:
        logger.info("initializing_agent_graph")
        settings = get_settings()
        
        # Create checkpoint pool
        _checkpoint_pool = await create_checkpoint_pool(settings)
        
        # Create checkpointer
        checkpointer = await create_checkpointer(_checkpoint_pool, settings)
        
        # Create graph
        _agent_graph = create_corrective_rag_graph(checkpointer, settings)
        
        logger.info("agent_graph_initialized")
    
    return _agent_graph


async def cleanup_agent():
    """Cleanup agent resources on shutdown."""
    global _checkpoint_pool
    
    if _checkpoint_pool is not None:
        await close_checkpoint_pool(_checkpoint_pool)
        _checkpoint_pool = None
    
    logger.info("agent_cleaned_up")


# Example FastAPI integration
app = FastAPI()


@app.on_event("startup")
async def startup_event():
    """Initialize agent on startup."""
    await get_agent_graph()


@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup agent on shutdown."""
    await cleanup_agent()


@app.post("/chat", response_model=ChatResponse)
async def chat_endpoint(
    request: ChatRequest,
    graph=Depends(get_agent_graph),
) -> ChatResponse:
    """Send a message and get agent response.
    
    Flow:
    1. Load chat from database to get retrieval_id
    2. Invoke agent graph with message and retrieval_id
    3. Extract final answer from result
    4. Save messages to database
    5. Return response
    """
    settings = get_settings()
    
    # Load chat
    async with DatabaseRepository(settings.database_url) as db:
        chat = await db.get_chat(request.chat_id)
        if chat is None:
            raise HTTPException(status_code=404, detail="Chat not found")
        
        # Check ownership (in production, verify user_id from auth)
        # user_id = request.state.user_id
        # if chat.user_id != user_id:
        #     raise HTTPException(status_code=403, detail="Forbidden")
    
    # Prepare state
    state = {
        "messages": [HumanMessage(content=request.message)],
        "retrieval_id": chat.retrieval_id or "",
        "attempts": 0,
    }
    
    # Invoke agent
    try:
        result = await graph.ainvoke(
            state,
            config={
                "configurable": {
                    "thread_id": str(request.chat_id),
                },
            },
        )
        
        # Extract answer from final AI message
        messages = result.get("messages", [])
        answer = ""
        for msg in reversed(messages):
            if hasattr(msg, "content") and msg.content:
                answer = str(msg.content)
                break
        
        if not answer:
            answer = "I apologize, but I couldn't generate a response."
        
        # Check for low confidence or unchecked markers
        best_draft = result.get("best_draft", "")
        low_confidence = "low_confidence" in best_draft
        unchecked = "unchecked" in best_draft
        
        # Save messages to database
        async with DatabaseRepository(settings.database_url) as db:
            # Save user message
            await db.create_message(
                chat_id=request.chat_id,
                user_id=chat.user_id,
                role="user",
                content=request.message,
            )
            
            # Save assistant message
            await db.create_message(
                chat_id=request.chat_id,
                user_id=chat.user_id,
                role="assistant",
                content=answer,
            )
        
        return ChatResponse(
            answer=answer,
            low_confidence=low_confidence,
            unchecked=unchecked,
        )
        
    except Exception as e:
        logger.error(
            "chat_error",
            chat_id=str(request.chat_id),
            error=str(e),
            exc_info=True,
        )
        raise HTTPException(
            status_code=500,
            detail=f"Chat error: {str(e)}",
        )


@app.post("/chat/stream")
async def chat_stream_endpoint(
    request: ChatRequest,
    graph=Depends(get_agent_graph),
) -> AsyncIterator[str]:
    """Stream agent response (for real-time UI updates).
    
    Uses LangGraph's astream for streaming responses.
    """
    settings = get_settings()
    
    # Load chat
    async with DatabaseRepository(settings.database_url) as db:
        chat = await db.get_chat(request.chat_id)
        if chat is None:
            raise HTTPException(status_code=404, detail="Chat not found")
    
    # Prepare state
    state = {
        "messages": [HumanMessage(content=request.message)],
        "retrieval_id": chat.retrieval_id or "",
        "attempts": 0,
    }
    
    # Stream response
    try:
        async for chunk in graph.astream(
            state,
            config={
                "configurable": {
                    "thread_id": str(request.chat_id),
                },
            },
        ):
            # Extract content from chunk
            if "agent" in chunk:
                messages = chunk["agent"].get("messages", [])
                for msg in messages:
                    if hasattr(msg, "content") and msg.content:
                        yield f"data: {msg.content}\n\n"
        
        # Send done signal
        yield "data: [DONE]\n\n"
        
    except Exception as e:
        logger.error(
            "stream_error",
            chat_id=str(request.chat_id),
            error=str(e),
            exc_info=True,
        )
        yield f"data: [ERROR] {str(e)}\n\n"


@app.post("/upload")
async def upload_endpoint(
    chat_id: UUID,
    # file: UploadFile = File(...),
):
    """Handle PDF upload and set retrieval_id.
    
    Flow:
    1. Validate and process PDF
    2. Create Pinecone namespace (chat_<uuid>)
    3. Update chat.retrieval_id in database
    4. Return success
    """
    settings = get_settings()
    
    # Process PDF (existing ingestion pipeline)
    # ...
    
    # Update chat with retrieval_id
    retrieval_id = f"chat_{chat_id}"
    async with DatabaseRepository(settings.database_url) as db:
        await db.update_chat(
            chat_id=chat_id,
            updates={"retrieval_id": retrieval_id},
        )
    
    return {"message": "PDF uploaded successfully", "retrieval_id": retrieval_id}


# Example: Load conversation history on session start
@app.get("/chat/{chat_id}/history")
async def get_history(chat_id: UUID):
    """Load conversation history from messages table.
    
    This is FAST because messages are in our database.
    Checkpoints are for agent memory, not for displaying history.
    """
    settings = get_settings()
    
    async with DatabaseRepository(settings.database_url) as db:
        messages = await db.get_messages(chat_id)
    
    return {
        "messages": [
            {
                "role": msg.role,
                "content": msg.content,
                "created_at": msg.created_at.isoformat(),
            }
            for msg in messages
        ]
    }
