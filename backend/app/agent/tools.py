"""Agent tools for document search."""

from __future__ import annotations

import logging
from typing import Any

from langgraph.prebuilt import ToolRuntime
from langchain_core.tools import tool

from backend.app.core.logging import get_logger
from backend.app.retrieval.pipeline import answer
from backend.app.retrieval.schemas import RetrievalConfig
from backend.app.core.settings import get_settings

logger = get_logger(__name__)


@tool
async def search_documents(query: str, runtime: ToolRuntime) -> str:
    """Search uploaded documents and return relevant passages with citations.
    
    Use this tool to answer factual questions about the uploaded documents.
    The search will return passages from the documents with [filename, p. N] citations.
    
    If no documents have been uploaded (retrieval_id is empty), tell the user
    to upload a PDF first.
    
    Args:
        query: The search query or question to answer.
        runtime: Tool runtime context (automatically injected by LangChain).
        
    Returns:
        str: Retrieved passages with filename and page citations, or error message.
    """
    # Read retrieval_id from agent state through runtime
    state = runtime.state
    retrieval_id = state.get("retrieval_id", "")
    
    if not retrieval_id:
        return (
            "No documents have been uploaded yet. "
            "Please tell the user to upload a PDF document first."
        )
    
    logger.info(
        "search_documents tool invoked",
        query=query,
        retrieval_id=retrieval_id,
    )
    
    try:
        settings = get_settings()
        config = RetrievalConfig.from_settings(settings)
        
        # Call the existing retrieval pipeline
        result = await answer(
            collection=retrieval_id,
            query=query,
            config=config,
        )
        
        # Return if not found
        if result.not_found:
            return f"No relevant information found in the uploaded documents. Reason: {result.not_found_reason}"
        
        # Format retrieved chunks with citations
        formatted_passages = []
        for chunk in result.retrieved_chunks[:config.rerank_top_n]:
            citation = f"[{chunk.filename}, p. {chunk.page_number}]"
            formatted_passages.append(f"{chunk.text}\n{citation}")
        
        response = "\n\n".join(formatted_passages)
        
        logger.info(
            "search_documents completed",
            num_chunks=len(result.retrieved_chunks),
            retrieval_id=retrieval_id,
        )
        
        return response
        
    except Exception as e:
        logger.error(
            "search_documents failed",
            error=str(e),
            query=query,
            retrieval_id=retrieval_id,
            exc_info=True,
        )
        return f"Error searching documents: {str(e)}"
