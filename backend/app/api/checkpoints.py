"""Checkpoint history endpoint for debugging agent state."""

from __future__ import annotations

from typing import Any
from uuid import UUID

from fastapi import APIRouter, HTTPException, Request, status
from pydantic import BaseModel

from backend.app.core.logging import get_logger
from backend.app.db.pool import get_checkpoint_saver

from .deps import CurrentUserId, RepositoryDep

logger = get_logger(__name__)
router = APIRouter(tags=["checkpoints"])


class CheckpointResponse(BaseModel):
    checkpoint_id: str
    thread_id: str
    checkpoint_ns: str
    parent_checkpoint_id: str | None
    metadata: dict[str, Any]


@router.get("/chats/{chat_id}/checkpoints", response_model=list[CheckpointResponse])
async def list_checkpoints(
    chat_id: UUID,
    user_id: CurrentUserId,
    repo: RepositoryDep,
    request: Request,
) -> list[CheckpointResponse]:
    """List checkpoint history for a chat. Returns 404 if not owned by user."""
    # Verify chat ownership
    chat = await repo.get_chat(chat_id=chat_id, user_id=user_id)
    if not chat:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Chat {chat_id} not found.",
        )

    # Get checkpoint saver
    checkpointer = await get_checkpoint_saver()
    if not checkpointer:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Checkpoint storage not configured.",
        )

    # Thread ID format: chat_<chat_id>
    thread_id = f"chat_{chat_id}"
    
    try:
        # Use aget_tuple_history to list all checkpoints
        history = []
        async for state_snapshot in checkpointer.aget_tuple_history(
            config={"configurable": {"thread_id": thread_id}}
        ):
            checkpoint_config = state_snapshot.config
            parent_config = state_snapshot.parent_config
            metadata = state_snapshot.metadata

            history.append(
                CheckpointResponse(
                    checkpoint_id=checkpoint_config["configurable"].get("checkpoint_id", ""),
                    thread_id=thread_id,
                    checkpoint_ns=checkpoint_config["configurable"].get("checkpoint_ns", ""),
                    parent_checkpoint_id=(
                        parent_config["configurable"].get("checkpoint_id")
                        if parent_config
                        else None
                    ),
                    metadata=metadata,
                )
            )

        return history

    except Exception as e:
        logger.exception("checkpoint_list_error", chat_id=str(chat_id), error=str(e))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to retrieve checkpoint history.",
        ) from e


