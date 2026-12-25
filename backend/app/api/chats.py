"""Chat management routes: create, list, get, rename, delete."""

from __future__ import annotations

from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field

from backend.app.core.logging import get_logger
from backend.app.db.models import ChatRecord

from .deps import CurrentUserId, RepositoryDep

logger = get_logger(__name__)
router = APIRouter(prefix="/chats", tags=["chats"])


class CreateChatRequest(BaseModel):
    title: str | None = Field(None, max_length=200)


class UpdateChatRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=200)


class ChatResponse(BaseModel):
    id: str
    title: str | None
    retrieval_id: str | None
    reader_provider: str | None
    reader_model: str | None
    created_at: str
    updated_at: str

    @classmethod
    def from_record(cls, record: ChatRecord) -> ChatResponse:
        return cls(
            id=str(record.id),
            title=record.title,
            retrieval_id=record.retrieval_id,
            reader_provider=record.reader_provider,
            reader_model=record.reader_model,
            created_at=record.created_at.isoformat(),
            updated_at=record.updated_at.isoformat(),
        )


@router.post("", response_model=ChatResponse, status_code=status.HTTP_201_CREATED)
async def create_chat(
    body: CreateChatRequest,
    user_id: CurrentUserId,
    repo: RepositoryDep,
) -> ChatResponse:
    """Create a new empty chat. Retrieval namespace assigned on first document upload."""
    chat = await repo.create_chat(user_id=user_id, title=body.title)
    logger.info("chat_created", chat_id=str(chat.id), user_id=str(user_id), title=body.title)
    return ChatResponse.from_record(chat)


@router.get("", response_model=list[ChatResponse])
async def list_chats(
    user_id: CurrentUserId,
    repo: RepositoryDep,
) -> list[ChatResponse]:
    """List all chats owned by the authenticated user."""
    chats = await repo.list_chats(user_id=user_id)
    return [ChatResponse.from_record(c) for c in chats]


@router.get("/{chat_id}", response_model=ChatResponse)
async def get_chat(
    chat_id: UUID,
    user_id: CurrentUserId,
    repo: RepositoryDep,
) -> ChatResponse:
    """Get a single chat by ID. Returns 404 if not found or not owned by user."""
    chat = await repo.get_chat(chat_id=chat_id, user_id=user_id)
    if not chat:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Chat {chat_id} not found.",
        )
    return ChatResponse.from_record(chat)


@router.patch("/{chat_id}", response_model=ChatResponse)
async def update_chat(
    chat_id: UUID,
    body: UpdateChatRequest,
    user_id: CurrentUserId,
    repo: RepositoryDep,
) -> ChatResponse:
    """Update chat title. Returns 404 if not found or not owned by user."""
    chat = await repo.update_chat_title(chat_id=chat_id, user_id=user_id, title=body.title)
    if not chat:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Chat {chat_id} not found.",
        )
    logger.info("chat_renamed", chat_id=str(chat_id), user_id=str(user_id), title=body.title)
    return ChatResponse.from_record(chat)


@router.delete("/{chat_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_chat(
    chat_id: UUID,
    user_id: CurrentUserId,
    repo: RepositoryDep,
) -> None:
    """Delete chat and all documents, pages, messages. Also removes Pinecone namespace (TODO)."""
    deleted = await repo.delete_chat(chat_id=chat_id, user_id=user_id)
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Chat {chat_id} not found.",
        )
    # TODO: also delete Pinecone namespace chat_<chat_id>
    logger.info("chat_deleted", chat_id=str(chat_id), user_id=str(user_id))


