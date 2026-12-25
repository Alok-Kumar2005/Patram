"""Message and Q&A routes with Server-Sent Events streaming."""

from __future__ import annotations

import asyncio
import json
from typing import Annotated, Any, AsyncIterator
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel, Field
from slowapi import Limiter
from slowapi.util import get_remote_address
from sse_starlette.sse import EventSourceResponse

from backend.app.core.logging import get_logger
from backend.app.core.settings import get_settings
from backend.app.db.models import MessageRecord, MessageRole

from .deps import CurrentUserId, RepositoryDep

logger = get_logger(__name__)
router = APIRouter(tags=["messages"])
settings = get_settings()
limiter = Limiter(key_func=get_remote_address)


class MessageResponse(BaseModel):
    id: str
    role: str
    content: str
    citations: list[dict[str, Any]]
    created_at: str

    @classmethod
    def from_record(cls, record: MessageRecord) -> MessageResponse:
        return cls(
            id=str(record.id),
            role=record.role,
            content=record.content,
            citations=record.citations,
            created_at=record.created_at.isoformat(),
        )


class AskRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=5000)


class SSEStatusEvent(BaseModel):
    type: str = "status"
    status: str  # searching, writing, checking, retrying


class SSECitationEvent(BaseModel):
    type: str = "citations"
    citations: list[dict[str, Any]]


class SSEDoneEvent(BaseModel):
    type: str = "done"
    answer: str
    citations: list[dict[str, Any]]
    score: int | None = None
    attempts: int = 1
    low_confidence: bool = False
    unchecked: bool = False


class SSEErrorEvent(BaseModel):
    type: str = "error"
    message: str


@router.get("/chats/{chat_id}/messages", response_model=list[MessageResponse])
async def list_messages(
    chat_id: UUID,
    user_id: CurrentUserId,
    repo: RepositoryDep,
) -> list[MessageResponse]:
    """List all messages in a chat conversation."""
    # Verify chat ownership
    chat = await repo.get_chat(chat_id=chat_id, user_id=user_id)
    if not chat:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Chat {chat_id} not found.",
        )

    messages = await repo.list_messages(chat_id=chat_id, user_id=user_id)
    return [MessageResponse.from_record(m) for m in messages]


@router.post("/chats/{chat_id}/messages")
@limiter.limit(settings.chat_rate_limit if settings.rate_limit_enabled else "1000/minute")
async def ask_question(
    request: Request,
    chat_id: UUID,
    body: AskRequest,
    user_id: CurrentUserId,
    repo: RepositoryDep,
) -> EventSourceResponse:
    """Ask a question and stream the answer via Server-Sent Events.

    Event types:
    - status: { type: "status", status: "searching" | "writing" | "checking" | "retrying" }
    - citations: { type: "citations", citations: [...] }
    - done: { type: "done", answer: str, citations: [...], score?: int, attempts: int, low_confidence?: bool, unchecked?: bool }
    - error: { type: "error", message: str }
    """
    # Verify chat ownership
    chat = await repo.get_chat(chat_id=chat_id, user_id=user_id)
    if not chat:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Chat {chat_id} not found.",
        )

    if not chat.retrieval_id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No documents uploaded to this chat yet.",
        )

    async def event_generator() -> AsyncIterator[dict[str, Any]]:
        try:
            # Save user message
            await repo.add_message(
                chat_id=chat_id,
                user_id=user_id,
                role=MessageRole("user"),
                content=body.message,
            )

            # TODO: integrate with agent/corrective RAG workflow
            # For now, return a placeholder response

            yield {
                "event": "message",
                "data": SSEStatusEvent(status="searching").model_dump_json(),
            }
            await asyncio.sleep(0.5)

            yield {
                "event": "message",
                "data": SSEStatusEvent(status="writing").model_dump_json(),
            }
            await asyncio.sleep(0.5)

            # Placeholder answer
            answer_text = "This is a placeholder response. Agent integration pending."
            citations_list: list[dict[str, Any]] = []

            yield {
                "event": "message",
                "data": SSEDoneEvent(
                    answer=answer_text,
                    citations=citations_list,
                    score=None,
                    attempts=1,
                    unchecked=True,
                ).model_dump_json(),
            }

            # Save assistant message
            await repo.add_message(
                chat_id=chat_id,
                user_id=user_id,
                role=MessageRole("assistant"),
                content=answer_text,
                citations=citations_list,
            )

            # Auto-generate title after first message if none
            if not chat.title:
                generated_title = body.message[:50] + ("..." if len(body.message) > 50 else "")
                await repo.update_chat_title(chat_id=chat_id, user_id=user_id, title=generated_title)

        except Exception as e:
            logger.exception("ask_question_error", chat_id=str(chat_id), error=str(e))
            yield {
                "event": "message",
                "data": SSEErrorEvent(message=str(e)).model_dump_json(),
            }

    return EventSourceResponse(event_generator())


