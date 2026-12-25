"""Page preview image endpoint for citation display."""

from __future__ import annotations

from uuid import UUID

from fastapi import APIRouter, HTTPException, Response, status

from backend.app.core.logging import get_logger

from .deps import CurrentUserId, RepositoryDep

logger = get_logger(__name__)
router = APIRouter(tags=["pages"])


@router.get("/documents/{document_id}/pages/{page_number}/image")
async def get_page_image(
    document_id: UUID,
    page_number: int,
    user_id: CurrentUserId,
    repo: RepositoryDep,
) -> Response:
    """Get page preview JPEG for citation display. Returns 404 if not owned by user."""
    if page_number < 1:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Page number must be >= 1.",
        )

    page = await repo.get_page(document_id=document_id, user_id=user_id, page_number=page_number)
    if not page:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Page {page_number} of document {document_id} not found.",
        )

    if not page.preview_jpeg:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Preview image not available for page {page_number}.",
        )

    return Response(content=page.preview_jpeg, media_type="image/jpeg")


@router.get("/chats/{chat_id}/documents/{document_id}/pages/{page_number}/image")
async def get_page_image_in_chat(
    chat_id: UUID,
    document_id: UUID,
    page_number: int,
    user_id: CurrentUserId,
    repo: RepositoryDep,
) -> Response:
    """Get page preview JPEG for citation display within a chat. Returns 404 if not owned by user."""
    # Verify document belongs to this chat and user
    doc = await repo.get_document(document_id=document_id, user_id=user_id)
    if not doc or doc.chat_id != chat_id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document {document_id} not found in chat {chat_id}.",
        )

    if page_number < 1:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Page number must be >= 1.",
        )

    page = await repo.get_page(document_id=document_id, user_id=user_id, page_number=page_number)
    if not page:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Page {page_number} of document {document_id} not found.",
        )

    if not page.preview_jpeg:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Preview image not available for page {page_number}.",
        )

    return Response(content=page.preview_jpeg, media_type="image/jpeg")
