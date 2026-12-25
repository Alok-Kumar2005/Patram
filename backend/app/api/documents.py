"""Document upload and status routes."""

from __future__ import annotations

import hashlib
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile, status
from fastapi.responses import Response
from pydantic import BaseModel
from slowapi import Limiter
from slowapi.util import get_remote_address

from backend.app.core.logging import get_logger
from backend.app.core.settings import get_settings
from backend.app.db.models import DocumentRecord

from .deps import CurrentUserId, IngestionManagerDep, RepositoryDep

logger = get_logger(__name__)
router = APIRouter(tags=["documents"])
settings = get_settings()
limiter = Limiter(key_func=get_remote_address)


class DocumentResponse(BaseModel):
    id: str
    chat_id: str
    filename: str
    file_sha256: str
    file_size_bytes: int
    page_count: int
    processed_pages: int
    failed_pages: int
    status: str
    progress: float
    error: str | None
    reader_provider: str
    reader_model: str
    created_at: str
    updated_at: str
    retrieval_id: str | None = None
    skipped: bool = False

    @classmethod
    def from_record(cls, record: DocumentRecord, retrieval_id: str | None = None, skipped: bool = False) -> DocumentResponse:
        return cls(
            id=str(record.id),
            chat_id=str(record.chat_id),
            filename=record.filename,
            file_sha256=record.file_sha256,
            file_size_bytes=record.file_size_bytes,
            page_count=record.page_count,
            processed_pages=record.processed_pages,
            failed_pages=record.failed_pages,
            status=record.status,
            progress=record.progress,
            error=record.error,
            reader_provider=record.reader_provider,
            reader_model=record.reader_model,
            created_at=record.created_at.isoformat(),
            updated_at=record.updated_at.isoformat(),
            retrieval_id=retrieval_id,
            skipped=skipped,
        )


class UploadResponse(BaseModel):
    id: str
    chat_id: str
    filename: str
    file_sha256: str
    file_size_bytes: int
    page_count: int
    status: str
    reader_provider: str
    reader_model: str
    retrieval_id: str | None = None
    skipped: bool = False


@router.post("/chats/{chat_id}/documents")
@limiter.limit(settings.upload_rate_limit if settings.rate_limit_enabled else "1000/minute")
async def upload_document(
    request: Request,
    chat_id: UUID,
    file: Annotated[UploadFile, File(...)],
    user_id: CurrentUserId,
    repo: RepositoryDep,
    manager: IngestionManagerDep,
) -> dict:
    """Upload a PDF to the chat. Returns immediately; processing happens async.
    
    Returns 200 if document already exists (deduplicated),
    202 if new document was created and scheduled for ingestion,
    409 if reader provider conflicts.
    """
    from backend.app.db.repository import ReaderMismatchError
    
    # Verify chat ownership
    chat = await repo.get_chat(chat_id=chat_id, user_id=user_id)
    if not chat:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Chat {chat_id} not found.",
        )

    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only PDF files are supported.",
        )

    # Read file content
    content = await file.read()
    if len(content) > settings.max_upload_mb * 1024 * 1024:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File exceeds {settings.max_upload_mb}MB limit.",
        )

    # Check if duplicate before submitting
    file_sha256 = hashlib.sha256(content).hexdigest()
    existing = await repo.get_document_by_sha256(
        chat_id=chat_id,
        user_id=user_id,
        file_sha256=file_sha256,
    )
    
    if existing:
        # Duplicate found - return 200 with existing document
        response_data = UploadResponse(
            id=str(existing.id),
            chat_id=str(existing.chat_id),
            filename=existing.filename,
            file_sha256=existing.file_sha256,
            file_size_bytes=existing.file_size_bytes,
            page_count=existing.page_count,
            status=existing.status,
            reader_provider=existing.reader_provider,
            reader_model=existing.reader_model,
            retrieval_id=chat.retrieval_id,
            skipped=True,
        )
        logger.info(
            "document_upload_skipped_duplicate",
            document_id=str(existing.id),
            chat_id=str(chat_id),
            user_id=str(user_id),
            filename=file.filename,
        )
        return Response(content=response_data.model_dump_json(), status_code=200, media_type="application/json")

    # Submit to ingestion manager (new file)
    try:
        document_id = await manager.submit_document(
            chat_id=chat_id,
            user_id=user_id,
            filename=file.filename,
            pdf_bytes=content,
        )
    except ReaderMismatchError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        )
    
    # Get document record and updated chat info for response
    document = await repo.get_document(document_id=document_id, user_id=user_id)
    if not document:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to retrieve created document.",
        )
    
    # Refresh chat to get retrieval_id if it was just assigned
    chat = await repo.get_chat(chat_id=chat_id, user_id=user_id)
    if not chat:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to retrieve chat.",
        )

    logger.info(
        "document_upload_submitted",
        document_id=str(document_id),
        chat_id=str(chat_id),
        user_id=str(user_id),
        filename=file.filename,
        size_bytes=len(content),
    )

    response_data = UploadResponse(
        id=str(document.id),
        chat_id=str(document.chat_id),
        filename=document.filename,
        file_sha256=document.file_sha256,
        file_size_bytes=document.file_size_bytes,
        page_count=document.page_count,
        status=document.status,
        reader_provider=document.reader_provider,
        reader_model=document.reader_model,
        retrieval_id=chat.retrieval_id,
        skipped=False,
    )
    return Response(content=response_data.model_dump_json(), status_code=202, media_type="application/json")


@router.get("/chats/{chat_id}/documents", response_model=list[DocumentResponse])
async def list_documents(
    chat_id: UUID,
    user_id: CurrentUserId,
    repo: RepositoryDep,
) -> list[DocumentResponse]:
    """List all documents in a chat with status and progress."""
    # Verify chat ownership
    chat = await repo.get_chat(chat_id=chat_id, user_id=user_id)
    if not chat:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Chat {chat_id} not found.",
        )

    documents = await repo.list_documents(chat_id=chat_id, user_id=user_id)
    return [DocumentResponse.from_record(d, retrieval_id=chat.retrieval_id) for d in documents]


@router.get("/documents/{document_id}", response_model=DocumentResponse)
async def get_document(
    document_id: UUID,
    user_id: CurrentUserId,
    repo: RepositoryDep,
) -> DocumentResponse:
    """Get document status and progress. Returns 404 if not owned by user."""
    document = await repo.get_document(document_id=document_id, user_id=user_id)
    if not document:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document {document_id} not found.",
        )
    
    # Get the chat to find retrieval_id
    chat = await repo.get_chat(chat_id=document.chat_id, user_id=user_id)
    retrieval_id = chat.retrieval_id if chat else None
    
    return DocumentResponse.from_record(document, retrieval_id=retrieval_id)


@router.post("/documents/{document_id}/retry")
async def retry_document(
    document_id: UUID,
    user_id: CurrentUserId,
    repo: RepositoryDep,
    manager: IngestionManagerDep,
) -> dict:
    """Retry a failed document ingestion."""
    document = await repo.get_document(document_id=document_id, user_id=user_id)
    if not document:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document {document_id} not found.",
        )

    if document.status != "failed":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Document status is {document.status}. Only failed documents can be retried.",
        )

    # TODO: implement retry in manager
    raise HTTPException(
        status_code=status.HTTP_501_NOT_IMPLEMENTED,
        detail="Retry functionality not yet implemented.",
    )


@router.post("/chats/{chat_id}/documents/{document_id}/retry")
async def retry_document_in_chat(
    chat_id: UUID,
    document_id: UUID,
    user_id: CurrentUserId,
    repo: RepositoryDep,
    manager: IngestionManagerDep,
) -> dict:
    """Retry a failed document ingestion within a chat."""
    # Verify document belongs to this chat and user
    document = await repo.get_document(document_id=document_id, user_id=user_id)
    if not document or document.chat_id != chat_id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document {document_id} not found in chat {chat_id}.",
        )

    if document.status != "failed":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Document status is {document.status}. Only failed documents can be retried.",
        )

    # Reload PDF from staged storage
    pdf_bytes = await manager.load_staged_pdf(document_id)
    if not pdf_bytes:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Could not load PDF for document {document_id}.",
        )

    # Reset document status to pending
    await repo.update_document_status(
        document_id,
        status="pending",
        processed_pages=0,
        failed_pages=0,
        progress=0.0,
        error=None,
    )

    # Re-schedule ingestion
    collection = (await repo.get_chat(chat_id=chat_id, user_id=user_id)).retrieval_id
    if not collection:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Chat has no retrieval_id.",
        )

    manager.schedule(
        document=await repo.get_document(document_id=document_id, user_id=user_id),
        collection=collection,
        pdf_bytes=pdf_bytes,
    )

    logger.info(
        "document_retry_scheduled",
        document_id=str(document_id),
        chat_id=str(chat_id),
        user_id=str(user_id),
    )

    return Response(
        content='{"status": "retrying", "document_id": "' + str(document_id) + '"}',
        status_code=202,
        media_type="application/json",
    )
