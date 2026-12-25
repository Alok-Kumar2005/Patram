"""Chat and PDF document ingestion API endpoints."""

from __future__ import annotations

from datetime import datetime
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, File, HTTPException, Response, UploadFile, status
from pydantic import BaseModel

from backend.app.api.deps import CurrentUserId, IngestionManagerDep, RepositoryDep
from backend.app.core.settings import get_settings
from backend.app.db.models import ChatRecord, DocumentRecord
from backend.app.db.repository import ReaderMismatchError
from backend.app.ingestion.pdf import PdfValidationError, compute_sha256, validate_pdf

router = APIRouter(tags=["ingestion"])


class CreateChatRequest(BaseModel):
    title: str | None = None


class ChatResponse(BaseModel):
    id: UUID
    user_id: UUID
    title: str | None
    retrieval_id: str | None
    reader_provider: str | None
    reader_model: str | None
    created_at: datetime
    updated_at: datetime

    @classmethod
    def from_record(cls, record: ChatRecord) -> ChatResponse:
        return cls(**record.model_dump())


class DocumentResponse(BaseModel):
    id: UUID
    chat_id: UUID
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
    parse_format: str
    chunk_strategy: str
    dpi: int
    skipped: bool = False
    retrieval_id: str | None = None
    created_at: datetime
    updated_at: datetime

    @classmethod
    def from_record(
        cls,
        record: DocumentRecord,
        *,
        skipped: bool = False,
        retrieval_id: str | None = None,
    ) -> DocumentResponse:
        data = record.model_dump(exclude={"user_id"})
        return cls(**data, skipped=skipped, retrieval_id=retrieval_id)


@router.post("/chats", response_model=ChatResponse, status_code=status.HTTP_201_CREATED)
async def create_chat(
    body: CreateChatRequest,
    user_id: CurrentUserId,
    repo: RepositoryDep,
) -> ChatResponse:
    """Create a new chat with no vector collection/namespace yet."""
    await repo.ensure_user(user_id)
    chat = await repo.create_chat(user_id=user_id, title=body.title)
    return ChatResponse.from_record(chat)


@router.get("/chats", response_model=list[ChatResponse])
async def list_chats(
    user_id: CurrentUserId,
    repo: RepositoryDep,
) -> list[ChatResponse]:
    chats = await repo.list_chats(user_id=user_id)
    return [ChatResponse.from_record(c) for c in chats]


@router.get("/chats/{chat_id}", response_model=ChatResponse)
async def get_chat(
    chat_id: UUID,
    user_id: CurrentUserId,
    repo: RepositoryDep,
) -> ChatResponse:
    chat = await repo.get_chat(chat_id=chat_id, user_id=user_id)
    if chat is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Chat not found.")
    return ChatResponse.from_record(chat)


@router.post(
    "/chats/{chat_id}/documents",
    response_model=DocumentResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
async def upload_document(
    chat_id: UUID,
    user_id: CurrentUserId,
    repo: RepositoryDep,
    manager: IngestionManagerDep,
    response: Response,
    file: Annotated[UploadFile, File(...)],
) -> DocumentResponse:
    """Validate and enqueue a PDF for background ingestion into the chat's collection."""
    chat = await repo.get_chat(chat_id=chat_id, user_id=user_id)
    if chat is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Chat not found.")

    settings = get_settings()
    pdf_bytes = await file.read()
    filename = file.filename or "document.pdf"

    try:
        page_count = await validate_pdf(
            pdf_bytes,
            filename=filename,
            content_type=file.content_type,
            max_upload_mb=settings.max_upload_mb,
            max_pages=settings.max_pages,
        )
    except PdfValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    file_sha256 = compute_sha256(pdf_bytes)
    existing = await repo.get_document_by_sha256(
        chat_id=chat_id,
        user_id=user_id,
        file_sha256=file_sha256,
    )
    if existing is not None:
        response.status_code = status.HTTP_200_OK
        return DocumentResponse.from_record(
            existing,
            skipped=True,
            retrieval_id=chat.retrieval_id,
        )

    reader = manager._deps.reader  # noqa: SLF001
    try:
        chat = await manager.ensure_chat_collection(
            chat_id=chat_id,
            user_id=user_id,
            reader_provider=reader.provider,
            reader_model=reader.model,
        )
    except ReaderMismatchError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc

    assert chat.retrieval_id is not None

    document = await repo.create_document(
        chat_id=chat_id,
        user_id=user_id,
        filename=filename,
        file_sha256=file_sha256,
        file_size_bytes=len(pdf_bytes),
        page_count=page_count,
        reader_provider=reader.provider,
        reader_model=reader.model,
        parse_format=settings.parse_format,
        chunk_strategy=settings.chunk_strategy,
        dpi=settings.pdf_render_dpi,
    )
    manager.schedule(document=document, collection=chat.retrieval_id, pdf_bytes=pdf_bytes)

    return DocumentResponse.from_record(
        document,
        skipped=False,
        retrieval_id=chat.retrieval_id,
    )


@router.get("/chats/{chat_id}/documents", response_model=list[DocumentResponse])
async def list_documents(
    chat_id: UUID,
    user_id: CurrentUserId,
    repo: RepositoryDep,
) -> list[DocumentResponse]:
    chat = await repo.get_chat(chat_id=chat_id, user_id=user_id)
    if chat is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Chat not found.")
    docs = await repo.list_documents(chat_id=chat_id, user_id=user_id)
    return [
        DocumentResponse.from_record(d, retrieval_id=chat.retrieval_id)
        for d in docs
    ]


@router.get("/chats/{chat_id}/documents/{document_id}", response_model=DocumentResponse)
async def get_document(
    chat_id: UUID,
    document_id: UUID,
    user_id: CurrentUserId,
    repo: RepositoryDep,
) -> DocumentResponse:
    chat = await repo.get_chat(chat_id=chat_id, user_id=user_id)
    if chat is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Chat not found.")
    doc = await repo.get_document(document_id=document_id, user_id=user_id)
    if doc is None or doc.chat_id != chat_id:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")
    return DocumentResponse.from_record(doc, retrieval_id=chat.retrieval_id)


@router.post(
    "/chats/{chat_id}/documents/{document_id}/retry",
    response_model=DocumentResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
async def retry_document(
    chat_id: UUID,
    document_id: UUID,
    user_id: CurrentUserId,
    repo: RepositoryDep,
    manager: IngestionManagerDep,
) -> DocumentResponse:
    """Retry ingestion for a failed document using its staged PDF bytes."""
    chat = await repo.get_chat(chat_id=chat_id, user_id=user_id)
    if chat is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Chat not found.")
    doc = await repo.get_document(document_id=document_id, user_id=user_id)
    if doc is None or doc.chat_id != chat_id:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")
    if doc.status != "failed":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Only failed documents can be retried (current status: {doc.status}).",
        )
    if not chat.retrieval_id:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Chat has no assigned retrieval collection.",
        )
    pdf_bytes = await manager.load_staged_pdf(doc.id)
    if pdf_bytes is None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Staged PDF bytes are no longer available; please re-upload.",
        )

    doc = await repo.update_document_status(
        doc.id,
        status="pending",
        processed_pages=0,
        failed_pages=0,
        progress=0.0,
        error=None,
    )
    manager.schedule(document=doc, collection=chat.retrieval_id, pdf_bytes=pdf_bytes)
    return DocumentResponse.from_record(doc, retrieval_id=chat.retrieval_id)


@router.get("/chats/{chat_id}/documents/{document_id}/pages/{page_number}/preview")
async def get_page_preview(
    chat_id: UUID,
    document_id: UUID,
    page_number: int,
    user_id: CurrentUserId,
    repo: RepositoryDep,
) -> Response:
    """Return the compressed JPEG citation preview for a parsed page."""
    chat = await repo.get_chat(chat_id=chat_id, user_id=user_id)
    if chat is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Chat not found.")
    page = await repo.get_page(
        document_id=document_id,
        user_id=user_id,
        page_number=page_number,
    )
    if page is None or page.chat_id != chat_id or not page.preview_jpeg:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Page preview not found.")
    return Response(content=page.preview_jpeg, media_type="image/jpeg")
