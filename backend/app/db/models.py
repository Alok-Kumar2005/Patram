"""Domain models for Neon Postgres records."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

DocumentStatus = Literal["pending", "processing", "completed", "failed"]
PageStatus = Literal["pending", "completed", "failed"]
MessageRole = Literal["user", "assistant", "system"]


class UserRecord(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: UUID
    email: str
    password_hash: str | None = None
    is_guest: bool = False
    created_at: datetime


class ChatRecord(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: UUID
    user_id: UUID
    title: str | None = None
    retrieval_id: str | None = None
    reader_provider: str | None = None
    reader_model: str | None = None
    created_at: datetime
    updated_at: datetime


class DocumentRecord(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: UUID
    chat_id: UUID
    user_id: UUID
    filename: str
    file_sha256: str
    file_size_bytes: int
    page_count: int
    processed_pages: int = 0
    failed_pages: int = 0
    status: DocumentStatus = "pending"
    progress: float = 0.0
    error: str | None = None
    reader_provider: str
    reader_model: str
    parse_format: str
    chunk_strategy: str
    dpi: int
    created_at: datetime
    updated_at: datetime


class PageRecord(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: UUID
    document_id: UUID
    chat_id: UUID
    page_number: int
    parsed_text: str
    preview_jpeg: bytes | None = None
    status: PageStatus = "completed"
    error: str | None = None
    created_at: datetime


class MessageRecord(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: UUID
    chat_id: UUID
    user_id: UUID
    role: MessageRole
    content: str
    citations: list[dict[str, Any]] = Field(default_factory=list)
    created_at: datetime


class ParseCacheEntry(BaseModel):
    model_config = ConfigDict(frozen=True)

    cache_key: str
    file_sha256: str
    page_number: int
    format: str
    provider: str
    model: str
    prompt_version: str
    dpi: int
    parsed_text: str
    latency_ms: float | None = None
    created_at: datetime

