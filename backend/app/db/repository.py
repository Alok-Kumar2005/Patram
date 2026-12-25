"""Async repository interface and Neon Postgres implementation."""

from __future__ import annotations

import json
from typing import Any, Protocol
from uuid import UUID, uuid4

from psycopg_pool import AsyncConnectionPool

from backend.app.db.models import (
    ChatRecord,
    DocumentRecord,
    DocumentStatus,
    MessageRecord,
    MessageRole,
    PageRecord,
    PageStatus,
    ParseCacheEntry,
    UserRecord,
)


class StoreRepository(Protocol):
    """Async persistence contract with strict user ownership checks."""

    async def ensure_user(self, user_id: UUID, email: str | None = None) -> UserRecord: ...
    
    async def create_user(self, email: str, password_hash: str, is_guest: bool = False) -> UserRecord: ...
    
    async def get_user_by_email(self, email: str) -> UserRecord | None: ...
    
    async def get_user_by_id(self, user_id: UUID) -> UserRecord | None: ...
    
    async def delete_user(self, user_id: UUID) -> bool: ...

    async def create_chat(self, user_id: UUID, title: str | None = None) -> ChatRecord: ...

    async def get_chat(self, chat_id: UUID, user_id: UUID) -> ChatRecord | None: ...

    async def list_chats(self, user_id: UUID) -> list[ChatRecord]: ...
    
    async def update_chat_title(self, chat_id: UUID, user_id: UUID, title: str) -> ChatRecord | None: ...
    
    async def delete_chat(self, chat_id: UUID, user_id: UUID) -> bool: ...

    async def get_chat(self, chat_id: UUID, user_id: UUID) -> ChatRecord | None: ...

    async def list_chats(self, user_id: UUID) -> list[ChatRecord]: ...

    async def assign_chat_retrieval_id(
        self,
        chat_id: UUID,
        user_id: UUID,
        retrieval_id: str,
        reader_provider: str,
        reader_model: str,
    ) -> ChatRecord: ...

    async def get_document_by_sha256(
        self,
        chat_id: UUID,
        user_id: UUID,
        file_sha256: str,
    ) -> DocumentRecord | None: ...

    async def create_document(
        self,
        *,
        chat_id: UUID,
        user_id: UUID,
        filename: str,
        file_sha256: str,
        file_size_bytes: int,
        page_count: int,
        reader_provider: str,
        reader_model: str,
        parse_format: str,
        chunk_strategy: str,
        dpi: int,
    ) -> DocumentRecord: ...

    async def get_document(self, document_id: UUID, user_id: UUID) -> DocumentRecord | None: ...

    async def list_documents(self, chat_id: UUID, user_id: UUID) -> list[DocumentRecord]: ...

    async def update_document_status(
        self,
        document_id: UUID,
        *,
        status: DocumentStatus,
        processed_pages: int | None = None,
        failed_pages: int | None = None,
        progress: float | None = None,
        error: str | None = None,
    ) -> DocumentRecord: ...

    async def mark_stuck_documents_failed(self, reason: str) -> int: ...

    async def upsert_page(
        self,
        *,
        document_id: UUID,
        chat_id: UUID,
        page_number: int,
        parsed_text: str,
        preview_jpeg: bytes | None,
        status: PageStatus,
        error: str | None = None,
    ) -> PageRecord: ...

    async def get_page(
        self,
        document_id: UUID,
        user_id: UUID,
        page_number: int,
    ) -> PageRecord | None: ...

    async def list_pages(self, document_id: UUID, user_id: UUID) -> list[PageRecord]: ...

    async def add_message(
        self,
        *,
        chat_id: UUID,
        user_id: UUID,
        role: MessageRole,
        content: str,
        citations: list[dict[str, Any]] | None = None,
    ) -> MessageRecord: ...

    async def list_messages(self, chat_id: UUID, user_id: UUID) -> list[MessageRecord]: ...

    async def get_parse_cache(self, cache_key: str) -> ParseCacheEntry | None: ...

    async def put_parse_cache(
        self,
        *,
        cache_key: str,
        file_sha256: str,
        page_number: int,
        format: str,
        provider: str,
        model: str,
        prompt_version: str,
        dpi: int,
        parsed_text: str,
        latency_ms: float | None = None,
    ) -> ParseCacheEntry: ...


class ReaderMismatchError(ValueError):
    """Raised when uploading a document parsed by a different reader provider into a chat."""


class PostgresRepository:
    """Async Neon Postgres repository backed by ``psycopg_pool.AsyncConnectionPool``."""

    def __init__(self, pool: AsyncConnectionPool) -> None:
        self._pool = pool

    async def ensure_user(self, user_id: UUID, email: str | None = None) -> UserRecord:
        resolved_email = email or f"{user_id}@users.local"
        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    INSERT INTO users (id, email, password_hash, is_guest)
                    VALUES (%s, %s, NULL, FALSE)
                    ON CONFLICT (id) DO UPDATE SET id = EXCLUDED.id
                    RETURNING id, email, password_hash, is_guest, created_at;
                    """,
                    (user_id, resolved_email),
                )
                row = await cur.fetchone()
            await conn.commit()
        return UserRecord.model_validate(row)

    async def create_user(self, email: str, password_hash: str, is_guest: bool = False) -> UserRecord:
        user_id = uuid4()
        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    INSERT INTO users (id, email, password_hash, is_guest)
                    VALUES (%s, %s, %s, %s)
                    RETURNING id, email, password_hash, is_guest, created_at;
                    """,
                    (user_id, email, password_hash, is_guest),
                )
                row = await cur.fetchone()
            await conn.commit()
        return UserRecord.model_validate(row)

    async def get_user_by_email(self, email: str) -> UserRecord | None:
        async with self._pool.connection() as conn, conn.cursor() as cur:
            await cur.execute(
                "SELECT id, email, password_hash, is_guest, created_at FROM users WHERE email = %s;",
                (email,),
            )
            row = await cur.fetchone()
        return UserRecord.model_validate(row) if row else None

    async def get_user_by_id(self, user_id: UUID) -> UserRecord | None:
        async with self._pool.connection() as conn, conn.cursor() as cur:
            await cur.execute(
                "SELECT id, email, password_hash, is_guest, created_at FROM users WHERE id = %s;",
                (user_id,),
            )
            row = await cur.fetchone()
        return UserRecord.model_validate(row) if row else None

    async def delete_user(self, user_id: UUID) -> bool:
        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute("DELETE FROM users WHERE id = %s;", (user_id,))
                deleted = (cur.rowcount or 0) > 0
            await conn.commit()
        return deleted

    async def create_chat(self, user_id: UUID, title: str | None = None) -> ChatRecord:
        chat_id = uuid4()
        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    INSERT INTO chats (id, user_id, title, retrieval_id)
                    VALUES (%s, %s, %s, NULL)
                    RETURNING id, user_id, title, retrieval_id,
                              reader_provider, reader_model, created_at, updated_at;
                    """,
                    (chat_id, user_id, title),
                )
                row = await cur.fetchone()
            await conn.commit()
        return ChatRecord.model_validate(row)

    async def get_chat(self, chat_id: UUID, user_id: UUID) -> ChatRecord | None:
        async with self._pool.connection() as conn, conn.cursor() as cur:
            await cur.execute(
                """
                    SELECT id, user_id, title, retrieval_id,
                           reader_provider, reader_model, created_at, updated_at
                    FROM chats
                    WHERE id = %s AND user_id = %s;
                    """,
                (chat_id, user_id),
            )
            row = await cur.fetchone()
        return ChatRecord.model_validate(row) if row else None

    async def list_chats(self, user_id: UUID) -> list[ChatRecord]:
        async with self._pool.connection() as conn, conn.cursor() as cur:
            await cur.execute(
                """
                    SELECT id, user_id, title, retrieval_id,
                           reader_provider, reader_model, created_at, updated_at
                    FROM chats
                    WHERE user_id = %s
                    ORDER BY created_at DESC;
                    """,
                (user_id,),
            )
            rows = await cur.fetchall()
        return [ChatRecord.model_validate(row) for row in rows]

    async def update_chat_title(self, chat_id: UUID, user_id: UUID, title: str) -> ChatRecord | None:
        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    UPDATE chats
                    SET title = %s, updated_at = NOW()
                    WHERE id = %s AND user_id = %s
                    RETURNING id, user_id, title, retrieval_id,
                              reader_provider, reader_model, created_at, updated_at;
                    """,
                    (title, chat_id, user_id),
                )
                row = await cur.fetchone()
            await conn.commit()
        return ChatRecord.model_validate(row) if row else None

    async def delete_chat(self, chat_id: UUID, user_id: UUID) -> bool:
        """Delete chat and all dependent documents, pages, messages (cascade)."""
        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    "DELETE FROM chats WHERE id = %s AND user_id = %s;",
                    (chat_id, user_id),
                )
                deleted = (cur.rowcount or 0) > 0
            await conn.commit()
        return deleted

    async def assign_chat_retrieval_id(
        self,
        chat_id: UUID,
        user_id: UUID,
        retrieval_id: str,
        reader_provider: str,
        reader_model: str,
    ) -> ChatRecord:
        """Atomically assign retrieval_id and reader provider on first upload.

        Uses ``COALESCE`` so concurrent first uploads always agree on the same namespace.
        Rejects mixing Gemini and Patram parses in one chat namespace.
        """
        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    UPDATE chats
                    SET retrieval_id = COALESCE(retrieval_id, %s),
                        reader_provider = COALESCE(reader_provider, %s),
                        reader_model = COALESCE(reader_model, %s),
                        updated_at = NOW()
                    WHERE id = %s AND user_id = %s
                    RETURNING id, user_id, title, retrieval_id,
                              reader_provider, reader_model, created_at, updated_at;
                    """,
                    (retrieval_id, reader_provider, reader_model, chat_id, user_id),
                )
                row = await cur.fetchone()
            await conn.commit()

        if row is None:
            raise LookupError(f"Chat {chat_id} not found for user {user_id}.")
        chat = ChatRecord.model_validate(row)
        if chat.reader_provider and chat.reader_provider != reader_provider:
            raise ReaderMismatchError(
                f"Chat {chat_id} is locked to reader provider {chat.reader_provider!r}; "
                f"cannot mix {reader_provider!r} parses in the same collection."
            )
        return chat

    async def get_document_by_sha256(
        self,
        chat_id: UUID,
        user_id: UUID,
        file_sha256: str,
    ) -> DocumentRecord | None:
        async with self._pool.connection() as conn, conn.cursor() as cur:
            await cur.execute(
                """
                    SELECT *
                    FROM documents
                    WHERE chat_id = %s AND user_id = %s AND file_sha256 = %s;
                    """,
                (chat_id, user_id, file_sha256),
            )
            row = await cur.fetchone()
        return DocumentRecord.model_validate(row) if row else None

    async def create_document(
        self,
        *,
        chat_id: UUID,
        user_id: UUID,
        filename: str,
        file_sha256: str,
        file_size_bytes: int,
        page_count: int,
        reader_provider: str,
        reader_model: str,
        parse_format: str,
        chunk_strategy: str,
        dpi: int,
    ) -> DocumentRecord:
        doc_id = uuid4()
        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    INSERT INTO documents (
                        id, chat_id, user_id, filename, file_sha256,
                        file_size_bytes, page_count, status, progress,
                        reader_provider, reader_model, parse_format,
                        chunk_strategy, dpi
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, 'pending', 0.0, %s, %s, %s, %s, %s)
                    RETURNING *;
                    """,
                    (
                        doc_id,
                        chat_id,
                        user_id,
                        filename,
                        file_sha256,
                        file_size_bytes,
                        page_count,
                        reader_provider,
                        reader_model,
                        parse_format,
                        chunk_strategy,
                        dpi,
                    ),
                )
                row = await cur.fetchone()
            await conn.commit()
        return DocumentRecord.model_validate(row)

    async def get_document(self, document_id: UUID, user_id: UUID) -> DocumentRecord | None:
        async with self._pool.connection() as conn, conn.cursor() as cur:
            await cur.execute(
                "SELECT * FROM documents WHERE id = %s AND user_id = %s;",
                (document_id, user_id),
            )
            row = await cur.fetchone()
        return DocumentRecord.model_validate(row) if row else None

    async def list_documents(self, chat_id: UUID, user_id: UUID) -> list[DocumentRecord]:
        async with self._pool.connection() as conn, conn.cursor() as cur:
            await cur.execute(
                """
                    SELECT *
                    FROM documents
                    WHERE chat_id = %s AND user_id = %s
                    ORDER BY created_at ASC;
                    """,
                (chat_id, user_id),
            )
            rows = await cur.fetchall()
        return [DocumentRecord.model_validate(row) for row in rows]

    async def update_document_status(
        self,
        document_id: UUID,
        *,
        status: DocumentStatus,
        processed_pages: int | None = None,
        failed_pages: int | None = None,
        progress: float | None = None,
        error: str | None = None,
    ) -> DocumentRecord:
        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    UPDATE documents
                    SET status = %s,
                        processed_pages = COALESCE(%s, processed_pages),
                        failed_pages = COALESCE(%s, failed_pages),
                        progress = COALESCE(%s, progress),
                        error = %s,
                        updated_at = NOW()
                    WHERE id = %s
                    RETURNING *;
                    """,
                    (status, processed_pages, failed_pages, progress, error, document_id),
                )
                row = await cur.fetchone()
            await conn.commit()
        if row is None:
            raise LookupError(f"Document {document_id} not found.")
        return DocumentRecord.model_validate(row)

    async def mark_stuck_documents_failed(self, reason: str) -> int:
        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    UPDATE documents
                    SET status = 'failed',
                        error = %s,
                        updated_at = NOW()
                    WHERE status IN ('pending', 'processing');
                    """,
                    (reason,),
                )
                count = cur.rowcount or 0
            await conn.commit()
        return count

    async def upsert_page(
        self,
        *,
        document_id: UUID,
        chat_id: UUID,
        page_number: int,
        parsed_text: str,
        preview_jpeg: bytes | None,
        status: PageStatus,
        error: str | None = None,
    ) -> PageRecord:
        page_id = uuid4()
        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    INSERT INTO pages (
                        id, document_id, chat_id, page_number,
                        parsed_text, preview_jpeg, status, error
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (document_id, page_number) DO UPDATE
                    SET parsed_text = EXCLUDED.parsed_text,
                        preview_jpeg = COALESCE(EXCLUDED.preview_jpeg, pages.preview_jpeg),
                        status = EXCLUDED.status,
                        error = EXCLUDED.error
                    RETURNING *;
                    """,
                    (
                        page_id,
                        document_id,
                        chat_id,
                        page_number,
                        parsed_text,
                        preview_jpeg,
                        status,
                        error,
                    ),
                )
                row = await cur.fetchone()
            await conn.commit()
        return PageRecord.model_validate(row)

    async def get_page(
        self,
        document_id: UUID,
        user_id: UUID,
        page_number: int,
    ) -> PageRecord | None:
        async with self._pool.connection() as conn, conn.cursor() as cur:
            await cur.execute(
                """
                    SELECT p.*
                    FROM pages p
                    JOIN documents d ON d.id = p.document_id
                    WHERE p.document_id = %s
                      AND d.user_id = %s
                      AND p.page_number = %s;
                    """,
                (document_id, user_id, page_number),
            )
            row = await cur.fetchone()
        return PageRecord.model_validate(row) if row else None

    async def list_pages(self, document_id: UUID, user_id: UUID) -> list[PageRecord]:
        async with self._pool.connection() as conn, conn.cursor() as cur:
            await cur.execute(
                """
                    SELECT p.*
                    FROM pages p
                    JOIN documents d ON d.id = p.document_id
                    WHERE p.document_id = %s AND d.user_id = %s
                    ORDER BY p.page_number ASC;
                    """,
                (document_id, user_id),
            )
            rows = await cur.fetchall()
        return [PageRecord.model_validate(row) for row in rows]

    async def add_message(
        self,
        *,
        chat_id: UUID,
        user_id: UUID,
        role: MessageRole,
        content: str,
        citations: list[dict[str, Any]] | None = None,
    ) -> MessageRecord:
        message_id = uuid4()
        payload = json.dumps(citations or [])
        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    INSERT INTO messages (id, chat_id, user_id, role, content, citations)
                    VALUES (%s, %s, %s, %s, %s, %s::jsonb)
                    RETURNING id, chat_id, user_id, role, content, citations, created_at;
                    """,
                    (message_id, chat_id, user_id, role, content, payload),
                )
                row = await cur.fetchone()
            await conn.commit()
        return MessageRecord.model_validate(row)

    async def list_messages(self, chat_id: UUID, user_id: UUID) -> list[MessageRecord]:
        async with self._pool.connection() as conn, conn.cursor() as cur:
            await cur.execute(
                """
                    SELECT id, chat_id, user_id, role, content, citations, created_at
                    FROM messages
                    WHERE chat_id = %s AND user_id = %s
                    ORDER BY created_at ASC;
                    """,
                (chat_id, user_id),
            )
            rows = await cur.fetchall()
        return [MessageRecord.model_validate(row) for row in rows]

    async def get_parse_cache(self, cache_key: str) -> ParseCacheEntry | None:
        async with self._pool.connection() as conn, conn.cursor() as cur:
            await cur.execute(
                """
                    SELECT cache_key, file_sha256, page_number, format, provider,
                           model, prompt_version, dpi, parsed_text, latency_ms, created_at
                    FROM parse_cache
                    WHERE cache_key = %s;
                    """,
                (cache_key,),
            )
            row = await cur.fetchone()
        return ParseCacheEntry.model_validate(row) if row else None

    async def put_parse_cache(
        self,
        *,
        cache_key: str,
        file_sha256: str,
        page_number: int,
        format: str,
        provider: str,
        model: str,
        prompt_version: str,
        dpi: int,
        parsed_text: str,
        latency_ms: float | None = None,
    ) -> ParseCacheEntry:
        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    INSERT INTO parse_cache (
                        cache_key, file_sha256, page_number, format, provider,
                        model, prompt_version, dpi, parsed_text, latency_ms
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (cache_key) DO UPDATE
                    SET parsed_text = EXCLUDED.parsed_text,
                        latency_ms = EXCLUDED.latency_ms
                    RETURNING cache_key, file_sha256, page_number, format, provider,
                              model, prompt_version, dpi, parsed_text, latency_ms, created_at;
                    """,
                    (
                        cache_key,
                        file_sha256,
                        page_number,
                        format,
                        provider,
                        model,
                        prompt_version,
                        dpi,
                        parsed_text,
                        latency_ms,
                    ),
                )
                row = await cur.fetchone()
            await conn.commit()
        return ParseCacheEntry.model_validate(row)
