"""Tracked background asyncio task manager for PDF ingestion jobs."""

from __future__ import annotations

import asyncio
from pathlib import Path
from uuid import UUID

from backend.app.core.logging import get_logger
from backend.app.db.models import ChatRecord, DocumentRecord
from backend.app.ingestion.pipeline import IngestionDependencies, ingest_document
from backend.app.retrieval.pinecone_store import format_chat_namespace

logger = get_logger(__name__)


class IngestionManager:
    """Schedules, tracks, deduplicates, and recovers background ingestion tasks."""

    def __init__(
        self,
        deps: IngestionDependencies,
        *,
        staging_dir: str | Path | None = None,
    ) -> None:
        self._deps = deps
        self._tasks: dict[UUID, asyncio.Task[DocumentRecord]] = {}
        self._chat_locks: dict[UUID, asyncio.Lock] = {}
        self._staging_dir = (
            Path(staging_dir)
            if staging_dir is not None
            else Path(deps.settings.parse_cache_dir).parent / "uploads"
        )

    def _get_chat_lock(self, chat_id: UUID) -> asyncio.Lock:
        lock = self._chat_locks.get(chat_id)
        if lock is None:
            lock = asyncio.Lock()
            self._chat_locks[chat_id] = lock
        return lock

    def _staging_path(self, document_id: UUID) -> Path:
        return self._staging_dir / f"{document_id}.pdf"

    async def save_staged_pdf(self, document_id: UUID, pdf_bytes: bytes) -> Path:
        path = self._staging_path(document_id)

        def _write() -> None:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(pdf_bytes)

        await asyncio.to_thread(_write)
        return path

    async def load_staged_pdf(self, document_id: UUID) -> bytes | None:
        path = self._staging_path(document_id)
        if not path.is_file():
            return None
        return await asyncio.to_thread(path.read_bytes)

    async def delete_staged_pdf(self, document_id: UUID) -> None:
        path = self._staging_path(document_id)

        def _remove() -> None:
            if path.is_file():
                path.unlink()

        await asyncio.to_thread(_remove)

    async def ensure_chat_collection(
        self,
        *,
        chat_id: UUID,
        user_id: UUID,
        reader_provider: str,
        reader_model: str,
    ) -> ChatRecord:
        """Race-safe assignment of a chat's retrieval_id (``chat_<uuid>``).

        Never accepts a collection/namespace name from the client.
        """
        lock = self._get_chat_lock(chat_id)
        async with lock:
            proposed = format_chat_namespace(
                str(chat_id),
                prefix=self._deps.settings.pinecone_namespace_prefix,
            )
            return await self._deps.repository.assign_chat_retrieval_id(
                chat_id=chat_id,
                user_id=user_id,
                retrieval_id=proposed,
                reader_provider=reader_provider,
                reader_model=reader_model,
            )

    def schedule(
        self,
        *,
        document: DocumentRecord,
        collection: str,
        pdf_bytes: bytes,
    ) -> asyncio.Task[DocumentRecord]:
        """Schedule a tracked background ingestion task for a document."""
        existing = self._tasks.get(document.id)
        if existing is not None and not existing.done():
            return existing

        async def _runner() -> DocumentRecord:
            await self.save_staged_pdf(document.id, pdf_bytes)
            try:
                updated = await ingest_document(
                    deps=self._deps,
                    document=document,
                    collection=collection,
                    pdf_bytes=pdf_bytes,
                )
                if updated.status == "completed" and updated.failed_pages == 0:
                    await self.delete_staged_pdf(document.id)
                return updated
            except asyncio.CancelledError:
                await self._deps.repository.update_document_status(
                    document.id,
                    status="failed",
                    error="Ingestion interrupted by server shutdown.",
                )
                raise
            except Exception as exc:
                logger.exception(
                    "ingestion_task_crashed",
                    doc_id=str(document.id),
                    error=str(exc),
                )
                return await self._deps.repository.update_document_status(
                    document.id,
                    status="failed",
                    error=str(exc),
                )
            finally:
                self._tasks.pop(document.id, None)

        task = asyncio.create_task(_runner(), name=f"ingest-{document.id}")
        self._tasks[document.id] = task
        return task

    async def wait_for(self, document_id: UUID) -> DocumentRecord | None:
        """Await an active background ingestion task (useful for tests & graceful ops)."""
        task = self._tasks.get(document_id)
        if task is None:
            return None
        return await task

    async def recover_stuck_jobs(self) -> int:
        """On startup, mark any pending/processing documents from prior runs as failed."""
        count = await self._deps.repository.mark_stuck_documents_failed(
            "Server restarted while ingestion was in progress. Retry to resume."
        )
        if count:
            logger.warning("recovered_stuck_ingestion_jobs", count=count)
        return count

    async def shutdown(self) -> None:
        """Cancel all running ingestion tasks on app shutdown."""
        pending = [task for task in self._tasks.values() if not task.done()]
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        self._tasks.clear()

    @property
    def active_count(self) -> int:
        return sum(1 for task in self._tasks.values() if not task.done())
