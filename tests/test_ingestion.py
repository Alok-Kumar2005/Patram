"""Comprehensive tests for PDF ingestion, chunking, caching, isolation, and hybrid upsert."""

from __future__ import annotations

import asyncio
import io
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import httpx
import pytest
from PIL import Image, ImageDraw

from backend.app.core.auth import create_access_token
from backend.app.core.reader.base import (
    DocumentReader,
    ImageInput,
    ParseFormat,
    ProviderName,
    ReaderResult,
)
from backend.app.core.settings import Settings, get_settings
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
from backend.app.db.repository import ReaderMismatchError
from backend.app.ingestion.cache import ParseCache, build_parse_cache_key
from backend.app.ingestion.chunking import (
    Chunk,
    ChunkContext,
    FixedSizeChunker,
    StructureAwareChunker,
    WholePageChunker,
)
from backend.app.ingestion.manager import IngestionManager
from backend.app.ingestion.pdf import PdfValidationError, render_page, validate_pdf
from backend.app.ingestion.pipeline import IngestionDependencies
from backend.app.main import create_app
from backend.app.retrieval.pinecone_store import (
    chunk_to_metadata,
    deterministic_point_id,
)


def _make_pdf_bytes(num_pages: int, *, label_prefix: str = "Page") -> bytes:
    """Create a valid synthetic multi-page PDF in memory using Pillow."""
    images: list[Image.Image] = []
    for idx in range(1, num_pages + 1):
        img = Image.new("RGB", (600, 800), color=(255, 255, 255))
        draw = ImageDraw.Draw(img)
        draw.text((40, 40), f"{label_prefix} {idx}", fill=(0, 0, 0))
        images.append(img)
    buf = io.BytesIO()
    images[0].save(buf, format="PDF", save_all=True, append_images=images[1:])
    for img in images:
        img.close()
    return buf.getvalue()


class InMemoryRepository:
    """Async in-memory implementation of StoreRepository for tests."""

    def __init__(self) -> None:
        self.users: dict[UUID, UserRecord] = {}
        self.chats: dict[UUID, ChatRecord] = {}
        self.documents: dict[UUID, DocumentRecord] = {}
        self.pages: dict[tuple[UUID, int], PageRecord] = {}
        self.messages: list[MessageRecord] = []
        self.parse_cache: dict[str, ParseCacheEntry] = {}

    async def ensure_user(self, user_id: UUID, email: str | None = None) -> UserRecord:
        existing = self.users.get(user_id)
        if existing:
            return existing
        rec = UserRecord(
            id=user_id,
            email=email or f"{user_id}@users.local",
            created_at=datetime.now(UTC),
        )
        self.users[user_id] = rec
        return rec

    async def create_chat(self, user_id: UUID, title: str | None = None) -> ChatRecord:
        now = datetime.now(UTC)
        rec = ChatRecord(
            id=uuid4(),
            user_id=user_id,
            title=title,
            retrieval_id=None,
            created_at=now,
            updated_at=now,
        )
        self.chats[rec.id] = rec
        return rec

    async def get_chat(self, chat_id: UUID, user_id: UUID) -> ChatRecord | None:
        chat = self.chats.get(chat_id)
        if chat and chat.user_id == user_id:
            return chat
        return None

    async def list_chats(self, user_id: UUID) -> list[ChatRecord]:
        return [c for c in self.chats.values() if c.user_id == user_id]

    async def assign_chat_retrieval_id(
        self,
        chat_id: UUID,
        user_id: UUID,
        retrieval_id: str,
        reader_provider: str,
        reader_model: str,
    ) -> ChatRecord:
        chat = self.chats.get(chat_id)
        if chat is None or chat.user_id != user_id:
            raise LookupError(f"Chat {chat_id} not found for user {user_id}.")
        updated = chat.model_copy(
            update={
                "retrieval_id": chat.retrieval_id or retrieval_id,
                "reader_provider": chat.reader_provider or reader_provider,
                "reader_model": chat.reader_model or reader_model,
                "updated_at": datetime.now(UTC),
            }
        )
        self.chats[chat_id] = updated
        if updated.reader_provider and updated.reader_provider != reader_provider:
            raise ReaderMismatchError(
                f"Chat {chat_id} is locked to reader provider {updated.reader_provider!r}; "
                f"cannot mix {reader_provider!r} parses."
            )
        return updated

    async def get_document_by_sha256(
        self,
        chat_id: UUID,
        user_id: UUID,
        file_sha256: str,
    ) -> DocumentRecord | None:
        for doc in self.documents.values():
            if doc.chat_id == chat_id and doc.user_id == user_id and doc.file_sha256 == file_sha256:
                return doc
        return None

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
        now = datetime.now(UTC)
        rec = DocumentRecord(
            id=uuid4(),
            chat_id=chat_id,
            user_id=user_id,
            filename=filename,
            file_sha256=file_sha256,
            file_size_bytes=file_size_bytes,
            page_count=page_count,
            reader_provider=reader_provider,
            reader_model=reader_model,
            parse_format=parse_format,
            chunk_strategy=chunk_strategy,
            dpi=dpi,
            created_at=now,
            updated_at=now,
        )
        self.documents[rec.id] = rec
        return rec

    async def get_document(self, document_id: UUID, user_id: UUID) -> DocumentRecord | None:
        doc = self.documents.get(document_id)
        if doc and doc.user_id == user_id:
            return doc
        return None

    async def list_documents(self, chat_id: UUID, user_id: UUID) -> list[DocumentRecord]:
        return [
            d for d in self.documents.values() if d.chat_id == chat_id and d.user_id == user_id
        ]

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
        doc = self.documents[document_id]
        updated = doc.model_copy(
            update={
                "status": status,
                "processed_pages": (
                    processed_pages if processed_pages is not None else doc.processed_pages
                ),
                "failed_pages": failed_pages if failed_pages is not None else doc.failed_pages,
                "progress": progress if progress is not None else doc.progress,
                "error": error,
                "updated_at": datetime.now(UTC),
            }
        )
        self.documents[document_id] = updated
        return updated

    async def mark_stuck_documents_failed(self, reason: str) -> int:
        count = 0
        for doc_id, doc in list(self.documents.items()):
            if doc.status in {"pending", "processing"}:
                self.documents[doc_id] = doc.model_copy(
                    update={"status": "failed", "error": reason, "updated_at": datetime.now(UTC)}
                )
                count += 1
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
        existing = self.pages.get((document_id, page_number))
        rec = PageRecord(
            id=existing.id if existing else uuid4(),
            document_id=document_id,
            chat_id=chat_id,
            page_number=page_number,
            parsed_text=parsed_text,
            preview_jpeg=preview_jpeg if preview_jpeg is not None else (
                existing.preview_jpeg if existing else None
            ),
            status=status,
            error=error,
            created_at=existing.created_at if existing else datetime.now(UTC),
        )
        self.pages[(document_id, page_number)] = rec
        return rec

    async def get_page(
        self,
        document_id: UUID,
        user_id: UUID,
        page_number: int,
    ) -> PageRecord | None:
        doc = self.documents.get(document_id)
        if doc is None or doc.user_id != user_id:
            return None
        return self.pages.get((document_id, page_number))

    async def list_pages(self, document_id: UUID, user_id: UUID) -> list[PageRecord]:
        doc = self.documents.get(document_id)
        if doc is None or doc.user_id != user_id:
            return []
        return sorted(
            (p for (d_id, _), p in self.pages.items() if d_id == document_id),
            key=lambda p: p.page_number,
        )

    async def add_message(
        self,
        *,
        chat_id: UUID,
        user_id: UUID,
        role: MessageRole,
        content: str,
        citations: list[dict[str, Any]] | None = None,
    ) -> MessageRecord:
        rec = MessageRecord(
            id=uuid4(),
            chat_id=chat_id,
            user_id=user_id,
            role=role,
            content=content,
            citations=citations or [],
            created_at=datetime.now(UTC),
        )
        self.messages.append(rec)
        return rec

    async def list_messages(self, chat_id: UUID, user_id: UUID) -> list[MessageRecord]:
        return [m for m in self.messages if m.chat_id == chat_id and m.user_id == user_id]

    async def get_parse_cache(self, cache_key: str) -> ParseCacheEntry | None:
        return self.parse_cache.get(cache_key)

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
        entry = ParseCacheEntry(
            cache_key=cache_key,
            file_sha256=file_sha256,
            page_number=page_number,
            format=format,
            provider=provider,
            model=model,
            prompt_version=prompt_version,
            dpi=dpi,
            parsed_text=parsed_text,
            latency_ms=latency_ms,
            created_at=datetime.now(UTC),
        )
        self.parse_cache[cache_key] = entry
        return entry


class FakeVectorStore:
    """In-memory vector store mirroring Pinecone namespace + deterministic upsert semantics."""

    def __init__(self) -> None:
        self.namespaces: dict[str, dict[str, dict[str, Any]]] = {}

    async def ensure_collection(self, collection: str, dimension: int) -> None:
        del dimension
        self.namespaces.setdefault(collection, {})

    async def upsert_chunks(
        self,
        *,
        collection: str,
        chunks: list[Chunk],
        dense_vectors: list[list[float]],
        sparse_vectors: list[dict[str, list[Any]]],
    ) -> int:
        ns = self.namespaces.setdefault(collection, {})
        for chunk, dense, sparse in zip(chunks, dense_vectors, sparse_vectors, strict=True):
            point_id = deterministic_point_id(chunk)
            ns[point_id] = {
                "id": point_id,
                "values": dense,
                "sparse_values": sparse,
                "metadata": chunk_to_metadata(chunk),
            }
        return len(chunks)

    async def list_by_doc_id(
        self,
        *,
        collection: str,
        doc_id: str,
        top_k: int = 100,
    ) -> list[dict[str, Any]]:
        ns = self.namespaces.get(collection, {})
        return [
            rec["metadata"]
            for rec in ns.values()
            if rec["metadata"].get("doc_id") == doc_id
        ][:top_k]


class FakeEmbedder:
    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[float(len(t)), 1.0, 0.5] for t in texts]


class FakeSparseEncoder:
    async def aencode_documents(self, texts: list[str]) -> list[dict[str, list[Any]]]:
        return [{"indices": [1, 2], "values": [1.0, 0.5]} for _ in texts]


class FakeReader(DocumentReader):
    def __init__(
        self,
        *,
        provider: ProviderName = "gemini",
        model: str = "gemini/test-vision",
        fail_on_calls: set[int] | None = None,
        table_on_call: bool = False,
    ) -> None:
        self.provider = provider
        self.model = model
        self.call_count = 0
        self.region_calls = 0
        self.fail_on_calls = fail_on_calls or set()
        self.table_on_call = table_on_call

    async def parse_page(
        self,
        image: ImageInput,
        format: ParseFormat = "markdown",
    ) -> ReaderResult:
        del image
        self.call_count += 1
        if self.call_count in self.fail_on_calls:
            raise RuntimeError(f"Simulated reader failure on call {self.call_count}")
        text = f"# Parsed Section {self.call_count}\n\nContent from call {self.call_count}."
        if self.table_on_call:
            text += "\n\n| Item | Value |\n| --- | --- |\n| Revenue | 42 |"
        return ReaderResult(
            text=text,
            provider=self.provider,
            model=self.model,
            latency_ms=12.5,
            format=format,
        )

    async def parse_region(self, image: ImageInput, instruction: str) -> ReaderResult:
        del image, instruction
        self.region_calls += 1
        return ReaderResult(
            text="| Item | Value |\n| --- | --- |\n| Revenue | 42 |",
            provider=self.provider,
            model=self.model,
            latency_ms=8.0,
        )

    async def ask_page(self, image: ImageInput, question: str) -> ReaderResult:
        del image, question
        return ReaderResult(
            text="not found",
            provider=self.provider,
            model=self.model,
            latency_ms=5.0,
        )


def _build_test_app(
    tmp_path: Path,
    *,
    reader: FakeReader | None = None,
    cropped_parsing_enabled: bool = False,
) -> tuple[Any, InMemoryRepository, FakeVectorStore, IngestionManager, FakeReader]:
    settings = Settings(
        APP_ENV="test",
        PARSE_CACHE_DIR=str(tmp_path / "cache"),
        MAX_PAGES=50,
        PDF_RENDER_DPI=100,
        CROPPED_PARSING_ENABLED=cropped_parsing_enabled,
        PINECONE_NAMESPACE_PREFIX="chat",
    )
    repo = InMemoryRepository()
    store = FakeVectorStore()
    active_reader = reader or FakeReader()
    deps = IngestionDependencies(
        reader=active_reader,
        embedder=FakeEmbedder(),
        sparse_encoder=FakeSparseEncoder(),
        vector_store=store,
        repository=repo,
        parse_cache=ParseCache(settings.parse_cache_dir, repository=repo),
        settings=settings,
    )
    manager = IngestionManager(deps, staging_dir=tmp_path / "uploads")
    app = create_app()
    app.state.repository = repo
    app.state.ingestion_manager = manager
    return app, repo, store, manager, active_reader


async def test_pdf_validation_and_rendering() -> None:
    pdf_bytes = _make_pdf_bytes(2)
    count = await validate_pdf(pdf_bytes, filename="report.pdf", content_type="application/pdf")
    assert count == 2

    rendered = await render_page(pdf_bytes, 1, dpi=120, preview_max_width=400)
    assert rendered.page_number == 1
    assert rendered.png_bytes.startswith(b"\x89PNG\r\n\x1a\n")
    assert rendered.preview_jpeg.startswith(b"\xff\xd8\xff")

    with pytest.raises(PdfValidationError):
        await validate_pdf(pdf_bytes, filename="report.txt", content_type="text/plain")

    with pytest.raises(PdfValidationError):
        await validate_pdf(b"not a pdf", filename="bad.pdf", content_type="application/pdf")

    with pytest.raises(PdfValidationError):
        await validate_pdf(pdf_bytes, filename="too_many.pdf", max_pages=1)


def test_chunking_strategies_and_table_header_repetition() -> None:
    ctx = ChunkContext(
        collection="chat_123",
        doc_id="doc-1",
        filename="financials.pdf",
        page_number=2,
        format="markdown",
    )
    sample = (
        "# Revenue Report\n\n"
        "Summary paragraph explaining annual performance across all regions.\n\n"
        "| Region | Q1 | Q2 |\n"
        "| --- | --- | --- |\n"
        "| North | 100 | 120 |\n"
        "| South | 80 | 95 |\n"
        "| East | 60 | 70 |\n"
        "| West | 90 | 110 |\n\n"
        "Chart: Quarterly growth shows steady upward trend from Q1 to Q2.\n"
        "North leads with 120 units."
    )

    whole = WholePageChunker().chunk(sample, ctx)
    assert len(whole) == 1
    assert whole[0].element_type == "page"
    assert whole[0].page_number == 2
    assert whole[0].collection == "chat_123"

    fixed = FixedSizeChunker(chunk_size=120, chunk_overlap=20).chunk(sample, ctx)
    assert len(fixed) > 1
    assert all(c.strategy == "fixed_size" for c in fixed)

    structured = StructureAwareChunker(chunk_size=120, chunk_overlap=20).chunk(sample, ctx)
    table_chunks = [c for c in structured if c.element_type == "table"]
    chart_chunks = [c for c in structured if c.element_type == "chart"]
    assert len(table_chunks) >= 2
    for tc in table_chunks:
        assert "| Region | Q1 | Q2 |" in tc.text
        assert "| --- | --- | --- |" in tc.text
    assert len(chart_chunks) == 1
    assert "Quarterly growth" in chart_chunks[0].text

    required_keys = {
        "collection",
        "doc_id",
        "filename",
        "page_number",
        "chunk_id",
        "element_type",
        "format",
        "strategy",
        "text",
    }
    assert required_keys.issubset(chunk_to_metadata(structured[0]).keys())


async def test_parse_cache_disk_and_neon_keying(tmp_path: Path) -> None:
    repo = InMemoryRepository()
    cache = ParseCache(tmp_path / "cache", repository=repo)

    key_gemini = build_parse_cache_key(
        file_sha256="abc",
        page_number=1,
        format="markdown",
        provider="gemini",
        model="gemini/v1",
        prompt_version="v1",
        dpi=150,
    )
    key_patram = build_parse_cache_key(
        file_sha256="abc",
        page_number=1,
        format="markdown",
        provider="patram_api",
        model="patram-1.5",
        prompt_version="v1",
        dpi=150,
    )
    assert key_gemini != key_patram

    await cache.put(
        file_sha256="abc",
        page_number=1,
        format="markdown",
        provider="gemini",
        model="gemini/v1",
        prompt_version="v1",
        dpi=150,
        parsed_text="Cached text",
        latency_ms=10.0,
    )

    hit_disk = await cache.get(
        file_sha256="abc",
        page_number=1,
        format="markdown",
        provider="gemini",
        model="gemini/v1",
        prompt_version="v1",
        dpi=150,
    )
    assert hit_disk is not None and hit_disk.source == "disk"

    # Remove disk file to verify Neon fallback re-hydrates disk.
    (tmp_path / "cache" / f"{key_gemini}.json").unlink()
    hit_neon = await cache.get(
        file_sha256="abc",
        page_number=1,
        format="markdown",
        provider="gemini",
        model="gemini/v1",
        prompt_version="v1",
        dpi=150,
    )
    assert hit_neon is not None and hit_neon.source == "neon"
    assert (tmp_path / "cache" / f"{key_gemini}.json").is_file()


async def test_upload_two_pdfs_to_one_chat_same_collection(tmp_path: Path) -> None:
    """Done-when test: upload two PDFs to one chat and find both doc_ids with exact pages."""
    app, repo, store, manager, reader = _build_test_app(tmp_path)
    user_id = UUID(str(uuid4()))
    other_user_id = UUID(str(uuid4()))
    pdf_one = _make_pdf_bytes(2, label_prefix="DocOne")
    pdf_two = _make_pdf_bytes(3, label_prefix="DocTwo")

    # Create users in repo
    await repo.ensure_user(user_id)
    await repo.ensure_user(other_user_id)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        settings = get_settings()
        auth_header = {"Authorization": f"Bearer {create_access_token(user_id, settings)}"}
        
        # Unauthenticated request rejected
        no_auth = await client.post("/chats", json={"title": "Nope"})
        assert no_auth.status_code == 401

        # Create chat -> no collection yet
        chat_res = await client.post(
            "/chats",
            json={"title": "Multi-Doc Research"},
            headers=auth_header,
        )
        assert chat_res.status_code == 201
        chat_data = chat_res.json()
        chat_id = chat_data["id"]
        assert chat_data["retrieval_id"] is None
        assert store.namespaces == {}

        # Upload first PDF (2 pages)
        up1 = await client.post(
            f"/chats/{chat_id}/documents",
            files={"file": ("first.pdf", pdf_one, "application/pdf")},
            headers=auth_header,
        )
        assert up1.status_code == 202
        doc1 = up1.json()
        collection = doc1["retrieval_id"]
        assert collection == f"chat_{chat_id}"

        # Upload second PDF (3 pages) into the SAME chat
        up2 = await client.post(
            f"/chats/{chat_id}/documents",
            files={"file": ("second.pdf", pdf_two, "application/pdf")},
            headers=auth_header,
        )
        assert up2.status_code == 202
        doc2 = up2.json()
        assert doc2["retrieval_id"] == collection

        # Re-uploading identical file is skipped
        dup = await client.post(
            f"/chats/{chat_id}/documents",
            files={"file": ("first_copy.pdf", pdf_one, "application/pdf")},
            headers=auth_header,
        )
        assert dup.status_code == 200
        assert dup.json()["skipped"] is True
        assert dup.json()["id"] == doc1["id"]

        # Wait for both background ingestion tasks
        await manager.wait_for(UUID(doc1["id"]))
        await manager.wait_for(UUID(doc2["id"]))

        # Verify both doc_ids and exact 1-based page numbers exist in the SAME collection
        doc1_meta = await store.list_by_doc_id(collection=collection, doc_id=doc1["id"])
        doc2_meta = await store.list_by_doc_id(collection=collection, doc_id=doc2["id"])
        assert {m["page_number"] for m in doc1_meta} == {1, 2}
        assert {m["page_number"] for m in doc2_meta} == {1, 2, 3}
        assert len(store.namespaces) == 1
        assert collection in store.namespaces
        assert reader.call_count == 5

        # Citation JPEG preview works for owner
        preview = await client.get(
            f"/chats/{chat_id}/documents/{doc1['id']}/pages/1/image",
            headers=auth_header,
        )
        assert preview.status_code == 200
        assert preview.headers["content-type"] == "image/jpeg"
        assert preview.content.startswith(b"\xff\xd8\xff")

        # Tenant isolation: another user cannot read chat, docs, or preview
        other_auth_header = {"Authorization": f"Bearer {create_access_token(other_user_id, settings)}"}
        forbidden_chat = await client.get(
            f"/chats/{chat_id}",
            headers=other_auth_header,
        )
        assert forbidden_chat.status_code == 404
        forbidden_preview = await client.get(
            f"/chats/{chat_id}/documents/{doc1['id']}/pages/1/image",
            headers=other_auth_header,
        )
        assert forbidden_preview.status_code == 404

    assert len(await repo.list_documents(UUID(chat_id) if isinstance(chat_id, str) else chat_id, user_id)) == 2



async def test_concurrent_uploads_share_one_collection(tmp_path: Path) -> None:
    app, repo, store, manager, _ = _build_test_app(tmp_path)
    user_id = UUID(str(uuid4()))
    pdf_a = _make_pdf_bytes(1, label_prefix="Alpha")
    pdf_b = _make_pdf_bytes(1, label_prefix="Beta")

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        chat_id = (
            await client.post("/chats", json={}, headers={"Authorization": f"Bearer {create_access_token(user_id, get_settings())}"})
        ).json()["id"]

        res_a, res_b = await asyncio.gather(
            client.post(
                f"/chats/{chat_id}/documents",
                files={"file": ("a.pdf", pdf_a, "application/pdf")},
                headers={"Authorization": f"Bearer {create_access_token(user_id, get_settings())}"},
            ),
            client.post(
                f"/chats/{chat_id}/documents",
                files={"file": ("b.pdf", pdf_b, "application/pdf")},
                headers={"Authorization": f"Bearer {create_access_token(user_id, get_settings())}"},
            ),
        )
        assert res_a.status_code == 202
        assert res_b.status_code == 202
        assert res_a.json()["retrieval_id"] == res_b.json()["retrieval_id"] == f"chat_{chat_id}"

        await manager.wait_for(UUID(res_a.json()["id"]))
        await manager.wait_for(UUID(res_b.json()["id"]))
        assert len(store.namespaces) == 1
        chat_uuid = UUID(chat_id) if isinstance(chat_id, str) else chat_id
        user_uuid = user_id  # user_id is already a UUID
        assert (await repo.get_chat(chat_uuid, user_uuid)).retrieval_id == f"chat_{chat_id}"



async def test_reader_provider_mismatch_rejected(tmp_path: Path) -> None:
    app, repo, _, manager, _ = _build_test_app(tmp_path, reader=FakeReader(provider="gemini"))
    user_id = UUID(str(uuid4()))
    await repo.ensure_user(user_id)
    chat = await repo.create_chat(user_id, title="Gemini chat")
    await manager.ensure_chat_collection(
        chat_id=chat.id,
        user_id=user_id,
        reader_provider="patram_api",
        reader_model="patram-1.5",
    )

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        settings = get_settings()
        auth_header = {"Authorization": f"Bearer {create_access_token(user_id, settings)}"}
        res = await client.post(
            f"/chats/{chat.id}/documents",
            files={"file": ("mix.pdf", _make_pdf_bytes(1), "application/pdf")},
            headers=auth_header,
        )
    assert res.status_code == 409



async def test_single_page_failure_does_not_fail_document(tmp_path: Path) -> None:
    failing_reader = FakeReader(fail_on_calls={2})
    app, repo, store, manager, _ = _build_test_app(tmp_path, reader=failing_reader)
    user_id = UUID(str(uuid4()))
    pdf_bytes = _make_pdf_bytes(3, label_prefix="Partial")

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        chat_id = (
            await client.post("/chats", json={}, headers={"Authorization": f"Bearer {create_access_token(user_id, get_settings())}"})
        ).json()["id"]
        up = await client.post(
            f"/chats/{chat_id}/documents",
            files={"file": ("partial.pdf", pdf_bytes, "application/pdf")},
            headers={"Authorization": f"Bearer {create_access_token(user_id, get_settings())}"},
        )
        doc_id = UUID(up.json()["id"])
        final = await manager.wait_for(doc_id)

    assert final is not None
    assert final.status == "completed"
    assert final.processed_pages == 2
    assert final.failed_pages == 1
    assert final.progress == 1.0
    assert final.error and "page 2" in final.error

    stored = await store.list_by_doc_id(collection=f"chat_{chat_id}", doc_id=str(doc_id))
    assert {m["page_number"] for m in stored} == {1, 3}
    page_2 = await repo.get_page(doc_id, user_id, 2)
    assert page_2 is not None and page_2.status == "failed"



async def test_cropped_parsing_adds_extra_table_chunks(tmp_path: Path) -> None:
    reader = FakeReader(table_on_call=True)
    app, _, store, manager, _ = _build_test_app(
        tmp_path,
        reader=reader,
        cropped_parsing_enabled=True,
    )
    user_id = UUID(str(uuid4()))
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        chat_id = (
            await client.post("/chats", json={}, headers={"Authorization": f"Bearer {create_access_token(user_id, get_settings())}"})
        ).json()["id"]
        up = await client.post(
            f"/chats/{chat_id}/documents",
            files={"file": ("tables.pdf", _make_pdf_bytes(1), "application/pdf")},
            headers={"Authorization": f"Bearer {create_access_token(user_id, get_settings())}"},
        )
        doc_id = UUID(up.json()["id"])
        await manager.wait_for(doc_id)

    stored = await store.list_by_doc_id(collection=f"chat_{chat_id}", doc_id=str(doc_id))
    assert reader.region_calls == 1
    assert any(m["element_type"] == "cropped_table" for m in stored)



async def test_recover_stuck_jobs_and_retry(tmp_path: Path) -> None:
    app, repo, store, manager, _ = _build_test_app(tmp_path)
    user_id = UUID(str(uuid4()))
    await repo.ensure_user(user_id)
    chat = await repo.create_chat(user_id, title="Retry chat")
    chat = await manager.ensure_chat_collection(
        chat_id=chat.id,
        user_id=user_id,
        reader_provider="gemini",
        reader_model="gemini/test-vision",
    )
    pdf_bytes = _make_pdf_bytes(1, label_prefix="Recover")
    doc = await repo.create_document(
        chat_id=chat.id,
        user_id=user_id,
        filename="recover.pdf",
        file_sha256="deadbeef",
        file_size_bytes=len(pdf_bytes),
        page_count=1,
        reader_provider="gemini",
        reader_model="gemini/test-vision",
        parse_format="markdown",
        chunk_strategy="structure_aware",
        dpi=100,
    )
    await repo.update_document_status(doc.id, status="processing", progress=0.5)
    await manager.save_staged_pdf(doc.id, pdf_bytes)

    recovered = await manager.recover_stuck_jobs()
    assert recovered == 1
    assert (await repo.get_document(doc.id, user_id)).status == "failed"

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        settings = get_settings()
        auth_header = {"Authorization": f"Bearer {create_access_token(user_id, settings)}"}
        retry_res = await client.post(
            f"/chats/{chat.id}/documents/{doc.id}/retry",
            headers=auth_header,
        )
        assert retry_res.status_code == 202
        final = await manager.wait_for(doc.id)

    assert final is not None and final.status == "completed"
    stored = await store.list_by_doc_id(collection=chat.retrieval_id, doc_id=str(doc.id))
    assert {m["page_number"] for m in stored} == {1}




