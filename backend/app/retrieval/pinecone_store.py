"""Hybrid Pinecone vector store (dense EMBED_MODEL + sparse BM25 via fastembed).

One Pinecone namespace per chat, named ``chat_<uuid>``.
All vector IDs are deterministic (uuid5) so ingestion retries never create duplicates.
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from typing import Any, Protocol
from uuid import NAMESPACE_URL, uuid5

from pinecone import PineconeAsyncio, ServerlessSpec

from backend.app.core.logging import get_logger
from backend.app.core.settings import Settings, get_settings
from backend.app.ingestion.chunking import Chunk

logger = get_logger(__name__)


def deterministic_point_id(chunk: Chunk) -> str:
    """Compute a deterministic UUID for a chunk so retries overwrite instead of duplicating."""
    key = "|".join(
        [
            chunk.collection,
            chunk.doc_id,
            str(chunk.page_number),
            chunk.chunk_id,
            chunk.element_type,
        ]
    )
    return str(uuid5(NAMESPACE_URL, key))


def format_chat_namespace(chat_id: str, prefix: str = "chat") -> str:
    """Build the canonical namespace name for a chat (default: ``chat_<uuid>``)."""
    clean_prefix = prefix.strip().rstrip("_") or "chat"
    return f"{clean_prefix}_{chat_id}"


def chunk_to_metadata(chunk: Chunk) -> dict[str, Any]:
    """Serialize all required chunk fields into Pinecone scalar metadata."""
    return {
        "collection": chunk.collection,
        "doc_id": chunk.doc_id,
        "filename": chunk.filename,
        "page_number": int(chunk.page_number),
        "chunk_id": chunk.chunk_id,
        "element_type": chunk.element_type,
        "format": chunk.format,
        "strategy": chunk.strategy,
        "text": chunk.text,
    }


class SparseBM25Encoder:
    """Lazy async wrapper around ``fastembed.SparseTextEmbedding`` (``Qdrant/bm25``)."""

    def __init__(self, model_name: str = "Qdrant/bm25") -> None:
        self.model_name = model_name
        self._model: Any = None
        self._load_lock = asyncio.Lock()

    def _load_sync(self) -> Any:
        from fastembed import SparseTextEmbedding

        return SparseTextEmbedding(model_name=self.model_name)

    async def _ensure_loaded(self) -> Any:
        if self._model is not None:
            return self._model
        async with self._load_lock:
            if self._model is None:
                logger.info("loading_sparse_bm25_model", model_name=self.model_name)
                self._model = await asyncio.to_thread(self._load_sync)
        return self._model

    def _encode_sync(self, model: Any, texts: list[str]) -> list[dict[str, list[Any]]]:
        vectors: list[dict[str, list[Any]]] = []
        for embedding in model.embed(texts):
            indices = [int(i) for i in embedding.indices.tolist()]
            values = [float(v) for v in embedding.values.tolist()]
            vectors.append({"indices": indices, "values": values})
        return vectors

    async def aencode_documents(self, texts: Sequence[str]) -> list[dict[str, list[Any]]]:
        if not texts:
            return []
        model = await self._ensure_loaded()
        return await asyncio.to_thread(self._encode_sync, model, list(texts))

    async def aencode_query(self, text: str) -> dict[str, list[Any]]:
        vectors = await self.aencode_documents([text])
        return vectors[0]


class VectorStore(Protocol):
    """Abstract hybrid vector store contract (one namespace/collection per chat)."""

    async def ensure_collection(self, collection: str, dimension: int) -> None: ...

    async def upsert_chunks(
        self,
        *,
        collection: str,
        chunks: Sequence[Chunk],
        dense_vectors: Sequence[Sequence[float]],
        sparse_vectors: Sequence[dict[str, list[Any]]],
    ) -> int: ...

    async def list_by_doc_id(
        self,
        *,
        collection: str,
        doc_id: str,
        top_k: int = 100,
    ) -> list[dict[str, Any]]: ...

    async def query_dense(
        self,
        *,
        collection: str,
        vector: Sequence[float],
        top_k: int = 20,
        metadata_filter: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]: ...

    async def query_sparse(
        self,
        *,
        collection: str,
        sparse_vector: dict[str, list[Any]],
        top_k: int = 20,
        metadata_filter: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]: ...


class PineconeHybridStore:
    """Async Pinecone hybrid store using a serverless dotproduct index and per-chat namespaces."""

    def __init__(
        self,
        *,
        api_key: str,
        index_name: str,
        cloud: str = "aws",
        region: str = "us-east-1",
        metric: str = "dotproduct",
        upsert_batch_size: int = 100,
    ) -> None:
        if not api_key:
            raise ValueError("PINECONE_API_KEY must be set to use PineconeHybridStore.")
        if not index_name:
            raise ValueError("PINECONE_INDEX_NAME must be set.")
        self._api_key = api_key
        self.index_name = index_name
        self.cloud = cloud
        self.region = region
        self.metric = metric
        self.upsert_batch_size = upsert_batch_size
        self._index_host: str | None = None
        self._index_dimension: int = 0
        self._index_lock = asyncio.Lock()

    async def _ensure_index_host(self, dimension: int) -> str:
        if self._index_host is not None:
            return self._index_host

        async with self._index_lock:
            if self._index_host is not None:
                return self._index_host

            async with PineconeAsyncio(api_key=self._api_key) as pc:
                exists = await pc.has_index(self.index_name)
                if not exists:
                    logger.info(
                        "creating_pinecone_index",
                        index_name=self.index_name,
                        dimension=dimension,
                        metric=self.metric,
                        cloud=self.cloud,
                        region=self.region,
                    )
                    await pc.create_index(
                        name=self.index_name,
                        dimension=dimension,
                        metric=self.metric,
                        spec=ServerlessSpec(cloud=self.cloud, region=self.region),
                    )
                desc = await pc.describe_index(self.index_name)
                self._index_host = desc.host
                self._index_dimension = int(getattr(desc, "dimension", 0) or dimension)
                return self._index_host

    async def _get_existing_index_host(self) -> tuple[str | None, int]:
        if self._index_host is not None and self._index_dimension > 0:
            return self._index_host, self._index_dimension

        async with self._index_lock:
            if self._index_host is not None and self._index_dimension > 0:
                return self._index_host, self._index_dimension

            async with PineconeAsyncio(api_key=self._api_key) as pc:
                if not await pc.has_index(self.index_name):
                    return None, 0
                desc = await pc.describe_index(self.index_name)
                self._index_host = desc.host
                self._index_dimension = int(getattr(desc, "dimension", 0) or 0)
                return self._index_host, self._index_dimension

    @staticmethod
    def _extract_matches(response: Any) -> list[dict[str, Any]]:
        matches = (
            response.get("matches", [])
            if isinstance(response, dict)
            else getattr(response, "matches", [])
        )
        normalized: list[dict[str, Any]] = []
        for match in matches:
            if isinstance(match, dict):
                match_id = str(match.get("id", ""))
                score = float(match.get("score", 0.0))
                metadata = dict(match.get("metadata") or {})
            else:
                match_id = str(getattr(match, "id", ""))
                score = float(getattr(match, "score", 0.0))
                metadata = dict(getattr(match, "metadata", None) or {})
            normalized.append({"id": match_id, "score": score, "metadata": metadata})
        return normalized

    async def ensure_collection(self, collection: str, dimension: int) -> None:
        """Ensure the shared serverless Pinecone index exists (namespaces are created on upsert)."""
        del collection  # Pinecone creates namespaces automatically on first upsert.
        await self._ensure_index_host(dimension)

    async def upsert_chunks(
        self,
        *,
        collection: str,
        chunks: Sequence[Chunk],
        dense_vectors: Sequence[Sequence[float]],
        sparse_vectors: Sequence[dict[str, list[Any]]],
    ) -> int:
        if not chunks:
            return 0
        if not (len(chunks) == len(dense_vectors) == len(sparse_vectors)):
            raise ValueError(
                "chunks, dense_vectors, and sparse_vectors must have the same length."
            )

        dimension = len(dense_vectors[0])
        host = await self._ensure_index_host(dimension)

        vectors: list[dict[str, Any]] = []
        for chunk, dense, sparse in zip(chunks, dense_vectors, sparse_vectors, strict=True):
            vector_payload: dict[str, Any] = {
                "id": deterministic_point_id(chunk),
                "values": list(dense),
                "metadata": chunk_to_metadata(chunk),
            }
            if sparse.get("indices"):
                vector_payload["sparse_values"] = {
                    "indices": sparse["indices"],
                    "values": sparse["values"],
                }
            vectors.append(vector_payload)

        async with (
            PineconeAsyncio(api_key=self._api_key) as pc,
            pc.IndexAsyncio(host=host) as index,
        ):
            for start in range(0, len(vectors), self.upsert_batch_size):
                batch = vectors[start : start + self.upsert_batch_size]
                await index.upsert(vectors=batch, namespace=collection, show_progress=False)

        logger.info(
            "pinecone_chunks_upserted",
            namespace=collection,
            count=len(vectors),
        )
        return len(vectors)

    async def list_by_doc_id(
        self,
        *,
        collection: str,
        doc_id: str,
        top_k: int = 100,
    ) -> list[dict[str, Any]]:
        """Query records belonging to a specific doc_id inside the chat namespace."""
        if self._index_host is None:
            async with PineconeAsyncio(api_key=self._api_key) as pc:
                if not await pc.has_index(self.index_name):
                    return []
                desc = await pc.describe_index(self.index_name)
                self._index_host = desc.host

        async with (
            PineconeAsyncio(api_key=self._api_key) as pc,
            pc.IndexAsyncio(host=self._index_host) as index,
        ):
                stats = await index.describe_index_stats()
                dim = int(stats.get("dimension", 0)) if isinstance(stats, dict) else int(
                    getattr(stats, "dimension", 0)
                )
                if dim <= 0:
                    return []
                res = await index.query(
                    vector=[0.0] * dim,
                    namespace=collection,
                    filter={"doc_id": {"$eq": doc_id}},
                    top_k=top_k,
                    include_metadata=True,
                )
        matches = res.get("matches", []) if isinstance(res, dict) else getattr(res, "matches", [])
        return [
            dict(m.get("metadata", {})) if isinstance(m, dict) else dict(getattr(m, "metadata", {}))
            for m in matches
        ]

    async def query_dense(
        self,
        *,
        collection: str,
        vector: Sequence[float],
        top_k: int = 20,
        metadata_filter: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Run a dense vector similarity search within a chat namespace."""
        if not vector or top_k <= 0:
            return []
        host, _ = await self._get_existing_index_host()
        if host is None:
            return []

        kwargs: dict[str, Any] = {
            "vector": list(vector),
            "namespace": collection,
            "top_k": top_k,
            "include_metadata": True,
        }
        if metadata_filter:
            kwargs["filter"] = metadata_filter

        async with (
            PineconeAsyncio(api_key=self._api_key) as pc,
            pc.IndexAsyncio(host=host) as index,
        ):
            res = await index.query(**kwargs)
        return self._extract_matches(res)

    async def query_sparse(
        self,
        *,
        collection: str,
        sparse_vector: dict[str, list[Any]],
        top_k: int = 20,
        metadata_filter: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Run a pure sparse BM25 query within a chat namespace using a zero dense vector."""
        indices = sparse_vector.get("indices") or []
        values = sparse_vector.get("values") or []
        if not indices or not values or top_k <= 0:
            return []
        host, dim = await self._get_existing_index_host()
        if host is None:
            return []

        async with (
            PineconeAsyncio(api_key=self._api_key) as pc,
            pc.IndexAsyncio(host=host) as index,
        ):
            if dim <= 0:
                stats = await index.describe_index_stats()
                dim = (
                    int(stats.get("dimension", 0))
                    if isinstance(stats, dict)
                    else int(getattr(stats, "dimension", 0))
                )
                if dim <= 0:
                    return []
                self._index_dimension = dim

            kwargs: dict[str, Any] = {
                "vector": [0.0] * dim,
                "sparse_vector": {"indices": list(indices), "values": list(values)},
                "namespace": collection,
                "top_k": top_k,
                "include_metadata": True,
            }
            if metadata_filter:
                kwargs["filter"] = metadata_filter
            res = await index.query(**kwargs)
        return self._extract_matches(res)


def get_vector_store(settings: Settings | None = None) -> PineconeHybridStore:
    """Create a configured ``PineconeHybridStore`` from application settings."""
    cfg = settings or get_settings()
    return PineconeHybridStore(
        api_key=cfg.pinecone_api_key,
        index_name=cfg.pinecone_index_name,
        cloud=cfg.pinecone_cloud,
        region=cfg.pinecone_region,
        metric=cfg.pinecone_metric,
        upsert_batch_size=cfg.pinecone_upsert_batch_size,
    )
