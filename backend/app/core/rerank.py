"""Async Cohere reranker using ``langchain_cohere.CohereRerank`` (NOT LiteLLM).

Designed for Cohere trial key limits (10 RPM, 1,000 calls/month):
- Sliding-window RPM throttle
- Monthly call guard
- Exponential backoff retry on 429 / transient failures
- LRU result cache keyed by ``(model, query, chunk_ids)``
- Config switch (``RERANK_ENABLED``)
- Graceful fallback to the original fused hybrid order on any error
"""

from __future__ import annotations

import asyncio
from collections import OrderedDict
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any

from langchain_cohere import CohereRerank
from langchain_core.documents import Document

from backend.app.core.logging import get_logger
from backend.app.core.resilience import AsyncRateLimiter, is_rate_limit_error, retry_async
from backend.app.core.settings import Settings, get_settings

logger = get_logger(__name__)

CacheKey = tuple[str, str, tuple[str, ...]]


def _chunk_id(doc: Document, fallback_index: int) -> str:
    """Extract a stable chunk identifier from document metadata."""
    meta = doc.metadata or {}
    for key in ("chunk_id", "id", "doc_id"):
        value = meta.get(key)
        if value is not None:
            return str(value)
    return f"idx:{fallback_index}"


class CohereReranker:
    """Async reranker wrapping ``CohereRerank.acompress_documents`` with safeguards."""

    def __init__(
        self,
        *,
        api_key: str = "",
        model: str = "rerank-v5.0-pro",
        enabled: bool = True,
        rpm: int = 10,
        monthly_limit: int = 1000,
        cache_max_size: int = 2048,
        timeout_seconds: float = 30.0,
        max_retries: int = 3,
        max_concurrency: int = 2,
        client: Any | None = None,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.enabled = enabled
        self.monthly_limit = monthly_limit
        self.cache_max_size = max(0, cache_max_size)
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self._semaphore = asyncio.Semaphore(max(1, max_concurrency))
        self._limiter = AsyncRateLimiter(max_requests_per_minute=rpm)
        self._cache: OrderedDict[CacheKey, list[Document]] = OrderedDict()
        self._cache_lock = asyncio.Lock()
        self._month_key: str = datetime.now(UTC).strftime("%Y-%m")
        self._monthly_calls: int = 0
        self._client = client

    def _get_client(self, top_n: int) -> Any:
        if self._client is not None:
            return self._client
        return CohereRerank(
            cohere_api_key=self.api_key,
            model=self.model,
            top_n=top_n,
        )

    def _roll_month_if_needed(self) -> None:
        current = datetime.now(UTC).strftime("%Y-%m")
        if current != self._month_key:
            self._month_key = current
            self._monthly_calls = 0

    async def _cache_get(self, key: CacheKey) -> list[Document] | None:
        if self.cache_max_size == 0:
            return None
        async with self._cache_lock:
            cached = self._cache.get(key)
            if cached is not None:
                self._cache.move_to_end(key)
                return list(cached)
        return None

    async def _cache_set(self, key: CacheKey, docs: list[Document]) -> None:
        if self.cache_max_size == 0:
            return
        async with self._cache_lock:
            self._cache[key] = list(docs)
            self._cache.move_to_end(key)
            while len(self._cache) > self.cache_max_size:
                self._cache.popitem(last=False)

    async def arerank(
        self,
        query: str,
        documents: Sequence[Document],
        *,
        top_n: int | None = None,
    ) -> list[Document]:
        """Rerank documents asynchronously; fall back to fused hybrid order on failure."""
        docs_list = list(documents)
        if not docs_list:
            return []

        limit = min(top_n, len(docs_list)) if top_n is not None else len(docs_list)
        fallback = docs_list[:limit]

        if not self.enabled:
            logger.info("rerank_disabled_using_fused_order", count=len(fallback))
            return fallback

        if self._client is None and not self.api_key:
            logger.warning("rerank_missing_api_key_using_fused_order", model=self.model)
            return fallback

        chunk_ids = tuple(_chunk_id(doc, i) for i, doc in enumerate(docs_list))
        cache_key: CacheKey = (self.model, query, chunk_ids)

        cached = await self._cache_get(cache_key)
        if cached is not None:
            logger.debug("rerank_cache_hit", model=self.model, count=len(cached))
            return cached[:limit]

        self._roll_month_if_needed()
        if self._monthly_calls >= self.monthly_limit:
            logger.warning(
                "rerank_monthly_limit_reached_using_fused_order",
                model=self.model,
                monthly_calls=self._monthly_calls,
                monthly_limit=self.monthly_limit,
            )
            return fallback

        client = self._get_client(top_n=len(docs_list))

        async def _invoke() -> list[Document]:
            await self._limiter.acquire()
            result = await asyncio.wait_for(
                client.acompress_documents(documents=docs_list, query=query),
                timeout=self.timeout_seconds,
            )
            return list(result)

        try:
            async with self._semaphore:
                reranked = await retry_async(
                    _invoke,
                    max_retries=self.max_retries,
                    base_delay=2.0,
                    max_delay=30.0,
                    operation_name="cohere_rerank",
                )
            self._monthly_calls += 1
        except Exception as exc:
            logger.warning(
                "rerank_failed_using_fused_order",
                model=self.model,
                error_type=type(exc).__name__,
                rate_limited=is_rate_limit_error(exc),
                error=str(exc),
            )
            return fallback

        await self._cache_set(cache_key, reranked)
        return reranked[:limit]


def get_reranker(settings: Settings | None = None) -> CohereReranker:
    """Create a configured ``CohereReranker`` from application settings."""
    cfg = settings or get_settings()
    return CohereReranker(
        api_key=cfg.cohere_api_key,
        model=cfg.cohere_rerank_model,
        enabled=cfg.rerank_enabled,
        rpm=cfg.rerank_rpm,
        monthly_limit=cfg.rerank_monthly_limit,
        cache_max_size=cfg.rerank_cache_max_size,
        timeout_seconds=cfg.rerank_timeout_seconds,
        max_retries=cfg.rerank_max_retries,
        max_concurrency=cfg.rerank_max_concurrency,
    )

