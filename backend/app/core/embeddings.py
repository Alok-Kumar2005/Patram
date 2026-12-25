"""Multilingual async embedding client routed through LiteLLM.

Respects free-tier rate limits (RPM & TPM) via batching, sliding-window throttling,
concurrency limits, timeouts, and exponential backoff retries.
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from typing import Any

import litellm

from backend.app.core.logging import get_logger
from backend.app.core.resilience import AsyncRateLimiter, retry_async
from backend.app.core.settings import Settings, get_settings

logger = get_logger(__name__)


def _estimate_tokens(texts: Sequence[str]) -> int:
    """Rough conservative token estimate (~4 chars/token) for TPM throttling."""
    return max(1, sum((len(t) + 3) // 4 for t in texts))


def _extract_vectors(response: Any, expected_count: int) -> list[list[float]]:
    data = getattr(response, "data", None)
    if data is None and isinstance(response, dict):
        data = response.get("data")
    if not data:
        raise ValueError("Embedding response did not contain any vectors.")

    indexed: list[tuple[int, list[float]]] = []
    for pos, item in enumerate(data):
        if isinstance(item, dict):
            idx = int(item.get("index", pos))
            vec = item["embedding"]
        else:
            idx = int(getattr(item, "index", pos))
            vec = item.embedding
        indexed.append((idx, list(vec)))

    indexed.sort(key=lambda pair: pair[0])
    vectors = [vec for _, vec in indexed]
    if len(vectors) != expected_count:
        raise ValueError(
            f"Expected {expected_count} embedding vectors, received {len(vectors)}."
        )
    return vectors


class LiteLLMEmbedder:
    """Async batched embedding client backed by LiteLLM (`EMBED_MODEL`)."""

    def __init__(
        self,
        model: str,
        *,
        api_key: str | None = None,
        batch_size: int = 64,
        rpm: int = 90,
        tpm: int = 25000,
        timeout_seconds: float = 30.0,
        max_retries: int = 4,
        max_concurrency: int = 4,
    ) -> None:
        if not model:
            raise ValueError("EMBED_MODEL must be set.")
        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")
        if max_concurrency <= 0:
            raise ValueError("max_concurrency must be positive.")

        self.model = model
        self._api_key = api_key or None
        self.batch_size = batch_size
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self._semaphore = asyncio.Semaphore(max_concurrency)
        self._limiter = AsyncRateLimiter(
            max_requests_per_minute=rpm,
            max_tokens_per_minute=tpm,
        )

    async def _embed_batch(self, batch: list[str]) -> list[list[float]]:
        est_tokens = _estimate_tokens(batch)
        call_kwargs: dict[str, Any] = {
            "model": self.model,
            "input": batch,
            "timeout": self.timeout_seconds,
        }
        if self._api_key:
            call_kwargs["api_key"] = self._api_key

        async def _invoke() -> Any:
            await self._limiter.acquire(estimated_tokens=est_tokens)
            return await asyncio.wait_for(
                litellm.aembedding(**call_kwargs),
                timeout=self.timeout_seconds,
            )

        async with self._semaphore:
            response = await retry_async(
                _invoke,
                max_retries=self.max_retries,
                operation_name="litellm_embed_batch",
            )
        return _extract_vectors(response, expected_count=len(batch))

    async def aembed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed a sequence of document texts in rate-limited batches, preserving order."""
        if not texts:
            return []

        items = list(texts)
        batches = [
            items[i : i + self.batch_size] for i in range(0, len(items), self.batch_size)
        ]

        results = await asyncio.gather(*(self._embed_batch(batch) for batch in batches))
        vectors: list[list[float]] = []
        for batch_vectors in results:
            vectors.extend(batch_vectors)
        return vectors

    async def aembed_query(self, text: str) -> list[float]:
        """Embed a single query string."""
        vectors = await self.aembed_documents([text])
        return vectors[0]


def get_embedder(settings: Settings | None = None) -> LiteLLMEmbedder:
    """Create a configured ``LiteLLMEmbedder`` from application settings."""
    cfg = settings or get_settings()
    return LiteLLMEmbedder(
        model=cfg.embed_model,
        api_key=cfg.gemini_api_key if cfg.embed_model.startswith("gemini/") else None,
        batch_size=cfg.embed_batch_size,
        rpm=cfg.embed_rpm,
        tpm=cfg.embed_tpm,
        timeout_seconds=cfg.embed_timeout_seconds,
        max_retries=cfg.embed_max_retries,
        max_concurrency=cfg.embed_max_concurrency,
    )

