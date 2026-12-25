"""Factory selecting the active DocumentReader from environment settings."""

from __future__ import annotations

from backend.app.core.reader.base import DocumentReader
from backend.app.core.reader.gemini import GeminiReader
from backend.app.core.reader.patram_api import PatramApiReader
from backend.app.core.reader.patram_modal import PatramModalReader
from backend.app.core.settings import Settings, get_settings


def get_reader(settings: Settings | None = None) -> DocumentReader:
    """Return the configured ``DocumentReader`` implementation for ``READER`` env var."""
    cfg = settings or get_settings()

    if cfg.reader == "gemini":
        api_key: str | None = None
        if cfg.vision_llm.startswith("gemini/"):
            api_key = cfg.gemini_api_key or None
        elif cfg.vision_llm.startswith("groq/"):
            api_key = cfg.groq_api_key or None
        return GeminiReader(
            model=cfg.vision_llm,
            api_key=api_key,
            timeout_seconds=cfg.reader_timeout_seconds,
            max_retries=cfg.reader_max_retries,
            max_concurrency=cfg.reader_max_concurrency,
        )

    if cfg.reader == "patram_api":
        return PatramApiReader(
            api_url=cfg.patram_api_url or cfg.patram_api_base_url,
            api_key=cfg.patram_api_key,
            timeout_seconds=cfg.reader_timeout_seconds,
            max_retries=cfg.reader_max_retries,
            max_concurrency=cfg.reader_max_concurrency,
        )

    if cfg.reader == "patram_modal":
        return PatramModalReader(
            endpoint_url=cfg.modal_reader_url,
            timeout_seconds=cfg.reader_timeout_seconds,
            max_retries=cfg.reader_max_retries,
            max_concurrency=cfg.reader_max_concurrency,
        )

    raise ValueError(f"Unsupported READER provider: {cfg.reader!r}")

