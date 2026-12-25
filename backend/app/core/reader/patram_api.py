"""BharatGen hosted Patram 1.5 API reader placeholder.

Access to the official BharatGen Patram API is pending, so no endpoints, auth
schemes, or request/response payloads are defined here yet.
"""

from __future__ import annotations

from backend.app.core.reader.base import (
    DocumentReader,
    ImageInput,
    ParseFormat,
    ProviderName,
    ReaderResult,
)


class PatramApiReader(DocumentReader):
    """Client skeleton for BharatGen's hosted Patram 1.5 API.

    Configured via environment variables ``PATRAM_API_URL`` and ``PATRAM_API_KEY``.
    """

    provider: ProviderName = "patram_api"

    def __init__(
        self,
        *,
        api_url: str = "",
        api_key: str = "",
        model: str = "patram-1.5",
        timeout_seconds: float = 60.0,
        max_retries: int = 3,
        max_concurrency: int = 4,
    ) -> None:
        self.api_url = api_url
        self.api_key = api_key
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.max_concurrency = max_concurrency

    async def parse_page(
        self,
        image: ImageInput,
        format: ParseFormat = "markdown",
    ) -> ReaderResult:
        # TODO(patram_api): Implement from the official BharatGen Patram 1.5 API docs
        # once access is granted. Do NOT invent endpoints, auth headers, or payloads.
        raise NotImplementedError(
            "PatramApiReader.parse_page is not implemented yet. "
            "Fill from official BharatGen Patram API docs once access arrives."
        )

    async def parse_region(
        self,
        image: ImageInput,
        instruction: str,
    ) -> ReaderResult:
        # TODO(patram_api): Implement from the official BharatGen Patram 1.5 API docs
        # once access is granted. Do NOT invent endpoints, auth headers, or payloads.
        raise NotImplementedError(
            "PatramApiReader.parse_region is not implemented yet. "
            "Fill from official BharatGen Patram API docs once access arrives."
        )

    async def ask_page(
        self,
        image: ImageInput,
        question: str,
    ) -> ReaderResult:
        # TODO(patram_api): Implement from the official BharatGen Patram 1.5 API docs
        # once access is granted. Do NOT invent endpoints, auth headers, or payloads.
        raise NotImplementedError(
            "PatramApiReader.ask_page is not implemented yet. "
            "Fill from official BharatGen Patram API docs once access arrives."
        )

