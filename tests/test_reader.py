"""Unit tests for reader interface, embeddings client, and Cohere reranker."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from langchain_core.documents import Document

from backend.app.core.embeddings import LiteLLMEmbedder
from backend.app.core.reader import (
    GeminiReader,
    PatramApiReader,
    PatramModalReader,
    encode_image_to_data_url,
    get_reader,
)
from backend.app.core.rerank import CohereReranker
from backend.app.core.settings import Settings


def _fake_completion(content: str = "hello", finish_reason: str = "stop") -> SimpleNamespace:
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=content),
                finish_reason=finish_reason,
            )
        ],
        usage=SimpleNamespace(prompt_tokens=12, completion_tokens=8, total_tokens=20),
    )


def _fake_embedding_response(vectors: list[list[float]]) -> SimpleNamespace:
    return SimpleNamespace(
        data=[SimpleNamespace(index=i, embedding=vec) for i, vec in enumerate(vectors)]
    )


def test_encode_image_to_data_url_bytes_and_passthrough(tmp_path: Path) -> None:
    png_bytes = b"\x89PNG\r\n\x1a\nfake"
    url = encode_image_to_data_url(png_bytes)
    assert url.startswith("data:image/png;base64,")
    assert encode_image_to_data_url(url) == url

    file_path = tmp_path / "sample.jpg"
    file_path.write_bytes(b"\xff\xd8\xfffakejpeg")
    assert encode_image_to_data_url(file_path).startswith("data:image/jpeg;base64,")


def test_get_reader_switches_by_env_setting() -> None:
    gemini = get_reader(Settings(reader="gemini", vision_llm="gemini/test-vision"))
    assert isinstance(gemini, GeminiReader)
    assert gemini.provider == "gemini"

    patram_api = get_reader(
        Settings(
            reader="patram_api",
            patram_api_url="https://example.invalid",
            patram_api_key="dummy",
        )
    )
    assert isinstance(patram_api, PatramApiReader)
    assert patram_api.provider == "patram_api"

    patram_modal = get_reader(Settings(reader="patram_modal"))
    assert isinstance(patram_modal, PatramModalReader)
    assert patram_modal.provider == "patram_modal"


async def test_patram_api_and_modal_stubs_raise_not_implemented() -> None:
    api_reader = PatramApiReader(api_url="https://example.invalid", api_key="key")
    modal_reader = PatramModalReader()

    for reader in (api_reader, modal_reader):
        with pytest.raises(NotImplementedError):
            await reader.parse_page(b"\x89PNG\r\n\x1a\n", format="markdown")
        with pytest.raises(NotImplementedError):
            await reader.parse_region(b"\x89PNG\r\n\x1a\n", "extract header")
        with pytest.raises(NotImplementedError):
            await reader.ask_page(b"\x89PNG\r\n\x1a\n", "What is the total?")


async def test_gemini_reader_parse_region_and_ask_page() -> None:
    reader = GeminiReader(model="gemini/test-vision", api_key="fake-key", max_retries=1)
    mock_acompletion = AsyncMock(
        return_value=_fake_completion(content="| A | B |", finish_reason="length")
    )

    with patch("backend.app.core.reader.gemini.litellm.acompletion", mock_acompletion):
        res_md = await reader.parse_page(b"\x89PNG\r\n\x1a\n", format="markdown")
        res_html = await reader.parse_page(b"\x89PNG\r\n\x1a\n", format="html")
        res_json = await reader.parse_page(b"\x89PNG\r\n\x1a\n", format="json")
        res_region = await reader.parse_region(b"\x89PNG\r\n\x1a\n", "read table")
        res_ask = await reader.ask_page(b"\x89PNG\r\n\x1a\n", "what is x?")

    for result in (res_md, res_html, res_json, res_region, res_ask):
        assert result.provider == "gemini"
        assert result.model == "gemini/test-vision"
        assert result.input_tokens == 12
        assert result.output_tokens == 8
        assert result.total_tokens == 20
        assert result.truncated is True
        assert result.latency_ms >= 0.0

    assert res_md.format == "markdown"
    assert res_html.format == "html"
    assert res_json.format == "json"
    assert mock_acompletion.await_count == 5


async def test_gemini_reader_retries_on_429() -> None:
    class FakeRateLimitError(Exception):
        status_code = 429

    reader = GeminiReader(model="gemini/test-vision", max_retries=2)
    mock_acompletion = AsyncMock(
        side_effect=[FakeRateLimitError("429 Too Many Requests"), _fake_completion("ok")]
    )

    with (
        patch("backend.app.core.reader.gemini.litellm.acompletion", mock_acompletion),
        patch("backend.app.core.resilience.asyncio.sleep", new_callable=AsyncMock),
    ):
        result = await reader.parse_page(b"\x89PNG\r\n\x1a\n", format="markdown")

    assert result.text == "ok"
    assert result.truncated is False
    assert mock_acompletion.await_count == 2


async def test_litellm_embedder_batches_and_preserves_order() -> None:
    embedder = LiteLLMEmbedder(
        model="gemini/gemini-embedding-001",
        batch_size=2,
        rpm=1000,
        tpm=1_000_000,
        max_concurrency=2,
    )

    async def _fake_aembedding(**kwargs: object) -> SimpleNamespace:
        inputs = kwargs["input"]
        assert isinstance(inputs, list)
        return _fake_embedding_response([[float(len(t)), 1.0] for t in inputs])

    with patch(
        "backend.app.core.embeddings.litellm.aembedding", side_effect=_fake_aembedding
    ) as mock_emb:
        vectors = await embedder.aembed_documents(["a", "bb", "ccc", "dddd", "eeeee"])

    assert mock_emb.await_count == 3
    assert vectors == [[1.0, 1.0], [2.0, 1.0], [3.0, 1.0], [4.0, 1.0], [5.0, 1.0]]


async def test_cohere_reranker_caches_by_model_query_and_chunk_ids() -> None:
    docs = [
        Document(page_content="first", metadata={"chunk_id": "c1"}),
        Document(page_content="second", metadata={"chunk_id": "c2"}),
    ]
    fake_client = SimpleNamespace(
        acompress_documents=AsyncMock(return_value=[docs[1], docs[0]])
    )
    reranker = CohereReranker(
        model="rerank-v5.0-pro",
        api_key="fake-key",
        rpm=100,
        client=fake_client,
    )

    first = await reranker.arerank("query one", docs)
    second = await reranker.arerank("query one", docs)

    assert [d.metadata["chunk_id"] for d in first] == ["c2", "c1"]
    assert [d.metadata["chunk_id"] for d in second] == ["c2", "c1"]
    assert fake_client.acompress_documents.await_count == 1


async def test_cohere_reranker_falls_back_on_error_and_when_disabled() -> None:
    docs = [
        Document(page_content="first", metadata={"chunk_id": "c1"}),
        Document(page_content="second", metadata={"chunk_id": "c2"}),
    ]

    # Disabled switch
    disabled = CohereReranker(enabled=False)
    res_disabled = await disabled.arerank("q", docs)
    assert [d.metadata["chunk_id"] for d in res_disabled] == ["c1", "c2"]

    # Runtime error -> fallback to fused hybrid order
    failing_client = SimpleNamespace(
        acompress_documents=AsyncMock(side_effect=RuntimeError("boom"))
    )
    reranker = CohereReranker(
        model="rerank-v5.0-pro",
        api_key="fake-key",
        max_retries=0,
        client=failing_client,
    )
    res_fallback = await reranker.arerank("q", docs)
    assert [d.metadata["chunk_id"] for d in res_fallback] == ["c1", "c2"]

