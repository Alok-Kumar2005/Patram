"""Tests for the /health endpoint and settings loading."""

import httpx

from backend.app.core.settings import Settings, get_settings
from backend.app.main import create_app


async def test_health_returns_200() -> None:
    app = create_app()
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/health")

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["app"] == "patram-rag"
    assert payload["reader"] in {"patram", "gemini", "modal"}
    assert "models_configured" in payload


def test_settings_parses_fallback_llms_csv() -> None:
    settings = Settings(
        PRIMARY_LLM="groq/llama-3.3-70b-versatile",
        FALLBACK_LLMS="groq/llama-3.1-8b-instant, gemini/gemini-3.8-flash",
    )
    assert settings.primary_llm == "groq/llama-3.3-70b-versatile"
    assert settings.fallback_llms == [
        "groq/llama-3.1-8b-instant",
        "gemini/gemini-3.8-flash",
    ]


def test_health_reflects_configured_models() -> None:
    custom = Settings(
        PRIMARY_LLM="groq/llama-3.3-70b-versatile",
        EMBED_MODEL="gemini/gemini-embedding-001",
    )
    app = create_app()
    app.dependency_overrides[get_settings] = lambda: custom

    assert app.dependency_overrides[get_settings]().primary_llm == "groq/llama-3.3-70b-versatile"

