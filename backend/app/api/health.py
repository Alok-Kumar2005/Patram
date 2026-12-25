"""Health check endpoint."""

from typing import Annotated

from fastapi import APIRouter, Depends
from pydantic import BaseModel

from backend.app.core.settings import Settings, get_settings

router = APIRouter(tags=["health"])


class HealthResponse(BaseModel):
    status: str
    app: str
    env: str
    reader: str
    models_configured: dict[str, bool]


@router.get("/health", response_model=HealthResponse)
async def health_check(
    settings: Annotated[Settings, Depends(get_settings)],
) -> HealthResponse:
    """Return service liveness and non-secret configuration readiness."""
    return HealthResponse(
        status="ok",
        app=settings.app_name,
        env=settings.app_env,
        reader=settings.reader,
        models_configured={
            "primary_llm": bool(settings.primary_llm),
            "fallback_llms": bool(settings.fallback_llms),
            "judge_llm": bool(settings.judge_llm),
            "vision_llm": bool(settings.vision_llm),
            "embed_model": bool(settings.embed_model),
        },
    )

