"""FastAPI application entrypoint."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from backend.app.api.health import router as health_router
from backend.app.core.logging import configure_logging, get_logger
from backend.app.core.settings import get_settings


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    settings = get_settings()
    configure_logging(
        log_level=settings.log_level,
        json_logs=settings.app_env == "production",
    )
    logger = get_logger(__name__)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        logger.info(
            "app_startup",
            app=settings.app_name,
            env=settings.app_env,
            reader=settings.reader,
        )
        yield
        logger.info("app_shutdown", app=settings.app_name)

    app = FastAPI(
        title="Patram RAG API",
        description="Track 2: Read, then retrieve — multi-document QA with Patram 1.5.",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.include_router(health_router)
    return app


app = create_app()

