"""FastAPI application entrypoint."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from backend.app.api.health import router as health_router
from backend.app.api.ingestion import router as ingestion_router
from backend.app.core.embeddings import get_embedder
from backend.app.core.logging import configure_logging, get_logger
from backend.app.core.reader.factory import get_reader
from backend.app.core.settings import get_settings
from backend.app.db.migrations import run_migrations
from backend.app.db.pool import close_pool, init_pool
from backend.app.db.repository import PostgresRepository
from backend.app.ingestion.cache import ParseCache
from backend.app.ingestion.manager import IngestionManager
from backend.app.ingestion.pipeline import IngestionDependencies
from backend.app.retrieval.pinecone_store import SparseBM25Encoder, get_vector_store


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    settings = get_settings()
    configure_logging(
        log_level=settings.log_level,
        json_logs=settings.app_env == "production",
    )
    logger = get_logger(__name__)

    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI) -> AsyncIterator[None]:
        logger.info(
            "app_startup",
            app=settings.app_name,
            env=settings.app_env,
            reader=settings.reader,
        )
        manager: IngestionManager | None = None
        if settings.database_url and settings.app_env != "test":
            pool = await init_pool(settings=settings)
            await run_migrations(pool)
            repo = PostgresRepository(pool)
            fastapi_app.state.repository = repo

            if settings.pinecone_api_key and settings.embed_model:
                deps = IngestionDependencies(
                    reader=get_reader(settings),
                    embedder=get_embedder(settings),
                    sparse_encoder=SparseBM25Encoder(settings.sparse_bm25_model),
                    vector_store=get_vector_store(settings),
                    repository=repo,
                    parse_cache=ParseCache(settings.parse_cache_dir, repository=repo),
                    settings=settings,
                )
                manager = IngestionManager(deps)
                fastapi_app.state.ingestion_manager = manager
                await manager.recover_stuck_jobs()

        try:
            yield
        finally:
            if manager is not None:
                await manager.shutdown()
            await close_pool()
            logger.info("app_shutdown", app=settings.app_name)

    app = FastAPI(
        title="Patram RAG API",
        description="Track 2: Read, then retrieve — multi-document QA with Patram 1.5.",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.include_router(health_router)
    app.include_router(ingestion_router)
    return app


app = create_app()

