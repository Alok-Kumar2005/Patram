"""Pytest configuration and shared fixtures for integration tests."""

import asyncio
import os
from uuid import UUID

import pytest
from fastapi.testclient import TestClient

from backend.app.core.auth import create_access_token
from backend.app.core.settings import get_settings
from backend.app.db.migrations import run_migrations
from backend.app.db.pool import close_pool, init_pool
from backend.app.db.repository import PostgresRepository
from backend.app.main import create_app

# Global pool for session scope
_db_pool = None


@pytest.fixture(scope="session", autouse=True)
def setup_db_session():
    """Initialize and cleanup database pool for entire test session."""
    global _db_pool
    settings = get_settings()
    if not settings.database_url:
        raise pytest.skip("DATABASE_URL not configured")
    
    # Set event loop policy for Windows
    if hasattr(asyncio, "WindowsSelectorEventLoopPolicy"):
        policy = asyncio.WindowsSelectorEventLoopPolicy()
        asyncio.set_event_loop_policy(policy)
    
    # Initialize DB
    _db_pool = asyncio.run(init_pool(settings=settings))
    asyncio.run(run_migrations(_db_pool))
    
    yield
    
    # Cleanup
    asyncio.run(close_pool())


@pytest.fixture
def client():
    """Create a test client with database initialized."""
    global _db_pool
    if _db_pool is None:
        pytest.skip("Database not initialized")
    
    # Set app_env to development
    os.environ["APP_ENV"] = "development"
    
    app = create_app()
    
    # Inject the pool and repo into the app state
    app.state.repository = PostgresRepository(_db_pool)
    
    return TestClient(app)


def get_auth_header(user_id: UUID | str) -> dict[str, str]:
    """Generate JWT Bearer token for a user ID."""
    if isinstance(user_id, str):
        from uuid import UUID
        user_id = UUID(user_id)
    
    settings = get_settings()
    token = create_access_token(user_id, settings)
    return {"Authorization": f"Bearer {token}"}
