"""Shared FastAPI dependencies for auth and runtime services."""

from __future__ import annotations

from typing import Annotated
from uuid import UUID

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from backend.app.core.auth import decode_access_token
from backend.app.core.settings import get_settings
from backend.app.db.repository import StoreRepository
from backend.app.ingestion.manager import IngestionManager

security = HTTPBearer(auto_error=False)


async def get_current_user_id(
    request: Request,
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(security)] = None,
) -> UUID:
    """Resolve authenticated user UUID from Bearer token JWT.

    Enforces auth presence on user-facing routes so no unauthenticated request
    can access chats or documents.
    """
    settings = get_settings()
    if not credentials:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing authentication token.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    user_id = decode_access_token(credentials.credentials, settings)
    if user_id is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired token.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    return user_id


def get_repository(request: Request) -> StoreRepository:
    repo = getattr(request.app.state, "repository", None)
    if repo is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database repository is not configured.",
        )
    return repo


def get_ingestion_manager(request: Request) -> IngestionManager:
    manager = getattr(request.app.state, "ingestion_manager", None)
    if manager is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Ingestion service is not configured.",
        )
    return manager


CurrentUserId = Annotated[UUID, Depends(get_current_user_id)]
RepositoryDep = Annotated[StoreRepository, Depends(get_repository)]
IngestionManagerDep = Annotated[IngestionManager, Depends(get_ingestion_manager)]

