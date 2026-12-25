"""Authentication routes: register, login, guest, /me."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel, EmailStr, Field
from slowapi import Limiter
from slowapi.util import get_remote_address

from backend.app.core.auth import (
    create_access_token,
    generate_guest_email,
    hash_password,
    verify_password,
)
from backend.app.core.logging import get_logger
from backend.app.core.settings import get_settings
from backend.app.db.repository import StoreRepository

from .deps import RepositoryDep, get_current_user_id

logger = get_logger(__name__)
router = APIRouter(prefix="/auth", tags=["auth"])
settings = get_settings()
limiter = Limiter(key_func=get_remote_address)


class RegisterRequest(BaseModel):
    email: EmailStr
    password: str = Field(..., min_length=8, max_length=128)


class LoginRequest(BaseModel):
    email: EmailStr
    password: str


class AuthResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user_id: str
    email: str


class UserResponse(BaseModel):
    id: str
    email: str
    is_guest: bool


@router.post("/register", response_model=AuthResponse, status_code=status.HTTP_201_CREATED)
@limiter.limit(settings.auth_rate_limit if settings.rate_limit_enabled else "1000/minute")
async def register(
    request: Request,
    body: RegisterRequest,
    repo: RepositoryDep,
) -> AuthResponse:
    """Register a new user with email and password."""
    existing = await repo.get_user_by_email(body.email)
    if existing:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Email already registered.",
        )

    password_hash = hash_password(body.password)
    user = await repo.create_user(email=body.email, password_hash=password_hash, is_guest=False)

    token = create_access_token(user.id, settings)
    logger.info("user_registered", user_id=str(user.id), email=user.email)

    return AuthResponse(
        access_token=token,
        user_id=str(user.id),
        email=user.email,
    )


@router.post("/login", response_model=AuthResponse)
@limiter.limit(settings.auth_rate_limit if settings.rate_limit_enabled else "1000/minute")
async def login(
    request: Request,
    body: LoginRequest,
    repo: RepositoryDep,
) -> AuthResponse:
    """Login with email and password, returning JWT."""
    user = await repo.get_user_by_email(body.email)
    if not user or not user.password_hash:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password.",
        )

    if not verify_password(body.password, user.password_hash):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password.",
        )

    token = create_access_token(user.id, settings)
    logger.info("user_logged_in", user_id=str(user.id), email=user.email)

    return AuthResponse(
        access_token=token,
        user_id=str(user.id),
        email=user.email,
    )


@router.post("/guest", response_model=AuthResponse, status_code=status.HTTP_201_CREATED)
@limiter.limit(settings.auth_rate_limit if settings.rate_limit_enabled else "1000/minute")
async def create_guest(
    request: Request,
    repo: RepositoryDep,
) -> AuthResponse:
    """Create a temporary guest account for trying the app without sign-up."""
    guest_email = generate_guest_email(settings.guest_account_prefix)
    # Guest accounts have NULL password_hash and is_guest=TRUE
    user = await repo.create_user(email=guest_email, password_hash="", is_guest=True)

    token = create_access_token(user.id, settings)
    logger.info("guest_account_created", user_id=str(user.id), email=user.email)

    return AuthResponse(
        access_token=token,
        user_id=str(user.id),
        email=user.email,
    )


@router.get("/me", response_model=UserResponse)
async def get_current_user(
    user_id: Annotated[str, Depends(get_current_user_id)],
    repo: RepositoryDep,
) -> UserResponse:
    """Get current authenticated user profile."""
    user = await repo.get_user_by_id(user_id)  # user_id is already a UUID from dependency
    if not user:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="User not found.",
        )

    return UserResponse(
        id=str(user.id),
        email=user.email,
        is_guest=user.is_guest,
    )


