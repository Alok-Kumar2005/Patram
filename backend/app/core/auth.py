"""Authentication helpers: password hashing and JWT tokens."""

from __future__ import annotations

import secrets
from datetime import UTC, datetime, timedelta
from uuid import UUID

import jwt
from pwdlib import PasswordHash
from pwdlib.hashers.argon2 import Argon2Hasher

from backend.app.core.settings import Settings

# Argon2id is the recommended password hasher (OWASP, 2024)
pwd_context = PasswordHash((Argon2Hasher(),))


def hash_password(plain_password: str) -> str:
    """Hash a plain password using Argon2id."""
    return pwd_context.hash(plain_password)


def verify_password(plain_password: str, hashed_password: str) -> bool:
    """Verify plain password against Argon2id hash."""
    return pwd_context.verify(plain_password, hashed_password)


def create_access_token(user_id: UUID, settings: Settings) -> str:
    """Create a JWT access token for the user."""
    expire = datetime.now(UTC) + timedelta(hours=settings.jwt_expiry_hours)
    payload = {
        "sub": str(user_id),
        "exp": expire,
        "iat": datetime.now(UTC),
    }
    return jwt.encode(payload, settings.jwt_secret, algorithm=settings.jwt_algorithm)


def decode_access_token(token: str, settings: Settings) -> UUID | None:
    """Decode JWT token and return user_id, or None if invalid/expired."""
    try:
        payload = jwt.decode(token, settings.jwt_secret, algorithms=[settings.jwt_algorithm])
        user_id_str: str | None = payload.get("sub")
        if user_id_str is None:
            return None
        return UUID(user_id_str)
    except (jwt.ExpiredSignatureError, jwt.InvalidTokenError, ValueError):
        return None


def generate_guest_email(prefix: str = "guest_") -> str:
    """Generate a unique guest email address."""
    random_suffix = secrets.token_hex(8)
    return f"{prefix}{random_suffix}@guest.local"


