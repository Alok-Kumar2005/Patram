"""Idempotent SQL schema migrations for Neon Postgres."""

from __future__ import annotations

from psycopg_pool import AsyncConnectionPool

from backend.app.core.logging import get_logger

logger = get_logger(__name__)

MIGRATIONS: tuple[tuple[str, str], ...] = (
    (
        "001_initial_schema",
        """
        CREATE TABLE IF NOT EXISTS schema_migrations (
            version TEXT PRIMARY KEY,
            applied_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
        );

        CREATE TABLE IF NOT EXISTS users (
            id UUID PRIMARY KEY,
            email TEXT UNIQUE NOT NULL,
            password_hash TEXT NULL,
            is_guest BOOLEAN NOT NULL DEFAULT FALSE,
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
        );

        CREATE TABLE IF NOT EXISTS chats (
            id UUID PRIMARY KEY,
            user_id UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            title TEXT NULL,
            retrieval_id TEXT NULL,
            reader_provider TEXT NULL,
            reader_model TEXT NULL,
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
        );

        CREATE INDEX IF NOT EXISTS idx_chats_user_id ON chats(user_id);

        CREATE TABLE IF NOT EXISTS documents (
            id UUID PRIMARY KEY,
            chat_id UUID NOT NULL REFERENCES chats(id) ON DELETE CASCADE,
            user_id UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            filename TEXT NOT NULL,
            file_sha256 TEXT NOT NULL,
            file_size_bytes BIGINT NOT NULL,
            page_count INT NOT NULL,
            processed_pages INT NOT NULL DEFAULT 0,
            failed_pages INT NOT NULL DEFAULT 0,
            status TEXT NOT NULL DEFAULT 'pending'
                CHECK (status IN ('pending', 'processing', 'completed', 'failed')),
            progress REAL NOT NULL DEFAULT 0.0,
            error TEXT NULL,
            reader_provider TEXT NOT NULL,
            reader_model TEXT NOT NULL,
            parse_format TEXT NOT NULL,
            chunk_strategy TEXT NOT NULL,
            dpi INT NOT NULL,
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            UNIQUE (chat_id, file_sha256)
        );

        CREATE INDEX IF NOT EXISTS idx_documents_chat_id ON documents(chat_id);
        CREATE INDEX IF NOT EXISTS idx_documents_user_id ON documents(user_id);
        CREATE INDEX IF NOT EXISTS idx_documents_status ON documents(status);

        CREATE TABLE IF NOT EXISTS pages (
            id UUID PRIMARY KEY,
            document_id UUID NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
            chat_id UUID NOT NULL REFERENCES chats(id) ON DELETE CASCADE,
            page_number INT NOT NULL CHECK (page_number >= 1),
            parsed_text TEXT NOT NULL DEFAULT '',
            preview_jpeg BYTEA NULL,
            status TEXT NOT NULL DEFAULT 'completed'
                CHECK (status IN ('pending', 'completed', 'failed')),
            error TEXT NULL,
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            UNIQUE (document_id, page_number)
        );

        CREATE INDEX IF NOT EXISTS idx_pages_document_id ON pages(document_id);
        CREATE INDEX IF NOT EXISTS idx_pages_chat_id ON pages(chat_id);

        CREATE TABLE IF NOT EXISTS messages (
            id UUID PRIMARY KEY,
            chat_id UUID NOT NULL REFERENCES chats(id) ON DELETE CASCADE,
            user_id UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            role TEXT NOT NULL CHECK (role IN ('user', 'assistant', 'system')),
            content TEXT NOT NULL,
            citations JSONB NOT NULL DEFAULT '[]'::jsonb,
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
        );

        CREATE INDEX IF NOT EXISTS idx_messages_chat_id ON messages(chat_id, created_at);

        CREATE TABLE IF NOT EXISTS parse_cache (
            cache_key TEXT PRIMARY KEY,
            file_sha256 TEXT NOT NULL,
            page_number INT NOT NULL,
            format TEXT NOT NULL,
            provider TEXT NOT NULL,
            model TEXT NOT NULL,
            prompt_version TEXT NOT NULL,
            dpi INT NOT NULL,
            parsed_text TEXT NOT NULL,
            latency_ms DOUBLE PRECISION NULL,
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
        );

        CREATE INDEX IF NOT EXISTS idx_parse_cache_lookup
            ON parse_cache(file_sha256, page_number, format, provider);
        """,
    ),
)


async def run_migrations(pool: AsyncConnectionPool) -> list[str]:
    """Apply all unapplied SQL migrations in order and return applied version names."""
    applied: list[str] = []
    async with pool.connection() as conn:
        async with conn.cursor() as cur:
            await cur.execute(
                """
                CREATE TABLE IF NOT EXISTS schema_migrations (
                    version TEXT PRIMARY KEY,
                    applied_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                );
                """
            )
            await cur.execute("SELECT version FROM schema_migrations;")
            existing = {row["version"] for row in await cur.fetchall()}

            for version, sql in MIGRATIONS:
                if version in existing:
                    continue
                await cur.execute(sql)
                await cur.execute(
                    "INSERT INTO schema_migrations (version) VALUES (%s);",
                    (version,),
                )
                applied.append(version)
                logger.info("migration_applied", version=version)
        await conn.commit()
    return applied

