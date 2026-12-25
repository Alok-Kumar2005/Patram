"""Application settings loaded from environment variables via pydantic-settings."""

from functools import lru_cache
from typing import Annotated, Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict


class Settings(BaseSettings):
    """Typed runtime configuration. Never hard-code model names or secrets."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Runtime
    app_name: str = "patram-rag"
    app_env: Literal["development", "staging", "production", "test"] = "development"
    log_level: str = "INFO"
    host: str = "0.0.0.0"
    port: int = 8000

    # Document Reader (Patram 1.5 in submitted product & final evals; Gemini dev-only)
    reader: Literal["patram", "gemini", "modal"] = "gemini"
    patram_api_base_url: str = ""
    patram_api_key: str = ""
    modal_reader_url: str = ""

    # LiteLLM Model Routing (ALL LLM / vision / embedding calls go through LiteLLM)
    primary_llm: str = Field(default="")
    fallback_llms: Annotated[list[str], NoDecode] = Field(default_factory=list)
    judge_llm: str = Field(default="")
    vision_llm: str = Field(default="")
    embed_model: str = Field(default="")

    # Provider API keys (consumed by LiteLLM)
    groq_api_key: str = ""
    gemini_api_key: str = ""

    # Pinecone (each chat gets its own namespace/index, created only on PDF upload)
    pinecone_api_key: str = ""
    pinecone_index_name: str = "patram-pages"
    pinecone_namespace_prefix: str = "patram_chat"
    pinecone_cloud: str = "aws"
    pinecone_region: str = "us-east-1"

    # Neon Postgres
    database_url: str = ""

    # LangSmith tracing (env vars only; owner manages tracing)
    langsmith_tracing: bool = False
    langsmith_api_key: str = ""
    langsmith_project: str = "patram-track2"
    langsmith_endpoint: str = "https://api.smith.langchain.com"

    @field_validator("fallback_llms", mode="before")
    @classmethod
    def _parse_fallback_llms(cls, value: object) -> list[str]:
        if value is None or value == "":
            return []
        if isinstance(value, str):
            return [item.strip() for item in value.split(",") if item.strip()]
        if isinstance(value, list):
            return [str(item).strip() for item in value if str(item).strip()]
        raise ValueError("FALLBACK_LLMS must be a comma-separated string or list of strings.")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()

