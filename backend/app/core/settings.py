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
    reader: Literal["gemini", "patram_api", "patram_modal"] = "gemini"
    patram_api_url: str = ""
    patram_api_base_url: str = ""  # Legacy alias fallback for PATRAM_API_URL
    patram_api_key: str = ""
    modal_reader_url: str = ""

    # Reader client limits
    reader_timeout_seconds: float = 60.0
    reader_max_retries: int = 3
    reader_max_concurrency: int = 4

    # LiteLLM Model Routing (ALL LLM / vision / embedding calls go through LiteLLM)
    primary_llm: str = Field(default="")
    fallback_llms: Annotated[list[str], NoDecode] = Field(default_factory=list)
    judge_llm: str = Field(default="")
    vision_llm: str = Field(default="")
    embed_model: str = Field(default="")

    # Embedding client limits (Gemini free tier: 100 RPM, 30k TPM)
    embed_timeout_seconds: float = 30.0
    embed_max_retries: int = 4
    embed_max_concurrency: int = 4
    embed_batch_size: int = 64
    embed_rpm: int = 90
    embed_tpm: int = 25000

    # Cohere Rerank (via langchain-cohere, NOT LiteLLM; trial: 10 RPM, 1,000/month)
    cohere_api_key: str = ""
    cohere_rerank_model: str = "rerank-v5.0-pro"
    rerank_enabled: bool = True
    rerank_timeout_seconds: float = 30.0
    rerank_max_retries: int = 3
    rerank_max_concurrency: int = 2
    rerank_rpm: int = 10
    rerank_monthly_limit: int = 1000
    rerank_cache_max_size: int = 2048

    # Retrieval, Fusion & Abstention
    retrieve_k: int = 20
    rerank_top_n: int = 5
    rrf_k: int = 60
    retrieval_mode: Literal["dense", "sparse", "hybrid"] = "hybrid"
    rerank_score_threshold: float = 0.3
    translate_query_enabled: bool = True
    visual_check_enabled: bool = False
    visual_check_weak_score_threshold: float = 0.5
    visual_check_max_pages: int = 2
    llm_timeout_seconds: float = 45.0
    llm_max_retries: int = 3

    # Provider API keys (consumed by LiteLLM)
    groq_api_key: str = ""
    gemini_api_key: str = ""

    # Pinecone (each chat gets its own namespace chat_<uuid>, created only on PDF upload)
    pinecone_api_key: str = ""
    pinecone_index_name: str = "patram-pages"
    pinecone_namespace_prefix: str = "chat"
    pinecone_cloud: str = "aws"
    pinecone_region: str = "us-east-1"
    pinecone_metric: Literal["dotproduct", "cosine", "euclidean"] = "dotproduct"
    pinecone_dimension: int = 0  # 0 = auto-detect from first embedding batch
    pinecone_upsert_batch_size: int = 100

    # Hybrid sparse BM25 (fastembed)
    sparse_bm25_model: str = "Qdrant/bm25"

    # PDF Ingestion & Rendering
    max_pages: int = 50
    max_upload_mb: int = 25
    pdf_render_dpi: int = 150
    preview_jpeg_quality: int = 70
    preview_max_width: int = 1024
    parse_format: Literal["markdown", "html", "json"] = "markdown"
    parse_prompt_version: str = "v1"
    parse_cache_dir: str = "eval/cache/parses"
    cropped_parsing_enabled: bool = False

    # Chunking
    chunk_strategy: Literal["whole_page", "fixed_size", "structure_aware"] = "structure_aware"
    chunk_size: int = 1000
    chunk_overlap: int = 150

    # Neon Postgres
    database_url: str = ""

    # LangSmith tracing (env vars only; owner manages tracing)
    langsmith_tracing: bool = False
    langsmith_api_key: str = ""
    langsmith_project: str = "patram-track2"
    langsmith_endpoint: str = "https://api.smith.langchain.com"

    # Agent & Corrective RAG
    max_retries: int = 2
    pass_score: int = 6
    summarization_trigger_messages: int = 40
    summarization_trigger_tokens: int = 6000
    summarization_keep_last: int = 12

    # Auth & Security
    jwt_secret: str = Field(default="")
    jwt_algorithm: str = "HS256"
    jwt_expiry_hours: int = 24
    cors_origins: Annotated[list[str], NoDecode] = Field(default_factory=lambda: ["http://localhost:3000"])
    
    # Rate Limiting
    rate_limit_enabled: bool = True
    upload_rate_limit: str = "5/minute"
    chat_rate_limit: str = "30/minute"
    auth_rate_limit: str = "10/minute"
    global_daily_page_cap: int = 10000
    guest_account_prefix: str = "guest_"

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

    @field_validator("cors_origins", mode="before")
    @classmethod
    def _parse_cors_origins(cls, value: object) -> list[str]:
        if value is None or value == "":
            return ["http://localhost:3000"]
        if isinstance(value, str):
            return [item.strip() for item in value.split(",") if item.strip()]
        if isinstance(value, list):
            return [str(item).strip() for item in value if str(item).strip()]
        return ["http://localhost:3000"]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()

