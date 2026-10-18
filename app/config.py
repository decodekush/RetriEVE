from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration loaded from environment variables and .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # PostgreSQL (pgvector)
    POSTGRES_DSN: str = "postgresql://kushagraagarwal@localhost:5432/retrieve_rag"
    POSTGRES_POOL_MIN: int = Field(default=4, ge=1)
    POSTGRES_POOL_MAX: int = Field(default=40, ge=1)
    HNSW_EF_SEARCH: int = Field(default=64, ge=10, le=512)

    # Redis semantic cache
    REDIS_URL: str = "redis://localhost:6379/0"
    CACHE_TTL: int = Field(default=3600, ge=1)
    CACHE_SIMILARITY_THRESHOLD: float = Field(default=0.92, ge=0.0, le=1.0)
    CACHE_EXACT_MATCH_ENABLED: bool = True
    CACHE_MAX_SCAN_ENTRIES: int = Field(default=500, ge=10)

    # Providers
    LLM_PROVIDER: Literal["gemini", "ollama", "mock", "auto"] = "auto"
    EMBEDDING_PROVIDER: Literal["gemini", "fastembed", "hash", "auto"] = "auto"
    EMBEDDING_MODEL: str = "BAAI/bge-base-en-v1.5"
    EMBEDDING_DIMS: int = Field(default=768, ge=64, le=3072)
    FASTEMBED_CACHE_DIR: str = ".fastembed_cache"

    # Gemini
    GEMINI_API_KEY: str = ""
    SIMPLE_MODEL: str = "gemini-2.5-flash"
    COMPLEX_MODEL: str = "gemini-2.5-pro"

    # Ollama
    OLLAMA_BASE_URL: str = "http://localhost:11434"
    OLLAMA_SIMPLE_MODEL: str = "qwen2.5-coder:3b"
    OLLAMA_COMPLEX_MODEL: str = "su_robin/gemma-4-E4B-it-Q4_K_M:latest"
    OLLAMA_TIMEOUT_SECONDS: float = Field(default=120.0, gt=0.0)
    OLLAMA_MAX_TOKENS: int = Field(default=384, ge=64, le=4096)

    # Hybrid retrieval, RRF, and dynamic reranking
    RETRIEVAL_DENSE_K: int = Field(default=30, ge=1)
    RETRIEVAL_BM25_K: int = Field(default=30, ge=1)
    BM25_K1: float = Field(default=1.5, gt=0.0)
    BM25_B: float = Field(default=0.75, ge=0.0, le=1.0)
    RRF_K: int = Field(default=60, ge=1)
    RRF_DENSE_WEIGHT: float = Field(default=0.55, ge=0.0)
    RRF_BM25_WEIGHT: float = Field(default=0.45, ge=0.0)
    RERANKER_MODE: Literal["heuristic", "dynamic", "cross_encoder", "none"] = "cross_encoder"
    CROSS_ENCODER_MODEL: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    RERANKER_TOP_K: int = Field(default=5, ge=1, le=50)
    MIN_RETRIEVAL_SCORE: float = Field(default=0.25, ge=0.0, le=1.0)

    # Cost-aware routing & multi-tenancy
    COMPLEXITY_THRESHOLD: float = Field(default=0.42, ge=0.0, le=1.0)
    DEFAULT_TENANT_ID: str = "default"
    DEFAULT_CORPUS_VERSION: str = "v1.0"

    # API & logging
    API_KEY: str = "retrieve-dev-key"
    LOG_LEVEL: str = "INFO"
    INIT_SQL_PATH: str = str(Path(__file__).resolve().parent.parent / "infra" / "init.sql")

    @model_validator(mode="after")
    def _validate_provider_keys(self) -> "Settings":
        if self.LLM_PROVIDER == "gemini" and not self.GEMINI_API_KEY:
            raise ValueError("GEMINI_API_KEY is required when LLM_PROVIDER='gemini'")
        if self.EMBEDDING_PROVIDER == "gemini" and not self.GEMINI_API_KEY:
            raise ValueError("GEMINI_API_KEY is required when EMBEDDING_PROVIDER='gemini'")
        return self


cfg = Settings()
