"""Application settings, loaded from environment variables / .env file."""
from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    app_name: str = "AI Knowledge Assistant"
    app_version: str = "0.5.0"
    environment: str = "development"
    log_level: str = "INFO"

    # Document ingestion (Day 2)
    max_upload_mb: int = 10
    chunk_size: int = 800      # max characters per chunk
    chunk_overlap: int = 150   # characters shared between neighbouring chunks
    data_dir: str = "data"

    # Embeddings + retrieval (Day 3)
    embedding_backend: str = "sentence-transformers"  # "hash" is a test-only stand-in
    embedding_model: str = "all-MiniLM-L6-v2"
    top_k: int = 4
    similarity_threshold: float = 0.30  # min cosine similarity to count as relevant
    collection_name: str = "documents"

    # LLM (Day 4): "gemini" (free tier) or "anthropic"; "fake" is a test-only stand-in
    llm_provider: str = "gemini"
    llm_model: str = ""  # empty = sensible default for the chosen provider
    llm_timeout_seconds: float = 30.0
    llm_max_output_tokens: int = 1024
    max_question_chars: int = 1000
    rate_limit_per_minute: int = 30  # per client IP; 0 turns the limit off
    gemini_api_key: str = ""
    anthropic_api_key: str = ""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    @property
    def llm_configured(self) -> bool:
        p = self.llm_provider.lower()
        return p == "fake" or (p == "gemini" and bool(self.gemini_api_key)) or (
            p == "anthropic" and bool(self.anthropic_api_key)
        )

    @property
    def resolved_model(self) -> str:
        if self.llm_model:
            return self.llm_model
        return {"gemini": "gemini-3.5-flash-lite", "anthropic": "claude-haiku-5-5"}.get(
            self.llm_provider, "fake-model"
        )

    @property
    def data_path(self) -> Path:
        p = Path(self.data_dir)
        return p if p.is_absolute() else PROJECT_ROOT / p

    @property
    def uploads_path(self) -> Path:
        return self.data_path / "uploads"

    @property
    def chroma_path(self) -> Path:
        return self.data_path / "chroma"

    @property
    def processed_path(self) -> Path:
        return self.data_path / "processed"


@lru_cache
def get_settings() -> Settings:
    """Cached so the .env file is read only once."""
    return Settings()
