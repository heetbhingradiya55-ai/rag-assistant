"""Application settings, loaded from environment variables / .env file."""
from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    app_name: str = "AI Knowledge Assistant"
    app_version: str = "0.3.0"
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

    # Used from Day 4 onwards
    anthropic_api_key: str = ""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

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
