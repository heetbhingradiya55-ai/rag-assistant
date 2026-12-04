"""GET /health - liveness check."""
import logging
from datetime import datetime, timezone

from fastapi import APIRouter
from pydantic import BaseModel

from app.config import get_settings

logger = logging.getLogger(__name__)
router = APIRouter(tags=["Health"])


class HealthResponse(BaseModel):
    status: str
    app: str
    version: str
    environment: str
    timestamp: str
    indexed_chunks: int | None = None  # None if the vector DB cannot be read
    llm_provider: str
    llm_configured: bool  # True if an API key is set (the key itself is never shown)


@router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    s = get_settings()
    try:
        from app.services import vector_store

        chunks = vector_store.count()
    except Exception:  # health must never crash because a dependency is down
        logger.warning("Health check could not read the vector database")
        chunks = None
    return HealthResponse(
        status="ok",
        app=s.app_name,
        version=s.app_version,
        environment=s.environment,
        timestamp=datetime.now(timezone.utc).isoformat(),
        indexed_chunks=chunks,
        llm_provider=s.llm_provider,
        llm_configured=s.llm_configured,
    )
