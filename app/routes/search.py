"""POST /search - inspect semantic retrieval (no LLM involved).

Not one of the 3 required endpoints; it exists to test and demo the retrieval
step on its own. /ask (Day 4) builds on the same `retrieve()` function.
"""
from fastapi import APIRouter, Depends
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field, field_validator

from app.config import get_settings
from app.core.prompts import strip_controls
from app.core.rate_limit import rate_limit
from app.services.retrieval import retrieve

router = APIRouter(tags=["Search"])


class SearchRequest(BaseModel):
    query: str = Field(..., max_length=1000)
    top_k: int | None = Field(None, ge=1, le=10)

    @field_validator("query")
    @classmethod
    def not_blank(cls, v: str) -> str:
        v = strip_controls(v).strip()
        if not v:
            raise ValueError("query must not be empty")
        return v


class SearchHit(BaseModel):
    text: str
    filename: str
    doc_id: str
    page: int | None
    chunk_index: int
    score: float
    relevant: bool


class SearchResponse(BaseModel):
    query: str
    threshold: float
    has_relevant_context: bool
    results: list[SearchHit]


@router.post("/search", response_model=SearchResponse, dependencies=[Depends(rate_limit)])
async def search(body: SearchRequest) -> SearchResponse:
    hits = await run_in_threadpool(retrieve, body.query, body.top_k)
    return SearchResponse(
        query=body.query,
        threshold=get_settings().similarity_threshold,
        has_relevant_context=any(h["relevant"] for h in hits),
        results=[SearchHit(**h) for h in hits],
    )
