"""POST /ask - ask a question about the uploaded documents."""
from fastapi import APIRouter, Depends
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field, field_validator

from app.core.prompts import strip_controls
from app.core.rate_limit import rate_limit
from app.services.rag import answer_question

router = APIRouter(tags=["Ask"])


class AskRequest(BaseModel):
    question: str = Field(..., max_length=1000)

    @field_validator("question")
    @classmethod
    def not_blank(cls, v: str) -> str:
        v = strip_controls(v).strip()
        if not v:
            raise ValueError("question must not be empty")
        return v


class Source(BaseModel):
    filename: str
    page: int | None
    chunk_index: int
    score: float


class Usage(BaseModel):
    input_tokens: int
    output_tokens: int


class AskResponse(BaseModel):
    answer: str
    status: str  # "answered" | "not_found" | "blocked"
    sources: list[Source]
    usage: Usage | None = None


@router.post("/ask", response_model=AskResponse, dependencies=[Depends(rate_limit)])
async def ask(body: AskRequest) -> AskResponse:
    return AskResponse(**await run_in_threadpool(answer_question, body.question))
