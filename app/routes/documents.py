"""POST /upload-doc and GET /documents."""
import hashlib
import logging
from pathlib import Path

from fastapi import APIRouter, Depends, File, UploadFile
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel

from app.config import get_settings
from app.core.exceptions import AppError
from app.core.rate_limit import rate_limit
from app.services import document_store, vector_store
from app.services.chunking import chunk_pages
from app.services.embeddings import embed_texts
from app.services.ingestion import ALLOWED_EXTENSIONS, extract_pages

logger = logging.getLogger(__name__)
router = APIRouter(tags=["Documents"])


class UploadResponse(BaseModel):
    doc_id: str
    filename: str
    file_type: str
    size_bytes: int
    pages: int
    characters: int
    chunk_count: int
    indexed_chunks: int
    chunk_size: int
    chunk_overlap: int
    first_chunk_preview: str
    message: str


class DocumentSummary(BaseModel):
    doc_id: str
    filename: str
    file_type: str
    pages: int
    chunk_count: int


def _process(data: bytes, ext: str, filename: str, doc_id: str) -> dict:
    s = get_settings()
    pages = extract_pages(data, ext)
    total_chars = sum(len(t.strip()) for _, t in pages)
    if total_chars == 0:
        raise AppError(
            "No readable text found. The file may be empty or a scanned/image-only PDF "
            "(OCR is not supported).",
            "no_text_extracted",
            422,
        )
    chunks = chunk_pages(pages, s.chunk_size, s.chunk_overlap)
    for i, c in enumerate(chunks):
        c["chunk_id"] = f"{doc_id}-{i}"
        c["doc_id"] = doc_id
        c["filename"] = filename
    doc = {
        "doc_id": doc_id,
        "filename": filename,
        "file_type": ext.lstrip("."),
        "size_bytes": len(data),
        "pages": len(pages),
        "characters": total_chars,
        "chunk_count": len(chunks),
        "chunks": chunks,
    }
    # Day 3: embed + index first, so a failure here never leaves a half-saved document
    vectors = embed_texts([c["text"] for c in chunks])
    doc["indexed_chunks"] = vector_store.index_document(doc, vectors)
    document_store.save_upload(doc_id, ext, data)
    document_store.save_processed(doc)
    return doc


@router.post("/upload-doc", response_model=UploadResponse, dependencies=[Depends(rate_limit)])
async def upload_doc(file: UploadFile = File(...)) -> UploadResponse:
    s = get_settings()
    filename = Path(file.filename or "").name  # strip any path components
    ext = Path(filename).suffix.lower()

    if not filename:
        raise AppError("No file name provided.", "invalid_file", 400)
    if ext not in ALLOWED_EXTENSIONS:
        raise AppError(
            f"Unsupported file type '{ext or 'none'}'. Only PDF and TXT are allowed.",
            "unsupported_file_type",
            415,
        )

    max_bytes = s.max_upload_mb * 1024 * 1024
    data = await file.read(max_bytes + 1)  # read at most limit+1 bytes
    if len(data) > max_bytes:
        raise AppError(f"File exceeds the {s.max_upload_mb} MB limit.", "file_too_large", 413)
    if not data.strip():
        raise AppError("Uploaded file is empty.", "empty_file", 400)

    # Same content -> same id, so re-uploading replaces instead of duplicating.
    doc_id = hashlib.sha256(data).hexdigest()[:16]
    doc = await run_in_threadpool(_process, data, ext, filename, doc_id)
    logger.info("Ingested %s (%d pages, %d chunks)", filename, doc["pages"], doc["chunk_count"])

    return UploadResponse(
        **{k: doc[k] for k in ("doc_id", "filename", "file_type", "size_bytes", "pages", "characters", "chunk_count")},
        indexed_chunks=doc["indexed_chunks"],
        chunk_size=s.chunk_size,
        chunk_overlap=s.chunk_overlap,
        first_chunk_preview=doc["chunks"][0]["text"][:200],
        message="Document processed, chunked, embedded and indexed successfully.",
    )


@router.get("/documents", response_model=list[DocumentSummary])
def documents() -> list[DocumentSummary]:
    return [DocumentSummary(**d) for d in document_store.list_documents()]
