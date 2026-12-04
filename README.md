# AI Knowledge Assistant (RAG)

Answers questions strictly from uploaded documents using Retrieval-Augmented Generation.
FastAPI + ChromaDB + sentence-transformers + Claude (Anthropic).

> Status: Day 2 complete (`GET /health`, `POST /upload-doc`, `GET /documents`).
> Full README (architecture, model and vector DB choice, limitations) is finished on Day 7.

## Quick start

```bash
python -m venv .venv
.venv\Scripts\activate           # Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env           # Mac/Linux: cp .env.example .env
uvicorn app.main:app --reload
```

- Swagger docs: http://127.0.0.1:8000/docs
- Run tests: `pytest -v`
- Sample documents for testing are in `samples/` (2 PDF + 1 TXT).

## Endpoints (so far)

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Liveness check |
| POST | `/upload-doc` | Upload a PDF/TXT, extract text, chunk it |
| GET | `/documents` | List processed documents |

`POST /upload-doc` validation: only `.pdf` / `.txt` (415 otherwise), max 10 MB (413), empty file (400),
fake/corrupted/encrypted PDF (422), scanned PDF with no text (422). Files are stored under a generated
id, never the user-supplied name (prevents path traversal). Uploading identical content twice replaces
the document instead of duplicating it.

## Chunking strategy

**Settings:** 800 characters per chunk, 150 characters overlap (configurable in `.env`).

**Method:** recursive splitting. The splitter tries the biggest natural boundary first
(paragraph, then line, then sentence, then word, then character) and merges small pieces back
up to the size limit.

**Why these choices**
- *Recursive, not fixed-size:* fixed cuts split sentences in half, which hurts retrieval.
  Splitting at paragraph and sentence boundaries keeps each chunk about one idea.
- *800 characters (about 150 words):* small enough that an embedding represents one focused topic
  and the top-k chunks fit easily in the LLM prompt, large enough to carry full context for a policy-style answer.
  Very small chunks lose context, very large ones dilute the embedding and waste tokens.
- *150 overlap (about 19%):* if an answer straddles a boundary, the end of one chunk is repeated at the
  start of the next, so the full idea exists in at least one chunk.
- *Per-page chunking for PDFs:* every chunk keeps its page number, so answers can cite sources later.
  Trade-off: a sentence that crosses a page break is split there.

**Metadata stored per chunk:** `chunk_id`, `doc_id`, `filename`, `page`, `index`, `text`
(saved to `data/processed/<doc_id>.json`; embedded into the vector DB on Day 3).

## Limitations so far
- Scanned/image-only PDFs are rejected (no OCR).
- Tables and multi-column PDF layouts may extract in imperfect reading order.
- Character-based sizes are an approximation of tokens.
