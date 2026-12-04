# AI Knowledge Assistant (RAG)

Answers questions strictly from uploaded documents using Retrieval-Augmented Generation.
FastAPI + ChromaDB + sentence-transformers + Claude (Anthropic).

> Status: Day 3 complete (health, upload + embedding + indexing, semantic search). `/ask` comes on Day 4.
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
| POST | `/upload-doc` | Upload a PDF/TXT, extract text, chunk, embed and index it |
| GET | `/documents` | List processed documents |
| POST | `/search` | Semantic search over chunks (no LLM). For testing/demo of retrieval |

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

## Embedding model choice

**`all-MiniLM-L6-v2` (sentence-transformers), run locally.**
- Free, no API key, and documents never leave the machine (good for private knowledge bases).
- Small (about 90 MB, 384 dimensions) and fast on CPU, so indexing and queries need no GPU.
- Strong semantic-search quality for its size; widely used as a RAG baseline.
- The same model embeds chunks and queries. Vectors are L2-normalised, so cosine similarity is a dot product.
- Trade-off: English-focused and weaker than large hosted models on hard or multilingual queries.
  Swapping models is a one-line change (`EMBEDDING_MODEL`), but the collection must be re-indexed.

## Vector database choice

**ChromaDB (persistent, local).**
- Runs inside the app process, no server to install; data survives restarts (`data/chroma/`).
- Stores text and metadata (filename, page, chunk index) next to each vector, so retrieved chunks can be cited.
- Cosine distance, approximate nearest-neighbour search (HNSW) built in.
- Compared with FAISS: FAISS is only an index, so metadata and persistence would be extra code.
  Compared with Pinecone: Pinecone is a hosted service that needs an account and network, which is more than this scale needs.
- Trade-off: single-machine only. For many users or large corpora, move to a managed or client-server vector DB.

## Retrieval

1. Query is validated (non-empty, max 1000 characters) and embedded with the same model.
2. Chroma returns the top-k (default 4) nearest chunks with cosine similarity (1.0 = identical meaning).
3. A chunk counts as *relevant* if similarity is at least `SIMILARITY_THRESHOLD` (default 0.30).
   If no chunk is relevant, `/ask` (Day 4) will return *"Information not available in provided documents."*
   without calling the LLM at all, which is the first line of defence against made-up answers.
4. Re-uploading identical content replaces the old vectors (document id = content hash), so there are no duplicates.

The 0.30 threshold is a starting point and will be tuned on Day 5 with real questions.

## Limitations so far
- Scanned/image-only PDFs are rejected (no OCR).
- Tables and multi-column PDF layouts may extract in imperfect reading order.
- Character-based sizes are an approximation of tokens.
- The model is downloaded on first use (about 90 MB), so the first upload is slow.
- Pure vector search can miss exact keywords or codes; hybrid (keyword + vector) search is a future improvement.
