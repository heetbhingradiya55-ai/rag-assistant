# AI Knowledge Assistant (RAG)

Answers questions strictly from uploaded documents using Retrieval-Augmented Generation.
FastAPI + ChromaDB + sentence-transformers + Claude (Anthropic).

> Status: Day 1 complete (project setup + `GET /health`). Full README comes on Day 7.

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # Windows: copy .env.example .env
uvicorn app.main:app --reload
```

- Health check: http://127.0.0.1:8000/health
- Swagger docs: http://127.0.0.1:8000/docs

## Run tests
```bash
pytest -v
```
