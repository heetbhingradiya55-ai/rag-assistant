"""ChromaDB wrapper: store chunk embeddings and run similarity search.

The collection uses cosine distance. Chroma returns distance = 1 - cosine
similarity, so we convert back: similarity = 1 - distance (1.0 = identical meaning).
"""
import logging
from functools import lru_cache

import chromadb
from chromadb.config import Settings as ChromaSettings

from app.config import get_settings

logger = logging.getLogger(__name__)


@lru_cache
def _collection():
    s = get_settings()
    s.chroma_path.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(
        path=str(s.chroma_path),
        settings=ChromaSettings(anonymized_telemetry=False),
    )
    return client.get_or_create_collection(
        name=s.collection_name, metadata={"hnsw:space": "cosine"}
    )


def index_document(doc: dict, embeddings: list[list[float]]) -> int:
    """Store all chunks of a processed document. Replaces any older copy."""
    col = _collection()
    col.delete(where={"doc_id": doc["doc_id"]})  # re-upload = replace, no duplicates
    chunks = doc["chunks"]
    if not chunks:
        return 0
    col.add(
        ids=[c["chunk_id"] for c in chunks],
        embeddings=embeddings,
        documents=[c["text"] for c in chunks],
        metadatas=[
            {
                "doc_id": doc["doc_id"],
                "filename": doc["filename"],
                "page": c["page"] if c["page"] is not None else -1,  # Chroma has no None
                "chunk_index": c["index"],
            }
            for c in chunks
        ],
    )
    logger.info("Indexed %d chunks for %s", len(chunks), doc["filename"])
    return len(chunks)


def search(query_embedding: list[float], top_k: int) -> list[dict]:
    col = _collection()
    total = col.count()
    if total == 0:
        return []
    res = col.query(
        query_embeddings=[query_embedding],
        n_results=min(top_k, total),
        include=["documents", "metadatas", "distances"],
    )
    hits = []
    for text, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
        hits.append(
            {
                "text": text,
                "filename": meta["filename"],
                "doc_id": meta["doc_id"],
                "page": meta["page"] if meta["page"] != -1 else None,
                "chunk_index": meta["chunk_index"],
                "score": round(1.0 - dist, 4),
            }
        )
    return hits  # already sorted best-first by Chroma


def count() -> int:
    return _collection().count()
