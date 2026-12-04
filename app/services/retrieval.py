"""Query -> embedding -> similarity search -> top-k chunks (the 'R' in RAG).

Day 4 calls `retrieve()` and only passes chunks marked relevant to the LLM.
"""
from app.config import get_settings
from app.services import vector_store
from app.services.embeddings import embed_query


def retrieve(query: str, top_k: int | None = None) -> list[dict]:
    s = get_settings()
    k = top_k or s.top_k
    hits = vector_store.search(embed_query(query), k)
    for h in hits:
        h["relevant"] = h["score"] >= s.similarity_threshold
    return hits
