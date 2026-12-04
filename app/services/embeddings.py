"""Turns text into embedding vectors (lists of floats).

Default: sentence-transformers `all-MiniLM-L6-v2` (local, free, 384 dimensions).
The same model MUST embed both document chunks and user queries, otherwise the
vectors live in different spaces and similarity scores are meaningless.

`EMBEDDING_BACKEND=hash` is a tiny deterministic stand-in used only by the
automated tests, so they run fast and offline without downloading a model.
"""
import hashlib
import logging
import math
import re
from functools import lru_cache

from app.config import get_settings
from app.core.exceptions import AppError

logger = logging.getLogger(__name__)

DIM = 384
_STOP = {
    "the", "and", "for", "are", "was", "with", "that", "this", "from", "have", "has",
    "what", "when", "how", "does", "can", "you", "your", "our", "any", "per", "not",
    "all", "will", "may", "must", "should", "into", "than", "then", "who", "which",
}


class HashEmbedder:
    """Bag-of-words hashing into 384 dims, L2-normalised. TEST ONLY."""

    def encode(self, texts: list[str]) -> list[list[float]]:
        out = []
        for text in texts:
            vec = [0.0] * DIM
            for tok in re.findall(r"[a-z0-9]+", text.lower()):
                if len(tok) <= 2 or tok in _STOP:
                    continue
                h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
                vec[h % DIM] += 1.0
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            out.append([v / norm for v in vec])
        return out


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str):
        # Imported here so the app and tests start fast without torch.
        from sentence_transformers import SentenceTransformer

        logger.info("Loading embedding model '%s' (first run downloads ~90 MB)...", model_name)
        self.model = SentenceTransformer(model_name)
        logger.info("Embedding model ready.")

    def encode(self, texts: list[str]) -> list[list[float]]:
        vecs = self.model.encode(
            texts, normalize_embeddings=True, batch_size=32, show_progress_bar=False
        )
        return vecs.tolist()


@lru_cache
def get_embedder():
    s = get_settings()
    if s.embedding_backend == "hash":
        return HashEmbedder()
    try:
        return SentenceTransformerEmbedder(s.embedding_model)
    except Exception as exc:
        logger.exception("Could not load embedding model")
        raise AppError(
            "Embedding model could not be loaded. Check your internet connection for the "
            "first-time download and that sentence-transformers is installed.",
            "embedding_unavailable",
            503,
        ) from exc


def embed_texts(texts: list[str]) -> list[list[float]]:
    return get_embedder().encode(texts)


def embed_query(query: str) -> list[float]:
    return get_embedder().encode([query])[0]
