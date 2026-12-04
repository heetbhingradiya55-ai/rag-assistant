"""Recursive text chunking with overlap.

Strategy: try to split on the largest natural boundary first
(paragraph -> line -> sentence -> word -> character). Small pieces are merged
back together up to `chunk_size`, and the tail of each chunk is repeated at the
start of the next one (`overlap`) so an idea cut at a boundary is still
fully present in at least one chunk.
"""
import re

SEPARATORS = ["\n\n", "\n", ". ", " ", ""]


def clean_text(text: str) -> str:
    text = text.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _merge(pieces: list[str], sep: str, size: int, overlap: int) -> list[str]:
    chunks: list[str] = []
    cur: list[str] = []
    total = 0
    for piece in pieces:
        add = len(piece) + (len(sep) if cur else 0)
        if cur and total + add > size:
            chunks.append(sep.join(cur))
            # drop pieces from the front until only the overlap remains
            while cur and (total > overlap or total + len(piece) + len(sep) > size):
                total -= len(cur[0]) + (len(sep) if len(cur) > 1 else 0)
                cur.pop(0)
        total += len(piece) + (len(sep) if cur else 0)
        cur.append(piece)
    if cur:
        chunks.append(sep.join(cur))
    return chunks


def _split(text: str, separators: list[str], size: int, overlap: int) -> list[str]:
    if len(text) <= size:
        return [text]
    sep, rest = separators[0], separators[1:]
    if sep and sep not in text and rest:
        return _split(text, rest, size, overlap)
    splits = text.split(sep) if sep else list(text)

    out: list[str] = []
    small: list[str] = []
    for s in splits:
        if not s.strip() and sep:
            continue
        if len(s) <= size:
            small.append(s)
        else:
            if small:
                out += _merge(small, sep, size, overlap)
                small = []
            out += _split(s, rest, size, overlap) if rest else [s[:size]]
    if small:
        out += _merge(small, sep, size, overlap)
    return out


def split_text(text: str, chunk_size: int = 800, overlap: int = 150) -> list[str]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if not 0 <= overlap < chunk_size:
        raise ValueError("overlap must be >= 0 and smaller than chunk_size")
    text = clean_text(text)
    if not text:
        return []
    return [c.strip() for c in _split(text, SEPARATORS, chunk_size, overlap) if c.strip()]


def chunk_pages(
    pages: list[tuple[int | None, str]], chunk_size: int, overlap: int
) -> list[dict]:
    """Chunk each page separately so every chunk keeps its page number."""
    chunks: list[dict] = []
    for page_no, text in pages:
        for piece in split_text(text, chunk_size, overlap):
            chunks.append({"index": len(chunks), "page": page_no, "text": piece})
    return chunks
