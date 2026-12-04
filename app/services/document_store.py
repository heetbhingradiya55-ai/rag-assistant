"""Saves raw uploads and processed chunks to disk (Day 3 reads these to embed)."""
import json
from pathlib import Path

from app.config import get_settings


def _dirs() -> tuple[Path, Path]:
    s = get_settings()
    s.uploads_path.mkdir(parents=True, exist_ok=True)
    s.processed_path.mkdir(parents=True, exist_ok=True)
    return s.uploads_path, s.processed_path


def save_upload(doc_id: str, ext: str, data: bytes) -> None:
    uploads, _ = _dirs()
    # stored under a generated name, never the user-supplied filename
    (uploads / f"{doc_id}{ext}").write_bytes(data)


def save_processed(doc: dict) -> None:
    _, processed = _dirs()
    (processed / f"{doc['doc_id']}.json").write_text(
        json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def load_processed(doc_id: str) -> dict | None:
    _, processed = _dirs()
    f = processed / f"{doc_id}.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None


def list_documents() -> list[dict]:
    _, processed = _dirs()
    docs = []
    for f in sorted(processed.glob("*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        docs.append({k: d[k] for k in ("doc_id", "filename", "file_type", "pages", "chunk_count")})
    return docs
