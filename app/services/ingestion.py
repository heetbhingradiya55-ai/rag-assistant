"""Text extraction from uploaded PDF / TXT files."""
import io
import logging

from pypdf import PdfReader

from app.core.exceptions import AppError

logger = logging.getLogger(__name__)

ALLOWED_EXTENSIONS = {".pdf", ".txt"}


def extract_pages(data: bytes, ext: str) -> list[tuple[int | None, str]]:
    """Return [(page_number, text), ...]. TXT files use page None."""
    if ext == ".pdf":
        return _extract_pdf(data)
    return [(None, _decode_text(data))]


def _decode_text(data: bytes) -> str:
    for enc in ("utf-8-sig", "utf-16", "latin-1"):
        try:
            return data.decode(enc)
        except UnicodeError:
            continue
    return data.decode("utf-8", errors="ignore")


def _extract_pdf(data: bytes) -> list[tuple[int | None, str]]:
    if not data.lstrip()[:5] == b"%PDF-":
        raise AppError("File is not a valid PDF.", "invalid_pdf", 422)
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted and not reader.decrypt(""):
            raise AppError("PDF is password-protected.", "encrypted_pdf", 422)
        pages = []
        for i, page in enumerate(reader.pages, start=1):
            try:
                pages.append((i, page.extract_text() or ""))
            except Exception:  # one bad page should not kill the whole upload
                logger.warning("Could not extract text from page %d", i)
                pages.append((i, ""))
        return pages
    except AppError:
        raise
    except Exception as exc:
        logger.warning("PDF parse failed: %s", exc)
        raise AppError("PDF is corrupted or could not be read.", "invalid_pdf", 422)
