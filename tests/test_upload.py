import io
from pathlib import Path

from fastapi.testclient import TestClient
from reportlab.pdfgen import canvas

from app.main import app

client = TestClient(app)
SAMPLES = Path(__file__).resolve().parent.parent / "samples"


def _up(name, data, ctype="application/octet-stream"):
    return client.post("/upload-doc", files={"file": (name, data, ctype)})


def _blank_pdf() -> bytes:
    buf = io.BytesIO()
    c = canvas.Canvas(buf)
    c.showPage()  # a page with no text, like a scanned PDF
    c.save()
    return buf.getvalue()


def test_upload_txt_ok():
    r = _up("remote_work_policy.txt", (SAMPLES / "remote_work_policy.txt").read_bytes())
    assert r.status_code == 200
    body = r.json()
    assert body["file_type"] == "txt"
    assert body["chunk_count"] >= 2
    assert body["chunk_size"] == 800 and body["chunk_overlap"] == 150


def test_upload_pdf_ok():
    r = _up("leave_policy.pdf", (SAMPLES / "leave_policy.pdf").read_bytes(), "application/pdf")
    assert r.status_code == 200
    body = r.json()
    assert body["file_type"] == "pdf"
    assert body["pages"] >= 1 and body["chunk_count"] >= 1
    assert "Leave" in body["first_chunk_preview"]


def test_three_documents_listed():
    for n in ("leave_policy.pdf", "it_security_guidelines.pdf", "remote_work_policy.txt"):
        assert _up(n, (SAMPLES / n).read_bytes()).status_code == 200
    r = client.get("/documents")
    assert r.status_code == 200
    assert len(r.json()) >= 3


def test_reupload_same_file_does_not_duplicate():
    data = (SAMPLES / "remote_work_policy.txt").read_bytes()
    a, b = _up("a.txt", data).json(), _up("b.txt", data).json()
    assert a["doc_id"] == b["doc_id"]


def test_unsupported_type_rejected():
    r = _up("notes.docx", b"hello")
    assert r.status_code == 415
    assert r.json()["error"]["code"] == "unsupported_file_type"


def test_empty_file_rejected():
    r = _up("empty.txt", b"   \n ")
    assert r.status_code == 400
    assert r.json()["error"]["code"] == "empty_file"


def test_fake_pdf_rejected():
    r = _up("fake.pdf", b"this is not a pdf")
    assert r.status_code == 422
    assert r.json()["error"]["code"] == "invalid_pdf"


def test_corrupted_pdf_rejected():
    r = _up("bad.pdf", b"%PDF-1.4 garbage garbage")
    assert r.status_code == 422
    assert r.json()["error"]["code"] == "invalid_pdf"


def test_scanned_style_pdf_rejected():
    r = _up("scan.pdf", _blank_pdf())
    assert r.status_code == 422
    assert r.json()["error"]["code"] == "no_text_extracted"


def test_missing_file_gives_validation_error():
    r = client.post("/upload-doc")
    assert r.status_code == 422
    assert r.json()["error"]["code"] == "validation_error"


def test_path_traversal_filename_is_neutralised():
    r = _up("../../evil.txt", b"Some harmless text for the knowledge base.")
    assert r.status_code == 200
    assert r.json()["filename"] == "evil.txt"
