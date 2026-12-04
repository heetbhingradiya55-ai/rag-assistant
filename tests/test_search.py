from pathlib import Path

from fastapi.testclient import TestClient

from app.main import app
from app.services import vector_store
from app.services.embeddings import embed_query, embed_texts

client = TestClient(app)
SAMPLES = Path(__file__).resolve().parent.parent / "samples"
FILES = ["leave_policy.pdf", "it_security_guidelines.pdf", "remote_work_policy.txt"]


def setup_module():
    for n in FILES:
        r = client.post("/upload-doc", files={"file": (n, (SAMPLES / n).read_bytes())})
        assert r.status_code == 200


def test_upload_reports_indexed_chunks():
    r = client.post("/upload-doc", files={"file": ("leave_policy.pdf", (SAMPLES / "leave_policy.pdf").read_bytes())})
    body = r.json()
    assert body["indexed_chunks"] == body["chunk_count"] >= 1


def test_embeddings_have_expected_shape_and_are_normalised():
    v = embed_texts(["annual leave days", "password rules"])
    assert len(v) == 2 and len(v[0]) == 384
    assert abs(sum(x * x for x in v[0]) - 1.0) < 1e-6


def test_reupload_does_not_duplicate_vectors():
    data = (SAMPLES / "remote_work_policy.txt").read_bytes()
    client.post("/upload-doc", files={"file": ("remote_work_policy.txt", data)})
    before = vector_store.count()
    client.post("/upload-doc", files={"file": ("remote_work_policy.txt", data)})
    assert vector_store.count() == before


def _top(query):
    r = client.post("/search", json={"query": query})
    assert r.status_code == 200
    return r.json()


def test_leave_question_finds_leave_policy():
    top = _top("How many days of annual leave do employees get?")["results"][0]
    assert top["filename"] == "leave_policy.pdf" and top["relevant"]
    assert "24 days" in top["text"] or "annual leave" in top["text"].lower()


def test_password_question_finds_security_doc():
    assert _top("How long must passwords be?")["results"][0]["filename"] == "it_security_guidelines.pdf"


def test_remote_question_finds_remote_policy():
    assert _top("Can I work from abroad and for how long?")["results"][0]["filename"] == "remote_work_policy.txt"


def test_results_sorted_best_first_with_page_info():
    res = _top("parental leave weeks")["results"]
    scores = [h["score"] for h in res]
    assert scores == sorted(scores, reverse=True)
    assert res[0]["page"] in (1, None)


def test_unrelated_question_has_no_relevant_context():
    body = _top("Explain quantum entanglement in black holes")
    assert body["has_relevant_context"] is False


def test_top_k_respected():
    r = client.post("/search", json={"query": "leave policy", "top_k": 2})
    assert len(r.json()["results"]) == 2


def test_empty_query_rejected():
    for q in ("", "   "):
        r = client.post("/search", json={"query": q})
        assert r.status_code == 422
        assert r.json()["error"]["code"] == "validation_error"


def test_bad_top_k_and_long_query_rejected():
    assert client.post("/search", json={"query": "x", "top_k": 0}).status_code == 422
    assert client.post("/search", json={"query": "x" * 1001}).status_code == 422
    assert client.post("/search", json={}).status_code == 422
