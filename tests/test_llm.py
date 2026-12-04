"""Provider tests use httpx.MockTransport: no real network, no API keys."""
import httpx
import pytest

from app.config import get_settings
from app.core.exceptions import AppError
from app.services import llm


def _mock(monkeypatch, handler):
    monkeypatch.setattr(llm, "_make_client", lambda: httpx.Client(transport=httpx.MockTransport(handler)))


@pytest.fixture
def keys(monkeypatch):
    s = get_settings()
    monkeypatch.setattr(s, "gemini_api_key", "test-gemini-key")
    monkeypatch.setattr(s, "anthropic_api_key", "test-anthropic-key")
    return s


def test_gemini_request_shape_and_parsing(monkeypatch, keys):
    seen = {}

    def handler(req: httpx.Request):
        seen["url"], seen["key"], seen["body"] = str(req.url), req.headers.get("x-goog-api-key"), req.read()
        return httpx.Response(200, json={
            "candidates": [{"content": {"parts": [{"text": "Hello "}, {"text": "world"}]}}],
            "usageMetadata": {"promptTokenCount": 12, "candidatesTokenCount": 3},
        })

    _mock(monkeypatch, handler)
    r = llm.GeminiProvider().generate("SYS", "USER")
    assert (r.text, r.input_tokens, r.output_tokens) == ("Hello world", 12, 3)
    assert ":generateContent" in seen["url"] and keys.resolved_model in seen["url"]
    assert seen["key"] == "test-gemini-key"
    assert b"systemInstruction" in seen["body"] and b"SYS" in seen["body"] and b"USER" in seen["body"]
    assert "test-gemini-key" not in seen["url"]  # key travels in a header, not the URL


def test_anthropic_request_shape_and_parsing(monkeypatch, keys):
    seen = {}

    def handler(req: httpx.Request):
        seen["headers"], seen["body"] = req.headers, req.read()
        return httpx.Response(200, json={"content": [{"type": "text", "text": "Hi"}],
                                         "usage": {"input_tokens": 7, "output_tokens": 2}})

    _mock(monkeypatch, handler)
    r = llm.AnthropicProvider().generate("SYS", "USER")
    assert (r.text, r.input_tokens, r.output_tokens) == ("Hi", 7, 2)
    assert seen["headers"]["x-api-key"] == "test-anthropic-key"
    assert seen["headers"]["anthropic-version"] == "2023-06-01"
    assert b'"system"' in seen["body"]


@pytest.mark.parametrize("status,code,http", [
    (401, "llm_auth_error", 502), (403, "llm_auth_error", 502),
    (404, "llm_model_not_found", 502), (429, "llm_rate_limited", 429), (500, "llm_upstream_error", 502),
])
def test_http_errors_become_clean_app_errors(monkeypatch, keys, status, code, http):
    _mock(monkeypatch, lambda req: httpx.Response(status, json={"error": "secret upstream detail"}))
    with pytest.raises(AppError) as e:
        llm.GeminiProvider().generate("s", "u")
    assert e.value.code == code and e.value.status_code == http
    assert "secret upstream detail" not in e.value.message


def test_timeout_and_network_errors(monkeypatch, keys):
    def boom_timeout(req): raise httpx.ReadTimeout("slow")
    def boom_net(req): raise httpx.ConnectError("down")
    _mock(monkeypatch, boom_timeout)
    with pytest.raises(AppError) as e:
        llm.GeminiProvider().generate("s", "u")
    assert e.value.code == "llm_timeout"
    _mock(monkeypatch, boom_net)
    with pytest.raises(AppError) as e:
        llm.GeminiProvider().generate("s", "u")
    assert e.value.code == "llm_unreachable"


def test_missing_key_is_reported(monkeypatch):
    monkeypatch.setattr(get_settings(), "gemini_api_key", "")
    with pytest.raises(AppError) as e:
        llm.GeminiProvider().generate("s", "u")
    assert e.value.code == "llm_not_configured"


def test_empty_gemini_response_is_an_error(monkeypatch, keys):
    _mock(monkeypatch, lambda req: httpx.Response(200, json={"promptFeedback": {"blockReason": "SAFETY"}}))
    with pytest.raises(AppError) as e:
        llm.GeminiProvider().generate("s", "u")
    assert e.value.code == "llm_empty_response"


def test_unknown_provider_rejected(monkeypatch):
    monkeypatch.setattr(get_settings(), "llm_provider", "nonsense")
    with pytest.raises(AppError):
        llm.get_llm()
