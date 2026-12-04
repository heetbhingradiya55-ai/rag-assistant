"""LLM providers behind one small interface: generate(system, user) -> LLMResult.

Gemini (free tier) is the default; Anthropic (Claude) is optional. Both are called
over plain HTTPS with httpx, so there is no heavy SDK to install.
Upstream failures become clean AppErrors; the API key is never logged or returned.
"""
import logging
from dataclasses import dataclass

import httpx

from app.config import get_settings
from app.core.exceptions import AppError

logger = logging.getLogger(__name__)


@dataclass
class LLMResult:
    text: str
    input_tokens: int = 0
    output_tokens: int = 0


def _make_client() -> httpx.Client:
    return httpx.Client(timeout=get_settings().llm_timeout_seconds)


def _post(url: str, headers: dict, body: dict, provider: str) -> dict:
    try:
        with _make_client() as client:
            resp = client.post(url, headers=headers, json=body)
    except httpx.TimeoutException:
        raise AppError(f"{provider} took too long to respond. Please try again.", "llm_timeout", 504)
    except httpx.HTTPError:
        raise AppError(f"Could not reach {provider}. Check your internet connection.", "llm_unreachable", 503)

    if resp.status_code == 200:
        return resp.json()

    logger.warning("%s returned HTTP %s", provider, resp.status_code)
    if resp.status_code in (401, 403):
        raise AppError(f"{provider} rejected the API key. Check it in your .env file.", "llm_auth_error", 502)
    if resp.status_code == 404:
        raise AppError(f"{provider} model not found. Check LLM_MODEL in your .env file.", "llm_model_not_found", 502)
    if resp.status_code == 429:
        raise AppError(f"{provider} rate limit or free quota reached. Wait a bit and try again.", "llm_rate_limited", 429)
    raise AppError(f"{provider} returned an error (HTTP {resp.status_code}).", "llm_upstream_error", 502)


class GeminiProvider:
    name = "Gemini"

    def generate(self, system: str, user: str) -> LLMResult:
        s = get_settings()
        if not s.gemini_api_key:
            raise AppError("GEMINI_API_KEY is not set. Add it to your .env file.", "llm_not_configured", 503)
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{s.resolved_model}:generateContent"
        body = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            "generationConfig": {"maxOutputTokens": s.llm_max_output_tokens},
        }
        data = _post(url, {"x-goog-api-key": s.gemini_api_key}, body, self.name)
        cands = data.get("candidates") or []
        parts = (cands[0].get("content") or {}).get("parts", []) if cands else []
        text = "".join(p.get("text", "") for p in parts).strip()
        if not text:
            raise AppError("The model returned no answer (it may have been blocked).", "llm_empty_response", 502)
        u = data.get("usageMetadata", {})
        return LLMResult(text, u.get("promptTokenCount", 0), u.get("candidatesTokenCount", 0))


class AnthropicProvider:
    name = "Anthropic"

    def generate(self, system: str, user: str) -> LLMResult:
        s = get_settings()
        if not s.anthropic_api_key:
            raise AppError("ANTHROPIC_API_KEY is not set. Add it to your .env file.", "llm_not_configured", 503)
        headers = {
            "x-api-key": s.anthropic_api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }
        body = {
            "model": s.resolved_model,
            "max_tokens": s.llm_max_output_tokens,
            "system": system,
            "messages": [{"role": "user", "content": user}],
        }
        data = _post("https://api.anthropic.com/v1/messages", headers, body, self.name)
        text = "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text").strip()
        if not text:
            raise AppError("The model returned no answer.", "llm_empty_response", 502)
        u = data.get("usage", {})
        return LLMResult(text, u.get("input_tokens", 0), u.get("output_tokens", 0))


class FakeProvider:
    """TEST ONLY: records what it was sent and returns a canned answer."""

    name = "Fake"
    calls = 0
    last_system = ""
    last_user = ""
    reply = "Fake answer from the provided context."

    def generate(self, system: str, user: str) -> LLMResult:
        FakeProvider.calls += 1
        FakeProvider.last_system, FakeProvider.last_user = system, user
        return LLMResult(FakeProvider.reply, 100, 10)


def get_llm():
    provider = get_settings().llm_provider.lower()
    if provider == "gemini":
        return GeminiProvider()
    if provider == "anthropic":
        return AnthropicProvider()
    if provider == "fake":
        return FakeProvider()
    raise AppError(f"Unknown LLM_PROVIDER '{provider}'. Use 'gemini' or 'anthropic'.", "llm_not_configured", 503)


def generate(system: str, user: str) -> LLMResult:
    return get_llm().generate(system, user)
