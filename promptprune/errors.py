"""Errors the gateway reports to callers, in OpenAI's error shape:

    {"error": {"message": "...", "type": "...", "code": "..."}}

so OpenAI SDKs raise them with the message intact.
"""
from __future__ import annotations

import json

import httpx


class GatewayError(Exception):
    def __init__(self, status: int, message: str, type_: str = "api_error", code: str | None = None,
                 retry_after: str | None = None):
        super().__init__(message)
        self.status, self.message, self.type, self.code, self.retry_after = status, message, type_, code, retry_after

    def body(self) -> dict:
        return {"error": {"message": self.message, "type": self.type, "code": self.code}}


def bad_request(message: str, code: str = "invalid_request") -> GatewayError:
    return GatewayError(400, message, "invalid_request_error", code)


def _upstream_message(r: httpx.Response) -> str:
    """Best-effort extraction of the provider's own error text (Gemini/OpenAI/Ollama shapes)."""
    try:
        d = r.json()
    except (json.JSONDecodeError, ValueError):
        return r.text[:200].strip()
    if isinstance(d, list) and d:
        d = d[0]
    if isinstance(d, dict):
        e = d.get("error", d)
        if isinstance(e, dict):
            return str(e.get("message") or e.get("status") or "")[:300]
        return str(e)[:300]
    return ""


def from_upstream(exc: Exception, model: str, provider: str) -> GatewayError:
    """Translate an httpx failure talking to the model provider into a caller-facing error."""
    if isinstance(exc, httpx.TimeoutException):
        return GatewayError(504, f"The model provider ({provider}) did not answer in time for model '{model}'. "
                                 "Try again, or lower max_tokens.", "upstream_error", "upstream_timeout")
    if isinstance(exc, httpx.HTTPStatusError):
        r = exc.response
        code = r.status_code
        said = _upstream_message(r)
        said_s = f" Provider said: {said}" if said else ""
        if code in (401, 403) or (code == 400 and "api key" in said.lower()):
            return GatewayError(502, f"The model provider ({provider}) rejected the server's API key. "
                                     "Check GEMINI_API_KEY (or PRUNE_UPSTREAM_API_KEY) on the server." + said_s,
                                "upstream_error", "upstream_auth")
        if code == 404:
            return GatewayError(502, f"The model provider ({provider}) has no model named '{model}'. "
                                     "Check PRUNE_SMALL_MODEL / PRUNE_LARGE_MODEL / PRUNE_EMBED_MODEL." + said_s,
                                "upstream_error", "model_not_found")
        if code == 429:
            return GatewayError(429, f"The model provider ({provider}) is rate-limiting or out of quota. "
                                     "Wait and retry." + said_s,
                                "rate_limit_error", "upstream_rate_limited", r.headers.get("retry-after"))
        if code == 400:
            return GatewayError(400, f"The model provider ({provider}) refused the request for '{model}'." + said_s,
                                "invalid_request_error", "upstream_bad_request")
        return GatewayError(502, f"The model provider ({provider}) failed with HTTP {code}." + said_s,
                            "upstream_error", "upstream_unavailable")
    if isinstance(exc, httpx.HTTPError):
        return GatewayError(502, f"Could not reach the model provider ({provider}): {type(exc).__name__}. "
                                 "Check PRUNE_UPSTREAM_BASE_URL and that the provider is running.",
                            "upstream_error", "upstream_unreachable")
    if isinstance(exc, (KeyError, IndexError, TypeError, ValueError)):
        return GatewayError(502, f"The model provider ({provider}) sent a response PromptPrune could not read "
                                 f"for model '{model}'.", "upstream_error", "upstream_bad_response")
    raise exc
