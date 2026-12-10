"""Upstream model providers: Ollama (native API) or any OpenAI-compatible endpoint."""
from __future__ import annotations

import time
from dataclasses import dataclass

import httpx

from .config import Settings
from .errors import GatewayError, from_upstream


@dataclass
class ChatResult:
    content: str
    model: str
    tokens_in: int
    tokens_out: int
    latency_s: float
    compute_s: float  # model-reported compute time (Ollama: prompt eval + eval); else wall time

    @property
    def tokens(self) -> int:
        return self.tokens_in + self.tokens_out


class Provider:
    def __init__(self, s: Settings):
        self.s = s
        self.client = httpx.AsyncClient(timeout=httpx.Timeout(25.0 if s.serverless else 300.0,
                                                              connect=10.0))

    @property
    def name(self) -> str:
        if "generativelanguage.googleapis.com" in self.s.upstream_base_url:
            return "Gemini"
        return "Ollama" if self.s.upstream == "ollama" else self.s.upstream_base_url.split("//")[-1].split("/")[0]

    def ready(self) -> None:
        """Fail fast with a clear message when the server is not configured to reach a provider."""
        if self.s.upstream != "ollama" and not self.s.upstream_api_key:
            raise GatewayError(503, "This PromptPrune server has no model provider key configured. "
                                    "The operator must set GEMINI_API_KEY (or PRUNE_UPSTREAM_API_KEY).",
                               "server_error", "provider_key_missing")

    async def chat(self, model: str, messages: list[dict], **kw) -> ChatResult:
        self.ready()
        try:
            return await self._chat(model, messages, **kw)
        except GatewayError:
            raise
        except Exception as e:  # noqa: BLE001 - translated or re-raised by from_upstream
            raise from_upstream(e, model, self.name) from e

    async def embed(self, text: str) -> tuple[list[float], int]:
        """Returns (vector, input tokens)."""
        self.ready()
        try:
            return await self._embed(text)
        except GatewayError:
            raise
        except Exception as e:  # noqa: BLE001
            raise from_upstream(e, self.s.embed_model, self.name) from e

    async def _chat(self, model: str, messages: list[dict], *, temperature: float = 0.0,
                   max_tokens: int | None = None, json_mode: bool = False, seed: int | None = None) -> ChatResult:
        t0 = time.perf_counter()
        if self.s.upstream == "ollama":
            opts: dict = {"temperature": temperature}
            if max_tokens:
                opts["num_predict"] = max_tokens
            if seed is not None:
                opts["seed"] = seed
            body = {"model": model, "messages": messages, "stream": False, "think": False, "options": opts}
            if json_mode:
                body["format"] = "json"
            r = await self.client.post(f"{self.s.upstream_base_url}/api/chat", json=body)
            r.raise_for_status()
            d = r.json()
            lat = time.perf_counter() - t0
            comp = (d.get("prompt_eval_duration", 0) + d.get("eval_duration", 0)) / 1e9
            return ChatResult(d["message"]["content"], model, d.get("prompt_eval_count", 0),
                              d.get("eval_count", 0), lat, comp or lat)
        body = {"model": model, "messages": messages, "temperature": temperature}
        if self.s.reasoning_effort:
            body["reasoning_effort"] = self.s.reasoning_effort
        if max_tokens:
            body["max_tokens"] = max_tokens
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        if seed is not None:
            body["seed"] = seed
        r = await self.client.post(f"{self.s.upstream_base_url.rstrip('/')}/chat/completions", json=body,
                                   headers={"Authorization": f"Bearer {self.s.upstream_api_key}"})
        r.raise_for_status()
        d = r.json()
        lat = time.perf_counter() - t0
        u = d.get("usage", {})
        return ChatResult(d["choices"][0]["message"]["content"] or "", model,
                          u.get("prompt_tokens", 0), u.get("completion_tokens", 0), lat, lat)

    async def _embed(self, text: str) -> tuple[list[float], int]:
        if self.s.upstream == "ollama":
            r = await self.client.post(f"{self.s.upstream_base_url}/api/embed",
                                       json={"model": self.s.embed_model, "input": "search_query: " + text})
            r.raise_for_status()
            d = r.json()
            return d["embeddings"][0], d.get("prompt_eval_count", len(text) // 4)
        r = await self.client.post(f"{self.s.upstream_base_url.rstrip('/')}/embeddings",
                                   json={"model": self.s.embed_model, "input": text},
                                   headers={"Authorization": f"Bearer {self.s.upstream_api_key}"})
        r.raise_for_status()
        d = r.json()
        return d["data"][0]["embedding"], d.get("usage", {}).get("prompt_tokens", len(text) // 4)
