"""Runtime configuration, all overridable with environment variables."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


@dataclass
class Settings:
    # Upstream provider. "ollama" uses Ollama's native API (local, no key).
    # "openai" is any OpenAI-compatible endpoint (Groq, Gemini, OpenAI, vLLM...).
    upstream: str = field(default_factory=lambda: _env("PRUNE_UPSTREAM", "ollama"))
    upstream_base_url: str = field(default_factory=lambda: _env("PRUNE_UPSTREAM_BASE_URL", "http://127.0.0.1:11434"))
    upstream_api_key: str = field(default_factory=lambda: _env("PRUNE_UPSTREAM_API_KEY", "") or _env("GEMINI_API_KEY", ""))
    # e.g. "none" to switch off thinking on Gemini 2.5 Flash / Flash-Lite (OpenAI-compatible reasoning_effort)
    reasoning_effort: str = field(default_factory=lambda: _env("PRUNE_REASONING_EFFORT", ""))

    small_model: str = field(default_factory=lambda: _env("PRUNE_SMALL_MODEL", "llama3.2:1b"))
    large_model: str = field(default_factory=lambda: _env("PRUNE_LARGE_MODEL", "qwen3:8b"))
    embed_model: str = field(default_factory=lambda: _env("PRUNE_EMBED_MODEL", "nomic-embed-text"))

    # Semantic cache
    cache_enabled: bool = field(default_factory=lambda: _env("PRUNE_CACHE", "1") == "1")
    cache_threshold: float = field(default_factory=lambda: float(_env("PRUNE_CACHE_THRESHOLD", "0.92")))
    cache_ttl_s: int = field(default_factory=lambda: int(_env("PRUNE_CACHE_TTL_S", str(7 * 24 * 3600))))
    cache_max_temperature: float = field(default_factory=lambda: float(_env("PRUNE_CACHE_MAX_TEMP", "0.7")))
    cache_backend: str = field(default_factory=lambda: _env("PRUNE_CACHE_BACKEND", "auto"))  # auto | chroma | memory

    # Cascade
    cascade_enabled: bool = field(default_factory=lambda: _env("PRUNE_CASCADE", "1") == "1")

    # Carbon
    carbon_source: str = field(default_factory=lambda: _env("PRUNE_CARBON_SOURCE", "uk"))  # uk | electricitymaps | static
    electricitymaps_token: str = field(default_factory=lambda: _env("ELECTRICITYMAPS_TOKEN", ""))
    electricitymaps_zone: str = field(default_factory=lambda: _env("ELECTRICITYMAPS_ZONE", "IN-WE"))
    static_intensity: float = field(default_factory=lambda: float(_env("PRUNE_STATIC_INTENSITY", "250")))

    data_dir: Path = field(default_factory=lambda: Path(_env("PRUNE_DATA_DIR",
                                                             "/tmp/promptprune" if os.environ.get("VERCEL") else str(ROOT / "data"))))
    # Serverless (Vercel): no background tasks, so deferred jobs are stateless signed tokens run on poll.
    serverless: bool = field(default_factory=lambda: bool(os.environ.get("VERCEL")) or _env("PRUNE_SERVERLESS", "0") == "1")
    # If set, /v1/* and the write APIs need "Authorization: Bearer <key>" (the client's OpenAI API key).
    access_key: str = field(default_factory=lambda: _env("PRUNE_ACCESS_KEY", ""))
    job_secret: str = field(default_factory=lambda: _env("PRUNE_JOB_SECRET", "") or _env("PRUNE_ACCESS_KEY", "") or "dev-secret")

    def __post_init__(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)

    @property
    def ledger_path(self) -> Path:
        return self.data_dir / "ledger.sqlite"

    @property
    def cache_dir(self) -> Path:
        return self.data_dir / "chroma"


settings = Settings()
