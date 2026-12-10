"""Error handling: callers get clear OpenAI-format errors, and optional steps degrade instead of failing."""
import asyncio
import json

import httpx
import pytest
from fastapi.testclient import TestClient

from promptprune import server
from promptprune.config import Settings
from promptprune.engine import Engine, Options
from promptprune.errors import GatewayError


def make_engine(tmp_path, handler, **over):
    s = Settings()
    s.upstream, s.upstream_base_url, s.upstream_api_key = "openai", "https://generativelanguage.googleapis.com/v1beta/openai", "k"
    s.small_model, s.large_model, s.embed_model = "gemini-2.5-flash-lite", "gemini-2.5-flash", "gemini-embedding-001"
    s.cache_backend, s.carbon_source, s.data_dir = "memory", "static", tmp_path
    for k, v in over.items():
        setattr(s, k, v)
    e = Engine(s)
    e.provider.client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return e


def chat_ok(text, model="m"):
    return httpx.Response(200, json={"choices": [{"message": {"content": text}}], "model": model,
                                     "usage": {"prompt_tokens": 10, "completion_tokens": 5}})


@pytest.fixture
def client(tmp_path, monkeypatch):
    def use(handler, **over):
        eng = make_engine(tmp_path, handler, **over)
        eng.s.access_key = over.get("access_key", "")
        monkeypatch.setattr(server, "engine", eng)
        monkeypatch.setattr(server, "settings", eng.s)
        return TestClient(server.app, raise_server_exceptions=False)
    return use


Q = {"model": "auto", "messages": [{"role": "user", "content": "What is the capital of Peru?"}]}


def err(r):
    e = r.json()["error"]
    assert set(e) == {"message", "type", "code"}
    return e


def test_bad_bodies_get_400_with_reason(client):
    c = client(lambda r: chat_ok("x"))
    assert err(c.post("/v1/chat/completions", content=b"{nope"))["code"] == "invalid_json"
    assert err(c.post("/v1/chat/completions", content=b""))["code"] == "empty_body"
    assert "non-empty list" in err(c.post("/v1/chat/completions", json={"model": "auto"}))["message"]
    e = err(c.post("/v1/chat/completions", json={"messages": [{"role": "robot", "content": "hi"}]}))
    assert "messages[0]" in e["message"]
    assert "temperature" in err(c.post("/v1/chat/completions", json={**Q, "temperature": 9}))["message"]
    assert "x-deadline-hours" in err(c.post("/v1/chat/completions", json=Q, headers={"x-deadline-hours": "soon"}))["message"]


def test_access_key_messages(client):
    c = client(lambda r: chat_ok("x"), access_key="secret")
    r = c.post("/v1/chat/completions", json=Q)
    assert r.status_code == 401 and "needs an access key" in err(r)["message"]
    r = c.post("/v1/chat/completions", json=Q, headers={"authorization": "Bearer wrong"})
    assert r.status_code == 401 and "wrong" in err(r)["message"]


def test_missing_provider_key_is_503_and_named(client):
    c = client(lambda r: chat_ok("x"), upstream_api_key="")
    r = c.post("/v1/chat/completions", json=Q)
    assert r.status_code == 503 and "GEMINI_API_KEY" in err(r)["message"]
    assert c.get("/api/info").json()["provider_ready"] is False


def test_rejected_key_is_reported_not_retried(client):
    calls = []

    def h(req):
        calls.append(req.url.path)
        return httpx.Response(400, json=[{"error": {"code": 400, "message": "API key not valid. Please pass a valid API key.",
                                                   "status": "INVALID_ARGUMENT"}}])
    r = client(h).post("/v1/chat/completions", json=Q)
    e = err(r)
    assert r.status_code == 502 and e["code"] == "upstream_auth" and "API key not valid" in e["message"]
    assert not any(p.endswith("/chat/completions") for p in calls)  # stopped at the embedding call


def test_rate_limit_passes_through_with_retry_after(client):
    r = client(lambda req: httpx.Response(429, headers={"retry-after": "30"}, json={"error": {"message": "quota"}})) \
        .post("/v1/chat/completions", json=Q, headers={"x-prune-cache": "off"})
    assert r.status_code == 429 and r.headers["retry-after"] == "30" and err(r)["type"] == "rate_limit_error"


def test_timeout_is_504(client):
    def h(req):
        raise httpx.ReadTimeout("slow", request=req)
    r = client(h).post("/v1/chat/completions", json=Q)
    assert r.status_code == 504 and err(r)["code"] == "upstream_timeout"


def test_unknown_model_is_named(client):
    r = client(lambda req: httpx.Response(404, json={"error": {"message": "not found"}})) \
        .post("/v1/chat/completions", json={**Q, "model": "gemini-9"}, headers={"x-prune-cache": "off"})
    assert r.status_code == 502 and "'gemini-9'" in err(r)["message"]


def test_embedding_failure_skips_cache(client):
    def h(req):
        if req.url.path.endswith("/embeddings"):
            return httpx.Response(500, text="boom")
        return chat_ok("Lima is the capital of Peru.", json.loads(req.content)["model"])
    r = client(h).post("/v1/chat/completions", json=Q)
    assert r.status_code == 200
    assert r.json()["promptprune"]["cache_skipped"] == "upstream_unavailable"


def test_small_model_failure_escalates(client):
    def h(req):
        if req.url.path.endswith("/embeddings"):
            return httpx.Response(200, json={"data": [{"embedding": [1.0, 0.0]}], "usage": {"prompt_tokens": 3}})
        model = json.loads(req.content)["model"]
        if model == "gemini-2.5-flash-lite":
            return httpx.Response(503, json={"error": {"message": "overloaded"}})
        return chat_ok("Lima.", model)
    r = client(h).post("/v1/chat/completions", json=Q)
    p = r.json()["promptprune"]
    assert r.status_code == 200 and p["route"] == "escalated" and "small model unavailable" in p["check_reason"]


def test_unknown_route_and_job_ids(client):
    c = client(lambda r: chat_ok("x"))
    assert err(c.get("/v1/nope"))["code"] == "not_found"
    assert err(c.get("/v1/jobs/job.abc.def"))["code"] == "job_not_found"
    assert err(c.get("/v1/jobs/job.%%%.x"))["code"] == "job_not_found"


def test_internal_errors_hide_details(client, monkeypatch):
    c = client(lambda r: chat_ok("x"))

    async def boom(*a, **k):
        raise RuntimeError("secret stack detail")
    monkeypatch.setattr(server.engine, "complete", boom)
    r = c.post("/v1/chat/completions", json=Q)
    assert r.status_code == 500 and "secret" not in r.text and err(r)["code"] == "internal_error"


def test_signed_job_failure_is_retryable(tmp_path):
    e = make_engine(tmp_path, lambda r: httpx.Response(503, json={}), serverless=True)
    job = asyncio.run(e._defer(Q, Options(cache=False), 200.0))
    # pretend the slot has arrived
    body = json.loads(__import__("base64").urlsafe_b64decode(job["id"].split(".")[1] + "=="))
    body["run_at"] = "2000-01-01T00:00:00+00:00"
    res = asyncio.run(e.poll_signed_job(e._sign(body)))
    assert res["status"] == "error" and res["retryable"] is True and res["error"]["message"]


def test_gateway_error_shape():
    g = GatewayError(429, "slow down", "rate_limit_error", "x", "5")
    assert g.body() == {"error": {"message": "slow down", "type": "rate_limit_error", "code": "x"}}
