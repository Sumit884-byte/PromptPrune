"""FastAPI gateway: OpenAI-compatible endpoint + dashboard API.

Run:  uvicorn promptprune.server:app --port 8787
Use:  OPENAI_BASE_URL=http://localhost:8787/v1
"""
from __future__ import annotations

import hmac
import json
import logging
from datetime import datetime, timezone

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from . import impact
from .config import ROOT, settings
from .engine import Engine, Options
from .errors import GatewayError, bad_request, from_upstream

app = FastAPI(title="PromptPrune", version="0.1.0")
engine = Engine(settings)
DASH = ROOT / "dashboard"
RESULTS = ROOT / "results"


log = logging.getLogger("promptprune")


def _err(status: int, message: str, type_: str, code: str | None, headers: dict | None = None) -> JSONResponse:
    return JSONResponse({"error": {"message": message, "type": type_, "code": code}}, status_code=status,
                        headers=headers)


@app.exception_handler(GatewayError)
async def gateway_error(request: Request, exc: GatewayError):
    if exc.status >= 500:
        log.warning("%s %s -> %s %s", request.method, request.url.path, exc.status, exc.message)
    return _err(exc.status, exc.message, exc.type, exc.code, {"Retry-After": exc.retry_after} if exc.retry_after else None)


@app.exception_handler(httpx.HTTPError)
async def upstream_error(request: Request, exc: httpx.HTTPError):
    # Anything that reached the provider outside Provider.chat/embed (e.g. carbon API is handled separately).
    return await gateway_error(request, from_upstream(exc, "?", "upstream"))


@app.exception_handler(HTTPException)
async def http_error(request: Request, exc: HTTPException):
    types = {401: "authentication_error", 404: "not_found_error", 405: "invalid_request_error"}
    return _err(exc.status_code, str(exc.detail), types.get(exc.status_code, "invalid_request_error"),
                {401: "invalid_access_key", 404: "not_found"}.get(exc.status_code), exc.headers)


@app.exception_handler(404)
async def not_found(request: Request, exc):
    return _err(404, f"No route {request.method} {request.url.path}. The OpenAI-compatible API is at "
                     "/v1/chat/completions.", "not_found_error", "not_found")


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, exc: RequestValidationError):
    first = exc.errors()[0] if exc.errors() else {}
    where = ".".join(str(x) for x in first.get("loc", []))
    return _err(400, f"Invalid parameter {where}: {first.get('msg', 'bad value')}", "invalid_request_error",
                "invalid_parameter")


@app.exception_handler(Exception)
async def internal_error(request: Request, exc: Exception):
    log.exception("unhandled error on %s %s", request.method, request.url.path)
    return _err(500, "PromptPrune hit an internal error handling this request. It has been logged; "
                     "retrying may help.", "server_error", "internal_error")


async def json_body(request: Request, required: bool = True) -> dict:
    raw = await request.body()
    if not raw:
        if required:
            raise bad_request("Request body is empty: send a JSON object.", "empty_body")
        return {}
    try:
        body = json.loads(raw)
    except (json.JSONDecodeError, UnicodeDecodeError) as e:
        raise bad_request(f"Request body is not valid JSON ({e.__class__.__name__}: "
                          f"{getattr(e, 'msg', 'decode error')}).", "invalid_json")
    if not isinstance(body, dict):
        raise bad_request("Request body must be a JSON object.", "invalid_json")
    return body


def require_key(request: Request) -> None:
    """With PRUNE_ACCESS_KEY set, callers send it as their OpenAI API key (Authorization: Bearer ...)."""
    if not settings.access_key:
        return
    auth = request.headers.get("authorization", "")
    token = auth[7:].strip() if auth.lower().startswith("bearer ") else request.headers.get("x-prune-key", "")
    if not token:
        raise HTTPException(status_code=401, detail="This PromptPrune gateway needs an access key. Send it as "
                                                    "'Authorization: Bearer <key>' (your OpenAI API key setting).",
                            headers={"WWW-Authenticate": "Bearer"})
    if not hmac.compare_digest(token.encode(), settings.access_key.encode()):
        raise HTTPException(status_code=401, detail="The PromptPrune access key is wrong.",
                            headers={"WWW-Authenticate": "Bearer"})


@app.get("/api/info")
async def info():
    return {"upstream": settings.upstream, "small_model": settings.small_model, "large_model": settings.large_model,
            "auth_required": bool(settings.access_key), "serverless": settings.serverless,
            "provider_ready": settings.upstream == "ollama" or bool(settings.upstream_api_key)}


@app.post("/v1/chat/completions")
async def chat(request: Request):
    require_key(request)
    body = await json_body(request)
    opt = Options.from_headers(request.headers)
    res = await engine.complete(body, opt)
    if res.get("object") == "promptprune.job":
        return JSONResponse(res, status_code=202)
    if body.get("stream"):
        def sse():
            chunk = {"id": res["id"], "object": "chat.completion.chunk", "created": res["created"], "model": res["model"],
                     "choices": [{"index": 0, "delta": {"role": "assistant",
                                                        "content": res["choices"][0]["message"]["content"]},
                                  "finish_reason": None}]}
            yield f"data: {json.dumps(chunk)}\n\n"
            end = {**chunk, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
            yield f"data: {json.dumps(end)}\n\n"
            yield "data: [DONE]\n\n"
        return StreamingResponse(sse(), media_type="text/event-stream")
    return res


@app.get("/v1/models")
async def models():
    ids = ["auto", settings.large_model, settings.small_model]
    return {"object": "list", "data": [{"id": i, "object": "model", "owned_by": "promptprune"} for i in ids]}


@app.get("/v1/jobs/{job_id}")
async def job(job_id: str, request: Request):
    require_key(request)
    if job_id.startswith("job."):
        res = await engine.poll_signed_job(job_id)
        if not res:
            return _err(404, "Unknown or tampered job id.", "not_found_error", "job_not_found")
        return res
    j = engine.jobs.get(job_id)
    if not j:
        msg = "No such job." + (" Jobs live in one server instance's memory and may have expired." if not
                                settings.serverless else "")
        return _err(404, msg, "not_found_error", "job_not_found")
    return {k: v for k, v in j.items() if not k.startswith("_")}


@app.get("/api/stats")
async def stats(run: str | None = None):
    return engine.ledger.stats(run)


@app.get("/api/recent")
async def recent(limit: int = 30, run: str | None = None):
    limit = max(1, min(limit, 500))
    return engine.ledger.recent(limit, run)


@app.get("/api/carbon")
async def carbon():
    slots = await engine.carbon.forecast()
    now = datetime.now(timezone.utc)
    return {"source": engine.carbon.source, "region": engine.carbon.region, "now": await engine.carbon.now(),
            "slots": [{"from": s.start.isoformat(), "to": s.end.isoformat(), "intensity": s.intensity}
                      for s in slots if s.end > now]}


@app.get("/api/factors")
async def factors():
    return {"ref_tokens": impact.REF_TOKENS, "energy_wh_per_ref": impact.ENERGY_WH_PER_REF,
            "water_ml_per_wh": impact.WATER_ML_PER_WH, "sources": impact.SOURCES, "formulas": impact.FORMULAS,
            "models": {"small": settings.small_model, "large": settings.large_model, "embed": settings.embed_model}}


@app.get("/api/bench")
async def bench():
    p = RESULTS / "bench_summary.json"
    return json.loads(p.read_text()) if p.exists() else {}


@app.get("/api/jobs")
async def jobs():
    return [{k: v for k, v in j.items() if k not in ("result",) and not k.startswith("_")} for j in engine.jobs.values()]


@app.post("/api/config")
async def config(request: Request):
    require_key(request)
    body = await json_body(request)
    if "deferrable_default" in body:
        engine.default_deferrable = bool(body["deferrable_default"])
    return {"deferrable_default": engine.default_deferrable}


@app.post("/api/reset")
async def reset(request: Request):
    require_key(request)
    body = await json_body(request, required=False)
    engine.ledger.reset(body.get("run"))
    if body.get("cache"):
        engine.cache.clear()
    return {"ok": True}


@app.get("/")
async def index():
    return FileResponse(DASH / "index.html")


app.mount("/static", StaticFiles(directory=DASH), name="static")
