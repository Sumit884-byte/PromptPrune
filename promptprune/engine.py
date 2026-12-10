"""The PromptPrune request pipeline: cache -> cascade -> (deferral) -> ledger."""
from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import json
import logging
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

from . import checks
from .cache import context_key, make_cache
from .carbon import CarbonService, best_slot
from .config import Settings
from .errors import GatewayError, bad_request
from .impact import Footprint, size_class
from .ledger import Ledger
from .providers import ChatResult, Provider

CASCADE_ALIASES = {"auto", "promptprune", "prune"}
log = logging.getLogger("promptprune")


@dataclass
class Options:
    run: str = "live"
    cache: bool = True
    cascade: bool = True
    check: str = "auto"
    json_keys: list[str] = field(default_factory=list)
    tests: str | None = None
    deferrable: bool = False
    deadline_h: float = 12.0
    fast_forward: bool = False

    @classmethod
    def from_headers(cls, h) -> "Options":
        def flag(name: str, default: bool) -> bool:
            v = h.get(name)
            return default if v is None else v.lower() in ("1", "true", "yes", "on")
        keys = h.get("x-prune-json-keys", "")
        tests = None
        if h.get("x-prune-tests-b64"):
            try:
                tests = base64.b64decode(h["x-prune-tests-b64"], validate=True).decode()
            except (ValueError, UnicodeDecodeError):
                raise bad_request("Header x-prune-tests-b64 is not valid base64-encoded UTF-8.", "invalid_header")
        try:
            deadline = float(h.get("x-deadline-hours", "12"))
        except ValueError:
            raise bad_request("Header x-deadline-hours must be a number of hours, e.g. 6.", "invalid_header")
        if not 0 < deadline <= 48:
            raise bad_request("Header x-deadline-hours must be between 0 and 48 (the grid forecast covers 48 h).",
                              "invalid_header")
        check = h.get("x-prune-check", "auto")
        if check not in ("auto", "json", "code", "consistency", "format", "selfgrade"):
            raise bad_request("Header x-prune-check must be one of auto, json, code, consistency, format, selfgrade.",
                              "invalid_header")
        return cls(
            run=h.get("x-prune-run", "live"),
            cache=h.get("x-prune-cache", "on").lower() != "off",
            cascade=h.get("x-prune-cascade", "on").lower() != "off",
            check=check,
            json_keys=[k.strip() for k in keys.split(",") if k.strip()],
            tests=tests,
            deferrable=flag("x-deferrable", False),
            deadline_h=deadline,
            fast_forward=flag("x-prune-fast-forward", False),
        )


class Engine:
    def __init__(self, s: Settings):
        self.s = s
        self.provider = Provider(s)
        self.cache = make_cache(s.cache_backend, str(s.cache_dir), s.cache_threshold, s.cache_ttl_s)
        self.carbon = CarbonService(s)
        self.ledger = Ledger(s.ledger_path)
        self.jobs: dict[str, dict] = {}
        self.default_deferrable = False

    def cls(self, model: str) -> str:
        return size_class(model, self.s.small_model, self.s.large_model)

    # ------------------------------------------------------------------ public
    @staticmethod
    def validate(req) -> None:
        """Reject malformed requests with a message saying exactly what is wrong."""
        if not isinstance(req, dict):
            raise bad_request("Request body must be a JSON object.")
        msgs = req.get("messages")
        if not isinstance(msgs, list) or not msgs:
            raise bad_request("'messages' must be a non-empty list of {role, content} objects.", "invalid_messages")
        for i, m in enumerate(msgs):
            if not isinstance(m, dict) or m.get("role") not in ("system", "user", "assistant", "developer", "tool"):
                raise bad_request(f"messages[{i}] needs a role of system, user, assistant, developer or tool.",
                                  "invalid_messages")
            c = m.get("content")
            if not (isinstance(c, str) or isinstance(c, list) or (c is None and m["role"] in ("assistant", "tool"))):
                raise bad_request(f"messages[{i}].content must be a string or a list of content parts.",
                                  "invalid_messages")
        if not any(m["role"] == "user" for m in msgs):
            raise bad_request("'messages' must contain at least one user message.", "invalid_messages")
        if "model" in req and req["model"] is not None and not isinstance(req["model"], str):
            raise bad_request("'model' must be a string.")
        try:
            t = float(req.get("temperature", 0.0) or 0.0)
        except (TypeError, ValueError):
            raise bad_request("'temperature' must be a number.")
        if not 0 <= t <= 2:
            raise bad_request("'temperature' must be between 0 and 2.")
        mt = req.get("max_tokens") or req.get("max_completion_tokens")
        if mt is not None and (not isinstance(mt, int) or isinstance(mt, bool) or mt < 1):
            raise bad_request("'max_tokens' must be a positive integer.")

    async def complete(self, req: dict, opt: Options) -> dict:
        self.validate(req)
        self.provider.ready()
        intensity_now = await self.carbon.now()
        if opt.deferrable or self.default_deferrable:
            return await self._defer(req, opt, intensity_now)
        return await self._run(req, opt, intensity_now, intensity_now)

    # ---------------------------------------------------------------- deferral
    async def _defer(self, req: dict, opt: Options, intensity_now: float) -> dict:
        slots = await self.carbon.forecast()
        now = datetime.now(timezone.utc)
        slot = best_slot(slots, now, now + timedelta(hours=opt.deadline_h))
        run_at = max(slot.start, now) if slot else now
        intensity_run = slot.intensity if slot else intensity_now
        job = {"id": "job_" + uuid.uuid4().hex[:12], "status": "scheduled", "run_at": run_at.isoformat(),
               "intensity_now": intensity_now, "intensity_run": intensity_run, "deadline_h": opt.deadline_h,
               "source": self.carbon.source}
        self.jobs[job["id"]] = job
        meta = {"deferred": True, "run_slot": run_at.isoformat(), "job_id": job["id"]}
        if opt.fast_forward:
            # Demo/benchmark mode: execute now, account at the scheduled slot's forecast intensity.
            res = await self._run(req, opt, intensity_now, intensity_run, deferral=meta)
            job.update(status="done", result=res, fast_forwarded=True)
            return res
        if self.s.serverless:
            # No background tasks on serverless hosts: the job id is a signed token holding the request.
            # Polling GET /v1/jobs/{id} at or after run_at executes it then.
            payload = {"req": req, "opt": {"cache": opt.cache, "cascade": opt.cascade, "check": opt.check,
                                           "json_keys": opt.json_keys, "run": opt.run},
                       "run_at": run_at.isoformat(), "now": intensity_now, "slot": intensity_run}
            job["id"] = self._sign(payload)
            self.jobs.pop(meta["job_id"], None)
            return {"object": "promptprune.job", **{k: v for k, v in job.items() if not k.startswith("_")}}

        async def later() -> None:
            await asyncio.sleep(max(0.0, (run_at - datetime.now(timezone.utc)).total_seconds()))
            job["status"] = "running"
            try:
                job["result"] = await self._run(req, opt, intensity_now, intensity_run, deferral=meta)
                job["status"] = "done"
            except GatewayError as e:
                job.update(status="error", **e.body())
            except Exception:  # noqa: BLE001
                log.exception("deferred job %s failed", job["id"])
                job.update(status="error", error={"message": "The deferred request failed inside PromptPrune.",
                                                  "type": "server_error", "code": "internal_error"})

        job["_task"] = asyncio.create_task(later())
        return {"object": "promptprune.job", **{k: v for k, v in job.items() if not k.startswith("_")}}

    def _sign(self, payload: dict) -> str:
        body = base64.urlsafe_b64encode(json.dumps(payload, separators=(",", ":")).encode()).decode().rstrip("=")
        mac = hmac.new(self.s.job_secret.encode(), body.encode(), hashlib.sha256).hexdigest()[:24]
        return f"job.{body}.{mac}"

    async def poll_signed_job(self, job_id: str) -> dict | None:
        try:
            _, body, mac = job_id.split(".")
        except ValueError:
            return None
        good = hmac.new(self.s.job_secret.encode(), body.encode(), hashlib.sha256).hexdigest()[:24]
        if not hmac.compare_digest(mac, good):
            return None
        try:
            p = json.loads(base64.urlsafe_b64decode(body + "=" * (-len(body) % 4)))
            run_at = datetime.fromisoformat(p["run_at"])
        except (ValueError, KeyError, TypeError):
            return None
        base = {"object": "promptprune.job", "run_at": p["run_at"], "intensity_now": p["now"], "intensity_run": p["slot"]}
        if datetime.now(timezone.utc) < run_at:
            return {**base, "status": "scheduled"}
        # Runs now; carbon is accounted at the live intensity at execution time.
        intensity = await self.carbon.now()
        o = p["opt"]
        opt = Options(run=o["run"], cache=o["cache"], cascade=o["cascade"], check=o["check"], json_keys=o["json_keys"])
        meta = {"deferred": True, "run_slot": p["run_at"], "job_id": "signed"}
        try:
            res = await self._run(p["req"], opt, p["now"], intensity, deferral=meta)
        except GatewayError as e:
            # Same token can be polled again: the job is retried rather than lost.
            return {**base, "status": "error", "retryable": e.status in (429, 502, 503, 504), **e.body()}
        return {**base, "status": "done", "intensity_run": intensity, "result": res}

    # ---------------------------------------------------------------- pipeline
    async def _run(self, req: dict, opt: Options, intensity_now: float, intensity_run: float,
                   deferral: dict | None = None) -> dict:
        t0 = time.perf_counter()
        messages = req["messages"]
        requested = req.get("model") or self.s.large_model
        temperature = float(req.get("temperature", 0.0) or 0.0)
        max_tokens = req.get("max_tokens") or req.get("max_completion_tokens") or 512
        rf = req.get("response_format") or {}
        json_mode = isinstance(rf, dict) and str(rf.get("type", "")).startswith("json")
        system = "\n".join(_text(m.get("content")) for m in messages if m["role"] in ("system", "developer"))
        user = next((_text(m.get("content")) for m in reversed(messages) if m["role"] == "user"), "")

        target = self.s.large_model if requested in CASCADE_ALIASES else requested
        use_cascade = self.s.cascade_enabled and opt.cascade and self.cls(target) == "large"
        use_cache = (self.s.cache_enabled and opt.cache and temperature <= self.s.cache_max_temperature
                     and len(messages) <= 3)
        overhead_small = 0
        row: dict = {"run": opt.run, "requested_model": requested, "deferred": int(bool(deferral)),
                     "intensity_now": intensity_now, "intensity_run": intensity_run,
                     "run_slot": deferral["run_slot"] if deferral else None, "cache_hit": 0, "escalated": 0}
        key = context_key(target, system, json_mode)
        vec = None

        # 1. semantic cache
        if use_cache:
            try:
                vec, etok = await self.provider.embed(user)
                overhead_small += etok
                hit = self.cache.lookup(vec, user, key)
            except GatewayError as e:
                if e.code in ("provider_key_missing", "upstream_auth", "upstream_rate_limited"):
                    raise
                # The cache is an optimisation: if embedding fails, answer without it.
                log.warning("cache skipped: %s", e.message)
                vec, hit, row["cache_skipped"] = None, None, e.code
            if hit:
                row.update(route="cache", served_model="cache", tokens_in=0, tokens_out=0, cache_hit=1,
                           cache_similarity=hit.similarity, baseline_tokens=hit.saved_tokens, baseline_out=hit.saved_out,
                           extra={"cached_prompt": hit.cached_prompt})
                return self._finish(row, hit.answer, overhead_small, [], intensity_now, intensity_run, t0, 0.0)

        # 2. cascade
        calls: list[ChatResult] = []
        check_type, reason = None, None
        served: ChatResult
        if use_cascade:
            check_type = opt.check if opt.check != "auto" else checks.auto_check(user, json_mode)
            try:
                small = await self.provider.chat(self.s.small_model, messages, temperature=temperature,
                                                 max_tokens=max_tokens, json_mode=json_mode)
                calls.append(small)
                ok, reason, extra_calls = await self._check(check_type, user, small, messages, max_tokens, opt,
                                                            json_mode)
                calls.extend(extra_calls)
            except GatewayError as e:
                if e.code in ("provider_key_missing", "upstream_auth"):
                    raise
                # The small model failing is just another failed check: escalate to the requested model.
                log.warning("small model failed, escalating: %s", e.message)
                ok, reason = False, f"small model unavailable ({e.code})"
            if ok:
                served, route = small, "small"
            else:
                served = await self.provider.chat(target, messages, temperature=temperature,
                                                  max_tokens=max_tokens, json_mode=json_mode)
                calls.append(served)
                route = "escalated"
                row["escalated"] = 1
        else:
            served = await self.provider.chat(target, messages, temperature=temperature,
                                              max_tokens=max_tokens, json_mode=json_mode)
            calls.append(served)
            route = "large" if self.cls(target) == "large" else "small"

        if use_cache and vec is not None:
            self.cache.store(vec, user, key, served.content, served.tokens, served.tokens_out, self.cls(served.model))

        row.update(route=route, served_model=served.model, tokens_in=served.tokens_in, tokens_out=served.tokens_out,
                   baseline_tokens=served.tokens, baseline_out=served.tokens_out, check_type=check_type, check_reason=reason)
        compute = sum(c.compute_s for c in calls)
        return self._finish(row, served.content, overhead_small, calls, intensity_now, intensity_run, t0, compute,
                            served=served)

    async def _check(self, kind: str, user: str, small: ChatResult, messages: list[dict], max_tokens: int,
                     opt: Options, json_mode: bool) -> tuple[bool, str, list[ChatResult]]:
        ans = small.content
        if not ans.strip():
            return False, "empty answer", []
        if kind == "json":
            ok, why = checks.check_json(ans, opt.json_keys)
            return ok, why, []
        if kind == "code":
            ok, why = await asyncio.to_thread(checks.check_code, ans, opt.tests)
            return ok, why, []
        if kind == "consistency":
            again = await self.provider.chat(self.s.small_model, messages, temperature=0.8, max_tokens=max_tokens,
                                              json_mode=json_mode, seed=7)
            ok = checks.answers_agree(ans, again.content)
            return ok, ("samples agree" if ok else "samples disagree"), [again]
        if kind == "format":
            ok, why = checks.check_format(user, ans)
            return ok, why, []
        grade = await self.provider.chat(self.s.small_model, [{"role": "user", "content":
                                         checks.SELFGRADE_PROMPT.format(q=user[:2000], a=ans[:3000])}],
                                         temperature=0.0, max_tokens=3)
        ok = checks.parse_grade(grade.content)
        return ok, ("self-grade YES" if ok else "self-grade NO"), [grade]

    def _finish(self, row: dict, answer: str, overhead_small: int, calls: list[ChatResult], intensity_now: float,
                intensity_run: float, t0: float, compute: float, served: ChatResult | None = None) -> dict:
        # overhead_small = embedding input tokens (prefill only, no decode)
        fp = Footprint()
        small_in, small_out = overhead_small, 0
        for c in calls:
            if self.cls(c.model) == "small":
                small_in += c.tokens_in
                small_out += c.tokens_out
            else:
                fp.add_usage("large", c.tokens_in, c.tokens_out, intensity_run)
        if small_in or small_out:
            fp.add_usage("small", small_in, small_out, intensity_run)
        small_tokens = small_in + small_out
        base = Footprint()
        b_out = row.get("baseline_out") or 0
        base.add_usage("large", (row["baseline_tokens"] or 0) - b_out, b_out, intensity_now)
        small_overhead = small_tokens - (served.tokens if served and row.get("route") == "small" else 0)
        row.update(overhead_tokens_small=small_overhead, compute_s=compute, latency_s=time.perf_counter() - t0,
                   wh_lo=fp.wh[0], wh_hi=fp.wh[1], base_wh_lo=base.wh[0], base_wh_hi=base.wh[1],
                   g_lo=fp.g[0], g_hi=fp.g[1], base_g_lo=base.g[0], base_g_hi=base.g[1],
                   ml_lo=fp.ml[0], ml_hi=fp.ml[1], base_ml_lo=base.ml[0], base_ml_hi=base.ml[1])
        rid = self.ledger.write(row)
        return {
            "id": f"chatcmpl-pp{rid}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": row["served_model"],
            "choices": [{"index": 0, "message": {"role": "assistant", "content": answer}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": row["tokens_in"], "completion_tokens": row["tokens_out"],
                      "total_tokens": row["tokens_in"] + row["tokens_out"]},
            "promptprune": {"route": row["route"], "cache_similarity": row.get("cache_similarity"),
                            "check": row.get("check_type"), "check_reason": row.get("check_reason"),
                            "deferred": bool(row["deferred"]), "run_slot": row.get("run_slot"),
                            "intensity_now": intensity_now, "intensity_run": intensity_run,
                            "cached_prompt": (row.get("extra") or {}).get("cached_prompt"),
                            "cache_skipped": row.get("cache_skipped"),
                            "compute_s": compute, "footprint": fp.to_dict(), "baseline": base.to_dict()},
        }


def _text(content) -> str:
    """Message content as plain text: strings pass through, content-part lists keep their text parts."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(p.get("text", "") for p in content if isinstance(p, dict) and p.get("type", "text") == "text")
    return ""
