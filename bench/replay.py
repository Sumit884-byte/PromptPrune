"""Replay the workload through the gateway twice and grade both runs.

  A: baseline - every request straight to the large model (cache and cascade off)
  B: PromptPrune - same requests, same model name; only the base URL is the gateway

Usage:
  python bench/replay.py --run A
  python bench/replay.py --run B
  python bench/replay.py --judge        # LLM-judge free-text answers of both runs
  python bench/report.py                # writes results/bench_summary.json
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import re
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from promptprune import checks  # noqa: E402

BASE = os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:8787/v1")
LARGE = os.environ.get("PRUNE_LARGE_MODEL", "qwen3:8b")
WORKLOAD = ROOT / "bench" / "workload.jsonl"
RES = ROOT / "results"
RES.mkdir(exist_ok=True)


SUBSCRIPTS = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")


def grade(item: dict, answer: str) -> bool | None:
    answer = answer.translate(SUBSCRIPTS)
    a = answer.lower()
    cat = item["cat"]
    if cat == "fact":
        if "truth_exact" in item:
            return re.search(rf"\b{re.escape(item['truth_exact'])}\b", answer) is not None
        return any(t in a for t in item["truth"])
    if cat == "math":
        return checks.final_answer(answer) == str(item["truth_num"])
    if cat == "json":
        try:
            obj = checks.extract_json(answer)
            t = item["truth_json"]
            return (str(obj.get("name", "")).strip().lower() == t["name"].lower()
                    and int(obj.get("age")) == t["age"]
                    and str(obj.get("city", "")).strip().lower() == t["city"].lower())
        except Exception:  # noqa: BLE001
            return False
    if cat == "code":
        ok, _ = checks.run_python_tests(checks.extract_code(answer), "\n".join(item["grade_tests"]))
        return ok
    return None  # free text: judged separately


def request(item: dict, run: str) -> tuple[dict, dict]:
    body = {"model": LARGE, "messages": [{"role": "user", "content": item["prompt"]}],
            "temperature": 0, "max_tokens": 400}
    h = {"x-prune-run": run}
    if item["cat"] == "json":
        body["response_format"] = {"type": "json_object"}
    if run == "A":
        h.update({"x-prune-cache": "off", "x-prune-cascade": "off"})
    else:
        # Optional hints. Without them the gateway auto-detects the check type.
        if item["cat"] == "json":
            h["x-prune-json-keys"] = item["json_keys"]
        if item["cat"] == "code":
            h["x-prune-tests-b64"] = base64.b64encode(item["check_test"].encode()).decode()
        if item.get("deferrable"):
            h.update({"x-deferrable": "true", "x-deadline-hours": "24", "x-prune-fast-forward": "true"})
    return body, h


def replay(run: str) -> None:
    items = [json.loads(line) for line in WORKLOAD.read_text().splitlines()]
    out = RES / f"bench_{run}.jsonl"
    client = httpx.Client(timeout=600)
    client.post(BASE.replace("/v1", "") + "/api/reset", json={"run": run, "cache": run == "B"})
    t0 = time.time()
    with out.open("w") as f:
        for i, it in enumerate(items):
            body, h = request(it, run)
            r = client.post(f"{BASE}/chat/completions", json=body, headers=h)
            r.raise_for_status()
            d = r.json()
            ans = d["choices"][0]["message"]["content"]
            rec = {"rid": it["rid"], "uid": it["uid"], "cat": it["cat"], "kind": it["kind"],
                   "deferrable": bool(it.get("deferrable")), "prompt": it["prompt"], "answer": ans,
                   "correct": grade(it, ans), "usage": d["usage"], "pp": d["promptprune"]}
            f.write(json.dumps(rec) + "\n")
            f.flush()
            if i % 10 == 0:
                print(f"[{run}] {i + 1}/{len(items)} {time.time() - t0:.0f}s route={d['promptprune']['route']}",
                      flush=True)
    (RES / f"bench_{run}_meta.json").write_text(json.dumps({"wall_s": time.time() - t0, "n": len(items)}))
    print(f"[{run}] done in {time.time() - t0:.0f}s")


JUDGE = ("You are grading an answer for correctness and helpfulness.\nQuestion: {q}\nAnswer: {a}\n\n"
         "Score 1-5 (5 = correct, clear and complete; 3 = partly correct or vague; 1 = wrong or off-topic). "
         "Reply with the digit only.")


def judge() -> None:
    """Grades free-text answers with the large model (Ollama native API, thinking off)."""
    ollama = os.environ.get("PRUNE_UPSTREAM_BASE_URL", "http://127.0.0.1:11434")
    c = httpx.Client(timeout=600)
    for run in ("A", "B"):
        p = RES / f"bench_{run}.jsonl"
        recs = [json.loads(x) for x in p.read_text().splitlines()]
        for r in recs:
            if r["cat"] != "text" or "judge" in r:
                continue
            d = c.post(f"{ollama}/api/chat", json={"model": LARGE, "stream": False, "think": False,
                       "options": {"temperature": 0, "num_predict": 3},
                       "messages": [{"role": "user", "content": JUDGE.format(q=r["prompt"], a=r["answer"])}]}).json()
            m = re.search(r"[1-5]", d["message"]["content"])
            r["judge"] = int(m.group(0)) if m else None
        p.write_text("".join(json.dumps(r) + "\n" for r in recs))
        print(f"judged {run}")


def regrade() -> None:
    """Re-applies grade() to saved answers (no model calls)."""
    items = {json.loads(x)["rid"]: json.loads(x) for x in WORKLOAD.read_text().splitlines()}
    for run in ("A", "B"):
        p = RES / f"bench_{run}.jsonl"
        if not p.exists():
            continue
        recs = [json.loads(x) for x in p.read_text().splitlines()]
        for r in recs:
            r["correct"] = grade(items[r["rid"]], r["answer"])
        p.write_text("".join(json.dumps(r) + "\n" for r in recs))
        print(f"regraded {run}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--regrade", action="store_true")
    ap.add_argument("--run", choices=["A", "B"])
    ap.add_argument("--judge", action="store_true")
    a = ap.parse_args()
    if a.run:
        replay(a.run)
    if a.regrade:
        regrade()
    if a.judge:
        judge()
