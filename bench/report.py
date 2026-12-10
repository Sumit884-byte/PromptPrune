"""Compare run A (baseline) and run B (PromptPrune) and write results/bench_summary.json.

Measured: calls, routes, tokens, model compute seconds, correctness.
Modelled: Wh / gCO2e / mL ranges from promptprune.impact (formula + sources in the output).
Carbon for both runs is computed at one reference intensity (the mean live intensity
during run A) so that a change in the grid between the two runs is not counted as a saving.
Deferred jobs in B are scaled by (forecast intensity at their slot / intensity when submitted).
"""
from __future__ import annotations

import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from promptprune import impact  # noqa: E402

RES = ROOT / "results"
SMALL_OVERHEAD_NOTE = "B includes embeddings, check calls and discarded small-model attempts"


def load(run):
    return [json.loads(x) for x in (RES / f"bench_{run}.jsonl").read_text().splitlines()]


def wh(rec):
    return rec["pp"]["footprint"]["wh"]


def acc(recs, cat=None):
    g = [r["correct"] for r in recs if r["correct"] is not None and (cat is None or r["cat"] == cat)]
    return {"correct": sum(g), "n": len(g), "rate": sum(g) / len(g) if g else None}


def judge_stats(recs):
    j = [r["judge"] for r in recs if r.get("judge") is not None]
    return {"mean": sum(j) / len(j) if j else None, "n": len(j), "share_ge4": sum(x >= 4 for x in j) / len(j) if j else None}


def rng_sum(pairs):
    return [sum(p[0] for p in pairs), sum(p[1] for p in pairs)]


def main():
    A, B = load("A"), load("B")
    assert len(A) == len(B)
    metaA = json.loads((RES / "bench_A_meta.json").read_text())
    metaB = json.loads((RES / "bench_B_meta.json").read_text())
    n = len(A)
    I_ref = sum(r["pp"]["intensity_now"] for r in A) / n

    routes = Counter(r["pp"]["route"] for r in B)
    large_calls_A = n
    large_calls_B = routes.get("escalated", 0) + routes.get("large", 0)
    tok_A = sum(r["usage"]["total_tokens"] for r in A)
    tok_small_served = sum(r["usage"]["total_tokens"] for r in B if r["pp"]["route"] == "small")
    tok_large_B = sum(r["usage"]["total_tokens"] for r in B if r["pp"]["route"] in ("escalated", "large"))

    whA = rng_sum([wh(r) for r in A])
    whB = rng_sum([wh(r) for r in B])
    wh_saved = [whA[0] - whB[0], whA[1] - whB[1]]

    def g_of(r, deferred_scaling):
        w = wh(r)
        f = I_ref
        if deferred_scaling and r["pp"]["deferred"] and r["pp"]["intensity_now"]:
            f = I_ref * r["pp"]["intensity_run"] / r["pp"]["intensity_now"]
        return [w[0] * f / 1000, w[1] * f / 1000]

    gA = rng_sum([g_of(r, False) for r in A])
    gB = rng_sum([g_of(r, True) for r in B])
    gB_no_defer = rng_sum([g_of(r, False) for r in B])
    mlA = [whA[0] * impact.WATER_ML_PER_WH[0], whA[1] * impact.WATER_ML_PER_WH[1]]
    mlB = [whB[0] * impact.WATER_ML_PER_WH[0], whB[1] * impact.WATER_ML_PER_WH[1]]

    # Saving by mechanism (per-row A Wh minus B Wh, grouped by B's route)
    by_route = defaultdict(lambda: [0.0, 0.0])
    for a, b in zip(A, B):
        k = b["pp"]["route"]
        by_route[k][0] += wh(a)[0] - wh(b)[0]
        by_route[k][1] += wh(a)[1] - wh(b)[1]

    deferred = [r for r in B if r["pp"]["deferred"]]
    d_now = sum(r["pp"]["intensity_now"] for r in deferred) / len(deferred) if deferred else None
    d_run = sum(r["pp"]["intensity_run"] for r in deferred) / len(deferred) if deferred else None

    cache_rows = [r for r in B if r["pp"]["route"] == "cache"]
    cache_by_kind = Counter(r["kind"] for r in cache_rows)
    kinds = Counter(r["kind"] for r in B)
    # A wrong cache answer is a "false match" only if the request it was cached from was answered
    # correctly (i.e. the cache matched the wrong question); otherwise the error was inherited.
    first = {}
    for r in B:
        if r["pp"]["route"] != "cache" and r["uid"] not in first:
            first[r["uid"]] = r
    false_hits = [r for r in cache_rows if r["correct"] is False and first.get(r["uid"], {}).get("correct") is not False]
    inherited = [r for r in cache_rows if r["correct"] is False and r not in false_hits]
    non_cache = n - len(cache_rows)

    cats = ["fact", "math", "json", "code"]
    computeA = sum(r["pp"]["compute_s"] for r in A)
    computeB = sum(r["pp"]["compute_s"] for r in B)

    # Campus scale-up (assumptions stated, saving per request taken from this replay)
    students, prompts_day, days = 2000, 20, 365
    per_req = [wh_saved[0] / n, wh_saved[1] / n]
    year_req = students * prompts_day * days
    campus_kwh = [per_req[0] * year_req / 1000, per_req[1] * year_req / 1000]

    s = {
        "workload": {"requests": n, "unique": kinds["original"], "verbatim_repeats": kinds["repeat"],
                     "paraphrases": kinds["paraphrase"], "repeat_share": (kinds["repeat"] + kinds["paraphrase"]) / n,
                     "deferrable": len(deferred), "categories": dict(Counter(r["cat"] for r in A))},
        "models": {"small": os.environ.get("PRUNE_SMALL_MODEL", "llama3.2:1b"), "large": os.environ.get("PRUNE_LARGE_MODEL", "qwen3:8b"),
                   "embed": os.environ.get("PRUNE_EMBED_MODEL", "nomic-embed-text")},
        "measured": {
            "large_calls_A": large_calls_A, "large_calls_B": large_calls_B,
            "large_calls_avoided_pct": 1 - large_calls_B / large_calls_A,
            "routes_B": dict(routes),
            "calls_avoided_cache": len(cache_rows), "cache_hit_rate": len(cache_rows) / n,
            "cache_hits_by_kind": dict(cache_by_kind),
            "cache_false_hits": len(false_hits), "cache_inherited_errors": len(inherited),
            "escalations": routes.get("escalated", 0), "escalation_rate": routes.get("escalated", 0) / non_cache,
            "tokens_A": tok_A, "tokens_small_served_B": tok_small_served, "tokens_large_B": tok_large_B,
            "tokens_downshifted_share": tok_small_served / tok_A,
            "large_tokens_avoided_pct": 1 - tok_large_B / tok_A,
            "compute_s_A": computeA, "compute_s_B": computeB, "compute_saved_pct": 1 - computeB / computeA,
            "wall_s_A": metaA["wall_s"], "wall_s_B": metaB["wall_s"],
        },
        "quality": {
            "A": {c: acc(A, c) for c in cats} | {"all": acc(A), "text_judge": judge_stats(A)},
            "B": {c: acc(B, c) for c in cats} | {"all": acc(B), "text_judge": judge_stats(B)},
        },
        "modelled": {
            "intensity_ref": I_ref,
            "wh_A": whA, "wh_B": whB, "wh_saved": wh_saved,
            "wh_saved_pct": [wh_saved[0] / whA[0], wh_saved[1] / whA[1]],
            "wh_saved_by_route": {k: v for k, v in by_route.items()},
            "gco2e_A": gA, "gco2e_B": gB, "gco2e_saved": [gA[0] - gB[0], gA[1] - gB[1]],
            "gco2e_saved_by_deferral": [gB_no_defer[0] - gB[0], gB_no_defer[1] - gB[1]],
            "ml_A": mlA, "ml_B": mlB, "ml_saved": [mlA[0] - mlB[0], mlA[1] - mlB[1]],
            "note": SMALL_OVERHEAD_NOTE,
        },
        "deferral": {"jobs": len(deferred), "intensity_at_submit": d_now, "intensity_at_run": d_run,
                     "carbon_source": "UK Carbon Intensity API 48h forecast (GB)",
                     "slots": sorted({r["pp"]["run_slot"] for r in deferred if r["pp"]["run_slot"]})},
        "campus": {"students": students, "prompts_per_day": prompts_day, "days": days, "requests_per_year": year_req,
                   "kwh_saved_per_year": campus_kwh,
                   "kg_co2e_per_year": [campus_kwh[0] * I_ref / 1000, campus_kwh[1] * I_ref / 1000],
                   "litres_water_per_year": [campus_kwh[0] * impact.WATER_ML_PER_WH[0],
                                             campus_kwh[1] * impact.WATER_ML_PER_WH[1]],
                   "assumption": "same workload mix and repeat share as this replay; grid at the reference intensity"},
        "factors": {"energy_wh_per_ref": impact.ENERGY_WH_PER_REF, "ref_tokens": impact.REF_TOKENS,
                    "water_ml_per_wh": impact.WATER_ML_PER_WH, "sources": impact.SOURCES, "formulas": impact.FORMULAS},
        "examples": {
            "cache_paraphrase": next(({"prompt": r["prompt"], "cached_from": r["pp"].get("cached_prompt"),
                                       "similarity": r["pp"]["cache_similarity"]} for r in cache_rows
                                      if r["kind"] == "paraphrase"), None),
            "escalated": [{"prompt": r["prompt"][:140], "reason": r["pp"]["check_reason"]} for r in B
                          if r["pp"]["route"] == "escalated"][:6],
            "small_ok": [{"prompt": r["prompt"][:140], "reason": r["pp"]["check_reason"]} for r in B
                         if r["pp"]["route"] == "small"][:6],
        },
    }
    (RES / "bench_summary.json").write_text(json.dumps(s, indent=2))
    write_markdown(s)
    m, q, mo = s["measured"], s["quality"], s["modelled"]
    print(json.dumps({"large_calls_avoided_pct": m["large_calls_avoided_pct"], "cache_hit_rate": m["cache_hit_rate"],
                      "escalation_rate": m["escalation_rate"], "downshift": m["tokens_downshifted_share"],
                      "compute_saved_pct": m["compute_saved_pct"], "accA": q["A"]["all"], "accB": q["B"]["all"],
                      "judgeA": q["A"]["text_judge"], "judgeB": q["B"]["text_judge"], "wh_saved": mo["wh_saved"],
                      "wh_saved_pct": mo["wh_saved_pct"], "false_hits": m["cache_false_hits"],
                      "routes": m["routes_B"], "per_cat_A": {c: q["A"][c]["rate"] for c in cats},
                      "per_cat_B": {c: q["B"][c]["rate"] for c in cats}, "deferral": s["deferral"]}, indent=1))


def write_markdown(s: dict) -> None:
    m, q, mo, w, d, c = s["measured"], s["quality"], s["modelled"], s["workload"], s["deferral"], s["campus"]
    P = lambda x: f"{x * 100:.0f}%"  # noqa: E731
    R = lambda r, n=1: f"{r[0]:.{n}f}–{r[1]:.{n}f}"  # noqa: E731
    jA, jB = q["A"]["text_judge"]["mean"], q["B"]["text_judge"]["mean"]
    md = f"""# PromptPrune benchmark results

Generated by `bench/report.py` from `results/bench_A.jsonl` and `results/bench_B.jsonl`. Do not edit by hand.

**Setup.** {w['requests']} requests ({w['unique']} unique gradeable tasks, {w['verbatim_repeats']} verbatim repeats, {w['paraphrases']} paraphrases; repeat share {P(w['repeat_share'])}, which is an assumption about the workload).
Run A sent every request to `{s['models']['large']}`. Run B sent the same requests, with the same model name, through PromptPrune (small model `{s['models']['small']}`, cache embeddings `{s['models']['embed']}`). Everything ran locally through Ollama on one laptop.

**Summary (section 10 of the research brief).** On our replay of {w['requests']} prompts, PromptPrune avoided **{P(m['large_calls_avoided_pct'])}** of large-model calls ({P(m['cache_hit_rate'])} were answered from cache) and moved **{P(m['tokens_downshifted_share'])}** of baseline tokens to a smaller model. Both figures are measured. It saved an estimated **{R(mo['wh_saved'])} Wh, {R(mo['gco2e_saved'], 2)} gCO2e and {R(mo['ml_saved'], 0)} mL of water** ({P(mo['wh_saved_pct'][0])}–{P(mo['wh_saved_pct'][1])} of baseline energy; modelled, with formula and sources below). Deferrable batch jobs ran at **{d['intensity_at_run']:.0f} gCO2/kWh** instead of **{d['intensity_at_submit']:.0f}** at submission. Scaled to a campus of {c['students']:,} students × {c['prompts_per_day']} prompts/day, that is **{R(c['kwh_saved_per_year'], 0)} kWh/year**, {R(c['kg_co2e_per_year'], 0)} kg CO2e and {R(c['litres_water_per_year'], 0)} L of water ({c['assumption']}).

## Measured

| Metric | A (large only) | B (PromptPrune) |
|---|---|---|
| Large-model calls | {m['large_calls_A']} | {m['large_calls_B']} (−{P(m['large_calls_avoided_pct'])}) |
| Answered from cache | – | {m['calls_avoided_cache']} ({P(m['cache_hit_rate'])}); false matches {m['cache_false_hits']}, inherited errors {m['cache_inherited_errors']} |
| Served by small model after passing a check | – | {m['routes_B'].get('small', 0)} |
| Escalated to the large model | – | {m['escalations']} ({P(m['escalation_rate'])} of non-cached requests) |
| Tokens (served) | {m['tokens_A']:,} | small {m['tokens_small_served_B']:,} · large {m['tokens_large_B']:,} |
| Model compute time (Ollama-reported) | {m['compute_s_A']:.0f} s | {m['compute_s_B']:.0f} s (−{P(m['compute_saved_pct'])}) |
| Accuracy, graded tasks (n={q['A']['all']['n']}) | {P(q['A']['all']['rate'])} | {P(q['B']['all']['rate'])} |
| Facts / math / JSON / code | {' / '.join(P(q['A'][k]['rate']) for k in ('fact', 'math', 'json', 'code'))} | {' / '.join(P(q['B'][k]['rate']) for k in ('fact', 'math', 'json', 'code'))} |
| Free-text judge score (1–5, n={q['A']['text_judge']['n']}) | {jA:.2f} | {jB:.2f} |

## Modelled (low–high range)

| Quantity | A | B | Saved |
|---|---|---|---|
| Energy (Wh) | {R(mo['wh_A'])} | {R(mo['wh_B'])} | {R(mo['wh_saved'])} |
| Carbon (gCO2e at {mo['intensity_ref']:.0f} gCO2/kWh) | {R(mo['gco2e_A'], 2)} | {R(mo['gco2e_B'], 2)} | {R(mo['gco2e_saved'], 2)} (of which deferral {R(mo['gco2e_saved_by_deferral'], 3)}) |
| Water (mL) | {R(mo['ml_A'], 0)} | {R(mo['ml_B'], 0)} | {R(mo['ml_saved'], 0)} |

B's figures include the gateway's own overhead: embeddings, check calls and discarded small-model attempts.

| Quantity | Formula | Source |
|---|---|---|
| Energy | {s['factors']['formulas']['energy']} | {s['factors']['sources']['energy_small']}; {s['factors']['sources']['energy_large']} |
| Carbon | {s['factors']['formulas']['carbon']} | {s['factors']['sources']['carbon']} |
| Deferral | {s['factors']['formulas']['deferral']} | {d['carbon_source']} |
| Water | {s['factors']['formulas']['water']} | {s['factors']['sources']['water']} |
"""
    (RES / "RESULTS.md").write_text(md)


if __name__ == "__main__":
    main()
