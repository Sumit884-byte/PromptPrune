"""MCP server so AI coding agents can read PromptPrune's savings and control deferral.

Register with Claude Code:
  claude mcp add promptprune -- /path/to/.venv/bin/python -m promptprune.mcp_server
Talks to a running gateway at PROMPTPRUNE_URL (default http://127.0.0.1:8787).
"""
from __future__ import annotations

import os

import httpx
from mcp.server.fastmcp import FastMCP

URL = os.environ.get("PROMPTPRUNE_URL", "http://127.0.0.1:8787")
mcp = FastMCP("promptprune")


def _fmt(r: list[float], unit: str, nd: int = 2) -> str:
    return f"{r[0]:.{nd}f}-{r[1]:.{nd}f} {unit}"


@mcp.tool()
def prune_stats(run: str = "live") -> str:
    """Savings recorded by the PromptPrune gateway: calls avoided, tokens moved to the small
    model, escalation rate, and modelled Wh / gCO2e / mL saved (as low-high ranges)."""
    s = httpx.get(f"{URL}/api/stats", params={"run": run}, timeout=10).json()
    if not s["requests"]:
        return f"No requests recorded for run '{run}' yet."
    return "\n".join([
        f"requests: {s['requests']}  routes: {s['routes']}",
        f"calls avoided by cache: {s['calls_avoided']} ({s['cache_hit_rate']:.0%})",
        f"tokens served by small model: {s['tokens_downshifted']}  escalation rate: {s['escalation_rate']:.0%}",
        f"deferred jobs: {s['deferred_jobs']}",
        f"energy saved (modelled): {_fmt(s['wh_saved'], 'Wh')}",
        f"carbon saved (modelled): {_fmt(s['gco2e_saved'], 'gCO2e', 3)}",
        f"water saved (modelled): {_fmt(s['ml_saved'], 'mL')}",
        "Formulas and sources: GET /api/factors",
    ])


@mcp.tool()
def set_deferrable(enabled: bool) -> str:
    """Make every request through the gateway deferrable (queued for the cleanest grid slot
    within its deadline) or turn that default off. Per request, send header x-deferrable: true."""
    r = httpx.post(f"{URL}/api/config", json={"deferrable_default": enabled}, timeout=10).json()
    return f"deferrable by default: {r['deferrable_default']}"


@mcp.tool()
def grid_forecast(hours: int = 24) -> str:
    """Grid carbon intensity now and the cleanest half-hour slot in the next `hours` hours."""
    d = httpx.get(f"{URL}/api/carbon", timeout=20).json()
    slots = d["slots"][: hours * 2]
    best = min(slots, key=lambda s: s["intensity"])
    return (f"{d['source']} ({d['region']}): now {d['now']:.0f} gCO2/kWh; cleanest in next {hours}h: "
            f"{best['intensity']:.0f} gCO2/kWh at {best['from']}")


if __name__ == "__main__":
    mcp.run()
