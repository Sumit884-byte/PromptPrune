"""SQLite impact ledger: one row per request."""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS requests (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  ts REAL NOT NULL,
  run TEXT NOT NULL DEFAULT 'live',
  route TEXT NOT NULL,            -- cache | small | escalated | large | deferred
  requested_model TEXT,
  served_model TEXT,
  tokens_in INTEGER, tokens_out INTEGER,
  overhead_tokens_small INTEGER,  -- embeddings + checks + discarded small attempts
  baseline_tokens INTEGER,        -- tokens the large model would have used (estimate for cache hits)
  baseline_out INTEGER,           -- of which output tokens
  cache_hit INTEGER, cache_similarity REAL,
  escalated INTEGER, check_type TEXT, check_reason TEXT,
  deferred INTEGER, run_slot TEXT, intensity_now REAL, intensity_run REAL,
  compute_s REAL, latency_s REAL,
  wh_lo REAL, wh_hi REAL, base_wh_lo REAL, base_wh_hi REAL,
  g_lo REAL, g_hi REAL, base_g_lo REAL, base_g_hi REAL,
  ml_lo REAL, ml_hi REAL, base_ml_lo REAL, base_ml_hi REAL,
  extra TEXT
);
"""

COLS = ["ts", "run", "route", "requested_model", "served_model", "tokens_in", "tokens_out", "overhead_tokens_small",
        "baseline_tokens", "baseline_out", "cache_hit", "cache_similarity", "escalated", "check_type", "check_reason", "deferred",
        "run_slot", "intensity_now", "intensity_run", "compute_s", "latency_s", "wh_lo", "wh_hi", "base_wh_lo",
        "base_wh_hi", "g_lo", "g_hi", "base_g_lo", "base_g_hi", "ml_lo", "ml_hi", "base_ml_lo", "base_ml_hi", "extra"]


class Ledger:
    def __init__(self, path: Path):
        self.path = path
        self._lock = threading.Lock()
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)

    def write(self, row: dict) -> int:
        row = {"ts": time.time(), **row}
        if isinstance(row.get("extra"), (dict, list)):
            row["extra"] = json.dumps(row["extra"])
        cols = [c for c in COLS if c in row]
        with self._lock:
            cur = self.db.execute(f"INSERT INTO requests ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})",
                                  [row[c] for c in cols])
            self.db.commit()
            return cur.lastrowid

    def stats(self, run: str | None = None) -> dict:
        where, args = ("WHERE run = ?", [run]) if run else ("", [])
        with self._lock:
            r = self.db.execute(f"""
              SELECT COUNT(*) n, COALESCE(SUM(cache_hit),0) hits, COALESCE(SUM(escalated),0) esc,
                     COALESCE(SUM(deferred),0) deferred,
                     COALESCE(SUM(CASE WHEN route='small' THEN tokens_in+tokens_out ELSE 0 END),0) tok_down,
                     COALESCE(SUM(tokens_in+tokens_out),0) tok,
                     COALESCE(SUM(baseline_tokens),0) base_tok,
                     COALESCE(SUM(compute_s),0) compute_s,
                     COALESCE(SUM(wh_lo),0) wh_lo, COALESCE(SUM(wh_hi),0) wh_hi,
                     COALESCE(SUM(base_wh_lo),0) bwl, COALESCE(SUM(base_wh_hi),0) bwh,
                     COALESCE(SUM(g_lo),0) g_lo, COALESCE(SUM(g_hi),0) g_hi,
                     COALESCE(SUM(base_g_lo),0) bgl, COALESCE(SUM(base_g_hi),0) bgh,
                     COALESCE(SUM(ml_lo),0) ml_lo, COALESCE(SUM(ml_hi),0) ml_hi,
                     COALESCE(SUM(base_ml_lo),0) bml, COALESCE(SUM(base_ml_hi),0) bmh
              FROM requests {where}""", args).fetchone()
            routes = dict(self.db.execute(f"SELECT route, COUNT(*) FROM requests {where} GROUP BY route", args).fetchall())
        n = r["n"] or 0
        non_cache = n - r["hits"]
        return {
            "requests": n,
            "routes": routes,
            "calls_avoided": r["hits"],
            "cache_hit_rate": r["hits"] / n if n else 0,
            "escalations": r["esc"],
            "escalation_rate": r["esc"] / non_cache if non_cache else 0,
            "tokens_downshifted": r["tok_down"],
            "tokens_downshifted_share": r["tok_down"] / r["base_tok"] if r["base_tok"] else 0,
            "deferred_jobs": r["deferred"],
            "compute_s": r["compute_s"],
            "wh": [r["wh_lo"], r["wh_hi"]], "baseline_wh": [r["bwl"], r["bwh"]],
            "wh_saved": [r["bwl"] - r["wh_lo"], r["bwh"] - r["wh_hi"]],
            "gco2e": [r["g_lo"], r["g_hi"]], "baseline_gco2e": [r["bgl"], r["bgh"]],
            "gco2e_saved": [r["bgl"] - r["g_lo"], r["bgh"] - r["g_hi"]],
            "ml": [r["ml_lo"], r["ml_hi"]], "baseline_ml": [r["bml"], r["bmh"]],
            "ml_saved": [r["bml"] - r["ml_lo"], r["bmh"] - r["ml_hi"]],
        }

    def recent(self, limit: int = 50, run: str | None = None) -> list[dict]:
        where, args = ("WHERE run = ?", [run]) if run else ("", [])
        with self._lock:
            rows = self.db.execute(f"SELECT * FROM requests {where} ORDER BY id DESC LIMIT ?", args + [limit]).fetchall()
        return [dict(x) for x in rows]

    def reset(self, run: str | None = None) -> None:
        with self._lock:
            if run:
                self.db.execute("DELETE FROM requests WHERE run = ?", [run])
            else:
                self.db.execute("DELETE FROM requests")
            self.db.commit()
