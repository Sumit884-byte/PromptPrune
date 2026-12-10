"""Grid carbon intensity: live value now + forecast, and choosing the cleanest slot."""
from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import httpx

from .config import Settings


@dataclass
class Slot:
    start: datetime
    end: datetime
    intensity: float  # gCO2/kWh (forecast, or actual for past slots)


def _parse(ts: str) -> datetime:
    return datetime.strptime(ts, "%Y-%m-%dT%H:%MZ").replace(tzinfo=timezone.utc)


def best_slot(slots: list[Slot], now: datetime, deadline: datetime, job_minutes: float = 30) -> Slot | None:
    """Lowest-intensity slot whose start is in [now, deadline - job length]. Ties -> earliest."""
    latest_start = deadline - timedelta(minutes=job_minutes)
    cands = [s for s in slots if s.end > now and s.start <= latest_start]
    if not cands:
        return None
    return min(cands, key=lambda s: (s.intensity, s.start))


def slot_at(slots: list[Slot], t: datetime) -> Slot | None:
    for s in slots:
        if s.start <= t < s.end:
            return s
    return None


class CarbonService:
    def __init__(self, s: Settings):
        self.s = s
        self._slots: list[Slot] = []
        self._fetched = 0.0
        self.source = "unfetched"
        self.region = ""

    async def forecast(self) -> list[Slot]:
        if self._slots and time.time() - self._fetched < 1800:
            return self._slots
        try:
            if self.s.carbon_source == "electricitymaps" and self.s.electricitymaps_token:
                self._slots = await self._electricitymaps()
            elif self.s.carbon_source == "static":
                raise RuntimeError("static configured")
            else:
                self._slots = await self._uk()
            self._fetched = time.time()
        except Exception:  # noqa: BLE001 - offline fallback, clearly labelled
            now = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
            self._slots = [Slot(now + timedelta(minutes=30 * i), now + timedelta(minutes=30 * (i + 1)),
                                self.s.static_intensity) for i in range(96)]
            self.source = f"static fallback ({self.s.static_intensity:.0f} gCO2/kWh, configured)"
            self.region = "n/a"
            self._fetched = time.time()
        return self._slots

    async def _uk(self) -> list[Slot]:
        start = (datetime.now(timezone.utc) - timedelta(minutes=30)).strftime("%Y-%m-%dT%H:%MZ")
        async with httpx.AsyncClient(timeout=15) as c:
            r = await c.get(f"https://api.carbonintensity.org.uk/intensity/{start}/fw48h",
                            headers={"Accept": "application/json"})
            r.raise_for_status()
        out = []
        for d in r.json()["data"]:
            iv = d["intensity"]
            val = iv["actual"] if iv.get("actual") is not None else iv["forecast"]
            out.append(Slot(_parse(d["from"]), _parse(d["to"]), float(val)))
        self.source = "UK Carbon Intensity API (National Grid ESO), 48h forecast"
        self.region = "Great Britain"
        return out

    async def _electricitymaps(self) -> list[Slot]:
        async with httpx.AsyncClient(timeout=15) as c:
            r = await c.get("https://api.electricitymap.org/v3/carbon-intensity/forecast",
                            params={"zone": self.s.electricitymaps_zone},
                            headers={"auth-token": self.s.electricitymaps_token})
            r.raise_for_status()
        out = []
        for d in r.json()["forecast"]:
            st = datetime.fromisoformat(d["datetime"].replace("Z", "+00:00"))
            out.append(Slot(st, st + timedelta(hours=1), float(d["carbonIntensity"])))
        self.source = "Electricity Maps forecast"
        self.region = self.s.electricitymaps_zone
        return out

    async def now(self) -> float:
        slots = await self.forecast()
        s = slot_at(slots, datetime.now(timezone.utc))
        return s.intensity if s else slots[0].intensity
