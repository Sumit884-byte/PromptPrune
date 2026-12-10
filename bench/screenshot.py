"""Screenshot the running dashboard (for the README).

  python bench/screenshot.py   -> results/dashboard.png, results/dashboard_formulas.png
"""
from pathlib import Path

from playwright.sync_api import sync_playwright

URL = "http://127.0.0.1:8787/"
OUT = Path(__file__).resolve().parent.parent / "results"

with sync_playwright() as p:
    b = p.chromium.launch(channel="chrome")
    pg = b.new_page(viewport={"width": 1600, "height": 900}, device_scale_factor=2)
    pg.goto(URL)
    pg.wait_for_timeout(2500)
    pg.screenshot(path=str(OUT / "dashboard.png"), full_page=True)
    pg.screenshot(path=str(OUT / "dashboard_top.png"))
    pg.click("#openDrawer")
    pg.wait_for_timeout(600)
    pg.screenshot(path=str(OUT / "dashboard_formulas.png"))
    b.close()
print("saved", OUT)
