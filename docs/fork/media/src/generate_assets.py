#!/usr/bin/env python3
"""Generate WeView SVG favicon and Playwright-rendered PNG assets."""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
UI_ASSETS = ROOT / "ui" / "assets"
MEDIA_DIR = ROOT / "docs" / "fork" / "media"
SRC_DIR = MEDIA_DIR / "src"

FAVICON_SVG = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64" width="64" height="64" role="img" aria-label="WeView logo">
  <defs>
    <linearGradient id="wv-grad" x1="8" y1="54" x2="56" y2="10" gradientUnits="userSpaceOnUse">
      <stop offset="0%" stop-color="#10b981"/>
      <stop offset="52%" stop-color="#3b82f6"/>
      <stop offset="100%" stop-color="#8b5cf6"/>
    </linearGradient>
    <radialGradient id="wv-glow" cx="50%" cy="45%" r="55%">
      <stop offset="0%" stop-color="#3b82f6" stop-opacity="0.28"/>
      <stop offset="100%" stop-color="#030712" stop-opacity="0"/>
    </radialGradient>
  </defs>
  <rect x="2" y="2" width="60" height="60" rx="14" fill="#030712" stroke="#1e293b" stroke-width="2.5"/>
  <rect x="2" y="2" width="60" height="60" rx="14" fill="url(#wv-glow)"/>
  <!-- RF wave arcs -->
  <path d="M18 19 C26 11, 38 11, 46 19" fill="none" stroke="url(#wv-grad)" stroke-width="3.2" stroke-linecap="round" opacity="0.55"/>
  <path d="M23 24 C28 19, 36 19, 41 24" fill="none" stroke="url(#wv-grad)" stroke-width="3.2" stroke-linecap="round" opacity="0.8"/>
  <!-- Geometric pi mark -->
  <path d="M15 31 H49" fill="none" stroke="url(#wv-grad)" stroke-width="5.2" stroke-linecap="round"/>
  <path d="M25 31 V47 C25 50 22 51 19.5 50" fill="none" stroke="url(#wv-grad)" stroke-width="5.2" stroke-linecap="round" stroke-linejoin="round"/>
  <path d="M39 31 V44.5 C39 48.5 41.5 50.5 46 49.5" fill="none" stroke="url(#wv-grad)" stroke-width="5.2" stroke-linecap="round" stroke-linejoin="round"/>
</svg>
"""


def write_favicon() -> None:
    UI_ASSETS.mkdir(parents=True, exist_ok=True)
    target = UI_ASSETS / "favicon.svg"
    target.write_text(FAVICON_SVG, encoding="utf-8")
    print(f"Wrote {target.relative_to(ROOT)}")


def render_pngs() -> None:
    from playwright.sync_api import sync_playwright

    MEDIA_DIR.mkdir(parents=True, exist_ok=True)
    srv = subprocess.Popen(
        [sys.executable, "-m", "http.server", "8097"],
        cwd=str(ROOT),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    time.sleep(0.8)
    base_url = "http://127.0.0.1:8097"
    errors: list[str] = []

    try:
        with sync_playwright() as p:
            browser = p.chromium.launch()

            def snap(url_path: str, out_path: Path, width: int, height: int, full_page: bool = False) -> None:
                page = browser.new_page(viewport={"width": width, "height": height}, device_scale_factor=1)
                page_errors: list[str] = []
                page.on("console", lambda m: page_errors.append(f"console.{m.type}: {m.text}") if m.type == "error" else None)
                page.on("pageerror", lambda e: page_errors.append(f"pageerror: {e}"))
                page.goto(f"{base_url}/{url_path}", wait_until="networkidle")
                page.wait_for_timeout(300)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                page.screenshot(path=str(out_path), full_page=full_page)
                page.close()
                if page_errors:
                    errors.extend(f"{url_path}: {err}" for err in page_errors)
                print(f"Rendered {out_path.relative_to(ROOT)} ({width}x{height}, errors={len(page_errors)})")

            snap("docs/fork/media/src/social-card.html?variant=og", UI_ASSETS / "og-image.png", 1200, 630)
            snap("docs/fork/media/src/social-card.html?variant=social", MEDIA_DIR / "social-preview.png", 1280, 640)
            snap("ui/weview.html", MEDIA_DIR / "landing.png", 1280, 720, full_page=True)

            browser.close()
    finally:
        srv.terminate()
        srv.wait(timeout=5)

    if errors:
        raise RuntimeError("Console/page errors during render:\n" + "\n".join(errors))


if __name__ == "__main__":
    write_favicon()
    if "--svg-only" not in sys.argv:
        render_pngs()
