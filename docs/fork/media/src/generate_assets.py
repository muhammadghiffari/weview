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

FAVICON_SVG = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64" width="64" height="64" role="img" aria-label="WeView logo"><rect x="1" y="1" width="62" height="62" rx="15" fill="#0d1a24" stroke="#4dd9f2" stroke-opacity=".45" stroke-width="2"/><g fill="none" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"><path d="M17 20c8-9 22-9 30 0" stroke="#f5b84f" stroke-dasharray="1 8.5"/><path d="M15 32h34M25 32v15c0 3-3 4-5.5 3M39 32v12.5c0 4 2.5 6 7 5" stroke="#f3f6fc"/></g></svg>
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

            def demo(url_path: str, out_name: str, width: int, height: int, selector: str | None, wait_ms: int) -> None:
                """Photograph the part of a demo page that shows its content."""
                page = browser.new_page(viewport={"width": width, "height": height})
                page.on("pageerror", lambda e: errors.append(f"{url_path}: pageerror: {e}"))
                page.goto(f"{base_url}/{url_path}", wait_until="load")
                if "pose-fusion" in url_path:
                    page.click("#simulated-only-btn")
                page.add_style_tag(content=".hud { display: none !important; }")
                page.wait_for_timeout(wait_ms)
                target = page.locator(selector) if selector else page
                target.screenshot(path=str(UI_ASSETS / out_name), type="jpeg", quality=82)
                page.close()
                print(f"Rendered ui/assets/{out_name}")

            # The landing page and the card use these, so they come first.
            demo("ui/observatory-3d.html", "demo-observatory-3d.jpg", 1704, 940, "#stage", 9000)
            demo("ui/pose-fusion-weview.html", "demo-pose.jpg", 1368, 632, ".stage", 4000)
            demo("ui/observatory.html", "demo-observatory-2d.jpg", 1280, 720, None, 9000)
            snap("docs/fork/media/src/social-card.html", UI_ASSETS / "og-image.png", 1200, 630)
            snap("docs/fork/media/src/social-card.html", MEDIA_DIR / "social-preview.png", 1280, 640)
            snap("ui/weview.html", MEDIA_DIR / "landing.png", 1280, 960)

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
