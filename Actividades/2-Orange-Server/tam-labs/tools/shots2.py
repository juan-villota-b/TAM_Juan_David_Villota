"""Batch visual checks: desktop, narrow, mobile, and chart interaction."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from playwright.async_api import async_playwright

CHROME = Path.home() / ".cache/ms-playwright/chromium-1248/chrome-linux64/chrome"
OUT = Path("/tmp/opencode/tamlabs/shots")
BASE = "http://127.0.0.1:8013"


async def capture(browser, name: str, width: int, height: int, pages: list[str]) -> None:
    context = await browser.new_context(viewport={"width": width, "height": height})
    page = await context.new_page()
    errors = []
    page.on("pageerror", lambda err: errors.append(str(err)))
    for path in pages:
        slug = path.strip("/") or "home"
        await page.goto(BASE + path, wait_until="networkidle")
        await page.wait_for_timeout(900)
        if slug == "digitos":
            await page.click("#sample")
            await page.wait_for_timeout(1000)
        if slug == "series":
            await page.wait_for_timeout(900)
        await page.screenshot(path=str(OUT / f"{name}-{slug}.png"), full_page=True)
    if errors:
        print(name, "errors:", errors)
    await context.close()


async def interaction(browser) -> None:
    context = await browser.new_context(viewport={"width": 1440, "height": 1000})
    page = await context.new_page()
    await page.goto(BASE + "/series", wait_until="networkidle")
    await page.wait_for_timeout(1200)
    before = await page.evaluate("document.getElementById('origin-label').textContent")

    strip = await page.query_selector("#overview")
    box = await strip.bounding_box()
    start_x = box["x"] + box["width"] * 0.55
    y = box["y"] + box["height"] / 2
    await page.mouse.move(start_x, y)
    await page.mouse.down()
    await page.mouse.move(start_x - 260, y, steps=12)
    await page.mouse.up()
    await page.wait_for_timeout(900)
    after = await page.evaluate("document.getElementById('origin-label').textContent")

    await page.evaluate("document.getElementById('horizon').value = 4; document.getElementById('horizon').dispatchEvent(new Event('input'))")
    await page.wait_for_timeout(900)
    horizon = await page.evaluate("document.getElementById('horizon-label').textContent")
    points = await page.evaluate("Array.from(document.querySelectorAll('.legend-item .val')).map(n => n.textContent)")

    # model toggle
    await page.click(".legend-item")
    await page.wait_for_timeout(300)
    pressed = await page.evaluate("Array.from(document.querySelectorAll('.legend-item')).map(n => n.getAttribute('aria-pressed'))")

    # keyboard on the origin slider
    await page.focus("#origin")
    await page.keyboard.press("ArrowLeft")
    await page.wait_for_timeout(500)
    keyboard = await page.evaluate("document.getElementById('origin-label').textContent")

    await page.screenshot(path=str(OUT / "series-after-drag.png"), full_page=True)
    print(json.dumps({
        "origin_before": before,
        "origin_after_drag": after,
        "horizon": horizon,
        "legend_values": points,
        "pressed": pressed,
        "keyboard": keyboard,
    }, ensure_ascii=False))
    await context.close()


async def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    async with async_playwright() as p:
        browser = await p.chromium.launch(executable_path=str(CHROME), headless=True)
        pages = ["/", "/digitos", "/series", "/modelos"]
        await capture(browser, "d1440", 1440, 1000, pages)
        await capture(browser, "d1280", 1280, 900, ["/series", "/digitos"])
        await capture(browser, "m390", 390, 844, pages)
        await interaction(browser)
        await browser.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
