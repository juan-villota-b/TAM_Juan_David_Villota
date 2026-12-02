"""Capture TAM Labs pages with the Playwright Chromium already on disk."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

from playwright.async_api import async_playwright

CHROME = Path.home() / ".cache/ms-playwright/chromium-1248/chrome-linux64/chrome"
OUT = Path("/tmp/opencode/tamlabs/shots")
BASE = "http://127.0.0.1:8013"


async def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    async with async_playwright() as p:
        browser = await p.chromium.launch(executable_path=str(CHROME), headless=True)
        context = await browser.new_context(viewport={"width": 1440, "height": 1000}, device_scale_factor=1)
        page = await context.new_page()
        messages = []
        page.on("console", lambda msg: messages.append(f"{msg.type}: {msg.text}"))
        page.on("pageerror", lambda err: messages.append(f"pageerror: {err}\n{getattr(err, chr(39)+"stack"+chr(39), "")}"))

        for name, url in (
            ("home", "/"),
            ("digitos", "/digitos"),
            ("series", "/series"),
            ("modelos", "/modelos"),
        ):
            await page.goto(BASE + url, wait_until="networkidle")
            await page.wait_for_timeout(700)
            if name == "digitos":
                await page.click("#sample")
                await page.wait_for_timeout(1200)
            if name == "series":
                await page.wait_for_timeout(1200)
            await page.screenshot(path=str(OUT / f"{name}.png"), full_page=True)
            state = await page.evaluate(
                """() => ({
                    title: document.title,
                    h1: document.querySelector('h1')?.textContent,
                    live: document.getElementById('live-text')?.textContent,
                    rows: document.querySelectorAll('.ledger-row').length,
                    digits: Array.from(document.querySelectorAll('.digit-out b')).map(n => n.textContent),
                    legend: Array.from(document.querySelectorAll('.legend-item')).map(n => n.textContent.trim()),
                    stats: Array.from(document.querySelectorAll('.stat-cell')).map(n => n.textContent.trim()),
                    bars: document.querySelectorAll('.bar-row').length,
                    err: document.getElementById('error')?.hidden === false ? document.getElementById('error')?.textContent : null,
                })"""
            )
            print(name, json.dumps(state, ensure_ascii=False))

        print("console:")
        for message in messages[:40]:
            print(" ", message)

        await browser.close()
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
