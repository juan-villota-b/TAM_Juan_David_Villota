/* Shared helpers: API access, formatting and the live status dot. */
(() => {
  "use strict";

  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

  async function api(path, options = {}) {
    const response = await fetch(path, { cache: "no-store", ...options });
    const type = response.headers.get("content-type") || "";
    const body = type.includes("application/json")
      ? await response.json().catch(() => null)
      : await response.text();
    if (!response.ok) {
      const message = body && body.error ? body.error : `Error ${response.status}`;
      throw new Error(message);
    }
    return body;
  }

  function fmt(value, digits = 2) {
    if (value === null || value === undefined || Number.isNaN(value)) return "—";
    return new Intl.NumberFormat("es-CO", {
      minimumFractionDigits: digits,
      maximumFractionDigits: digits,
    }).format(value);
  }

  function int(value) {
    return new Intl.NumberFormat("es-CO", { maximumFractionDigits: 0 }).format(value);
  }

  function debounce(fn, wait) {
    let timer = null;
    return (...args) => {
      clearTimeout(timer);
      timer = setTimeout(() => fn(...args), wait);
    };
  }

  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  function svg(tag, attrs = {}) {
    const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
    return node;
  }

  function cssVar(name) {
    return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  }

  // Formula blocks: the page ships KaTeX only where the math is explained.
  function renderMath() {
    if (!window.katex) return;
    for (const node of $$("[data-tex]")) {
      try {
        window.katex.render(node.dataset.tex, node, {
          displayMode: node.dataset.display !== "inline",
          throwOnError: false,
        });
      } catch {
        node.textContent = node.dataset.tex;
      }
    }
  }
  renderMath();

  // Live status: /health is cheap and tells the visitor the server is reachable.
  const live = $("#live");
  const liveText = $("#live-text");
  async function ping() {
    if (!live) return;
    const started = performance.now();
    try {
      const response = await fetch("health", { cache: "no-store" });
      if (!response.ok) throw new Error(String(response.status));
      const ms = Math.max(1, Math.round(performance.now() - started));
      live.dataset.state = "up";
      liveText.textContent = `en línea · ${ms} ms`;
    } catch {
      live.dataset.state = "down";
      liveText.textContent = "sin conexión";
    }
  }
  ping();
  setInterval(ping, 30000);

  window.TAM = { $, $$, api, fmt, int, debounce, el, svg, cssVar, renderMath };
})();
