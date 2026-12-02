(() => {
  "use strict";
  const { $, api, fmt, int, el, svg, cssVar, debounce } = window.TAM;

  const LABEL = {
    dnn: "DNN (densa)",
    rnn: "RNN",
    lstm: "LSTM",
    gru: "GRU",
    ridge: "Lineal (ridge)",
    harmonic: "Armónico (ω fija)",
  };
  const COLORS = {
    dnn: cssVar("--rust"),
    rnn: cssVar("--petrol"),
    lstm: cssVar("--plum"),
    gru: cssVar("--teal"),
    ridge: cssVar("--accent"),
    harmonic: cssVar("--ochre"),
    ink: cssVar("--ink"),
    muted: cssVar("--muted"),
    rule: cssVar("--rule"),
    rule2: cssVar("--rule-2"),
    accent: cssVar("--accent"),
    panel: cssVar("--panel"),
  };

  const state = {
    datasets: [],
    ds: null,
    values: [],
    clean: [],
    labels: [],
    origin: 0,
    window: 0,
    nativeWindow: 0,
    nativeHorizon: 0,
    horizon: 14,
    mode: "direct",
    scale: "linear",
    target: "observed",
    noiseSigma: 0,
    forecast: null,
    backtest: null,
    active: new Set(),
    params: null,
    request: null,
    dataRequest: null,
    backtestRequest: null,
  };

  const detailHost = $("#detail");
  const detailSvg = $("#detail-svg");
  const overviewHost = $("#overview");
  const overviewSvg = $("#overview-svg");
  const originInput = $("#origin");
  const windowInput = $("#window");
  const horizonInput = $("#horizon");
  const originLabel = $("#origin-label");
  const windowLabel = $("#window-label");
  const horizonLabel = $("#horizon-label");
  const compareHost = $("#compare-table");
  const compareSummary = $("#compare-summary");
  const legendHost = $("#legend");
  const statsHost = $("#stats");
  const titleHost = $("#chart-title");
  const synthPanel = $("#synth-panel");
  const modeSeg = $("#mode-seg");
  const scaleSeg = $("#scale-seg");
  const recursiveSection = $("#recursive-section");
  const recSvg = $("#rec-svg");
  const recChart = $("#rec-chart");
  const recTitle = $("#rec-title");
  const modeHint = $("#mode-hint");

  const PARAM_INPUTS = {
    amp: $("#p-amp"),
    period: $("#p-period"),
    phase: $("#p-phase"),
    noise: $("#p-noise"),
    offset: $("#p-offset"),
  };
  const PARAM_LABELS = {
    amp: $("#v-amp"),
    period: $("#v-period"),
    phase: $("#v-phase"),
    noise: $("#v-noise"),
    offset: $("#v-offset"),
  };

  /* ---------- models and params ---------- */

  function availableModels(ds) {
    if (!ds) return [];
    const ids = ((ds.models || []).map((m) => m.id));
    ids.push("ridge");
    if ((ds.base_period || 0) > 0 || ds.synthetic) ids.push("harmonic");
    return ids;
  }

  function clampWindow(value) {
    const supported = state.ds && state.ds.windows;
    if (supported && supported.length) {
      return supported.reduce(
        (best, window) => (Math.abs(window - value) < Math.abs(best - value) ? window : best),
        supported[0]
      );
    }
    return Math.max(8, Math.min(64, Math.round(value)));
  }

  function syncWindowUI() {
    windowInput.min = "8";
    windowInput.max = "64";
    windowInput.value = String(state.window);
    windowLabel.textContent = `· ${state.window} pts`;
    const lede = $("#w-lede");
    if (lede) lede.textContent = String(state.window);
    const prose = $("#w-prose");
    if (prose) prose.textContent = String(state.window);
  }

  function recursiveMax() {
    if (!state.ds || !state.values.length) return 1;
    return Math.max(1, Math.min(400, state.values.length - 1 - state.origin));
  }

  function modeMax() {
    if (!state.ds) return 1;
    return state.mode === "direct" ? state.ds.horizon : recursiveMax();
  }

  function syncHorizon(preferred) {
    if (!state.ds) return;
    if (preferred !== undefined) state.horizon = preferred;
    const max = modeMax();
    state.horizon = Math.max(1, Math.min(max, state.horizon));
    horizonInput.min = "1";
    horizonInput.max = String(max);
    horizonInput.value = String(state.horizon);
    horizonLabel.textContent = `· ${state.horizon} pasos`;
    const directHorizon = state.mode === "direct" ? state.horizon : (state.ds.horizon || state.horizon);
    const prose = $("#h-prose");
    if (prose) prose.textContent = String(directHorizon);
    const note = $("#h-note");
    if (note) note.textContent = String(directHorizon);
  }

  function syncModeUI() {
    for (const button of modeSeg.querySelectorAll("button")) {
      button.setAttribute("aria-pressed", String(button.dataset.mode === state.mode));
    }
    if (modeHint) {
      modeHint.textContent = state.mode === "recursive"
        ? "En recursivo no hay banda: el error se mide contra el futuro conocido."
        : "El área sombreada del gráfico es la banda del 80 % del modelo lineal.";
    }
  }

  function syncScaleUI() {
    for (const button of scaleSeg.querySelectorAll("button")) {
      button.setAttribute("aria-pressed", String(button.dataset.scale === state.scale));
    }
  }

  function paramString() {
    const p = state.params;
    if (!p) return "";
    const q = new URLSearchParams({
      amp: String(p.amp),
      period: String(p.period),
      phase: String(p.phase),
      noise: String(p.noise),
      offset: String(p.offset),
      seed: String(p.seed),
    });
    return q.toString();
  }

  function paramsPayload() {
    return state.ds && state.ds.synthetic ? { ...state.params } : undefined;
  }

  function updateParamLabels() {
    const p = state.params;
    if (!p) return;
    PARAM_LABELS.amp.textContent = fmt(p.amp, 1);
    PARAM_LABELS.period.textContent = `${fmt(p.period, 0)} pts`;
    PARAM_LABELS.phase.textContent = fmt(p.phase, 2);
    PARAM_LABELS.noise.textContent = fmt(p.noise, 2);
    PARAM_LABELS.offset.textContent = fmt(p.offset, 1);
  }

  function applyRanges(ds) {
    const ranges = ds.ranges || {};
    const setRange = (input, range, step) => {
      if (!range) return;
      input.min = String(range[0]);
      input.max = String(range[1]);
      input.step = String(step);
    };
    setRange(PARAM_INPUTS.amp, ranges.amp, 0.1);
    setRange(PARAM_INPUTS.period, ranges.period, 1);
    setRange(PARAM_INPUTS.phase, ranges.phase, 0.05);
    setRange(PARAM_INPUTS.noise, ranges.noise, 0.01);
    setRange(PARAM_INPUTS.offset, ranges.offset, 0.1);
  }

  function syncParamInputs() {
    const p = state.params;
    if (!p) return;
    PARAM_INPUTS.amp.value = String(p.amp);
    PARAM_INPUTS.period.value = String(p.period);
    PARAM_INPUTS.phase.value = String(p.phase);
    PARAM_INPUTS.noise.value = String(p.noise);
    PARAM_INPUTS.offset.value = String(p.offset);
    updateParamLabels();
  }

  function readParamInputs() {
    const p = {};
    for (const [key, input] of Object.entries(PARAM_INPUTS)) {
      p[key] = Number(input.value);
    }
    p.seed = state.params.seed;
    return p;
  }

  /* ---------- data ---------- */

  async function init() {
    try {
      state.datasets = await api("api/series");
    } catch (error) {
      titleHost.textContent = "No se pudo cargar el catálogo de series.";
      return;
    }
    const seg = $("#dataset-seg");
    seg.textContent = "";
    const names = { pasajeros: "Pasajeros", sintetica: "Sintética" };
    for (const ds of state.datasets) {
      const button = el("button", "", names[ds.id] || ds.name);
      button.type = "button";
      button.dataset.id = ds.id;
      button.setAttribute("aria-pressed", "false");
      button.addEventListener("click", () => select(ds.id));
      seg.append(button);
    }
    select((state.datasets.find((ds) => ds.id === "sintetica") || state.datasets[0]).id);
  }

  async function select(id) {
    const summary = state.datasets.find((ds) => ds.id === id);
    if (!summary) return;
    state.ds = summary;
    state.active = new Set(availableModels(summary));
    state.window = Number(summary.window) || 32;
    state.nativeWindow = summary.native_window || summary.window;
    state.nativeHorizon = summary.native_horizon || summary.horizon;
    state.target = summary.target || (summary.synthetic ? "clean" : "observed");
    state.noiseSigma = summary.noise_sigma || 0;
    state.clean = [];
    syncWindowUI();
    for (const button of document.querySelectorAll("#dataset-seg button")) {
      button.setAttribute("aria-pressed", String(button.dataset.id === id));
    }
    titleHost.textContent = "Cargando…";
    // Clear the previous dataset immediately: the old comparison table and
    // bars must not look like results of the newly selected series.
    state.forecast = null;
    state.backtest = null;
    recursiveSection.hidden = true;
    if (compareHost) compareHost.textContent = "";
    if (compareSummary) compareSummary.textContent = "";
    const staleBars = $("#backtest-bars");
    if (staleBars) staleBars.textContent = "";
    const staleMeta = $("#bt-meta");
    if (staleMeta) staleMeta.textContent = "";
    const staleError = $("#error-svg");
    if (staleError) staleError.textContent = "";
    legendHost.textContent = "";
    statsHost.textContent = "";

    state.params = summary.synthetic ? { ...summary.defaults } : null;
    synthPanel.hidden = !summary.synthetic;
    if (summary.synthetic) applyRanges(summary);
    await loadData();
    if (!state.ds) return;

    state.mode = "direct";
    state.scale = "linear";
    syncModeUI();
    syncScaleUI();

    const meta = state.ds;
    state.window = meta.window;
    state.nativeWindow = meta.native_window || meta.window;
    state.nativeHorizon = meta.native_horizon || meta.horizon;
    state.target = meta.target || (meta.synthetic ? "clean" : "observed");
    state.noiseSigma = meta.noise_sigma || 0;
    syncWindowUI();
    state.origin = Math.round(meta.split + (state.values.length - 1 - meta.split) / 2);
    originInput.min = String(Math.max(meta.split, state.window - 1));
    originInput.max = String(state.values.length - 1);
    originInput.value = String(state.origin);
    syncHorizon(meta.horizon);
    originLabel.textContent = `· ${state.labels[state.origin] || state.origin}`;
    $("#w-lede").textContent = String(meta.window);
    $("#w-prose").textContent = String(meta.window);
    $("#h-prose").textContent = String(meta.horizon);
    $("#h-note").textContent = String(meta.horizon);
    $("#w-synth").textContent = meta.windows && meta.windows.length
      ? meta.windows.join(", ")
      : String(meta.native_window || meta.window);
    $("#source-line").textContent = `Fuente: ${meta.source}`;
    if (meta.synthetic) {
      applyRanges(meta);
      syncParamInputs();
    }

    state.forecast = null;
    state.backtest = null;
    recursiveSection.hidden = true;
    if (compareHost) compareHost.textContent = "";
    if (compareSummary) compareSummary.textContent = "";
    const bars = $("#backtest-bars");
    if (bars) bars.textContent = "";
    const btMeta = $("#bt-meta");
    if (btMeta) btMeta.textContent = "";
    const errorSvg = $("#error-svg");
    if (errorSvg) errorSvg.textContent = "";
    renderMeta();
    renderLegend();
    renderAll();
    // Sequential: the ridge interval lives in the backtest, so the forecast
    // must see it cached.
    await loadBacktest();
    await loadForecast();
  }

  async function loadData() {
    if (!state.ds) return;
    if (state.dataRequest) state.dataRequest.abort();
    state.dataRequest = new AbortController();
    const query = `&window=${state.window}${state.ds.synthetic ? `&${paramString()}` : ""}`;
    try {
      const data = await api(`api/series/data?id=${encodeURIComponent(state.ds.id)}${query}`, {
        signal: state.dataRequest.signal,
      });
      state.values = data.values || [];
      state.clean = data.clean || [];
      state.labels = data.labels || [];
      state.ds = data.meta;
      state.active = new Set(availableModels(state.ds));
    } catch (error) {
      if (error.name !== "AbortError") titleHost.textContent = error.message;
    }
  }

  async function loadForecast() {
    if (!state.ds || !state.values.length) return;
    if (state.request) state.request.abort();
    state.request = new AbortController();
    const mode = state.mode;
    titleHost.classList.add("is-loading");
    try {
      const forecast = await api("api/series/forecast", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          dataset: state.ds.id,
          origin: state.origin,
          window: state.window,
          horizon: state.horizon,
          mode: state.mode,
          params: paramsPayload(),
        }),
        signal: state.request.signal,
      });
      if (mode !== state.mode) return;
      state.forecast = forecast;
      renderAll();
    } catch (error) {
      if (error.name !== "AbortError") {
        titleHost.textContent = `No se pudo pronosticar: ${error.message}`;
      }
    } finally {
      titleHost.classList.remove("is-loading");
    }
  }

  async function loadBacktest() {
    if (!state.ds) return;
    if (state.backtestRequest) state.backtestRequest.abort();
    state.backtestRequest = new AbortController();
    const id = state.ds.id;
    const window = state.window;
    const horizon = state.horizon;
    const query = `&window=${window}&h=${horizon}${state.ds.synthetic ? `&${paramString()}` : ""}`;
    try {
      const backtest = await api(
        `api/series/backtest?id=${encodeURIComponent(id)}${query}`,
        { signal: state.backtestRequest.signal }
      );
      if (state.ds.id !== id || state.window !== window || state.horizon !== horizon) return;
      state.backtest = backtest;
      renderBacktest();
    } catch (error) {
      if (error.name === "AbortError") return;
      $("#bt-meta").textContent = `Backtest no disponible: ${error.message}`;
    }
  }

  const queueForecast = debounce(loadForecast, 70);
  const queueRecursive = debounce(loadForecast, 220);
  const queueFetch = () => (state.mode === "recursive" ? queueRecursive() : queueForecast());
  const queueSynthetic = debounce(async () => {
    if (!state.ds || !state.ds.synthetic) return;
    await loadData();
    renderMeta();
    renderAll();
    await loadBacktest();
    await loadForecast();
  }, 220);
  const queueBacktest = debounce(loadBacktest, 260);
  const queueWindow = debounce(async () => {
    if (!state.ds) return;
    await loadData();
    if (!state.ds) return;
    state.origin = clampOrigin(state.origin);
    originInput.value = String(state.origin);
    originLabel.textContent = `· ${state.labels[state.origin] || state.origin}`;
    renderMeta();
    renderLegend();
    renderAll();
    await loadBacktest();
    await loadForecast();
  }, 260);

  /* ---------- helpers ---------- */

  function extent() {
    if (!state.ds) return [0, 1];
    return [Math.max(state.ds.split, state.window - 1), state.values.length - 1];
  }

  function clampOrigin(value) {
    const [lo, hi] = extent();
    return Math.max(lo, Math.min(hi, Math.round(value)));
  }

  function shortLabel(label) {
    if (!label) return "";
    return label.length > 7 ? label.slice(0, 7) : label;
  }

  function decimals() {
    const { values } = state;
    if (!values.length) return 1;
    const sample = values.slice(-60);
    const span = Math.max(...sample) - Math.min(...sample);
    return span < 12 ? 1 : 0;
  }

  function digitsFor(value) {
    return Math.abs(value) >= 100 ? 0 : decimals();
  }

  function widthOf(host) {
    return Math.max(280, host.clientWidth - 20);
  }

  function ticks(min, max, count) {
    const out = [];
    for (let i = 0; i <= count; i += 1) out.push(min + ((max - min) * i) / count);
    return out;
  }

  /* ---------- overview strip ---------- */

  let overviewGeometry = null;

  function renderOverview() {
    const { values, ds, origin } = state;
    if (!ds || !values.length) return;
    const w = widthOf(overviewHost);
    const h = 64;
    const pad = 6;
    overviewSvg.setAttribute("width", w);
    overviewSvg.setAttribute("height", h);
    overviewSvg.setAttribute("viewBox", `0 0 ${w} ${h}`);
    overviewSvg.textContent = "";

    const [split] = extent();
    const start = Math.max(0, split - 45);
    const end = values.length - 1;
    const x = (i) => pad + ((w - pad * 2) * (i - start)) / Math.max(1, end - start);
    const lo = Math.min(...values.slice(start));
    const hi = Math.max(...values.slice(start));
    const y = (v) => h - pad - ((h - pad * 2 - 8) * (v - lo)) / Math.max(1e-9, hi - lo);

    overviewGeometry = { start, end, x, w, pad };

    overviewSvg.append(svg("rect", {
      x: x(split), y: 0, width: Math.max(1, x(end) - x(split)), height: h - 8,
      fill: COLORS.accent, opacity: "0.045",
    }));

    let d = "";
    for (let i = start; i <= end; i += 1) {
      d += `${i === start ? "M" : "L"}${x(i).toFixed(2)},${y(values[i]).toFixed(2)}`;
    }
    overviewSvg.append(svg("path", { d, fill: "none", stroke: COLORS.rule2, "stroke-width": "1" }));

    const bandStart = Math.max(start, origin - ds.window + 1);
    const bandX = x(bandStart);
    const bandW = Math.max(2, x(origin) - bandX);
    overviewSvg.append(svg("rect", {
      x: bandX, y: 2, width: bandW, height: h - 12,
      fill: COLORS.accent, opacity: "0.16", rx: "1",
    }));
    overviewSvg.append(svg("rect", {
      x: bandX, y: 2, width: bandW, height: h - 12,
      fill: "none", stroke: COLORS.accent, "stroke-width": "1", rx: "1",
    }));
    overviewSvg.append(svg("line", {
      x1: x(origin), x2: x(origin), y1: 0, y2: h - 8,
      stroke: COLORS.accent, "stroke-width": "1", "stroke-dasharray": "3 3",
    }));
    const caption = svg("text", {
      x: pad, y: h - 1, fill: COLORS.muted, "font-size": "9",
      "font-family": "Plex Mono, monospace",
    });
    caption.textContent = "arrastrá la franja para mover la ventana";
    overviewSvg.append(caption);
  }

  /* ---------- detail chart ---------- */

  function renderDetail() {
    const { values, labels, ds, origin, horizon, forecast } = state;
    if (!ds || !values.length) return;
    const observed = values;
    const clean = state.clean && state.clean.length === values.length ? state.clean : values;
    const separated = state.target === "clean" && state.clean.length === values.length;
    const w = widthOf(detailHost);
    const h = Math.max(300, Math.min(380, Math.round(w * 0.36)));
    const margin = { left: 52, right: 14, top: 18, bottom: 26 };
    detailSvg.setAttribute("width", w);
    detailSvg.setAttribute("height", h);
    detailSvg.setAttribute("viewBox", `0 0 ${w} ${h}`);
    detailSvg.textContent = "";

    const xMin = Math.max(0, origin - Math.round(ds.window * 2.1) - 6);
    const xMax = Math.min(values.length - 1, origin + Math.max(horizon + 8, Math.round(ds.window * 0.9)));
    const xs = (i) => margin.left + ((w - margin.left - margin.right) * (i - xMin)) / Math.max(1, xMax - xMin);

    let lo = Infinity;
    let hi = -Infinity;
    for (let i = xMin; i <= xMax; i += 1) {
      lo = Math.min(lo, observed[i]);
      hi = Math.max(hi, observed[i]);
      if (separated) {
        lo = Math.min(lo, clean[i]);
        hi = Math.max(hi, clean[i]);
      }
    }
    if (forecast) {
      for (const model of forecast.models) {
        if (!state.active.has(model.id)) continue;
        for (const v of model.pred) {
          lo = Math.min(lo, v);
          hi = Math.max(hi, v);
        }
      }
      if (forecast.actual) {
        for (const v of forecast.actual) {
          lo = Math.min(lo, v);
          hi = Math.max(hi, v);
        }
      }
      if (forecast.interval) {
        for (const v of forecast.interval.low) lo = Math.min(lo, v);
        for (const v of forecast.interval.high) hi = Math.max(hi, v);
      }
    }
    const padY = Math.max(0.5, (hi - lo) * 0.1);
    lo -= padY;
    hi += padY;
    const ys = (v) => margin.top + ((h - margin.top - margin.bottom) * (hi - v)) / Math.max(1e-9, hi - lo);

    detailSvg.append(svg("rect", {
      x: xs(origin), y: margin.top,
      width: Math.max(0, w - margin.right - xs(origin)),
      height: h - margin.top - margin.bottom,
      fill: COLORS.ink, opacity: "0.03",
    }));

    const yTicks = ticks(lo, hi, 4);
    for (const value of yTicks) {
      const y = ys(value);
      detailSvg.append(svg("line", {
        x1: margin.left, x2: w - margin.right, y1: y, y2: y,
        stroke: COLORS.rule, "stroke-width": "1",
      }));
      const label = svg("text", {
        x: margin.left - 8, y: y + 3.5, "text-anchor": "end",
        fill: COLORS.muted, "font-size": "10", "font-family": "Plex Mono, monospace",
      });
      label.textContent = fmt(value, digitsFor(value));
      detailSvg.append(label);
    }

    const xTickCount = w < 520 ? 3 : 5;
    const narrow = xMax - xMin <= 200;
    let previous = "";
    for (const t of ticks(xMin, xMax, xTickCount)) {
      const index = Math.round(t);
      const raw = labels[index] || "";
      const text = raw.length === 10 && narrow ? raw.slice(5) : shortLabel(raw);
      if (text === previous) continue;
      previous = text;
      const label = svg("text", {
        x: xs(index), y: h - 7, "text-anchor": "middle",
        fill: COLORS.muted, "font-size": "10", "font-family": "Plex Mono, monospace",
      });
      label.textContent = text;
      detailSvg.append(label);
    }

    const bandStart = origin - ds.window + 1;
    detailSvg.append(svg("rect", {
      x: xs(bandStart), y: margin.top,
      width: Math.max(2, xs(origin) - xs(bandStart)),
      height: h - margin.top - margin.bottom,
      fill: COLORS.accent, opacity: "0.07",
    }));
    detailSvg.append(svg("line", {
      x1: xs(bandStart), x2: xs(bandStart), y1: margin.top, y2: h - margin.bottom,
      stroke: COLORS.accent, "stroke-width": "1", opacity: "0.55",
    }));
    detailSvg.append(svg("line", {
      x1: xs(origin), x2: xs(origin), y1: margin.top, y2: h - margin.bottom,
      stroke: COLORS.accent, "stroke-width": "1", "stroke-dasharray": "4 3",
    }));

    if (forecast && forecast.interval && state.active.has("ridge")) {
      const n = forecast.interval.low.length;
      let d = "";
      for (let i = 0; i < n; i += 1) {
        d += `${i === 0 ? "M" : "L"}${xs(origin + 1 + i).toFixed(2)},${ys(forecast.interval.high[i]).toFixed(2)}`;
      }
      for (let i = n - 1; i >= 0; i -= 1) {
        d += `L${xs(origin + 1 + i).toFixed(2)},${ys(forecast.interval.low[i]).toFixed(2)}`;
      }
      d += "Z";
      detailSvg.append(svg("path", {
        d, fill: COLORS.ridge, opacity: "0.07",
        stroke: COLORS.ridge, "stroke-width": "0.8", "stroke-opacity": "0.35",
        "stroke-dasharray": "3 3",
      }));
    }

    if (separated) {
      for (let i = xMin; i <= xMax; i += 1) {
        detailSvg.append(svg("circle", {
          cx: xs(i).toFixed(2), cy: ys(observed[i]).toFixed(2), r: "1.15",
          fill: COLORS.muted, opacity: "0.5",
        }));
      }
    }
    let d = "";
    const lineValues = separated ? clean : observed;
    for (let i = xMin; i <= xMax; i += 1) {
      d += `${i === xMin ? "M" : "L"}${xs(i).toFixed(2)},${ys(lineValues[i]).toFixed(2)}`;
    }
    detailSvg.append(svg("path", {
      d, fill: "none", stroke: COLORS.ink, "stroke-width": "1.7",
      "stroke-linejoin": "round", "stroke-linecap": "round",
    }));

    if (forecast && forecast.actual && forecast.actual.length) {
      let da = "";
      for (let i = 0; i < forecast.actual.length; i += 1) {
        const px = xs(forecast.actual_start + i);
        const py = ys(forecast.actual[i]);
        da += `${i === 0 ? "M" : "L"}${px.toFixed(2)},${py.toFixed(2)}`;
      }
      detailSvg.append(svg("path", {
        d: da, fill: "none", stroke: COLORS.ink, "stroke-width": "1.4",
        "stroke-dasharray": "2 3", opacity: "0.75",
      }));
      if (separated && forecast.observed && forecast.observed.length) {
        for (let i = 0; i < forecast.observed.length; i += 1) {
          detailSvg.append(svg("circle", {
            cx: xs(forecast.actual_start + i).toFixed(2),
            cy: ys(forecast.observed[i]).toFixed(2),
            r: "1.1", fill: COLORS.muted, opacity: "0.5",
          }));
        }
      }
    }

    if (forecast) {
      for (const model of forecast.models) {
        if (!state.active.has(model.id)) continue;
        let dm = "";
        for (let i = 0; i < model.pred.length; i += 1) {
          const px = xs(origin + 1 + i);
          const py = ys(model.pred[i]);
          dm += `${i === 0 ? "M" : "L"}${px.toFixed(2)},${py.toFixed(2)}`;
        }
        detailSvg.append(svg("path", {
          d: dm, fill: "none", stroke: COLORS[model.id], "stroke-width": model.id === "ridge" ? "2" : "1.7",
          "stroke-linejoin": "round", "stroke-linecap": "round",
        }));
      }
    }

    detailSvg.append(svg("circle", {
      cx: xs(origin), cy: ys(values[origin]), r: "3",
      fill: COLORS.panel, stroke: COLORS.ink, "stroke-width": "1.6",
    }));

    const unit = svg("text", {
      x: margin.left, y: 11, fill: COLORS.muted, "font-size": "9.5",
      "font-family": "Plex Mono, monospace", "letter-spacing": "0.06em",
    });
    unit.textContent = (ds.unit || "").toUpperCase();
    detailSvg.append(unit);

    titleHost.textContent = "";
    titleHost.append(document.createTextNode(ds.name));
    titleHost.append(el("small", "", `ventana ${ds.window} puntos · origen ${labels[origin]} · ${horizon} pasos · ${state.mode === "recursive" ? "recursivo" : "directo"}`));

    detailSvg.setAttribute(
      "aria-label",
      `${ds.name}. Ventana de ${ds.window} puntos que termina en ${labels[origin]}. ` +
        `${separated ? "La línea es la coseno limpia y los puntos la observación con ruido. " : ""}` +
        `Pronóstico ${state.mode === "recursive" ? "recursivo" : "directo"} a ${horizon} pasos.`
    );
  }

  /* ---------- legend, stats, meta ---------- */

  function renderAll() {
    renderOverview();
    renderDetail();
    renderLegend();
    renderStats();
    renderRecursive();
    if (state.backtest) renderCompare(state.backtest);
  }

  function maeFor(model) {
    return model.mae === null || model.mae === undefined ? null : model.mae;
  }

  function renderLegend() {
    legendHost.textContent = "";
    const forecast = state.forecast;
    const byId = new Map();
    if (forecast) for (const model of forecast.models) byId.set(model.id, model);

    for (const id of availableModels(state.ds)) {
      if (!LABEL[id]) continue;
      const item = el("button", "legend-item");
      item.type = "button";
      item.setAttribute("aria-pressed", String(state.active.has(id)));
      item.style.color = COLORS[id];
      item.append(el("i"));
      const name = el("span", "", LABEL[id]);
      name.style.color = "var(--ink-2)";
      item.append(name);
      const model = byId.get(id);
      const value = model ? maeFor(model) : null;
      if (value !== null) {
        const badge = el("span", "val", `MAE aquí ${fmt(value, 2)}`);
        badge.style.color = "var(--muted)";
        item.append(badge);
      }
      item.addEventListener("click", () => {
        if (state.active.has(id)) {
          if (state.active.size === 1) return;
          state.active.delete(id);
        } else {
          state.active.add(id);
        }
        renderLegend();
        renderDetail();
        renderStats();
      });
      legendHost.append(item);
    }
  }

  function lastError(model) {
    const forecast = state.forecast;
    if (!forecast || !forecast.actual || !model.pred) return null;
    const n = Math.min(forecast.actual.length, model.pred.length);
    if (!n) return null;
    return Math.abs(forecast.actual[n - 1] - model.pred[n - 1]);
  }

  function renderStats() {
    statsHost.textContent = "";
    const { forecast, ds, horizon, origin, labels } = state;
    let best = null;
    if (forecast) {
      for (const model of forecast.models) {
        if (!state.active.has(model.id) || model.mae === null || model.mae === undefined) continue;
        if (!best || model.mae < best.mae) best = model;
      }
    }
    const finalError = best && state.mode === "recursive" ? lastError(best) : null;
    const cells = [
      {
        k: "Mejor en esta ventana",
        v: best ? LABEL[best.id] : "—",
        color: best ? COLORS[best.id] : null,
        swatch: true,
      },
      {
        k: `MAE vs ${state.target === "clean" ? "coseno" : "observación"} · ${horizon} pasos`,
        v: best ? `${fmt(best.mae, 2)} ${ds.unit}` : "sin datos futuros",
      },
    ];
    if (state.noiseSigma > 0) {
      cells.push({ k: "Ruido σ", v: fmt(state.noiseSigma, 2) });
    }
    if (state.mode === "recursive") {
      cells.push({
        k: "Error final (mejor)",
        v: finalError === null ? "—" : `${fmt(finalError, 2)} ${ds.unit}`,
      });
    }
    cells.push({ k: "Origen", v: labels[origin] || String(origin) });
    if (state.mode !== "recursive") {
      cells.push({ k: "Ventana", v: `${ds.window} puntos` });
    }
    for (const cell of cells) {
      const node = el("div", "stat-cell");
      const k = el("div", "k");
      if (cell.swatch) {
        const swatch = el("i");
        swatch.style.background = cell.color || "var(--rule-2)";
        k.append(swatch);
      }
      k.append(document.createTextNode(cell.k));
      node.append(k, el("div", "v", cell.v));
      statsHost.append(node);
    }
  }

  function renderMeta() {
    const ds = state.ds;
    if (!ds) return;
    const host = $("#dataset-meta");
    host.textContent = "";
    const models = ds.models || [];
    const dnn = models.find((m) => m.id === "dnn") || models[0] || null;
    const period = ds.base_period || ds.period || 0;
    const items = [
      ["Puntos", int(ds.points)],
      ["Objetivo", ds.target === "clean" ? "coseno limpia" : "observación"],
      ["Ventana", `${ds.window} pasos`],
      ["Ventanas con red", ds.windows && ds.windows.length ? ds.windows.join(", ") : "solo la nativa"],
      ["Ventana nativa", `${ds.native_window || ds.window} pasos`],
      ["Horizonte nativo", `${ds.native_horizon || ds.horizon} pasos`],
      ["Ruido σ", ds.noise_sigma ? fmt(ds.noise_sigma, 2) : "—"],
      ["Período", period > 0 ? `${fmt(period, 0)} pasos` : "—"],
      ["Armónico", "4 parámetros"],
      ["Prueba", ds.synthetic ? `desde ${ds.split}` : `desde ${state.labels[ds.split] || ds.split}`],
      ["Parámetros DNN", dnn ? int(dnn.params || 0) : "—"],
      ["MAE DNN offline", dnn && dnn.test_mae !== undefined ? fmt(dnn.test_mae, 2) : "—"],
      ["Épocas offline", dnn && dnn.epochs ? int(dnn.epochs) : "—"],
    ];
    for (const [key, value] of items) {
      const box = el("div");
      box.append(el("dt", "", key), el("dd", "", value));
      host.append(box);
    }
  }

  /* ---------- backtest ---------- */

  function renderBacktest() {
    const bt = state.backtest;
    if (!bt) return;
    const host = $("#backtest-bars");
    host.textContent = "";
    const shown = bt.models.filter((model) => model.id !== "naive");
    const max = Math.max(...shown.map((m) => m.mae), 1e-9);
    for (const model of shown) {
      const row = el("div", "bar-row");
      const name = el("div");
      const swatch = el("span", "swatch");
      swatch.style.background = COLORS[model.id];
      name.append(swatch, document.createTextNode(LABEL[model.id] || model.name));
      const track = el("div", "bar-track");
      const fill = el("div", "bar-fill");
      fill.style.width = `${Math.max(1.5, (model.mae / max) * 100)}%`;
      fill.style.background = COLORS[model.id] || "var(--ink-2)";
      track.append(fill);
      const params = el("div", "num par", model.params > 0 ? int(model.params) : "—");
      const value = el("div", "num", `${fmt(model.mae, 2)}`);
      row.append(name, track, params, value);
      row.title = `RMSE ${fmt(model.rmse, 2)} · MASE ${fmt(model.mase, 2)} · skill ${fmt(model.skill * 100, 1)} % · MAE observación ${fmt(model.observed_mae, 2)}`;
      host.append(row);
    }
    const unitText = state.ds.unit ? `MAE en ${state.ds.unit}` : "MAE";
    const targetText = bt.target === "clean" ? "objetivo limpio" : "observación";
    $("#bt-meta").textContent =
      `${bt.origins} orígenes · ventana ${bt.window} · ${targetText} · ${unitText} · ` +
      `backtest calculado en ${fmt(bt.millis, 1)} ms`;
    renderErrorChart(bt);
    renderCompare(bt);
  }

  function renderCompare(bt) {
    if (!compareHost) return;
    const LABELS = {
      preentrenado: "preentrenada",
      reajustado: "reajustada",
      "oráculo": "oráculo",
    };
    compareHost.textContent = "";
    const table = el("table", "table compare-table");
    const thead = el("thead");
    const head = el("tr");
    for (const label of ["Modelo", "Grupo", "Par.", "MAE limpia", "RMSE", "MASE", "Skill", "MAE obs.", "Error/σ", "Lat.", "Épocas"]) {
      head.append(el("th", "", label));
    }
    thead.append(head);
    table.append(thead);

    const forecastById = new Map(
      ((state.forecast && state.forecast.models) || []).map((model) => [model.id, model])
    );
    const tbody = el("tbody");
    const shown = bt.models.filter((model) => model.id !== "naive");
    for (const model of shown) {
      const row = el("tr");
      const name = el("td");
      const swatch = el("span", "swatch");
      swatch.style.background = COLORS[model.id] || "var(--ink-2)";
      name.append(swatch, document.createTextNode(LABEL[model.id] || model.name));
      row.append(name);

      const group = el("td");
      group.append(el("span", "badge", LABELS[model.group] || model.group));
      if (model.uses_period) {
        group.append(document.createTextNode(" "), el("span", "badge", "ω conocida"));
      }
      row.append(group);

      row.append(el("td", "num", model.params ? int(model.params) : "—"));
      row.append(el("td", "num", fmt(model.mae, 2)));
      row.append(el("td", "num", fmt(model.rmse, 2)));
      row.append(el("td", "num", fmt(model.mase, 2)));
      row.append(el("td", "num", `${fmt(model.skill * 100, 1)} %`));
      row.append(el("td", "num", bt.target === "clean" ? fmt(model.observed_mae, 2) : "—"));
      row.append(el("td", "num", bt.noise_sigma > 0 ? fmt(model.noise_ratio, 2) : "—"));
      const current = forecastById.get(model.id);
      row.append(el("td", "num", current ? `${fmt(current.latency_ms, 2)} ms` : "—"));
      row.append(el("td", "num", model.epochs ? int(model.epochs) : "—"));
      tbody.append(row);
    }
    table.append(tbody);
    compareHost.append(table);

    const best = shown[0];
    const bestPre = shown.find((model) => model.group === "preentrenado");
    if (compareSummary && best) {
      compareSummary.textContent =
        `${bt.origins} orígenes · ventana ${bt.window} · ` +
        `${bt.target === "clean" ? "MAE contra coseno limpia" : "MAE contra observación"} · ` +
        `mejor ${LABEL[best.id] || best.name} (${fmt(best.mae, 2)})` +
        (bestPre ? ` · mejor preentrenada ${LABEL[bestPre.id] || bestPre.name} (${fmt(bestPre.mae, 2)})` : "");
    }
  }

  function renderErrorChart(bt) {
    const host = $("#error-chart");
    const chart = $("#error-svg");
    const w = Math.max(240, host.clientWidth - 18);
    const h = 190;
    chart.setAttribute("width", w);
    chart.setAttribute("height", h);
    chart.setAttribute("viewBox", `0 0 ${w} ${h}`);
    chart.textContent = "";

    const margin = { left: 44, right: 10, top: 12, bottom: 24 };
    const n = bt.horizon;
    const shown = bt.models.filter((model) => model.id !== "naive");
    const maxY = Math.max(...shown.flatMap((m) => m.by_horizon), 1e-9) * 1.1;
    const xs = (i) => margin.left + ((w - margin.left - margin.right) * (i - 1)) / Math.max(1, n - 1);
    const ys = (v) => margin.top + ((h - margin.top - margin.bottom) * (maxY - v)) / maxY;

    for (const value of ticks(0, maxY, 3)) {
      const y = ys(value);
      chart.append(svg("line", {
        x1: margin.left, x2: w - margin.right, y1: y, y2: y,
        stroke: COLORS.rule, "stroke-width": "1",
      }));
      const label = svg("text", {
        x: margin.left - 6, y: y + 3.5, "text-anchor": "end",
        fill: COLORS.muted, "font-size": "9.5", "font-family": "Plex Mono, monospace",
      });
      label.textContent = fmt(value, value < 10 ? 1 : 0);
      chart.append(label);
    }

    const step = n > 8 ? 2 : 1;
    for (let i = 1; i <= n; i += 1) {
      if (i !== 1 && i % step !== 0 && i !== n) continue;
      const label = svg("text", {
        x: xs(i), y: h - 8, "text-anchor": "middle",
        fill: COLORS.muted, "font-size": "9.5", "font-family": "Plex Mono, monospace",
      });
      label.textContent = String(i);
      chart.append(label);
    }

    for (const model of shown) {
      let d = "";
      for (let i = 0; i < n; i += 1) {
        d += `${i === 0 ? "M" : "L"}${xs(i + 1).toFixed(2)},${ys(model.by_horizon[i]).toFixed(2)}`;
      }
      chart.append(svg("path", {
        d, fill: "none", stroke: COLORS[model.id] || COLORS.ink,
        "stroke-width": model.id === "ridge" ? "2" : "1.6",
      }));
    }
  }

  /* ---------- recursive error chart ---------- */

  function renderRecursive() {
    const forecast = state.forecast;
    const ready =
      state.mode === "recursive" &&
      forecast &&
      forecast.mode === "recursive" &&
      forecast.actual &&
      forecast.actual.length;
    recursiveSection.hidden = !ready;
    if (!ready) return;

    const n = forecast.actual.length;
    const active = forecast.models.filter(
      (m) => state.active.has(m.id) && m.pred && m.pred.length >= n
    );
    if (!active.length) return;

    const series = active.map((m) => {
      const err = new Array(n);
      for (let i = 0; i < n; i += 1) err[i] = Math.abs(forecast.actual[i] - m.pred[i]);
      return { id: m.id, err };
    });

    const w = Math.max(300, recChart.clientWidth - 20);
    const h = 250;
    recSvg.setAttribute("width", w);
    recSvg.setAttribute("height", h);
    recSvg.setAttribute("viewBox", `0 0 ${w} ${h}`);
    recSvg.textContent = "";

    const margin = { left: 56, right: 14, top: 18, bottom: 28 };
    const log = state.scale === "log";
    const values = series.flatMap((s) => s.err).filter((v) => Number.isFinite(v));
    const sorted = [...values].sort((a, b) => a - b);
    const p5 = sorted.length ? sorted[Math.floor(sorted.length * 0.05)] : 1e-3;
    const floor = Math.max(1e-5, p5 * 0.6);
    const maxVal = Math.max(floor * 10, ...values) * 1.12;
    const top = log ? Math.log10(maxVal) : maxVal;
    const bottom = log ? Math.log10(floor) : 0;
    const project = (v) => (log ? Math.log10(Math.max(floor, v)) : v);
    const ys = (v) =>
      margin.top +
      ((h - margin.top - margin.bottom) * (top - project(v))) / Math.max(1e-9, top - bottom);
    const xs = (step) =>
      margin.left + ((w - margin.left - margin.right) * (step - 1)) / Math.max(1, n - 1);

    const smooth = n > 80 ? Math.max(3, Math.round(n / 50)) : 1;
    const smoothed = (err) => {
      if (smooth === 1) return err;
      const out = new Array(n);
      let sum = 0;
      for (let i = 0; i < n; i += 1) {
        sum += err[i];
        if (i >= smooth) sum -= err[i - smooth];
        out[i] = sum / Math.min(i + 1, smooth);
      }
      return out;
    };

    const yTicks = [];
    if (log) {
      for (let i = 0; i <= 4; i += 1) {
        yTicks.push(Math.pow(10, bottom + ((top - bottom) * i) / 4));
      }
    } else {
      yTicks.push(...ticks(0, maxVal, 4));
    }
    for (const value of yTicks) {
      const y = ys(value);
      recSvg.append(svg("line", {
        x1: margin.left, x2: w - margin.right, y1: y, y2: y,
        stroke: COLORS.rule, "stroke-width": "1",
      }));
      const label = svg("text", {
        x: margin.left - 8, y: y + 3.5, "text-anchor": "end",
        fill: COLORS.muted, "font-size": "9.5", "font-family": "Plex Mono, monospace",
      });
      label.textContent = value === 0 ? "0" : fmt(value, value < 1 ? 3 : value < 10 ? 1 : 0);
      recSvg.append(label);
    }

    const step = Math.max(1, Math.floor(n / (w < 520 ? 4 : 7)));
    const shown = new Set([n]);
    for (let i = 1; i <= n; i += step) shown.add(i);
    for (const i of shown) {
      const label = svg("text", {
        x: xs(i), y: h - 8, "text-anchor": "middle",
        fill: COLORS.muted, "font-size": "9.5", "font-family": "Plex Mono, monospace",
      });
      label.textContent = String(i);
      recSvg.append(label);
    }

    if (state.ds.horizon < n) {
      const xh = xs(state.ds.horizon);
      recSvg.append(svg("line", {
        x1: xh, x2: xh, y1: margin.top, y2: h - margin.bottom,
        stroke: COLORS.muted, "stroke-width": "1", "stroke-dasharray": "4 3", opacity: "0.65",
      }));
      const tag = svg("text", {
        x: xh + 4, y: margin.top + 10, fill: COLORS.muted,
        "font-size": "9.5", "font-family": "Plex Mono, monospace",
      });
      tag.textContent = `H directo (${state.ds.horizon})`;
      recSvg.append(tag);
    }

    for (const s of series) {
      const path = smoothed(s.err);
      if (smooth > 1) {
        let raw = "";
        for (let i = 0; i < n; i += 1) {
          raw += `${i === 0 ? "M" : "L"}${xs(i + 1).toFixed(2)},${ys(s.err[i]).toFixed(2)}`;
        }
        recSvg.append(svg("path", {
          d: raw, fill: "none", stroke: COLORS[s.id] || COLORS.ink,
          "stroke-width": "1", opacity: "0.16",
        }));
      }
      let d = "";
      for (let i = 0; i < n; i += 1) {
        d += `${i === 0 ? "M" : "L"}${xs(i + 1).toFixed(2)},${ys(path[i]).toFixed(2)}`;
      }
      recSvg.append(svg("path", {
        d, fill: "none", stroke: COLORS[s.id] || COLORS.ink,
        "stroke-width": s.id === "harmonic" ? "2.4" : "1.9",
        "stroke-linejoin": "round", "stroke-linecap": "round",
      }));
      recSvg.append(svg("circle", {
        cx: xs(n), cy: ys(path[n - 1]), r: "2.6",
        fill: COLORS[s.id] || COLORS.ink, stroke: COLORS.panel, "stroke-width": "1",
      }));
    }

    const unit = svg("text", {
      x: margin.left, y: 11, fill: COLORS.muted, "font-size": "9.5",
      "font-family": "Plex Mono, monospace", "letter-spacing": "0.06em",
    });
    unit.textContent = (state.ds.unit ? `|error| · ${state.ds.unit}` : "|error|").toUpperCase();
    recSvg.append(unit);

    recTitle.textContent = `Error absoluto · ${n} pasos desde ${state.labels[forecast.origin] || forecast.origin}${smooth > 1 ? ` · media móvil ${smooth}` : ""}`;
    recSvg.setAttribute(
      "aria-label",
      `Error absoluto de ${series.length} modelos durante ${n} pasos de pronóstico recursivo.`
    );
  }

  /* ---------- interaction ---------- */

  function setOrigin(value, fetch = true) {
    if (!state.ds) return;
    const next = clampOrigin(value);
    if (next === state.origin && state.forecast) return;
    state.origin = next;
    originInput.value = String(next);
    originLabel.textContent = `· ${state.labels[next] || next}`;
    syncHorizon();
    renderOverview();
    renderDetail();
    if (fetch) queueFetch();
  }

  function setWindow(value) {
    if (!state.ds) return;
    const next = clampWindow(value);
    if (next === state.window) return;
    state.window = next;
    syncWindowUI();
    originInput.min = String(Math.max(state.ds.split, next - 1));
    state.origin = clampOrigin(state.origin);
    originInput.value = String(state.origin);
    originLabel.textContent = `· ${state.labels[state.origin] || state.origin}`;
    state.forecast = null;
    state.backtest = null;
    if (compareHost) compareHost.textContent = "";
    if (compareSummary) compareSummary.textContent = "";
    const bars = $("#backtest-bars");
    if (bars) bars.textContent = "";
    $("#bt-meta").textContent = "";
    renderAll();
    queueWindow();
  }

  function setMode(mode) {
    if (!state.ds || state.mode === mode) return;
    state.mode = mode;
    syncModeUI();
    if (mode === "recursive") {
      syncHorizon(Math.min(recursiveMax(), Math.max(state.ds.horizon * 8, 120)));
    } else {
      syncHorizon(state.ds.horizon);
    }
    state.forecast = null;
    recursiveSection.hidden = true;
    renderDetail();
    renderLegend();
    renderStats();
    loadForecast();
  }

  for (const button of modeSeg.querySelectorAll("button")) {
    button.addEventListener("click", () => setMode(button.dataset.mode));
  }

  for (const button of scaleSeg.querySelectorAll("button")) {
    button.addEventListener("click", () => {
      state.scale = button.dataset.scale;
      syncScaleUI();
      renderRecursive();
    });
  }

  originInput.addEventListener("input", () => {
    setOrigin(Number(originInput.value));
  });

  windowInput.addEventListener("input", () => {
    const next = clampWindow(Number(windowInput.value));
    windowInput.value = String(next);
    windowLabel.textContent = `· ${next} pts`;
    setWindow(next);
  });

  horizonInput.addEventListener("input", () => {
    syncHorizon(Number(horizonInput.value));
    renderDetail();
    queueFetch();
    queueBacktest();
  });

  for (const input of Object.values(PARAM_INPUTS)) {
    input.addEventListener("input", () => {
      state.params = readParamInputs();
      updateParamLabels();
      queueSynthetic();
    });
  }

  $("#p-reseed").addEventListener("click", () => {
    state.params.seed = Math.floor(Math.random() * 1_000_000);
    queueSynthetic();
  });

  $("#reset").addEventListener("click", () => {
    if (!state.ds) return;
    state.mode = "direct";
    state.scale = "linear";
    syncModeUI();
    syncScaleUI();
    recursiveSection.hidden = true;
    state.window = state.nativeWindow || state.ds.window;
    syncWindowUI();
    originInput.min = String(Math.max(state.ds.split, state.window - 1));
    state.forecast = null;
    state.backtest = null;
    if (state.ds.synthetic) {
      state.params = { ...state.ds.defaults };
      syncParamInputs();
      syncHorizon(state.ds.horizon);
      queueSynthetic();
      return;
    }
    syncHorizon(state.ds.horizon);
    setOrigin(state.values.length - 1 - state.horizon, false);
    renderAll();
    queueWindow();
  });

  function originFromPointer(event) {
    if (!overviewGeometry) return null;
    const rect = overviewSvg.getBoundingClientRect();
    const px = event.clientX - rect.left;
    const ratio = (px - overviewGeometry.pad) / (overviewGeometry.w - overviewGeometry.pad * 2);
    return overviewGeometry.start + ratio * (overviewGeometry.end - overviewGeometry.start);
  }

  let dragging = false;
  overviewHost.addEventListener("pointerdown", (event) => {
    dragging = true;
    overviewHost.setPointerCapture(event.pointerId);
    const origin = originFromPointer(event);
    if (origin !== null) setOrigin(origin, false);
  });
  overviewHost.addEventListener("pointermove", (event) => {
    if (!dragging) return;
    const origin = originFromPointer(event);
    if (origin !== null) setOrigin(origin, false);
  });
  overviewHost.addEventListener("pointerup", (event) => {
    if (!dragging) return;
    dragging = false;
    try {
      overviewHost.releasePointerCapture(event.pointerId);
    } catch {}
    loadForecast();
  });
  overviewHost.addEventListener("pointercancel", () => {
    dragging = false;
  });

  const rerender = debounce(() => {
    renderOverview();
    renderDetail();
    if (state.backtest) renderErrorChart(state.backtest);
    renderRecursive();
  }, 120);
  window.addEventListener("resize", rerender);

  horizonLabel.textContent = "";
  originLabel.textContent = "";
  init();
})();
