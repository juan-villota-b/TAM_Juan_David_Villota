(() => {
  "use strict";
  const { $, api, fmt, int, el, svg, cssVar, debounce } = window.TAM;

  const C = {
    ink: cssVar("--ink"),
    muted: cssVar("--muted"),
    rule: cssVar("--rule"),
    accent: cssVar("--accent"),
    rust: cssVar("--rust"),
    petrol: cssVar("--petrol"),
    ochre: cssVar("--ochre"),
    panel: cssVar("--panel"),
  };
  const RUN_COLORS = [C.accent, C.rust, C.petrol];

  const state = {
    kind: "line",
    split: "interpolate",
    lossScale: "linear",
    result: null,
    lrRuns: [],
    busy: false,
  };

  const kindSeg = $("#kind-seg");
  const splitSeg = $("#split-seg");
  const lossSeg = $("#loss-seg");
  const lineFields = $("#line-fields");
  const cosineFields = $("#cosine-fields");
  const status = $("#reg-status");
  const trainButton = $("#train");
  const compareButton = $("#compare-lr");

  const INPUTS = {
    m: $("#p-m"),
    b: $("#p-b"),
    amp: $("#p-amp"),
    freq: $("#p-freq"),
    phase: $("#p-phase"),
    offset: $("#p-offset"),
    noise: $("#p-noise"),
    points: $("#p-points"),
    split: $("#p-split"),
    lr: $("#p-lr"),
    epochs: $("#p-epochs"),
  };
  const LABELS = {
    m: $("#v-m"),
    b: $("#v-b"),
    amp: $("#v-amp"),
    freq: $("#v-freq"),
    phase: $("#v-phase"),
    offset: $("#v-offset"),
    noise: $("#v-noise"),
    points: $("#v-points"),
    split: $("#v-split"),
    lr: $("#v-lr"),
    epochs: $("#v-epochs"),
  };

  function lrValue() {
    return Math.pow(10, Number(INPUTS.lr.value));
  }

  function lrLabel(value) {
    if (value >= 0.1) return value.toFixed(1);
    if (value >= 0.01) return value.toFixed(2);
    return value.toFixed(3);
  }

  function syncLabels() {
    LABELS.m.textContent = fmt(Number(INPUTS.m.value), 1);
    LABELS.b.textContent = fmt(Number(INPUTS.b.value), 1);
    LABELS.amp.textContent = fmt(Number(INPUTS.amp.value), 1);
    LABELS.freq.textContent = `${fmt(Number(INPUTS.freq.value), 1)} Hz`;
    LABELS.phase.textContent = fmt(Number(INPUTS.phase.value), 2);
    LABELS.offset.textContent = fmt(Number(INPUTS.offset.value), 1);
    LABELS.noise.textContent = fmt(Number(INPUTS.noise.value), 2);
    LABELS.points.textContent = int(Number(INPUTS.points.value));
    LABELS.split.textContent = `${Math.round(Number(INPUTS.split.value) * 100)} %`;
    LABELS.lr.textContent = lrLabel(lrValue());
    LABELS.epochs.textContent = int(Number(INPUTS.epochs.value));
  }

  function syncKindUI() {
    for (const button of kindSeg.querySelectorAll("button")) {
      button.setAttribute("aria-pressed", String(button.dataset.kind === state.kind));
    }
    lineFields.hidden = state.kind !== "line";
    cosineFields.hidden = state.kind !== "cosine";
  }

  function syncSplitUI() {
    for (const button of splitSeg.querySelectorAll("button")) {
      button.setAttribute("aria-pressed", String(button.dataset.split === state.split));
    }
  }

  function syncLossUI() {
    for (const button of lossSeg.querySelectorAll("button")) {
      button.setAttribute("aria-pressed", String(button.dataset.scale === state.lossScale));
    }
  }

  function payload(overrides = {}) {
    return {
      kind: state.kind,
      m: Number(INPUTS.m.value),
      b: Number(INPUTS.b.value),
      amp: Number(INPUTS.amp.value),
      freq: Number(INPUTS.freq.value),
      phase: Number(INPUTS.phase.value),
      offset: Number(INPUTS.offset.value),
      noise: Number(INPUTS.noise.value),
      points: Number(INPUTS.points.value),
      train_split: Number(INPUTS.split.value),
      split_mode: state.split,
      lr: lrValue(),
      epochs: Number(INPUTS.epochs.value),
      seed: 1,
      ...overrides,
    };
  }

  async function requestTrain(body) {
    return api("api/regresion/train", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
  }

  async function withBusy(task) {
    if (state.busy) return;
    state.busy = true;
    trainButton.disabled = true;
    compareButton.disabled = true;
    try {
      await task();
    } finally {
      state.busy = false;
      trainButton.disabled = false;
      compareButton.disabled = false;
    }
  }

  async function train() {
    await withBusy(async () => {
      state.lrRuns = [];
      $("#lr-table").hidden = true;
      status.textContent = "Entrenando…";
      try {
        const result = await requestTrain(payload());
        state.result = result;
        render();
        status.textContent = `listo · ${fmt(result.train_ms, 0)} ms · ${result.epochs} épocas`;
      } catch (error) {
        status.textContent = error.message || "No se pudo entrenar.";
      }
    });
  }

  async function compareLR() {
    await withBusy(async () => {
      state.lrRuns = [];
      const rates = [0.001, 0.01, 0.1];
      try {
        for (const rate of rates) {
          status.textContent = `Entrenando con LR ${lrLabel(rate)}…`;
          const result = await requestTrain(payload({ lr: rate }));
          state.lrRuns.push({ lr: rate, result });
        }
        state.result = state.lrRuns[state.lrRuns.length - 1].result;
        render();
        renderLRTable();
        status.textContent = "comparación lista";
      } catch (error) {
        status.textContent = error.message || "No se pudo comparar.";
      }
    });
  }

  function chartFrame(hostSelector, svgSelector, height) {
    const host = $(hostSelector);
    const chart = $(svgSelector);
    const w = Math.max(300, host.clientWidth - 20);
    const h = height;
    chart.setAttribute("width", w);
    chart.setAttribute("height", h);
    chart.setAttribute("viewBox", `0 0 ${w} ${h}`);
    chart.textContent = "";
    return { chart, w, h };
  }

  function ticks(min, max, count) {
    const out = [];
    for (let i = 0; i <= count; i += 1) out.push(min + ((max - min) * i) / count);
    return out;
  }

  function num(value) {
    if (!Number.isFinite(value)) return "—";
    if (value !== 0 && Math.abs(value) < 1e-3) return value.toExponential(1);
    return fmt(value, Math.abs(value) < 1 ? 3 : 2);
  }

  function chip(host, color, text, dashed = false) {
    const span = el("span", "reg-chip");
    const line = el("i");
    line.style.background = dashed
      ? `repeating-linear-gradient(90deg, ${color} 0 4px, transparent 4px 7px)`
      : color;
    span.append(line, el("span", "", text));
    host.append(span);
  }

  function render() {
    if (!state.result) return;
    renderChart();
    renderMetrics();
    renderLoss();
  }

  function renderChart() {
    const result = state.result;
    const { chart, w, h } = chartFrame("#reg-chart", "#reg-svg", 360);
    const margin = { left: 56, right: 16, top: 18, bottom: 28 };
    const allX = [...result.true_x, ...result.train_x, ...result.test_x];
    const allY = [
      ...result.true_y,
      ...result.closed.y,
      ...result.mlp.y,
      ...result.train_y,
      ...result.test_y,
    ];
    let xMin = Math.min(...allX);
    let xMax = Math.max(...allX);
    let yMin = Math.min(...allY);
    let yMax = Math.max(...allY);
    const padY = Math.max(0.2, (yMax - yMin) * 0.1);
    yMin -= padY;
    yMax += padY;
    const xs = (x) =>
      margin.left + ((w - margin.left - margin.right) * (x - xMin)) / Math.max(1e-9, xMax - xMin);
    const ys = (y) =>
      margin.top + ((h - margin.top - margin.bottom) * (yMax - y)) / Math.max(1e-9, yMax - yMin);

    for (const value of ticks(yMin, yMax, 4)) {
      const y = ys(value);
      chart.append(svg("line", {
        x1: margin.left, x2: w - margin.right, y1: y, y2: y,
        stroke: C.rule, "stroke-width": "1",
      }));
      const label = svg("text", {
        x: margin.left - 8, y: y + 3.5, "text-anchor": "end",
        fill: C.muted, "font-size": "10", "font-family": "Plex Mono, monospace",
      });
      label.textContent = num(value);
      chart.append(label);
    }
    for (const value of ticks(xMin, xMax, 5)) {
      const label = svg("text", {
        x: xs(value), y: h - 8, "text-anchor": "middle",
        fill: C.muted, "font-size": "10", "font-family": "Plex Mono, monospace",
      });
      label.textContent = num(value);
      chart.append(label);
    }

    const drawPath = (x, y, stroke, width, dash = "") => {
      let d = "";
      for (let i = 0; i < x.length; i += 1) {
        d += `${i === 0 ? "M" : "L"}${xs(x[i]).toFixed(2)},${ys(y[i]).toFixed(2)}`;
      }
      chart.append(svg("path", {
        d, fill: "none", stroke, "stroke-width": String(width),
        "stroke-dasharray": dash, "stroke-linejoin": "round", "stroke-linecap": "round",
      }));
    };

    drawPath(result.true_x, result.true_y, C.ink, 1.6);
    drawPath(result.closed.x, result.closed.y, C.ochre, 1.8, "4 3");
    drawPath(result.mlp.x, result.mlp.y, C.rust, 2.1);

    for (let i = 0; i < result.train_x.length; i += 1) {
      chart.append(svg("circle", {
        cx: xs(result.train_x[i]).toFixed(2), cy: ys(result.train_y[i]).toFixed(2),
        r: "1.5", fill: C.muted, opacity: "0.35",
      }));
    }
    for (let i = 0; i < result.test_x.length; i += 1) {
      chart.append(svg("circle", {
        cx: xs(result.test_x[i]).toFixed(2), cy: ys(result.test_y[i]).toFixed(2),
        r: "1.9", fill: C.ink, opacity: "0.75",
      }));
    }

    const legend = $("#reg-legend");
    legend.textContent = "";
    chip(legend, C.ink, "verdad");
    chip(legend, C.ochre, "cerrado", true);
    chip(legend, C.rust, "MLP");
    chip(legend, C.muted, "train");
    chip(legend, C.ink, "test");

    const kind = result.kind === "cosine" ? "Coseno" : "Recta";
    const split = result.split_mode === "extrapolate" ? "extrapolación" : "interpolación";
    $("#reg-title").textContent = "";
    $("#reg-title").append(document.createTextNode(`${kind} · ${split}`));
    $("#reg-title").append(el("small", "", `MSE cerrado ${num(result.closed.mse)} · MLP ${num(result.mlp.mse)}`));

    const closedNote = result.kind === "cosine"
      ? "El armónico con la frecuencia conocida extrapola"
      : "La recta cerrada extrapola exacto";
    $("#reg-note").textContent = result.split_mode === "extrapolate"
      ? `El test queda fuera del dominio de entrenamiento. ${closedNote}; la red de tanh se aplana y falla. Es la diferencia entre interpolar y extrapolar.`
      : "El test mezcla puntos del mismo dominio. Los dos modelos interpolan; el cerrado es exacto en la recta y el armónico lo es en el coseno con la frecuencia conocida.";
    chart.setAttribute("aria-label", `${kind}, ${split}. Error cuadrático medio del ajuste cerrado ${num(result.closed.mse)} y de la red ${num(result.mlp.mse)}.`);
  }

  function renderMetrics() {
    const result = state.result;
    const host = $("#reg-metrics");
    host.textContent = "";
    const table = el("table", "table");
    const thead = el("thead");
    const head = el("tr");
    for (const label of ["Modelo", "Params", "MSE", "MAE", "R²"]) head.append(el("th", "", label));
    thead.append(head);
    table.append(thead);
    const tbody = el("tbody");
    for (const fit of [result.closed, result.mlp]) {
      const row = el("tr");
      row.append(el("td", "", fit.label));
      row.append(el("td", "num", int(fit.params)));
      row.append(el("td", "num", num(fit.mse)));
      row.append(el("td", "num", num(fit.mae)));
      row.append(el("td", "num", fmt(fit.r2, 3)));
      tbody.append(row);
    }
    table.append(tbody);
    host.append(table);
  }

  function renderLoss() {
    const result = state.result;
    const { chart, w, h } = chartFrame("#loss-chart", "#loss-svg", 230);
    const margin = { left: 56, right: 14, top: 16, bottom: 28 };
    const runs = state.lrRuns.length
      ? state.lrRuns.map((run, index) => ({
          color: RUN_COLORS[index % RUN_COLORS.length],
          loss: run.result.loss,
          val: run.result.val_loss,
          label: `LR ${lrLabel(run.lr)}`,
        }))
      : [
          { color: C.ink, loss: result.loss, val: result.val_loss, label: "train" },
          { color: C.rust, loss: result.val_loss, val: [], label: "validación" },
        ];
    const values = runs
      .flatMap((run) => [...run.loss, ...(run.val || [])])
      .filter((v) => Number.isFinite(v) && v > 0);
    if (!values.length) return;
    const maxEpochs = Math.max(...runs.map((run) => run.loss.length));
    const log = state.lossScale === "log";
    const minRaw = Math.max(1e-6, Math.min(...values) * 0.6);
    const maxRaw = Math.max(...values) * 1.1;
    const project = (v) => (log ? Math.log10(Math.max(minRaw, v)) : v);
    const top = project(maxRaw);
    const bottom = log ? Math.log10(minRaw) : 0;
    const xs = (i) =>
      margin.left + ((w - margin.left - margin.right) * i) / Math.max(1, maxEpochs - 1);
    const ys = (v) =>
      margin.top + ((h - margin.top - margin.bottom) * (top - project(v))) / Math.max(1e-9, top - bottom);

    for (let i = 0; i <= 4; i += 1) {
      const value = log
        ? Math.pow(10, bottom + ((top - bottom) * i) / 4)
        : (maxRaw * i) / 4;
      const y = ys(value);
      chart.append(svg("line", {
        x1: margin.left, x2: w - margin.right, y1: y, y2: y,
        stroke: C.rule, "stroke-width": "1",
      }));
      const label = svg("text", {
        x: margin.left - 8, y: y + 3.5, "text-anchor": "end",
        fill: C.muted, "font-size": "9.5", "font-family": "Plex Mono, monospace",
      });
      label.textContent = value === 0 ? "0" : value < 0.01 ? value.toExponential(1) : fmt(value, value < 1 ? 3 : 2);
      chart.append(label);
    }
    for (let i = 0; i <= 5; i += 1) {
      const epoch = Math.round((maxEpochs - 1) * i / 5);
      const label = svg("text", {
        x: xs(epoch), y: h - 8, "text-anchor": "middle",
        fill: C.muted, "font-size": "9.5", "font-family": "Plex Mono, monospace",
      });
      label.textContent = String(epoch + 1);
      chart.append(label);
    }

    const draw = (run, val, width, opacity) => {
      let d = "";
      for (let i = 0; i < val.length; i += 1) {
        d += `${i === 0 ? "M" : "L"}${xs(i).toFixed(2)},${ys(val[i]).toFixed(2)}`;
      }
      chart.append(svg("path", {
        d, fill: "none", stroke: run.color, "stroke-width": String(width),
        opacity: String(opacity), "stroke-linejoin": "round",
      }));
    };
    for (const run of runs) {
      draw(run, run.loss, 1.8, 1);
      if (state.lrRuns.length && run.val && run.val.length) {
        draw(run, run.val, 1, 0.35);
      }
    }

    const legend = $("#loss-legend");
    if (legend) legend.textContent = "";
    if (state.lrRuns.length) {
      $("#loss-title").textContent = "Comparación de learning rates · pérdida de entrenamiento";
      if (legend) {
        state.lrRuns.forEach((run, index) => {
          chip(legend, RUN_COLORS[index % RUN_COLORS.length], `LR ${lrLabel(run.lr)}`);
        });
      }
    } else {
      $("#loss-title").textContent = `Pérdida · ${result.epochs} épocas`;
      if (legend) {
        chip(legend, C.ink, "train");
        chip(legend, C.rust, "validación");
      }
    }
  }

  function renderLRTable() {
    const host = $("#lr-table");
    if (!state.lrRuns.length) {
      host.hidden = true;
      return;
    }
    host.hidden = false;
    host.textContent = "";
    const table = el("table", "table");
    const thead = el("thead");
    const head = el("tr");
    for (const label of ["LR", "Loss train", "Loss val", "MSE test", "R²", "ms"]) head.append(el("th", "", label));
    thead.append(head);
    table.append(thead);
    const tbody = el("tbody");
    state.lrRuns.forEach((run, index) => {
      const row = el("tr");
      const lrCell = el("td");
      const swatch = el("span", "swatch");
      swatch.style.background = RUN_COLORS[index % RUN_COLORS.length];
      lrCell.append(swatch, document.createTextNode(lrLabel(run.lr)));
      row.append(lrCell);
      const last = run.result.loss.length ? run.result.loss[run.result.loss.length - 1] : NaN;
      const lastVal = run.result.val_loss.length ? run.result.val_loss[run.result.val_loss.length - 1] : NaN;
      row.append(el("td", "num", num(last)));
      row.append(el("td", "num", num(lastVal)));
      row.append(el("td", "num", num(run.result.mlp.mse)));
      row.append(el("td", "num", fmt(run.result.mlp.r2, 3)));
      row.append(el("td", "num", fmt(run.result.train_ms, 0)));
      tbody.append(row);
    });
    table.append(tbody);
    host.append(table);
  }

  for (const button of kindSeg.querySelectorAll("button")) {
    button.addEventListener("click", () => {
      if (state.kind === button.dataset.kind) return;
      state.kind = button.dataset.kind;
      syncKindUI();
      state.lrRuns = [];
      $("#lr-table").hidden = true;
      train();
    });
  }
  for (const button of splitSeg.querySelectorAll("button")) {
    button.addEventListener("click", () => {
      if (state.split === button.dataset.split) return;
      state.split = button.dataset.split;
      syncSplitUI();
      state.lrRuns = [];
      $("#lr-table").hidden = true;
      train();
    });
  }
  for (const button of lossSeg.querySelectorAll("button")) {
    button.addEventListener("click", () => {
      state.lossScale = button.dataset.scale;
      syncLossUI();
      if (state.result) renderLoss();
    });
  }
  for (const input of Object.values(INPUTS)) {
    input.addEventListener("input", syncLabels);
  }
  trainButton.addEventListener("click", train);
  compareButton.addEventListener("click", compareLR);

  const rerender = debounce(() => {
    if (!state.result) return;
    renderChart();
    renderLoss();
  }, 120);
  window.addEventListener("resize", rerender);

  syncKindUI();
  syncSplitUI();
  syncLossUI();
  syncLabels();
  train();
})();
