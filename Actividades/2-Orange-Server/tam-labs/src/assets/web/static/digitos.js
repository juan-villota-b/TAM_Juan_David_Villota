(() => {
  "use strict";
  const { $, api, fmt, el } = window.TAM;

  const canvas = $("#canvas");
  const ctx = canvas.getContext("2d");
  const pad = $("#pad");
  const hint = $("#pad-hint");
  const status = $("#status");
  const errorBox = $("#error");
  const empty = $("#empty");
  const result = $("#result");
  const visual = $("#visual-section");

  const MODELS = ["dense", "conv"];
  let hasInk = false;
  let drawing = false;
  let last = null;
  let inFlight = null;
  let samples = [];

  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  ctx.lineWidth = 42;
  ctx.strokeStyle = "#141619";

  function clearCanvas() {
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.fillStyle = "#141619";
  }

  function point(event) {
    const rect = canvas.getBoundingClientRect();
    return {
      x: ((event.clientX - rect.left) / rect.width) * canvas.width,
      y: ((event.clientY - rect.top) / rect.height) * canvas.height,
    };
  }

  function begin(event) {
    if (event.button !== undefined && event.button !== 0) return;
    event.preventDefault();
    canvas.setPointerCapture(event.pointerId);
    drawing = true;
    pad.classList.add("has-ink");
    hasInk = true;
    const p = point(event);
    last = p;
    ctx.beginPath();
    ctx.arc(p.x, p.y, ctx.lineWidth / 2, 0, Math.PI * 2);
    ctx.fillStyle = "#141619";
    ctx.fill();
    ctx.beginPath();
    ctx.moveTo(p.x, p.y);
  }

  function move(event) {
    if (!drawing) return;
    event.preventDefault();
    const p = point(event);
    const mid = { x: (last.x + p.x) / 2, y: (last.y + p.y) / 2 };
    ctx.quadraticCurveTo(last.x, last.y, mid.x, mid.y);
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(mid.x, mid.y);
    last = p;
  }

  function end(event) {
    if (!drawing) return;
    drawing = false;
    try {
      canvas.releasePointerCapture(event.pointerId);
    } catch {}
    ctx.closePath();
    if (hasInk) schedule();
  }

  pad.addEventListener("pointerdown", begin);
  pad.addEventListener("pointermove", move);
  pad.addEventListener("pointerup", end);
  pad.addEventListener("pointercancel", end);
  pad.addEventListener("pointerleave", (event) => {
    if (drawing) end(event);
  });

  const schedule = window.TAM.debounce(() => {
    canvas.toBlob((blob) => {
      if (blob) analyze(blob, "trazo.png");
    }, "image/png");
  }, 140);

  function setStatus(text) {
    status.textContent = text || "";
  }

  function setError(message) {
    errorBox.textContent = message || "";
    errorBox.hidden = !message;
  }

  function buildRows(panel) {
    const host = panel.querySelector("[data-role='probs']");
    const rows = [];
    for (let digit = 0; digit < 10; digit += 1) {
      const row = el("div", "prob-row");
      const track = el("div", "prob-track");
      const fill = el("div", "prob-fill");
      track.append(fill);
      row.append(el("span", "", String(digit)), track, el("span", "pct", "0 %"));
      host.append(row);
      rows.push({ row, fill, pct: row.querySelector(".pct") });
    }
    return rows;
  }

  const views = {};
  for (const key of MODELS) {
    const panel = $(`#cell-${key}`);
    views[key] = {
      panel,
      digit: panel.querySelector("[data-role='digit']"),
      conf: panel.querySelector("[data-role='conf']"),
      rows: buildRows(panel),
    };
  }

  function renderModel(view, payload) {
    view.digit.textContent = String(payload.digit);
    view.conf.textContent = `confianza ${fmt(payload.confidence * 100, 1)} %`;
    payload.probabilities.forEach((probability, digit) => {
      const { row, fill, pct } = view.rows[digit];
      row.classList.toggle("is-top", digit === payload.digit);
      fill.style.width = `${Math.max(probability * 100, 0.5)}%`;
      pct.textContent = `${fmt(probability * 100, 1)} %`;
    });
  }

  function render(payload) {
    for (const key of MODELS) {
      if (payload[key]) renderModel(views[key], payload[key]);
    }
    $("#processed").src = payload.processed_png;
    $("#conv-maps").src = payload.conv1_maps_png;
    $("#conv-filters").src = payload.conv1_filters_png;
    $("#conv2-maps").src = payload.conv2_maps_png;
    visual.hidden = false;
    empty.hidden = true;
    result.hidden = false;
    $("#timing").textContent =
      `pre ${fmt(payload.preprocess_ms, 1)} ms · ` +
      `densa ${fmt(payload.dense.latency_ms, 2)} ms · ` +
      `conv ${fmt(payload.conv.latency_ms, 2)} ms · ` +
      `total ${fmt(payload.total_ms, 0)} ms`;
  }

  async function analyze(blob, name) {
    if (inFlight) inFlight.abort();
    inFlight = new AbortController();
    setError("");
    setStatus("Procesando…");

    const body = new FormData();
    body.append("image", blob, name);
    try {
      const payload = await api("api/digitos", {
        method: "POST",
        body,
        signal: inFlight.signal,
      });
      render(payload);
      setStatus("");
    } catch (error) {
      if (error.name === "AbortError") return;
      setError(error.message || "No se pudo procesar la imagen.");
      setStatus("");
    }
  }

  function reset() {
    clearCanvas();
    hasInk = false;
    pad.classList.remove("has-ink");
    hint.style.opacity = "";
    setError("");
    setStatus("");
    empty.hidden = false;
    result.hidden = true;
    visual.hidden = true;
    $("#processed").removeAttribute("src");
    $("#conv-maps").removeAttribute("src");
    $("#conv-filters").removeAttribute("src");
    $("#conv2-maps").removeAttribute("src");
    $("#file").value = "";
  }

  $("#clear").addEventListener("click", reset);

  $("#upload-btn").addEventListener("click", () => $("#file").click());

  $("#file").addEventListener("change", async () => {
    const file = $("#file").files && $("#file").files[0];
    if (!file) return;
    try {
      const bitmap = await createImageBitmap(file);
      const scale = Math.min(canvas.width / bitmap.width, canvas.height / bitmap.height);
      const w = bitmap.width * scale;
      const h = bitmap.height * scale;
      clearCanvas();
      ctx.drawImage(bitmap, (canvas.width - w) / 2, (canvas.height - h) / 2, w, h);
      pad.classList.add("has-ink");
      hasInk = true;
      // Send the bounded canvas, not the original: a 12 MP phone photo becomes
      // a 640 px PNG and the board stops paying seconds for the decode.
      canvas.toBlob((blob) => {
        if (blob) analyze(blob, file.name || "imagen.png");
      }, "image/png");
    } catch {
      setError("No se pudo leer la imagen.");
    }
  });

  async function loadSamples() {
    try {
      const list = await api("static/samples/index.json");
      samples = list;
    } catch {
      samples = [];
    }
  }

  $("#sample").addEventListener("click", async () => {
    if (!samples.length) await loadSamples();
    if (!samples.length) return;
    const pick = samples[Math.floor(Math.random() * samples.length)];
    const image = new Image();
    image.crossOrigin = "anonymous";
    image.onload = () => {
      clearCanvas();
      ctx.imageSmoothingEnabled = false;
      const size = Math.min(canvas.width, canvas.height) * 0.72;
      ctx.drawImage(image, (canvas.width - size) / 2, (canvas.height - size) / 2, size, size);
      pad.classList.add("has-ink");
      hasInk = true;
      canvas.toBlob((blob) => blob && analyze(blob, "ejemplo.png"), "image/png");
    };
    image.onerror = () => setError("No se pudo cargar el ejemplo.");
    image.src = `static/samples/${pick}`;
  });

  clearCanvas();
  loadSamples();
})();
