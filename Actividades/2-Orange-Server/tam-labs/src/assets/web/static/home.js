(() => {
  "use strict";
  const { $, api, fmt, int, el } = window.TAM;

  function bytes(value) {
    if (!value) return "—";
    const mb = value / (1024 * 1024);
    return `${fmt(mb, mb < 10 ? 1 : 0)} MB`;
  }

  async function load() {
    let data;
    try {
      data = await api("api/modelos");
    } catch {
      $("#runtime-facts").innerHTML = "<div><dt>Estado</dt><dd>sin conexión</dd></div>";
      return;
    }

    const dense = data.mnist.find((m) => m.id === "dense");
    const conv = data.mnist.find((m) => m.id === "conv");
    const seriesParams = data.series.reduce(
      (acc, s) => acc + (s.models ? s.models.reduce((sum, m) => sum + m.params, 0) : s.params || 0),
      0
    );
    const params = (dense?.params || 0) + (conv?.params || 0) + seriesParams;

    $("#fact-weights").textContent = data.runtime.weights;
    $("#fact-params").textContent = int(params);
    $("#fact-mem").textContent = bytes(data.runtime.rss_bytes);
    $("#fact-latency").textContent = `${fmt(dense?.latency_ms || 0, 2)} ms`;

    const rows = [];
    for (const model of data.mnist) {
      rows.push({
        name: model.name,
        desc: model.architecture,
        role: "Clasificación de dígitos",
        params: model.params,
        metric: `${fmt(model.accuracy * 100, 2)} %`,
        latency: model.latency_ms ? `${fmt(model.latency_ms, 2)} ms` : "—",
      });
    }
    const seriesNames = {
      temperatura: "DNN de temperatura",
      pasajeros: "DNN de pasajeros",
      sintetica: "DNN sintética",
    };
    for (const series of data.series) {
      rows.push({
        name: seriesNames[series.id] || `DNN ${series.id}`,
        desc: `Ventana de ${series.window} → ${series.horizon} pasos`,
        role: "Pronóstico por ventana",
        params: series.params,
        metric: series.synthetic
          ? `MAE ${fmt(series.offline_mae, 2)} limpia`
          : `MAE ${fmt(series.offline_mae, 2)}`,
        latency: series.latency_ms ? `${fmt(series.latency_ms, 2)} ms` : "—",
      });
    }

    const ledger = $("#model-brief");
    ledger.textContent = "";
    const head = el("div", "ledger-row ledger-head");
    ["Modelo", "Rol", "Parámetros", "Métrica", "Latencia"].forEach((label) => head.append(el("span", "", label)));
    ledger.append(head);

    for (const row of rows) {
      const line = el("div", "ledger-row");
      const name = el("div");
      name.append(el("h3", "", row.name), el("p", "", row.desc));
      line.append(name, el("div", "", row.role), el("div", "num", int(row.params)), el("div", "num", row.metric), el("div", "num", row.latency));
      ledger.append(line);
    }
  }

  load();
})();
