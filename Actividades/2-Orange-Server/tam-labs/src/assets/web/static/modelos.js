(() => {
  "use strict";
  const { $, api, fmt, int, el } = window.TAM;

  function bytes(value) {
    if (!value) return "—";
    const mb = value / (1024 * 1024);
    return `${fmt(mb, mb < 10 ? 1 : 0)} MB`;
  }

  function ledger(rows) {
    const host = $("#ledger");
    host.textContent = "";
    const head = el("div", "ledger-row ledger-head");
    ["Modelo", "Arquitectura y rol", "Parámetros", "Métrica", "Latencia"].forEach((text) =>
      head.append(el("span", "", text))
    );
    host.append(head);

    for (const row of rows) {
      const line = el("div", "ledger-row");
      const name = el("div");
      name.append(el("h3", "", row.name), el("p", "", row.role));
      const arch = el("div");
      arch.append(el("div", "", row.architecture), el("p", "", row.note || ""));
      line.append(name, arch, el("div", "num", int(row.params)), el("div", "num", row.metric), el("div", "num", row.latency));
      host.append(line);
    }
  }

  async function load() {
    let data;
    try {
      data = await api("api/modelos");
    } catch (error) {
      $("#ledger").textContent = `No se pudo consultar el servidor: ${error.message}`;
      return;
    }

    const rows = [];
    for (const model of data.mnist) {
      rows.push({
        name: model.name,
        role: "Clasificación de dígitos",
        architecture: model.architecture,
        note: model.input,
        params: model.params,
        metric: `${fmt(model.accuracy * 100, 2)} % exactitud`,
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
        role: "Pronóstico por ventana",
        architecture: `${series.window} entradas → 64 → 64 → ${series.horizon} salidas`,
        note: series.unit ? `${series.name} · ${series.unit}` : series.name,
        params: series.params,
        metric: series.synthetic
          ? `MAE ${fmt(series.offline_mae, 2)} limpia`
          : `MAE ${fmt(series.offline_mae, 2)}`,
        latency: `${fmt(series.latency_ms, 2)} ms`,
      });
    }
    ledger(rows);

    const rt = data.runtime;
    const host = $("#runtime");
    host.textContent = "";
    const items = [
      ["Runtime", rt.go_version],
      ["Núcleos", `${int(rt.gomaxprocs)} de ${int(rt.num_cpu)}`],
      ["Memoria residente", bytes(rt.rss_bytes)],
      ["Binario", bytes(rt.binary_bytes)],
      ["Pesos", rt.weights],
      ["TensorFlow", rt.tensorflow ? "sí" : "no"],
      ["Uptime", `${int(rt.uptime)} s`],
      ["Versión", data.version],
    ];
    for (const [key, value] of items) {
      const box = el("div");
      box.append(el("dt", "", key), el("dd", "", value));
      host.append(box);
    }

    $("#version-line").textContent = `tam-labs ${data.version} · ${rt.tensorflow ? "TensorFlow" : "sin TensorFlow"}`;
  }

  load();
})();
