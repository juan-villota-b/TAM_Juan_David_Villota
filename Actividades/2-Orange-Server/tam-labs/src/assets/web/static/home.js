(() => {
  "use strict";
  const { $, api, fmt, int } = window.TAM;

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

  }

  load();
})();
