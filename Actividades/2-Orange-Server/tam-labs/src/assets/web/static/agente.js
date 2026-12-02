/* Agente RAG: sesión, carga de PDFs, estado de indexación y chat en streaming. */
(() => {
  "use strict";

  const { $, $$, el, api, int, fmt } = window.TAM;

  const SESSION_KEY = "tam.rag.session";
  const HISTORY_PREFIX = "tam.rag.history.";
  const MAX_HISTORY = 30;

  const state = {
    sessionId: null,
    sessionReady: false,
    settingUp: false,
    docs: [],
    readyChunks: 0,
    messages: [],
    busy: false,
    pollTimer: null,
    modelsLoaded: false,
    modelsApplying: false,
    modelsError: false,
    modelsHadWork: false,
    reindexSample: null,
    localEnabled: false,
    localStatus: null,
    localHeartbeatTimer: null,
  };

  const drop = $("#drop");
  const fileInput = $("#files");
  const docList = $("#doc-list");
  const docsCount = $("#docs-count");
  const sessionIdEl = $("#session-id");
  const sessionCopy = $("#session-copy");
  const sessionPrevious = $("#session-previous");
  const loadCircuits = $("#load-circuits");
  const presetHint = $("#preset-hint");
  const uploadStatus = $("#upload-status");
  const uploadError = $("#upload-error");
  const messagesEl = $("#messages");
  const chatStatus = $("#chat-status");
  const form = $("#chat-form");
  const question = $("#question");
  const send = $("#send");
  const ragBadge = $("#rag-badge");
  const chatModelSelect = $("#chat-model");
  const embeddingModelSelect = $("#embedding-model");
  const modelStatus = $("#model-status");
  const chatExpand = $("#chat-expand");
  const workbench = $("#workbench");
  const embeddingBadge = $("#embedding-badge");
  const modelsRefresh = $("#models-refresh");
  const chatCurrent = $("#chat-current");
  const modelsDot = $("#models-dot");
  const embeddingCurrent = $("#embedding-current");
  const embeddingHint = $("#embedding-hint");
  const modelsProgress = $("#models-progress");
  const modelsProgressFill = $("#models-progress span");
  const localToggle = $("#local-toggle");
  const localDot = $("#local-dot");
  const localHint = $("#local-hint");
  const MODELS_CACHE_KEY = "tam.rag.modelsCache";
  const PREVIOUS_SESSION_KEY = "tam.rag.previousSession";
  const DRAFT_PREFIX = "tam.rag.draft.";
  const DOCS_REVISION_KEY = "tam.rag.docsRevision";
  const MODELS_REVISION_KEY = "tam.rag.modelsRevision";
  const LOCAL_REVISION_KEY = "tam.rag.localRevision";
  let draftTimer = null;

  // ---------------------------------------------------------------- status
  function setUploadError(message) {
    uploadError.textContent = message || "";
    uploadError.hidden = !message;
  }

  function setUploadStatus(message) {
    uploadStatus.textContent = message || "";
  }

  function statusLabel(status) {
    return {
      pending: "en cola",
      processing: "indexando",
      ready: "listo",
      error: "error",
    }[status] || status;
  }

  function renderDocs() {
    docList.replaceChildren();
    docsCount.textContent = `${state.docs.length} PDF${state.docs.length === 1 ? "" : "s"}`;
    if (!state.docs.length) {
      docList.append(el("li", "agent-doc-empty", "Todavía no hay PDFs en esta sesión."));
    }
    for (const doc of state.docs) {
      const item = el("li", "agent-doc");
      const head = el("div", "agent-doc-top");

      const name = el("span", "agent-doc-name", doc.name);
      name.title = doc.name;
      const status = el("span", `agent-status is-${doc.status}`, statusLabel(doc.status));
      head.append(name, status);

      const remove = el("button", "agent-doc-remove", "×");
      remove.type = "button";
      remove.title = "Quitar y cancelar la indexación";
      remove.dataset.docId = doc.id;
      remove.setAttribute("aria-label", `Quitar ${doc.name}`);
      head.append(remove);
      item.append(head);

      const pages = doc.pages || 0;
      const chunks = doc.chunks || 0;
      let meta = `páginas ${pages} · fragmentos ${chunks}`;
      if (doc.status === "processing" || doc.status === "pending") {
        const donePages = doc.pages_done || 0;
        const doneChunks = doc.chunks_done || 0;
        meta = `páginas ${donePages}/${pages} · fragmentos ${doneChunks}/${chunks}`;
      }
      item.append(el("span", "agent-doc-meta mono muted", meta));
      if (doc.description) {
        item.append(el("span", "agent-doc-description muted", doc.description));
      }

      if (doc.status === "pending" || doc.status === "processing") {
        const total = chunks || pages || 1;
        const done = chunks ? doc.chunks_done || 0 : doc.pages_done || 0;
        const percent = Math.max(4, Math.min(100, Math.round((done / total) * 100)));
        const bar = el("div", "agent-doc-bar");
        const fill = el("span");
        fill.style.width = `${percent}%`;
        bar.append(fill);
        item.append(bar);
      }
      if (doc.error) {
        item.append(el("p", "agent-doc-error", doc.error));
      }
      docList.append(item);
    }
  }

  function readyDocs() {
    return state.docs.filter((doc) => doc.status === "ready").length;
  }

  function renderChatStatus() {
    const ready = readyDocs();
    if (ready && state.readyChunks) {
      chatStatus.textContent = `${ready} documento${ready === 1 ? "" : "s"} listo${ready === 1 ? "" : "s"} · ${int(state.readyChunks)} fragmentos`;
    } else if (state.docs.length) {
      chatStatus.textContent = "indexando documentos…";
    } else {
      chatStatus.textContent = "sin documentos";
    }
  }

  function renderEmptyChat() {
    const empty = el("div", "agent-empty");
    if (!state.docs.length) {
      empty.append(el("strong", "", "Subí un PDF para empezar"));
      empty.append(el("span", "", "El agente busca en tus documentos y responde con la página exacta."));
    } else if (!readyDocs()) {
      empty.append(el("strong", "", "Estoy indexando los PDFs"));
      empty.append(el("span", "", "En cuanto terminen podés preguntar sobre los documentos."));
    } else {
      empty.append(el("strong", "", "Preguntá sobre tus PDFs"));
      empty.append(el("span", "", "Por ejemplo: «¿De qué trata el documento?»"));
    }
    messagesEl.append(empty);
  }

  // ---------------------------------------------------------------- session
  function renderSessionId() {
    if (!sessionIdEl) return;
    sessionIdEl.textContent = state.sessionId || "creando…";
    sessionIdEl.title = state.sessionId || "";
  }

  async function copySessionId() {
    if (!state.sessionId) return;
    try {
      if (navigator.clipboard && window.isSecureContext) {
        await navigator.clipboard.writeText(state.sessionId);
      } else {
        const area = document.createElement("textarea");
        area.value = state.sessionId;
        area.style.position = "fixed";
        area.style.opacity = "0";
        document.body.append(area);
        area.select();
        document.execCommand("copy");
        area.remove();
      }
      sessionCopy.textContent = "Copiado";
    } catch {
      sessionCopy.textContent = "Seleccioná";
    }
    setTimeout(() => {
      if (sessionCopy) sessionCopy.textContent = "Copiar";
    }, 1600);
  }

  function renderPreviousSession() {
    if (!sessionPrevious) return;
    let previous = null;
    try {
      previous = localStorage.getItem(PREVIOUS_SESSION_KEY);
    } catch {
      previous = null;
    }
    sessionPrevious.hidden = !previous || previous === state.sessionId;
  }

  async function refreshPresetStatus() {
    if (!loadCircuits || !presetHint) return;
    try {
      const data = await api("api/agente/preset/circuits");
      if (!data.ready) {
        presetHint.textContent = "Preparando la biblioteca en la Orange…";
        loadCircuits.disabled = true;
      } else if (!data.embedding_ok) {
        presetHint.textContent = `Elegí ${data.embedding} para usar la biblioteca.`;
        loadCircuits.disabled = true;
      } else {
        const count = (data.docs || []).length;
        presetHint.textContent = `${count} PDFs de circuitos · ya indexados`;
        loadCircuits.disabled = false;
      }
    } catch {
      presetHint.textContent = "Biblioteca no disponible.";
      loadCircuits.disabled = true;
    }
  }

  async function switchSession(sessionId, rememberPrevious = false) {
    if (!sessionId || sessionId === state.sessionId) return;
    const previous = state.sessionId;
    if (rememberPrevious && previous) {
      try {
        localStorage.setItem(PREVIOUS_SESSION_KEY, previous);
      } catch {
        // ignore
      }
    }
    state.sessionId = sessionId;
    try {
      localStorage.setItem(SESSION_KEY, sessionId);
    } catch {
      // ignore
    }
    state.messages = [];
    state.docs = [];
    state.readyChunks = 0;
    state.busy = false;
    state.modelsHadWork = false;
    state.reindexSample = null;
    hideModelsProgress();
    renderSessionId();
    renderDocs();
    renderChatStatus();
    loadHistory();
    loadDraft();
    renderPreviousSession();
    await refreshDocs();
    setUploadError("");
    setUploadStatus("");
    setModelStatus("Modelos listos.");
    updateModelsDot();
  }

  async function loadCircuitsPreset() {
    if (!loadCircuits || state.busy) return;
    const confirmed = window.confirm(
      "Se abrirá una sesión nueva con 5 PDFs de circuitos ya indexados.\n\n" +
        "Tu sesión actual y sus PDFs quedan guardados; podés volver con el botón Volver."
    );
    if (!confirmed) return;
    const label = loadCircuits.textContent;
    loadCircuits.disabled = true;
    loadCircuits.textContent = "Abriendo…";
    try {
      const data = await api("api/agente/preset/circuits", { method: "POST" });
      await switchSession(data.session_id, true);
      setUploadStatus(`${(data.docs || []).length} PDFs de circuitos listos.`);
    } catch (error) {
      setUploadError(error.message);
    } finally {
      loadCircuits.textContent = label || "Cargar";
      await refreshPresetStatus();
    }
  }

  async function switchPreviousSession() {
    let previous = null;
    try {
      previous = localStorage.getItem(PREVIOUS_SESSION_KEY);
    } catch {
      previous = null;
    }
    if (!previous || previous === state.sessionId) return;
    const current = state.sessionId;
    await switchSession(previous, false);
    try {
      localStorage.setItem(PREVIOUS_SESSION_KEY, current);
    } catch {
      // ignore
    }
    renderPreviousSession();
  }

  async function ensureSession() {
    const stored = localStorage.getItem(SESSION_KEY);
    if (stored) {
      try {
        await api(`api/agente/status?session_id=${encodeURIComponent(stored)}`);
        state.sessionId = stored;
        renderSessionId();
        return;
      } catch {
        // stale session: create a new one below
      }
    }
    const data = await api("api/agente/session", { method: "POST" });
    state.sessionId = data.session_id;
    localStorage.setItem(SESSION_KEY, state.sessionId);
    renderSessionId();
  }

  async function refreshDocs(silent = false) {
    if (!state.sessionId) return;
    try {
      const data = await api(
        `api/agente/status?session_id=${encodeURIComponent(state.sessionId)}`
      );
      state.docs = data.docs || [];
      state.readyChunks = data.ready_chunks || 0;
      const hint = document.querySelector(".agent-session-hint");
      if (hint && data.ttl_hours) {
        hint.textContent = `Se sincroniza entre las pestañas. Se borra tras ${data.ttl_hours} h sin actividad.`;
      }
      renderDocs();
      renderChatStatus();
      if (state.messages.length === 0) {
        renderHistory();
      }
      const pending = state.docs.filter(
        (doc) => doc.status === "pending" || doc.status === "processing"
      );
      updateModelsDot();
      if (pending.length) {
        state.modelsHadWork = true;
        const total = pending.reduce((sum, doc) => sum + (doc.chunks || 0), 0);
        if (total) {
          const done = pending.reduce((sum, doc) => sum + (doc.chunks_done || 0), 0);
          setReindexProgress(done, total);
        } else {
          const pages = pending.reduce((sum, doc) => sum + (doc.pages_done || 0), 0);
          const pagesTotal = pending.reduce((sum, doc) => sum + (doc.pages || 0), 0);
          if (pagesTotal) {
            setReindexProgress(pages, pagesTotal, "Indexando");
          } else {
            setModelStatus("Preparando la reindexación…");
          }
        }
        schedulePoll();
      } else {
        setUploadStatus("");
        hideModelsProgress();
        state.reindexSample = null;
        updateEmbeddingHint();
        if (state.modelsHadWork && state.modelsLoaded && !state.modelsApplying) {
          state.modelsHadWork = false;
          setModelStatus("Modelos listos.");
        }
      }
    } catch (error) {
      if (!silent) setUploadError(error.message);
    }
  }

  function schedulePoll() {
    if (state.pollTimer) return;
    state.pollTimer = setTimeout(async () => {
      state.pollTimer = null;
      await refreshDocs(true);
    }, 1200);
  }

  async function setupSession() {
    if (state.settingUp) return;
    state.settingUp = true;
    try {
      await ensureSession();
      await refreshDocs();
      loadHistory();
      loadDraft();
      state.sessionReady = true;
      setUploadError("");
    } finally {
      state.settingUp = false;
    }
  }

  // ---------------------------------------------------------------- upload
  async function uploadFiles(fileList) {
    const files = Array.from(fileList || []).filter((file) =>
      file.name.toLowerCase().endsWith(".pdf")
    );
    if (!files.length) {
      setUploadError("Solo se aceptan archivos PDF.");
      return;
    }
    if (state.docs.length + files.length > 10) {
      setUploadError("El máximo es 10 PDFs por sesión.");
      return;
    }
    if (!state.sessionId) {
      setUploadError("El agente todavía no está conectado. Probá de nuevo en unos segundos.");
      return;
    }
    setUploadError("");
    let uploaded = 0;
    const failures = [];
    for (let index = 0; index < files.length; index += 1) {
      const file = files[index];
      setUploadStatus(`Subiendo ${index + 1}/${files.length}: ${file.name}…`);
      const data = new FormData();
      data.append("session_id", state.sessionId);
      data.append("files", file);
      try {
        await api("api/agente/upload", { method: "POST", body: data });
        uploaded += 1;
      } catch (error) {
        failures.push(`${file.name}: ${error.message}`);
      }
    }
    if (failures.length) {
      setUploadError(failures.join(" · "));
    }
    if (uploaded) {
      setUploadStatus(`${uploaded} PDF${uploaded === 1 ? "" : "s"} en cola de indexación.`);
      await refreshDocs();
      schedulePoll();
      notify(DOCS_REVISION_KEY);
    } else {
      setUploadStatus("");
    }
    fileInput.value = "";
  }

  async function removeDoc(id) {
    if (!state.sessionId) return;
    const doc = state.docs.find((item) => item.id === id);
    if (!doc) return;
    state.docs = state.docs.filter((item) => item.id !== id);
    renderDocs();
    renderChatStatus();
    setUploadError("");
    setUploadStatus(`Quitando ${doc.name}…`);
    try {
      await api(
        `api/agente/docs/${encodeURIComponent(id)}?session_id=${encodeURIComponent(state.sessionId)}`,
        { method: "DELETE" }
      );
      await refreshDocs();
    } catch (error) {
      setUploadError(error.message);
      await refreshDocs();
    } finally {
      setUploadStatus("");
      notify(DOCS_REVISION_KEY);
    }
  }

  // ---------------------------------------------------------------- chat
  function historyKey() {
    return `${HISTORY_PREFIX}${state.sessionId}`;
  }

  function draftKey() {
    return `${DRAFT_PREFIX}${state.sessionId}`;
  }

  function notify(key) {
    try {
      localStorage.setItem(key, `${Date.now()}:${Math.random()}`);
    } catch {
      // private mode: cross-tab sync is a convenience
    }
  }

  function saveDraft() {
    if (!state.sessionId || !question) return;
    clearTimeout(draftTimer);
    draftTimer = setTimeout(() => {
      try {
        localStorage.setItem(draftKey(), question.value);
      } catch {
        // ignore quota/private mode
      }
    }, 200);
  }

  function loadDraft() {
    if (!state.sessionId || !question) return;
    try {
      question.value = localStorage.getItem(draftKey()) || "";
    } catch {
      // ignore
    }
  }

  function saveHistory() {
    if (!state.sessionId) return;
    try {
      localStorage.setItem(historyKey(), JSON.stringify(state.messages.slice(-MAX_HISTORY)));
    } catch {
      // private mode or quota: history is a convenience, not a requirement
    }
  }

  function loadHistory() {
    if (!state.sessionId) return;
    try {
      const raw = localStorage.getItem(historyKey());
      state.messages = raw ? JSON.parse(raw) : [];
    } catch {
      state.messages = [];
    }
    renderHistory();
  }

  function scrollMessages() {
    messagesEl.scrollTop = messagesEl.scrollHeight;
  }

  function sourceList(sources) {
    if (!sources || !sources.length) return null;
    const details = el("details", "agent-sources");
    details.append(el("summary", "", `Fuentes (${sources.length})`));
    const list = el("ol");
    for (const source of sources) {
      const item = el("li");
      const head = el("span", "agent-source-head");
      head.append(el("span", "agent-source-index", `[${source.number}]`));
      const pageEnd = source.page_end && source.page_end !== source.page ? `–${source.page_end}` : "";
      head.append(el("span", "agent-source-page", `p. ${source.page}${pageEnd}`));
      head.append(el("span", "agent-source-doc", source.doc_name));
      if (source.section) {
        head.append(el("span", "agent-source-section", source.section));
      }
      head.append(
        el("span", "agent-source-score mono muted", Number(source.score).toFixed(3))
      );
      item.append(head);
      item.append(el("p", "agent-source-snippet", source.snippet || ""));
      list.append(item);
    }
    details.append(list);
    return details;
  }

  function metricsNode(metrics) {
    const details = el("details", "agent-metrics");
    details.append(el("summary", "", "Métricas"));
    const dl = el("dl");
    const add = (label, value) => {
      dl.append(el("dt", "", label), el("dd", "", value));
    };
    const usage = metrics.usage || {};
    const prompt = usage.prompt_tokens ?? usage.prompt_eval_count;
    const completion = usage.completion_tokens ?? usage.eval_count;
    const reasoning = usage.completion_tokens_details?.reasoning_tokens;

    add(
      "Fuentes",
      `${int(metrics.sources || 0)} · top ${fmt(metrics.top_score, 3)} · media ${fmt(metrics.mean_score, 3)}`
    );
    add(
      "Contexto",
      `${int(metrics.context_chars || 0)} caracteres · ~${int(metrics.context_tokens_est || 0)} tokens · top_k ${int(metrics.top_k || 0)} · min ${fmt(metrics.min_score, 2)}`
    );
    add("Chat", `${metrics.chat_provider} · ${metrics.chat_model}`);
    add("Embeddings", `${metrics.embed_provider} · ${metrics.embed_model}`);
    add("Retrieval", `${fmt(metrics.retrieval_ms, 0)} ms`);
    add("Generación", `${fmt(metrics.generation_ms, 0)} ms`);
    add("Total", `${fmt(metrics.total_ms, 0)} ms`);
    if (prompt !== undefined || completion !== undefined) {
      let tokens = `entrada ${int(prompt || 0)} · salida ${int(completion || 0)}`;
      if (reasoning !== undefined && reasoning !== null) {
        tokens += ` · razonamiento ${int(reasoning)}`;
      }
      add("Tokens", tokens);
    }
    details.append(dl);
    return details;
  }

  // ---------------------------------------------------------------- rich text
  const HTML_ESCAPES = { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" };

  function escapeHtml(text) {
    return String(text ?? "").replace(/[&<>"]/g, (ch) => HTML_ESCAPES[ch]);
  }

  function mathNode(tex, display) {
    if (window.katex) {
      try {
        return window.katex.renderToString(tex, {
          displayMode: display,
          throwOnError: false,
          strict: "ignore",
        });
      } catch {
        // fall through to plain text
      }
    }
    return escapeHtml(display ? `$$${tex}$$` : `$${tex}$`);
  }

  function looksLikeMath(tex) {
    if (!/[\\^_{}=]/.test(tex)) return false;
    return !/^\s|\s$/.test(tex);
  }

  function inlineFormat(text) {
    return text
      .replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>")
      .replace(/__([^_\n]+)__/g, "<strong>$1</strong>")
      .replace(/(^|[\s(])\*([^*\n]+)\*(?=$|[\s).,;:!?])/g, "$1<em>$2</em>")
      .replace(/(^|[\s(])_([^_\n]+)_(?=$|[\s).,;:!?])/g, "$1<em>$2</em>");
  }

  function markdownBlocks(text) {
    const out = [];
    for (const raw of text.split(/\n{2,}/)) {
      const block = raw.trim();
      if (!block) continue;
      if (/^\u0000\d+\u0000$/.test(block)) {
        out.push(block);
        continue;
      }
      const lines = block.split("\n");
      const heading = block.match(/^(#{1,4})\s+(.+)$/);
      if (heading && lines.length === 1) {
        out.push(`<p class="agent-md-head">${inlineFormat(heading[2])}</p>`);
        continue;
      }
      if (lines.every((line) => /^[-*•]\s+/.test(line.trim()))) {
        const items = lines.map(
          (line) => `<li>${inlineFormat(line.replace(/^[-*•]\s+/, "").trim())}</li>`
        );
        out.push(`<ul>${items.join("")}</ul>`);
        continue;
      }
      if (lines.every((line) => /^\d+[.)]\s+/.test(line.trim()))) {
        const items = lines.map(
          (line) => `<li>${inlineFormat(line.replace(/^\d+[.)]\s+/, "").trim())}</li>`
        );
        out.push(`<ol>${items.join("")}</ol>`);
        continue;
      }
      out.push(
        `<p>${lines.map((line) => inlineFormat(line.trim())).join("<br>")}</p>`
      );
    }
    return out.join("");
  }

  function renderMarkdown(raw) {
    const stored = [];
    const protect = (html) => {
      stored.push(html);
      return `\u0000${stored.length - 1}\u0000`;
    };
    let text = String(raw || "").replace(/\r\n/g, "\n");

    text = text.replace(/```[a-zA-Z0-9+#.-]*\n?([\s\S]*?)```/g, (_m, code) =>
      protect(`<pre><code>${escapeHtml(code.replace(/\n$/, ""))}</code></pre>`)
    );
    text = text.replace(/\$\$([\s\S]+?)\$\$/g, (_m, tex) =>
      protect(mathNode(tex.trim(), true))
    );
    text = text.replace(/\\\[([\s\S]+?)\\\]/g, (_m, tex) =>
      protect(mathNode(tex.trim(), true))
    );
    text = text.replace(/\\\(([\s\S]+?)\\\)/g, (_m, tex) =>
      protect(mathNode(tex.trim(), false))
    );
    text = text.replace(/\$([^$\n]+?)\$/g, (match, tex) =>
      looksLikeMath(tex) ? protect(mathNode(tex.trim(), false)) : match
    );
    text = text.replace(/`([^`\n]+)`/g, (_m, code) =>
      protect(`<code>${escapeHtml(code)}</code>`)
    );

    text = escapeHtml(text);
    let html = markdownBlocks(text);
    html = html.replace(/\u0000(\d+)\u0000/g, (_m, index) => stored[Number(index)] ?? "");
    return html;
  }

  function paintRich(bubble, text) {
    if (!bubble) return;
    bubble.classList.add("is-rich");
    bubble.innerHTML = renderMarkdown(text);
  }

  function messageNode(message) {
    const article = el("article", `agent-msg agent-msg--${message.role}`);
    if (message.kind === "refusal") article.classList.add("is-refusal");
    if (message.kind === "error") article.classList.add("is-error");
    const bubble = el("div", "agent-bubble");
    const rich =
      message.role === "assistant" &&
      message.kind !== "refusal" &&
      message.kind !== "error";
    if (rich) {
      paintRich(bubble, message.text || "");
    } else {
      bubble.textContent = message.text;
    }
    article.append(bubble);
    if (message.role === "assistant" && message.metrics) {
      article.append(metricsNode(message.metrics));
    }
    if (message.role === "assistant" && message.sources && message.sources.length) {
      const slot = el("div", "agent-sources-slot");
      const details = sourceList(message.sources);
      if (details) slot.append(details);
      article.append(slot);
    }
    return article;
  }

  function renderHistory() {
    messagesEl.replaceChildren();
    if (!state.messages.length) {
      renderEmptyChat();
      return;
    }
    for (const message of state.messages) {
      messagesEl.append(messageNode(message));
    }
    scrollMessages();
  }

  function addUserMessage(text) {
    if (messagesEl.querySelector(".agent-empty")) {
      messagesEl.replaceChildren();
    }
    messagesEl.append(messageNode({ role: "user", text }));
    scrollMessages();
  }

  function createStreamingMessage() {
    if (messagesEl.querySelector(".agent-empty")) {
      messagesEl.replaceChildren();
    }
    const article = el("article", "agent-msg agent-msg--assistant is-pending");
    const bubble = el("div", "agent-bubble");
    const typing = el("span", "agent-typing");
    typing.append(el("i"), el("i"), el("i"));
    bubble.append(typing);
    const metricsSlot = el("div", "agent-metrics-slot");
    const sourcesSlot = el("div", "agent-sources-slot");
    article.append(bubble, metricsSlot, sourcesSlot);
    messagesEl.append(article);
    scrollMessages();
    messagesEl.setAttribute("aria-busy", "true");
    return {
      role: "assistant",
      text: "",
      sources: [],
      metrics: null,
      kind: null,
      article,
      bubble,
      metricsSlot,
      sourcesSlot,
    };
  }

  function appendDelta(message, delta) {
    if (!message.text) {
      message.bubble.replaceChildren();
    }
    message.text += delta;
    message.bubble.textContent = message.text;
    scrollMessages();
  }

  function setSources(message, sources) {
    message.sources = sources || [];
    message.sourcesSlot.replaceChildren();
    const details = sourceList(message.sources);
    if (details) message.sourcesSlot.append(details);
  }

  function setRefusal(message, text) {
    message.kind = "refusal";
    message.text = text;
    message.sources = [];
    message.metrics = null;
    message.sourcesSlot.replaceChildren();
    message.metricsSlot.replaceChildren();
    message.bubble.classList.remove("is-rich");
    message.bubble.textContent = text;
    message.article.classList.remove("is-pending");
    message.article.classList.add("is-refusal");
  }

  function setError(message, text) {
    message.kind = "error";
    message.text = text;
    message.metrics = null;
    message.metricsSlot.replaceChildren();
    message.bubble.classList.remove("is-rich");
    message.bubble.textContent = text;
    message.article.classList.remove("is-pending");
    message.article.classList.add("is-error");
  }

  function handleEvent(event, message) {
    switch (event.type) {
      case "sources":
        setSources(message, event.sources);
        break;
      case "delta":
        appendDelta(message, event.text || "");
        break;
      case "refusal":
        setRefusal(message, event.text || "No puedo responder esa pregunta.");
        break;
      case "error":
        setError(message, event.text || "El modelo local no respondió.");
        break;
      case "done":
        if (!message.text) {
          setError(message, "El modelo no devolvió texto.");
        }
        if (event.metrics) {
          message.metrics = event.metrics;
          message.metricsSlot.replaceChildren(metricsNode(event.metrics));
        }
        if (!message.kind && message.text) {
          paintRich(message.bubble, message.text);
          scrollMessages();
        }
        message.article.classList.remove("is-pending");
        break;
      default:
        break;
    }
  }

  async function readStream(response, message) {
    if (!response.body) {
      const data = await response.json().catch(() => null);
      if (data) handleEvent(data, message);
      return;
    }
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      let index;
      while ((index = buffer.indexOf("\n")) >= 0) {
        const line = buffer.slice(0, index).trim();
        buffer = buffer.slice(index + 1);
        if (!line) continue;
        try {
          handleEvent(JSON.parse(line), message);
        } catch {
          // ignore a malformed line and keep the stream alive
        }
      }
    }
    buffer += decoder.decode();
    if (buffer.trim()) {
      try {
        handleEvent(JSON.parse(buffer), message);
      } catch {
        // ignore trailing noise
      }
    }
  }

  async function sendQuestion(raw, mode = "") {
    const text = (raw || "").trim();
    if (!text || state.busy) return;
    if (!state.sessionId) {
      setUploadError("El agente todavía no está conectado. Esperá a que el RAG esté en línea.");
      return;
    }
    state.busy = true;
    send.disabled = true;
    question.value = "";
    const history = state.messages
      .filter((message) => message.text && (!message.kind || message.kind === "assistant"))
      .slice(-24)
      .map((message) => ({ role: message.role, text: message.text.slice(0, 2000) }));
    state.messages.push({ role: "user", text });
    addUserMessage(text);
    saveHistory();
    saveDraft();

    const message = createStreamingMessage();
    try {
      const response = await fetch("api/agente/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ session_id: state.sessionId, message: text, history, mode }),
      });
      if (!response.ok) {
        const data = await response.json().catch(() => ({}));
        throw new Error(data.error || `Error ${response.status}`);
      }
      await readStream(response, message);
    } catch (error) {
      if (!message.text) {
        setError(message, error.message || "No se pudo conectar con el agente.");
      }
    } finally {
      messagesEl.removeAttribute("aria-busy");
      state.messages.push({
        role: "assistant",
        text: message.text,
        sources: message.sources,
        metrics: message.metrics,
        kind: message.kind || null,
      });
      saveHistory();
      state.busy = false;
      send.disabled = false;
      question.focus();
    }
  }

  // ---------------------------------------------------------------- health
  async function pingRag() {
    try {
      const health = await api("api/agente/health");
      updateCurrentHints(health);
      const chatBadge = $("#chat-badge");
      if (health.chat_online === false || health.embed_online === false) {
        ragBadge.dataset.state = "down";
        ragBadge.textContent =
          health.chat_online === false ? "Generación sin conexión" : "Embeddings sin conexión";
        setModelsDot("error");
      } else {
        ragBadge.dataset.state = "up";
        ragBadge.textContent = `RAG en línea · ${health.chat_model}`;
        if (state.modelsLoaded && !state.modelsError) updateModelsDot();
      }
      if (chatBadge) {
        const provider =
          health.chat_provider === "opencode-go" || health.chat_provider === "opencode"
            ? "OpenCode Go"
            : "Ollama";
        chatBadge.textContent = `${provider} · ${health.chat_model}`;
      }
      if (embeddingBadge) {
        const provider = health.embed_provider === "opencode-go" ? "OpenCode Go" : "Ollama";
        embeddingBadge.textContent = `${provider} · ${health.embed_model}`;
      }
      if (!state.sessionReady && !state.settingUp) {
        await setupSession().catch((error) => setUploadError(error.message));
      }
    } catch {
      ragBadge.dataset.state = "down";
      ragBadge.textContent = "RAG sin conexión";
    }
  }

  function setModelStatus(text, isError = false) {
    if (!modelStatus) return;
    modelStatus.textContent = text || "";
    modelStatus.classList.toggle("is-error", Boolean(isError));
  }

  function setModelsDot(stateName) {
    if (!modelsDot) return;
    modelsDot.dataset.state = stateName;
    modelsDot.title =
      {
        wait: "Cargando modelos",
        busy: "Aplicando o reindexando",
        ready: "Modelos listos",
        error: "Error de modelos",
      }[stateName] || "";
  }

  function updateModelsDot() {
    if (!state.modelsLoaded) {
      setModelsDot("wait");
      return;
    }
    if (state.modelsError) {
      setModelsDot("error");
      return;
    }
    if (state.modelsApplying) {
      setModelsDot("busy");
      return;
    }
    if (state.docs.some((doc) => doc.status === "pending" || doc.status === "processing")) {
      setModelsDot("busy");
      return;
    }
    setModelsDot("ready");
  }

  function providerLabel(provider) {
    if (provider === "opencode-go") return "OpenCode Go";
    if (provider === "ollama") return "Ollama local";
    return provider || "—";
  }

  function updateCurrentHints(current) {
    if (!current) return;
    if (chatCurrent) {
      const value = `${providerLabel(current.chat_provider)} · ${current.chat_model || "—"}`;
      chatCurrent.textContent = value;
      chatCurrent.title = value;
    }
    if (embeddingCurrent) {
      const value = `${providerLabel(current.embed_provider)} · ${current.embed_model || "—"}`;
      embeddingCurrent.textContent = value;
      embeddingCurrent.title = value;
    }
  }

  function fillModelSelect(select, items, current) {
    select.replaceChildren();
    const groups = new Map();
    for (const item of items || []) {
      const provider = item.provider || "otro";
      if (!groups.has(provider)) groups.set(provider, []);
      groups.get(provider).push(item);
    }
    for (const [provider, entries] of groups) {
      const group = document.createElement("optgroup");
      group.label = providerLabel(provider);
      for (const item of entries) {
        const cost =
          item.free === false && item.cost_input ? ` · $${item.cost_input}/M` : "";
        const option = el("option", "", `${item.model || item.label}${cost}`);
        option.value = item.value;
        option.dataset.provider = provider;
        option.dataset.model = item.model || "";
        option.dataset.free = item.free === false ? "0" : "1";
        group.append(option);
      }
      select.append(group);
    }
    if (!select.options.length) {
      const option = el("option", "", "Sin modelos disponibles");
      option.value = "";
      option.disabled = true;
      select.append(option);
    }
    if (current && Array.from(select.options).some((option) => option.value === current)) {
      select.value = current;
    }
  }

  const EMBED_SECONDS_PER_BATCH = {
    "qwen3-embedding-8b": 1.0,
    "text-embedding-3-small": 0.8,
    "gemini-embedding-2": 1.4,
    "embeddinggemma-2:270m": 1.1,
    "qwen3-embedding:0.6b": 3.4,
  };

  function updateEmbeddingHint() {
    if (!embeddingHint || !embeddingModelSelect) return;
    const option = embeddingModelSelect.selectedOptions[0];
    if (!option || !option.dataset.provider) {
      embeddingHint.textContent =
        "Indexa y busca. Cambiarlo reindexa todas las sesiones y desactiva la biblioteca si no es text-embedding-3-small.";
      return;
    }
    const model = option.dataset.model || "";
    const perBatch = EMBED_SECONDS_PER_BATCH[model] || 1.5;
    const pages = state.docs.reduce((sum, doc) => sum + (doc.pages || 0), 0);
    const incomplete = state.docs.some(
      (doc) => (doc.status === "pending" || doc.status === "processing") && !doc.chunks
    );
    let chunks = state.docs.reduce((sum, doc) => sum + (doc.chunks || 0), 0);
    if (!chunks || incomplete) {
      chunks = Math.round(pages * 5.5) || chunks || 1000;
    }
    const minutes = Math.max(1, Math.ceil(((chunks / 8) * perBatch) / 60));
    if (option.dataset.provider === "opencode-go") {
      embeddingHint.textContent = `Remoto: reindexa en segundo plano, ~${minutes} min por ${int(
        chunks
      )} fragmentos. La biblioteca exige text-embedding-3-small.`;
    } else {
      embeddingHint.textContent = `Local y gratis: ~${minutes} min por ${int(
        chunks
      )} fragmentos en tu equipo. Reindexa todas las sesiones y desactiva la biblioteca.`;
    }
  }

  function hideModelsProgress() {
    if (!modelsProgress) return;
    modelsProgress.hidden = true;
    modelsProgress.setAttribute("aria-valuenow", "0");
    if (modelsProgressFill) modelsProgressFill.style.width = "0%";
  }

  function setReindexProgress(done, total, verb = "Reindexando") {
    const percent = total ? Math.min(100, Math.round((done / total) * 100)) : 0;
    if (modelsProgress) {
      modelsProgress.hidden = false;
      modelsProgress.setAttribute("aria-valuenow", String(percent));
    }
    if (modelsProgressFill) modelsProgressFill.style.width = `${Math.max(3, percent)}%`;
    if (!total) {
      setModelStatus("Preparando la reindexación…");
      return;
    }
    if (done >= total) {
      setModelStatus("Guardando el índice…");
      return;
    }
    const now = Date.now();
    if (!state.reindexSample) {
      state.reindexSample = { at: now, done };
    }
    let eta = "";
    const sample = state.reindexSample;
    const elapsed = (now - sample.at) / 1000;
    const rate = elapsed > 1 ? (done - sample.done) / elapsed : 0;
    if (rate > 0) {
      const remaining = Math.max(0, (total - done) / rate);
      eta = remaining >= 90 ? ` · ~${Math.ceil(remaining / 60)} min` : ` · ~${Math.ceil(remaining)} s`;
    }
    setModelStatus(`${verb} ${int(done)}/${int(total)} (${percent} %)${eta}…`);
  }

  function cacheModels(data) {
    try {
      localStorage.setItem(MODELS_CACHE_KEY, JSON.stringify({ at: Date.now(), data }));
    } catch {
      // private mode: the catalog is still usable for this page
    }
  }

  function readModelsCache() {
    try {
      const raw = localStorage.getItem(MODELS_CACHE_KEY);
      if (!raw) return null;
      const parsed = JSON.parse(raw);
      if (!parsed || !parsed.data || Date.now() - parsed.at > 12 * 3600 * 1000) return null;
      return parsed.data;
    } catch {
      return null;
    }
  }

  function renderModels(data, cached = false) {
    fillModelSelect(chatModelSelect, data.chat || [], data.current?.chat_value);
    fillModelSelect(embeddingModelSelect, data.embedding || [], data.current?.embed_value);
    updateCurrentHints(data.current);
    updateEmbeddingHint();
    cacheModels(data);
    state.modelsLoaded = true;
    state.modelsError = false;
    updateModelsDot();
    setModelStatus(cached ? "Modelos en caché. Actualizando…" : "Modelos listos.");
  }

  async function loadModels(force = false) {
    const cached = readModelsCache();
    if (cached && !force) renderModels(cached, true);
    if (modelsRefresh) modelsRefresh.disabled = true;
    try {
      const data = await api("api/agente/models");
      renderModels(data);
    } catch (error) {
      if (cached) {
        setModelStatus("No se pudo actualizar; usando los modelos en caché.", true);
      } else {
        try {
          const health = await api("api/agente/health");
          const fallback = {
            chat: [
              {
                value: health.chat_value,
                label: health.chat_value,
                provider: health.chat_provider,
                model: health.chat_model,
              },
            ],
            embedding: [
              {
                value: health.embed_value,
                label: health.embed_value,
                provider: health.embed_provider,
                model: health.embed_model,
              },
            ],
            current: health,
          };
          renderModels(fallback);
          setModelStatus("Catálogo no disponible; usando el modelo actual.", true);
        } catch {
          state.modelsError = true;
          setModelsDot("error");
          setModelStatus(error.message, true);
        }
      }
    } finally {
      if (modelsRefresh) modelsRefresh.disabled = false;
    }
  }

  async function applyModels() {
    if (!chatModelSelect || !embeddingModelSelect) return;
    chatModelSelect.disabled = true;
    embeddingModelSelect.disabled = true;
    state.modelsApplying = true;
    state.modelsError = false;
    updateModelsDot();
    setModelStatus("Aplicando modelos…");
    let failed = false;
    try {
      const data = await api("api/agente/models", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          chat: chatModelSelect.value,
          embedding: embeddingModelSelect.value,
        }),
      });
      updateCurrentHints(data.models);
      const reindexed = data.reindexed || [];
      if (reindexed.length) {
        state.modelsHadWork = true;
        state.reindexSample = null;
        setModelStatus(`Reindexando en segundo plano con ${embeddingModelSelect.value}…`);
      } else {
        setModelStatus("Modelos actualizados.");
        hideModelsProgress();
      }
      await pingRag();
      notify(MODELS_REVISION_KEY);
      refreshPresetStatus();
      if (reindexed.length) {
        await refreshDocs();
        schedulePoll();
        notify(DOCS_REVISION_KEY);
      }
    } catch (error) {
      failed = true;
      state.modelsError = true;
      setModelsDot("error");
      setModelStatus(error.message, true);
      await loadModels(true).catch(() => {});
    } finally {
      state.modelsApplying = false;
      chatModelSelect.disabled = false;
      embeddingModelSelect.disabled = false;
      if (!failed) updateModelsDot();
    }
  }

  function setLocalDot(stateName) {
    if (!localDot) return;
    localDot.dataset.state = stateName;
    localDot.title =
      {
        wait: "Comprobando el PC",
        off: "Modelos locales apagados",
        busy: "Conectando o esperando a Ollama",
        ready: "Ollama local conectado",
        error: "PC no disponible",
      }[stateName] || "";
  }

  function renderLocal(status) {
    state.localStatus = status || null;
    state.localEnabled = Boolean(status && status.enabled);
    if (!localToggle || !localHint) return;
    if (!status) {
      setLocalDot("wait");
      localHint.textContent = "No se pudo consultar el control de Ollama.";
      localToggle.disabled = true;
      localToggle.textContent = "Conectar";
      return;
    }
    if (!status.configured) {
      setLocalDot("off");
      localHint.textContent = "El control de Ollama no está configurado en el servidor.";
      localToggle.disabled = true;
      localToggle.textContent = "No disponible";
      return;
    }
    if (!status.control_online) {
      setLocalDot("error");
      localHint.textContent =
        "PC apagado o fuera de Tailscale. Los modelos locales no están disponibles.";
      localToggle.disabled = !state.localEnabled;
      localToggle.textContent = state.localEnabled ? "Desconectar" : "PC no disponible";
      return;
    }
    if (state.localEnabled) {
      setLocalDot(status.ollama ? "ready" : "busy");
      const grace = status.remaining > 0 ? ` · ${status.remaining}s de gracia` : "";
      localHint.textContent = `Conectado. Ollama se apagará al cerrar la pestaña o caducar la sesión${grace}.`;
      localToggle.disabled = false;
      localToggle.textContent = "Desconectar";
      return;
    }
    setLocalDot("off");
    localHint.textContent = "Apagado. Se enciende solo cuando lo pidas y se apaga al terminar.";
    localToggle.disabled = false;
    localToggle.textContent = "Conectar";
  }

  async function refreshLocalStatus() {
    try {
      const data = await api("api/agente/local/status");
      renderLocal(data.local);
      if (data.models) updateCurrentHints(data.models);
      return data.local;
    } catch (error) {
      renderLocal({ configured: false, control_online: false, error: error.message });
      return null;
    }
  }

  function stopLocalHeartbeat() {
    if (state.localHeartbeatTimer) {
      clearInterval(state.localHeartbeatTimer);
      state.localHeartbeatTimer = null;
    }
  }

  function startLocalHeartbeat() {
    stopLocalHeartbeat();
    state.localHeartbeatTimer = setInterval(async () => {
      try {
        const data = await api("api/agente/local/heartbeat", { method: "POST" });
        renderLocal(data.local);
      } catch {
        stopLocalHeartbeat();
        await refreshLocalStatus();
      }
    }, 30000);
  }

  async function toggleLocal() {
    if (!localToggle) return;
    if (state.localEnabled) {
      localToggle.disabled = true;
      localToggle.textContent = "Desconectando…";
      setLocalDot("busy");
      try {
        const data = await api("api/agente/local/disable", { method: "POST" });
        renderLocal(data.local);
        stopLocalHeartbeat();
        await loadModels(true);
        await pingRag();
        notify(LOCAL_REVISION_KEY);
        notify(MODELS_REVISION_KEY);
      } catch (error) {
        setModelStatus(error.message, true);
        setLocalDot("error");
        await refreshLocalStatus();
      }
      return;
    }

    const confirmed = window.confirm(
      "¿Conectar Ollama de este PC?\n\n" +
        "Se iniciará el servicio en tu PC y se apagará cuando cierres esta pestaña, " +
        "pulse Desconectar o caduque la sesión. Mientras esté conectado, la página " +
        "podrá usar los modelos locales además de OpenCode Go."
    );
    if (!confirmed) return;

    localToggle.disabled = true;
    localToggle.textContent = "Conectando…";
    setLocalDot("busy");
    try {
      const data = await api("api/agente/local/enable", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ confirm: true }),
      });
      renderLocal(data.local);
      startLocalHeartbeat();
      await loadModels(true);
      notify(LOCAL_REVISION_KEY);
      notify(MODELS_REVISION_KEY);
      setModelStatus("Ollama local conectado. Elegí un modelo local si querés usarlo.");
    } catch (error) {
      setModelStatus(error.message, true);
      setLocalDot("error");
      await refreshLocalStatus();
    }
  }

  function initTabs() {
    const panels = { docs: $("#panel-docs"), models: $("#panel-models") };
    const tabs = $$(".agent-tab");
    if (!tabs.length) return;

    const select = (name, focus = false) => {
      const target = panels[name] ? name : "docs";
      for (const tab of tabs) {
        const active = tab.dataset.tab === target;
        tab.setAttribute("aria-selected", String(active));
        tab.tabIndex = active ? 0 : -1;
        if (active && focus) tab.focus();
      }
      for (const [key, panel] of Object.entries(panels)) {
        if (panel) panel.hidden = key !== target;
      }
      localStorage.setItem("tam.rag.tab", target);
    };

    for (const tab of tabs) {
      tab.addEventListener("click", () => select(tab.dataset.tab));
      tab.addEventListener("keydown", (event) => {
        if (event.key !== "ArrowLeft" && event.key !== "ArrowRight") return;
        event.preventDefault();
        const index = tabs.indexOf(tab);
        const next =
          event.key === "ArrowRight"
            ? (index + 1) % tabs.length
            : (index - 1 + tabs.length) % tabs.length;
        select(tabs[next].dataset.tab, true);
      });
    }
    select(localStorage.getItem("tam.rag.tab") || "docs");
  }

  function initChatFocus() {
    if (!chatExpand || !workbench) return;
    chatExpand.addEventListener("click", () => {
      const expanded = workbench.classList.toggle("is-focus");
      chatExpand.textContent = expanded ? "Contraer" : "Expandir";
      chatExpand.setAttribute("aria-pressed", String(expanded));
    });
  }

  // ---------------------------------------------------------------- events
  drop.addEventListener("click", () => fileInput.click());
  drop.addEventListener("keydown", (event) => {
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      fileInput.click();
    }
  });
  fileInput.addEventListener("change", () => uploadFiles(fileInput.files));

  // Delegated so a polling re-render cannot swallow a click on the ×.
  docList.addEventListener("pointerdown", (event) => {
    const button = event.target.closest(".agent-doc-remove");
    if (!button) return;
    event.preventDefault();
    removeDoc(button.dataset.docId);
  });
  docList.addEventListener("keydown", (event) => {
    if (event.key !== "Enter" && event.key !== " ") return;
    const button = event.target.closest(".agent-doc-remove");
    if (!button) return;
    event.preventDefault();
    removeDoc(button.dataset.docId);
  });

  for (const name of ["dragover", "dragenter"]) {
    drop.addEventListener(name, (event) => {
      event.preventDefault();
      drop.classList.add("is-over");
    });
  }
  for (const name of ["dragleave", "dragend"]) {
    drop.addEventListener(name, () => drop.classList.remove("is-over"));
  }
  drop.addEventListener("drop", (event) => {
    event.preventDefault();
    drop.classList.remove("is-over");
    uploadFiles(event.dataTransfer.files);
  });

  form.addEventListener("submit", (event) => {
    event.preventDefault();
    sendQuestion(question.value);
  });

  question.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      form.requestSubmit();
    }
  });

  for (const chip of Array.from(document.querySelectorAll(".chip[data-question]"))) {
    chip.addEventListener("click", () => {
      sendQuestion(chip.dataset.question || "", chip.dataset.mode || "");
    });
  }

  if (chatModelSelect) chatModelSelect.addEventListener("change", applyModels);
  if (embeddingModelSelect) {
    embeddingModelSelect.addEventListener("change", () => {
      updateEmbeddingHint();
      applyModels();
    });
  }
  if (modelsRefresh) modelsRefresh.addEventListener("click", () => loadModels(true));
  if (localToggle) localToggle.addEventListener("click", toggleLocal);
  if (sessionCopy) sessionCopy.addEventListener("click", copySessionId);
  if (sessionPrevious) sessionPrevious.addEventListener("click", switchPreviousSession);
  if (loadCircuits) loadCircuits.addEventListener("click", loadCircuitsPreset);
  window.addEventListener("pagehide", () => {
    if (!state.localEnabled) return;
    const body = new Blob(
      [JSON.stringify({ session_id: state.sessionId })],
      { type: "application/json" }
    );
    navigator.sendBeacon("api/agente/local/disable", body);
  });
  document.addEventListener("visibilitychange", () => {
    if (!document.hidden && state.localEnabled) refreshLocalStatus();
  });

  if (question) question.addEventListener("input", saveDraft);

  window.addEventListener("storage", (event) => {
    if (!event.key) return;
    if (event.key === SESSION_KEY) {
      if (event.newValue && event.newValue !== state.sessionId) {
        state.sessionId = event.newValue;
        renderSessionId();
        renderPreviousSession();
        loadHistory();
        loadDraft();
        refreshDocs(true).catch(() => {});
      }
      return;
    }
    if (event.key === PREVIOUS_SESSION_KEY) {
      renderPreviousSession();
      return;
    }
    if (event.key === historyKey()) {
      if (!state.busy) loadHistory();
      return;
    }
    if (event.key === draftKey()) {
      if (document.activeElement !== question) {
        question.value = event.newValue || "";
      }
      return;
    }
    if (event.key === DOCS_REVISION_KEY) {
      refreshDocs(true).catch(() => {});
      return;
    }
    if (event.key === MODELS_REVISION_KEY) {
      loadModels(true).catch(() => {});
      pingRag();
      return;
    }
    if (event.key === LOCAL_REVISION_KEY) {
      refreshLocalStatus().then((status) => {
        if (status && status.enabled) startLocalHeartbeat();
        else stopLocalHeartbeat();
      });
      loadModels(true).catch(() => {});
      pingRag();
    }
  });

  $("#clear-chat").addEventListener("click", async () => {
    if (state.busy || state.settingUp) return;
    const confirmed = window.confirm(
      "Se borran el chat y los PDFs indexados de esta sesión, y se abre una sesión nueva. ¿Continuar?"
    );
    if (!confirmed) return;
    const old = state.sessionId;
    let deleted = true;
    if (old) {
      try {
        await api(`api/agente/session?session_id=${encodeURIComponent(old)}`, {
          method: "DELETE",
        });
      } catch {
        deleted = false;
      }
      try {
        localStorage.removeItem(historyKey());
        localStorage.removeItem(draftKey());
      } catch {
        // private mode: nothing to clear
      }
    }
    try {
      localStorage.removeItem(PREVIOUS_SESSION_KEY);
    } catch {
      // ignore
    }
    state.sessionId = null;
    state.sessionReady = false;
    state.messages = [];
    state.docs = [];
    state.readyChunks = 0;
    renderSessionId();
    renderDocs();
    renderChatStatus();
    try {
      const data = await api("api/agente/session", { method: "POST" });
      await switchSession(data.session_id, false);
      state.sessionReady = true;
      setUploadError("");
      setUploadStatus(
        deleted ? "Sesión nueva y limpia." : "Sesión nueva; la anterior no se pudo borrar."
      );
    } catch (error) {
      setUploadError(`No se pudo abrir la sesión nueva: ${error.message}`);
    }
    question.focus();
  });

  // ---------------------------------------------------------------- boot
  initTabs();
  initChatFocus();
  renderSessionId();
  renderPreviousSession();
  refreshPresetStatus();
  renderDocs();
  renderChatStatus();
  renderEmptyChat();
  loadModels().catch((error) => setModelStatus(error.message, true));
  refreshLocalStatus().then((status) => {
    if (status && status.enabled) startLocalHeartbeat();
  });
  setupSession()
    .catch((error) => setUploadError(`No se pudo abrir la sesión: ${error.message}`))
    .finally(() => {
      pingRag();
      setInterval(pingRag, 20000);
    });
})();
