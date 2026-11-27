"""Flask service: sessions, PDF upload, indexing status and the streaming chat."""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time

from flask import Flask, Response, jsonify, request, stream_with_context

from . import __version__, messages
from .config import Config
from .ingest import Indexer
from .local_models import LocalError, LocalModels
from .ollama_client import OllamaClient
from .models import ModelSelectionError, RuntimeModels
from .opencode_client import OpenCodeClient
from .pipeline import Pipeline
from .store import SessionNotFound, Store, StoreError, create_store

MAX_REQUEST_BYTES = 120 * 1024 * 1024


def build_chat(cfg: Config, ollama: OllamaClient) -> OllamaClient | OpenCodeClient:
    if cfg.chat_provider in {"opencode", "opencode-go"}:
        if not cfg.opencode_api_key:
            raise RuntimeError("OPENCODE_API_KEY no está configurada.")
        return OpenCodeClient(cfg.opencode_base_url, cfg.opencode_api_key, cfg.chat_model)
    return ollama


def create_app(
    config: Config | None = None,
    store: Store | None = None,
    ollama: OllamaClient | None = None,
    chat: OllamaClient | OpenCodeClient | None = None,
    models: RuntimeModels | None = None,
    indexer: Indexer | None = None,
    pipeline: Pipeline | None = None,
) -> Flask:
    cfg = config or Config.from_env()
    store = store or create_store(cfg)
    if models is None:
        # models.json owns the persisted selection. Only an explicitly supplied
        # local client is injected; defaulting it here silently replaced a remote
        # embedding after every restart.
        models = RuntimeModels(cfg, chat=chat, embedder=ollama)
    if pipeline is None:
        pipeline = Pipeline(cfg, store, models)
    if indexer is None:
        indexer = Indexer(store, models, cfg)

    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = MAX_REQUEST_BYTES
    app.config["TAM_CONFIG"] = cfg
    app.config["TAM_STORE"] = store
    app.config["TAM_MODELS"] = models
    app.config["TAM_PIPELINE"] = pipeline
    app.config["TAM_INDEXER"] = indexer
    app.config["TAM_READY"] = {"warmed": False, "warm_error": ""}

    template = cfg.circuits_session.strip()
    if template and hasattr(pipeline, "warm"):
        def _warm_template() -> None:
            try:
                pipeline.warm(template)
                app.config["TAM_READY"]["warmed"] = True
            except Exception as exc:  # noqa: BLE001
                app.config["TAM_READY"]["warm_error"] = str(exc)[:200]
                print(f"tam-rag warm error: {exc}", flush=True)

        threading.Thread(
            target=_warm_template, name="tam-rag-warm", daemon=True
        ).start()

    def reindex_all() -> list[str]:
        reindexed: list[str] = []
        for sid in store.sessions():
            try:
                if store.meta(sid).get("preset"):
                    continue
            except SessionNotFound:
                continue
            doc_ids = store.reset_index(sid)
            if doc_ids:
                indexer.submit(sid, doc_ids)
                reindexed.append(sid)
        return reindexed

    def resume_pending() -> None:
        """Pick up documents left pending by a restart or an aborted reindex."""
        for sid in store.sessions():
            try:
                docs = store.docs(sid)
            except SessionNotFound:
                continue
            pending = [
                doc["id"]
                for doc in docs
                if doc.get("status") in {"pending", "processing"}
            ]
            if pending:
                indexer.submit(sid, pending)

    def fallback_local_models() -> None:
        snapshot = models.snapshot()
        changed = False
        if snapshot["chat_provider"] == "ollama":
            models.set_chat(f"{cfg.chat_provider}/{cfg.chat_model}")
            changed = True
        if snapshot["embed_provider"] == "ollama":
            models.set_embedding(f"{cfg.embed_provider}/{cfg.embed_model}")
            reindex_all()
            changed = True
        if changed:
            models.invalidate_catalog()

    local = LocalModels(cfg, models, on_disable=fallback_local_models)
    app.config["TAM_LOCAL"] = local

    if cfg.local_control_url:
        snapshot = models.snapshot()
        if snapshot["chat_provider"] == "ollama" or snapshot["embed_provider"] == "ollama":
            try:
                fallback_local_models()
            except (ModelSelectionError, RuntimeError) as exc:
                print(f"local fallback al arrancar: {exc}", file=sys.stderr)

    resume_pending()

    def janitor() -> None:
        while True:
            try:
                removed = store.cleanup(force=True)
                if removed:
                    print(f"tam-rag cleanup: {len(removed)} sesiones vencidas", flush=True)
            except Exception as exc:  # never kill the sweeper
                print(f"tam-rag cleanup error: {exc}", flush=True)
            time.sleep(max(60, cfg.session_sweep_seconds))

    if cfg.session_sweep_seconds > 0:
        threading.Thread(target=janitor, name="tam-rag-janitor", daemon=True).start()

    health_cache = {"at": 0.0, "ollama": False, "chat": False}

    def session_id() -> str:
        sid = (request.args.get("session_id") or request.form.get("session_id") or "").strip()
        if not sid:
            payload = request.get_json(silent=True) or {}
            sid = str(payload.get("session_id", "")).strip()
        if not store.exists(sid):
            raise SessionNotFound("La sesión no existe. Recargá la página.")
        store.touch(sid)
        return sid

    @app.get("/live")
    def live():
        return jsonify(status="ok"), 200

    @app.get("/health")
    def health():
        now = time.monotonic()
        if now - health_cache["at"] > 60:
            health_cache["ollama"] = bool(models.embedder.available(timeout=2))
            health_cache["chat"] = bool(models.chat.available(timeout=2))
            health_cache["at"] = now
        snapshot = models.snapshot()
        return jsonify(
            status="ok",
            version=__version__,
            chat_provider=snapshot["chat_provider"],
            chat_model=snapshot["chat_model"],
            chat_value=snapshot["chat_value"],
            chat_online=health_cache["chat"],
            embed_provider=snapshot["embed_provider"],
            embed_model=snapshot["embed_model"],
            embed_value=snapshot["embed_value"],
            embed_online=health_cache["ollama"],
            ollama=health_cache["ollama"],
            local_enabled=models.local_enabled,
            local_configured=local.configured,
        )

    @app.get("/models")
    def list_models():
        return jsonify(models.available())

    @app.post("/models")
    def set_models():
        payload = request.get_json(silent=True) or {}
        chat_value = str(payload.get("chat", "")).strip()
        embedding = str(payload.get("embedding", "")).strip()
        if not chat_value and not embedding:
            return jsonify(error="Indicá al menos un modelo de chat o de embeddings."), 400
        reindexed: list[str] = []
        try:
            if chat_value:
                models.set_chat(chat_value)
            current_embedding = f"{models.embed_provider}/{models.embed_model}"
            if embedding and embedding != current_embedding:
                models.set_embedding(embedding)
                reindexed = reindex_all()
        except (ModelSelectionError, RuntimeError) as exc:
            return jsonify(error=str(exc)), 400
        return jsonify(models=models.snapshot(), reindexed=reindexed), 200

    @app.post("/reindex")
    def reindex():
        return jsonify(reindexed=reindex_all()), 200

    def circuits_template():
        return cfg.circuits_session.strip()

    @app.get("/preset/circuits")
    def preset_circuits_status():
        template = circuits_template()
        ready = False
        docs: list[dict] = []
        if template:
            try:
                docs = store.docs(template)
                ready = bool(docs) and all(
                    doc.get("status") == "ready" for doc in docs
                )
            except SessionNotFound:
                ready = False
        current = f"{models.embed_provider}/{models.embed_model}"
        expected = cfg.circuits_embedding.strip()
        return jsonify(
            ready=ready,
            docs=[
                {
                    "name": doc.get("name"),
                    "pages": doc.get("pages"),
                    "chunks": doc.get("chunks"),
                }
                for doc in docs
            ],
            embedding=expected,
            embedding_ok=not expected or current == expected,
            current=current,
        ), 200

    @app.post("/preset/circuits")
    def preset_circuits_create():
        template = circuits_template()
        if not template:
            return jsonify(error="La biblioteca de circuitos todavía no está preparada."), 503
        try:
            docs = store.docs(template)
        except SessionNotFound:
            return jsonify(error="La biblioteca de circuitos no existe en este servidor."), 503
        if not docs or any(doc.get("status") != "ready" for doc in docs):
            return jsonify(error="La biblioteca de circuitos todavía se está indexando."), 503
        expected = cfg.circuits_embedding.strip()
        current = f"{models.embed_provider}/{models.embed_model}"
        if expected and current != expected:
            return jsonify(
                error=f"La biblioteca se indexó con {expected}. Elegí ese embedding para usarla."
            ), 409
        try:
            sid = store.clone_session(template)
        except (SessionNotFound, OSError, ValueError) as exc:
            return jsonify(error=f"No se pudo abrir la biblioteca: {exc}"), 503
        return jsonify(session_id=sid, docs=store.docs(sid), models=models.snapshot()), 201

    @app.get("/local/status")
    def local_status():
        return jsonify(local=local.status(), models=models.snapshot()), 200

    @app.post("/local/enable")
    def local_enable():
        payload = request.get_json(silent=True) or {}
        if payload.get("confirm") is not True:
            return jsonify(error="Falta la confirmación explícita."), 400
        try:
            state = local.enable()
        except LocalError as exc:
            return jsonify(error=str(exc)), 503
        return jsonify(local=state, models=models.snapshot()), 200

    @app.post("/local/heartbeat")
    def local_heartbeat():
        try:
            state = local.heartbeat()
        except LocalError as exc:
            return jsonify(error=str(exc)), 503
        return jsonify(local=state), 200

    @app.post("/local/disable")
    def local_disable():
        return jsonify(local=local.disable(), models=models.snapshot()), 200

    @app.post("/session")
    def create_session():
        return jsonify(session_id=store.create_session()), 201

    @app.delete("/session")
    def delete_session():
        try:
            sid = session_id()
        except SessionNotFound as exc:
            return jsonify(error=str(exc)), 404
        try:
            for doc in store.docs(sid):
                indexer.cancel(sid, doc["id"])
            store.delete_session(sid)
        except StoreError as exc:
            return jsonify(error=str(exc)), 409
        return jsonify(ok=True), 200

    @app.get("/stats")
    def stats():
        try:
            sid = session_id()
            return jsonify(store.stats(sid)), 200
        except SessionNotFound as exc:
            return jsonify(error=str(exc)), 404

    @app.post("/upload")
    def upload():
        try:
            sid = session_id()
        except SessionNotFound as exc:
            return jsonify(error=str(exc)), 404
        files = [item for item in request.files.getlist("files") if item and item.filename]
        if not files:
            return jsonify(error="No se recibió ningún PDF."), 400
        if len(store.docs(sid)) + len(files) > cfg.max_docs:
            return jsonify(error=f"El máximo es {cfg.max_docs} PDFs por sesión."), 400

        limit = cfg.max_pdf_mb * 1024 * 1024
        prepared: list[tuple[str, bytes]] = []
        for item in files:
            if not item.filename.lower().endswith(".pdf"):
                return jsonify(error=f"«{item.filename}» no es un PDF."), 415
            raw = item.read(limit + 1)
            if not raw:
                return jsonify(error=f"«{item.filename}» está vacío."), 400
            if len(raw) > limit:
                return jsonify(
                    error=f"«{item.filename}» supera los {cfg.max_pdf_mb} MB."
                ), 413
            if not raw.startswith(b"%PDF-"):
                return jsonify(error=f"«{item.filename}» no parece un PDF válido."), 400
            prepared.append((item.filename, raw))

        created = []
        try:
            for name, raw in prepared:
                created.append(store.add_doc(sid, name, raw, cfg.max_docs))
        except StoreError as exc:
            return jsonify(error=str(exc)), 400
        indexer.submit(sid, [doc["id"] for doc in created])
        return jsonify(docs=created), 202

    @app.get("/status")
    def status():
        try:
            sid = session_id()
            meta = store.meta(sid)
            docs = meta["docs"]
            index = store.load_index(sid)
        except SessionNotFound as exc:
            return jsonify(error=str(exc)), 404
        return jsonify(
            docs=docs,
            ready_docs=sum(1 for doc in docs if doc["status"] == "ready"),
            ready_chunks=len(index.chunks),
            ttl_hours=cfg.session_ttl_hours,
            updated=meta.get("updated", 0),
        )

    @app.delete("/docs/<doc_id>")
    def delete_doc(doc_id: str):
        try:
            sid = session_id()
            indexer.cancel(sid, doc_id)
            store.remove_doc(sid, doc_id)
        except SessionNotFound as exc:
            return jsonify(error=str(exc)), 404
        except KeyError as exc:
            return jsonify(error=str(exc)), 404
        return jsonify(ok=True)

    @app.post("/chat")
    def chat():
        payload = request.get_json(silent=True) or {}
        sid = str(payload.get("session_id", "")).strip()
        message = str(payload.get("message", "")).strip()
        if not store.exists(sid):
            return jsonify(error="La sesión no existe. Recargá la página."), 404
        store.touch(sid)
        if not message:
            return jsonify(error=messages.EMPTY_QUESTION), 400

        raw_history = payload.get("history")
        history: list[dict] = []
        if isinstance(raw_history, list):
            for item in raw_history[-24:]:
                if not isinstance(item, dict):
                    continue
                role = item.get("role")
                text = item.get("text")
                if role in {"user", "assistant"} and isinstance(text, str) and text.strip():
                    history.append({"role": role, "text": text.strip()[:2000]})

        mode = str(payload.get("mode", "")).strip()

        def generate():
            try:
                for event in pipeline.answer_stream(sid, message, history, mode):
                    yield json.dumps(event, ensure_ascii=False) + "\n"
            except SessionNotFound as exc:
                yield json.dumps({"type": "error", "text": str(exc)}, ensure_ascii=False) + "\n"
            except Exception as exc:  # never leave the stream without a terminal event
                yield json.dumps(
                    {"type": "error", "text": messages.MODEL_ERROR, "detail": str(exc)},
                    ensure_ascii=False,
                ) + "\n"

        return Response(
            stream_with_context(generate()),
            mimetype="application/x-ndjson",
            headers={
                "Cache-Control": "no-store",
                "X-Accel-Buffering": "no",
            },
        )

    @app.errorhandler(413)
    def too_large(_error):
        return jsonify(
            error=f"El lote supera el límite de {MAX_REQUEST_BYTES // (1024 * 1024)} MB."
        ), 413

    @app.after_request
    def no_store(response: Response) -> Response:
        response.headers["Cache-Control"] = "no-store"
        return response

    return app


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="RAG local para TAM Labs.")
    parser.add_argument("--host", default=os.environ.get("RAG_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("RAG_PORT", "8010")))
    parser.add_argument("--check", action="store_true", help="Verifica embeddings y generación y sale.")
    args = parser.parse_args(argv)

    cfg = Config.from_env()
    if args.check:
        try:
            models = RuntimeModels(cfg)
        except Exception as exc:
            print(f"Modelos: FALTA ({exc})")
            return 1
        snapshot = models.snapshot()
        local = models.local.models()
        print(f"Ollama: {cfg.ollama_url}")
        print(f"Modelos locales: {', '.join(local) if local else 'ninguno'}")
        print(f"Chat actual: {snapshot['chat_value']}")
        print(f"Embeddings actuales: {snapshot['embed_value']}")
        ok_chat = models.chat.available()
        ok_embed = models.embedder.available()
        print(f"Chat: {'OK' if ok_chat else 'FALTA'}")
        print(f"Embeddings: {'OK' if ok_embed else 'FALTA'}")
        return 0 if ok_chat and ok_embed else 1

    app = create_app(cfg)
    snapshot = app.config["TAM_MODELS"].snapshot()
    print(
        f"tam-rag {__version__} en http://{args.host}:{args.port} "
        f"(chat={snapshot['chat_value']}, embeddings={snapshot['embed_value']}, datos={cfg.data_dir})"
    )
    app.run(host=args.host, port=args.port, threaded=True, debug=False, use_reloader=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
