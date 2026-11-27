import io
import json

from tam_rag.app import create_app
from tam_rag.config import Config
from tam_rag.pipeline import Pipeline
from tam_rag.store import Store

from conftest import FakeIndexer, FakeModels, FakeOllama


def build_client(tmp_path):
    config = Config(data_dir=tmp_path / "data", min_score=0.30)
    store = Store(config.data_dir, ttl_hours=1)
    ollama = FakeOllama()
    indexer = FakeIndexer(store)
    models = FakeModels(ollama)
    pipeline = Pipeline(config, store, models)
    app = create_app(
        config=config,
        store=store,
        ollama=ollama,
        models=models,
        indexer=indexer,
        pipeline=pipeline,
    )
    return app.test_client()


def test_session_upload_status_and_chat(tmp_path):
    client = build_client(tmp_path)
    response = client.post("/session")
    assert response.status_code == 201
    sid = response.get_json()["session_id"]

    response = client.post(
        "/upload",
        data={"session_id": sid, "files": (io.BytesIO(b"%PDF-1.4 fake"), "documento.pdf")},
        content_type="multipart/form-data",
    )
    assert response.status_code == 202
    doc = response.get_json()["docs"][0]
    assert doc["name"] == "documento.pdf"

    status = client.get(f"/status?session_id={sid}").get_json()
    assert status["docs"][0]["status"] == "ready"
    assert status["ready_chunks"] == 1

    response = client.post("/chat", json={"session_id": sid, "message": "¿De qué trata el documento?"})
    assert response.status_code == 200
    lines = [json.loads(line) for line in response.data.decode().splitlines() if line.strip()]
    assert lines[0]["type"] == "sources"
    assert lines[-1]["type"] == "done"


def test_rejects_non_pdf_and_unknown_session(tmp_path):
    client = build_client(tmp_path)
    sid = client.post("/session").get_json()["session_id"]
    response = client.post(
        "/upload",
        data={"session_id": sid, "files": (io.BytesIO(b"hola"), "nota.txt")},
        content_type="multipart/form-data",
    )
    assert response.status_code == 415
    response = client.get("/status?session_id=" + "0" * 32)
    assert response.status_code == 404


def test_health(tmp_path):
    client = build_client(tmp_path)
    payload = client.get("/health").get_json()
    assert payload["status"] == "ok"
    assert payload["ollama"] is True
    assert client.get("/live").get_json()["status"] == "ok"


def test_stats_and_delete_session(tmp_path):
    client = build_client(tmp_path)
    sid = client.post("/session").get_json()["session_id"]
    client.post(
        "/upload",
        data={"session_id": sid, "files": (io.BytesIO(b"%PDF-1.4 fake"), "documento.pdf")},
        content_type="multipart/form-data",
    )
    stats = client.get(f"/stats?session_id={sid}").get_json()
    assert stats["session_id"] == sid
    assert stats["chunks"] == 1
    assert stats["ready_docs"] == 1
    assert client.delete(f"/session?session_id={sid}").status_code == 200
    assert client.get(f"/status?session_id={sid}").status_code == 404
    assert client.get(f"/stats?session_id={sid}").status_code == 404


def test_chat_accepts_conversation_history(tmp_path):
    client = build_client(tmp_path)
    sid = client.post("/session").get_json()["session_id"]
    client.post(
        "/upload",
        data={"session_id": sid, "files": (io.BytesIO(b"%PDF-1.4 fake"), "documento.pdf")},
        content_type="multipart/form-data",
    )
    response = client.post(
        "/chat",
        json={
            "session_id": sid,
            "message": "ahora explicame cada una de esas",
            "history": [
                {"role": "user", "text": "¿Qué normas rigen las instalaciones solares?"},
                {"role": "assistant", "text": "RETIE, NTC 2050 y el Título 13."},
            ],
        },
    )
    assert response.status_code == 200
    lines = [json.loads(line) for line in response.data.decode().splitlines() if line.strip()]
    assert lines[-1]["type"] == "done"


def test_chat_ignores_malformed_history(tmp_path):
    client = build_client(tmp_path)
    sid = client.post("/session").get_json()["session_id"]
    client.post(
        "/upload",
        data={"session_id": sid, "files": (io.BytesIO(b"%PDF-1.4 fake"), "documento.pdf")},
        content_type="multipart/form-data",
    )
    response = client.post(
        "/chat",
        json={"session_id": sid, "message": "¿De qué trata el documento?", "history": "no-es-una-lista"},
    )
    assert response.status_code == 200
    lines = [json.loads(line) for line in response.data.decode().splitlines() if line.strip()]
    assert lines[-1]["type"] == "done"


def test_create_app_keeps_the_persisted_model_selection(tmp_path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "models.json").write_text(
        json.dumps(
            {
                "chat_provider": "opencode-go",
                "chat_model": "beam-free",
                "embed_provider": "opencode-go",
                "embed_model": "text-embedding-3-small",
            }
        ),
        encoding="utf-8",
    )
    config = Config(data_dir=data_dir, opencode_api_key="test")
    app = create_app(config=config)
    models = app.config["TAM_MODELS"]
    assert models.chat_provider == "opencode-go"
    assert models.chat_model == "beam-free"
    assert models.embed_provider == "opencode-go"
    assert models.embed_model == "text-embedding-3-small"
    assert models.embedder.model == "text-embedding-3-small"


def test_reindex_endpoint_resets_and_rebuilds(tmp_path):
    client = build_client(tmp_path)
    sid = client.post("/session").get_json()["session_id"]
    client.post(
        "/upload",
        data={"session_id": sid, "files": (io.BytesIO(b"%PDF-1.4 fake"), "documento.pdf")},
        content_type="multipart/form-data",
    )
    response = client.post("/reindex")
    assert response.status_code == 200
    assert sid in response.get_json()["reindexed"]
    status = client.get(f"/status?session_id={sid}").get_json()
    assert status["docs"][0]["status"] == "ready"
    assert status["ready_chunks"] == 1


def test_local_endpoints_are_off_by_default(tmp_path):
    client = build_client(tmp_path)
    status = client.get("/local/status").get_json()
    assert status["local"]["enabled"] is False
    assert status["local"]["configured"] is False
    assert client.post("/local/enable", json={}).status_code == 400
    assert client.post("/local/enable", json={"confirm": True}).status_code == 503
    assert client.post("/local/disable").status_code == 200


def test_chat_accepts_overview_mode(tmp_path):
    client = build_client(tmp_path)
    sid = client.post("/session").get_json()["session_id"]
    client.post(
        "/upload",
        data={"session_id": sid, "files": (io.BytesIO(b"%PDF-1.4 fake"), "documento.pdf")},
        content_type="multipart/form-data",
    )
    response = client.post(
        "/chat",
        json={"session_id": sid, "message": "Resumí los puntos principales.", "mode": "overview"},
    )
    assert response.status_code == 200
    lines = [json.loads(line) for line in response.data.decode().splitlines() if line.strip()]
    assert lines[-1]["type"] == "done"


def test_preset_circuits_is_unavailable_without_a_template(tmp_path):
    client = build_client(tmp_path)
    status = client.get("/preset/circuits").get_json()
    assert status["ready"] is False
    assert client.post("/preset/circuits").status_code == 503


def test_startup_resumes_pending_documents(tmp_path):
    config = Config(data_dir=tmp_path / "data", min_score=0.30)
    store = Store(config.data_dir, ttl_hours=1)
    sid = store.create_session()
    store.add_doc(sid, "pendiente.pdf", b"%PDF-1.4 fake", max_docs=5)

    ollama = FakeOllama()
    models = FakeModels(ollama)
    create_app(
        config=config,
        store=store,
        ollama=ollama,
        models=models,
        indexer=FakeIndexer(store),
        pipeline=Pipeline(config, store, models),
    )

    assert store.docs(sid)[0]["status"] == "ready"


def test_reindex_keeps_preset_sessions(tmp_path):
    config = Config(data_dir=tmp_path / "data", min_score=0.30)
    store = Store(config.data_dir, ttl_hours=1)
    preset_sid = store.create_session()
    preset_doc = store.add_doc(preset_sid, "plantilla.pdf", b"%PDF-1.4 fake", max_docs=5)
    FakeIndexer(store).submit(preset_sid, [preset_doc["id"]])
    meta = store.meta(preset_sid)
    meta["preset"] = True
    store._write_meta(preset_sid, meta)

    normal_sid = store.create_session()
    store.add_doc(normal_sid, "normal.pdf", b"%PDF-1.4 fake", max_docs=5)

    ollama = FakeOllama()
    models = FakeModels(ollama)
    app = create_app(
        config=config,
        store=store,
        ollama=ollama,
        models=models,
        indexer=FakeIndexer(store),
        pipeline=Pipeline(config, store, models),
    )
    response = app.test_client().post(
        "/models", json={"embedding": "opencode-go/text-embedding-3-small"}
    )

    assert response.status_code == 200
    assert len(store.load_index(preset_sid).chunks) == 1
    assert store.docs(normal_sid)[0]["status"] == "ready"
