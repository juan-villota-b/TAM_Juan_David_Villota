"""PostgreSQL/pgvector integration tests.

Run only when ``RAG_TEST_DATABASE_URL`` points at a disposable database:

    docker run -d --rm --name tam-pg-test -e POSTGRES_USER=tam \
      -e POSTGRES_PASSWORD=tam -e POSTGRES_DB=tam -p 55432:5432 \
      pgvector/pgvector:pg17
    RAG_TEST_DATABASE_URL=postgresql://tam:tam@127.0.0.1:55432/tam \
      pytest tests/test_pg_store.py
"""

from __future__ import annotations

import io
import os
import time

import numpy as np
import pytest

from tam_rag.store import PgStore, SessionNotFound, Store, StoreError

from conftest import FakeIndexer, FakeModels, FakeOllama

DSN = os.getenv("RAG_TEST_DATABASE_URL", "")
pytestmark = pytest.mark.skipif(not DSN, reason="RAG_TEST_DATABASE_URL no configurada")


@pytest.fixture
def pg(tmp_path):
    store = PgStore(DSN, tmp_path, ttl_hours=1)
    yield store
    try:
        with store.pool.connection() as conn:
            conn.execute("TRUNCATE sessions CASCADE")
    finally:
        store.close()


def _doc(store, sid, name="libro.pdf"):
    return store.add_doc(sid, name, b"%PDF-1.4 fake", max_docs=5)


def _chunk(doc, index=0, page=1, text="Contenido del libro."):
    return {
        "id": f"{doc['id']}-{index:05d}",
        "doc_id": doc["id"],
        "doc_name": doc["name"],
        "page": page,
        "page_end": page,
        "section": "",
        "text": text,
        "embed_text": f"{doc['name']} · página {page}\n\n{text}",
    }


def test_lifecycle_and_stats(pg):
    sid = pg.create_session()
    assert pg.exists(sid)
    doc = _doc(pg, sid)
    chunks = [_chunk(doc, i, page=i + 1) for i in range(3)]
    vectors = np.eye(3, 4, dtype=np.float32)
    assert pg.append_index(sid, doc["id"], chunks, vectors) == 3
    index = pg.load_index(sid)
    assert len(index.chunks) == 3
    assert index.vectors.shape == (3, 4)
    assert [chunk["page"] for chunk in index.chunks] == [1, 2, 3]
    stats = pg.stats(sid)
    assert stats["chunks"] == 3 and stats["vector_dim"] == 4
    pg.update_doc(sid, doc["id"], status="ready", chunks=3, chunks_done=3)
    assert pg.get_doc(sid, doc["id"])["status"] == "ready"
    pg.remove_doc(sid, doc["id"])
    assert pg.docs(sid) == []
    assert pg.load_index(sid).chunks == []
    pg.delete_session(sid)
    assert not pg.exists(sid)
    with pytest.raises(SessionNotFound):
        pg.docs(sid)


def test_append_is_idempotent(pg):
    sid = pg.create_session()
    doc = _doc(pg, sid)
    chunks = [_chunk(doc)]
    vectors = np.ones((1, 2), dtype=np.float32)
    assert pg.append_index(sid, doc["id"], chunks, vectors) == 1
    assert pg.append_index(sid, doc["id"], chunks, vectors) == 1
    assert len(pg.load_index(sid).chunks) == 1


def test_dimension_mismatch_is_rejected(pg):
    sid = pg.create_session()
    doc = _doc(pg, sid)
    pg.append_index(sid, doc["id"], [_chunk(doc)], np.ones((1, 2), dtype=np.float32))
    with pytest.raises(StoreError):
        pg.append_index(sid, doc["id"], [_chunk(doc, 1)], np.ones((1, 3), dtype=np.float32))


def test_clone_copies_rows_and_pdfs(pg, tmp_path):
    sid = pg.create_session()
    doc = _doc(pg, sid)
    pg.append_index(sid, doc["id"], [_chunk(doc)], np.ones((1, 2), dtype=np.float32))
    pg.update_doc(sid, doc["id"], status="ready", chunks=1)
    clone = pg.clone_session(sid)
    assert clone != sid
    assert pg.docs(clone)[0]["name"] == "libro.pdf"
    assert len(pg.load_index(clone).chunks) == 1
    assert (tmp_path / "sessions" / clone / "docs" / f"{doc['id']}.pdf").is_file()
    assert len(pg.load_index(sid).chunks) == 1


def test_cleanup_and_preset(pg):
    old = pg.create_session()
    doc = _doc(pg, old)
    pg.update_doc(old, doc["id"], status="ready")
    with pg.pool.connection() as conn:
        conn.execute("UPDATE sessions SET updated = %s WHERE id = %s", (time.time() - 7200, old))
    preset = pg.create_session()
    with pg.pool.connection() as conn:
        conn.execute("UPDATE sessions SET preset = true, updated = %s WHERE id = %s", (time.time() - 7200, preset))
    removed = pg.cleanup(force=True)
    assert old in removed
    assert preset not in removed
    assert pg.exists(preset)
    with pytest.raises(StoreError):
        pg.delete_session(preset)


def test_import_legacy_session(pg, tmp_path):
    legacy = Store(tmp_path / "legacy", ttl_hours=1)
    sid = legacy.create_session()
    doc = legacy.add_doc(sid, "migrado.pdf", b"%PDF-1.4 fake", max_docs=5)
    chunks = [_chunk(doc, i, page=i + 1) for i in range(4)]
    vectors = np.eye(4, 6, dtype=np.float32)
    legacy.append_index(sid, doc["id"], chunks, vectors)
    legacy.update_doc(sid, doc["id"], status="ready", chunks=4, chunks_done=4)
    meta = legacy.meta(sid)
    index = legacy.load_index(sid)
    assert pg.import_legacy_session(sid, meta, index.chunks, index.vectors) is True
    assert pg.import_legacy_session(sid, meta, index.chunks, index.vectors) is False
    assert pg.docs(sid)[0]["name"] == "migrado.pdf"
    assert len(pg.load_index(sid).chunks) == 4
    assert pg.load_index(sid).vectors.shape == (4, 6)


def test_flask_app_with_pg_store(pg, tmp_path):
    from tam_rag.app import create_app
    from tam_rag.config import Config
    from tam_rag.pipeline import Pipeline

    config = Config(data_dir=tmp_path / "data", database_url=DSN, min_score=0.30)
    ollama = FakeOllama()
    models = FakeModels(ollama)
    app = create_app(
        config=config,
        store=pg,
        ollama=ollama,
        models=models,
        indexer=FakeIndexer(pg),
        pipeline=Pipeline(config, pg, models),
    )
    client = app.test_client()
    sid = client.post("/session").get_json()["session_id"]
    client.post(
        "/upload",
        data={"session_id": sid, "files": (io.BytesIO(b"%PDF-1.4 fake"), "documento.pdf")},
        content_type="multipart/form-data",
    )
    status = client.get(f"/status?session_id={sid}").get_json()
    assert status["ready_chunks"] == 1
    stats = client.get(f"/stats?session_id={sid}").get_json()
    assert stats["chunks"] == 1
    response = client.post("/chat", json={"session_id": sid, "message": "¿De qué trata?"})
    assert response.status_code == 200
    assert client.delete(f"/session?session_id={sid}").status_code == 200
    assert client.get(f"/status?session_id={sid}").status_code == 404
