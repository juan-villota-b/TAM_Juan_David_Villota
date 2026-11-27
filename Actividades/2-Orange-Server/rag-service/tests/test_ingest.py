import threading
import time

import numpy as np

from tam_rag.ingest import Indexer


class Runtime:
    """Minimal RuntimeModels stand-in for the indexer."""

    def __init__(self, embedder) -> None:
        self.lock = threading.RLock()
        self.embedder = embedder
        self.embed_version = 0

    def embedding_client(self):
        with self.lock:
            return self.embedder, self.embed_version


class BlockingEmbedder:
    def __init__(self, started: threading.Event, release: threading.Event) -> None:
        self.started = started
        self.release = release

    def embed(self, texts):
        self.started.set()
        self.release.wait(timeout=5)
        return np.ones((len(texts), 2), dtype=np.float32)


class FastEmbedder:
    def __init__(self) -> None:
        self.calls = 0

    def embed(self, texts):
        self.calls += 1
        return np.ones((len(texts), 2), dtype=np.float32)


def _prepare(store, config, monkeypatch):
    sid = store.create_session()
    doc = store.add_doc(sid, "documento.pdf", b"%PDF-1.4 fake", max_docs=5)
    monkeypatch.setattr("tam_rag.ingest.pdf_page_count", lambda path: 1)
    monkeypatch.setattr(
        "tam_rag.ingest.extract_pages", lambda path: ["Texto de prueba " * 60]
    )
    return sid, doc


def test_embedding_switch_is_not_blocked_by_running_index(store, config, monkeypatch):
    sid, doc = _prepare(store, config, monkeypatch)
    started = threading.Event()
    release = threading.Event()
    runtime = Runtime(BlockingEmbedder(started, release))
    indexer = Indexer(store, runtime, config, workers=1)
    try:
        indexer.submit(sid, [doc["id"]])
        assert started.wait(2), "the indexer never started embedding"

        # The switch endpoint takes models.lock. With an index job running it
        # must still be available, otherwise POST /models waits for the whole
        # document to finish indexing.
        assert runtime.lock.acquire(timeout=0.5)
        runtime.lock.release()

        fast = FastEmbedder()
        runtime.embedder = fast
        runtime.embed_version += 1
        doc_ids = store.reset_index(sid)
        assert doc["id"] in doc_ids
        indexer.submit(sid, [doc["id"]])
        release.set()

        deadline = time.time() + 5
        status = ""
        while time.time() < deadline:
            status = store.get_doc(sid, doc["id"])["status"]
            if status == "ready":
                break
            time.sleep(0.02)
        assert status == "ready"
        index = store.load_index(sid)
        assert len(index.chunks) >= 1
        assert all(chunk["doc_id"] == doc["id"] for chunk in index.chunks)
        assert index.vectors.shape[0] == len(index.chunks)
        assert fast.calls >= 1
    finally:
        release.set()
        indexer.shutdown()


def test_append_index_ignores_a_job_started_before_reset(store, session):
    doc = store.add_doc(session, "documento.pdf", b"%PDF-1.4 fake", max_docs=5)
    old_epoch = store.reset_epoch(session)
    store.reset_index(session)
    chunks = [
        {
            "id": f"{doc['id']}-00000",
            "doc_id": doc["id"],
            "doc_name": doc["name"],
            "page": 1,
            "text": "El documento describe el tema principal.",
        }
    ]
    vectors = np.asarray([[1.0, 0.0]], dtype=np.float32)

    assert store.append_index(session, doc["id"], chunks, vectors, epoch=old_epoch) == 0
    assert store.load_index(session).chunks == []
