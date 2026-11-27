from __future__ import annotations

import threading

import numpy as np
import pytest

from tam_rag.config import Config
from tam_rag.store import Store


class FakeOllama:
    """Deterministic embedder and generator for the unit tests."""

    def __init__(self, answer: str = "El documento describe el tema principal [1].") -> None:
        self.answer = answer

    def embed(self, texts):
        return np.asarray([[1.0, 0.0] for _ in texts], dtype=np.float32)

    def chat_options(self, num_ctx, num_predict, temperature):
        return {"num_ctx": num_ctx, "num_predict": num_predict, "temperature": temperature}

    def stream_chat(self, messages, options):
        for part in self.answer.split(" "):
            yield part + " "

    def available(self, timeout=3.0):
        return True

    def models(self, timeout=3.0):
        return ["qwen3:0.6b", "qwen3-embedding:0.6b"]


class FakeModels:
    def __init__(self, ollama: FakeOllama) -> None:
        self.embedder = ollama
        self.chat = ollama
        self.lock = threading.RLock()
        self.chat_provider = "ollama"
        self.chat_model = "qwen3:0.6b"
        self.embed_provider = "ollama"
        self.embed_model = "qwen3-embedding:0.6b"
        self.local_enabled = False

    def chat_options(self, num_ctx, num_predict, temperature):
        return self.chat.chat_options(num_ctx, num_predict, temperature)

    def set_local_enabled(self, enabled):
        self.local_enabled = enabled

    def set_chat(self, value: str) -> None:
        self.chat_provider, self.chat_model = value.split("/", 1)

    def set_embedding(self, value: str) -> None:
        self.embed_provider, self.embed_model = value.split("/", 1)

    def invalidate_catalog(self):
        pass

    def snapshot(self):
        return {
            "chat_provider": self.chat_provider,
            "chat_model": self.chat_model,
            "chat_value": f"{self.chat_provider}/{self.chat_model}",
            "embed_provider": self.embed_provider,
            "embed_model": self.embed_model,
            "embed_value": f"{self.embed_provider}/{self.embed_model}",
        }


class FakeIndexer:
    def __init__(self, store: Store) -> None:
        self.store = store

    def submit(self, sid: str, doc_ids: list[str]) -> None:
        for doc_id in doc_ids:
            chunk = {
                "id": f"{doc_id}-00000",
                "doc_id": doc_id,
                "doc_name": "documento.pdf",
                "page": 1,
                "text": "El documento describe el tema principal y sus conclusiones.",
            }
            self.store.append_index(sid, doc_id, [chunk], np.asarray([[1.0, 0.0]], dtype=np.float32))
            self.store.update_doc(
                sid, doc_id, status="ready", pages=1, pages_done=1, chunks=1, chunks_done=1
            )

    def cancel(self, sid: str, doc_id: str) -> None:
        pass

    def shutdown(self) -> None:
        pass


@pytest.fixture
def config(tmp_path):
    return Config(
        data_dir=tmp_path / "data",
        min_score=0.30,
        chunk_size=300,
        chunk_overlap=60,
        max_docs=5,
    )


@pytest.fixture
def store(config):
    return Store(config.data_dir, ttl_hours=1)


@pytest.fixture
def session(store):
    return store.create_session()


@pytest.fixture
def ollama():
    return FakeOllama()


@pytest.fixture
def models(ollama):
    return FakeModels(ollama)


@pytest.fixture
def ready_session(store, session):
    raw = b"%PDF-1.4 fake"
    doc = store.add_doc(session, "documento.pdf", raw, max_docs=5)
    FakeIndexer(store).submit(session, [doc["id"]])
    return session, doc
