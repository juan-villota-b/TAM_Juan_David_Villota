import numpy as np
import pytest

from tam_rag.store import SessionNotFound, StoreError


def test_session_lifecycle(store):
    sid = store.create_session()
    assert store.exists(sid)
    assert store.docs(sid) == []
    with pytest.raises(SessionNotFound):
        store.docs("0" * 32)


def test_add_update_and_remove_document(store, session):
    doc = store.add_doc(session, "../../documento.pdf", b"%PDF-1.4 fake", max_docs=5)
    assert doc["name"] == "documento.pdf"
    assert doc["status"] == "pending"

    store.update_doc(session, doc["id"], status="processing", pages=2)
    assert store.get_doc(session, doc["id"])["pages"] == 2

    chunks = [
        {
            "id": "c1",
            "doc_id": doc["id"],
            "doc_name": doc["name"],
            "page": 1,
            "text": "El informe describe los resultados.",
        }
    ]
    vectors = np.asarray([[1.0, 0.0]], dtype=np.float32)
    assert store.append_index(session, doc["id"], chunks, vectors) == 1

    index = store.load_index(session)
    assert len(index.chunks) == 1
    assert index.vectors.shape == (1, 2)

    store.remove_doc(session, doc["id"])
    assert store.docs(session) == []
    assert store.load_index(session).chunks == []


def test_max_documents(store, session):
    for number in range(2):
        store.add_doc(session, f"doc{number}.pdf", b"%PDF-1.4 fake", max_docs=2)
    with pytest.raises(StoreError):
        store.add_doc(session, "extra.pdf", b"%PDF-1.4 fake", max_docs=2)


def test_document_removed_while_indexing_is_not_resurrected(store, session):
    doc = store.add_doc(session, "documento.pdf", b"%PDF-1.4 fake", max_docs=5)
    store.remove_doc(session, doc["id"])
    chunks = [{"id": "c1", "doc_id": doc["id"], "doc_name": "documento.pdf", "page": 1, "text": "x"}]
    assert store.append_index(session, doc["id"], chunks, np.ones((1, 2), dtype=np.float32)) == 0


def test_clone_session_copies_documents_and_index(store, session):
    doc = store.add_doc(session, "libro.pdf", b"%PDF-1.4 fake", max_docs=5)
    chunks = [
        {
            "id": "c1",
            "doc_id": doc["id"],
            "doc_name": doc["name"],
            "page": 1,
            "text": "Contenido del libro.",
        }
    ]
    vectors = np.asarray([[1.0, 0.0]], dtype=np.float32)
    store.append_index(session, doc["id"], chunks, vectors)
    store.update_doc(session, doc["id"], status="ready", pages=1, chunks=1)

    clone = store.clone_session(session)
    assert clone != session
    assert store.docs(clone)[0]["name"] == "libro.pdf"
    assert len(store.load_index(clone).chunks) == 1
    assert len(store.load_index(session).chunks) == 1
