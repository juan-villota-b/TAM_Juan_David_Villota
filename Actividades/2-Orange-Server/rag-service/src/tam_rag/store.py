"""Per-session document store: metadata, PDFs, chunks and embedding vectors.

Two backends share one interface:

* ``Store`` keeps the original JSONL + ``.npy`` layout. It is the fallback for
  local development and for the unit tests.
* ``PgStore`` keeps metadata, chunks and vectors in PostgreSQL + pgvector. It
  is the production backend: transactional writes, SQL verification and no
  full-file rewrites or duplicated 59 MB clone directories.

``create_store(config)`` picks the backend from ``RAG_DATABASE_URL``.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SESSION_RE = re.compile(r"^[0-9a-f]{32}$")
DOC_ID_RE = re.compile(r"^[0-9a-f]{12}$")
MAX_INDEX_CACHE = 4

ALLOWED_DOC_FIELDS = {
    "status",
    "pages",
    "pages_done",
    "chunks",
    "chunks_done",
    "error",
    "description",
}

SCHEMA = """
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS sessions (
    id text PRIMARY KEY,
    created double precision NOT NULL,
    updated double precision NOT NULL,
    index_version integer NOT NULL DEFAULT 0,
    reset_epoch integer NOT NULL DEFAULT 0,
    preset boolean NOT NULL DEFAULT false,
    embed_dim integer NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS documents (
    session_id text NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    id text NOT NULL,
    name text NOT NULL,
    bytes bigint NOT NULL,
    sha256 text NOT NULL,
    status text NOT NULL,
    pages integer NOT NULL DEFAULT 0,
    pages_done integer NOT NULL DEFAULT 0,
    chunks integer NOT NULL DEFAULT 0,
    chunks_done integer NOT NULL DEFAULT 0,
    error text,
    description text NOT NULL DEFAULT '',
    created double precision NOT NULL,
    PRIMARY KEY (session_id, id)
);

CREATE TABLE IF NOT EXISTS chunks (
    seq bigserial PRIMARY KEY,
    session_id text NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    id text NOT NULL,
    doc_id text NOT NULL,
    doc_name text NOT NULL,
    page integer NOT NULL,
    page_end integer NOT NULL,
    section text NOT NULL DEFAULT '',
    text text NOT NULL,
    embed_text text NOT NULL,
    embedding vector NOT NULL,
    UNIQUE (session_id, id),
    FOREIGN KEY (session_id, doc_id)
        REFERENCES documents (session_id, id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS chunks_session_seq_idx
    ON chunks (session_id, seq);
CREATE INDEX IF NOT EXISTS documents_session_idx
    ON documents (session_id);
"""


class SessionNotFound(KeyError):
    pass


class StoreError(RuntimeError):
    pass


@dataclass
class Index:
    chunks: list[dict]
    vectors: np.ndarray


def _now() -> float:
    return time.time()


def _safe_stat(path: Path) -> float:
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0


def _vector_to_numpy(value) -> np.ndarray:
    """pgvector returns its own Vector type; convert it once at the boundary."""
    if hasattr(value, "to_numpy"):
        return np.asarray(value.to_numpy(), dtype=np.float32)
    if hasattr(value, "to_list"):
        return np.asarray(value.to_list(), dtype=np.float32)
    return np.asarray(value, dtype=np.float32)


def _trim_cache(cache: dict) -> None:
    """Bound the in-memory index cache; each 5k-chunk corpus is ~35 MB."""
    while len(cache) > MAX_INDEX_CACHE:
        cache.pop(next(iter(cache)))


def create_store(config) -> "Store | PgStore":
    """Build the configured backend. PostgreSQL is used when a DSN is set."""
    if getattr(config, "database_url", ""):
        return PgStore(config.database_url, config.data_dir, config.session_ttl_hours)
    return Store(config.data_dir, config.session_ttl_hours)


class Store:
    def __init__(self, root: Path, ttl_hours: int = 48) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.ttl_hours = ttl_hours
        self._lock = threading.RLock()
        self._cache: dict[str, tuple[int, Index]] = {}
        self._last_cleanup = 0.0
        self._touched: dict[str, float] = {}

    # ---------------------------------------------------------------- paths
    def _dir(self, sid: str) -> Path:
        if not SESSION_RE.fullmatch(sid or ""):
            raise SessionNotFound("Sesión inválida.")
        path = self.root / "sessions" / sid
        if not path.is_dir():
            raise SessionNotFound("La sesión no existe. Recargá la página.")
        return path

    def session_dir(self, sid: str) -> Path:
        return self._dir(sid)

    def _meta_path(self, sid: str) -> Path:
        return self._dir(sid) / "meta.json"

    # ---------------------------------------------------------------- meta
    def _read_meta(self, sid: str) -> dict:
        try:
            return json.loads(self._meta_path(sid).read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise SessionNotFound("La sesión no existe. Recargá la página.") from exc

    def _write_meta(self, sid: str, meta: dict) -> None:
        path = self._meta_path(sid)
        tmp = path.with_name("meta.json.tmp")
        tmp.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, path)

    def create_session(self) -> str:
        with self._lock:
            self.cleanup()
            sid = uuid.uuid4().hex
            path = self.root / "sessions" / sid
            (path / "docs").mkdir(parents=True, exist_ok=True)
            meta = {
                "id": sid,
                "created": _now(),
                "updated": _now(),
                "index_version": 0,
                "reset_epoch": 0,
                "docs": [],
            }
            self._write_meta(sid, meta)
            return sid

    def exists(self, sid: str) -> bool:
        try:
            self._dir(sid)
            return True
        except SessionNotFound:
            return False

    def meta(self, sid: str) -> dict:
        with self._lock:
            return self._read_meta(sid)

    def docs(self, sid: str) -> list[dict]:
        return self.meta(sid)["docs"]

    def get_doc(self, sid: str, doc_id: str) -> dict:
        for doc in self.docs(sid):
            if doc["id"] == doc_id:
                return doc
        raise KeyError("Documento no encontrado.")

    def _touch(self, meta: dict) -> None:
        meta["updated"] = _now()

    def touch(self, sid: str) -> None:
        """Record session activity for the TTL sweeper, at most every 30 s."""
        now = _now()
        if now - self._touched.get(sid, 0.0) < 30:
            return
        self._touched[sid] = now
        with self._lock:
            try:
                meta = self._read_meta(sid)
            except SessionNotFound:
                return
            meta["updated"] = now
            self._write_meta(sid, meta)

    # ---------------------------------------------------------------- upload
    def add_doc(self, sid: str, filename: str, raw: bytes, max_docs: int) -> dict:
        safe_name = self._safe_name(filename)
        with self._lock:
            meta = self._read_meta(sid)
            if len(meta["docs"]) >= max_docs:
                raise StoreError(f"El máximo es {max_docs} PDFs por sesión.")
            doc_id = uuid.uuid4().hex[:12]
            (self._dir(sid) / "docs" / f"{doc_id}.pdf").write_bytes(raw)
            doc = {
                "id": doc_id,
                "name": safe_name,
                "bytes": len(raw),
                "sha256": hashlib.sha256(raw).hexdigest(),
                "status": "pending",
                "pages": 0,
                "pages_done": 0,
                "chunks": 0,
                "chunks_done": 0,
                "error": None,
                "description": "",
                "created": _now(),
            }
            meta["docs"].append(doc)
            self._touch(meta)
            self._write_meta(sid, meta)
            return dict(doc)

    def update_doc(self, sid: str, doc_id: str, **fields) -> dict | None:
        clean = {key: value for key, value in fields.items() if key in ALLOWED_DOC_FIELDS}
        if not clean:
            return None
        with self._lock:
            meta = self._read_meta(sid)
            for doc in meta["docs"]:
                if doc["id"] != doc_id:
                    continue
                doc.update(clean)
                self._touch(meta)
                self._write_meta(sid, meta)
                return dict(doc)
        return None

    def fail_doc(self, sid: str, doc_id: str, message: str) -> None:
        self.update_doc(sid, doc_id, status="error", error=message)

    def remove_doc(self, sid: str, doc_id: str) -> None:
        if not DOC_ID_RE.fullmatch(doc_id or ""):
            raise KeyError("Documento no encontrado.")
        with self._lock:
            meta = self._read_meta(sid)
            kept = [doc for doc in meta["docs"] if doc["id"] != doc_id]
            if len(kept) == len(meta["docs"]):
                raise KeyError("Documento no encontrado.")
            meta["docs"] = kept
            meta["index_version"] += 1
            self._touch(meta)
            pdf = self._dir(sid) / "docs" / f"{doc_id}.pdf"
            pdf.unlink(missing_ok=True)
            self._write_meta(sid, meta)
            self._rewrite_index(sid, keep_doc_id=doc_id, remove=True)

    def reset_epoch(self, sid: str) -> int:
        with self._lock:
            return int(self._read_meta(sid).get("reset_epoch", 0))

    # ---------------------------------------------------------------- index
    def load_index(self, sid: str) -> Index:
        with self._lock:
            meta = self._read_meta(sid)
            version = int(meta.get("index_version", 0))
            cached = self._cache.get(sid)
            if cached and cached[0] == version:
                return cached[1]
            directory = self._dir(sid)
            chunks: list[dict] = []
            chunks_path = directory / "chunks.jsonl"
            if chunks_path.is_file():
                for line in chunks_path.read_text(encoding="utf-8").splitlines():
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        chunks.append(json.loads(line))
                    except ValueError:
                        continue
            vectors = np.zeros((0, 0), dtype=np.float32)
            vectors_path = directory / "vectors.npy"
            if vectors_path.is_file():
                try:
                    vectors = np.load(vectors_path, allow_pickle=False)
                except (OSError, ValueError):
                    vectors = np.zeros((0, 0), dtype=np.float32)
            if len(chunks) != len(vectors):
                limit = min(len(chunks), len(vectors))
                chunks = chunks[:limit]
                vectors = vectors[:limit]
            index = Index(chunks=chunks, vectors=np.asarray(vectors, dtype=np.float32))
            self._cache[sid] = (version, index)
            _trim_cache(self._cache)
            return index

    def append_index(
        self,
        sid: str,
        doc_id: str,
        chunks: list[dict],
        vectors: np.ndarray,
        epoch: int | None = None,
    ) -> int:
        if not chunks:
            return 0
        with self._lock:
            meta = self._read_meta(sid)
            if epoch is not None and int(meta.get("reset_epoch", 0)) != epoch:
                return 0  # the embedding model changed while this job was running
            if not any(doc["id"] == doc_id for doc in meta["docs"]):
                return 0  # the document was removed while it was being indexed
            current = self.load_index(sid)
            if current.chunks and current.vectors.shape[1] != vectors.shape[1]:
                raise StoreError("Dimensión de embeddings inconsistente; reiniciá la sesión.")
            merged_vectors = (
                np.vstack([current.vectors, vectors])
                if len(current.chunks)
                else np.asarray(vectors, dtype=np.float32)
            )
            merged_chunks = current.chunks + chunks
            self._write_index(sid, merged_chunks, merged_vectors)
            meta["index_version"] += 1
            self._touch(meta)
            self._write_meta(sid, meta)
            return len(merged_chunks)

    def _write_index(self, sid: str, chunks: list[dict], vectors: np.ndarray) -> None:
        directory = self._dir(sid)
        chunks_tmp = directory / "chunks.jsonl.tmp"
        with chunks_tmp.open("w", encoding="utf-8") as handle:
            for chunk in chunks:
                handle.write(json.dumps(chunk, ensure_ascii=False) + "\n")
        os.replace(chunks_tmp, directory / "chunks.jsonl")

        vectors_tmp = directory / "vectors.tmp.npy"
        with vectors_tmp.open("wb") as handle:
            np.save(handle, np.asarray(vectors, dtype=np.float32))
        os.replace(vectors_tmp, directory / "vectors.npy")
        self._cache.pop(sid, None)

    def _rewrite_index(
        self,
        sid: str,
        keep_doc_id: str,
        remove: bool,
    ) -> None:
        index = self.load_index(sid)
        if not index.chunks:
            self._write_index(sid, [], np.zeros((0, 0), dtype=np.float32))
            return
        keep = []
        for position, chunk in enumerate(index.chunks):
            is_doc = chunk.get("doc_id") == keep_doc_id
            if (remove and not is_doc) or (not remove and is_doc):
                keep.append(position)
        chunks = [index.chunks[p] for p in keep]
        vectors = index.vectors[keep] if keep else np.zeros((0, index.vectors.shape[1]), dtype=np.float32)
        self._write_index(sid, chunks, vectors)

    def sessions(self) -> list[str]:
        """Every session directory, newest first."""
        base = self.root / "sessions"
        if not base.is_dir():
            return []
        found = [
            path.name
            for path in base.iterdir()
            if path.is_dir() and SESSION_RE.fullmatch(path.name)
        ]
        found.sort(key=lambda name: _safe_stat(base / name), reverse=True)
        return found

    def clone_session(self, source_sid: str) -> str:
        """Copy a pre-indexed session so a user gets an isolated, ready corpus."""
        with self._lock:
            source = self._dir(source_sid)
            try:
                meta = json.loads(
                    (source / "meta.json").read_text(encoding="utf-8")
                )
            except (OSError, ValueError) as exc:
                raise SessionNotFound("La sesión base no existe.") from exc
            new_sid = uuid.uuid4().hex
            destination = self.root / "sessions" / new_sid
            shutil.copytree(source, destination)
            meta["id"] = new_sid
            meta["created"] = _now()
            meta["updated"] = _now()
            meta.pop("preset", None)
            self._write_meta(new_sid, meta)
            return new_sid

    def set_preset(self, sid: str, value: bool) -> None:
        """Protect/unprotect a session from the TTL sweeper."""
        with self._lock:
            meta = self._read_meta(sid)
            if value:
                meta["preset"] = True
            else:
                meta.pop("preset", None)
            self._touch(meta)
            self._write_meta(sid, meta)

    def reset_index(self, sid: str) -> list[str]:
        """Drop the vectors and mark every document for reindexing."""
        with self._lock:
            meta = self._read_meta(sid)
            doc_ids: list[str] = []
            for doc in meta["docs"]:
                doc["status"] = "pending"
                doc["pages_done"] = 0
                doc["chunks"] = 0
                doc["chunks_done"] = 0
                doc["error"] = None
                doc_ids.append(doc["id"])
            meta["index_version"] += 1
            meta["reset_epoch"] = int(meta.get("reset_epoch", 0)) + 1
            self._touch(meta)
            self._write_meta(sid, meta)
            self._write_index(sid, [], np.zeros((0, 0), dtype=np.float32))
            return doc_ids

    # ---------------------------------------------------------------- session lifecycle
    def delete_session(self, sid: str) -> None:
        """Delete a browser session and all of its documents and vectors."""
        with self._lock:
            meta = self._read_meta(sid)
            if meta.get("preset"):
                raise StoreError("La biblioteca de circuitos no se puede borrar.")
            shutil.rmtree(self._dir(sid), ignore_errors=True)
            self._cache.pop(sid, None)
            self._touched.pop(sid, None)

    def stats(self, sid: str) -> dict:
        meta = self.meta(sid)
        index = self.load_index(sid)
        docs = meta["docs"]
        return {
            "session_id": sid,
            "ttl_hours": self.ttl_hours,
            "updated": meta.get("updated", 0),
            "docs": len(docs),
            "ready_docs": sum(1 for doc in docs if doc.get("status") == "ready"),
            "chunks": len(index.chunks),
            "vectors": int(index.vectors.shape[0]),
            "vector_dim": int(index.vectors.shape[1]) if index.vectors.size else 0,
            "empty_text": sum(1 for chunk in index.chunks if not chunk.get("text", "").strip()),
            "bad_pages": sum(
                1
                for chunk in index.chunks
                if not (1 <= int(chunk.get("page", 0)) <= int(chunk.get("page_end", 0)))
            ),
        }

    # ---------------------------------------------------------------- housekeeping
    def _safe_name(self, filename: str) -> str:
        name = Path(filename or "").name
        name = re.sub(r"[\x00-\x1f\x7f]", "", name).strip()
        if not name:
            name = "documento.pdf"
        if not name.lower().endswith(".pdf"):
            name = f"{name}.pdf"
        return name[:120]

    def cleanup(self, force: bool = False) -> list[str]:
        """Delete sessions idle for longer than the TTL. Presets are protected."""
        now = _now()
        if not force and now - self._last_cleanup < 3600:
            return []
        if self.ttl_hours <= 0:
            return []
        self._last_cleanup = now
        base = self.root / "sessions"
        if not base.is_dir():
            return []
        cutoff = now - self.ttl_hours * 3600
        removed: list[str] = []
        for path in base.iterdir():
            if not path.is_dir() or not SESSION_RE.fullmatch(path.name):
                continue
            try:
                meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
            except (OSError, ValueError):
                meta = {}
            if meta.get("preset"):
                continue
            docs = meta.get("docs") or []
            if any(doc.get("status") in {"pending", "processing"} for doc in docs):
                continue
            updated = float(meta.get("updated", 0))
            if updated and updated < cutoff:
                shutil.rmtree(path, ignore_errors=True)
                self._cache.pop(path.name, None)
                removed.append(path.name)
        return removed


class PgStore:
    """PostgreSQL + pgvector backend. Same public interface as ``Store``."""

    def __init__(self, dsn: str, root: Path, ttl_hours: int = 48) -> None:
        # Imported lazily so the file backend and its tests do not need a
        # database driver installed.
        import psycopg
        from pgvector.psycopg import register_vector
        from psycopg.rows import dict_row
        from psycopg_pool import ConnectionPool

        self._psycopg = psycopg
        self._register_vector = register_vector
        self._dict_row = dict_row
        self.dsn = dsn
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "sessions").mkdir(parents=True, exist_ok=True)
        self.ttl_hours = ttl_hours
        self._cache: dict[str, tuple[int, Index]] = {}
        self._touched: dict[str, float] = {}
        self._lock = threading.RLock()

        with psycopg.connect(dsn, autocommit=True) as conn:
            conn.execute(SCHEMA)

        self.pool = ConnectionPool(
            dsn,
            min_size=1,
            max_size=8,
            open=True,
            configure=self._configure,
            kwargs={"autocommit": False},
        )
        self.pool.wait(timeout=30)

    def _configure(self, conn) -> None:
        conn.execute("SET TIME ZONE 'UTC'")
        self._register_vector(conn)
        conn.commit()

    # ---------------------------------------------------------------- helpers
    def _session_dir(self, sid: str) -> Path:
        if not SESSION_RE.fullmatch(sid or ""):
            raise SessionNotFound("Sesión inválida.")
        return self.root / "sessions" / sid

    def session_dir(self, sid: str) -> Path:
        path = self._session_dir(sid)
        if not path.is_dir():
            raise SessionNotFound("La sesión no existe. Recargá la página.")
        return path

    @staticmethod
    def _row_to_doc(row: dict) -> dict:
        return {
            "id": row["id"],
            "name": row["name"],
            "bytes": int(row["bytes"]),
            "sha256": row["sha256"],
            "status": row["status"],
            "pages": int(row["pages"]),
            "pages_done": int(row["pages_done"]),
            "chunks": int(row["chunks"]),
            "chunks_done": int(row["chunks_done"]),
            "error": row["error"],
            "description": row["description"] or "",
            "created": float(row["created"]),
        }

    def _fetch_session(self, cur, sid: str) -> dict:
        cur.execute("SELECT * FROM sessions WHERE id = %s", (sid,))
        row = cur.fetchone()
        if row is None:
            raise SessionNotFound("La sesión no existe. Recargá la página.")
        return row

    # ---------------------------------------------------------------- meta
    def create_session(self) -> str:
        sid = uuid.uuid4().hex
        path = self.root / "sessions" / sid
        (path / "docs").mkdir(parents=True, exist_ok=True)
        now = _now()
        with self.pool.connection() as conn:
            conn.execute(
                "INSERT INTO sessions (id, created, updated) VALUES (%s, %s, %s)",
                (sid, now, now),
            )
        return sid

    def exists(self, sid: str) -> bool:
        if not SESSION_RE.fullmatch(sid or ""):
            return False
        with self.pool.connection() as conn:
            row = conn.execute("SELECT 1 FROM sessions WHERE id = %s", (sid,)).fetchone()
            return row is not None

    def meta(self, sid: str) -> dict:
        with self.pool.connection() as conn:
            with conn.cursor(row_factory=self._dict_row) as cur:
                session = self._fetch_session(cur, sid)
                cur.execute(
                    "SELECT * FROM documents WHERE session_id = %s ORDER BY created, id",
                    (sid,),
                )
                docs = [self._row_to_doc(row) for row in cur.fetchall()]
        return {
            "id": session["id"],
            "created": float(session["created"]),
            "updated": float(session["updated"]),
            "index_version": int(session["index_version"]),
            "reset_epoch": int(session["reset_epoch"]),
            "preset": bool(session["preset"]),
            "docs": docs,
        }

    def docs(self, sid: str) -> list[dict]:
        return self.meta(sid)["docs"]

    def get_doc(self, sid: str, doc_id: str) -> dict:
        with self.pool.connection() as conn:
            with conn.cursor(row_factory=self._dict_row) as cur:
                self._fetch_session(cur, sid)
                cur.execute(
                    "SELECT * FROM documents WHERE session_id = %s AND id = %s",
                    (sid, doc_id),
                )
                row = cur.fetchone()
        if row is None:
            raise KeyError("Documento no encontrado.")
        return self._row_to_doc(row)

    def touch(self, sid: str) -> None:
        now = _now()
        if now - self._touched.get(sid, 0.0) < 30:
            return
        self._touched[sid] = now
        with self.pool.connection() as conn:
            conn.execute("UPDATE sessions SET updated = %s WHERE id = %s", (now, sid))

    # ---------------------------------------------------------------- upload
    def add_doc(self, sid: str, filename: str, raw: bytes, max_docs: int) -> dict:
        safe_name = Path(filename or "").name
        safe_name = re.sub(r"[\x00-\x1f\x7f]", "", safe_name).strip() or "documento.pdf"
        if not safe_name.lower().endswith(".pdf"):
            safe_name = f"{safe_name}.pdf"
        safe_name = safe_name[:120]
        doc_id = uuid.uuid4().hex[:12]
        now = _now()
        pdf_path = self.root / "sessions" / sid / "docs" / f"{doc_id}.pdf"
        pdf_path.parent.mkdir(parents=True, exist_ok=True)
        pdf_path.write_bytes(raw)
        try:
            with self.pool.connection() as conn:
                with conn.cursor(row_factory=self._dict_row) as cur:
                    self._fetch_session(cur, sid)
                    cur.execute("SELECT count(*) AS total FROM documents WHERE session_id = %s", (sid,))
                    if int(cur.fetchone()["total"]) >= max_docs:
                        raise StoreError(f"El máximo es {max_docs} PDFs por sesión.")
                    cur.execute(
                        """
                        INSERT INTO documents
                            (session_id, id, name, bytes, sha256, status, created)
                        VALUES (%s, %s, %s, %s, %s, 'pending', %s)
                        RETURNING *
                        """,
                        (sid, doc_id, safe_name, len(raw), hashlib.sha256(raw).hexdigest(), now),
                    )
                    row = cur.fetchone()
                    cur.execute("UPDATE sessions SET updated = %s WHERE id = %s", (now, sid))
        except Exception:
            pdf_path.unlink(missing_ok=True)
            raise
        return self._row_to_doc(row)

    def update_doc(self, sid: str, doc_id: str, **fields) -> dict | None:
        clean = {key: value for key, value in fields.items() if key in ALLOWED_DOC_FIELDS}
        if not clean:
            return None
        assignments = ", ".join(f"{key} = %s" for key in clean)
        with self.pool.connection() as conn:
            with conn.cursor(row_factory=self._dict_row) as cur:
                cur.execute(
                    f"UPDATE documents SET {assignments} "
                    "WHERE session_id = %s AND id = %s RETURNING *",
                    list(clean.values()) + [sid, doc_id],
                )
                row = cur.fetchone()
                if row is not None:
                    cur.execute("UPDATE sessions SET updated = %s WHERE id = %s", (_now(), sid))
        return self._row_to_doc(row) if row is not None else None

    def fail_doc(self, sid: str, doc_id: str, message: str) -> None:
        try:
            self.update_doc(sid, doc_id, status="error", error=message)
        except SessionNotFound:
            pass

    def remove_doc(self, sid: str, doc_id: str) -> None:
        if not DOC_ID_RE.fullmatch(doc_id or ""):
            raise KeyError("Documento no encontrado.")
        with self.pool.connection() as conn:
            with conn.cursor(row_factory=self._dict_row) as cur:
                self._fetch_session(cur, sid)
                cur.execute(
                    "DELETE FROM documents WHERE session_id = %s AND id = %s RETURNING id",
                    (sid, doc_id),
                )
                if cur.fetchone() is None:
                    raise KeyError("Documento no encontrado.")
                cur.execute(
                    "UPDATE sessions SET index_version = index_version + 1, updated = %s WHERE id = %s",
                    (_now(), sid),
                )
        (self.root / "sessions" / sid / "docs" / f"{doc_id}.pdf").unlink(missing_ok=True)
        self._cache.pop(sid, None)

    def reset_epoch(self, sid: str) -> int:
        with self.pool.connection() as conn:
            row = conn.execute("SELECT reset_epoch FROM sessions WHERE id = %s", (sid,)).fetchone()
        if row is None:
            raise SessionNotFound("La sesión no existe. Recargá la página.")
        return int(row[0])

    # ---------------------------------------------------------------- index
    def load_index(self, sid: str) -> Index:
        with self.pool.connection() as conn:
            with conn.cursor(row_factory=self._dict_row) as cur:
                session = self._fetch_session(cur, sid)
                version = int(session["index_version"])
                cached = self._cache.get(sid)
                if cached and cached[0] == version:
                    return cached[1]
                cur.execute(
                    """
                    SELECT id, doc_id, doc_name, page, page_end, section, text,
                           embed_text, embedding
                    FROM chunks WHERE session_id = %s ORDER BY seq
                    """,
                    (sid,),
                )
                rows = cur.fetchall()
        chunks = [
            {
                "id": row["id"],
                "doc_id": row["doc_id"],
                "doc_name": row["doc_name"],
                "page": int(row["page"]),
                "page_end": int(row["page_end"]),
                "section": row["section"] or "",
                "text": row["text"],
                "embed_text": row["embed_text"],
            }
            for row in rows
        ]
        if rows:
            vectors = np.asarray(
                [_vector_to_numpy(row["embedding"]) for row in rows], dtype=np.float32
            )
        else:
            vectors = np.zeros((0, 0), dtype=np.float32)
        index = Index(chunks=chunks, vectors=vectors)
        self._cache[sid] = (version, index)
        _trim_cache(self._cache)
        return index

    def append_index(
        self,
        sid: str,
        doc_id: str,
        chunks: list[dict],
        vectors: np.ndarray,
        epoch: int | None = None,
    ) -> int:
        if not chunks:
            return 0
        matrix = np.asarray(vectors, dtype=np.float32)
        if matrix.ndim != 2 or matrix.shape[0] != len(chunks):
            raise StoreError("Los vectores no coinciden con los fragmentos.")
        with self.pool.connection() as conn:
            with conn.cursor(row_factory=self._dict_row) as cur:
                session = self._fetch_session(cur, sid)
                if epoch is not None and int(session["reset_epoch"]) != epoch:
                    return 0
                cur.execute(
                    "SELECT 1 FROM documents WHERE session_id = %s AND id = %s",
                    (sid, doc_id),
                )
                if cur.fetchone() is None:
                    return 0
                dim = int(session["embed_dim"])
                if dim and dim != matrix.shape[1]:
                    raise StoreError("Dimensión de embeddings inconsistente; reiniciá la sesión.")
                if not dim:
                    cur.execute(
                        "UPDATE sessions SET embed_dim = %s WHERE id = %s",
                        (int(matrix.shape[1]), sid),
                    )
                # Idempotent retry: a previous attempt may have inserted this
                # document before the process died.
                cur.execute(
                    "DELETE FROM chunks WHERE session_id = %s AND doc_id = %s",
                    (sid, doc_id),
                )
                rows = [
                    (
                        sid,
                        chunk["id"],
                        doc_id,
                        chunk.get("doc_name", "documento.pdf"),
                        int(chunk.get("page", 1)),
                        int(chunk.get("page_end", chunk.get("page", 1)) or 0),
                        chunk.get("section", "") or "",
                        chunk.get("text", ""),
                        chunk.get("embed_text", chunk.get("text", "")),
                        matrix[position],
                    )
                    for position, chunk in enumerate(chunks)
                ]
                cur.executemany(
                    """
                    INSERT INTO chunks
                        (session_id, id, doc_id, doc_name, page, page_end,
                         section, text, embed_text, embedding)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    """,
                    rows,
                )
                cur.execute(
                    "UPDATE sessions SET index_version = index_version + 1, updated = %s WHERE id = %s",
                    (_now(), sid),
                )
                cur.execute("SELECT count(*) AS total FROM chunks WHERE session_id = %s", (sid,))
                total = int(cur.fetchone()["total"])
        self._cache.pop(sid, None)
        return total

    def sessions(self) -> list[str]:
        with self.pool.connection() as conn:
            rows = conn.execute("SELECT id FROM sessions ORDER BY created DESC").fetchall()
        return [row[0] for row in rows]

    def clone_session(self, source_sid: str) -> str:
        new_sid = uuid.uuid4().hex
        source = self.root / "sessions" / source_sid
        destination = self.root / "sessions" / new_sid
        now = _now()
        with self.pool.connection() as conn:
            with conn.cursor(row_factory=self._dict_row) as cur:
                session = self._fetch_session(cur, source_sid)
                destination.mkdir(parents=True, exist_ok=True)
                source_docs = source / "docs"
                if source_docs.is_dir():
                    shutil.copytree(source_docs, destination / "docs", dirs_exist_ok=True)
                else:
                    (destination / "docs").mkdir(parents=True, exist_ok=True)
                cur.execute(
                    """
                    INSERT INTO sessions
                        (id, created, updated, index_version, reset_epoch, preset, embed_dim)
                    VALUES (%s, %s, %s, %s, 0, false, %s)
                    """,
                    (new_sid, now, now, int(session["index_version"]), int(session["embed_dim"])),
                )
                cur.execute(
                    """
                    INSERT INTO documents
                        (session_id, id, name, bytes, sha256, status, pages,
                         pages_done, chunks, chunks_done, error, description, created)
                    SELECT %s, id, name, bytes, sha256, status, pages,
                           pages_done, chunks, chunks_done, error, description, created
                    FROM documents WHERE session_id = %s
                    """,
                    (new_sid, source_sid),
                )
                cur.execute(
                    """
                    INSERT INTO chunks
                        (session_id, id, doc_id, doc_name, page, page_end,
                         section, text, embed_text, embedding)
                    SELECT %s, id, doc_id, doc_name, page, page_end,
                           section, text, embed_text, embedding
                    FROM chunks WHERE session_id = %s ORDER BY seq
                    """,
                    (new_sid, source_sid),
                )
        return new_sid

    def set_preset(self, sid: str, value: bool) -> None:
        """Protect/unprotect a session from the TTL sweeper."""
        with self.pool.connection() as conn:
            conn.execute(
                "UPDATE sessions SET preset = %s, updated = %s WHERE id = %s",
                (bool(value), _now(), sid),
            )

    def reset_index(self, sid: str) -> list[str]:
        with self.pool.connection() as conn:
            with conn.cursor(row_factory=self._dict_row) as cur:
                self._fetch_session(cur, sid)
                cur.execute(
                    "UPDATE documents SET status = 'pending', pages_done = 0, chunks = 0, "
                    "chunks_done = 0, error = NULL WHERE session_id = %s RETURNING id",
                    (sid,),
                )
                doc_ids = [row["id"] for row in cur.fetchall()]
                cur.execute("DELETE FROM chunks WHERE session_id = %s", (sid,))
                cur.execute(
                    "UPDATE sessions SET index_version = index_version + 1, "
                    "reset_epoch = reset_epoch + 1, embed_dim = 0, updated = %s WHERE id = %s",
                    (_now(), sid),
                )
        self._cache.pop(sid, None)
        return doc_ids

    # ---------------------------------------------------------------- session lifecycle
    def delete_session(self, sid: str) -> None:
        with self.pool.connection() as conn:
            with conn.cursor(row_factory=self._dict_row) as cur:
                session = self._fetch_session(cur, sid)
                if session["preset"]:
                    raise StoreError("La biblioteca de circuitos no se puede borrar.")
                cur.execute("DELETE FROM sessions WHERE id = %s", (sid,))
        shutil.rmtree(self.root / "sessions" / sid, ignore_errors=True)
        self._cache.pop(sid, None)
        self._touched.pop(sid, None)

    def stats(self, sid: str) -> dict:
        meta = self.meta(sid)
        with self.pool.connection() as conn:
            with conn.cursor(row_factory=self._dict_row) as cur:
                self._fetch_session(cur, sid)
                cur.execute(
                    """
                    SELECT count(*) AS chunks,
                           count(*) FILTER (WHERE length(trim(text)) = 0) AS empty_text,
                           count(*) FILTER (WHERE page < 1 OR page_end < page) AS bad_pages,
                           coalesce(min(vector_dims(embedding)), 0) AS dim_min,
                           coalesce(max(vector_dims(embedding)), 0) AS dim_max
                    FROM chunks WHERE session_id = %s
                    """,
                    (sid,),
                )
                row = cur.fetchone()
        return {
            "session_id": sid,
            "ttl_hours": self.ttl_hours,
            "updated": meta.get("updated", 0),
            "docs": len(meta["docs"]),
            "ready_docs": sum(1 for doc in meta["docs"] if doc.get("status") == "ready"),
            "chunks": int(row["chunks"]),
            "vectors": int(row["chunks"]),
            "vector_dim": int(row["dim_max"]),
            "vector_dim_min": int(row["dim_min"]),
            "empty_text": int(row["empty_text"]),
            "bad_pages": int(row["bad_pages"]),
        }

    def cleanup(self, force: bool = False) -> list[str]:
        if self.ttl_hours <= 0:
            return []
        cutoff = _now() - self.ttl_hours * 3600
        removed: list[str] = []
        with self.pool.connection() as conn:
            with conn.cursor(row_factory=self._dict_row) as cur:
                cur.execute(
                    """
                    SELECT s.id FROM sessions s
                    WHERE s.preset = false
                      AND s.updated < %s
                      AND NOT EXISTS (
                          SELECT 1 FROM documents d
                          WHERE d.session_id = s.id
                            AND d.status IN ('pending', 'processing')
                      )
                    """,
                    (cutoff,),
                )
                removed = [row["id"] for row in cur.fetchall()]
                if removed:
                    cur.execute("DELETE FROM sessions WHERE id = ANY(%s)", (removed,))
        for sid in removed:
            shutil.rmtree(self.root / "sessions" / sid, ignore_errors=True)
            self._cache.pop(sid, None)
            self._touched.pop(sid, None)
        # Orphan directories from an interrupted migration or a manual delete.
        base = self.root / "sessions"
        if base.is_dir():
            known = set(self.sessions())
            for path in base.iterdir():
                if not path.is_dir() or not SESSION_RE.fullmatch(path.name):
                    continue
                try:
                    old = path.stat().st_mtime < cutoff
                except OSError:
                    continue
                if old and path.name not in known:
                    shutil.rmtree(path, ignore_errors=True)
        return removed

    # ---------------------------------------------------------------- migration
    def import_legacy_session(self, sid: str, meta: dict, chunks: list[dict], vectors: np.ndarray) -> bool:
        """Copy one old JSONL/npy session into PostgreSQL. Idempotent."""
        if not SESSION_RE.fullmatch(sid or ""):
            return False
        matrix = np.asarray(vectors, dtype=np.float32)
        if len(chunks) != matrix.shape[0]:
            raise StoreError(f"{sid}: {len(chunks)} chunks y {matrix.shape[0]} vectores.")
        with self.pool.connection() as conn:
            with conn.cursor(row_factory=self._dict_row) as cur:
                cur.execute("SELECT 1 FROM sessions WHERE id = %s", (sid,))
                if cur.fetchone() is not None:
                    return False
                cur.execute(
                    """
                    INSERT INTO sessions
                        (id, created, updated, index_version, reset_epoch, preset, embed_dim)
                    VALUES (%s, %s, %s, %s, %s, %s, %s)
                    """,
                    (
                        sid,
                        float(meta.get("created", _now())),
                        float(meta.get("updated", _now())),
                        int(meta.get("index_version", 0)),
                        int(meta.get("reset_epoch", 0)),
                        bool(meta.get("preset")),
                        int(matrix.shape[1]) if matrix.size else 0,
                    ),
                )
                for doc in meta.get("docs") or []:
                    cur.execute(
                        """
                        INSERT INTO documents
                            (session_id, id, name, bytes, sha256, status, pages,
                             pages_done, chunks, chunks_done, error, description, created)
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                        """,
                        (
                            sid,
                            doc["id"],
                            doc.get("name", "documento.pdf"),
                            int(doc.get("bytes", 0)),
                            doc.get("sha256", ""),
                            doc.get("status", "pending"),
                            int(doc.get("pages", 0)),
                            int(doc.get("pages_done", 0)),
                            int(doc.get("chunks", 0)),
                            int(doc.get("chunks_done", 0)),
                            doc.get("error"),
                            doc.get("description", ""),
                            float(doc.get("created", _now())),
                        ),
                    )
                rows = [
                    (
                        sid,
                        chunk["id"],
                        chunk["doc_id"],
                        chunk.get("doc_name", "documento.pdf"),
                        int(chunk.get("page", 1)),
                        int(chunk.get("page_end", chunk.get("page", 1)) or 0),
                        chunk.get("section", "") or "",
                        chunk.get("text", ""),
                        chunk.get("embed_text", chunk.get("text", "")),
                        matrix[position],
                    )
                    for position, chunk in enumerate(chunks)
                ]
                if rows:
                    cur.executemany(
                        """
                        INSERT INTO chunks
                            (session_id, id, doc_id, doc_name, page, page_end,
                             section, text, embed_text, embedding)
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                        """,
                        rows,
                    )
        return True

    def close(self) -> None:
        self.pool.close()
