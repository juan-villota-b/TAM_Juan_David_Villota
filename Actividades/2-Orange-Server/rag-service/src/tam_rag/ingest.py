"""Background PDF indexing: extract, chunk, embed and append to the session index."""

from __future__ import annotations

import re
import threading
from collections import defaultdict
from concurrent.futures import Future, ThreadPoolExecutor

import numpy as np

from .config import Config
from .descriptions import fallback_description, generate_description, sample_text
from .ollama_client import OllamaError
from .opencode_client import OpenCodeError
from .store import Store
from .text import PdfError, chunk_sections, extract_pages, is_scanned, pdf_page_count


class IndexCancelled(Exception):
    """The user removed the document while it was being indexed."""


class StaleIndex(Exception):
    """The embedding model changed; a new job reindexes the document."""


class Indexer:
    def __init__(self, store: Store, models, config: Config, workers: int = 2) -> None:
        self.store = store
        self.models = models
        self.config = config
        self._pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="tam-rag-index")
        self._locks: dict[str, threading.Lock] = defaultdict(threading.Lock)
        self._futures: set[Future] = set()
        self._cancelled: set[tuple[str, str]] = set()
        self._cancel_lock = threading.Lock()

    def cancel(self, sid: str, doc_id: str) -> None:
        with self._cancel_lock:
            self._cancelled.add((sid, doc_id))

    def _is_cancelled(self, sid: str, doc_id: str) -> bool:
        with self._cancel_lock:
            return (sid, doc_id) in self._cancelled

    def _clear_cancel(self, sid: str, doc_id: str) -> None:
        with self._cancel_lock:
            self._cancelled.discard((sid, doc_id))

    def submit(self, sid: str, doc_ids: list[str]) -> None:
        if not doc_ids:
            return
        future = self._pool.submit(self._run, sid, list(doc_ids))
        self._futures.add(future)
        future.add_done_callback(self._futures.discard)

    def _run(self, sid: str, doc_ids: list[str]) -> None:
        embedder, version = self.models.embedding_client()
        epoch = self.store.reset_epoch(sid)
        with self._locks[sid]:
            for doc_id in doc_ids:
                try:
                    if self._is_cancelled(sid, doc_id):
                        continue
                    if version != self.models.embed_version:
                        raise StaleIndex()
                    self._process(sid, doc_id, embedder, version, epoch)
                except (IndexCancelled, StaleIndex):
                    pass
                except PdfError as exc:
                    self.store.fail_doc(sid, doc_id, str(exc))
                except (OllamaError, OpenCodeError) as exc:
                    self.store.fail_doc(sid, doc_id, f"No se pudieron generar los embeddings: {exc}")
                except Exception as exc:  # keep the worker alive for the next document
                    self.store.fail_doc(sid, doc_id, f"Error al indexar: {exc}")
                finally:
                    self._clear_cancel(sid, doc_id)

    def _stale(self, version: int) -> bool:
        return version != self.models.embed_version

    def _process(self, sid: str, doc_id: str, embedder, version: int, epoch: int) -> None:
        if self._is_cancelled(sid, doc_id):
            raise IndexCancelled()
        if self._stale(version):
            raise StaleIndex()
        doc = self.store.get_doc(sid, doc_id)
        if doc["status"] == "ready":
            return
        path = self.store.session_dir(sid) / "docs" / f"{doc_id}.pdf"
        self.store.update_doc(sid, doc_id, status="processing", error=None)

        total_pages = pdf_page_count(path)
        if total_pages == 0:
            raise PdfError("El PDF no tiene páginas.")
        if total_pages > self.config.max_pages:
            raise PdfError(
                f"El PDF tiene {total_pages} páginas; el máximo es {self.config.max_pages}."
            )
        self.store.update_doc(sid, doc_id, pages=total_pages)

        if self._is_cancelled(sid, doc_id):
            raise IndexCancelled()
        if self._stale(version):
            raise StaleIndex()
        pages = extract_pages(path)
        if is_scanned(pages):
            raise PdfError(
                "El PDF no tiene capa de texto (parece escaneado). Subí una versión con texto seleccionable."
            )

        raw_chunks: list[dict] = []
        for page_number, page_text in enumerate(pages, start=1):
            for section, piece in chunk_sections(
                page_text, self.config.chunk_size, self.config.chunk_overlap
            ):
                raw_chunks.append(
                    {
                        "page": page_number,
                        "page_end": page_number,
                        "section": section,
                        "text": piece,
                    }
                )

        # A page can start mid-sentence (the PDF keeps the previous page's
        # sentence). Merge that fragment into the previous chunk instead of
        # returning a chunk that starts with "en definida. ...".
        soft_limit = self.config.chunk_size + 400
        merged: list[dict] = []
        for item in raw_chunks:
            first_line = item["text"].split("\n", 1)[0].strip()
            # "a.", "b.", "1." are complete list items; a lowercase sentence
            # fragment is a page/paragraph continuation and should be merged.
            is_list_marker = bool(re.fullmatch(r"[A-Za-z0-9]{1,3}[.)]", first_line))
            if merged and item["text"][:1].islower() and not is_list_marker:
                previous = merged[-1]
                if len(previous["text"]) + 1 + len(item["text"]) <= soft_limit:
                    previous["text"] = f"{previous['text'].rstrip()} {item['text'].lstrip()}"
                    previous["page_end"] = item["page_end"]
                    continue
            merged.append(item)

        description = fallback_description(doc["name"])
        try:
            chat = getattr(self.models, "chat", None)
            if chat is not None:
                description = generate_description(
                    chat,
                    doc["name"],
                    sample_text(merged),
                    getattr(self.models, "chat_provider", ""),
                )
        except Exception:
            # The catalog is useful metadata, never a reason to fail indexing.
            description = fallback_description(doc["name"])
        self.store.update_doc(sid, doc_id, description=description)

        chunks: list[dict] = []
        for item in merged:
            context = f"{doc['name']} · {description} · página {item['page']}"
            if item["section"]:
                context += f" · {item['section']}"
            chunks.append(
                {
                    "id": f"{doc_id}-{len(chunks):05d}",
                    "doc_id": doc_id,
                    "doc_name": doc["name"],
                    "page": item["page"],
                    "page_end": item["page_end"],
                    "section": item["section"],
                    "text": item["text"],
                    "embed_text": f"{context}\n\n{item['text']}",
                }
            )
        if not chunks:
            raise PdfError("El PDF no produjo fragmentos de texto útiles.")
        self.store.update_doc(sid, doc_id, chunks=len(chunks), chunks_done=0)

        vectors: list[np.ndarray] = []
        done = 0
        for start in range(0, len(chunks), self.config.embed_batch):
            if self._is_cancelled(sid, doc_id):
                raise IndexCancelled()
            if self._stale(version):
                raise StaleIndex()
            batch = chunks[start : start + self.config.embed_batch]
            vectors.append(embedder.embed([chunk["embed_text"] for chunk in batch]))
            if self._stale(version):
                raise StaleIndex()
            if self._is_cancelled(sid, doc_id):
                raise IndexCancelled()
            done += len(batch)
            pages_done = max(chunk["page"] for chunk in batch)
            self.store.update_doc(sid, doc_id, chunks_done=done, pages_done=pages_done)

        if self._is_cancelled(sid, doc_id):
            raise IndexCancelled()
        if self._stale(version):
            raise StaleIndex()
        matrix = np.vstack(vectors) if vectors else np.zeros((0, 0), dtype=np.float32)
        self.store.append_index(sid, doc_id, chunks, matrix, epoch=epoch)
        self.store.update_doc(
            sid,
            doc_id,
            status="ready",
            chunks_done=len(chunks),
            pages_done=total_pages,
            error=None,
        )

    def shutdown(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)
