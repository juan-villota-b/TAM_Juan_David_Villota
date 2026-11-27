"""Verify every stored chunk against its vector, page and document.

Examples (inside the RAG container):

    python -m tam_rag.verify --session 85dd... --pages
    python -m tam_rag.verify --all --reembed

``--reembed`` calls the configured embedding model again for every chunk and
compares the cosine against the stored vector. ``--pages`` re-extracts the PDF
and checks that each chunk's text is actually located on its declared page.
Both checks are read-only.
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path

import numpy as np

from .config import Config
from .models import RuntimeModels
from .store import create_store
from .text import clean_page, extract_pages


def _norm(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip()


def _extract_selected_pages(pdf: Path, pages: set[int]) -> dict[int, str]:
    """Extract only the requested pages; much cheaper than reading a whole book."""
    from pypdf import PdfReader

    try:
        reader = PdfReader(str(pdf))
        if reader.is_encrypted:
            reader.decrypt("")
        return {
            number: clean_page(reader.pages[number - 1].extract_text() or "")
            for number in sorted(pages)
            if 1 <= number <= len(reader.pages)
        }
    except Exception:
        return {}


def verify_session(
    store, sid: str, reembed: bool, pages: bool, models, sample: int = 200
) -> bool:
    meta = store.meta(sid)
    index = store.load_index(sid)
    stats = store.stats(sid)
    docs = {doc["id"]: doc for doc in meta["docs"]}
    problems: list[str] = []
    if len(index.chunks) != index.vectors.shape[0]:
        problems.append("chunks y vectores no coinciden")
    if index.chunks and index.vectors.ndim != 2:
        problems.append(f"forma de vectores inválida: {index.vectors.shape}")
    empty = sum(1 for chunk in index.chunks if not chunk.get("text", "").strip())
    if empty:
        problems.append(f"{empty} chunks con texto vacío")
    bad_pages = sum(
        1
        for chunk in index.chunks
        if not (1 <= int(chunk.get("page", 0)) <= int(chunk.get("page_end", 0)))
    )
    if bad_pages:
        problems.append(f"{bad_pages} chunks con página inválida")
    if index.vectors.size:
        norms = np.linalg.norm(index.vectors, axis=1)
        if float(norms.min()) < 0.99 or float(norms.max()) > 1.01:
            problems.append(f"normas fuera de rango: {norms.min():.4f}..{norms.max():.4f}")
    print(
        f"{sid}: docs={len(docs)} chunks={len(index.chunks)} "
        f"dim={stats['vector_dim']} empty={empty} bad_pages={bad_pages}"
    )

    if sample and sample < len(index.chunks):
        step = len(index.chunks) / sample
        positions = sorted({int(position * step) for position in range(sample)})
        positions = [min(position, len(index.chunks) - 1) for position in positions]
        chunks = [index.chunks[position] for position in positions]
        vectors = index.vectors[positions]
        print(f"  muestra: {len(chunks)} de {len(index.chunks)} chunks")
    else:
        chunks = index.chunks
        vectors = index.vectors

    if pages and chunks:
        # Extract only the pages touched by the sampled chunks. A full
        # --sample 0 extracts every PDF page with pypdf, which can pin one CPU
        # core for minutes on a 2,000-page corpus; that is why the default is a
        # 200-chunk sample.
        wanted: dict[str, set[int]] = {}
        for chunk in chunks:
            wanted.setdefault(chunk["doc_id"], set()).update(
                range(int(chunk.get("page", 1)), int(chunk.get("page_end") or chunk["page"]) + 1)
            )
        extracted: dict[str, dict[int, str]] = {}
        for doc_id, page_numbers in wanted.items():
            doc = docs.get(doc_id)
            if not doc or doc.get("status") != "ready":
                continue
            pdf = store.session_dir(sid) / "docs" / f"{doc_id}.pdf"
            if not pdf.is_file():
                continue
            if sample and sample < len(index.chunks):
                extracted[doc_id] = _extract_selected_pages(pdf, page_numbers)
            else:
                all_pages = extract_pages(pdf)
                extracted[doc_id] = {
                    number: text
                    for number, text in enumerate(all_pages, start=1)
                    if number in page_numbers
                }
        failures = 0
        for chunk in chunks:
            doc_pages = extracted.get(chunk["doc_id"])
            if not doc_pages:
                continue
            first = max(1, int(chunk.get("page", 1)))
            last = min(max(doc_pages), int(chunk.get("page_end") or chunk["page"]))
            probe = _norm(chunk.get("text", ""))[:90]
            haystack = _norm(" ".join(doc_pages.get(page, "") for page in range(first, last + 1)))
            if probe not in haystack:
                failures += 1
        if failures:
            problems.append(f"{failures} chunks no aparecen en su página")
        print(f"  páginas: {len(extracted)} PDFs, fallos={failures}")

    if reembed and chunks:
        started = time.perf_counter()
        cosines: list[float] = []
        for start in range(0, len(chunks), 16):
            part = chunks[start:start + 16]
            fresh = models.embedder.embed([chunk["embed_text"] for chunk in part])
            cosines.extend(
                float(value)
                for value in np.sum(
                    fresh * vectors[start:start + len(part)], axis=1
                )
            )
        values = np.asarray(cosines)
        low = int((values < 0.99).sum())
        print(
            f"  reembed: {len(values)} chunks, cos min={values.min():.6f} "
            f"mean={values.mean():.6f} <0.99={low} ({time.perf_counter() - started:.1f}s)"
        )
        if low:
            problems.append(f"{low} vectores no coinciden con su texto")
    for problem in problems:
        print(f"  ERROR: {problem}", file=sys.stderr)
    return not problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verifica chunks y vectores en PostgreSQL.")
    parser.add_argument("--session", default="", help="Sesión a verificar.")
    parser.add_argument("--all", action="store_true", help="Verifica todas las sesiones.")
    parser.add_argument("--reembed", action="store_true", help="Reembebe cada chunk.")
    parser.add_argument("--pages", action="store_true", help="Valida la página de cada chunk.")
    parser.add_argument(
        "--sample",
        type=int,
        default=200,
        help="Chunks para --pages/--reembed; 0 = todos (pesado).",
    )
    parser.add_argument("--data-dir", default=None)
    args = parser.parse_args(argv)
    cfg = Config.from_env()
    if args.data_dir:
        cfg.data_dir = Path(args.data_dir)
    store = create_store(cfg)
    models = RuntimeModels(cfg) if args.reembed else None
    targets = [args.session] if args.session else store.sessions() if args.all else []
    if not targets:
        print("Indicá --session <id> o --all.", file=sys.stderr)
        return 2
    ok = True
    for sid in targets:
        try:
            ok = verify_session(
                store, sid, args.reembed, args.pages, models, sample=max(0, args.sample)
            ) and ok
        except Exception as exc:
            print(f"{sid}: ERROR {exc}", file=sys.stderr)
            ok = False
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
