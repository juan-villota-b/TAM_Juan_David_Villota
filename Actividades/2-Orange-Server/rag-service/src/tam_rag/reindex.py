"""Reindex one session (used to migrate the circuits template to the new chunker).

    python -m tam_rag.reindex --session 85dd... --preset
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from .config import Config
from .ingest import Indexer
from .models import RuntimeModels
from .store import create_store


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Reindexa una sesión completa.")
    parser.add_argument("--session", required=True)
    parser.add_argument(
        "--keep-preset",
        action="store_true",
        help="Restaura preset=true al terminar (para la plantilla de circuitos).",
    )
    parser.add_argument("--timeout", type=int, default=1800)
    parser.add_argument("--data-dir", default=None)
    args = parser.parse_args(argv)

    cfg = Config.from_env()
    if args.data_dir:
        cfg.data_dir = Path(args.data_dir)
    store = create_store(cfg)
    sid = args.session
    meta = store.meta(sid)
    was_preset = bool(meta.get("preset"))
    if was_preset or args.keep_preset:
        store.set_preset(sid, False)
    doc_ids = store.reset_index(sid)
    if not doc_ids:
        print(f"{sid}: no tiene documentos para reindexar", file=sys.stderr)
        if was_preset or args.keep_preset:
            store.set_preset(sid, True)
        return 1

    print(f"{sid}: reindexando {len(doc_ids)} documentos", flush=True)
    models = RuntimeModels(cfg)
    indexer = Indexer(store, models, cfg)
    started = time.perf_counter()
    indexer.submit(sid, doc_ids)
    deadline = time.time() + max(60, args.timeout)
    last = None
    try:
        while time.time() < deadline:
            docs = store.docs(sid)
            state = tuple(
                (doc["id"], doc["status"], doc["chunks_done"], doc["chunks"])
                for doc in docs
            )
            if state != last:
                print(
                    "  "
                    + " | ".join(
                        f"{doc['name']}: {doc['status']} "
                        f"{doc['chunks_done']}/{doc['chunks']}"
                        for doc in docs
                    ),
                    flush=True,
                )
                last = state
            if docs and all(doc["status"] in {"ready", "error"} for doc in docs):
                break
            time.sleep(5)
        else:
            print("  tiempo de espera agotado; cancelando indexación", file=sys.stderr)
            for doc_id in doc_ids:
                indexer.cancel(sid, doc_id)
    finally:
        indexer.shutdown()
        if was_preset or args.keep_preset:
            store.set_preset(sid, True)

    stats = store.stats(sid)
    errors = [doc for doc in store.docs(sid) if doc["status"] == "error"]
    print(
        f"listo en {time.perf_counter() - started:.1f}s: "
        f"{stats['chunks']} chunks, {stats['ready_docs']}/{stats['docs']} listos, "
        f"dims {stats['vector_dim']}, errores {len(errors)}",
        flush=True,
    )
    for doc in errors:
        print(f"  ERROR {doc['name']}: {doc['error']}", file=sys.stderr)
    return 0 if not errors else 2


if __name__ == "__main__":
    raise SystemExit(main())
