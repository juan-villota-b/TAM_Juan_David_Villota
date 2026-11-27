"""Generate the 3-4 word document catalog for legacy/migrated sessions.

New uploads generate their description during indexing. This command fills the
documents that were migrated from the old JSONL layout:

    python -m tam_rag.describe --data-dir /data
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .config import Config
from .descriptions import generate_description, sample_text
from .models import RuntimeModels
from .store import create_store


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Genera descripciones de 3-4 palabras.")
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--force", action="store_true", help="Regenera las existentes.")
    args = parser.parse_args(argv)

    cfg = Config.from_env()
    if args.data_dir:
        cfg.data_dir = Path(args.data_dir)
    store = create_store(cfg)
    models = RuntimeModels(cfg)
    provider = models.chat_provider
    updated = 0
    failed = 0
    for sid in store.sessions():
        try:
            docs = store.docs(sid)
        except Exception:
            continue
        ready = [
            doc
            for doc in docs
            if doc.get("status") == "ready"
            and (args.force or not (doc.get("description") or "").strip())
        ]
        if not ready:
            continue
        try:
            index = store.load_index(sid)
        except Exception as exc:
            print(f"{sid}: no se pudo leer el índice: {exc}", file=sys.stderr)
            failed += 1
            continue
        for doc in ready:
            chunks = [chunk for chunk in index.chunks if chunk.get("doc_id") == doc["id"]]
            description = generate_description(
                models.chat, doc["name"], sample_text(chunks), provider
            )
            store.update_doc(sid, doc["id"], description=description)
            updated += 1
            print(f"{sid} {doc['name']}: {description}", flush=True)
    print(f"descripciones={updated} errores={failed}")
    return 0 if failed == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
