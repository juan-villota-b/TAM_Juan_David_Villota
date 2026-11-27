"""One-shot migration from the old JSONL + .npy layout to PostgreSQL/pgvector.

Run inside the RAG container after the database is healthy:

    python -m tam_rag.migrate --data-dir /data

The old files stay untouched; the PDFs are still read from
``/data/sessions/<id>/docs``. Re-running the command is safe: sessions already
present in PostgreSQL are skipped.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from .config import Config
from .store import PgStore, SESSION_RE


def load_session(path: Path) -> tuple[dict, list[dict], np.ndarray]:
    meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
    chunks: list[dict] = []
    chunks_path = path / "chunks.jsonl"
    if chunks_path.is_file():
        for line in chunks_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                chunks.append(json.loads(line))
    vectors = np.zeros((0, 0), dtype=np.float32)
    vectors_path = path / "vectors.npy"
    if vectors_path.is_file():
        vectors = np.load(vectors_path, allow_pickle=False)
    if len(chunks) != vectors.shape[0]:
        raise RuntimeError(
            f"{path.name}: {len(chunks)} chunks y {vectors.shape[0]} vectores"
        )
    return meta, chunks, vectors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Migra sesiones JSONL a PostgreSQL.")
    parser.add_argument("--data-dir", default=None)
    args = parser.parse_args(argv)

    cfg = Config.from_env()
    if not cfg.database_url:
        print("RAG_DATABASE_URL no está configurada.", file=sys.stderr)
        return 1
    data_dir = Path(args.data_dir) if args.data_dir else cfg.data_dir
    store = PgStore(cfg.database_url, data_dir, cfg.session_ttl_hours)
    base = data_dir / "sessions"
    if not base.is_dir():
        print(f"No existe {base}", file=sys.stderr)
        return 1

    imported = 0
    skipped = 0
    failed = 0
    for path in sorted(base.iterdir()):
        if not path.is_dir() or not SESSION_RE.fullmatch(path.name):
            continue
        if not (path / "meta.json").is_file():
            continue
        try:
            meta, chunks, vectors = load_session(path)
            if store.import_legacy_session(path.name, meta, chunks, vectors):
                imported += 1
                print(
                    f"importada {path.name}: {len(meta.get('docs') or [])} docs, "
                    f"{len(chunks)} chunks, dim {vectors.shape[1] if vectors.size else 0}",
                    flush=True,
                )
            else:
                skipped += 1
                print(f"existente {path.name}", flush=True)
        except Exception as exc:  # keep going: one corrupt session must not block the rest
            failed += 1
            print(f"ERROR {path.name}: {exc}", file=sys.stderr, flush=True)

    print(f"migradas={imported} existentes={skipped} errores={failed}")
    return 0 if failed == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
