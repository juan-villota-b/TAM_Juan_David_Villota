"""Offline retrieval evaluation over the indexed RETIE documents.

Run from rag-service:
    uv run python tools/eval_retrieval.py

It compares dense-only ranking with the hybrid (dense + BM25 + RRF) pipeline
and reports page hit@3/5 and keyword recall. No chat calls are made.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tam_rag.config import Config
from tam_rag.models import RuntimeModels
from tam_rag.pipeline import Pipeline, TOC_PATTERN
from tam_rag.store import Store
from tam_rag.text import tokenize

CASES = [
    {
        "question": "¿Qué normas rigen las instalaciones solares fotovoltaicas?",
        "pages": {86, 87, 88, 89},
        "terms": ["ntc 2050", "iec tr 63227", "título 13"],
    },
    {
        "question": "¿Cuáles son los componentes de un sistema típico de distribución?",
        "pages": {110},
        "terms": ["subestaciones", "circuitos primarios", "celdas", "circuitos secundarios"],
    },
    {
        "question": "¿Qué es el RETIE y cuál es su objeto?",
        "pages": {3, 6},
        "terms": ["reglamento técnico de instalaciones eléctricas", "objeto", "seguridad"],
    },
    {
        "question": "¿Qué documentación mínima debe tener el diseño de una instalación?",
        "pages": {13, 14, 15, 33},
        "terms": ["memorias de cálculo", "planos", "análisis de riesgos", "especificaciones"],
    },
    {
        "question": "¿Qué obligaciones tiene el diseñador de una instalación eléctrica?",
        "pages": {11},
        "terms": ["diseñador", "matrícula profesional", "responsable"],
    },
    {
        "question": "¿Qué dice el artículo 3.20.1 sobre redes de distribución?",
        "pages": {110},
        "terms": ["sistema típico de distribución", "subestaciones", "alimentadores"],
    },
    {
        "question": "¿Qué norma se cita para evaluar el riesgo por descargas atmosféricas?",
        "pages": {86, 87, 88, 89},
        "terms": ["iec tr 63227", "título 13", "descargas atmosféricas"],
    },
    {
        "question": "¿Cuáles son los libros del RETIE y qué contiene cada uno?",
        "pages": {1, 2, 3, 4, 6},
        "terms": ["libro 1", "libro 3", "disposiciones generales", "instalaciones"],
    },
    {
        "question": "¿Qué es una instalación eléctrica según el reglamento?",
        "pages": {3, 6, 14},
        "terms": ["instalación eléctrica", "circuitos eléctricos", "componentes"],
    },
    {
        "question": "¿Qué requisitos de puesta a tierra se exigen?",
        "pages": {44, 57, 58},
        "terms": ["puesta a tierra", "resistencia", "electrodo"],
    },
]


def dense_pages(pipeline: Pipeline, sid: str, question: str, limit: int = 8) -> list[int]:
    index = pipeline.store.load_index(sid)
    query = pipeline.models.embedder.embed([question])[0]
    scores = index.vectors @ query
    for position, chunk in enumerate(index.chunks):
        if TOC_PATTERN.search(chunk.get("text", "")):
            scores[position] *= 0.6
    pages: list[int] = []
    for position in np.argsort(-scores)[:limit]:
        page = int(index.chunks[int(position)].get("page", 0))
        if page not in pages:
            pages.append(page)
    return pages


def score(pages: list[int], terms: list[str], expected_pages: set[int], text: str) -> tuple[bool, bool, float, float]:
    hit3 = any(page in expected_pages for page in pages[:3])
    hit5 = any(page in expected_pages for page in pages[:5])
    reciprocal = 0.0
    for rank, page in enumerate(pages[:8]):
        if page in expected_pages:
            reciprocal = 1.0 / (rank + 1)
            break
    found = sum(1 for term in terms if term in text.lower())
    return hit3, hit5, reciprocal, found / len(terms)


def main() -> None:
    config = Config.from_env()
    store = Store(config.data_dir, config.session_ttl_hours)
    models = RuntimeModels(config)
    pipeline = Pipeline(config, store, models)

    sessions = store.sessions()
    if not sessions:
        raise SystemExit("No hay sesiones indexadas.")
    sid = max(
        sessions,
        key=lambda item: len(store.load_index(item).chunks),
    )
    index = store.load_index(sid)
    print(f"Sesión {sid}: {len(index.chunks)} chunks\n")

    totals = {
        "dense": [0, 0, 0.0, 0.0],
        "hybrid": [0, 0, 0.0, 0.0],
    }
    for case in CASES:
        question = case["question"]
        expected_pages = case["pages"]
        terms = case["terms"]

        dfirst = dense_pages(pipeline, sid, question)
        dense_text = " ".join(
            index.chunks[int(position)].get("text", "")
            for position in np.argsort(
                -(index.vectors @ models.embedder.embed([question])[0])
            )[:8]
        )
        sources = pipeline.retrieve(sid, question)
        hybrid_pages = list(dict.fromkeys(source.page for source in sources))
        hybrid_text = " ".join(source.text for source in sources)

        d = score(dfirst, terms, expected_pages, dense_text)
        h = score(hybrid_pages, terms, expected_pages, hybrid_text)
        for key, values in (("dense", d), ("hybrid", h)):
            totals[key][0] += int(values[0])
            totals[key][1] += int(values[1])
            totals[key][2] += values[2]
            totals[key][3] += values[3]
        print(f"== {question}")
        print(f"  denso : hit@3={d[0]} hit@5={d[1]} mrr={d[2]:.2f} terms={d[3]:.2f} pages={dfirst[:6]}")
        print(f"  híbrido: hit@3={h[0]} hit@5={h[1]} mrr={h[2]:.2f} terms={h[3]:.2f} pages={hybrid_pages[:8]}")

    print("\n=== resumen (10 preguntas) ===")
    for key, values in totals.items():
        print(
            f"{key:7s} hit@3={values[0]}/10 hit@5={values[1]}/10 "
            f"mrr={values[2]/10:.2f} terms={values[3]/10:.2f}"
        )


if __name__ == "__main__":
    main()
