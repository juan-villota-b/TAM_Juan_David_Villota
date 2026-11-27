"""Retrieval-augmented answering: sources, streaming and the no-support fallback."""

from __future__ import annotations

import re
import time
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

from . import messages
from .bm25 import BM25
from .config import Config
from .ollama_client import OllamaError
from .opencode_client import OpenCodeError
from .store import Store
from .text import STOPWORDS, phrase_tokens, tokenize


@dataclass
class Source:
    number: int
    doc_id: str
    doc_name: str
    page: int
    score: float
    text: str
    page_end: int = 0
    section: str = ""
    chunk_id: str = ""
    match: str = ""

    @property
    def snippet(self) -> str:
        # Send the whole chunk so the UI is not truncated mid-definition.
        return re.sub(r"\s+", " ", self.text).strip()[:1600]

    def as_dict(self) -> dict:
        return {
            "number": self.number,
            "doc_id": self.doc_id,
            "doc_name": self.doc_name,
            "page": self.page,
            "page_end": self.page_end or self.page,
            "score": round(float(self.score), 4),
            "section": self.section,
            "snippet": self.snippet,
        }


TOC_PATTERN = re.compile(r"(?:\.\s*){8,}")
CODE_PATTERN = re.compile(r"\b(?:[^\W\d_]{2,}\s?\d+|\d+(?:\.\d+)+)\b", re.UNICODE)
EXACT_CODE_PATTERN = re.compile(r"\b\d+\.\d+(?:\.\d+)*\b")


SYSTEM_PROMPT = (
    "Sos un asistente que responde preguntas sobre los documentos que subió el usuario.\n"
    "Respondé en español, con precisión y sin inventar.\n"
    "Usá únicamente la información del contexto entregado.\n"
    "No copies el contexto ni las líneas de fuente.\n"
    "Usá Markdown básico: **negrita**, *cursiva*, listas con «- » y párrafos.\n"
    "Escribí las fórmulas matemáticas en LaTeX: en línea entre $...$ y en bloque "
    "entre $$...$$. El resto del texto, en español normal.\n"
    "Si el contexto no alcanza para responder, escribí exactamente: "
    f"\"{messages.NO_SUPPORT}\"\n"
    "La conversación previa, si existe, solo sirve para entender a qué se refiere "
    "la pregunta; los datos deben salir del contexto.\n"
    "Si la pregunta pide una lista o «cada uno», recorré todos los elementos que "
    "aparezcan en el contexto, sin omitir los que tengan definición.\n"
    "Si el contexto solo menciona una norma, sección o documento sin reproducir su "
    "contenido, decilo explícitamente y citá dónde se menciona; no respondas "
    "solamente que no encontraste información.\n"
    "Cuando uses un fragmento, citá su número entre corchetes, por ejemplo [1], "
    "al final de la idea.\n"
    "Si la pregunta usa una categoría o término que no aparece en el contexto, "
    "decilo y mencioná el contenido más cercano que sí aparezca; no inventes una "
    "lista.\n"
)

OVERVIEW_INSTRUCTIONS = (
    "El usuario pidió un resumen o panorama. Usá el muestreo representativo de los "
    "documentos para describir de qué tratan, sus secciones y sus puntos principales. "
    "Si el muestreo no alcanza para afirmar algo, aclaralo; no inventes.\n"
)


def clean_answer(text: str) -> str:
    """Remove artifacts the small model copies from the prompt."""
    text = text.strip()
    text = re.sub(r"^\[\d+\]\s*\([^)]*página\s*\d+\)\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"^(respuesta|answer)\s*:\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*\[Fuente\s+\d+:[^\]]*\]\s*$", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*\[Fuente\s+\d+\]\s*$", "", text, flags=re.IGNORECASE)
    text = re.sub(r"(?im)^\s*fuentes?\s*:.*$", "", text)
    return text.strip()


FALLBACK_PATTERN = re.compile(
    rf"(?:{re.escape(messages.NO_SUPPORT)}|SIN_SUSTENTO)\.?",
    re.IGNORECASE,
)


def strip_fallback(text: str) -> str:
    """Remove the fallback sentence when the model appends it after an answer."""
    return re.sub(r"\s{2,}", " ", FALLBACK_PATTERN.sub(" ", text)).strip()


MATH_SYMBOLS = {
    r"\cdot": "·",
    r"\times": "×",
    r"\pi": "π",
    r"\Omega": "Ω",
    r"\omega": "ω",
    r"\theta": "θ",
    r"\phi": "φ",
    r"\mu": "µ",
    r"\infty": "∞",
    r"\approx": "≈",
    r"\le": "≤",
    r"\ge": "≥",
    r"\pm": "±",
    r"\,": " ",
    r"\;": " ",
    r"\!": "",
    r"\ ": " ",
}


def plain_math(text: str) -> str:
    """Turn simple LaTeX from the small model into readable plain text."""
    text = text.replace("$$", "").replace("$", "")
    text = re.sub(r"\\frac\{([^{}]*)\}\{([^{}]*)\}", r"(\1) / (\2)", text)
    text = re.sub(r"\\sqrt\{([^{}]*)\}", r"sqrt(\1)", text)
    text = re.sub(r"\\text\{([^{}]*)\}", r"\1", text)
    for latex, plain in MATH_SYMBOLS.items():
        text = text.replace(latex, plain)
    text = re.sub(r"\\[a-zA-Z]+\s*", "", text)
    text = text.replace("{", "").replace("}", "").replace("\\", "")
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r"\s+([.,;:!?])", r"\1", text)
    return text.strip()


class Pipeline:
    def __init__(self, config: Config, store: Store, models) -> None:
        self.config = config
        self.store = store
        self.models = models
        self._bm25_cache: dict[tuple, BM25] = {}
        self._vocab_cache: dict[tuple, set[str]] = {}
        self._normalized_cache: dict[tuple, list[str]] = {}
        self._router_cache: dict[tuple[str, str], tuple[float, list[str]]] = {}

    def _clean_history(self, history: list[dict] | None) -> list[dict]:
        items: list[dict] = []
        seen: set[tuple[str, str]] = set()
        for message in (history or [])[-24:]:
            role = str(message.get("role", ""))
            text = re.sub(r"\s+", " ", str(message.get("text", ""))).strip()
            if role not in {"user", "assistant"} or not text:
                continue
            key = (role, text)
            if key in seen:
                continue
            seen.add(key)
            items.append({"role": role, "text": text})
        return items

    def _select_history(
        self, question: str, history: list[dict] | None
    ) -> list[dict]:
        """Pick the prior turns that actually relate to the new question.

        A fixed window loses the referent after a few unrelated turns: asking
        "explicame las normas" twenty messages later should still find the norm
        answer. Each candidate is embedded once and the closest ones are kept.
        """
        items = self._clean_history(history)
        if not items:
            return []
        try:
            vectors = self.models.embedder.embed(
                [question] + [item["text"][:800] for item in items]
            )
        except (OllamaError, OpenCodeError):
            return []
        query = vectors[0]
        similarities = vectors[1:] @ query
        chosen = [
            int(position)
            for position in np.argsort(-similarities)
            if float(similarities[int(position)]) >= self.config.history_min_score
        ][:4]
        selected: list[dict] = []
        for order, position in enumerate(sorted(chosen)):
            item = dict(items[position])
            item["_similarity"] = float(similarities[position])
            item["_order"] = order
            selected.append(item)
        selected.sort(key=lambda message: message["_similarity"], reverse=True)
        return selected

    def _vocabulary(self, sid: str, index) -> set[str]:
        key = self._corpus_key(index.chunks)
        cached = self._vocab_cache.get(key)
        if cached is not None:
            return cached
        vocabulary: set[str] = set()
        for chunk in index.chunks:
            vocabulary.update(
                tokenize(chunk.get("embed_text") or chunk.get("text", ""))
            )
        self._vocab_cache[key] = vocabulary
        if len(self._vocab_cache) > 6:
            self._vocab_cache.pop(next(iter(self._vocab_cache)))
        return vocabulary

    def _expand_queries(self, sid: str, question: str) -> list[str]:
        """Bridge vocabulary gaps with the chat model, only when needed.

        "Lugares no interconectados" does not appear in the loaded RETIE books;
        "no conectados a la red general" does. Expanding the query with the
        model lets retrieval find the closest passages instead of a flat
        no-support answer. Questions whose terms are already in the corpus pay
        no extra chat call.
        """
        index = self.store.load_index(sid)
        if not index.chunks:
            return []
        vocabulary = self._vocabulary(sid, index)
        unknown = [
            term
            for term in tokenize(question)
            if len(term) > 3 and term not in vocabulary
        ][:5]
        if not unknown:
            return []
        chat = self.models.chat
        options = chat.chat_options(self.config.num_ctx, 160, 0.1)
        messages = [
            {
                "role": "system",
                "content": (
                    "Sos un asistente de búsqueda para un RAG. La pregunta usa "
                    "términos que no aparecen en los documentos. Reescribila en "
                    "hasta 3 consultas equivalentes, con sinónimos y frases que "
                    "podrían aparecer en un texto técnico. Devolvé solo las "
                    "consultas, una por línea, sin numeración ni explicación."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Pregunta: {question}\n"
                    f"Términos fuera del vocabulario: {', '.join(unknown)}"
                ),
            },
        ]
        pieces: list[str] = []
        try:
            for delta in chat.stream_chat(messages, options):
                pieces.append(delta)
                if sum(len(piece) for piece in pieces) > 500:
                    break
        except (OllamaError, OpenCodeError):
            return []
        raw = "".join(pieces)
        queries: list[str] = []
        for line in raw.splitlines():
            line = re.sub(r"^[\s\-\*\d\.\)]+", "", line).strip()
            if 12 <= len(line) <= 300 and line not in queries:
                queries.append(line)
            if len(queries) >= 3:
                break
        return queries

    def _query_texts(
        self,
        question: str,
        selected_history: list[dict] | None,
        extra_queries: list[str] | None = None,
    ) -> list[str]:
        """The question plus the most relevant prior turns, each embedded alone.

        Embedding history and question together dilutes both: a broad question
        ("normas que rigen las instalaciones") pulls the object/scope pages while
        the specific answer ("RETIE, NTC 2050, IEC TR 63227") lives elsewhere.
        Keeping one query per turn lets both intents reach the context.
        """
        texts = [question]
        for message in selected_history or []:
            text = str(message.get("text", "")).strip()
            if text:
                texts.append(text[:900])
        for text in extra_queries or []:
            if text.strip():
                texts.append(text.strip()[:900])
        return list(dict.fromkeys(texts))

    @staticmethod
    def _corpus_key(chunks: list[dict]) -> tuple:
        """Identify a corpus by content so clones share the token caches."""
        if not chunks:
            return (0, "", "")
        return (len(chunks), chunks[0].get("id", ""), chunks[-1].get("id", ""))

    def warm(self, sid: str) -> None:
        """Build the lexical caches ahead of the first question."""
        started = time.perf_counter()
        index = self.store.load_index(sid)
        if not index.chunks:
            return
        self._vocabulary(sid, index)
        self._bm25_for(sid, index.chunks)
        self._normalized_chunks(sid, index)
        print(
            f"tam-rag warm {sid}: {time.perf_counter() - started:.1f}s "
            f"({len(index.chunks)} chunks)",
            flush=True,
        )

    def _bm25_for(self, sid: str, chunks: list[dict]) -> BM25:
        key = self._corpus_key(chunks)
        cached = self._bm25_cache.get(key)
        if cached is None:
            cached = BM25(
                [chunk.get("embed_text") or chunk.get("text", "") for chunk in chunks]
            )
            self._bm25_cache[key] = cached
            if len(self._bm25_cache) > 6:
                self._bm25_cache.pop(next(iter(self._bm25_cache)))
        return cached

    def _catalog_text(self, docs: list[dict]) -> str:
        lines = ["Documentos cargados:"]
        for doc in docs:
            description = (doc.get("description") or "").strip()
            lines.append(f"- {doc.get('name', 'documento')}: {description or 'sin descripción'}")
        return "\n".join(lines) if len(lines) > 1 else ""

    @staticmethod
    def _router_catalog(docs: list[dict]) -> str:
        lines = ["Documentos disponibles (id: nombre — descripción):"]
        for doc in docs:
            lines.append(
                f"{doc['id']}: {doc.get('name', 'documento')} — "
                f"{(doc.get('description') or '').strip()}"
            )
        return "\n".join(lines)

    @staticmethod
    def _router_options() -> dict:
        return {
            "temperature": 0.0,
            "max_tokens": 512,
            "top_p": 0.9,
            "reasoning_effort": "low",
        }

    def _route_docs(self, sid: str, question: str, docs: list[dict]) -> list[str]:
        """Ask the chat model which PDFs look relevant, using 3-4 word descriptions.

        This is a soft route: the returned ids only boost their chunks, they
        never hide the rest of the corpus. A wrong or slow model answer is
        harmless because retrieval still runs over every document.
        """
        described = [doc for doc in docs if (doc.get("description") or "").strip()]
        if not self.config.doc_router or len(described) < 2:
            return []
        key = (sid, re.sub(r"\s+", " ", question.lower()).strip()[:500])
        now = time.monotonic()
        cached = self._router_cache.get(key)
        if cached and now - cached[0] < 600:
            return list(cached[1])
        catalog = self._router_catalog(described)
        messages = [
            {
                "role": "system",
                "content": (
                    "Sos un router de documentos. Recibís una pregunta y un catálogo "
                    "con el id y una descripción de 3 o 4 palabras de cada PDF. "
                    "Devolvé solo los ids de los documentos que puedan responder, "
                    "separados por coma. Si la pregunta es general o no estás seguro, "
                    "devolvé la palabra TODOS."
                ),
            },
            {
                "role": "user",
                "content": f"{catalog}\n\nPregunta: {question}",
            },
        ]
        parts: list[str] = []
        try:
            try:
                stream = self.models.chat.stream_chat(
                    messages, self._router_options(), timeout=20
                )
            except TypeError:
                stream = self.models.chat.stream_chat(messages, self._router_options())
            for delta in stream:
                parts.append(delta)
                if sum(len(part) for part in parts) > 300:
                    break
        except Exception:
            self._router_cache[key] = (now, [])
            return []
        raw = "".join(parts).lower()
        if re.search(r"\b(todos|all|ninguno|none)\b", raw):
            chosen: list[str] = []
        else:
            by_id = {doc["id"]: doc["id"] for doc in described}
            chosen = []
            for candidate in re.findall(r"\b[0-9a-f]{12}\b", raw):
                if candidate in by_id and candidate not in chosen:
                    chosen.append(candidate)
            chosen = chosen[:4]
        self._router_cache[key] = (now, chosen)
        if len(self._router_cache) > 128:
            self._router_cache.pop(next(iter(self._router_cache)))
        return chosen

    def retrieve(
        self,
        sid: str,
        question: str,
        selected_history: list[dict] | None = None,
        extra_queries: list[str] | None = None,
        boost_docs: set[str] | None = None,
    ) -> list[Source]:
        index = self.store.load_index(sid)
        if not index.chunks or index.vectors.size == 0:
            return []
        query_texts = self._query_texts(question, selected_history, extra_queries)
        query_vectors = np.asarray(
            self.models.embedder.embed(query_texts), dtype=np.float32
        )
        if index.vectors.shape[1] != query_vectors.shape[1]:
            raise OllamaError("La dimensión de los embeddings no coincide con el índice.")

        dense = index.vectors @ query_vectors.T
        if boost_docs:
            mask = np.asarray(
                [chunk.get("doc_id") in boost_docs for chunk in index.chunks], dtype=bool
            )
            if mask.any():
                dense[mask] += 0.05
        toc = np.asarray(
            [
                bool(TOC_PATTERN.search(chunk.get("text", "")))
                for chunk in index.chunks
            ],
            dtype=bool,
        )
        dense[toc] *= 0.6

        bm25 = self._bm25_for(sid, index.chunks)
        per_query = max(4, self.config.top_k // len(query_texts))
        query_hits: list[list[int]] = []
        special_matches: dict[int, str] = {}
        for query_index, query_text in enumerate(query_texts):
            cosine = dense[:, query_index]
            dense_order = [
                int(position)
                for position in np.argsort(-cosine)
                if float(cosine[int(position)]) >= self.config.min_score
            ][:20]
            lexical = np.asarray(bm25.scores(query_text), dtype=np.float32)
            lexical[toc] *= 0.6
            lexical_order = [
                int(position)
                for position in np.argsort(-lexical)
                if float(lexical[int(position)]) > 0
            ][:20]

            # Dense is stronger for paraphrases; BM25 is stronger for exact
            # codes and identifiers ("NTC 2050", "690.13", "Título 13").
            # Keep the stronger list first and add the other as a supplement
            # instead of mixing incompatible scores.
            if CODE_PATTERN.search(query_text):
                primary, secondary = lexical_order, dense_order
            else:
                primary, secondary = dense_order, lexical_order

            phrase_positions = self._phrase_positions(
                sid, index, query_text, cosine
            )
            rare_positions = self._rare_positions(
                index, query_text, cosine, bm25
            )
            exact_codes = EXACT_CODE_PATTERN.findall(query_text)
            exact_positions: list[int] = []
            if exact_codes:
                exact_positions = [
                    position
                    for position, chunk in enumerate(index.chunks)
                    if any(code in (chunk.get("text") or "") for code in exact_codes)
                ]
                exact_positions.sort(key=lambda position: -float(cosine[position]))
                primary = exact_positions + [
                    position for position in primary if position not in exact_positions
                ]
                secondary = [
                    position for position in secondary if position not in exact_positions
                ]

            for position in phrase_positions:
                special_matches.setdefault(position, "phrase")
            for position in rare_positions:
                special_matches.setdefault(position, "rare")
            for position in exact_positions:
                special_matches.setdefault(position, "code")

            primary = phrase_positions + [
                position for position in rare_positions if position not in phrase_positions
            ] + [
                position
                for position in primary
                if position not in phrase_positions and position not in rare_positions
            ]
            secondary = [
                position
                for position in secondary
                if position not in phrase_positions and position not in rare_positions
            ]
            combined = list(dict.fromkeys(
                phrase_positions
                + rare_positions
                + exact_positions
                + primary[:per_query]
                + secondary[:2]
            ))
            query_hits.append(combined)

        limit = self.config.top_k + 6
        selected_positions: list[int] = []
        seen_positions: set[int] = set()
        max_per_query = max(len(order) for order in query_hits) if query_hits else 0
        for rank in range(max_per_query):
            for order in query_hits:
                if rank >= len(order):
                    continue
                position = order[rank]
                if position in seen_positions:
                    continue
                seen_positions.add(position)
                selected_positions.append(position)
                if len(selected_positions) >= limit:
                    break
            if len(selected_positions) >= limit:
                break

        display_scores = dense.max(axis=1) if dense.size else np.zeros(len(index.chunks))

        # Primary hits first, with at most two chunks per page. Neighbours are
        # added afterwards so they never crowd out the diverse top results.
        primary: list[tuple[int, float]] = []
        page_counts: dict[int, int] = {}
        for position in selected_positions:
            page = int(index.chunks[position].get("page", 0))
            if page_counts.get(page, 0) >= 2:
                continue
            page_counts[page] = page_counts.get(page, 0) + 1
            primary.append((position, float(display_scores[position])))
            if len(primary) >= self.config.top_k:
                break

        sources: list[Source] = []
        seen: set[str] = set()

        def add_source(position: int, score: float) -> bool:
            chunk = index.chunks[position]
            key = str(chunk.get("id") or f"{chunk.get('doc_id', '')}-{position}")
            if key in seen:
                return False
            seen.add(key)
            sources.append(
                Source(
                    number=len(sources) + 1,
                    doc_id=chunk.get("doc_id", ""),
                    doc_name=chunk.get("doc_name", "documento"),
                    page=int(chunk.get("page", 0)),
                    page_end=int(chunk.get("page_end", chunk.get("page", 0)) or 0),
                    score=score,
                    text=chunk.get("text", ""),
                    section=chunk.get("section", ""),
                    chunk_id=key,
                    match=special_matches.get(position, ""),
                )
            )
            return True

        for position, score in primary:
            add_source(position, score)

        limit = self.config.top_k + 6
        for position, score in primary[:2]:
            base = index.chunks[position]
            for offset in (position - 1, position + 1):
                if len(sources) >= limit:
                    break
                if offset < 0 or offset >= len(index.chunks):
                    continue
                chunk = index.chunks[offset]
                if chunk.get("doc_id") != base.get("doc_id"):
                    continue
                if abs(int(chunk.get("page", 0)) - int(base.get("page", 0))) > 1:
                    continue
                add_source(offset, score)

        return sources

    def _normalized_chunks(self, sid: str, index) -> list[str]:
        key = self._corpus_key(index.chunks)
        cached = self._normalized_cache.get(key)
        if cached is not None:
            return cached
        cached = [
            " ".join(phrase_tokens(chunk.get("text", "")))
            for chunk in index.chunks
        ]
        self._normalized_cache[key] = cached
        if len(self._normalized_cache) > 6:
            self._normalized_cache.pop(next(iter(self._normalized_cache)))
        return cached

    def _phrase_positions(
        self, sid: str, index, query: str, cosine
    ) -> list[int]:
        words = phrase_tokens(query)
        if len(words) < 3:
            return []
        normalized = self._normalized_chunks(sid, index)
        for size in range(min(8, len(words)), 2, -1):
            for start in range(0, len(words) - size + 1):
                part = words[start : start + size]
                if sum(1 for word in part if word not in STOPWORDS) < 2:
                    continue
                phrase = " ".join(part)
                matches = [
                    position
                    for position, text in enumerate(normalized)
                    if f" {phrase} " in f" {text} "
                ]
                if matches:
                    matches.sort(key=lambda position: -float(cosine[position]))
                    return matches[:3]
        return []

    def _rare_positions(
        self, index, query: str, cosine, bm25: BM25
    ) -> list[int]:
        terms = [
            term
            for term in tokenize(query)
            if len(term) >= 8 and 0 < bm25.df.get(term, 0) <= 12
        ]
        if not terms:
            return []
        terms.sort(key=lambda term: bm25.df.get(term, 99))
        positions: list[int] = []
        for term in terms[:2]:
            positions.extend(
                position
                for position, document in enumerate(bm25.corpus)
                if term in document
            )
        positions = list(dict.fromkeys(positions))
        query_terms = set(tokenize(query))
        positions.sort(
            key=lambda position: (
                -len(query_terms & set(bm25.corpus[position])),
                -float(cosine[position]),
            )
        )
        return positions[:6]

    def _overview_sources(self, sid: str, question: str) -> list[Source]:
        index = self.store.load_index(sid)
        if not index.chunks:
            return []
        docs = [
            doc for doc in self.store.docs(sid) if doc.get("status") == "ready"
        ]
        if not docs:
            return []
        per_doc = min(3, max(1, self.config.top_k // len(docs)))
        selected: list[Source] = []
        seen: set[int] = set()
        for doc in docs:
            positions = [
                position
                for position, chunk in enumerate(index.chunks)
                if chunk.get("doc_id") == doc["id"]
            ]
            if not positions:
                continue
            picks = list(positions[:2])
            if len(picks) < per_doc:
                step = max(1, len(positions) // per_doc)
                for position in positions[::step]:
                    if position not in picks:
                        picks.append(position)
                    if len(picks) >= per_doc:
                        break
            for position in picks:
                if position in seen:
                    continue
                seen.add(position)
                chunk = index.chunks[position]
                selected.append(
                    Source(
                        number=len(selected) + 1,
                        doc_id=chunk.get("doc_id", ""),
                        doc_name=chunk.get("doc_name", "documento"),
                        page=int(chunk.get("page", 0)),
                        score=0.5,
                        text=chunk.get("text", ""),
                        page_end=int(chunk.get("page_end", chunk.get("page", 0)) or 0),
                        section=chunk.get("section", ""),
                        chunk_id=str(chunk.get("id") or position),
                    )
                )
                if len(selected) >= self.config.top_k + 4:
                    break
            if len(selected) >= self.config.top_k + 4:
                break
        return selected

    def _context(self, sources: list[Source]) -> str:
        blocks: list[str] = []
        used = 0
        for source in sources:
            text = source.text[:1600]
            page_label = (
                str(source.page)
                if not source.page_end or source.page_end == source.page
                else f"{source.page}-{source.page_end}"
            )
            where = f"{source.doc_name}, página {page_label}"
            if source.section:
                where += f", {source.section}"
            footer = f"\n[Fuente {source.number}: {where}]"
            block = f"{text}{footer}"
            if used + len(block) > self.config.max_context_chars and blocks:
                break
            blocks.append(block)
            used += len(block)
        return "\n\n".join(blocks)

    def answer_stream(
        self,
        sid: str,
        question: str,
        history: list[dict] | None = None,
        mode: str | None = None,
    ) -> Iterator[dict]:
        started = time.perf_counter()
        question = (question or "").strip()
        if not question:
            yield {"type": "refusal", "text": messages.EMPTY_QUESTION, "reason": "empty"}
            return
        if len(question) > 2000:
            yield {
                "type": "refusal",
                "text": "La pregunta es demasiado larga.",
                "reason": "too_long",
            }
            return

        docs = self.store.docs(sid)
        if not any(doc["status"] == "ready" for doc in docs):
            if any(doc["status"] in {"pending", "processing"} for doc in docs):
                yield {
                    "type": "refusal",
                    "text": "Todavía estoy indexando los PDFs. Esperá a que terminen y volvé a preguntar.",
                    "reason": "indexing",
                }
            else:
                yield {"type": "refusal", "text": messages.NO_DOCS, "reason": "no_docs"}
            return

        ready_docs = [doc for doc in docs if doc["status"] == "ready"]
        catalog = self._catalog_text(ready_docs)
        retrieval_started = time.perf_counter()
        overview = (mode or "").strip().lower() == "overview"
        selected_history: list[dict] = []
        routed_docs: list[str] = []
        router_ms = 0.0
        try:
            if overview:
                sources = self._overview_sources(sid, question)
            else:
                selected_history = self._select_history(question, history)
                router_started = time.perf_counter()
                try:
                    routed_docs = self._route_docs(sid, question, ready_docs)
                except Exception:
                    routed_docs = []
                router_ms = (time.perf_counter() - router_started) * 1000
                extra_queries = self._expand_queries(sid, question)
                sources = self.retrieve(
                    sid,
                    question,
                    selected_history,
                    extra_queries,
                    boost_docs=set(routed_docs) or None,
                )
        except OllamaError as exc:
            yield {"type": "error", "text": messages.MODEL_ERROR, "detail": str(exc)}
            return
        retrieval_ms = (time.perf_counter() - retrieval_started) * 1000
        if not sources:
            yield {"type": "refusal", "text": messages.NO_SUPPORT, "reason": "no_support"}
            return

        yield {"type": "sources", "sources": [source.as_dict() for source in sources]}

        context = self._context(sources)
        prefix = f"{catalog}\n\n" if catalog else ""
        user = f"{prefix}Contexto:\n{context}\n\nPregunta: {question}"
        system_prompt = SYSTEM_PROMPT + (
            "\n" + OVERVIEW_INSTRUCTIONS if overview else ""
        )
        chat = self.models.chat
        options = chat.chat_options(
            self.config.num_ctx, self.config.num_predict, self.config.temperature
        )
        generation_started = time.perf_counter()
        answer_parts: list[str] = []
        chat_messages = [{"role": "system", "content": system_prompt}]
        for message in sorted(selected_history, key=lambda item: item.get("_order", 0)):
            role = str(message.get("role", ""))
            text = str(message.get("text", "")).strip()
            if role in {"user", "assistant"} and text:
                chat_messages.append({"role": role, "content": text[:1200]})
        chat_messages.append({"role": "user", "content": user})
        try:
            for delta in chat.stream_chat(chat_messages, options):
                answer_parts.append(delta)
                yield {"type": "delta", "text": delta}
        except (OllamaError, OpenCodeError) as exc:
            yield {"type": "error", "text": messages.MODEL_ERROR, "detail": str(exc)}
            return
        generation_ms = (time.perf_counter() - generation_started) * 1000
        finish_reason = getattr(chat, "last_finish_reason", None)

        snapshot = self.models.snapshot()
        full = clean_answer("".join(answer_parts))
        # The local small model often writes invalid LaTeX; the remote model's
        # formulas are kept for the KaTeX renderer in the browser.
        if snapshot["chat_provider"] == "ollama":
            full = plain_math(full)
        full = strip_fallback(full)
        if finish_reason == "length" and full:
            note = (
                "\n\n_(La respuesta se cortó por el límite de longitud del modelo; "
                "volvé a preguntar o pedí una parte más específica.)_"
            )
            full += note
            yield {"type": "delta", "text": note}
        if not full or FALLBACK_PATTERN.search(full):
            forced = [
                source
                for source in sources
                if source.match in {"phrase", "rare", "code"}
            ]
            if forced:
                closest = max(forced, key=lambda source: source.score)
                page_label = (
                    str(closest.page)
                    if not closest.page_end or closest.page_end == closest.page
                    else f"{closest.page}-{closest.page_end}"
                )
                quote = re.sub(r"\s+", " ", closest.text).strip()[:700]
                note = (
                    "No encontré una respuesta directa para esa categoría; "
                    f"el contenido más cercano es [{closest.number}] "
                    f"({closest.doc_name}, página {page_label}): {quote}"
                )
                full = note
                yield {"type": "delta", "text": " " + note}
            else:
                yield {
                    "type": "refusal",
                    "text": messages.NO_SUPPORT,
                    "reason": "no_support",
                }
                return
        snapshot = self.models.snapshot()
        scores = [source.score for source in sources]
        yield {
            "type": "done",
            "text": full,
            "grounded": bool(re.search(r"\[[1-9]\d*\]", full)),
            "metrics": {
                "retrieval_ms": round(retrieval_ms, 1),
                "router_ms": round(router_ms, 1),
                "routed_docs": len(routed_docs),
                "catalog_docs": len(ready_docs),
                "generation_ms": round(generation_ms, 1),
                "finish_reason": finish_reason,
                "truncated": finish_reason == "length",
                "total_ms": round((time.perf_counter() - started) * 1000, 1),
                "context_chars": len(context),
                "context_tokens_est": round(len(context) / 4),
                "sources": len(sources),
                "top_score": round(max(scores), 4),
                "mean_score": round(sum(scores) / len(scores), 4),
                "top_k": self.config.top_k,
                "min_score": self.config.min_score,
                "chat_provider": snapshot["chat_provider"],
                "chat_model": snapshot["chat_model"],
                "embed_provider": snapshot["embed_provider"],
                "embed_model": snapshot["embed_model"],
                "usage": getattr(chat, "last_usage", None),
            },
        }
