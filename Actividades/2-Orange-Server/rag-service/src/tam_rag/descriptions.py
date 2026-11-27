"""Short document descriptions used as a routing catalog for the chat model.

The description is metadata, not a substitute for retrieval: the chunks keep
their embeddings and the hybrid dense/BM25 search still decides which fragments
reach the model. The catalog is also included in the prompt so a broad question
("de qué trata cada PDF") can name every loaded document.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

DESCRIPTION_PROMPT = (
    "Sos un catalogador de documentos. Leé el inicio del PDF y devolvé una "
    "descripción de 3 o 4 palabras, en español, que diga de qué trata. "
    "Sin punto final, sin comillas, sin explicación y sin la palabra «documento». "
    "Ejemplos: «electrónica básica analógica», «datasheet ESP32-C3», "
    "«informe de laboratorio», «índice de circuitos»."
)


def fallback_description(name: str) -> str:
    stem = re.sub(r"\.pdf$", "", (name or "").strip(), flags=re.IGNORECASE)
    stem = re.sub(r"[_\-]+", " ", stem)
    stem = re.sub(r"[^\wáéíóúñüÁÉÍÓÚÑÜ ]+", " ", stem)
    words = [word for word in stem.split() if word]
    if not words:
        return "documento PDF"
    return " ".join(words[:4])


def clean_description(text: str, name: str = "") -> str:
    value = re.sub(r"\s+", " ", (text or "")).strip()
    value = value.strip(" \t\n\r\"'`“”‘’.,;:*-—–")
    value = re.sub(r"^(descripción|description|resumen)\s*:\s*", "", value, flags=re.IGNORECASE)
    value = value.strip(" \t\n\r\"'`“”‘’.,;:*-—–")
    words = value.split()
    if len(words) < 2:
        return fallback_description(name)
    # Keep the catalog compact and predictable: the prompt asks for 3-4 words,
    # but a model that adds a fifth word should not turn it into a sentence.
    return " ".join(words[:4])


def sample_text(chunks: Iterable[dict], limit: int = 3000) -> str:
    parts: list[str] = []
    used = 0
    seen_sections: set[str] = set()
    for chunk in chunks:
        section = (chunk.get("section") or "").strip()
        if section and section not in seen_sections and len(parts) < 6:
            seen_sections.add(section)
            parts.append(f"Sección: {section}")
        text = re.sub(r"\s+", " ", chunk.get("text") or "").strip()
        if not text:
            continue
        piece = text[:1200]
        parts.append(piece)
        used += len(piece)
        if used >= limit:
            break
    return "\n".join(parts)[:limit]


def _options(provider: str) -> dict:
    if provider in {"opencode", "opencode-go"}:
        return {
            "temperature": 0.0,
            "max_tokens": 512,
            "top_p": 0.9,
            "reasoning_effort": "low",
        }
    return {
        "num_ctx": 4096,
        "num_predict": 128,
        "temperature": 0.0,
        "top_p": 0.9,
        "repeat_penalty": 1.05,
    }


def generate_description(chat, doc_name: str, text: str, provider: str) -> str:
    """Ask the chat model for a 3-4 word description; never fail the indexing."""
    if not text.strip():
        return fallback_description(doc_name)
    messages = [
        {"role": "system", "content": DESCRIPTION_PROMPT},
        {"role": "user", "content": f"Archivo: {doc_name}\n\nInicio:\n{text[:3000]}"},
    ]
    parts: list[str] = []
    try:
        try:
            stream = chat.stream_chat(messages, _options(provider), timeout=25)
        except TypeError:
            # Test doubles and older clients do not accept a timeout kwarg.
            stream = chat.stream_chat(messages, _options(provider))
        for delta in stream:
            parts.append(delta)
            if sum(len(part) for part in parts) > 300:
                break
    except Exception:
        return fallback_description(doc_name)
    return clean_description("".join(parts), doc_name)
