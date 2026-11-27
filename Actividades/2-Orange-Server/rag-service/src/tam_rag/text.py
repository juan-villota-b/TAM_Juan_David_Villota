"""PDF text extraction, boilerplate removal and structure-aware chunking."""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

from pypdf import PdfReader
from snowballstemmer import stemmer


class PdfError(RuntimeError):
    """The PDF cannot be read or has no text layer."""


# Conservative headings. Legal/technical PDFs use TÍTULO/CAPÍTULO/Artículo;
# generic documents use markdown or numbered headings. A line is never treated
# as a heading just because it is uppercase and long.
HEADING_RE = re.compile(
    r"^(?:#{1,6}\s+"
    r"|t[ií]tulo\b"
    r"|cap[ií]tulo\b"
    r"|secci[oó]n\b"
    r"|art[ií]culo\b"
    r"|\d+(?:\.\d+)*[.)]?\s+[A-ZÁÉÍÓÚÑ])",
    re.IGNORECASE,
)
TOKEN_RE = re.compile(r"[a-z0-9áéíóúñü]+(?:[.\-][a-z0-9áéíóúñü]+)*", re.IGNORECASE)
SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")
_SPANISH = stemmer("spanish")
_STEM_CACHE: dict[str, str] = {}


def _stem(token: str) -> str:
    """Stem each distinct token once; technical prose repeats words heavily."""
    cached = _STEM_CACHE.get(token)
    if cached is None:
        cached = _SPANISH.stemWord(token)
        _STEM_CACHE[token] = cached
    return cached

STOPWORDS = {
    "a", "al", "algo", "algunas", "algunos", "ante", "antes", "como", "con",
    "contra", "cual", "cuando", "de", "del", "desde", "donde", "durante", "e",
    "el", "él", "ella", "ellas", "ellos", "en", "entre", "era", "es", "esa",
    "esas", "ese", "eso", "esos", "esta", "está", "estas", "este", "esto",
    "estos", "fue", "ha", "hasta", "hay", "la", "las", "le", "les", "lo",
    "los", "más", "me", "mi", "mis", "mucho", "muy", "nada", "ni", "no",
    "nos", "o", "otra", "otras", "otro", "otros", "para", "pero", "poco",
    "por", "porque", "que", "qué", "quien", "se", "sí", "sin", "sobre", "su",
    "sus", "también", "te", "tiene", "todo", "todos", "tu", "tus", "un",
    "una", "uno", "unos", "y", "ya", "yo",
    "and", "are", "as", "at", "be", "by", "for", "from", "in", "is", "it",
    "of", "on", "or", "that", "the", "this", "to", "was", "were", "which",
    "with",
}


def pdf_page_count(path: Path) -> int:
    try:
        return len(PdfReader(str(path)).pages)
    except Exception as exc:  # pypdf raises several unrelated exception types
        raise PdfError("El archivo no es un PDF legible.") from exc


def clean_page(text: str) -> str:
    text = text.replace("\r", "")
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    text = re.sub(r"[\u00ad\u200b\u200c\u200d\ufeff]", "", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)
    text = re.sub(r"\n{2,}", "\n\n", text)
    text = re.sub(r" {2,}", " ", text)
    return text.strip()


def _normalize_line(line: str) -> str:
    line = re.sub(r"\s+", " ", line).strip().lower()
    return re.sub(r"\d+", "#", line)


def strip_boilerplate(pages: list[str], min_ratio: float = 0.5) -> list[str]:
    """Remove repeated headers/footers without knowing the document language.

    Only the first two and last two non-empty lines of each page are counted.
    Digits are normalized, so "Hoja 86 de 168" and "Hoja 87 de 168" collapse to
    the same key. A line repeated on at least half the pages is page furniture.
    """
    if len(pages) < 3:
        return pages
    counts: Counter[str] = Counter()
    for page in pages:
        lines = [line.strip() for line in page.splitlines() if line.strip()]
        if not lines:
            continue
        edge = 2 if len(lines) >= 5 else 1
        candidates = lines if len(lines) == 1 else lines[:edge] + lines[-edge:]
        for line in candidates:
            counts[_normalize_line(line)] += 1
    threshold = max(2, int(len(pages) * min_ratio))
    repeated = {key for key, count in counts.items() if count >= threshold}
    if not repeated:
        return pages
    cleaned: list[str] = []
    for page in pages:
        lines = [
            line
            for line in page.splitlines()
            if _normalize_line(line) not in repeated
        ]
        cleaned.append("\n".join(lines))
    return cleaned


def extract_pages(path: Path) -> list[str]:
    try:
        reader = PdfReader(str(path))
    except Exception as exc:
        raise PdfError("El archivo no es un PDF legible.") from exc
    if reader.is_encrypted:
        try:
            if reader.decrypt("") == 0:
                raise PdfError("El PDF está protegido con contraseña.")
        except PdfError:
            raise
        except Exception as exc:
            raise PdfError("El PDF está protegido con contraseña.") from exc

    raw: list[str] = []
    for page in reader.pages:
        try:
            raw.append(page.extract_text() or "")
        except Exception:
            raw.append("")
    raw = strip_boilerplate(raw)
    return [clean_page(text) for text in raw]


def is_scanned(pages: list[str]) -> bool:
    if not pages:
        return True
    readable = sum(1 for page in pages if len(page) >= 40)
    total = sum(len(page) for page in pages)
    return total < 200 or readable / len(pages) < 0.2


def is_heading(line: str) -> bool:
    line = line.strip()
    if not line or len(line) > 140:
        return False
    if HEADING_RE.match(line):
        return True
    letters = [char for char in line if char.isalpha()]
    if (
        len(letters) >= 8
        and line.upper() == line
        and len(line.split()) >= 2
        and not line.endswith((".", ";", ":", ","))
    ):
        return True
    return False


def split_sections(text: str) -> list[tuple[str, str]]:
    """Split a page at headings. Returns (heading, body) pairs."""
    text = re.sub(
        r"(?<=[.!?])\s+(?=(?:TÍTULO|CAPÍTULO|SECCIÓN)\s+\d)",
        "\n\n",
        text,
    )
    sections: list[tuple[str, str]] = []
    heading = ""
    body: list[str] = []
    for line in text.splitlines():
        if is_heading(line):
            content = "\n".join(body).strip()
            if content:
                sections.append((heading, content))
            heading = line.strip()
            body = []
        else:
            body.append(line)
    content = "\n".join(body).strip()
    if content:
        sections.append((heading, content))
    if not sections:
        return [("", text.strip())]
    return sections


def phrase_tokens(text: str) -> list[str]:
    """Stemmed words including stopwords, for morphological phrase search."""
    tokens: list[str] = []
    for token in TOKEN_RE.findall(text or ""):
        token = token.lower()
        if token in STOPWORDS or re.search(r"\d", token):
            tokens.append(token)
        else:
            tokens.append(_stem(token))
    return tokens


def tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    for token in TOKEN_RE.findall(text or ""):
        token = token.lower()
        if token in STOPWORDS:
            continue
        # Keep identifiers/codes verbatim (690.13, 2050); stem only words.
        tokens.append(token if re.search(r"\d", token) else _stem(token))
    return tokens


def _split_long_block(block: str, limit: int) -> list[str]:
    """Split an oversized paragraph by sentences, then by whole words."""
    units: list[str] = []
    for sentence in SENTENCE_RE.split(block):
        sentence = sentence.strip()
        if not sentence:
            continue
        if len(sentence) <= limit:
            units.append(sentence)
            continue
        current = ""
        for word in sentence.split():
            candidate = f"{current} {word}".strip()
            if len(candidate) <= limit:
                current = candidate
            else:
                if current:
                    units.append(current)
                current = word
        if current:
            units.append(current)
    return units


def _paragraphs(text: str) -> list[str]:
    return [part.strip() for part in re.split(r"\n\s*\n", text) if part.strip()]


def _merge_continuations(paragraphs: list[str]) -> list[str]:
    """Join a paragraph that starts lowercase with the previous unfinished one.

    PDF extraction often breaks a sentence into a new block. Keeping the block
    separate makes chunks start mid-sentence ("en definida. c. ...").
    """
    merged: list[str] = []
    for paragraph in paragraphs:
        if merged:
            previous = merged[-1]
            starts_lower = paragraph[:1].islower()
            previous_open = previous.rstrip()[-1:] not in ".!?:;"
            if starts_lower and previous_open:
                merged[-1] = f"{previous} {paragraph}".strip()
                continue
        merged.append(paragraph)
    return merged


def _overlap_tail(text: str, limit: int) -> str:
    """Last complete sentences up to `limit`, never starting lowercase.

    A tail that starts mid-sentence produces chunks like "en definida. c. ...".
    If the last sentence is a lowercase fragment, include the previous sentence;
    if that does not fit, skip the overlap and let the next chunk start clean.
    """
    if limit <= 0:
        return ""
    sentences = [part.strip() for part in SENTENCE_RE.split(text.strip()) if part.strip()]
    for start in range(len(sentences)):
        candidate = " ".join(sentences[start:]).strip()
        if len(candidate) <= limit and not candidate[:1].islower():
            return candidate
    return ""


def chunk_text(text: str, size: int = 1000, overlap: int = 150) -> list[str]:
    """Pack sentences into overlapping windows without cutting inside words."""
    if not text.strip():
        return []
    size = max(200, size)
    overlap = max(0, min(overlap, size // 2))

    units: list[str] = []
    for paragraph in _merge_continuations(_paragraphs(text)):
        if len(paragraph) <= size:
            units.append(paragraph)
        else:
            units.extend(_split_long_block(paragraph, size))
    if not units:
        return []

    chunks: list[str] = []
    current = ""
    for unit in units:
        candidate = f"{current}\n\n{unit}".strip() if current else unit
        if len(candidate) <= size:
            current = candidate
            continue
        if current:
            chunks.append(current)
            tail = _overlap_tail(current, overlap)
            candidate = f"{tail}\n\n{unit}".strip() if tail else unit
            current = candidate if len(candidate) <= size else unit
        else:
            current = unit
    if current:
        chunks.append(current)

    return [chunk.strip() for chunk in chunks if len(chunk.strip()) >= 30]


def chunk_sections(
    text: str, size: int = 1000, overlap: int = 150
) -> list[tuple[str, str]]:
    """Chunk each section separately so a chunk never crosses a heading."""
    out: list[tuple[str, str]] = []
    for heading, body in split_sections(text):
        heading = heading.strip()[:140]
        for chunk in chunk_text(body, size, overlap):
            out.append((heading, chunk))
    return out
